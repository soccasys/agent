use std::io::Cursor;

use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::imageops::FilterType;
use image::{
    DynamicImage, ImageDecoder, ImageEncoder, ImageFormat as CrateImageFormat, ImageReader,
    Limits as DecoderLimits, RgbImage,
};
use serde::Deserialize;
use serde_json::json;

use crate::llm::{ContentPart, ImageUrl, ToolDefinition, ToolFunctionDef};

/// Default maximum encoded image payload size (pre-base64) sent to the LLM.
/// Larger images are automatically resized/re-encoded to fit within this budget.
pub const DEFAULT_MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024; // 5 MiB

/// Default maximum raw file size accepted from disk by `read_image` before rejecting.
pub const DEFAULT_MAX_IMAGE_INPUT_BYTES: usize = 50 * 1024 * 1024; // 50 MiB

/// Default maximum raw download size accepted over HTTP by `webfetch` before rejecting.
pub const DEFAULT_WEBFETCH_MAX_IMAGE_INPUT_BYTES: usize = 20 * 1024 * 1024; // 20 MiB

/// Default maximum width or height (longest edge in pixels) before automatic downscaling.
pub const DEFAULT_MAX_IMAGE_DIMENSION: u32 = 2048;

/// Minimum allowed `max_image_dimension` configuration value.
pub const MIN_IMAGE_DIMENSION: u32 = 256;

/// Hard pixel-count ceiling enforced from container headers before decoding to prevent
/// decompression-bomb OOMs (100 megapixels).
pub const MAX_DECODE_PIXELS: u64 = 100_000_000;

/// Maximum memory the image decoder may allocate while decoding a single image (512 MiB).
const MAX_DECODE_ALLOC_BYTES: u64 = 512 * 1024 * 1024;

/// Lower bound for iterative downscaling when compressing to fit `max_output_bytes`.
const MIN_RESIZE_DIMENSION: u32 = 256;

pub const DEFAULT_MAX_IMAGES_IN_CONTEXT: usize = 4;

/// Size and dimension limits governing image ingestion and automatic resizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageLimits {
    /// Hard raw byte ceiling enforced before reading/streaming into host memory.
    pub max_input_bytes: usize,
    /// Target encoded payload byte ceiling (pre-base64) sent to the LLM.
    pub max_output_bytes: usize,
    /// Maximum longest-edge pixel dimension before automatic downscaling.
    pub max_dimension: u32,
}

impl Default for ImageLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: DEFAULT_MAX_IMAGE_INPUT_BYTES,
            max_output_bytes: DEFAULT_MAX_IMAGE_BYTES,
            max_dimension: DEFAULT_MAX_IMAGE_DIMENSION,
        }
    }
}

impl ImageLimits {
    /// Derive `webfetch` image limits from agent image settings, capping remote downloads at
    /// `DEFAULT_WEBFETCH_MAX_IMAGE_INPUT_BYTES` unless `max_output_bytes` itself is larger.
    pub fn for_webfetch(
        max_output_bytes: usize,
        agent_max_input_bytes: usize,
        max_dimension: u32,
    ) -> Self {
        let max_input_bytes = agent_max_input_bytes
            .min(DEFAULT_WEBFETCH_MAX_IMAGE_INPUT_BYTES)
            .max(max_output_bytes);
        Self {
            max_input_bytes,
            max_output_bytes,
            max_dimension,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    Png,
    Jpeg,
    Webp,
    Gif,
}

impl ImageFormat {
    pub fn mime_type(self) -> &'static str {
        match self {
            ImageFormat::Png => "image/png",
            ImageFormat::Jpeg => "image/jpeg",
            ImageFormat::Webp => "image/webp",
            ImageFormat::Gif => "image/gif",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ImageFormat::Png => "PNG",
            ImageFormat::Jpeg => "JPEG",
            ImageFormat::Webp => "WebP",
            ImageFormat::Gif => "GIF",
        }
    }

    fn to_crate_format(self) -> CrateImageFormat {
        match self {
            ImageFormat::Png => CrateImageFormat::Png,
            ImageFormat::Jpeg => CrateImageFormat::Jpeg,
            ImageFormat::Webp => CrateImageFormat::WebP,
            ImageFormat::Gif => CrateImageFormat::Gif,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageMetadata {
    pub format: ImageFormat,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub byte_len: usize,
}

impl ImageMetadata {
    pub fn format_summary(&self) -> String {
        let size = format_human_bytes(self.byte_len);
        match (self.width, self.height) {
            (Some(w), Some(h)) => format!("{} {w}x{h}, {size}", self.format.label()),
            _ => format!("{}, {size}", self.format.label()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageAttachment {
    pub source: String,
    pub mime_type: String,
    pub data_url: String,
    /// Metadata of the encoded payload sent to the LLM.
    pub metadata: ImageMetadata,
    /// Original input metadata if the image was resized or re-encoded; `None` when sent verbatim.
    pub original_metadata: Option<ImageMetadata>,
    pub detail: Option<String>,
}

impl ImageAttachment {
    /// Human- and model-readable description of the image, including resize/re-encode details
    /// when the image was transformed so coordinate scale remains transparent.
    ///
    /// Note: intentionally contains no `" ("` substring so `extract_attachment_source` in
    /// `compaction.rs` can unambiguously locate the source path inside `caption()`.
    pub fn describe(&self) -> String {
        match self.original_metadata {
            None => self.metadata.format_summary(),
            Some(orig) => {
                let dims_changed =
                    (orig.width, orig.height) != (self.metadata.width, self.metadata.height);
                let verb = if dims_changed {
                    "resized to"
                } else {
                    "re-encoded as"
                };
                format!(
                    "{} -> {verb} {}",
                    orig.format_summary(),
                    self.metadata.format_summary()
                )
            }
        }
    }

    /// Text caption paired immediately before the `ImageUrl` content part so pruning
    /// retains the source path/URL and dimensions even after image bytes are evicted.
    pub fn caption(&self) -> String {
        format!("[Tool image attachment: {} ({})]", self.source, self.describe())
    }

    pub fn to_content_parts(&self) -> [ContentPart; 2] {
        [
            ContentPart::Text {
                text: self.caption(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: self.data_url.clone(),
                    detail: self.detail.clone(),
                },
            },
        ]
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadImageArgs {
    pub path: String,
    pub detail: Option<String>,
}

/// Inspect raw bytes by magic signature and parse container dimensions without
/// decoding pixel data.
pub fn inspect_image_bytes(bytes: &[u8]) -> Option<ImageMetadata> {
    if bytes.len() < 4 {
        return None;
    }

    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let (width, height) = parse_png_dimensions(bytes);
        return Some(ImageMetadata {
            format: ImageFormat::Png,
            width,
            height,
            byte_len: bytes.len(),
        });
    }

    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        let (width, height) = parse_jpeg_dimensions(bytes);
        return Some(ImageMetadata {
            format: ImageFormat::Jpeg,
            width,
            height,
            byte_len: bytes.len(),
        });
    }

    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let (width, height) = parse_webp_dimensions(bytes);
        return Some(ImageMetadata {
            format: ImageFormat::Webp,
            width,
            height,
            byte_len: bytes.len(),
        });
    }

    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        let (width, height) = parse_gif_dimensions(bytes);
        return Some(ImageMetadata {
            format: ImageFormat::Gif,
            width,
            height,
            byte_len: bytes.len(),
        });
    }

    None
}

/// Validate magic bytes, enforce `limits.max_input_bytes`, automatically downscale/re-encode
/// images exceeding `limits.max_output_bytes` or `limits.max_dimension`, and base64-encode
/// a `data:` URI attachment.
pub fn encode_image_attachment(
    source: impl Into<String>,
    bytes: &[u8],
    limits: ImageLimits,
    detail: Option<String>,
) -> Result<ImageAttachment, String> {
    let source = source.into();
    if bytes.is_empty() {
        return Err(format!("image '{source}' is empty (0 bytes)"));
    }
    if bytes.len() > limits.max_input_bytes {
        return Err(format!(
            "image '{source}' is {} which exceeds the maximum allowed input size of {}",
            format_human_bytes(bytes.len()),
            format_human_bytes(limits.max_input_bytes)
        ));
    }

    let normalized_detail = match detail {
        None => None,
        Some(raw) => {
            let trimmed = raw.trim().to_ascii_lowercase();
            if trimmed.is_empty() {
                None
            } else if matches!(trimmed.as_str(), "auto" | "low" | "high") {
                Some(trimmed)
            } else {
                return Err(format!(
                    "invalid image detail '{raw}' (expected 'auto', 'low', or 'high')"
                ));
            }
        }
    };

    let orig_meta = inspect_image_bytes(bytes).ok_or_else(|| {
        format!(
            "'{source}' is not a supported image format (supported by magic bytes: PNG, JPEG, WebP, GIF)"
        )
    })?;

    // Fast path: already within output byte budget and known header dimensions fit within
    // `max_dimension` — pass original bytes verbatim with zero decode/re-encode overhead.
    let dims_within_limit = matches!(
        (orig_meta.width, orig_meta.height),
        (Some(w), Some(h)) if w <= limits.max_dimension && h <= limits.max_dimension
    );
    if bytes.len() <= limits.max_output_bytes && dims_within_limit {
        return Ok(build_attachment(
            source,
            bytes,
            orig_meta,
            None,
            normalized_detail,
        ));
    }

    // Decompression-bomb guard from header dimensions before allocating pixel buffers.
    if let (Some(w), Some(h)) = (orig_meta.width, orig_meta.height) {
        check_pixel_budget(&source, w, h)?;
    }

    // Decode with explicit memory bounds and apply EXIF orientation so re-encoded photos keep
    // their intended rotation even after metadata is stripped.
    let decoded = decode_bounded(&source, bytes, orig_meta.format)?;
    let (dec_w, dec_h) = (decoded.width(), decoded.height());
    check_pixel_budget(&source, dec_w, dec_h)?;

    let effective_orig_meta = ImageMetadata {
        format: orig_meta.format,
        width: Some(dec_w),
        height: Some(dec_h),
        byte_len: bytes.len(),
    };

    // If we only entered the decode path because header dimensions were unreadable, and the
    // decoded image actually fits both limits, still return the original bytes untouched.
    if bytes.len() <= limits.max_output_bytes
        && dec_w <= limits.max_dimension
        && dec_h <= limits.max_dimension
    {
        return Ok(build_attachment(
            source,
            bytes,
            effective_orig_meta,
            None,
            normalized_detail,
        ));
    }

    let (encoded_bytes, final_meta) =
        resize_and_reencode(&source, decoded, effective_orig_meta, limits)?;

    Ok(build_attachment(
        source,
        &encoded_bytes,
        final_meta,
        Some(effective_orig_meta),
        normalized_detail,
    ))
}

fn build_attachment(
    source: String,
    bytes: &[u8],
    metadata: ImageMetadata,
    original_metadata: Option<ImageMetadata>,
    detail: Option<String>,
) -> ImageAttachment {
    let mime_type = metadata.format.mime_type().to_string();
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    let data_url = format!("data:{mime_type};base64,{encoded}");
    ImageAttachment {
        source,
        mime_type,
        data_url,
        metadata,
        original_metadata,
        detail,
    }
}

fn check_pixel_budget(source: &str, width: u32, height: u32) -> Result<(), String> {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels > MAX_DECODE_PIXELS {
        let mp = pixels as f64 / 1_000_000.0;
        let max_mp = MAX_DECODE_PIXELS / 1_000_000;
        return Err(format!(
            "image '{source}' has dimensions {width}x{height} ({mp:.1} megapixels), which exceeds the safe decode limit of {max_mp} megapixels"
        ));
    }
    Ok(())
}

fn decode_bounded(
    source: &str,
    bytes: &[u8],
    format: ImageFormat,
) -> Result<DynamicImage, String> {
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format.to_crate_format());
    let mut decoder_limits = DecoderLimits::default();
    decoder_limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(decoder_limits);

    let mut decoder = reader.into_decoder().map_err(|err| {
        format!("failed to decode image '{source}' for resizing: {err}")
    })?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder).map_err(|err| {
        format!("failed to decode image '{source}' for resizing: {err}")
    })?;
    if let Some(orient) = orientation {
        img.apply_orientation(orient);
    }
    Ok(img)
}

/// Compute aspect-ratio-preserving dimensions whose longest edge is at most `max_dim`.
fn compute_fit_dimensions(width: u32, height: u32, max_dim: u32) -> (u32, u32) {
    let longest = width.max(height);
    if longest <= max_dim || longest == 0 {
        return (width.max(1), height.max(1));
    }
    let scale = max_dim as f64 / longest as f64;
    let new_w = ((width as f64 * scale).round() as u32).clamp(1, max_dim);
    let new_h = ((height as f64 * scale).round() as u32).clamp(1, max_dim);
    (new_w, new_h)
}

fn resize_and_reencode(
    source: &str,
    decoded: DynamicImage,
    orig_meta: ImageMetadata,
    limits: ImageLimits,
) -> Result<(Vec<u8>, ImageMetadata), String> {
    let (w, h) = (decoded.width(), decoded.height());
    let (init_w, init_h) = compute_fit_dimensions(w, h, limits.max_dimension);

    let mut current = if init_w != w || init_h != h {
        decoded.resize_exact(init_w, init_h, FilterType::CatmullRom)
    } else {
        decoded
    };

    // For non-JPEG inputs (PNG/WebP/GIF), try PNG first at the target dimensions to preserve
    // crisp text and alpha transparency when it already fits within `max_output_bytes`.
    if orig_meta.format != ImageFormat::Jpeg
        && let Ok(png_bytes) = encode_png(&current)
        && png_bytes.len() <= limits.max_output_bytes
    {
        let meta = ImageMetadata {
            format: ImageFormat::Png,
            width: Some(current.width()),
            height: Some(current.height()),
            byte_len: png_bytes.len(),
        };
        return Ok((png_bytes, meta));
    }

    // Try JPEG at progressively lower quality at the current dimensions.
    for quality in [85u8, 75, 60] {
        let jpeg_bytes = encode_jpeg(&current, quality)?;
        if jpeg_bytes.len() <= limits.max_output_bytes {
            let meta = ImageMetadata {
                format: ImageFormat::Jpeg,
                width: Some(current.width()),
                height: Some(current.height()),
                byte_len: jpeg_bytes.len(),
            };
            return Ok((jpeg_bytes, meta));
        }
    }

    // If still over `max_output_bytes`, iteratively shrink by 75% down toward `MIN_RESIZE_DIMENSION`.
    let floor_dim = MIN_RESIZE_DIMENSION.min(limits.max_dimension);
    for _ in 0..6 {
        let cur_longest = current.width().max(current.height());
        if cur_longest <= floor_dim {
            break;
        }
        let next_max = ((cur_longest as f64 * 0.75).round() as u32).max(floor_dim);
        let (nw, nh) = compute_fit_dimensions(current.width(), current.height(), next_max);
        if nw == current.width() && nh == current.height() {
            break;
        }
        current = current.resize_exact(nw, nh, FilterType::CatmullRom);

        for quality in [80u8, 65, 50] {
            let jpeg_bytes = encode_jpeg(&current, quality)?;
            if jpeg_bytes.len() <= limits.max_output_bytes {
                let meta = ImageMetadata {
                    format: ImageFormat::Jpeg,
                    width: Some(current.width()),
                    height: Some(current.height()),
                    byte_len: jpeg_bytes.len(),
                };
                return Ok((jpeg_bytes, meta));
            }
        }
    }

    Err(format!(
        "image '{source}' ({}) could not be compressed within the maximum allowed payload size of {}",
        orig_meta.format_summary(),
        format_human_bytes(limits.max_output_bytes)
    ))
}

fn encode_png(img: &DynamicImage) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let encoder = PngEncoder::new_with_quality(
        &mut buf,
        CompressionType::Fast,
        PngFilterType::Adaptive,
    );
    if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        encoder
            .write_image(
                rgba.as_raw(),
                rgba.width(),
                rgba.height(),
                image::ExtendedColorType::Rgba8,
            )
            .map_err(|err| format!("PNG encoding failed: {err}"))?;
    } else {
        let rgb = img.to_rgb8();
        encoder
            .write_image(
                rgb.as_raw(),
                rgb.width(),
                rgb.height(),
                image::ExtendedColorType::Rgb8,
            )
            .map_err(|err| format!("PNG encoding failed: {err}"))?;
    }
    Ok(buf)
}

/// Flatten any alpha channel over a white background before encoding as JPEG so transparent
/// diagrams/icons remain readable rather than turning black.
fn flatten_to_rgb8(img: &DynamicImage) -> RgbImage {
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut rgb = RgbImage::new(w, h);
    for (dst, src) in rgb.pixels_mut().zip(rgba.pixels()) {
        let a = u16::from(src[3]);
        let inv_a = 255 - a;
        dst[0] = ((u16::from(src[0]) * a + 255 * inv_a + 127) / 255) as u8;
        dst[1] = ((u16::from(src[1]) * a + 255 * inv_a + 127) / 255) as u8;
        dst[2] = ((u16::from(src[2]) * a + 255 * inv_a + 127) / 255) as u8;
    }
    rgb
}

fn encode_jpeg(img: &DynamicImage, quality: u8) -> Result<Vec<u8>, String> {
    let rgb = flatten_to_rgb8(img);
    let mut buf = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut buf, quality);
    encoder
        .encode(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|err| format!("JPEG encoding failed: {err}"))?;
    Ok(buf)
}

pub fn format_human_bytes(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{} KiB", (bytes / 1024).max(1))
    } else {
        format!("{bytes} B")
    }
}

fn parse_png_dimensions(bytes: &[u8]) -> (Option<u32>, Option<u32>) {
    // 8-byte PNG signature + 4-byte chunk length + 4-byte "IHDR" + 4-byte width + 4-byte height = 24 bytes
    if bytes.len() >= 24 && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if w > 0 && h > 0 {
            return (Some(w), Some(h));
        }
    }
    (None, None)
}

fn parse_gif_dimensions(bytes: &[u8]) -> (Option<u32>, Option<u32>) {
    if bytes.len() >= 10 {
        let w = u16::from_le_bytes([bytes[6], bytes[7]]) as u32;
        let h = u16::from_le_bytes([bytes[8], bytes[9]]) as u32;
        if w > 0 && h > 0 {
            return (Some(w), Some(h));
        }
    }
    (None, None)
}

fn parse_webp_dimensions(bytes: &[u8]) -> (Option<u32>, Option<u32>) {
    if bytes.len() < 16 {
        return (None, None);
    }
    match &bytes[12..16] {
        // Extended WebP (VP8X): 24-bit (width-1) at bytes 24..27, 24-bit (height-1) at bytes 27..30
        b"VP8X" if bytes.len() >= 30 => {
            let w = 1 + (u32::from(bytes[24])
                | (u32::from(bytes[25]) << 8)
                | (u32::from(bytes[26]) << 16));
            let h = 1 + (u32::from(bytes[27])
                | (u32::from(bytes[28]) << 8)
                | (u32::from(bytes[29]) << 16));
            (Some(w), Some(h))
        }
        // Lossless WebP (VP8L): signature byte 0x2f at offset 20, 14-bit (w-1) & 14-bit (h-1) in 21..25
        b"VP8L" if bytes.len() >= 25 && bytes[20] == 0x2F => {
            let bits = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
            let w = (bits & 0x3FFF) + 1;
            let h = ((bits >> 14) & 0x3FFF) + 1;
            (Some(w), Some(h))
        }
        // Lossy WebP (VP8 ): keyframe start code 0x9D 0x01 0x2A at bytes 23..26, 14-bit w/h at 26..30
        b"VP8 " if bytes.len() >= 30 && bytes[23..26] == [0x9D, 0x01, 0x2A] => {
            let w = u32::from(u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF);
            let h = u32::from(u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF);
            if w > 0 && h > 0 {
                (Some(w), Some(h))
            } else {
                (None, None)
            }
        }
        _ => (None, None),
    }
}

fn parse_jpeg_dimensions(bytes: &[u8]) -> (Option<u32>, Option<u32>) {
    let mut i = 2usize; // Skip SOI (0xFF 0xD8)
    while i < bytes.len() {
        // Seek next 0xFF marker prefix.
        while i < bytes.len() && bytes[i] != 0xFF {
            i += 1;
        }
        // Skip fill 0xFF bytes.
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;

        // Standalone markers without a length payload.
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD9).contains(&marker) {
            if marker == 0xD9 {
                break; // EOI
            }
            continue;
        }
        if marker == 0xDA {
            break; // Start of Scan (entropy-coded data follows)
        }

        if i + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > bytes.len() {
            break;
        }

        // SOF0..SOF15 markers (excluding DHT=0xC4, JPG=0xC8, DAC=0xCC)
        let is_sof = (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC);
        if is_sof && seg_len >= 7 {
            let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
            let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
            if w > 0 && h > 0 {
                return (Some(w), Some(h));
            }
        }

        i += seg_len;
    }
    (None, None)
}

pub fn read_image_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".into(),
        function: ToolFunctionDef {
            name: "read_image".into(),
            description: "Read a local PNG, JPEG, WebP, or GIF image inside the workspace (or read-only under /skills/<id>/...) so you can visually inspect it. Large images are automatically resized/re-encoded to fit model limits. For text or SVG files, use `read_file` instead.".into(),
            parameters: json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative image path (e.g. 'assets/screenshot.png'), '/work/...', or '/skills/<id>/...'."
                    },
                    "detail": {
                        "type": "string",
                        "enum": ["auto", "low", "high"],
                        "description": "Optional vision detail level hint ('auto', 'low', or 'high')."
                    }
                },
                "additionalProperties": false
            }),
        },
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use image::{Rgb, Rgba, RgbaImage};

    pub(crate) fn minimal_png_bytes(width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&[8, 6, 0, 0, 0]); // bit depth, color type, etc.
        out.extend_from_slice(&[0, 0, 0, 0]); // placeholder CRC
        out
    }

    pub(crate) fn real_png_bytes(width: u32, height: u32, noisy: bool) -> Vec<u8> {
        let mut img = RgbImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let px = if noisy {
                    // Deterministic high-entropy pseudo-random pixels that resist PNG compression.
                    let mut v = x
                        .wrapping_mul(73856093)
                        .xor_mix(y.wrapping_mul(19349663));
                    let r = (v & 0xFF) as u8;
                    v = v.rotate_left(11).wrapping_mul(2654435761);
                    let g = (v & 0xFF) as u8;
                    v = v.rotate_left(7).wrapping_mul(2246822519);
                    let b = (v & 0xFF) as u8;
                    Rgb([r, g, b])
                } else {
                    Rgb([(x % 256) as u8, (y % 256) as u8, 128])
                };
                img.put_pixel(x, y, px);
            }
        }
        encode_png(&DynamicImage::ImageRgb8(img)).unwrap()
    }

    trait XorMix {
        fn xor_mix(self, other: Self) -> Self;
    }
    impl XorMix for u32 {
        fn xor_mix(self, other: Self) -> Self {
            let mut x = self ^ other;
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb352d);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846ca68b);
            x ^ (x >> 16)
        }
    }

    fn minimal_gif_bytes(width: u16, height: u16) -> Vec<u8> {
        let mut out = b"GIF89a".to_vec();
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0]);
        out
    }

    fn minimal_jpeg_bytes(width: u16, height: u16) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8]; // SOI
        // APP0 segment (length 6)
        out.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F']);
        // SOF0 segment (length 11: 2 len + 1 prec + 2 h + 2 w + 4 comps)
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08]);
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&[1, 1, 0x11, 0]);
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        out
    }

    fn minimal_webp_vp8x_bytes(width: u32, height: u32) -> Vec<u8> {
        let mut out = vec![0u8; 30];
        out[0..4].copy_from_slice(b"RIFF");
        out[8..12].copy_from_slice(b"WEBP");
        out[12..16].copy_from_slice(b"VP8X");
        let w = width - 1;
        let h = height - 1;
        out[24] = (w & 0xFF) as u8;
        out[25] = ((w >> 8) & 0xFF) as u8;
        out[26] = ((w >> 16) & 0xFF) as u8;
        out[27] = (h & 0xFF) as u8;
        out[28] = ((h >> 8) & 0xFF) as u8;
        out[29] = ((h >> 16) & 0xFF) as u8;
        out
    }

    #[test]
    fn inspects_png_jpeg_webp_gif_dimensions_accurately() {
        let png = inspect_image_bytes(&minimal_png_bytes(1280, 720)).unwrap();
        assert_eq!(png.format, ImageFormat::Png);
        assert_eq!((png.width, png.height), (Some(1280), Some(720)));

        let jpg = inspect_image_bytes(&minimal_jpeg_bytes(640, 480)).unwrap();
        assert_eq!(jpg.format, ImageFormat::Jpeg);
        assert_eq!((jpg.width, jpg.height), (Some(640), Some(480)));

        let webp = inspect_image_bytes(&minimal_webp_vp8x_bytes(1920, 1080)).unwrap();
        assert_eq!(webp.format, ImageFormat::Webp);
        assert_eq!((webp.width, webp.height), (Some(1920), Some(1080)));

        let gif = inspect_image_bytes(&minimal_gif_bytes(320, 240)).unwrap();
        assert_eq!(gif.format, ImageFormat::Gif);
        assert_eq!((gif.width, gif.height), (Some(320), Some(240)));
    }

    #[test]
    fn truncated_or_invalid_bytes_never_panic() {
        assert!(inspect_image_bytes(b"").is_none());
        assert!(inspect_image_bytes(b"hello world").is_none());
        // Truncated PNG header still recognizes PNG without panicking, dims None
        let short_png = inspect_image_bytes(b"\x89PNG\r\n\x1a\n\x00\x00").unwrap();
        assert_eq!(short_png.format, ImageFormat::Png);
        assert_eq!(short_png.width, None);
        // Truncated JPEG segment never panics
        let short_jpg = inspect_image_bytes(&[0xFF, 0xD8, 0xFF, 0xC0, 0xFF, 0xFF]).unwrap();
        assert_eq!(short_jpg.format, ImageFormat::Jpeg);
        assert_eq!(short_jpg.width, None);
    }

    #[test]
    fn encode_enforces_input_cap_magic_bytes_and_detail() {
        let png = minimal_png_bytes(64, 32);
        let limits = ImageLimits {
            max_input_bytes: 4096,
            max_output_bytes: 4096,
            max_dimension: 2048,
        };
        let att = encode_image_attachment("ui.png", &png, limits, Some("high".into())).unwrap();
        assert_eq!(att.mime_type, "image/png");
        assert!(att.data_url.starts_with("data:image/png;base64,"));
        assert_eq!(att.detail.as_deref(), Some("high"));
        assert!(att.original_metadata.is_none());

        // Exceeding raw input cap fails cleanly
        let tiny_input = ImageLimits {
            max_input_bytes: 10,
            max_output_bytes: 10,
            max_dimension: 2048,
        };
        assert!(encode_image_attachment("ui.png", &png, tiny_input, None).is_err());
        // Invalid magic bytes fails even with .png extension
        assert!(encode_image_attachment("fake.png", b"not actually a png", limits, None).is_err());
        // Invalid detail fails
        assert!(encode_image_attachment("ui.png", &png, limits, Some("ultra".into())).is_err());
    }

    #[test]
    fn auto_resizes_image_exceeding_max_dimension_preserving_aspect_ratio() {
        // 1600x800 flat gradient PNG (2:1 aspect ratio) with max_dimension = 512
        let png = real_png_bytes(1600, 800, false);
        let limits = ImageLimits {
            max_input_bytes: 5 * 1024 * 1024,
            max_output_bytes: 5 * 1024 * 1024,
            max_dimension: 512,
        };

        let att = encode_image_attachment("wide.png", &png, limits, None).unwrap();
        assert_eq!((att.metadata.width, att.metadata.height), (Some(512), Some(256)));
        assert_eq!(att.metadata.format, ImageFormat::Png);
        let orig = att.original_metadata.expect("original metadata recorded");
        assert_eq!((orig.width, orig.height), (Some(1600), Some(800)));
        assert!(att.describe().contains("resized to PNG 512x256"));
        assert!(!att.describe().contains(" ("));
    }

    #[test]
    fn auto_reencodes_and_shrinks_image_exceeding_output_byte_budget() {
        // 600x400 noisy PNG (~720 KiB) compressed to fit within a 40 KiB output budget.
        let noisy_png = real_png_bytes(600, 400, true);
        assert!(noisy_png.len() > 200_000, "noisy PNG should be large");

        let limits = ImageLimits {
            max_input_bytes: 5 * 1024 * 1024,
            max_output_bytes: 40_000,
            max_dimension: 2048,
        };

        let att = encode_image_attachment("noisy.png", &noisy_png, limits, None).unwrap();
        assert!(
            att.metadata.byte_len <= 40_000,
            "expected <= 40000 bytes, got {}",
            att.metadata.byte_len
        );
        assert_eq!(att.metadata.format, ImageFormat::Jpeg);
        assert_eq!(att.mime_type, "image/jpeg");
        assert!(att.data_url.starts_with("data:image/jpeg;base64,"));
        let orig = att.original_metadata.expect("original metadata recorded");
        assert_eq!(orig.format, ImageFormat::Png);
        assert_eq!((orig.width, orig.height), (Some(600), Some(400)));
    }

    #[test]
    fn rejects_decompression_bomb_header_before_decoding() {
        // Crafted PNG header claiming 20000x20000 = 400 megapixels (> 100 MP guard).
        let bomb = minimal_png_bytes(20_000, 20_000);
        let err = encode_image_attachment("bomb.png", &bomb, ImageLimits::default(), None)
            .unwrap_err();
        assert!(err.contains("megapixels"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_corrupt_oversized_image_cleanly() {
        // Valid PNG header (3000x2000, exceeds max_dimension) followed by corrupt payload.
        let mut corrupt = minimal_png_bytes(3000, 2000);
        corrupt.extend_from_slice(b"corrupted png body");
        let err = encode_image_attachment("broken.png", &corrupt, ImageLimits::default(), None)
            .unwrap_err();
        assert!(err.contains("failed to decode image"), "unexpected error: {err}");
    }

    #[test]
    fn flattens_alpha_over_white_when_falling_back_to_jpeg() {
        let mut rgba = RgbaImage::new(64, 64);
        for px in rgba.pixels_mut() {
            *px = Rgba([0, 0, 0, 0]); // fully transparent black
        }
        let rgb = flatten_to_rgb8(&DynamicImage::ImageRgba8(rgba));
        assert_eq!(*rgb.get_pixel(0, 0), Rgb([255, 255, 255]));
    }
}
