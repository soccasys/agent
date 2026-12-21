use base64::Engine;
use serde::Deserialize;
use serde_json::json;

use crate::llm::{ContentPart, ImageUrl, ToolDefinition, ToolFunctionDef};

pub const DEFAULT_MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024; // 5 MiB
pub const DEFAULT_MAX_IMAGES_IN_CONTEXT: usize = 4;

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
    pub metadata: ImageMetadata,
    pub detail: Option<String>,
}

impl ImageAttachment {
    /// Text caption paired immediately before the `ImageUrl` content part so pruning
    /// retains the source path/URL and dimensions even after image bytes are evicted.
    pub fn caption(&self) -> String {
        format!(
            "[Tool image attachment: {} ({})]",
            self.source,
            self.metadata.format_summary()
        )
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
/// decoding pixel data or requiring external image crates.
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

/// Validate magic bytes, enforce `max_bytes`, and base64-encode a data URI attachment.
pub fn encode_image_attachment(
    source: impl Into<String>,
    bytes: &[u8],
    max_bytes: usize,
    detail: Option<String>,
) -> Result<ImageAttachment, String> {
    let source = source.into();
    if bytes.is_empty() {
        return Err(format!("image '{source}' is empty (0 bytes)"));
    }
    if bytes.len() > max_bytes {
        return Err(format!(
            "image '{source}' is {} which exceeds the maximum allowed size of {}",
            format_human_bytes(bytes.len()),
            format_human_bytes(max_bytes)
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

    let metadata = inspect_image_bytes(bytes).ok_or_else(|| {
        format!(
            "'{source}' is not a supported image format (supported by magic bytes: PNG, JPEG, WebP, GIF)"
        )
    })?;

    let mime_type = metadata.format.mime_type().to_string();
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    let data_url = format!("data:{mime_type};base64,{encoded}");

    Ok(ImageAttachment {
        source,
        mime_type,
        data_url,
        metadata,
        detail: normalized_detail,
    })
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
            description: "Read a local PNG, JPEG, WebP, or GIF image inside the workspace (or read-only under /skills/<id>/...) so you can visually inspect it. For text or SVG files, use `read_file` instead.".into(),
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
mod tests {
    use super::*;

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
    fn encode_enforces_size_cap_magic_bytes_and_detail() {
        let png = minimal_png_bytes(64, 32);
        let att = encode_image_attachment("ui.png", &png, 4096, Some("high".into())).unwrap();
        assert_eq!(att.mime_type, "image/png");
        assert!(att.data_url.starts_with("data:image/png;base64,"));
        assert_eq!(att.detail.as_deref(), Some("high"));

        // Exceeding byte cap fails cleanly
        assert!(encode_image_attachment("ui.png", &png, 10, None).is_err());
        // Invalid magic bytes fails even with .png extension
        assert!(encode_image_attachment("fake.png", b"not actually a png", 4096, None).is_err());
        // Invalid detail fails
        assert!(encode_image_attachment("ui.png", &png, 4096, Some("ultra".into())).is_err());
    }
}
