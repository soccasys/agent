use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::header::CONTENT_TYPE;
use reqwest::{Proxy, Url};
use serde::Deserialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::images::{
    DEFAULT_MAX_IMAGE_BYTES, DEFAULT_MAX_IMAGE_DIMENSION, DEFAULT_MAX_IMAGE_INPUT_BYTES,
    ImageAttachment, ImageLimits, encode_image_attachment, format_human_bytes,
};
use crate::llm::{ToolDefinition, ToolFunctionDef};

pub const DEFAULT_WEBFETCH_TIMEOUT_SECS: u64 = 20;
pub const DEFAULT_WEBFETCH_MAX_BYTES: usize = 256 * 1024;
const MAX_REDIRECT_HOPS: usize = 5;
const MAX_RETURNED_CHARS: usize = 32_000;

#[derive(Debug, Clone)]
pub struct WebFetchSettings {
    pub enabled: bool,
    pub proxy: Option<String>,
    pub allowed_domains: Vec<String>,
    pub allow_private_ips: bool,
    pub timeout: Duration,
    pub max_bytes: usize,
    pub vision_enabled: bool,
    pub image_limits: ImageLimits,
}

impl Default for WebFetchSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            proxy: None,
            allowed_domains: Vec::new(),
            allow_private_ips: false,
            timeout: Duration::from_secs(DEFAULT_WEBFETCH_TIMEOUT_SECS),
            max_bytes: DEFAULT_WEBFETCH_MAX_BYTES,
            vision_enabled: false,
            image_limits: ImageLimits::for_webfetch(
                DEFAULT_MAX_IMAGE_BYTES,
                DEFAULT_MAX_IMAGE_INPUT_BYTES,
                DEFAULT_MAX_IMAGE_DIMENSION,
            ),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebFetchArgs {
    pub url: String,
    #[serde(default = "default_markdown")]
    pub format: String,
}

fn default_markdown() -> String {
    "markdown".to_string()
}

#[derive(Debug, Clone)]
pub struct WebFetchOutput {
    pub llm_output: String,
    pub summary: String,
    pub attachment: Option<ImageAttachment>,
    pub is_error: bool,
}

impl WebFetchOutput {
    fn error(llm_output: String, summary: String) -> Self {
        Self {
            llm_output,
            summary,
            attachment: None,
            is_error: true,
        }
    }
}

#[async_trait]
pub trait WebFetcher: Send + Sync {
    async fn fetch(&self, args: WebFetchArgs, cancel: CancellationToken) -> WebFetchOutput;
}

pub struct HostWebFetcher {
    settings: WebFetchSettings,
    http: reqwest::Client,
}

impl HostWebFetcher {
    pub fn new(settings: WebFetchSettings) -> Result<Self, String> {
        let mut builder = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(settings.timeout)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent("agent/0.1 (+https://soccasys.com)");

        if let Some(proxy_url) = &settings.proxy {
            let proxy = Proxy::all(proxy_url)
                .map_err(|e| format!("invalid webfetch proxy '{proxy_url}': {e}"))?;
            builder = builder.proxy(proxy);
        }

        let http = builder
            .build()
            .map_err(|e| format!("failed building webfetch HTTP client: {e}"))?;
        Ok(Self { settings, http })
    }

    async fn validate_url(&self, url: &Url) -> Result<(), String> {
        match url.scheme() {
            "http" | "https" => {}
            other => {
                return Err(format!(
                    "unsupported URL scheme '{other}' (only http and https are allowed)"
                ));
            }
        }

        let host = url
            .host_str()
            .ok_or_else(|| "URL is missing a host".to_string())?;

        if !self.settings.allowed_domains.is_empty()
            && !domain_matches_allowlist(host, &self.settings.allowed_domains)
        {
            return Err(format!(
                "domain '{host}' is not permitted by webfetch.allowed_domains"
            ));
        }

        if !self.settings.allow_private_ips {
            // Check IP literals immediately (even when using an external proxy).
            let stripped = host.trim_start_matches('[').trim_end_matches(']');
            if let Ok(ip) = stripped.parse::<IpAddr>() {
                if is_private_or_local_ip(ip) {
                    return Err(format!(
                        "blocked private/loopback IP '{ip}' (SSRF protection; set webfetch.allow_private_ips = true to override)"
                    ));
                }
            } else if self.settings.proxy.is_none() {
                // Direct connection: resolve DNS and verify every returned address is public.
                let port = url.port_or_known_default().unwrap_or(80);
                let addrs = tokio::net::lookup_host((host, port))
                    .await
                    .map_err(|e| format!("DNS resolution failed for '{host}': {e}"))?;
                let mut saw_any = false;
                for sock in addrs {
                    saw_any = true;
                    if is_private_or_local_ip(sock.ip()) {
                        return Err(format!(
                            "host '{host}' resolved to private/loopback IP '{}' (SSRF protection)",
                            sock.ip()
                        ));
                    }
                }
                if !saw_any {
                    return Err(format!("DNS resolution returned no addresses for '{host}'"));
                }
            }
        }

        Ok(())
    }
}

#[async_trait]
impl WebFetcher for HostWebFetcher {
    async fn fetch(&self, args: WebFetchArgs, cancel: CancellationToken) -> WebFetchOutput {
        let mut current_url = match Url::parse(args.url.trim()) {
            Ok(u) => u,
            Err(err) => {
                return WebFetchOutput::error(
                    format!("Error: invalid URL '{}': {err}", args.url),
                    format!("webfetch {}", args.url),
                );
            }
        };

        // Manually follow up to MAX_REDIRECT_HOPS redirects so allowlist + SSRF checks apply to every hop.
        let mut resp = None;
        for hop in 0..=MAX_REDIRECT_HOPS {
            if let Err(err) = self.validate_url(&current_url).await {
                return WebFetchOutput::error(
                    format!("Error fetching '{}': {err}", current_url),
                    format!("webfetch {} (blocked)", current_url.host_str().unwrap_or("")),
                );
            }

            let req_fut = self.http.get(current_url.clone()).send();
            let res = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    return WebFetchOutput::error(
                        "Webfetch cancelled by user.".to_string(),
                        format!("webfetch {} (cancelled)", current_url.host_str().unwrap_or("")),
                    );
                }
                r = req_fut => r,
            };

            let r = match res {
                Ok(r) => r,
                Err(err) => {
                    return WebFetchOutput::error(
                        format!("HTTP error fetching '{}': {err}", current_url),
                        format!("webfetch {} (error)", current_url.host_str().unwrap_or("")),
                    );
                }
            };

            if r.status().is_redirection() {
                if hop == MAX_REDIRECT_HOPS {
                    return WebFetchOutput::error(
                        format!("Error: too many redirects fetching '{}'", args.url),
                        format!("webfetch {} (redirect loop)", current_url.host_str().unwrap_or("")),
                    );
                }
                if let Some(loc) = r.headers().get(reqwest::header::LOCATION).and_then(|v| v.to_str().ok())
                    && let Ok(next_url) = current_url.join(loc)
                {
                    current_url = next_url;
                    continue;
                }
            }
            resp = Some(r);
            break;
        }

        let Some(resp) = resp else {
            return WebFetchOutput::error(
                format!("Error: no response received for '{}'", args.url),
                format!("webfetch {}", args.url),
            );
        };

        let status = resp.status();
        let host = current_url.host_str().unwrap_or("");
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let media_type = content_type.split(';').next().unwrap_or("").trim();
        let is_raster_image = media_type.starts_with("image/") && !media_type.contains("svg");

        if status.is_success() && is_raster_image {
            if !self.settings.vision_enabled {
                return WebFetchOutput::error(
                    format!(
                        "Error: '{current_url}' returned an image ({media_type}), but vision is not enabled for this session (launch with --vision if your model supports images)."
                    ),
                    format!("webfetch {host} (vision disabled)"),
                );
            }
            if let Some(cl) = resp.content_length()
                && cl > self.settings.image_limits.max_input_bytes as u64
            {
                return WebFetchOutput::error(
                    format!(
                        "Error: image from '{current_url}' is {} which exceeds the maximum allowed input size ({}).",
                        format_human_bytes(cl as usize),
                        format_human_bytes(self.settings.image_limits.max_input_bytes)
                    ),
                    format!("webfetch {host} (image too large)"),
                );
            }
        }

        let byte_limit = if status.is_success() && is_raster_image {
            self.settings.image_limits.max_input_bytes
        } else {
            self.settings.max_bytes
        };

        let mut body_bytes = Vec::with_capacity(byte_limit.min(16 * 1024));
        let mut truncated_bytes = false;
        let mut stream = resp.bytes_stream();

        loop {
            let next = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    return WebFetchOutput::error(
                        "Webfetch cancelled by user.".to_string(),
                        format!("webfetch {host} (cancelled)"),
                    );
                }
                item = stream.next() => item,
            };
            match next {
                Some(Ok(chunk)) => {
                    let rem = byte_limit.saturating_sub(body_bytes.len());
                    if chunk.len() > rem {
                        if status.is_success() && is_raster_image {
                            return WebFetchOutput::error(
                                format!(
                                    "Error: image from '{current_url}' exceeds the maximum allowed input size ({}).",
                                    format_human_bytes(self.settings.image_limits.max_input_bytes)
                                ),
                                format!("webfetch {host} (image too large)"),
                            );
                        }
                        body_bytes.extend_from_slice(&chunk[..rem]);
                        truncated_bytes = true;
                        break;
                    }
                    body_bytes.extend_from_slice(&chunk);
                }
                Some(Err(err)) => {
                    return WebFetchOutput::error(
                        format!("Error reading response body from '{current_url}': {err}"),
                        format!("webfetch {host} (read error)"),
                    );
                }
                None => break,
            }
        }

        if !status.is_success() {
            let snippet = String::from_utf8_lossy(&body_bytes);
            let short: String = snippet.chars().take(500).collect();
            return WebFetchOutput::error(
                format!("HTTP {} fetching '{current_url}':\n{short}", status.as_u16()),
                format!("webfetch {host} (HTTP {})", status.as_u16()),
            );
        }

        if is_raster_image {
            let url_owned = current_url.to_string();
            let image_limits = self.settings.image_limits;
            let encoded = tokio::task::spawn_blocking(move || {
                encode_image_attachment(url_owned, &body_bytes, image_limits, None)
            })
            .await
            .map_err(|err| format!("background image task failed: {err}"))
            .and_then(|res| res);

            return match encoded {
                Ok(attachment) => {
                    let info = attachment.describe();
                    WebFetchOutput {
                        llm_output: format!(
                            "URL: {current_url}\nStatus: {}\nImage: {info}\nThe fetched image is attached in the following user message.",
                            status.as_u16()
                        ),
                        summary: format!("webfetch {host} ({info})"),
                        attachment: Some(attachment),
                        is_error: false,
                    }
                }
                Err(err) => WebFetchOutput::error(
                    format!("Error decoding image from '{current_url}': {err}"),
                    format!("webfetch {host} (invalid image)"),
                ),
            };
        }

        let want_raw = args.format.eq_ignore_ascii_case("text") || !content_type.contains("html");
        let rendered = if want_raw {
            String::from_utf8_lossy(&body_bytes).into_owned()
        } else {
            html2text::from_read(&body_bytes[..], 100)
                .unwrap_or_else(|_| String::from_utf8_lossy(&body_bytes).into_owned())
        };

        let mut text = if rendered.chars().count() > MAX_RETURNED_CHARS {
            let cut: String = rendered.chars().take(MAX_RETURNED_CHARS).collect();
            format!("{cut}\n\n... [truncated at {MAX_RETURNED_CHARS} chars]")
        } else {
            rendered
        };
        if truncated_bytes {
            text.push_str(&format!(
                "\n\n... [response body capped at {} bytes]",
                self.settings.max_bytes
            ));
        }

        WebFetchOutput {
            llm_output: format!("URL: {current_url}\nStatus: {}\n\n{text}", status.as_u16()),
            summary: format!("webfetch {host} ({} KiB)", (body_bytes.len() / 1024).max(1)),
            attachment: None,
            is_error: false,
        }
    }
}

pub fn domain_matches_allowlist(host: &str, allowlist: &[String]) -> bool {
    let host_l = host.trim_end_matches('.').to_ascii_lowercase();
    for raw in allowlist {
        let pat = raw.trim().trim_end_matches('.').to_ascii_lowercase();
        if pat.is_empty() {
            continue;
        }
        if let Some(suffix) = pat.strip_prefix("*.") {
            if host_l == suffix || host_l.ends_with(&format!(".{suffix}")) {
                return true;
            }
        } else if let Some(suffix) = pat.strip_prefix('.') {
            if host_l.ends_with(&format!(".{suffix}")) {
                return true;
            }
        } else if host_l == pat {
            return true;
        }
    }
    false
}

pub fn is_private_or_local_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_private_v4(v4),
        IpAddr::V6(v6) => is_private_v6(v6),
    }
}

fn is_private_v4(ip: Ipv4Addr) -> bool {
    let [a, b, _, _] = ip.octets();
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_unspecified()
        || ip.is_multicast()
        || (a == 100 && (64..=127).contains(&b)) // RFC 6598 CGNAT
}

fn is_private_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_private_v4(v4);
    }
    let seg0 = ip.segments()[0];
    ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        || (seg0 & 0xfe00) == 0xfc00 // ULA fc00::/7
        || (seg0 & 0xffc0) == 0xfe80 // Link-local fe80::/10
}

pub fn webfetch_tool_definition() -> ToolDefinition {
    webfetch_tool_definition_with_vision(false)
}

pub fn webfetch_tool_definition_with_vision(vision_enabled: bool) -> ToolDefinition {
    let description = if vision_enabled {
        "Fetch a read-only HTTP/HTTPS URL (such as documentation, API references, or PNG/JPEG/WebP/GIF images) and return clean Markdown/text or a visual image attachment. Keeps `bash` offline while allowing web lookups."
    } else {
        "Fetch a read-only HTTP/HTTPS URL (such as documentation or API references) and return it as clean Markdown or plain text. Keeps `bash` offline while allowing web lookups."
    };
    ToolDefinition {
        kind: "function".into(),
        function: ToolFunctionDef {
            name: "webfetch".into(),
            description: description.into(),
            parameters: json!({
                "type": "object",
                "required": ["url"],
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "HTTP or HTTPS URL to fetch."
                    },
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "text"],
                        "description": "Output format for text/HTML responses (default: 'markdown'). Ignored for image URLs."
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

    #[test]
    fn domain_allowlist_handles_exact_and_wildcard_matches() {
        let list = vec!["docs.rs".to_string(), "*.rust-lang.org".to_string()];
        assert!(domain_matches_allowlist("docs.rs", &list));
        assert!(domain_matches_allowlist("DOCS.RS", &list));
        assert!(domain_matches_allowlist("doc.rust-lang.org", &list));
        assert!(domain_matches_allowlist("rust-lang.org", &list));
        assert!(!domain_matches_allowlist("evil-docs.rs", &list));
        assert!(!domain_matches_allowlist("example.com", &list));
    }

    #[test]
    fn ssrf_guard_blocks_loopback_private_and_link_local_ips() {
        assert!(is_private_or_local_ip("127.0.0.1".parse().unwrap()));
        assert!(is_private_or_local_ip("192.168.1.8".parse().unwrap()));
        assert!(is_private_or_local_ip("10.0.0.1".parse().unwrap()));
        assert!(is_private_or_local_ip("172.16.0.5".parse().unwrap()));
        assert!(is_private_or_local_ip("169.254.169.254".parse().unwrap()));
        assert!(is_private_or_local_ip("::1".parse().unwrap()));
        assert!(is_private_or_local_ip("fc00::1".parse().unwrap()));
        assert!(!is_private_or_local_ip("1.1.1.1".parse().unwrap()));
        assert!(!is_private_or_local_ip("93.184.216.34".parse().unwrap()));
    }

    #[tokio::test]
    async fn blocks_private_ip_url_before_connecting() {
        let fetcher = HostWebFetcher::new(WebFetchSettings::default()).unwrap();
        let out = fetcher
            .fetch(
                WebFetchArgs {
                    url: "http://127.0.0.1:8000/v1/models".into(),
                    format: "markdown".into(),
                },
                CancellationToken::new(),
            )
            .await;
        assert!(out.is_error);
        assert!(out.llm_output.contains("SSRF protection"));
    }

    #[tokio::test]
    async fn fetches_validated_image_when_vision_enabled_and_rejects_otherwise() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&320u32.to_be_bytes());
        png.extend_from_slice(&200u32.to_be_bytes());
        png.extend_from_slice(&[8, 6, 0, 0, 0, 0, 0, 0, 0]);

        let big_png = crate::images::tests::real_png_bytes(1024, 512, false);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let png_clone = png.clone();
        let big_png_clone = big_png.clone();

        tokio::spawn(async move {
            for _ in 0..5 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut req_buf = [0u8; 1024];
                let n = sock.read(&mut req_buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&req_buf[..n]);
                let (ct, body): (&str, Vec<u8>) = if req.contains("GET /fake.png") {
                    ("image/png", b"not real png bytes".to_vec())
                } else if req.contains("GET /big.png") {
                    ("image/png", big_png_clone.clone())
                } else {
                    ("image/png", png_clone.clone())
                };
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(header.as_bytes()).await;
                let _ = sock.write_all(&body).await;
            }
        });

        // 1. Vision disabled rejects image response cleanly
        let fetcher_off = HostWebFetcher::new(WebFetchSettings {
            allow_private_ips: true,
            vision_enabled: false,
            ..Default::default()
        })
        .unwrap();
        let res_off = fetcher_off
            .fetch(
                WebFetchArgs {
                    url: format!("http://{addr}/logo.png"),
                    format: "markdown".into(),
                },
                CancellationToken::new(),
            )
            .await;
        assert!(res_off.is_error);
        assert!(res_off.attachment.is_none());
        assert!(res_off.llm_output.contains("vision is not enabled"));

        // 2. Vision enabled returns validated attachment
        let fetcher_on = HostWebFetcher::new(WebFetchSettings {
            allow_private_ips: true,
            vision_enabled: true,
            image_limits: ImageLimits {
                max_input_bytes: 4096,
                max_output_bytes: 4096,
                max_dimension: 2048,
            },
            ..Default::default()
        })
        .unwrap();
        let res_on = fetcher_on
            .fetch(
                WebFetchArgs {
                    url: format!("http://{addr}/logo.png"),
                    format: "markdown".into(),
                },
                CancellationToken::new(),
            )
            .await;
        assert!(!res_on.is_error, "{}", res_on.llm_output);
        let att = res_on.attachment.expect("image attachment");
        assert_eq!(att.mime_type, "image/png");
        assert_eq!((att.metadata.width, att.metadata.height), (Some(320), Some(200)));

        // 3. Fake Content-Type: image/png with non-PNG magic bytes is rejected
        let res_fake = fetcher_on
            .fetch(
                WebFetchArgs {
                    url: format!("http://{addr}/fake.png"),
                    format: "markdown".into(),
                },
                CancellationToken::new(),
            )
            .await;
        assert!(res_fake.is_error);
        assert!(res_fake.attachment.is_none());

        // 4. Exceeding max_input_bytes is rejected
        let fetcher_small = HostWebFetcher::new(WebFetchSettings {
            allow_private_ips: true,
            vision_enabled: true,
            image_limits: ImageLimits {
                max_input_bytes: 10,
                max_output_bytes: 10,
                max_dimension: 2048,
            },
            ..Default::default()
        })
        .unwrap();
        let res_big = fetcher_small
            .fetch(
                WebFetchArgs {
                    url: format!("http://{addr}/logo.png"),
                    format: "markdown".into(),
                },
                CancellationToken::new(),
            )
            .await;
        assert!(res_big.is_error);
        assert!(res_big.attachment.is_none());
        assert!(res_big.llm_output.contains("exceeds the maximum allowed input size"));

        // 5. Remote image within max_input_bytes but over max_dimension is auto-resized
        let fetcher_resize = HostWebFetcher::new(WebFetchSettings {
            allow_private_ips: true,
            vision_enabled: true,
            image_limits: ImageLimits {
                max_input_bytes: 5 * 1024 * 1024,
                max_output_bytes: 5 * 1024 * 1024,
                max_dimension: 512,
            },
            ..Default::default()
        })
        .unwrap();
        let res_resized = fetcher_resize
            .fetch(
                WebFetchArgs {
                    url: format!("http://{addr}/big.png"),
                    format: "markdown".into(),
                },
                CancellationToken::new(),
            )
            .await;
        assert!(!res_resized.is_error, "{}", res_resized.llm_output);
        let resized_att = res_resized.attachment.expect("resized image attachment");
        assert_eq!(
            (resized_att.metadata.width, resized_att.metadata.height),
            (Some(512), Some(256))
        );
        assert!(res_resized.summary.contains("resized to"));
    }
}
