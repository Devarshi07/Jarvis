//! The Open WebUI client: what the Python service gets from its shared `httpx.AsyncClient`
//! (base URL, 60 s timeouts, no redirects followed, httpx's default request headers, transparent
//! gzip/deflate/br/zstd decoding) and Starlette's re-encoding of the response for pass-through.

use std::io::Read;
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;

use crate::Fail;

/// Headers the Python service drops in both directions (`HOP_HEADERS`).
pub const HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "upgrade",
    "host",
    "content-length",
    "content-encoding",
    "proxy-authorization",
    "proxy-authenticate",
];

/// httpx's `Accept-Encoding` with brotli and zstandard installed (as in envs/webui).
const ACCEPT_ENCODING: &str = "gzip, deflate, br, zstd";
const USER_AGENT: &str = concat!("llm-invites/", env!("CARGO_PKG_VERSION"));

pub struct Upstream {
    client: reqwest::Client,
    /// `OPENWEBUI_URL` with the trailing slash httpx enforces on a base URL.
    base: String,
}

pub enum Payload {
    None,
    Bytes(Vec<u8>),
    /// httpx `json=`: compact, `ensure_ascii=False`.
    Json(serde_json::Value),
}

pub struct UpResponse {
    pub status: u16,
    /// Raw header list (lower-case names), in the order received per name.
    pub headers: Vec<(String, Vec<u8>)>,
    /// Body after content-encoding decoding, like httpx's `response.content`.
    pub body: Vec<u8>,
}

impl UpResponse {
    /// httpx `headers.get(name)`: multiple values joined with ", ".
    pub fn header(&self, name: &str) -> Option<Vec<u8>> {
        let vals: Vec<&[u8]> = self.headers.iter().filter(|(k, _)| k == name).map(|(_, v)| v.as_slice()).collect();
        if vals.is_empty() {
            None
        } else {
            Some(vals.join(&b", "[..]))
        }
    }

    /// httpx `response.json()`; `None` where Python raises.
    pub fn json(&self) -> Option<serde_json::Value> {
        crate::pyjson::loads_bytes(&self.body)
    }
}

impl Upstream {
    pub fn new(base_url: &str) -> anyhow::Result<Self> {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(60))
            .read_timeout(Duration::from_secs(60))
            .pool_max_idle_per_host(20)
            .build()?;
        let mut base = base_url.to_string();
        if !base.ends_with('/') {
            base.push('/');
        }
        Ok(Upstream { client, base })
    }

    /// One request, `headers` given as (lower-case name, Latin-1 value) pairs that override httpx's
    /// defaults. Header values httpx could not encode as ASCII fail like Python (HTTP 500).
    pub async fn send(
        &self,
        method: Method,
        path: &str,
        headers: &[(String, String)],
        payload: Payload,
    ) -> Result<UpResponse, Fail> {
        let url = format!("{}{}", self.base, path.trim_start_matches('/'));
        let mut map = HeaderMap::new();
        map.insert("accept", HeaderValue::from_static("*/*"));
        map.insert("accept-encoding", HeaderValue::from_static(ACCEPT_ENCODING));
        map.insert("user-agent", HeaderValue::from_static(USER_AGENT));
        let body = match payload {
            Payload::None => None,
            Payload::Bytes(b) => Some(b),
            Payload::Json(v) => {
                map.insert("content-type", HeaderValue::from_static("application/json"));
                Some(crate::pyjson::dumps(&v, crate::pyjson::Style::Compact).into_bytes())
            }
        };
        for (k, v) in headers {
            if !v.is_ascii() {
                return Err(Fail::internal(format!("non-ASCII value in request header {k}")));
            }
            let name = HeaderName::from_bytes(k.as_bytes()).map_err(|e| Fail::internal(e.to_string()))?;
            let value = HeaderValue::from_bytes(v.as_bytes()).map_err(|e| Fail::internal(e.to_string()))?;
            map.insert(name, value);
        }
        // httpx sends Content-Length on every POST, `0` included (hyper omits a zero one).
        let body = match body {
            None if matches!(method, Method::POST | Method::PUT | Method::PATCH) => Some(Vec::new()),
            b => b,
        };
        if let Some(b) = &body {
            map.insert("content-length", HeaderValue::from(b.len()));
        }
        let mut req = self.client.request(method.clone(), &url).headers(map);
        if let Some(b) = body {
            req = req.body(b);
        }
        let resp = req.send().await.map_err(|e| Fail::internal(format!("upstream {path}: {e}")))?;
        let status = resp.status().as_u16();
        let headers: Vec<(String, Vec<u8>)> =
            resp.headers().iter().map(|(k, v)| (k.as_str().to_string(), v.as_bytes().to_vec())).collect();
        let raw = resp.bytes().await.map_err(|e| Fail::internal(format!("upstream {path} body: {e}")))?;
        let encodings: Vec<String> = headers
            .iter()
            .filter(|(k, _)| k == "content-encoding")
            .flat_map(|(_, v)| crate::web::latin1(v).split(',').map(|s| s.trim().to_ascii_lowercase()).collect::<Vec<_>>())
            .collect();
        let body = decode_body(raw.to_vec(), &encodings).ok_or_else(|| Fail::internal(format!("upstream {path}: bad content-encoding")))?;
        Ok(UpResponse { status, headers, body })
    }
}

/// httpx's decoders: unknown codings are ignored, known ones undone in reverse order.
fn decode_body(mut body: Vec<u8>, encodings: &[String]) -> Option<Vec<u8>> {
    for enc in encodings.iter().rev() {
        if body.is_empty() {
            return Some(body);
        }
        body = match enc.as_str() {
            "gzip" => read_all(flate2::read::GzDecoder::new(&body[..]))?,
            "deflate" => read_all(flate2::read::ZlibDecoder::new(&body[..]))
                .or_else(|| read_all(flate2::read::DeflateDecoder::new(&body[..])))?,
            "br" => read_all(brotli_decompressor::Decompressor::new(&body[..], 4096))?,
            "zstd" => {
                let mut input = &body[..];
                let mut out = Vec::new();
                while !input.is_empty() {
                    let mut dec = ruzstd::decoding::StreamingDecoder::new(&mut input).ok()?;
                    dec.read_to_end(&mut out).ok()?;
                }
                out
            }
            _ => body,
        };
    }
    Some(body)
}

fn read_all(mut r: impl Read) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    r.read_to_end(&mut out).ok()?;
    Some(out)
}

/// `passthrough(r, body)`: status, `media_type=r.headers.get("content-type")` (with Starlette's
/// `; charset=utf-8` for text/* types), a fresh content-length, then every other non-hop header.
/// Header values are re-encoded the way httpx decodes them and Starlette encodes them.
pub fn passthrough(r: &UpResponse, body: Option<Vec<u8>>) -> Result<Response, Fail> {
    let headers = reencode_headers(&r.headers)?;
    let body = body.unwrap_or_else(|| r.body.clone());
    let status = StatusCode::from_u16(r.status).map_err(|e| Fail::internal(e.to_string()))?;
    let mut builder = Response::builder().status(status);
    let ct: Vec<&[u8]> = headers.iter().filter(|(k, _)| k == "content-type").map(|(_, v)| v.as_slice()).collect();
    if !(r.status < 200 || r.status == 204 || r.status == 304) {
        builder = builder.header("content-length", body.len());
    }
    if !ct.is_empty() {
        let mut ct = ct.join(&b", "[..]);
        if ct.starts_with(b"text/") && !crate::web::latin1(&ct).to_lowercase().contains("charset=") {
            ct.extend_from_slice(b"; charset=utf-8");
        }
        builder = builder.header("content-type", HeaderValue::from_bytes(&ct).map_err(|e| Fail::internal(e.to_string()))?);
    }
    for (k, v) in &headers {
        if HOP_HEADERS.contains(&k.as_str()) || k == "content-type" {
            continue;
        }
        builder = builder.header(k.as_str(), HeaderValue::from_bytes(v).map_err(|e| Fail::internal(e.to_string()))?);
    }
    builder.body(Body::from(body)).map_err(|e| Fail::internal(e.to_string()))
}

/// httpx picks one encoding for the whole header block (ascii, else utf-8, else latin-1) and
/// Starlette writes values back as latin-1: UTF-8 values are transcoded, and characters beyond
/// U+00FF make Python raise.
fn reencode_headers(h: &[(String, Vec<u8>)]) -> Result<Vec<(String, Vec<u8>)>, Fail> {
    if h.iter().all(|(_, v)| v.is_ascii()) {
        return Ok(h.to_vec());
    }
    if !h.iter().all(|(_, v)| std::str::from_utf8(v).is_ok()) {
        return Ok(h.to_vec());
    }
    h.iter()
        .map(|(k, v)| {
            let s = std::str::from_utf8(v).unwrap_or_default();
            let bytes: Option<Vec<u8>> = s.chars().map(|c| u8::try_from(c as u32).ok()).collect();
            bytes.map(|b| (k.clone(), b)).ok_or_else(|| Fail::internal(format!("header {k} not latin-1 encodable")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn decodes_like_httpx() {
        let plain = b"{\"hello\": \"world\"}".to_vec();
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gz.write_all(&plain).unwrap();
        let gz = gz.finish().unwrap();
        assert_eq!(decode_body(gz.clone(), &["gzip".into()]), Some(plain.clone()));
        let mut zl = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        zl.write_all(&plain).unwrap();
        assert_eq!(decode_body(zl.finish().unwrap(), &["deflate".into()]), Some(plain.clone()));
        let mut raw = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        raw.write_all(&plain).unwrap();
        assert_eq!(decode_body(raw.finish().unwrap(), &["deflate".into()]), Some(plain.clone()));
        // unknown codings are skipped, known ones undone last-first
        assert_eq!(decode_body(gz.clone(), &["gzip".into(), "x-custom".into()]), Some(plain.clone()));
        assert_eq!(decode_body(plain.clone(), &["identity".into()]), Some(plain.clone()));
        assert_eq!(decode_body(b"not gzip".to_vec(), &["gzip".into()]), None);
        assert_eq!(decode_body(Vec::new(), &["gzip".into()]), Some(Vec::new()));
    }

    #[test]
    fn header_reencoding() {
        let ascii = vec![("x".to_string(), b"abc".to_vec())];
        assert_eq!(reencode_headers(&ascii).unwrap(), ascii);
        let utf8 = vec![("x".to_string(), "é".as_bytes().to_vec())];
        assert_eq!(reencode_headers(&utf8).unwrap(), vec![("x".to_string(), vec![0xe9])]);
        let latin = vec![("x".to_string(), vec![0xe9, 0x41])];
        assert_eq!(reencode_headers(&latin).unwrap(), latin);
        assert!(reencode_headers(&[("x".to_string(), "✓".as_bytes().to_vec())]).is_err());
    }
}
