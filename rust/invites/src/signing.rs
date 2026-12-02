//! Byte-compatible reimplementation of itsdangerous 2.x `URLSafeTimedSerializer(secret, salt=...)`
//! with its defaults: `TimestampSigner`, key derivation `django-concat`
//! (`sha1(salt + b"signer" + secret)`), HMAC-SHA1, `.` separator, URL-safe unpadded base64,
//! compact JSON payload, zlib-compressed payload marked by a leading `.` when that is shorter.
//!
//! Decoding mirrors Python's lenient `base64.urlsafe_b64decode` (non-alphabet bytes are skipped,
//! padding ends the input), so any token the Python service accepts is accepted here and vice versa.

use base64::Engine;
use hmac::{Hmac, Mac};
use serde_json::Value;
use sha1::{Digest, Sha1};

use crate::pyjson;

type HmacSha1 = Hmac<Sha1>;

/// Last second `datetime.fromtimestamp` can represent (9999-12-31T23:59:59Z).
const MAX_DATETIME_TS: u64 = 253_402_300_799;

#[derive(Debug, PartialEq)]
pub enum LoadError {
    /// BadSignature / BadTimeSignature / SignatureExpired: the caller treats the cookie as absent.
    Bad,
    /// BadPayload or an error itsdangerous does not wrap: Python lets it propagate (HTTP 500).
    Fatal,
}

pub struct Serializer {
    key: [u8; 20],
}

impl Serializer {
    pub fn new(secret: &str, salt: &str) -> Self {
        let mut h = Sha1::new();
        h.update(salt.as_bytes());
        h.update(b"signer");
        h.update(secret.as_bytes());
        Serializer { key: h.finalize().into() }
    }

    fn signature(&self, value: &[u8]) -> Vec<u8> {
        let mut mac = HmacSha1::new_from_slice(&self.key).expect("hmac accepts any key length");
        mac.update(value);
        mac.finalize().into_bytes().to_vec()
    }

    /// `serializer.dumps(obj)` signed at `now` (seconds since the epoch).
    pub fn dumps(&self, obj: &Value, now: u64) -> String {
        let json = pyjson::dumps(obj, pyjson::Style::Compact).into_bytes();
        let compressed = zlib_compress(&json);
        let payload = if compressed.len() + 1 < json.len() {
            format!(".{}", b64encode(&compressed))
        } else {
            b64encode(&json)
        };
        let value = format!("{payload}.{}", b64encode(&int_to_bytes(now)));
        let sig = b64encode(&self.signature(value.as_bytes()));
        format!("{value}.{sig}")
    }

    /// `serializer.loads(s, max_age=max_age)` evaluated at `now`.
    pub fn loads(&self, s: &[u8], max_age: u64, now: u64) -> Result<Value, LoadError> {
        // Signer.unsign
        let dot = rfind(s, b'.').ok_or(LoadError::Bad)?;
        let (value, sig) = (&s[..dot], &s[dot + 1..]);
        let sig = b64decode(sig).ok_or(LoadError::Bad)?;
        let expected = self.signature(value);
        if !constant_time_eq(&sig, &expected) {
            return Err(LoadError::Bad);
        }
        // TimestampSigner.unsign
        let dot = rfind(value, b'.').ok_or(LoadError::Bad)?;
        let (payload, ts) = (&value[..dot], &value[dot + 1..]);
        let ts = b64decode(ts).ok_or(LoadError::Bad)?;
        if ts.len() > 8 {
            return Err(LoadError::Bad);
        }
        let ts = ts.iter().fold(0u64, |acc, b| (acc << 8) | *b as u64);
        let age = now as i128 - ts as i128;
        if age > max_age as i128 {
            return Err(LoadError::Bad);
        }
        if age < 0 {
            // SignatureExpired(date_signed=datetime.fromtimestamp(ts)) itself raises past year 9999.
            return Err(if ts > MAX_DATETIME_TS { LoadError::Fatal } else { LoadError::Bad });
        }
        // URLSafeSerializerMixin.load_payload: errors here are BadPayload, which Python doesn't catch.
        let (payload, decompress) = match payload.strip_prefix(b".") {
            Some(p) => (p, true),
            None => (payload, false),
        };
        let mut json = b64decode(payload).ok_or(LoadError::Fatal)?;
        if decompress {
            json = zlib_decompress(&json).ok_or(LoadError::Fatal)?;
        }
        let text = String::from_utf8(json).map_err(|_| LoadError::Fatal)?;
        serde_json::from_str(&text).map_err(|_| LoadError::Fatal)
    }
}

fn rfind(s: &[u8], b: u8) -> Option<usize> {
    s.iter().rposition(|x| *x == b)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    use subtle::ConstantTimeEq;
    a.len() == b.len() && bool::from(a.ct_eq(b))
}

/// `itsdangerous.encoding.int_to_bytes`: big-endian, leading zero bytes stripped.
fn int_to_bytes(n: u64) -> Vec<u8> {
    let b = n.to_be_bytes();
    let first = b.iter().position(|x| *x != 0).unwrap_or(8);
    b[first..].to_vec()
}

pub fn b64encode(b: &[u8]) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(b)
}

/// `itsdangerous.encoding.base64_decode`: pad to a multiple of 4, then
/// `base64.urlsafe_b64decode`, i.e. `binascii.a2b_base64(strict_mode=False)` after mapping
/// `-_` to `+/`. `None` where Python raises `binascii.Error`.
pub fn b64decode(input: &[u8]) -> Option<Vec<u8>> {
    let pad = (4 - input.len() % 4) % 4;
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let (mut quad_pos, mut pads, mut left) = (0u8, 0u8, 0u8);
    for &ch in input.iter().chain(std::iter::repeat_n(&b'=', pad)) {
        if ch == b'=' {
            if quad_pos >= 2 {
                pads += 1;
                if quad_pos + pads >= 4 {
                    return Some(out);
                }
            }
            continue;
        }
        let v = match ch {
            b'A'..=b'Z' => ch - b'A',
            b'a'..=b'z' => ch - b'a' + 26,
            b'0'..=b'9' => ch - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => continue,
        };
        pads = 0;
        match quad_pos {
            0 => {
                quad_pos = 1;
                left = v;
            }
            1 => {
                quad_pos = 2;
                out.push((left << 2) | (v >> 4));
                left = v & 0x0f;
            }
            2 => {
                quad_pos = 3;
                out.push((left << 4) | (v >> 2));
                left = v & 0x03;
            }
            _ => {
                quad_pos = 0;
                out.push((left << 6) | v);
                left = 0;
            }
        }
    }
    if quad_pos != 0 {
        return None;
    }
    Some(out)
}

fn zlib_compress(data: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    let _ = e.write_all(data);
    e.finish().unwrap_or_default()
}

/// `zlib.decompress(data)`: one complete zlib stream; bytes after its end are ignored.
pub fn zlib_decompress(data: &[u8]) -> Option<Vec<u8>> {
    let mut d = flate2::Decompress::new(true);
    let mut out = Vec::with_capacity(data.len() * 4 + 64);
    loop {
        let before_in = d.total_in();
        let before_out = d.total_out();
        let status = d.decompress_vec(&data[before_in as usize..], &mut out, flate2::FlushDecompress::Finish).ok()?;
        match status {
            flate2::Status::StreamEnd => return Some(out),
            _ => {
                if out.len() == out.capacity() {
                    out.reserve(out.capacity().max(1024));
                } else if d.total_in() == before_in && d.total_out() == before_out {
                    return None; // truncated stream
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SECRET: &str = "test-secret-ключ";
    const SALT: &str = "llm-invite-v1";
    const T: u64 = 1764460800;

    /// Produced by itsdangerous 2.2.0 (envs/webui) with the same secret and salt and
    /// `TimestampSigner.get_timestamp` pinned (see the crate's parity/README notes).
    const PY_VECTORS: &[(&str, u64, &str)] = &[
        ("\"Xy9_k-3aBcDeFgHiJkLmNo\"", T, "Ilh5OV9rLTNhQmNEZUZnSGlKa0xtTm8i.aSuJAA.U-fwlZIjvWhP4qS4cldzdQ_AC8M"),
        (
            "\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"",
            T,
            ".eJxTSqQAKAEA1NwXAQ.aSuJAA.OcjKEff27IhEjgA8e0obnTUiGmI",
        ),
        ("\"héllo ünïcode ✓\"", T, "ImjDqWxsbyDDvG7Dr2NvZGUg4pyTIg.aSuJAA.LQMyNs8djL12o28gWA3hVmZEOGQ"),
        ("12345", 1, "MTIzNDU.AQ.G_hKo10McdGRVsC74CbyYGCwwEc"),
        ("null", T, "bnVsbA.aSuJAA.qZ2L09hPcvl_bD1k3AZ4JeGXDaw"),
        ("{\"k\":[1,2.5]}", T, "eyJrIjpbMSwyLjVdfQ.aSuJAA.Okdz1vT0HY7tuyTkcqOL4bhV5a8"),
    ];

    #[test]
    fn verifies_python_tokens() {
        let s = Serializer::new(SECRET, SALT);
        for (obj, ts, tok) in PY_VECTORS {
            let want: Value = serde_json::from_str(obj).unwrap();
            assert_eq!(s.loads(tok.as_bytes(), 3600, ts + 10), Ok(want), "{tok}");
        }
    }

    #[test]
    fn dumps_is_byte_identical_to_python() {
        let s = Serializer::new(SECRET, SALT);
        for (obj, ts, tok) in PY_VECTORS {
            if tok.starts_with('.') {
                continue; // zlib output bytes may differ from CPython's zlib (still valid, see below)
            }
            let v: Value = serde_json::from_str(obj).unwrap();
            assert_eq!(&s.dumps(&v, *ts), tok);
        }
    }

    #[test]
    fn compressed_roundtrip() {
        let s = Serializer::new(SECRET, SALT);
        let v = json!("a".repeat(60));
        let tok = s.dumps(&v, T);
        assert!(tok.starts_with('.'));
        assert_eq!(s.loads(tok.as_bytes(), 3600, T), Ok(v));
    }

    #[test]
    fn rejects_tampering_expiry_and_other_keys() {
        let s = Serializer::new(SECRET, SALT);
        let tok = PY_VECTORS[0].2;
        assert_eq!(s.loads(tok.as_bytes(), 3600, T + 3600), Ok(json!("Xy9_k-3aBcDeFgHiJkLmNo")));
        assert_eq!(s.loads(tok.as_bytes(), 3600, T + 3601), Err(LoadError::Bad));
        assert_eq!(s.loads(tok.as_bytes(), 3600, T - 1), Err(LoadError::Bad)); // age < 0
        let mut bad = tok.to_string();
        bad.replace_range(0..1, "J");
        assert_eq!(s.loads(bad.as_bytes(), 3600, T), Err(LoadError::Bad));
        assert_eq!(Serializer::new("other", SALT).loads(tok.as_bytes(), 3600, T), Err(LoadError::Bad));
        assert_eq!(Serializer::new(SECRET, "other-salt").loads(tok.as_bytes(), 3600, T), Err(LoadError::Bad));
        assert_eq!(s.loads(b"nodots", 3600, T), Err(LoadError::Bad));
        assert_eq!(s.loads(b"", 3600, T), Err(LoadError::Bad));
        // Python's lenient base64: junk characters inside the signature are skipped.
        let (head, sig) = tok.rsplit_once('.').unwrap();
        let junk = format!("{head}.{}!!{}", &sig[..5], &sig[5..]);
        assert_eq!(s.loads(junk.as_bytes(), 3600, T), Ok(json!("Xy9_k-3aBcDeFgHiJkLmNo")));
    }

    #[test]
    fn signed_but_undecodable_payload_is_fatal() {
        let s = Serializer::new(SECRET, SALT);
        let value = format!("{}.{}", b64encode(b"\xff\xfe"), b64encode(&int_to_bytes(T)));
        let tok = format!("{value}.{}", b64encode(&s.signature(value.as_bytes())));
        assert_eq!(s.loads(tok.as_bytes(), 3600, T), Err(LoadError::Fatal));
        let value = format!("{}.{}", b64encode(b"\"x\""), b64encode(&int_to_bytes(MAX_DATETIME_TS + 1)));
        let tok = format!("{value}.{}", b64encode(&s.signature(value.as_bytes())));
        assert_eq!(s.loads(tok.as_bytes(), 3600, T), Err(LoadError::Fatal));
    }

    #[test]
    fn lenient_base64_like_binascii() {
        assert_eq!(b64decode(b"aGk"), Some(b"hi".to_vec()));
        assert_eq!(b64decode(b"aGk="), Some(b"hi".to_vec()));
        assert_eq!(b64decode(b"aG*k"), None); // padding is computed before junk is dropped
        assert_eq!(b64decode(b"aG*k="), Some(b"hi".to_vec()));
        assert_eq!(b64decode(b"aGk=junk"), Some(b"hi".to_vec())); // input after padding is ignored
        assert_eq!(b64decode(b"a"), None); // 1 char beyond a multiple of 4
        assert_eq!(b64decode(b"a==="), None);
        assert_eq!(b64decode(b""), Some(vec![]));
        assert_eq!(b64decode(b"-_-_"), Some(vec![0xfb, 0xff, 0xbf]));
        assert_eq!(b64decode(b"+/+/"), Some(vec![0xfb, 0xff, 0xbf]));
        assert_eq!(int_to_bytes(0), Vec::<u8>::new());
        assert_eq!(int_to_bytes(T), vec![0x69, 0x2b, 0x89, 0x00]);
    }
}
