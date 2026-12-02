//! gateway/policy.toml, read the same way gateway/app.py reads it (required keys fail at startup).

use anyhow::{anyhow, Context};
use serde_json::{Map, Value};

#[derive(Clone, Debug)]
pub struct Limits {
    pub max_request_bytes: i64,
    pub max_message_chars: i64,
    pub max_images_kept: i64,
    pub max_image_bytes: i64,
    pub max_image_pixels: i64,
    pub max_tokens_cap: i64,
    pub default_max_tokens: i64,
    /// The [limits] table as JSON (sent to the sidecar's PIL fallback).
    pub raw: Value,
}

#[derive(Clone, Debug)]
pub struct Policy {
    pub limits: Limits,
    pub concurrent_per_user: i64,
    pub requests_per_5min: i64,
    pub requests_per_day: i64,
    pub moderation_enabled: bool,
    pub fail_closed: bool,
    pub block_input: Vec<String>,
    pub block_output: Vec<String>,
    pub output_check_every_chars: i64,
    pub document_injection_scan: bool,
    pub ocr_max_file_bytes: i64,
    pub ocr_max_pages: i64,
    pub ocr_max_ocr_pages: i64,
    pub ocr_render_long_edge: i64,
    pub ocr_parallel_pages: i64,
    pub ocr_min_text_chars: i64,
    pub audit_dir: String,
    pub hold_s: f64,
    pub standby_note: String,
    pub served_model_name: Value,
    /// [reasoning] and [sampling] as JSON objects (empty when absent), like POLICY.get(..., {}).
    pub reasoning: Map<String, Value>,
    pub sampling: Map<String, Value>,
}

pub fn toml_to_json(v: toml::Value) -> Value {
    match v {
        toml::Value::String(s) => Value::String(s),
        toml::Value::Integer(i) => Value::from(i),
        toml::Value::Float(f) => serde_json::Number::from_f64(f).map(Value::Number).unwrap_or(Value::Null),
        toml::Value::Boolean(b) => Value::Bool(b),
        toml::Value::Datetime(d) => Value::String(d.to_string()),
        toml::Value::Array(a) => Value::Array(a.into_iter().map(toml_to_json).collect()),
        toml::Value::Table(t) => Value::Object(t.into_iter().map(|(k, v)| (k, toml_to_json(v))).collect()),
    }
}

fn section<'a>(root: &'a Value, name: &str) -> anyhow::Result<&'a Value> {
    root.get(name).ok_or_else(|| anyhow!("policy.toml: missing [{name}]"))
}

fn int(sec: &Value, sname: &str, key: &str) -> anyhow::Result<i64> {
    let v = sec.get(key).ok_or_else(|| anyhow!("policy.toml: missing {sname}.{key}"))?;
    v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)).ok_or_else(|| anyhow!("policy.toml: {sname}.{key} must be a number"))
}

fn boolean(sec: &Value, sname: &str, key: &str) -> anyhow::Result<bool> {
    let v = sec.get(key).ok_or_else(|| anyhow!("policy.toml: missing {sname}.{key}"))?;
    Ok(crate::py::truthy(Some(v)))
}

fn strings(sec: &Value, sname: &str, key: &str) -> anyhow::Result<Vec<String>> {
    let v = sec.get(key).and_then(|v| v.as_array()).ok_or_else(|| anyhow!("policy.toml: {sname}.{key} must be a list"))?;
    Ok(v.iter().filter_map(|x| x.as_str().map(String::from)).collect())
}

impl Policy {
    pub fn parse(text: &str) -> anyhow::Result<Policy> {
        let root = toml_to_json(toml::Value::Table(text.parse::<toml::Table>().context("policy.toml")?));
        let lim = section(&root, "limits")?;
        let rl = section(&root, "rate_limit")?;
        let md = section(&root, "moderation")?;
        let ocr = section(&root, "ocr")?;
        let aud = section(&root, "audit")?;
        let empty = Value::Object(Map::new());
        let upg = root.get("upgrade").unwrap_or(&empty);
        let obj = |name: &str| root.get(name).and_then(|v| v.as_object()).cloned().unwrap_or_default();
        Ok(Policy {
            limits: Limits {
                max_request_bytes: int(lim, "limits", "max_request_bytes")?,
                max_message_chars: int(lim, "limits", "max_message_chars")?,
                max_images_kept: int(lim, "limits", "max_images_kept")?,
                max_image_bytes: int(lim, "limits", "max_image_bytes")?,
                max_image_pixels: int(lim, "limits", "max_image_pixels")?,
                max_tokens_cap: int(lim, "limits", "max_tokens_cap")?,
                default_max_tokens: int(lim, "limits", "default_max_tokens")?,
                raw: lim.clone(),
            },
            concurrent_per_user: int(rl, "rate_limit", "concurrent_per_user")?,
            requests_per_5min: int(rl, "rate_limit", "requests_per_5min")?,
            requests_per_day: int(rl, "rate_limit", "requests_per_day")?,
            moderation_enabled: boolean(md, "moderation", "enabled")?,
            fail_closed: boolean(md, "moderation", "fail_closed")?,
            block_input: strings(md, "moderation", "block_input")?,
            block_output: strings(md, "moderation", "block_output")?,
            output_check_every_chars: int(md, "moderation", "output_check_every_chars")?,
            document_injection_scan: boolean(md, "moderation", "document_injection_scan")?,
            ocr_max_file_bytes: int(ocr, "ocr", "max_file_bytes")?,
            ocr_max_pages: int(ocr, "ocr", "max_pages")?,
            ocr_max_ocr_pages: int(ocr, "ocr", "max_ocr_pages")?,
            ocr_render_long_edge: int(ocr, "ocr", "render_long_edge")?,
            ocr_parallel_pages: int(ocr, "ocr", "parallel_pages")?,
            ocr_min_text_chars: int(ocr, "ocr", "min_text_chars")?,
            audit_dir: aud.get("dir").and_then(|v| v.as_str()).ok_or_else(|| anyhow!("policy.toml: audit.dir"))?.to_string(),
            hold_s: upg.get("hold_seconds").and_then(|v| v.as_f64()).unwrap_or(240.0),
            standby_note: upg.get("standby_notice").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            served_model_name: upg.get("served_model_name").cloned().unwrap_or_else(|| Value::from("qwen3.5-9b")),
            reasoning: obj("reasoning"),
            sampling: obj("sampling"),
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn parses_the_live_policy() {
        let p = super::Policy::parse(include_str!("../../../gateway/policy.toml")).unwrap();
        assert_eq!(p.limits.max_images_kept, 2);
        assert!(p.block_input.contains(&"Jailbreak".to_string()));
        assert_eq!(p.sampling["thinking"]["top_k"], 20);
        let keys: Vec<_> = p.sampling["fast"].as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys, ["temperature", "top_p", "top_k", "min_p"]); // file order, as tomllib keeps it
    }
}
