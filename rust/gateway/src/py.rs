//! Python semantics the gateway's observable behaviour depends on: `json.dumps` output (both the default
//! `", "`/`": "` + ensure_ascii style used for SSE chunks and logs, and FastAPI's compact style used for
//! HTTP bodies), float `repr`, `str()`/`repr()` of JSON values, truthiness, `str.strip()`, `round()`, and
//! code-point (not byte) string lengths and slices.

use serde_json::Value;

/// Python truthiness of a JSON value (None for a missing key).
pub fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                i != 0
            } else if let Some(u) = n.as_u64() {
                u != 0
            } else {
                n.as_f64().map(|f| f != 0.0).unwrap_or(true)
            }
        }
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `x or y` on JSON values: the first truthy one, else the last.
pub fn or<'a>(a: Option<&'a Value>, b: Option<&'a Value>) -> Option<&'a Value> {
    if truthy(a) {
        a
    } else {
        b
    }
}

/// Python's `str.isspace()` for one character (Unicode White_Space plus the ASCII separators 0x1c-0x1f).
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()` with no arguments.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `len(s)` (code points).
pub fn len(s: &str) -> usize {
    s.chars().count()
}

/// Byte offset of code point `n` (clamped to the end).
fn byte_at(s: &str, n: usize) -> usize {
    s.char_indices().nth(n).map(|(i, _)| i).unwrap_or(s.len())
}

/// `s[start:end]` for non-negative code-point indices.
pub fn slice(s: &str, start: usize, end: usize) -> &str {
    if start >= end {
        return "";
    }
    let a = byte_at(s, start);
    let b = byte_at(s, end);
    &s[a..b.max(a)]
}

/// `s[:n]`.
pub fn head(s: &str, n: usize) -> &str {
    &s[..byte_at(s, n)]
}

/// `s[-n:]` (n > 0).
pub fn tail(s: &str, n: usize) -> &str {
    let l = len(s);
    if l <= n {
        s
    } else {
        &s[byte_at(s, l - n)..]
    }
}

/// `round(x)` -> int (ties to even).
pub fn round_int(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// `round(x, nd)` -> float (correctly rounded, ties to even on the exact binary value, like CPython).
pub fn round_to(x: f64, nd: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.nd$}").parse().unwrap_or(x)
}

/// `repr(float)`.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let e = format!("{x:e}"); // shortest round-trip digits, e.g. "-1.2345e-7"
    let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let (neg, mant) = match mant.strip_prefix('-') {
        Some(m) => (true, m),
        None => (false, mant),
    };
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let decpt = exp + 1;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if decpt > -4 && decpt <= 16 {
        if decpt <= 0 {
            out.push_str("0.");
            out.push_str(&"0".repeat((-decpt) as usize));
            out.push_str(&digits);
        } else if decpt as usize >= digits.len() {
            out.push_str(&digits);
            out.push_str(&"0".repeat(decpt as usize - digits.len()));
            out.push_str(".0");
        } else {
            out.push_str(&digits[..decpt as usize]);
            out.push('.');
            out.push_str(&digits[decpt as usize..]);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let e = decpt - 1;
        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", e.abs()));
    }
    out
}

fn number_repr(n: &serde_json::Number) -> String {
    if n.is_f64() {
        float_repr(n.as_f64().unwrap_or(0.0))
    } else {
        n.to_string()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Style {
    /// `json.dumps(obj)`: `", "` / `": "` separators, ensure_ascii=True (SSE chunks we generate, audit log).
    Default,
    /// FastAPI JSONResponse / httpx: `","` / `":"`, ensure_ascii=False.
    Compact,
}

fn write_json_str(out: &mut String, s: &str, ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ascii && !(' '..='~').contains(&c) => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", u));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(out: &mut String, v: &Value, style: Style) {
    let (item_sep, kv_sep, ascii) = match style {
        Style::Default => (", ", ": ", true),
        Style::Compact => (",", ":", false),
    };
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_f64() {
                let f = n.as_f64().unwrap_or(0.0);
                if f.is_nan() {
                    out.push_str("NaN")
                } else if f.is_infinite() {
                    out.push_str(if f > 0.0 { "Infinity" } else { "-Infinity" })
                } else {
                    out.push_str(&float_repr(f))
                }
            } else {
                out.push_str(&n.to_string())
            }
        }
        Value::String(s) => write_json_str(out, s, ascii),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                write_json(out, x, style);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                write_json_str(out, k, ascii);
                out.push_str(kv_sep);
                write_json(out, x, style);
            }
            out.push('}');
        }
    }
}

pub fn dumps(v: &Value, style: Style) -> String {
    let mut s = String::new();
    write_json(&mut s, v, style);
    s
}

fn printable(c: char) -> bool {
    let u = c as u32;
    if u < 0x20 || u == 0x7f {
        return false;
    }
    if u < 0x7f {
        return true;
    }
    // Non-printable per Python's str.isprintable (Cc, Cf, Zs except ' ', Zl, Zp, Co, Cs): the common ones.
    !matches!(u, 0x80..=0xa0 | 0xad | 0x600..=0x605 | 0x61c | 0x6dd | 0x70f | 0x1680 | 0x180e | 0x2000..=0x200f
        | 0x2028..=0x202f | 0x205f..=0x2064 | 0x2066..=0x206f | 0x3000 | 0xd800..=0xf8ff | 0xfeff
        | 0xfff9..=0xfffb | 0xe0001 | 0xe0020..=0xe007f | 0xf0000..)
}

/// `repr(str)`.
pub fn str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c)
            }
            c if printable(c) => out.push(c),
            c => {
                let u = c as u32;
                if u <= 0xff {
                    out.push_str(&format!("\\x{u:02x}"))
                } else if u <= 0xffff {
                    out.push_str(&format!("\\u{u:04x}"))
                } else {
                    out.push_str(&format!("\\U{u:08x}"))
                }
            }
        }
    }
    out.push(quote);
    out
}

/// `repr()` of a JSON-derived Python object.
pub fn repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => (if *b { "True" } else { "False" }).into(),
        Value::Number(n) => number_repr(n),
        Value::String(s) => str_repr(s),
        Value::Array(a) => format!("[{}]", a.iter().map(repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter().map(|(k, x)| format!("{}: {}", str_repr(k), repr(x))).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// `str()` of a JSON-derived Python object.
pub fn to_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => repr(other),
    }
}

/// `int(x)` for the JSON types (None when Python raises TypeError/ValueError). Big values saturate.
pub fn to_int(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(b) => Some(*b as i64),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i)
            } else if let Some(u) = n.as_u64() {
                Some(i64::try_from(u).unwrap_or(i64::MAX))
            } else {
                let f = n.as_f64()?;
                if f.is_nan() {
                    None
                } else {
                    Some(f.trunc() as i64) // saturating, as min(int(x), cap) would be
                }
            }
        }
        Value::String(s) => parse_int_str(s),
        _ => None,
    }
}

/// `int(str)`: surrounding whitespace, sign, digits with single underscores between them.
fn parse_int_str(s: &str) -> Option<i64> {
    let t = strip(s);
    let (neg, body) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") {
        return None;
    }
    let mut acc: i128 = 0;
    for c in body.chars() {
        if c == '_' {
            continue;
        }
        let d = c.to_digit(10)?;
        acc = (acc * 10 + d as i128).min(i64::MAX as i128 + 1);
    }
    let v = if neg { -acc } else { acc };
    Some(v.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

/// Python `str.lower()` (Unicode lowercase).
pub fn lower(s: &str) -> String {
    s.to_lowercase()
}

/// Header bytes as Starlette sees them (latin-1 decoded).
pub fn latin1(b: &[u8]) -> String {
    b.iter().map(|&c| c as char).collect()
}

/// `urllib.parse.unquote` (UTF-8, errors="replace").
pub fn unquote(s: &str) -> String {
    if !s.contains('%') {
        return s.to_string();
    }
    let mut out = String::new();
    let mut pending: Vec<u8> = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let hex = |c: char| c.to_digit(16).filter(|_| c.is_ascii());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '%' && i + 2 < chars.len() {
            if let (Some(a), Some(b)) = (hex(chars[i + 1]), hex(chars[i + 2])) {
                pending.push((a * 16 + b) as u8);
                i += 3;
                continue;
            }
        }
        if !pending.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending));
            pending.clear();
        }
        out.push(chars[i]);
        i += 1;
    }
    if !pending.is_empty() {
        out.push_str(&String::from_utf8_lossy(&pending));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn floats_like_python() {
        for (x, want) in [
            (0.0, "0.0"), (-0.0, "-0.0"), (1.0, "1.0"), (0.6, "0.6"), (1e-05, "1e-05"), (0.0001, "0.0001"),
            (1e16, "1e+16"), (1e15, "1000000000000000.0"), (123.456, "123.456"), (1.5e-7, "1.5e-07"),
            (1764512345.123456, "1764512345.123456"), (1.2345678901234568e+17, "1.2345678901234568e+17"),
            (1e22, "1e+22"), (2.5e-300, "2.5e-300"),
        ] {
            assert_eq!(float_repr(x), want, "{x}");
        }
    }

    #[test]
    fn rounding_like_python() {
        assert_eq!(round_int(2.5), 2);
        assert_eq!(round_int(3.5), 4);
        assert_eq!(round_int(-0.5), 0);
        assert_eq!(round_to(0.125, 2), 0.12);
        assert_eq!(round_to(0.375, 2), 0.38);
        assert_eq!(round_to(2.675, 2), 2.67); // binary value is below the tie
        assert_eq!(round_to(1.23456, 3), 1.235);
    }

    #[test]
    fn json_like_python() {
        let v = json!({"a": [1, 2.5, "é\u{1F600}\u{7f}\n"], "b": null, "c": true});
        assert_eq!(dumps(&v, Style::Default), "{\"a\": [1, 2.5, \"\\u00e9\\ud83d\\ude00\\u007f\\n\"], \"b\": null, \"c\": true}");
        assert_eq!(dumps(&v, Style::Compact), "{\"a\":[1,2.5,\"é\u{1F600}\u{7f}\\n\"],\"b\":null,\"c\":true}");
    }

    #[test]
    fn str_and_repr_like_python() {
        assert_eq!(to_str(&json!(null)), "None");
        assert_eq!(to_str(&json!([1, "a", {"k": false}])), "[1, 'a', {'k': False}]");
        assert_eq!(to_str(&json!("it's")), "it's");
        assert_eq!(repr(&json!("it's")), "\"it's\"");
        assert_eq!(repr(&json!(1.0)), "1.0");
    }

    #[test]
    fn ints_like_python() {
        assert_eq!(to_int(&json!(" 1_000 ")), Some(1000));
        assert_eq!(to_int(&json!("3.5")), None);
        assert_eq!(to_int(&json!(3.9)), Some(3));
        assert_eq!(to_int(&json!(true)), Some(1));
        assert_eq!(to_int(&json!([1])), None);
        assert_eq!(to_int(&json!("1__0")), None);
    }

    #[test]
    fn strip_and_slices() {
        assert_eq!(strip("\u{1c} a \u{3000}\n"), "a");
        assert_eq!(tail("héllo", 3), "llo");
        assert_eq!(head("héllo", 2), "hé");
        assert_eq!(slice("héllo", 1, 3), "él");
        assert_eq!(unquote("a%20b%C3%A9%ZZ%e2%82"), "a bé%ZZ\u{fffd}");
        assert_eq!(unquote("100%"), "100%");
    }
}
