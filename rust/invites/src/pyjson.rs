//! Python-compatible JSON and value semantics.
//!
//! The Python gateway serialises JSON three different ways (Starlette's compact `JSONResponse`,
//! `json.dumps(data)` with default separators and `ensure_ascii=True` for the rewritten
//! `/api/config`, and itsdangerous' compact form for the cookie payload), parses request bodies with
//! `json.loads(bytes)` and coerces values with `int()` / `str()`. These helpers reproduce those
//! byte-for-byte for every value `serde_json` can represent.

use serde_json::Value;

// ------------------------------------------------------------------ dumps

/// Which `json.dumps` flavour to reproduce.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Style {
    /// `separators=(",", ":"), ensure_ascii=False` (Starlette JSONResponse, httpx `json=`, itsdangerous).
    Compact,
    /// `json.dumps(obj)` defaults: `", "` / `": "` separators, `ensure_ascii=True`.
    Default,
}

pub fn dumps(v: &Value, style: Style) -> String {
    let mut out = String::new();
    write_value(&mut out, v, style);
    out
}

fn write_value(out: &mut String, v: &Value, style: Style) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => write_number(out, n),
        Value::String(s) => write_str(out, s, style == Style::Default),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(if style == Style::Compact { "," } else { ", " });
                }
                write_value(out, x, style);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(if style == Style::Compact { "," } else { ", " });
                }
                write_str(out, k, style == Style::Default);
                out.push_str(if style == Style::Compact { ":" } else { ": " });
                write_value(out, x, style);
            }
            out.push('}');
        }
    }
}

fn write_number(out: &mut String, n: &serde_json::Number) {
    if let Some(i) = n.as_i64() {
        out.push_str(&i.to_string());
    } else if let Some(u) = n.as_u64() {
        out.push_str(&u.to_string());
    } else {
        out.push_str(&float_repr(n.as_f64().unwrap_or(f64::NAN)));
    }
}

/// `json.encoder.encode_basestring[_ascii]`.
fn write_str(out: &mut String, s: &str, ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ascii && (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", unit));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `repr(float)` (shortest round-trip digits, `'r'` format rules).
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let neg = f.is_sign_negative();
    let mut buf = ryu::Buffer::new();
    let s = buf.format_finite(f.abs());
    let (mant, exp) = match s.find(['e', 'E']) {
        Some(i) => (&s[..i], s[i + 1..].parse::<i32>().unwrap_or(0)),
        None => (s, 0),
    };
    let (ip, fp) = mant.split_once('.').unwrap_or((mant, ""));
    let all: String = format!("{ip}{fp}");
    let mut decpt = ip.len() as i32 + exp;
    let trimmed_lead = all.trim_start_matches('0');
    decpt -= (all.len() - trimmed_lead.len()) as i32;
    let digits = trimmed_lead.trim_end_matches('0');
    let sign = if neg { "-" } else { "" };
    if digits.is_empty() {
        return format!("{sign}0.0");
    }
    let n = digits.len() as i32;
    let body = if -4 < decpt && decpt <= 16 {
        if decpt <= 0 {
            format!("0.{}{}", "0".repeat((-decpt) as usize), digits)
        } else if decpt >= n {
            format!("{}{}.0", digits, "0".repeat((decpt - n) as usize))
        } else {
            format!("{}.{}", &digits[..decpt as usize], &digits[decpt as usize..])
        }
    } else {
        let e = decpt - 1;
        let m = if n > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.to_string() };
        format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
    };
    format!("{sign}{body}")
}

// ------------------------------------------------------------------ loads

/// `json.loads(bytes)`: the encoding is detected like `json.detect_encoding` (UTF-8 with optional
/// BOM, UTF-16/32 by BOM or NUL pattern). `None` where Python raises a ValueError.
pub fn loads_bytes(b: &[u8]) -> Option<Value> {
    let text = decode_json_bytes(b)?;
    serde_json::from_str(&text).ok()
}

fn decode_json_bytes(b: &[u8]) -> Option<String> {
    let starts = |p: &[u8]| b.starts_with(p);
    if starts(&[0, 0, 0xFE, 0xFF]) {
        return decode_utf32(&b[4..], true);
    }
    if starts(&[0xFF, 0xFE, 0, 0]) {
        return decode_utf32(&b[4..], false);
    }
    if starts(&[0xFE, 0xFF]) {
        return decode_utf16(&b[2..], true);
    }
    if starts(&[0xFF, 0xFE]) {
        return decode_utf16(&b[2..], false);
    }
    if starts(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8(b[3..].to_vec()).ok();
    }
    if b.len() >= 4 {
        if b[0] == 0 {
            return if b[1] != 0 { decode_utf16(b, true) } else { decode_utf32(b, true) };
        }
        if b[1] == 0 {
            return if b[2] != 0 || b[3] != 0 { decode_utf16(b, false) } else { decode_utf32(b, false) };
        }
    } else if b.len() == 2 {
        if b[0] == 0 {
            return decode_utf16(b, true);
        }
        if b[1] == 0 {
            return decode_utf16(b, false);
        }
    }
    String::from_utf8(b.to_vec()).ok()
}

fn decode_utf16(b: &[u8], be: bool) -> Option<String> {
    if !b.len().is_multiple_of(2) {
        return None;
    }
    let units = b.chunks(2).map(|c| if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) });
    char::decode_utf16(units).collect::<Result<String, _>>().ok()
}

fn decode_utf32(b: &[u8], be: bool) -> Option<String> {
    if !b.len().is_multiple_of(4) {
        return None;
    }
    b.chunks(4)
        .map(|c| {
            let a = [c[0], c[1], c[2], c[3]];
            char::from_u32(if be { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) })
        })
        .collect()
}

// ------------------------------------------------------------------ Python value semantics

/// `bool(v)`.
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

/// `str(v)` for a value that came out of `json.loads`.
pub fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// `repr(v)` for a value that came out of `json.loads`.
pub fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else {
                float_repr(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        Value::String(s) => str_repr(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter().map(|(k, x)| format!("{}: {}", str_repr(k), py_repr(x))).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// `repr(str)`. Printability follows `str.isprintable()` for Latin-1 and the common
/// format/separator ranges; unassigned code points are treated as printable (see report).
pub fn str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        let u = c as u32;
        match c {
            c if c == quote || c == '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ if u < 0x20 || u == 0x7f => out.push_str(&format!("\\x{u:02x}")),
            _ if u < 0x7f => out.push(c),
            _ if is_printable(c) => out.push(c),
            _ if u <= 0xff => out.push_str(&format!("\\x{u:02x}")),
            _ if u <= 0xffff => out.push_str(&format!("\\u{u:04x}")),
            _ => out.push_str(&format!("\\U{u:08x}")),
        }
    }
    out.push(quote);
    out
}

fn is_printable(c: char) -> bool {
    let u = c as u32;
    !matches!(u,
        0x80..=0xa0 | 0xad | 0x1680 | 0x180e | 0x2000..=0x200f | 0x2028..=0x202f | 0x205f..=0x2064
        | 0x2066..=0x206f | 0x3000 | 0xd800..=0xf8ff | 0xfeff | 0xfff9..=0xfffb
        | 0xe0001 | 0xe0020..=0xe007f | 0xf0000..=0x10ffff)
}

/// Result of Python's `int(v)`.
#[derive(Debug, PartialEq)]
pub enum PyInt {
    /// Fits in an i128.
    Small(i128),
    /// A valid Python int too large for i128 (only ever compared against small ranges).
    Big { negative: bool },
}

impl PyInt {
    pub fn in_range(&self, lo: i128, hi: i128) -> Option<i128> {
        match self {
            PyInt::Small(n) if *n >= lo && *n <= hi => Some(*n),
            _ => None,
        }
    }
}

/// `int(v)`: `None` where Python raises (TypeError / ValueError / OverflowError → HTTP 500).
pub fn py_int(v: &Value) -> Option<PyInt> {
    match v {
        Value::Bool(b) => Some(PyInt::Small(*b as i128)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(PyInt::Small(i as i128))
            } else if let Some(u) = n.as_u64() {
                Some(PyInt::Small(u as i128))
            } else {
                let f = n.as_f64()?;
                if !f.is_finite() {
                    return None;
                }
                let t = f.trunc();
                if t.abs() < 1e38 {
                    Some(PyInt::Small(t as i128))
                } else {
                    Some(PyInt::Big { negative: t < 0.0 })
                }
            }
        }
        Value::String(s) => parse_int_str(s),
        _ => None,
    }
}

/// `int(str)` in base 10: surrounding whitespace, a sign, digits with single underscores between
/// them, and Python's 4300-digit limit.
fn parse_int_str(s: &str) -> Option<PyInt> {
    let t = py_strip(s);
    let (negative, body) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") {
        return None;
    }
    let mut digits = String::new();
    for c in body.chars() {
        if c == '_' {
            continue;
        }
        digits.push(char::from_digit(c.to_digit(10)?, 10)?);
    }
    let significant = digits.trim_start_matches('0');
    if digits.len() > 4300 {
        return None;
    }
    if significant.len() > 37 {
        return Some(PyInt::Big { negative });
    }
    let n: i128 = if significant.is_empty() { 0 } else { significant.parse().ok()? };
    Some(PyInt::Small(if negative { -n } else { n }))
}

/// Python's `str.isspace()` for the characters a Latin-1 header or a JSON string can contain.
pub fn py_isspace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\x0b' | '\x0c' | '\r' | '\x1c'..='\x1f' | ' ' | '\u{85}' | '\u{a0}')
        || (c as u32 > 0xff && c.is_whitespace())
}

/// `str.strip()`.
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn float_repr_matches_python() {
        let cases = [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (2.5, "2.5"),
            (-0.0, "-0.0"),
            (0.0, "0.0"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1234567890123456.0, "1234567890123456.0"),
            (1.5e16, "1.5e+16"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.2345e-7, "1.2345e-07"),
            (1e100, "1e+100"),
            (123.456, "123.456"),
            (-3.75, "-3.75"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (100.0, "100.0"),
            (0.3, "0.3"),
            (1.0 / 3.0, "0.3333333333333333"),
        ];
        for (f, want) in cases {
            assert_eq!(float_repr(f), want, "{f:e}");
        }
    }

    #[test]
    fn dumps_styles() {
        let v = json!({"a": [1, 2.5, null, true], "é": "x\"\\\n\u{1}\u{7f}✓😀", "n": {}});
        assert_eq!(
            dumps(&v, Style::Compact),
            "{\"a\":[1,2.5,null,true],\"é\":\"x\\\"\\\\\\n\\u0001\u{7f}✓😀\",\"n\":{}}"
        );
        assert_eq!(
            dumps(&v, Style::Default),
            "{\"a\": [1, 2.5, null, true], \"\\u00e9\": \"x\\\"\\\\\\n\\u0001\\u007f\\u2713\\ud83d\\ude00\", \"n\": {}}"
        );
    }

    #[test]
    fn loads_encodings() {
        assert_eq!(loads_bytes(b"{\"a\":1}"), Some(json!({"a": 1})));
        assert_eq!(loads_bytes(b"\xef\xbb\xbf[1]"), Some(json!([1])));
        let u16le: Vec<u8> = "{\"a\":\"\u{e9}\"}".encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
        assert_eq!(loads_bytes(&u16le), Some(json!({"a": "é"})));
        let u16be: Vec<u8> = "[2]".encode_utf16().flat_map(|u| u.to_be_bytes()).collect();
        assert_eq!(loads_bytes(&u16be), Some(json!([2])));
        let u32le: Vec<u8> = "[3]".chars().flat_map(|c| (c as u32).to_le_bytes()).collect();
        assert_eq!(loads_bytes(&u32le), Some(json!([3])));
        assert_eq!(loads_bytes(b""), None);
        assert_eq!(loads_bytes(b"\xff\xfe\xfd"), None);
        assert_eq!(loads_bytes(b"{bad"), None);
    }

    #[test]
    fn repr_and_str() {
        assert_eq!(py_str(&json!("plain")), "plain");
        assert_eq!(py_str(&json!(null)), "None");
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!(5)), "5");
        assert_eq!(py_str(&json!(2.0)), "2.0");
        assert_eq!(py_str(&json!(["a", 1, {"k": "it's"}])), "['a', 1, {'k': \"it's\"}]");
        assert_eq!(str_repr("a'b\"c\\\n\u{1}é\u{a0}\u{2028}"), "'a\\'b\"c\\\\\\n\\x01é\\xa0\\u2028'");
    }

    #[test]
    fn int_coercion() {
        assert_eq!(py_int(&json!(5)), Some(PyInt::Small(5)));
        assert_eq!(py_int(&json!(2.9)), Some(PyInt::Small(2)));
        assert_eq!(py_int(&json!(-2.9)), Some(PyInt::Small(-2)));
        assert_eq!(py_int(&json!(true)), Some(PyInt::Small(1)));
        assert_eq!(py_int(&json!(" 1_0 ")), Some(PyInt::Small(10)));
        assert_eq!(py_int(&json!("+7")), Some(PyInt::Small(7)));
        assert_eq!(py_int(&json!("-0012")), Some(PyInt::Small(-12)));
        assert_eq!(py_int(&json!("1e3")), None);
        assert_eq!(py_int(&json!("1.0")), None);
        assert_eq!(py_int(&json!("_1")), None);
        assert_eq!(py_int(&json!("1__0")), None);
        assert_eq!(py_int(&json!("")), None);
        assert_eq!(py_int(&json!([1])), None);
        assert_eq!(py_int(&json!(1e300)), Some(PyInt::Big { negative: false }));
        assert_eq!(py_int(&json!("9".repeat(50))), Some(PyInt::Big { negative: false }));
        assert_eq!(py_int(&json!("9".repeat(4301))), None);
        assert!(truthy(&json!(0.5)) && !truthy(&json!(0)) && !truthy(&json!(-0.0)) && !truthy(&json!("")));
    }

    #[test]
    fn strip_like_python() {
        assert_eq!(py_strip("\u{1c} a b\u{a0}\u{85}\t"), "a b");
    }
}
