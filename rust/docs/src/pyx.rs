//! Python semantics the port depends on: `str.isspace`/`strip`/`splitlines`, `int()` of Unicode digits,
//! `re` patterns (Python's `\s`/`\w` classes and IGNORECASE quirks) translated for the `regex` crate,
//! `json.dumps` with its default (ASCII-escaped, ", "/": ") formatting, `repr(float)` and `str()` of JSON
//! values, and `json.loads(bytes)` encoding detection.

use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::Value;

/// `str.isspace()` and re's `\s` for str patterns: Unicode White_Space plus the separators \x1c-\x1f.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

static WORD: Lazy<Regex> = Lazy::new(|| Regex::new(r"^[\p{L}\p{N}_]$").unwrap());
static ND: Lazy<Regex> = Lazy::new(|| Regex::new(r"^\p{Nd}$").unwrap());

/// re's `\w` for str patterns (`str.isalnum()` or "_").
pub fn is_word(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    let mut b = [0u8; 4];
    WORD.is_match(c.encode_utf8(&mut b))
}

fn is_nd(c: char) -> bool {
    let mut b = [0u8; 4];
    ND.is_match(c.encode_utf8(&mut b))
}

/// Value of a Unicode decimal digit (Nd characters come in runs of ten starting at a zero).
fn digit_value(c: char) -> Option<u32> {
    if c.is_ascii_digit() {
        return c.to_digit(10);
    }
    if !is_nd(c) {
        return None;
    }
    let mut start = c as u32;
    while start > 0 {
        match char::from_u32(start - 1) {
            Some(p) if is_nd(p) => start -= 1,
            _ => break,
        }
    }
    Some((c as u32 - start) % 10)
}

/// Python `int(s)` for a decimal string: surrounding whitespace, a sign, Unicode digits and single
/// underscores between digits. Saturates instead of growing without bound (only ever compared/printed).
pub fn py_int(s: &str) -> Option<i128> {
    let s = strip(s);
    let (neg, body) = match s.chars().next() {
        Some('-') => (true, &s[1..]),
        Some('+') => (false, &s[1..]),
        _ => (false, s),
    };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") {
        return None;
    }
    let mut v: i128 = 0;
    for c in body.chars() {
        if c == '_' {
            continue;
        }
        let d = digit_value(c)? as i128;
        v = v.saturating_mul(10).saturating_add(d);
    }
    Some(if neg { -v } else { v })
}

pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}
pub fn rstrip(s: &str) -> &str {
    s.trim_end_matches(is_space)
}

/// `str.splitlines()` (no keepends).
pub fn splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let brk = matches!(
            c,
            '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        );
        if brk {
            out.push(&s[start..i]);
            let mut end = i + c.len_utf8();
            if c == '\r' {
                if let Some(&(_, '\n')) = it.peek() {
                    it.next();
                    end += 1;
                }
            }
            start = end;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

pub fn char_len(s: &str) -> usize {
    s.chars().count()
}

/// `s[:n]` in code points.
pub fn head_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

/// `s[-n:]` in code points.
pub fn tail_chars(s: &str, n: usize) -> &str {
    let len = char_len(s);
    if len <= n {
        return s;
    }
    let skip = len - n;
    match s.char_indices().nth(skip) {
        Some((i, _)) => &s[i..],
        None => "",
    }
}

/// Translate a Python `re` pattern to the `regex` crate: `\s`/`\S`/`\w`/`\W` get Python's classes, and with
/// `ci` a literal i/I also matches ı and İ (Python's IGNORECASE does, Unicode simple case folding doesn't).
/// `\p{..}`, `\z` and other escapes pass through. `\b` must not be used (emulate it explicitly).
pub fn tr(pat: &str, ci: bool) -> String {
    let mut out = String::with_capacity(pat.len() + 16);
    let cs: Vec<char> = pat.chars().collect();
    let mut i = 0;
    let mut in_class = false;
    while i < cs.len() {
        let c = cs[i];
        if c == '\\' && i + 1 < cs.len() {
            let n = cs[i + 1];
            match n {
                's' => out.push_str(if in_class { r"\s\x1C-\x1F" } else { r"[\s\x1C-\x1F]" }),
                'S' => {
                    assert!(!in_class, "\\S inside a class is not supported");
                    out.push_str(r"[^\s\x1C-\x1F]")
                }
                'w' => out.push_str(if in_class { r"\p{L}\p{N}_" } else { r"[\p{L}\p{N}_]" }),
                'W' => {
                    assert!(!in_class, "\\W inside a class is not supported");
                    out.push_str(r"[^\p{L}\p{N}_]")
                }
                'b' | 'B' => panic!("emulate \\b explicitly"),
                'p' | 'P' => {
                    // \p{..}: copy through the closing brace
                    out.push(c);
                    out.push(n);
                    i += 2;
                    while i < cs.len() {
                        out.push(cs[i]);
                        i += 1;
                        if cs[i - 1] == '}' {
                            break;
                        }
                    }
                    continue;
                }
                _ => {
                    out.push(c);
                    out.push(n);
                }
            }
            i += 2;
            continue;
        }
        if !in_class && c == '[' {
            in_class = true;
            out.push(c);
            i += 1;
            if i < cs.len() && cs[i] == '^' {
                out.push('^');
                i += 1;
            }
            if i < cs.len() && cs[i] == ']' {
                out.push_str(r"\]");
                i += 1;
            }
            continue;
        }
        if in_class && c == ']' {
            in_class = false;
            out.push(c);
            i += 1;
            continue;
        }
        if ci && !in_class && (c == 'i' || c == 'I') {
            out.push_str("[iIıİ]");
            i += 1;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Compile a Python pattern (flags: i = IGNORECASE, m = MULTILINE, s = DOTALL).
pub fn rx(pat: &str, flags: &str) -> Regex {
    let ci = flags.contains('i');
    let body = tr(pat, ci);
    let full = if flags.is_empty() { body } else { format!("(?{flags}){body}") };
    Regex::new(&full).unwrap_or_else(|e| panic!("bad pattern {pat:?}: {e}"))
}

/// Python's `\bLIT\b` around a literal inside a larger pattern, as (before, after) regex fragments.
/// `before` follows `[^}]*`-style context ("\{" + before + escape(LIT) + after); `stop` is the char the
/// preceding `[^x]*` excludes. Exact for the word/non-word combinations of LIT's first and last chars.
pub fn wb_around(lit: &str, stop: char) -> (String, String) {
    let st = regex::escape(&stop.to_string());
    let first = lit.chars().next();
    let last = lit.chars().last();
    let before = match first {
        None => String::new(),
        Some(c) if is_word(c) => format!(r"(?:[^{st}]*[^\p{{L}}\p{{N}}_{st}])?"),
        Some(_) => format!(r"[^{st}]*[\p{{L}}\p{{N}}_]"),
    };
    let after = match last {
        None => String::new(),
        Some(c) if is_word(c) => r"(?:[^\p{L}\p{N}_]|\z)".to_string(),
        Some(_) => r"[\p{L}\p{N}_]".to_string(),
    };
    if lit.is_empty() {
        // \b\b right after "{" + [^stop]*: some word char before the stop char
        return (format!(r"[^{st}]*[\p{{L}}\p{{N}}_]"), String::new());
    }
    (before, after)
}

// ------------------------------------------------------------------ JSON / str()
/// `json.dumps(v)` with Python's defaults: ", " and ": " separators, non-ASCII escaped as \uXXXX.
pub fn json_dumps(v: &Value) -> String {
    let mut s = String::new();
    dump(v, &mut s);
    s
}

fn dump(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&num_str(n)),
        Value::String(s) => dump_str(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_str(k, out);
                out.push_str(": ");
                dump(x, out);
            }
            out.push('}');
        }
    }
}

fn dump_str(s: &str, out: &mut String) {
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
            ' '..='~' => out.push(c),
            _ => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", u));
                }
            }
        }
    }
    out.push('"');
}

fn num_str(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        i.to_string()
    } else if let Some(u) = n.as_u64() {
        u.to_string()
    } else {
        float_repr(n.as_f64().unwrap_or(0.0))
    }
}

/// `repr(float)`: shortest round-trip digits, exponent form when the exponent is < -4 or >= 16.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let e = format!("{:e}", x); // e.g. "-1.2345e-5" with shortest digits
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let decpt = exp + 1; // value = 0.DIGITS * 10^decpt
    let sign = if neg { "-" } else { "" };
    if (-4 < decpt) && (decpt <= 16) {
        let nd = digits.len() as i32;
        let s = if decpt <= 0 {
            format!("0.{}{}", "0".repeat((-decpt) as usize), digits)
        } else if decpt >= nd {
            format!("{}{}.0", digits, "0".repeat((decpt - nd) as usize))
        } else {
            format!("{}.{}", &digits[..decpt as usize], &digits[decpt as usize..])
        };
        format!("{sign}{s}")
    } else {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        let es = if exp < 0 { format!("-{:02}", -exp) } else { format!("+{:02}", exp) };
        format!("{sign}{m}e{es}")
    }
}

/// Python truthiness of a JSON value.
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

/// `str(v)` of the Python object json.loads would have produced.
pub fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => num_str(n),
        Value::String(s) => str_repr(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter().map(|(k, x)| format!("{}: {}", str_repr(k), py_repr(x))).collect::<Vec<_>>().join(", ")
        ),
    }
}

fn str_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if (0x80..0xa0).contains(&(c as u32)) => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// `json.loads(bytes)`: detect UTF-8 (with or without BOM) / UTF-16 / UTF-32 like json.detect_encoding.
pub fn decode_json_bytes(b: &[u8]) -> Option<String> {
    fn utf16(b: &[u8], be: bool) -> Option<String> {
        if b.len() % 2 != 0 {
            return None;
        }
        let units = b.chunks(2).map(|c| if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) });
        char::decode_utf16(units).collect::<Result<String, _>>().ok()
    }
    fn utf32(b: &[u8], be: bool) -> Option<String> {
        if b.len() % 4 != 0 {
            return None;
        }
        b.chunks(4)
            .map(|c| {
                let a = [c[0], c[1], c[2], c[3]];
                char::from_u32(if be { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) })
            })
            .collect()
    }
    if b.starts_with(&[0, 0, 0xFE, 0xFF]) {
        return utf32(&b[4..], true);
    }
    if b.starts_with(&[0xFF, 0xFE, 0, 0]) {
        return utf32(&b[4..], false);
    }
    if b.starts_with(&[0xFE, 0xFF]) {
        return utf16(&b[2..], true);
    }
    if b.starts_with(&[0xFF, 0xFE]) {
        return utf16(&b[2..], false);
    }
    if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8(b[3..].to_vec()).ok();
    }
    if b.len() >= 4 {
        if b[0] == 0 {
            return if b[1] != 0 { utf16(b, true) } else { utf32(b, true) };
        }
        if b[1] == 0 {
            return if b[2] != 0 || b[3] != 0 { utf16(b, false) } else { utf32(b, false) };
        }
    } else if b.len() == 2 {
        if b[0] == 0 {
            return utf16(b, true);
        }
        if b[1] == 0 {
            return utf16(b, false);
        }
    }
    String::from_utf8(b.to_vec()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitlines_like_python() {
        assert_eq!(splitlines("a\nb\r\nc\rd\u{0c}e\u{1c}f\u{1f}g\n"), vec!["a", "b", "c", "d", "e", "f\u{1f}g"]);
        assert_eq!(splitlines(""), Vec::<&str>::new());
        assert_eq!(splitlines("\n\n"), vec!["", ""]);
    }

    #[test]
    fn tr_keeps_unicode_classes() {
        assert_eq!(tr(r"[^\p{L}\p{N}_}]x\s", false), r"[^\p{L}\p{N}_}]x[\s\x1C-\x1F]");
        assert_eq!(tr(r"a(?:i|I)[i]", true), r"a(?:[iIıİ]|[iIıİ])[i]");
        let re = rx(r"fontspec(?:[^\p{L}\p{N}_]|\z)", "");
        assert!(re.is_match("fontspec}") && re.is_match("fontspec") && !re.is_match("fontspec2"));
    }

    #[test]
    fn float_repr_like_python() {
        assert_eq!(float_repr(1.0), "1.0");
        assert_eq!(float_repr(1e16), "1e+16");
        assert_eq!(float_repr(1234567890123456.0), "1234567890123456.0");
        assert_eq!(float_repr(0.0001), "0.0001");
        assert_eq!(float_repr(0.00001), "1e-05");
        assert_eq!(float_repr(1.5e-7), "1.5e-07");
        assert_eq!(float_repr(1764512345.123456), "1764512345.123456");
        assert_eq!(float_repr(-2.5), "-2.5");
    }

    #[test]
    fn py_int_like_python() {
        assert_eq!(py_int("42"), Some(42));
        assert_eq!(py_int(" +4_2 "), Some(42));
        assert_eq!(py_int("-7"), Some(-7));
        assert_eq!(py_int("٤٢"), Some(42));
        assert_eq!(py_int("4__2"), None);
        assert_eq!(py_int(""), None);
        assert_eq!(py_int("x"), None);
    }

    #[test]
    fn json_dumps_like_python() {
        let v: Value = serde_json::from_str(r#"{"a": "é😀\u007f", "b": [1, null, true], "c": {}}"#).unwrap();
        assert_eq!(json_dumps(&v), "{\"a\": \"\\u00e9\\ud83d\\ude00\\u007f\", \"b\": [1, null, true], \"c\": {}}");
    }
}
