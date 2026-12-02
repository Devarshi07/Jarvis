//! Just enough of CPython's semantics to keep the port byte-identical to the Python service:
//! `json.loads` (on bytes, with encoding detection and lone surrogates), `json.dumps` in the two flavours
//! the service uses (Starlette's compact JSONResponse and the log's default `json.dumps`), `str()`/`repr()`
//! of the resulting values, `float.__repr__`, `str.strip()`, `str.isprintable()`, regex `\w` and
//! `html.escape`. The character classes come from Python's own Unicode database (src/pyunicode.rs).

use crate::pyunicode;

fn in_table(table: &[(u32, u32)], c: u32) -> bool {
    table
        .binary_search_by(|&(a, b)| {
            if b < c {
                std::cmp::Ordering::Less
            } else if a > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Python `re` `\w` on a str pattern.
pub fn is_word(c: char) -> bool {
    in_table(pyunicode::WORD, c as u32)
}

/// `str.isspace()`.
pub fn is_space(c: char) -> bool {
    in_table(pyunicode::SPACE, c as u32)
}

/// `str.isprintable()`.
pub fn is_printable(c: char) -> bool {
    in_table(pyunicode::PRINTABLE, c as u32)
}

/// `str.strip()` with no arguments.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `html.escape(s, quote=True)`: & < > " ' -> &amp; &lt; &gt; &quot; &#x27;
pub fn html_escape(s: &str) -> String {
    html_escape::encode_quoted_attribute(s).into_owned()
}

/// Bytes decoded as latin-1 (how Starlette and uvicorn turn header bytes into str).
pub fn latin1(b: &[u8]) -> String {
    b.iter().map(|&x| x as char).collect()
}

/// `repr(str)`.
pub fn repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        let cp = c as u32;
        if c == quote || c == '\\' {
            out.push('\\');
            out.push(c);
        } else if c == '\t' {
            out.push_str("\\t");
        } else if c == '\n' {
            out.push_str("\\n");
        } else if c == '\r' {
            out.push_str("\\r");
        } else if cp < 0x20 || cp == 0x7f {
            out.push_str(&format!("\\x{cp:02x}"));
        } else if cp < 0x7f || is_printable(c) {
            out.push(c);
        } else if cp <= 0xff {
            out.push_str(&format!("\\x{cp:02x}"));
        } else if cp <= 0xffff {
            out.push_str(&format!("\\u{cp:04x}"));
        } else {
            out.push_str(&format!("\\U{cp:08x}"));
        }
    }
    out.push(quote);
    out
}

/// `float.__repr__` (the shortest round-tripping digits, CPython's switch to exponent notation).
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let e = format!("{f:e}");
    let (mant, exp) = e.split_once('e').expect("LowerExp always has an exponent");
    let exp: i32 = exp.parse().expect("integer exponent");
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let decpt = exp + 1;
    let n = digits.len() as i32;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if n > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exp.abs()));
    } else if decpt <= 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat((-decpt) as usize));
        out.push_str(&digits);
    } else if decpt >= n {
        out.push_str(&digits);
        out.push_str(&"0".repeat((decpt - n) as usize));
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

/// `int(s)` for a decimal string (env settings): surrounding whitespace, a sign and `_` between digits.
pub fn parse_int(s: &str) -> Option<i64> {
    let s = strip(s);
    let (neg, body) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") {
        return None;
    }
    let digits: String = body.chars().filter(|&c| c != '_').collect();
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let v: i64 = digits.parse().ok()?;
    Some(if neg { -v } else { v })
}

// ------------------------------------------------------------------------------------------ values

/// A Python str. Python strings may hold lone surrogates (json.loads produces them from `\ud800` or
/// surrogatepass-decoded bytes); those can't live in a Rust String, so they are kept as code points in
/// `raw` (for equality) while `s` holds U+FFFD in their place. Encoding such a string to UTF-8 (a
/// response body, an SQLite parameter) raises in Python, which callers reproduce via `utf8()`.
#[derive(Clone, Debug)]
pub struct PyStr {
    pub s: String,
    pub raw: Option<Vec<u32>>,
}

impl PyStr {
    pub fn new(s: impl Into<String>) -> Self {
        PyStr { s: s.into(), raw: None }
    }
    fn from_cps(cps: Vec<u32>) -> Self {
        if cps.iter().any(|c| (0xD800..=0xDFFF).contains(c)) {
            let s = cps.iter().map(|&c| char::from_u32(c).unwrap_or('\u{FFFD}')).collect();
            PyStr { s, raw: Some(cps) }
        } else {
            PyStr { s: cps.iter().map(|&c| char::from_u32(c).expect("valid scalar")).collect(), raw: None }
        }
    }
    /// The string as UTF-8, or Err where Python would raise UnicodeEncodeError.
    pub fn utf8(&self) -> Result<&str, PyError> {
        if self.raw.is_some() {
            Err(PyError("UnicodeEncodeError: surrogates not allowed".into()))
        } else {
            Ok(&self.s)
        }
    }
    fn cps(&self) -> Vec<u32> {
        match &self.raw {
            Some(r) => r.clone(),
            None => self.s.chars().map(|c| c as u32).collect(),
        }
    }
}

impl PartialEq for PyStr {
    fn eq(&self, other: &Self) -> bool {
        match (&self.raw, &other.raw) {
            (None, None) => self.s == other.s,
            _ => self.cps() == other.cps(),
        }
    }
}

/// An error Python would raise (and the service would turn into a 500).
#[derive(Debug, Clone, thiserror::Error)]
#[error("{0}")]
pub struct PyError(pub String);

fn err<T>(m: &str) -> Result<T, PyError> {
    Err(PyError(m.to_string()))
}

/// A value as Python's json module and sqlite3 module produce it.
#[derive(Clone, Debug, PartialEq)]
pub enum PyVal {
    None,
    Bool(bool),
    /// Decimal digits with an optional leading '-', normalised like Python's int (no "-0", no leading 0s).
    Int(String),
    Float(f64),
    Str(PyStr),
    Bytes(Vec<u8>),
    List(Vec<PyVal>),
    /// Insertion-ordered; keys unique (a repeated key keeps its first position and its last value).
    Dict(Vec<(PyStr, PyVal)>),
}

impl PyVal {
    pub fn str(s: impl Into<String>) -> Self {
        PyVal::Str(PyStr::new(s))
    }
    pub fn int(i: i64) -> Self {
        PyVal::Int(i.to_string())
    }
    pub fn dict(items: Vec<(&str, PyVal)>) -> Self {
        PyVal::Dict(items.into_iter().map(|(k, v)| (PyStr::new(k), v)).collect())
    }
    /// `d.get(key)` on a dict (None for a missing key or a non-dict).
    pub fn get(&self, key: &str) -> Option<&PyVal> {
        match self {
            PyVal::Dict(items) => items.iter().find(|(k, _)| k.raw.is_none() && k.s == key).map(|(_, v)| v),
            _ => None,
        }
    }
    /// `d[key] = value` (keeps the key's position when it exists).
    pub fn set(&mut self, key: &str, value: PyVal) {
        if let PyVal::Dict(items) = self {
            if let Some(slot) = items.iter_mut().find(|(k, _)| k.raw.is_none() && k.s == key) {
                slot.1 = value;
            } else {
                items.push((PyStr::new(key), value));
            }
        }
    }
    pub fn as_str(&self) -> Option<&PyStr> {
        match self {
            PyVal::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn is_hashable(&self) -> bool {
        !matches!(self, PyVal::List(_) | PyVal::Dict(_))
    }
    /// Python truthiness.
    pub fn truthy(&self) -> bool {
        match self {
            PyVal::None => false,
            PyVal::Bool(b) => *b,
            PyVal::Int(s) => s != "0",
            PyVal::Float(f) => *f != 0.0,
            PyVal::Str(s) => !s.s.is_empty(),
            PyVal::Bytes(b) => !b.is_empty(),
            PyVal::List(l) => !l.is_empty(),
            PyVal::Dict(d) => !d.is_empty(),
        }
    }
    /// `str(value)`.
    pub fn to_pystr(&self) -> PyStr {
        match self {
            PyVal::Str(s) => s.clone(),
            other => PyStr::new(other.repr()),
        }
    }
    /// `repr(value)`.
    pub fn repr(&self) -> String {
        match self {
            PyVal::None => "None".into(),
            PyVal::Bool(true) => "True".into(),
            PyVal::Bool(false) => "False".into(),
            PyVal::Int(s) => s.clone(),
            PyVal::Float(f) => float_repr(*f),
            PyVal::Str(s) => repr_str(&s.s),
            PyVal::Bytes(b) => {
                let mut out = String::from("b'");
                for &x in b {
                    match x {
                        b'\'' => out.push_str("\\'"),
                        b'\\' => out.push_str("\\\\"),
                        b'\t' => out.push_str("\\t"),
                        b'\n' => out.push_str("\\n"),
                        b'\r' => out.push_str("\\r"),
                        0x20..=0x7e => out.push(x as char),
                        _ => out.push_str(&format!("\\x{x:02x}")),
                    }
                }
                out.push('\'');
                out
            }
            PyVal::List(l) => format!("[{}]", l.iter().map(|v| v.repr()).collect::<Vec<_>>().join(", ")),
            PyVal::Dict(d) => format!(
                "{{{}}}",
                d.iter().map(|(k, v)| format!("{}: {}", repr_str(&k.s), v.repr())).collect::<Vec<_>>().join(", ")
            ),
        }
    }
}

// ------------------------------------------------------------------------------------------ json.loads

/// `json.detect_encoding` + `bytes.decode(enc, "surrogatepass")`, as code points.
fn decode_json_bytes(b: &[u8]) -> Result<Vec<u32>, PyError> {
    let starts = |p: &[u8]| b.starts_with(p);
    if starts(&[0, 0, 0xFE, 0xFF]) {
        return utf32(&b[4..], true);
    }
    if starts(&[0xFF, 0xFE, 0, 0]) {
        return utf32(&b[4..], false);
    }
    if starts(&[0xFE, 0xFF]) {
        return utf16(&b[2..], true);
    }
    if starts(&[0xFF, 0xFE]) {
        return utf16(&b[2..], false);
    }
    if starts(&[0xEF, 0xBB, 0xBF]) {
        return utf8_surrogatepass(&b[3..]);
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
    utf8_surrogatepass(b)
}

fn utf32(b: &[u8], be: bool) -> Result<Vec<u32>, PyError> {
    if !b.len().is_multiple_of(4) {
        return err("UnicodeDecodeError: truncated data");
    }
    b.chunks(4)
        .map(|c| {
            let v = if be {
                u32::from_be_bytes([c[0], c[1], c[2], c[3]])
            } else {
                u32::from_le_bytes([c[0], c[1], c[2], c[3]])
            };
            if v > 0x10FFFF {
                err("UnicodeDecodeError: code point not in range(0x110000)")
            } else {
                Ok(v)
            }
        })
        .collect()
}

fn utf16(b: &[u8], be: bool) -> Result<Vec<u32>, PyError> {
    if !b.len().is_multiple_of(2) {
        return err("UnicodeDecodeError: truncated data");
    }
    let units: Vec<u32> = b
        .chunks(2)
        .map(|c| if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) } as u32)
        .collect();
    let mut out = Vec::with_capacity(units.len());
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        if (0xD800..0xDC00).contains(&u) && i + 1 < units.len() && (0xDC00..0xE000).contains(&units[i + 1]) {
            out.push(0x10000 + ((u - 0xD800) << 10) + (units[i + 1] - 0xDC00));
            i += 2;
        } else {
            out.push(u);
            i += 1;
        }
    }
    Ok(out)
}

/// UTF-8 that also accepts encoded surrogates (ED A0..BF xx), like Python's "surrogatepass".
fn utf8_surrogatepass(b: &[u8]) -> Result<Vec<u32>, PyError> {
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    let cont = |x: Option<&u8>| x.map(|&v| (0x80..0xC0).contains(&v)).unwrap_or(false);
    while i < b.len() {
        let x = b[i];
        if x < 0x80 {
            out.push(x as u32);
            i += 1;
        } else if (0xC2..0xE0).contains(&x) && cont(b.get(i + 1)) {
            out.push(((x as u32 & 0x1F) << 6) | (b[i + 1] as u32 & 0x3F));
            i += 2;
        } else if (0xE0..0xF0).contains(&x) && cont(b.get(i + 1)) && cont(b.get(i + 2)) {
            let v = ((x as u32 & 0x0F) << 12) | ((b[i + 1] as u32 & 0x3F) << 6) | (b[i + 2] as u32 & 0x3F);
            if v < 0x800 {
                return err("UnicodeDecodeError: invalid continuation byte");
            }
            out.push(v);
            i += 3;
        } else if (0xF0..0xF5).contains(&x) && cont(b.get(i + 1)) && cont(b.get(i + 2)) && cont(b.get(i + 3)) {
            let v = ((x as u32 & 0x07) << 18)
                | ((b[i + 1] as u32 & 0x3F) << 12)
                | ((b[i + 2] as u32 & 0x3F) << 6)
                | (b[i + 3] as u32 & 0x3F);
            if !(0x10000..=0x10FFFF).contains(&v) {
                return err("UnicodeDecodeError: invalid continuation byte");
            }
            out.push(v);
            i += 4;
        } else {
            return err("UnicodeDecodeError: invalid utf-8");
        }
    }
    Ok(out)
}

/// `json.loads(body)` for a bytes body (Starlette's `request.json()`, httpx's `response.json()`).
pub fn json_loads(body: &[u8]) -> Result<PyVal, PyError> {
    let cps = decode_json_bytes(body)?;
    let mut p = Parser { s: &cps, i: 0, depth: 0 };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i != cps.len() {
        return err("JSONDecodeError: Extra data");
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u32],
    i: usize,
    depth: usize,
}

const MAX_DEPTH: usize = 990; // ~ CPython's recursion limit; deeper input raises RecursionError (a 500)

impl Parser<'_> {
    fn peek(&self) -> Option<u32> {
        self.s.get(self.i).copied()
    }
    fn ws(&mut self) {
        while matches!(self.peek(), Some(0x20 | 0x09 | 0x0A | 0x0D)) {
            self.i += 1;
        }
    }
    fn lit(&mut self, word: &str) -> bool {
        let w: Vec<u32> = word.chars().map(|c| c as u32).collect();
        if self.s[self.i..].starts_with(&w) {
            self.i += w.len();
            true
        } else {
            false
        }
    }
    fn value(&mut self) -> Result<PyVal, PyError> {
        let c = match self.peek() {
            Some(c) => c,
            None => return err("JSONDecodeError: Expecting value"),
        };
        match char::from_u32(c).unwrap_or('\u{FFFD}') {
            '"' => {
                self.i += 1;
                Ok(PyVal::Str(self.string()?))
            }
            '{' => self.object(),
            '[' => self.array(),
            'n' if self.lit("null") => Ok(PyVal::None),
            't' if self.lit("true") => Ok(PyVal::Bool(true)),
            'f' if self.lit("false") => Ok(PyVal::Bool(false)),
            'N' if self.lit("NaN") => Ok(PyVal::Float(f64::NAN)),
            'I' if self.lit("Infinity") => Ok(PyVal::Float(f64::INFINITY)),
            '-' if self.lit("-Infinity") => Ok(PyVal::Float(f64::NEG_INFINITY)),
            '-' | '0'..='9' => self.number(),
            _ => err("JSONDecodeError: Expecting value"),
        }
    }
    fn digit(&self, at: usize) -> bool {
        matches!(self.s.get(at), Some(&c) if (0x30..=0x39).contains(&c))
    }
    fn number(&mut self) -> Result<PyVal, PyError> {
        let start = self.i;
        if self.peek() == Some('-' as u32) {
            self.i += 1;
        }
        match self.peek() {
            Some(c) if (0x31..=0x39).contains(&c) => {
                while self.digit(self.i) {
                    self.i += 1;
                }
            }
            Some(0x30) => self.i += 1,
            _ => return err("JSONDecodeError: Expecting value"),
        }
        let mut is_float = false;
        if self.peek() == Some('.' as u32) && self.digit(self.i + 1) {
            is_float = true;
            self.i += 2;
            while self.digit(self.i) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(0x65 | 0x45)) {
            let e_start = self.i;
            self.i += 1;
            if matches!(self.peek(), Some(0x2B | 0x2D)) {
                self.i += 1;
            }
            let d0 = self.i;
            while self.digit(self.i) {
                self.i += 1;
            }
            if self.i > d0 {
                is_float = true;
            } else {
                self.i = e_start;
            }
        }
        let text: String = self.s[start..self.i].iter().map(|&c| c as u8 as char).collect();
        if is_float {
            return text.parse::<f64>().map(PyVal::Float).map_err(|_| PyError("ValueError: float".into()));
        }
        let (neg, digits) = match text.strip_prefix('-') {
            Some(d) => (true, d),
            None => (false, text.as_str()),
        };
        if digits.len() > 4300 {
            return err("ValueError: Exceeds the limit (4300 digits) for integer string conversion");
        }
        let trimmed = digits.trim_start_matches('0');
        let norm = if trimmed.is_empty() { "0".to_string() } else { trimmed.to_string() };
        Ok(PyVal::Int(if neg && norm != "0" { format!("-{norm}") } else { norm }))
    }
    fn hex4(&self, at: usize) -> Option<u32> {
        let mut v = 0u32;
        for k in 0..4 {
            let c = char::from_u32(*self.s.get(at + k)?)?;
            v = v * 16 + c.to_digit(16)?;
        }
        Some(v)
    }
    /// After the opening quote.
    fn string(&mut self) -> Result<PyStr, PyError> {
        let mut out: Vec<u32> = Vec::new();
        loop {
            let c = match self.peek() {
                Some(c) => c,
                None => return err("JSONDecodeError: Unterminated string"),
            };
            self.i += 1;
            match c {
                0x22 => return Ok(PyStr::from_cps(out)),
                0x5C => {
                    let e = match self.peek() {
                        Some(e) => e,
                        None => return err("JSONDecodeError: Unterminated string"),
                    };
                    self.i += 1;
                    match char::from_u32(e).unwrap_or('\u{FFFD}') {
                        '"' => out.push(0x22),
                        '\\' => out.push(0x5C),
                        '/' => out.push(0x2F),
                        'b' => out.push(0x08),
                        'f' => out.push(0x0C),
                        'n' => out.push(0x0A),
                        'r' => out.push(0x0D),
                        't' => out.push(0x09),
                        'u' => {
                            let mut v = match self.hex4(self.i) {
                                Some(v) => v,
                                None => return err("JSONDecodeError: Invalid \\uXXXX escape"),
                            };
                            self.i += 4;
                            if (0xD800..0xDC00).contains(&v)
                                && self.s.get(self.i) == Some(&0x5C)
                                && self.s.get(self.i + 1) == Some(&0x75)
                            {
                                if let Some(lo) = self.hex4(self.i + 2) {
                                    if (0xDC00..0xE000).contains(&lo) {
                                        v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                                        self.i += 6;
                                    }
                                }
                            }
                            out.push(v);
                        }
                        _ => return err("JSONDecodeError: Invalid \\escape"),
                    }
                }
                c if c < 0x20 => return err("JSONDecodeError: Invalid control character"),
                c => out.push(c),
            }
        }
    }
    fn enter(&mut self) -> Result<(), PyError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return err("RecursionError: maximum recursion depth exceeded");
        }
        Ok(())
    }
    fn object(&mut self) -> Result<PyVal, PyError> {
        self.enter()?;
        self.i += 1;
        let mut items: Vec<(PyStr, PyVal)> = Vec::new();
        self.ws();
        if self.peek() == Some(0x7D) {
            self.i += 1;
            self.depth -= 1;
            return Ok(PyVal::Dict(items));
        }
        loop {
            if self.peek() != Some(0x22) {
                return err("JSONDecodeError: Expecting property name enclosed in double quotes");
            }
            self.i += 1;
            let k = self.string()?;
            self.ws();
            if self.peek() != Some(0x3A) {
                return err("JSONDecodeError: Expecting ':' delimiter");
            }
            self.i += 1;
            self.ws();
            let v = self.value()?;
            match items.iter_mut().find(|(ek, _)| *ek == k) {
                Some(slot) => slot.1 = v,
                None => items.push((k, v)),
            }
            self.ws();
            match self.peek() {
                Some(0x7D) => {
                    self.i += 1;
                    break;
                }
                Some(0x2C) => {
                    self.i += 1;
                    self.ws();
                }
                _ => return err("JSONDecodeError: Expecting ',' delimiter"),
            }
        }
        self.depth -= 1;
        Ok(PyVal::Dict(items))
    }
    fn array(&mut self) -> Result<PyVal, PyError> {
        self.enter()?;
        self.i += 1;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(0x5D) {
            self.i += 1;
            self.depth -= 1;
            return Ok(PyVal::List(items));
        }
        loop {
            items.push(self.value()?);
            self.ws();
            match self.peek() {
                Some(0x5D) => {
                    self.i += 1;
                    break;
                }
                Some(0x2C) => {
                    self.i += 1;
                    self.ws();
                }
                _ => return err("JSONDecodeError: Expecting ',' delimiter"),
            }
        }
        self.depth -= 1;
        Ok(PyVal::List(items))
    }
}

// ------------------------------------------------------------------------------------------ json.dumps

#[derive(Clone, Copy)]
pub enum Style {
    /// Starlette's JSONResponse: ensure_ascii=False, allow_nan=False, separators=(",", ":").
    Response,
    /// `json.dumps(obj)` defaults: ensure_ascii=True, allow_nan=True, separators=(", ", ": ").
    Log,
}

pub fn json_dumps(v: &PyVal, style: Style) -> Result<String, PyError> {
    let mut out = String::new();
    dump(v, style, &mut out)?;
    Ok(out)
}

fn dump_str(s: &PyStr, style: Style, out: &mut String) -> Result<(), PyError> {
    out.push('"');
    match style {
        Style::Response => {
            for c in s.utf8()?.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\u{8}' => out.push_str("\\b"),
                    '\u{c}' => out.push_str("\\f"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
        }
        Style::Log => {
            for cp in s.cps() {
                match cp {
                    0x22 => out.push_str("\\\""),
                    0x5C => out.push_str("\\\\"),
                    0x0A => out.push_str("\\n"),
                    0x0D => out.push_str("\\r"),
                    0x09 => out.push_str("\\t"),
                    0x08 => out.push_str("\\b"),
                    0x0C => out.push_str("\\f"),
                    0x20..=0x7E => out.push(cp as u8 as char),
                    cp if cp >= 0x10000 => {
                        let v = cp - 0x10000;
                        out.push_str(&format!("\\u{:04x}\\u{:04x}", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF)));
                    }
                    cp => out.push_str(&format!("\\u{cp:04x}")),
                }
            }
        }
    }
    out.push('"');
    Ok(())
}

fn dump(v: &PyVal, style: Style, out: &mut String) -> Result<(), PyError> {
    let (item_sep, key_sep) = match style {
        Style::Response => (",", ":"),
        Style::Log => (", ", ": "),
    };
    match v {
        PyVal::None => out.push_str("null"),
        PyVal::Bool(true) => out.push_str("true"),
        PyVal::Bool(false) => out.push_str("false"),
        PyVal::Int(s) => out.push_str(s),
        PyVal::Float(f) => {
            if f.is_finite() {
                out.push_str(&float_repr(*f));
            } else if matches!(style, Style::Response) {
                return err("ValueError: Out of range float values are not JSON compliant");
            } else if f.is_nan() {
                out.push_str("NaN");
            } else if *f > 0.0 {
                out.push_str("Infinity");
            } else {
                out.push_str("-Infinity");
            }
        }
        PyVal::Str(s) => dump_str(s, style, out)?,
        PyVal::Bytes(_) => return err("TypeError: Object of type bytes is not JSON serializable"),
        PyVal::List(items) => {
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                dump(x, style, out)?;
            }
            out.push(']');
        }
        PyVal::Dict(items) => {
            out.push('{');
            for (i, (k, x)) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                dump_str(k, style, out)?;
                out.push_str(key_sep);
                dump(x, style, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_like_python() {
        let cases = [
            (1.0, "1.0"),
            (-0.0, "-0.0"),
            (0.1, "0.1"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1.5e-5, "1.5e-05"),
            (0.0001, "0.0001"),
            (123.456, "123.456"),
            (1e100, "1e+100"),
            (2.5e-300, "2.5e-300"),
            (f64::NAN, "nan"),
            (f64::NEG_INFINITY, "-inf"),
        ];
        for (f, want) in cases {
            assert_eq!(float_repr(f), want, "{f}");
        }
    }

    #[test]
    fn json_roundtrip_styles() {
        let v = json_loads(br#"{"a": [1, -0, 1.5, 1E2, null, true, "caf\u00e9 \ud83d\ude00 \n"], "a2": NaN, "x": 2, "x": 3}"#)
            .unwrap();
        assert_eq!(v.get("x"), Some(&PyVal::Int("3".into())));
        let mut no_nan = v.clone();
        no_nan.set("a2", PyVal::None);
        assert_eq!(
            json_dumps(&no_nan, Style::Response).unwrap(),
            "{\"a\":[1,0,1.5,100.0,null,true,\"café 😀 \\n\"],\"a2\":null,\"x\":3}"
        );
        assert_eq!(
            json_dumps(&v, Style::Log).unwrap(),
            "{\"a\": [1, 0, 1.5, 100.0, null, true, \"caf\\u00e9 \\ud83d\\ude00 \\n\"], \"a2\": NaN, \"x\": 3}"
        );
        assert!(json_dumps(&v, Style::Response).is_err()); // NaN is not allowed in responses
    }

    #[test]
    fn json_errors_and_surrogates() {
        for bad in [&b""[..], b"{", b"[1,]", b"01", b"{'a':1}", b"\"a\tb\"", b"1 2", b"-", b"\"\\x\""] {
            assert!(json_loads(bad).is_err(), "{:?}", String::from_utf8_lossy(bad));
        }
        let v = json_loads(br#"{"name": "\ud800x"}"#).unwrap();
        let s = v.get("name").unwrap().as_str().unwrap();
        assert!(s.utf8().is_err());
        assert_eq!(s.s, "\u{FFFD}x");
        // utf-16 with BOM, as json.loads(bytes) accepts it
        let utf16: Vec<u8> = [0xFF, 0xFE].into_iter().chain("{\"a\":1}".encode_utf16().flat_map(|u| u.to_le_bytes())).collect();
        assert_eq!(json_loads(&utf16).unwrap().get("a"), Some(&PyVal::Int("1".into())));
        assert_eq!(json_loads(b"\xEF\xBB\xBF 7 ").unwrap(), PyVal::Int("7".into()));
        assert_eq!(json_loads(b"1e5").unwrap(), PyVal::Float(100000.0));
        assert_eq!(json_loads(b"-Infinity").unwrap(), PyVal::Float(f64::NEG_INFINITY));
    }

    #[test]
    fn str_and_repr() {
        assert_eq!(PyVal::None.to_pystr().s, "None");
        assert_eq!(PyVal::Bool(true).to_pystr().s, "True");
        assert_eq!(PyVal::Float(1e16).to_pystr().s, "1e+16");
        assert_eq!(repr_str("it's"), "\"it's\"");
        assert_eq!(repr_str("a'\"b\n\u{7f}\u{a0}é\u{200b}"), "'a\\'\"b\\n\\x7f\\xa0é\\u200b'");
        assert_eq!(strip("\u{1f}\u{a0} x \u{3000}"), "x");
        assert!(is_word('é') && is_word('_') && is_word('²') && !is_word('-') && !is_word('\u{300}'));
        assert_eq!(html_escape("<a href='x'>&\"</a>"), "&lt;a href=&#x27;x&#x27;&gt;&amp;&quot;&lt;/a&gt;");
        assert_eq!(parse_int(" +1_0 "), Some(10));
        assert_eq!(parse_int("1__0"), None);
    }
}
