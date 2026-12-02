//! The HTML branch of ocr.extract: Python's tag-stripping regex and `html.unescape`, ported exactly.

use once_cell::sync::Lazy;
use regex::{Captures, Regex};

use crate::html5_entities::{HTML5, INVALID_CHARREFS, INVALID_CODEPOINTS};

// re.sub(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", " ", text, flags=re.S | re.I); the backreference is
// expanded into its two alternatives (same leftmost-first order, same case-insensitive match).
static TAGS: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?is)<script[^>]*>.*?</script>|<style[^>]*>.*?</style>|<[^>]+>").expect("regex"));
static CHARREF: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\x0c <&#;]{1,32};?)").expect("regex"));

fn entity(name: &str) -> Option<&'static str> {
    HTML5.binary_search_by(|(k, _)| k.cmp(&name)).ok().map(|i| HTML5[i].1)
}

fn replace_charref(s: &str) -> String {
    if let Some(num) = s.strip_prefix('#') {
        let (digits, radix) = match num.strip_prefix(['x', 'X']) {
            Some(h) => (h, 16),
            None => (num, 10),
        };
        let digits = digits.trim_end_matches(';');
        // big numbers saturate: anything above 0x10FFFF maps to U+FFFD either way
        let n = u64::from_str_radix(digits, radix).unwrap_or(u64::MAX);
        if let Ok(i) = INVALID_CHARREFS.binary_search_by(|(k, _)| (*k as u64).cmp(&n)) {
            return INVALID_CHARREFS[i].1.to_string();
        }
        if (0xD800..=0xDFFF).contains(&n) || n > 0x10FFFF {
            return "\u{FFFD}".into();
        }
        if INVALID_CODEPOINTS.contains(&(n as u32)) {
            return String::new();
        }
        return char::from_u32(n as u32).map(String::from).unwrap_or_else(|| "\u{FFFD}".into());
    }
    if let Some(v) = entity(s) {
        return v.to_string();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let n = chars.len();
    let mut x = n.saturating_sub(1);
    while x > 1 {
        let cut = chars[x].0;
        if let Some(v) = entity(&s[..cut]) {
            return format!("{v}{}", &s[cut..]);
        }
        x -= 1;
    }
    format!("&{s}")
}

/// `html.unescape`.
pub fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    CHARREF.replace_all(s, |c: &Captures| replace_charref(&c[1])).into_owned()
}

/// The text of an HTML upload as ocr.extract produces it.
pub fn html_to_text(text: &str) -> String {
    unescape(&TAGS.replace_all(text, " "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unescape_like_python() {
        // expectations from CPython 3.12 html.unescape
        assert_eq!(unescape("&amp; &lt;b&gt; &amp &ampx &notit; &#65;&#x42;&#X43 &#0; &#128; &#xD800; &#99999999999; &#1;"),
                   "& <b> & &x ¬it; ABC \u{FFFD} € \u{FFFD} \u{FFFD} ");
        assert_eq!(unescape("&nosuch; &"), "&nosuch; &");
    }

    #[test]
    fn strips_tags_and_scripts() {
        let html = "<html><SCRIPT type=x>var a = '<b>';</script><Style>p{}</STYLE><p>Hi &amp; bye</p></html>";
        assert_eq!(html_to_text(html), "    Hi & bye  ");
        assert_eq!(html_to_text("<script>never closed <b>x</b>"), " never closed  x ");
    }
}
