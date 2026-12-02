//! LaTeX helpers for compile_latex: pick the TeX engine and turn a TeX log into a short, fixable error report.
//! Line-by-line port of services/docs/latex.py (pure functions, no I/O). Python `re` semantics that the
//! `regex` crate lacks (lookbehind, backreferences, `\b`, Python's `\s`/`\w`) are reproduced explicitly.

use std::collections::HashSet;

use once_cell::sync::Lazy;
use regex::Regex;

use crate::difflib;
use crate::pyx::{self, char_len, head_chars, is_space, rstrip, rx, splitlines, strip, wb_around};
use crate::tables::{CMD_PKG, COMMON_CMDS, ENV_PKG, GENERIC_HINTS, JAKE_MACROS};

pub const ENGINES: [(&str, &str); 3] = [("pdflatex", "pdfLaTeX"), ("xelatex", "XeLaTeX"), ("lualatex", "LuaLaTeX")];

/// `ENGINES.get(e)`
pub fn engine_name(e: &str) -> Option<&'static str> {
    ENGINES.iter().find(|(k, _)| *k == e).map(|(_, v)| *v)
}

/// `ENGINES.get(e, e)`
fn engine_or(e: &str) -> String {
    engine_name(e).map(str::to_string).unwrap_or_else(|| e.to_string())
}

// ------------------------------------------------------------------ engine choice
const NW_OR_END: &str = r"(?:[^\p{L}\p{N}_]|\z)";

fn pkg_pattern(names: &str) -> String {
    // \\(?:usepackage|RequirePackage)\s*(?:\[[^\]]*\])?\s*\{[^}]*\b(?:{names})\b[^}]*\}  (names start/end with \w)
    format!(
        r"\\(?:usepackage|RequirePackage)\s*(?:\[[^\]]*\])?\s*\{{(?:[^}}]*[^\p{{L}}\p{{N}}_}}])?(?:{names})(?:[^\p{{L}}\p{{N}}_}}][^}}]*)?\}}"
    )
}

static MAGIC: Lazy<Regex> = Lazy::new(|| {
    rx(&format!(r"^\s*%\s*!\s*TEX\s+(?:TS-)?program\s*=\s*(pdflatex|xelatex|lualatex){NW_OR_END}"), "im")
});
static LUA: Lazy<Regex> = Lazy::new(|| {
    rx(
        &format!(
            r"\\directlua{NW_OR_END}|\\luaexec{NW_OR_END}|\\documentclass\s*(?:\[[^\]]*\])?\s*\{{ltj\w*\}}|{}",
            pkg_pattern(
                "luacode|luatexja|luatexja-fontspec|luaotfload|lua-ul|lua-visual-debug|luatextra|selnolig|pyluatex|luamplib"
            )
        ),
        "",
    )
});
static UNICODE: Lazy<Regex> = Lazy::new(|| {
    rx(
        &format!(
            r"\\(?:setmainfont|setsansfont|setmonofont|newfontfamily|newfontface|setmathfont|setCJKmainfont|setCJKsansfont|setCJKmonofont|defaultfontfeatures|setmainlanguage|setotherlanguages?){NW_OR_END}|\\documentclass\s*(?:\[[^\]]*\])?\s*\{{ctex\w*\}}|{}",
            pkg_pattern(
                "fontspec|unicode-math|polyglossia|xeCJK|xltxtra|xunicode|mathspec|realscripts|ctex|xepersian|bidi|arabxetex"
            )
        ),
        "",
    )
});

/// Drop %-comments (keeping \% and line structure): `re.sub(r"(?<!\\)((?:\\\\)*)%.*", r"\1", src)`.
pub fn strip_comments(src: &str) -> String {
    let cs: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < cs.len() {
        if i == 0 || cs[i - 1] != '\\' {
            let mut b = 0;
            while i + b < cs.len() && cs[i + b] == '\\' {
                b += 1;
            }
            if b % 2 == 0 && i + b < cs.len() && cs[i + b] == '%' {
                for _ in 0..b {
                    out.push('\\');
                }
                let mut k = i + b;
                while k < cs.len() && cs[k] != '\n' {
                    k += 1;
                }
                i = k;
                continue;
            }
        }
        out.push(cs[i]);
        i += 1;
    }
    out
}

/// pdflatex unless the document asks for another engine or needs one (fontspec & co. need XeTeX/LuaTeX).
pub fn pick_engine(src: &str) -> String {
    if let Some(c) = MAGIC.captures(head_chars(src, 2000)) {
        return c[1].to_lowercase();
    }
    let body = strip_comments(src);
    if LUA.is_match(&body) {
        return "lualatex".into();
    }
    if UNICODE.is_match(&body) {
        return "xelatex".into();
    }
    "pdflatex".into()
}

static FB_LUA: Lazy<Regex> = Lazy::new(|| {
    rx(
        r"requires? (?:the )?Lua(?:La)?TeX|LuaTeX is required|only works with LuaTeX|compile (?:it|this document) with LuaLaTeX",
        "i",
    )
});
static FB_XE: Lazy<Regex> = Lazy::new(|| {
    rx(
        r"Unicode character .{1,4} \(U\+[0-9A-F]+\)\s*not set up for use with LaTeX|requires either XeTeX or LuaTeX|fontspec Error|Fatal Package fontspec Error|(?:XeTeX|XeLaTeX) is required|requires XeTeX",
        "is",
    )
});

/// Engine to retry with when a build failed only because of the engine choice.
pub fn fallback_engine(engine: &str, log: &str) -> Option<String> {
    if FB_LUA.is_match(log) {
        return Some("lualatex".into());
    }
    if engine == "pdflatex" && FB_XE.is_match(log) {
        return Some("xelatex".into());
    }
    None
}

// ------------------------------------------------------------------ log parsing
#[derive(Debug, Clone, PartialEq)]
pub struct TexError {
    pub message: String,
    pub file: String,
    pub line: Option<i128>,
    pub context: Vec<String>,
}

static FLE: Lazy<Regex> = Lazy::new(|| {
    rx(r"^(\.?/?[^\s:][^:\n]*?\.(?:tex|sty|cls|def|cfg|fd|ldf|clo|ltx|dtx|bbl|aux|toc)):(\d+): (.*)$", "")
});
static ARROW: Lazy<Regex> = Lazy::new(|| rx(r"^\S.*->", ""));
static LNUM: Lazy<Regex> = Lazy::new(|| rx(r"^l\.(\d+)", ""));

fn starts_any(s: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| s.starts_with(p))
}

/// All errors in a TeX log written with -file-line-error (also understands plain '! ...' errors).
pub fn parse_log(log: &str) -> Vec<TexError> {
    let lines = splitlines(log);
    let mut errors = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let ln = lines[i];
        let mut err = if let Some(m) = FLE.captures(ln) {
            TexError {
                message: strip(&m[3]).to_string(),
                file: short(&m[1]),
                line: pyx::py_int(&m[2]),
                context: vec![],
            }
        } else if ln.starts_with("! ") && !starts_any(ln, &["! Emergency stop", "!  ==> Fatal error", "! ==> Fatal"]) {
            TexError { message: strip(&ln[2..]).to_string(), file: "main.tex".into(), line: None, context: vec![] }
        } else {
            i += 1;
            continue;
        };
        // message continuation (LaTeX errors wrap onto following lines up to a blank line or "See the ...")
        let mut j = i + 1;
        while j < lines.len()
            && !strip(lines[j]).is_empty()
            && !starts_any(lines[j], &["l.", "<", "See the", "Type  H", "! ", "./", "..."])
            && !FLE.is_match(lines[j])
            && j - i < 4
            && !err.message.ends_with('.')
        {
            err.message.push(' ');
            err.message.push_str(strip(lines[j]));
            j += 1;
        }
        // context: up to the "l.<n>" line and the one after it
        let mut k = j;
        while k < lines.len() && k - j < 12 {
            let c = lines[k];
            if starts_any(c, &["l.", "<", "\\"]) || ARROW.is_match(c) || (!err.context.is_empty() && c.starts_with(' ')) {
                err.context.push(rstrip(c).to_string());
                if c.starts_with("l.") {
                    if k + 1 < lines.len() && !strip(lines[k + 1]).is_empty() {
                        err.context.push(rstrip(lines[k + 1]).to_string());
                    }
                    if err.line.is_none() {
                        err.line = LNUM.captures(c).and_then(|lm| pyx::py_int(&lm[1]));
                    }
                    break;
                }
            } else if strip(c).is_empty() && !err.context.is_empty() {
            } else if starts_any(c, &["See the", "Type  H", "You're in trouble", "(That was another"]) {
            } else if !err.context.is_empty() || k - j > 3 {
                break;
            }
            k += 1;
        }
        errors.push(err);
        i = k.max(i + 1);
    }
    errors
}

fn short(path: &str) -> String {
    let p = path.strip_prefix("./").unwrap_or(path);
    if p.starts_with('/') {
        p.rsplit('/').next().unwrap_or(p).to_string()
    } else {
        p.to_string()
    }
}

static UCS_PREFIX: Lazy<Regex> = Lazy::new(|| rx(r"^(l\.\d+|<[^>]*>)\s?", ""));
static UCS_TAIL: Lazy<Regex> = Lazy::new(|| rx(r"(\\(?:[A-Za-z@]+|.))\s*$", ""));
static UCS_MSG: Lazy<Regex> = Lazy::new(|| rx(r"(\\[A-Za-z@]+)", ""));

/// The undefined command named in an 'Undefined control sequence' error (last token before the break).
pub fn undefined_cs(err: &TexError) -> Option<String> {
    for c in &err.context {
        let c2 = UCS_PREFIX.replacen(c, 1, "");
        let c2 = rstrip(&c2);
        if let Some(m) = UCS_TAIL.captures(c2) {
            return Some(m[1].to_string());
        }
    }
    UCS_MSG.captures(&err.message).map(|m| m[1].to_string())
}

// ------------------------------------------------------------------ static source checks
static VERB_BEGIN: Lazy<Regex> = Lazy::new(|| {
    rx(r"\\begin\{(verbatim|Verbatim|lstlisting|minted|comment|filecontents\*?|BVerbatim|LVerbatim)\}", "")
});

/// One match of `\\(?:verb|lstinline)\*?([^\sA-Za-z{]).*?\1` starting at `i`: its end.
fn verb_match_at(cs: &[char], i: usize) -> Option<usize> {
    let n = cs.len();
    let at = |p: usize, w: &str| w.chars().enumerate().all(|(o, ch)| p + o < n && cs[p + o] == ch);
    if cs[i] != '\\' {
        return None;
    }
    let after = if at(i + 1, "verb") {
        i + 5
    } else if at(i + 1, "lstinline") {
        i + 10
    } else {
        return None;
    };
    let mut starts = Vec::new();
    if after < n && cs[after] == '*' {
        starts.push(after + 1);
    }
    starts.push(after);
    for p in starts {
        if p >= n {
            continue;
        }
        let d = cs[p];
        if is_space(d) || d.is_ascii_alphabetic() || d == '{' {
            continue;
        }
        let mut k = p + 1;
        while k < n {
            if cs[k] == d {
                return Some(k + 1);
            }
            if cs[k] == '\n' {
                break;
            }
            k += 1;
        }
    }
    None
}

fn strip_verb(s: &str) -> Vec<char> {
    let cs: Vec<char> = s.chars().collect();
    let mut out = Vec::with_capacity(cs.len());
    let mut i = 0;
    while i < cs.len() {
        if let Some(end) = verb_match_at(&cs, i) {
            i = end;
            continue;
        }
        out.push(cs[i]);
        i += 1;
    }
    out
}

/// Unbalanced { } in the source (ignores comments, \{ \}, \verb and verbatim-like environments).
pub fn brace_problems(src: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut in_verb: Option<String> = None;
    for (idx, raw0) in splitlines(src).into_iter().enumerate() {
        let n = idx + 1;
        let mut raw = raw0;
        if let Some(v) = &in_verb {
            if raw.contains(&format!("\\end{{{v}}}")) {
                in_verb = None;
            }
            continue;
        }
        if let Some(vm) = VERB_BEGIN.captures(raw) {
            let name = vm[1].to_string();
            if !raw.contains(&format!("\\end{{{name}}}")) {
                let start = vm.get(0).unwrap().start();
                in_verb = Some(name);
                raw = &raw[..start];
            }
        }
        let ln = strip_verb(raw);
        let mut i = 0;
        while i < ln.len() {
            let ch = ln[i];
            if ch == '\\' {
                i += 2;
                continue;
            }
            if ch == '%' {
                break;
            }
            if ch == '{' {
                stack.push((n, strip(raw).to_string()));
            } else if ch == '}' {
                if stack.pop().is_none() {
                    out.push(format!("line {n} has a }} with no matching {{:  {}", clip(strip(raw), 90)));
                }
            }
            i += 1;
        }
    }
    for (n, text) in stack.iter().take(3) {
        out.push(format!("the {{ on line {n} is never closed:  {}", clip(text, 90)));
    }
    out.truncate(4);
    out
}

pub fn clip(s: &str, n: usize) -> String {
    if char_len(s) <= n {
        s.to_string()
    } else {
        format!("{}…", head_chars(s, n - 1))
    }
}

static DEF1: Lazy<Regex> = Lazy::new(|| rx(r"\\(?:re)?newcommand\*?\s*\{?\s*\\([A-Za-z@]+)", ""));
static DEF2: Lazy<Regex> = Lazy::new(|| {
    rx(
        r"\\(?:def|gdef|edef|let|DeclareMathOperator\*?\s*\{?|NewDocumentCommand\s*\{?|DeclareRobustCommand\*?\s*\{?|providecommand\*?\s*\{?)\s*\\([A-Za-z@]+)",
        "",
    )
});

pub fn defined_commands(src: &str) -> HashSet<String> {
    let mut names: HashSet<String> = DEF1.captures_iter(src).map(|c| c[1].to_string()).collect();
    names.extend(DEF2.captures_iter(src).map(|c| c[1].to_string()));
    names
}

// ------------------------------------------------------------------ hints
static GENERIC: Lazy<Vec<(Regex, &'static str)>> =
    Lazy::new(|| GENERIC_HINTS.iter().map(|(p, h)| (rx(p, ""), *h)).collect());
pub static BRACE_ERR: Lazy<Regex> = Lazy::new(|| {
    rx(
        r"Too many \}'s|Extra \}|Missing \} inserted|File ended while scanning|Runaway argument|Paragraph ended before|Argument of \S+ has an extra \}|Missing \{ inserted|Extra \\else|Extra \\fi|Incomplete \\if",
        "",
    )
});

// LaTeX internals that show up in brace errors, named the way the document wrote them
static INTERNALS: Lazy<Vec<(Regex, &'static str, bool)>> = Lazy::new(|| {
    [
        (r"\\@[xy]?argdef|\\@newcommand|\\@xargdef", "\\newcommand", false),
        (r"\\@s?sect", "\\section", false),
        (r"\\@item", "\\item", false),
        (r"\\enit@(itemize|enumerate|description)", "", true),
        (r"\\enit@", "an itemize/enumerate list", false),
        (r"\\@tabular|\\@array", "a tabular", false),
        (r"\\@begin|\\begin ", "\\begin", false),
        (r"\\hyper@", "\\href", false),
    ]
    .into_iter()
    .map(|(p, n, e)| (rx(&format!("^(?:{p})"), ""), n, e))
    .collect()
});

/// \@argdef -> \newcommand etc.; other names unchanged.
fn public(cs: &str) -> String {
    for (re, name, expand) in INTERNALS.iter() {
        if let Some(m) = re.captures(cs) {
            if *expand {
                return format!("\\begin{{{}}}[...] (its options)", &m[1]);
            }
            return name.to_string();
        }
    }
    cs.to_string()
}

fn cmd_pkg(name: &str) -> Option<&'static str> {
    // dict semantics: the last duplicate wins
    CMD_PKG.iter().rev().find(|(k, _)| *k == name).map(|(_, v)| *v)
}

fn env_pkg(name: &str) -> Option<Option<&'static str>> {
    ENV_PKG.iter().rev().find(|(k, _)| *k == name).map(|(_, v)| *v)
}

static FILE_NOT_FOUND: Lazy<Regex> = Lazy::new(|| rx(r"File [`']([^']+)' not found", ""));
static FA_NAME: Lazy<Regex> = Lazy::new(|| rx(r"^fa[A-Z]\w*$", ""));
static ENV_UNDEF: Lazy<Regex> = Lazy::new(|| rx(r"Environment (\S+) undefined", ""));
static FONT_NF: Lazy<Regex> = Lazy::new(|| rx(r#"fontspec Error.*?The font "([^"]+)" cannot be found"#, "s"));
static BRACE_WHAT: Lazy<Regex> =
    Lazy::new(|| rx(r"(?:Paragraph ended before|scanning use of|Argument of) (\\\S+)", ""));

/// `str.rpartition(".")` -> (stem or name, ext)
fn rpartition_dot(name: &str) -> (String, String) {
    match name.rfind('.') {
        Some(i) => (name[..i].to_string(), name[i + 1..].to_string()),
        None => (String::new(), name.to_string()),
    }
}

/// `name.rsplit(".", 1)[0]`
fn rsplit_dot0(name: &str) -> &str {
    match name.rfind('.') {
        Some(i) => &name[..i],
        None => name,
    }
}

pub fn hint_for(err: &TexError, src: &str, engine: &str, installed: Option<&HashSet<String>>) -> String {
    let msg = err.message.as_str();
    // missing files: custom classes/packages, \input'ed files and images
    if let Some(m) = FILE_NOT_FOUND.captures(msg) {
        let name = m[1].to_string();
        let (stem0, ext) = rpartition_dot(&name);
        let stem = if stem0.is_empty() { name.clone() } else { stem0 };
        let suffix = format!(".{ext}");
        let names: HashSet<String> = installed
            .map(|s| s.iter().filter(|n| n.ends_with(&suffix)).map(|n| rsplit_dot0(n).to_string()).collect())
            .unwrap_or_default();
        let alt = close_file(&stem, &names);
        if ext == "cls" {
            return format!(
                "There is no document class \"{stem}\"{}. Only the single main .tex file is sent, so custom .cls/.sty files can't be used. Use a standard class: \\documentclass[letterpaper,11pt]{{article}} (what Jake's Resume uses, with its macros defined in the preamble) or a CTAN class such as moderncv.",
                alt.first().map(|a| format!(" (did you mean {a}?)")).unwrap_or_default()
            );
        }
        if ext == "sty" {
            return format!(
                "There is no package \"{stem}\"{}",
                match alt.first() {
                    Some(a) => format!("; did you mean \\usepackage{{{a}}}?"),
                    None => ". Custom .sty files can't be uploaded: put its \\newcommand definitions in the preamble, or remove the \\usepackage line.".to_string(),
                }
            );
        }
        return format!(
            "\"{name}\" is not available: only the single .tex source is compiled, so \\input/\\include of other files and image files can't be used. Put that content directly in the document, or remove the \\includegraphics."
        );
    }
    if msg.contains("Undefined control sequence") {
        let Some(cs) = undefined_cs(err) else {
            return "A command is misspelled or its package is not loaded.".into();
        };
        let name = &cs[1..];
        if name.starts_with("pdf") && engine != "pdflatex" {
            return format!(
                "{cs} is a pdfTeX primitive and this document is compiled with {} (it uses fontspec or similar). Remove \\input{{glyphtounicode}} and \\pdfgentounicode=1, or drop fontspec so it compiles with pdfLaTeX.",
                engine_or(engine)
            );
        }
        if JAKE_MACROS.contains(&name) {
            return format!(
                "{cs} is one of Jake's Resume's own macros: define it in the preamble with \\newcommand (the template defines \\resumeItem, \\resumeSubheading, \\resumeItemListStart, etc.), exactly once."
            );
        }
        let mut pkg = cmd_pkg(name);
        if pkg.is_none() && FA_NAME.is_match(name) {
            pkg = Some("fontawesome5");
        }
        if let Some(pkg) = pkg {
            if pkg == "pdfLaTeX" {
                return format!("{cs} only works with pdfLaTeX.");
            }
            let first = pkg.split_whitespace().next().unwrap_or("");
            let (before, after) = wb_around(first, '}');
            let loaded_re = Regex::new(&format!(
                r"\\usepackage{s}*(\[[^\]]*\])?{s}*\{{{before}{}{after}",
                regex::escape(first),
                s = r"[\s\x1C-\x1F]"
            ))
            .unwrap();
            if pkg.starts_with("the ") {
                return format!("{cs} comes from {pkg}.");
            }
            if loaded_re.is_match(&strip_comments(src)) {
                return format!(
                    "{cs} is from {pkg}, which is loaded; check the command's spelling and arguments{}.",
                    if pkg == "fontawesome5" {
                        " (FontAwesome 5 names: \\faGithub, \\faLinkedin, \\faEnvelope, \\faPhone*, \\faGlobe)"
                    } else {
                        ""
                    }
                );
            }
            let rest = pkg.split_once(' ').map(|(_, r)| format!(" {r}")).unwrap_or_default();
            return format!("{cs} needs \\usepackage{{{first}}}{rest} in the preamble.");
        }
        let mut vocab: HashSet<String> = COMMON_CMDS.iter().map(|s| s.to_string()).collect();
        vocab.extend(defined_commands(src));
        let alt = close(name, &vocab, 2, 0.7);
        if let Some(a0) = alt.first() {
            return format!(
                "{cs} is not defined. Did you mean \\{a0}{}?",
                alt.get(1).map(|a1| format!(" (or \\{a1})")).unwrap_or_default()
            );
        }
        if name.contains('@') {
            return format!("{cs} is an internal macro; \\makeatletter is missing, or this code belongs in a package.");
        }
        return format!("{cs} is not defined: check its spelling, load the package that provides it, or define it.");
    }
    if let Some(m) = ENV_UNDEF.captures(msg) {
        let env = &m[1];
        if let Some(Some(pkg)) = env_pkg(env) {
            let first = pkg.split_whitespace().next().unwrap_or("");
            let rest = pkg.split_once(' ').map(|(_, r)| format!(" {r}")).unwrap_or_default();
            return format!("Environment {env} needs \\usepackage{{{first}}}{rest}.");
        }
        let mut vocab: HashSet<String> = ENV_PKG.iter().map(|(k, _)| k.to_string()).collect();
        for e in [
            "itemize", "enumerate", "description", "tabular", "table", "figure", "center", "flushleft", "flushright",
            "minipage", "quote", "abstract", "equation", "array", "document", "verbatim",
        ] {
            vocab.insert(e.to_string());
        }
        let alt = close(env, &vocab, 1, 0.7);
        return format!(
            "Environment {env} is not defined{}",
            match alt.first() {
                Some(a) => format!("; did you mean {a}?"),
                None => ": check the name or load its package.".to_string(),
            }
        );
    }
    if FONT_NF.is_match(msg) || (msg.contains("cannot be found") && msg.to_lowercase().contains("font")) {
        return "That font is not installed. Use one that is, e.g. TeX Gyre Termes/Heros/Pagella, Latin Modern Roman, DejaVu Serif/Sans, Liberation Serif/Sans (Times/Arial metrics), Carlito (Calibri), Fira Sans, Roboto, Source Sans Pro, Noto Serif.".into();
    }
    if BRACE_ERR.is_match(msg) {
        let what = BRACE_WHAT
            .captures(msg)
            .map(|pm| format!(" {}", public(pm[1].trim_end_matches('.'))))
            .unwrap_or_default();
        return format!(
            "Braces are unbalanced{}: a {{ or [ was not closed (or there is an extra }}), often several lines before the reported line. Every {{, [ and \\begin{{...}} needs its closing partner.",
            if what.is_empty() { String::new() } else { format!(" in the argument of{what}") }
        );
    }
    for (re, hint) in GENERIC.iter() {
        if re.is_match(msg) {
            return hint.to_string();
        }
    }
    String::new()
}

fn common_prefix_len(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

/// Closest names to a typo; a shared prefix counts extra (\footsizem -> \footnotesize rather than \fontsize).
pub fn close(word: &str, vocab: &HashSet<String>, n: usize, cutoff: f64) -> Vec<String> {
    if word.is_empty() {
        return vec![];
    }
    let mut scored: Vec<(f64, &String)> = Vec::new();
    for v in vocab {
        let r = difflib::ratio(word, v);
        if r < cutoff {
            continue;
        }
        let prefix = common_prefix_len(word, v);
        scored.push((r + 0.05 * (prefix.min(4) as f64), v));
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then_with(|| b.1.cmp(a.1)));
    scored.into_iter().take(n).map(|(_, v)| v.clone()).collect()
}

fn close_file(stem: &str, names: &HashSet<String>) -> Vec<String> {
    let sl = char_len(stem) as i64;
    let near: HashSet<String> = names.iter().filter(|x| (char_len(x) as i64 - sl).abs() <= 2).cloned().collect();
    close(stem, &near, 1, 0.8)
}

static CLS_STY_TEX: Lazy<Regex> = Lazy::new(|| rx(r"\.(cls|sty|tex)$", ""));

/// Line of the \documentclass/\usepackage/\input/\includegraphics that names this file.
fn load_line(src: &str, name: &str) -> Option<i128> {
    let stem = if CLS_STY_TEX.is_match(name) { rsplit_dot0(name) } else { name };
    let pat = format!(
        "{}{}{}",
        pyx::tr(
            r"\\(?:documentclass|usepackage|RequirePackage|input|include|includegraphics|LoadClass|bibliography|addbibresource)\s*\*?\s*(\[[^\]]*\])?\s*\{[^}]*",
            false
        ),
        regex::escape(stem),
        pyx::tr(r"(?:\.\w+)?\s*[,}]", false)
    );
    let re = Regex::new(&pat).unwrap();
    for (i, ln) in splitlines(src).into_iter().enumerate() {
        if re.is_match(&strip_comments(ln)) {
            return Some(i as i128 + 1);
        }
    }
    None
}

fn snippet(src: &str, line: Option<i128>, radius: i128) -> String {
    let lines = splitlines(src);
    let Some(line) = line else { return String::new() };
    if line == 0 || line > lines.len() as i128 {
        return String::new();
    }
    let mut out = Vec::new();
    let lo = (line - radius).max(1);
    let hi = (lines.len() as i128).min(line + radius);
    for n in lo..=hi {
        out.push(format!(
            "{} {:>4} | {}",
            if n == line { ">>" } else { "  " },
            n,
            clip(rstrip(lines[(n - 1) as usize]), 110)
        ));
    }
    out.join("\n")
}

/// (line in main.tex, description) for an error, mapping errors inside package files to the \usepackage.
fn where_(err: &TexError, src: &str) -> (Option<i128>, String) {
    if let Some(m) = FILE_NOT_FOUND.captures(&err.message) {
        if let Some(n) = load_line(src, &m[1]) {
            return (Some(n), format!("line {n}"));
        }
    }
    if err.file == "main.tex" || err.file.is_empty() || err.file.ends_with("/main.tex") {
        let desc = match err.line {
            Some(l) if l != 0 => format!("line {l}"),
            _ => String::new(),
        };
        return (err.line, desc);
    }
    let stem = rsplit_dot0(&err.file);
    let (before, after) = wb_around(stem, '}');
    let re = Regex::new(&format!(
        "{}{before}{}{after}",
        pyx::tr(r"\\(?:usepackage|input|RequirePackage|documentclass)\s*(\[[^\]]*\])?\s*\{", false),
        regex::escape(stem)
    ))
    .unwrap();
    for (i, ln) in splitlines(src).into_iter().enumerate() {
        if re.is_match(&strip_comments(ln)) {
            let n = i + 1;
            return (Some(n as i128), format!("line {n} (inside {})", err.file));
        }
    }
    (None, format!("inside {}", err.file))
}

static WS_RUN: Lazy<Regex> = Lazy::new(|| rx(r"\s+", ""));
static LINE_NUM: Lazy<Regex> = Lazy::new(|| rx(r"line (\d+)", ""));

fn norm_ws(s: &str) -> String {
    strip(&WS_RUN.replace_all(s, " ")).to_string()
}

/// Short report for the model: first error with source line and hint, then a few more one-liners.
pub fn explain(
    log: &str,
    src: &str,
    engine: &str,
    installed: Option<&HashSet<String>>,
    tried: Option<&[String]>,
    limit: usize,
) -> String {
    let errors: Vec<TexError> = parse_log(log)
        .into_iter()
        .filter(|e| !(e.message.starts_with("Emergency stop") || e.message.starts_with("==> Fatal error")))
        .collect();
    let eng = engine_or(engine);
    let mut tried_txt = String::new();
    if let Some(t) = tried {
        if t.len() > 1 {
            tried_txt = format!(" (tried {})", t.iter().map(|x| engine_or(x)).collect::<Vec<_>>().join(", "));
        }
    }
    let head = format!("LaTeX did not compile with {eng}{tried_txt}.");
    if errors.is_empty() {
        let joined = splitlines(log).into_iter().filter(|l| !strip(l).is_empty()).collect::<Vec<_>>().join("\n");
        let tail = pyx::tail_chars(&joined, 1200);
        return format!("{head} No TeX error was found in the log; its end:\n{tail}");
    }
    let first = &errors[0];
    let (mut line, where_desc) = where_(first, src);
    let msg = norm_ws(&first.message);
    let mut parts = vec![
        head,
        format!("First error{}: {msg}", if where_desc.is_empty() { String::new() } else { format!(" at {where_desc}") }),
    ];
    if msg.contains("Undefined control sequence") {
        if let Some(cs) = undefined_cs(first) {
            parts.last_mut().unwrap().push_str(&format!("  ->  {cs}"));
        }
    }
    let brace = BRACE_ERR.is_match(&msg) || errors.iter().skip(1).take(2).any(|e| BRACE_ERR.is_match(&e.message));
    let probs = if brace { brace_problems(src) } else { vec![] };
    if line.is_none() && !probs.is_empty() {
        // "File ended while scanning ..." has no line: show the unclosed {
        line = LINE_NUM.captures(&probs[0]).and_then(|bm| pyx::py_int(&bm[1]));
        if let Some(l) = line {
            if l != 0 {
                let last = parts.pop().unwrap();
                parts.push(last.replace("First error: ", &format!("First error (near line {l}): ")));
            }
        }
    }
    let snip = snippet(src, line, 1);
    if !snip.is_empty() {
        parts.push(snip);
    }
    let hint = hint_for(first, src, engine, installed);
    if !hint.is_empty() {
        parts.push(format!("Hint: {hint}"));
    }
    if !probs.is_empty() {
        parts.push(format!("Brace check: {}", probs.join("; ")));
    }
    let mut others: Vec<String> = Vec::new();
    let mut seen: HashSet<(Option<i128>, String)> = HashSet::new();
    seen.insert((first.line, msg.clone()));
    for e in errors.iter().skip(1) {
        let m2 = norm_ws(&e.message);
        let key = (e.line, m2.clone());
        if seen.contains(&key) {
            continue;
        }
        seen.insert(key);
        let (_, w2) = where_(e, src);
        let mut extra = String::new();
        if m2.contains("Undefined control sequence") {
            if let Some(cs) = undefined_cs(e) {
                extra = format!(" {cs}");
            }
        }
        others.push(format!("- {}: {}{extra}", if w2.is_empty() { "somewhere" } else { &w2 }, clip(&m2, 120)));
        if others.len() == 3 {
            break;
        }
    }
    if !others.is_empty() {
        parts.push(format!(
            "Later errors ({} more; often caused by the first):\n{}",
            errors.len() - 1,
            others.join("\n")
        ));
    }
    parts.push("Fix the source and call compile_latex again with the complete document.".into());
    let text = parts.join("\n");
    if char_len(&text) <= limit {
        text
    } else {
        format!("{}…", head_chars(&text, limit - 1))
    }
}

static MISSING1: Lazy<Regex> =
    Lazy::new(|| rx(r"Missing character: There is no (.{1,4}?) \(U\+([0-9A-F]+)\)", ""));
static MISSING2: Lazy<Regex> = Lazy::new(|| rx(r"Missing character: There is no (\S{1,2}) in font", ""));

/// Characters the font could not print (XeTeX/LuaTeX only warn about these).
pub fn missing_chars(log: &str) -> Vec<String> {
    let mut chars: Vec<String> = MISSING1.captures_iter(log).map(|c| c[1].to_string()).collect();
    chars.extend(MISSING2.captures_iter(log).map(|c| c[1].to_string()));
    let mut seen: Vec<String> = Vec::new();
    for c in chars {
        if !seen.contains(&c) {
            seen.push(c);
        }
    }
    seen.truncate(12);
    seen
}
