//! ocr._docx_text: python-docx's view of a .docx (body paragraphs, then body tables with merged-cell
//! expansion), ported from python-docx 1.x (Paragraph.text, Run.text, _Row.cells, _Cell.text).
//! Errors are the cases where python-docx raises (the Python gateway then answers HTTP 500).

use std::collections::HashMap;
use std::io::{Cursor, Read};

use quick_xml::events::Event;
use quick_xml::name::ResolveResult;
use quick_xml::NsReader;

const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const RT_OFFICE_DOCUMENT: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument";
const CT_DOCUMENT_MAIN: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";
const RELS_NS: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
const CT_NS: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
/// Parts python-docx parses as XML when opening a package (docx/__init__.py PartFactory).
const XML_PART_TYPES: &[&str] = &[
    "application/vnd.openxmlformats-package.core-properties+xml",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml",
    CT_DOCUMENT_MAIN,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml",
];

type R<T> = Result<T, String>;

#[derive(Debug, Default)]
struct El {
    ns: String,
    name: String,
    attrs: Vec<(String, String, String)>, // (ns, local, value)
    kids: Vec<Node>,
}

#[derive(Debug)]
enum Node {
    El(El),
    Text(String),
}

impl El {
    fn is(&self, ns: &str, name: &str) -> bool {
        self.ns == ns && self.name == name
    }
    fn children<'a>(&'a self, name: &'static str) -> impl Iterator<Item = &'a El> + 'a {
        self.kids.iter().filter_map(move |k| match k {
            Node::El(e) if e.is(W, name) => Some(e),
            _ => None,
        })
    }
    fn child(&self, name: &'static str) -> Option<&El> {
        self.children(name).next()
    }
    fn attr(&self, ns: &str, name: &str) -> Option<&str> {
        self.attrs.iter().find(|(n, l, _)| n == ns && l == name).map(|(_, _, v)| v.as_str())
    }
    /// lxml `.text`: text before the first child element.
    fn lead_text(&self) -> String {
        let mut s = String::new();
        for k in &self.kids {
            match k {
                Node::Text(t) => s.push_str(t),
                Node::El(_) => break,
            }
        }
        s
    }
}

fn parse_xml(data: &[u8]) -> R<El> {
    let mut rd = NsReader::from_reader(data);
    rd.config_mut().check_end_names = true;
    let mut stack: Vec<El> = vec![El::default()];
    let mut buf = Vec::new();
    let resolve = |rd: &NsReader<&[u8]>, e: &quick_xml::events::BytesStart| -> R<El> {
        let (ns, local) = rd.resolve_element(e.name());
        let ns = match ns {
            ResolveResult::Bound(n) => String::from_utf8_lossy(n.as_ref()).into_owned(),
            ResolveResult::Unbound => String::new(),
            ResolveResult::Unknown(p) => return Err(format!("unbound prefix {}", String::from_utf8_lossy(&p))),
        };
        let mut el = El { ns, name: String::from_utf8_lossy(local.as_ref()).into_owned(), ..Default::default() };
        for a in e.attributes() {
            let a = a.map_err(|e| e.to_string())?;
            let (ans, alocal) = rd.resolve_attribute(a.key);
            let ans = match ans {
                ResolveResult::Bound(n) => String::from_utf8_lossy(n.as_ref()).into_owned(),
                _ => String::new(),
            };
            let v = a.unescape_value().map_err(|e| e.to_string())?.into_owned();
            el.attrs.push((ans, String::from_utf8_lossy(alocal.as_ref()).into_owned(), v));
        }
        Ok(el)
    };
    loop {
        match rd.read_event_into(&mut buf).map_err(|e| format!("XML: {e}"))? {
            Event::Start(e) => {
                let el = resolve(&rd, &e)?;
                stack.push(el);
            }
            Event::Empty(e) => {
                let el = resolve(&rd, &e)?;
                stack.last_mut().expect("stack").kids.push(Node::El(el));
            }
            Event::End(_) => {
                let el = stack.pop().expect("stack");
                stack.last_mut().ok_or("unbalanced XML")?.kids.push(Node::El(el));
            }
            Event::Text(t) => {
                let s = t.unescape().map_err(|e| format!("XML: {e}"))?.into_owned();
                stack.last_mut().expect("stack").kids.push(Node::Text(s));
            }
            Event::CData(t) => {
                let s = String::from_utf8(t.into_inner().into_owned()).map_err(|e| e.to_string())?;
                stack.last_mut().expect("stack").kids.push(Node::Text(s));
            }
            Event::Eof => break,
            _ => {}
        }
        buf.clear();
    }
    if stack.len() != 1 {
        return Err("XML: unexpected end of document".into());
    }
    let doc = stack.pop().expect("root");
    doc.kids.into_iter().find_map(|k| if let Node::El(e) = k { Some(e) } else { None }).ok_or_else(|| "XML: no root".into())
}

// ------------------------------------------------------------------ text, as python-docx computes it
fn run_text(r: &El) -> String {
    let mut s = String::new();
    for k in &r.kids {
        let Node::El(e) = k else { continue };
        if e.ns != W {
            continue;
        }
        match e.name.as_str() {
            "t" => s.push_str(&e.lead_text()),
            "tab" | "ptab" => s.push('\t'),
            "cr" => s.push('\n'),
            "noBreakHyphen" => s.push('-'),
            "br" => {
                if e.attr(W, "type").unwrap_or("textWrapping") == "textWrapping" {
                    s.push('\n')
                }
            }
            _ => {}
        }
    }
    s
}

fn para_text(p: &El) -> String {
    let mut s = String::new();
    for k in &p.kids {
        let Node::El(e) = k else { continue };
        if e.is(W, "r") {
            s.push_str(&run_text(e));
        } else if e.is(W, "hyperlink") {
            for r in e.children("r") {
                s.push_str(&run_text(r));
            }
        }
    }
    s
}

fn decimal(v: &str) -> R<i64> {
    crate::py::to_int(&serde_json::Value::from(v)).ok_or_else(|| format!("invalid literal for int(): {v:?}"))
}

fn grid_span(tc: &El) -> R<i64> {
    match tc.child("tcPr").and_then(|p| p.child("gridSpan")) {
        None => Ok(1),
        Some(g) => decimal(g.attr(W, "val").ok_or("gridSpan without w:val")?),
    }
}

fn v_merge(tc: &El) -> Option<String> {
    let vm = tc.child("tcPr")?.child("vMerge")?;
    Some(vm.attr(W, "val").unwrap_or("continue").to_string())
}

fn grid_before(tr: &El) -> R<i64> {
    match tr.child("trPr").and_then(|p| p.child("gridBefore")) {
        None => Ok(0),
        Some(g) => decimal(g.attr(W, "val").ok_or("gridBefore without w:val")?),
    }
}

fn cell_text(tc: &El) -> String {
    tc.children("p").map(para_text).collect::<Vec<_>>().join("\n")
}

/// `_Row.cells` texts for row `ri` of `rows`.
fn row_cells(rows: &[&El], ri: usize) -> R<Vec<String>> {
    fn iter_tc(rows: &[&El], ri: usize, ci: usize, out: &mut Vec<String>) -> R<()> {
        let tcs: Vec<&El> = rows[ri].children("tc").collect();
        let tc = tcs[ci];
        if v_merge(tc).as_deref() == Some("continue") {
            // the tc at the same grid offset in the row above holds the content
            if ri == 0 {
                return Err("no tr above topmost tr in w:tbl".into());
            }
            let mut offset = grid_before(rows[ri])?;
            for t in &tcs[..ci] {
                offset += grid_span(t)?;
            }
            let above: Vec<&El> = rows[ri - 1].children("tc").collect();
            let mut remaining = offset - grid_before(rows[ri - 1])?;
            let mut found = None;
            for (i, t) in above.iter().enumerate() {
                if remaining < 0 {
                    break;
                }
                if remaining == 0 {
                    found = Some(i);
                    break;
                }
                remaining -= grid_span(t)?;
            }
            let i = found.ok_or_else(|| format!("no `tc` element at grid_offset={offset}"))?;
            return iter_tc(rows, ri - 1, i, out);
        }
        let text = cell_text(tc);
        for _ in 0..grid_span(tc)?.max(0) {
            out.push(text.clone());
        }
        Ok(())
    }
    let mut out = Vec::new();
    for ci in 0..rows[ri].children("tc").count() {
        iter_tc(rows, ri, ci, &mut out)?;
    }
    Ok(out)
}

// ------------------------------------------------------------------ the OPC package
fn read_part(zip: &mut zip::ZipArchive<Cursor<&[u8]>>, name: &str) -> R<Vec<u8>> {
    let mut f = zip.by_name(name).map_err(|_| format!("There is no item named '{name}' in the archive"))?;
    let mut v = Vec::new();
    f.read_to_end(&mut v).map_err(|e| e.to_string())?;
    Ok(v)
}

fn normpath(base_dir: &str, target: &str) -> String {
    let joined = if target.starts_with('/') { target.to_string() } else { format!("{base_dir}/{target}") };
    let mut parts: Vec<&str> = Vec::new();
    for seg in joined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    format!("/{}", parts.join("/"))
}

/// (partname, reltype) of the internal relationships in a .rels part.
fn rels(xml: &[u8], source_dir: &str) -> R<Vec<(String, String)>> {
    let root = parse_xml(xml)?;
    let mut out = Vec::new();
    for k in &root.kids {
        let Node::El(e) = k else { continue };
        if e.ns != RELS_NS || e.name != "Relationship" {
            continue;
        }
        if e.attr("", "TargetMode") == Some("External") {
            continue;
        }
        let target = e.attr("", "Target").ok_or("Relationship without Target")?;
        let ty = e.attr("", "Type").ok_or("Relationship without Type")?;
        out.push((normpath(source_dir, target), ty.into()));
    }
    Ok(out)
}

fn rels_name(partname: &str) -> String {
    let (dir, file) = partname.rsplit_once('/').unwrap_or(("", partname));
    format!("{}/_rels/{file}.rels", dir.trim_start_matches('/')).trim_start_matches('/').to_string()
}

/// Text of a .docx, or the error python-docx would raise.
pub fn docx_text(data: &[u8]) -> R<String> {
    let mut zip = zip::ZipArchive::new(Cursor::new(data)).map_err(|e| format!("BadZipFile: {e}"))?;
    let ct = parse_xml(&read_part(&mut zip, "[Content_Types].xml")?)?;
    let (mut defaults, mut overrides) = (HashMap::new(), HashMap::new());
    for k in &ct.kids {
        let Node::El(e) = k else { continue };
        if e.ns != CT_NS {
            continue;
        }
        let ctype = e.attr("", "ContentType").unwrap_or("").to_string();
        if e.name == "Default" {
            defaults.insert(e.attr("", "Extension").unwrap_or("").to_lowercase(), ctype);
        } else if e.name == "Override" {
            overrides.insert(e.attr("", "PartName").unwrap_or("").to_lowercase(), ctype);
        }
    }
    let content_type = |partname: &str| -> R<String> {
        if let Some(c) = overrides.get(&partname.to_lowercase()) {
            return Ok(c.clone());
        }
        let ext = partname.rsplit_once('.').map(|(_, e)| e.to_lowercase()).unwrap_or_default();
        defaults.get(&ext).cloned().ok_or_else(|| format!("no content type for partname '{partname}' in [Content_Types].xml"))
    };

    // walk every part reachable from the package relationships, as python-docx's PackageReader does
    let pkg_rels = if zip.index_for_name("_rels/.rels").is_some() {
        rels(&read_part(&mut zip, "_rels/.rels")?, "")?
    } else {
        Vec::new()
    };
    let mains: Vec<&String> = pkg_rels.iter().filter(|(_, t)| t == RT_OFFICE_DOCUMENT).map(|(p, _)| p).collect();
    let main = match mains.as_slice() {
        [one] => (*one).clone(),
        [] => return Err(format!("KeyError: no relationship of type '{RT_OFFICE_DOCUMENT}' in collection")),
        _ => return Err(format!("ValueError: multiple relationships of type '{RT_OFFICE_DOCUMENT}' in collection")),
    };
    let mut seen = std::collections::HashSet::new();
    let mut todo: Vec<String> = pkg_rels.iter().map(|(p, _)| p.clone()).collect();
    let mut document_xml = None;
    while let Some(part) = todo.pop() {
        if !seen.insert(part.clone()) {
            continue;
        }
        let blob = read_part(&mut zip, part.trim_start_matches('/'))?;
        let ctype = content_type(&part)?;
        if XML_PART_TYPES.contains(&ctype.as_str()) {
            let el = parse_xml(&blob)?;
            if part == main {
                document_xml = Some(el);
            }
        }
        let rn = rels_name(&part);
        if zip.index_for_name(&rn).is_some() {
            let dir = part.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
            todo.extend(rels(&read_part(&mut zip, &rn)?, dir)?.into_iter().map(|(p, _)| p));
        }
    }
    let main_ct = content_type(&main)?;
    if main_ct != CT_DOCUMENT_MAIN {
        return Err(format!("file is not a Word file, content type is '{main_ct}'"));
    }
    let doc = document_xml.ok_or("document part not parsed")?;
    let body = doc.child("body").ok_or("AttributeError: 'NoneType' object has no attribute 'p_lst'")?;

    let mut out: Vec<String> = body.children("p").map(para_text).filter(|t| !crate::py::strip(t).is_empty()).collect();
    for t in body.children("tbl") {
        let rows: Vec<&El> = t.children("tr").collect();
        let mut lines = Vec::new();
        for ri in 0..rows.len() {
            let cells = row_cells(&rows, ri)?;
            lines.push(cells.iter().map(|c| crate::py::strip(c)).collect::<Vec<_>>().join(" | "));
        }
        if !lines.is_empty() {
            out.push(lines.join("\n"));
        }
    }
    Ok(out.join("\n\n"))
}
