/* Private LLM: right-hand file panel for Open WebUI (served by services/docs at /docview/panel.js,
 * loaded by /static/loader.js).
 *
 *  - Documents the model makes (Documents tool) show as a card in the reply; "Open" shows the file here,
 *    and a freshly made document opens by itself.
 *  - Clicking a file you attached (in the message box or in a sent message) opens it here instead of
 *    Open WebUI's pop-up.
 *  - PDFs and images display directly; Word / PowerPoint / Excel / ODF / RTF are converted to PDF by the docs
 *    service; text, code, Markdown, LaTeX and CSV display as text.
 *
 * File ids are learned from Open WebUI's own API responses (uploads and chat loads), because the file chips in
 * the page don't carry them. If a future Open WebUI changes that, clicks simply fall through to its pop-up.
 */
(() => {
  if (window.__llmDocsPanel) return;
  window.__llmDocsPanel = true;

  const ID_RE = /^[0-9a-fA-F-]{8,64}$/;
  const OFFICE = /\.(docx?|odt|rtf|pptx?|odp|xlsx?|ods)$/i;
  const TEXT = /\.(txt|md|markdown|tex|bib|csv|tsv|json|ya?ml|toml|xml|html?|css|js|ts|py|java|c|h|cpp|hpp|rs|go|rb|php|sh|sql|log|ini|cfg|r|m|swift|kt)$/i;
  const IMAGE = /\.(png|jpe?g|gif|webp|bmp|svg)$/i;
  const known = new Map();                   // file name -> {id, name, mime}
  const autoOpened = new Set();

  // ------------------------------------------------------------------ learn file ids from API responses
  function nameOf(f) {
    return f.name || f.filename || (f.meta && f.meta.name) || (f.file && (f.file.filename || (f.file.meta && f.file.meta.name)));
  }
  function remember(f) {
    if (!f || typeof f !== "object") return;
    const id = (f.file && f.file.id) || f.id;
    const name = nameOf(f);
    if (typeof id !== "string" || !ID_RE.test(id) || typeof name !== "string" || !name) return;
    if (f.type === "image" && !IMAGE.test(name)) return;
    known.set(name, { id, name, mime: (f.meta && f.meta.content_type) || (f.file && f.file.meta && f.file.meta.content_type) || "" });
  }
  function scan(obj, depth) {
    if (!obj || typeof obj !== "object" || depth > 12) return;
    if (Array.isArray(obj)) { for (const x of obj) scan(x, depth + 1); return; }
    if (Array.isArray(obj.files)) obj.files.forEach(remember);
    if (obj.filename && obj.id && obj.meta) remember(obj);          // upload response / file record
    for (const k in obj) {
      const v = obj[k];
      if (v && typeof v === "object" && k !== "files") scan(v, depth + 1);
    }
  }
  const WATCH = /\/api\/v1\/(chats\/[^/?#]+|files\/?|files\/[^/?#]+)(\?|#|$)/;
  const of = window.fetch;
  window.fetch = async function (input, init) {
    const res = await of.apply(this, arguments);
    try {
      const url = typeof input === "string" ? input : (input && input.url) || "";
      if (WATCH.test(url) && res.ok && (res.headers.get("content-type") || "").includes("json")) {
        res.clone().json().then((j) => scan(j, 0)).catch(() => {});
      }
    } catch (e) { /* never break the app */ }
    return res;
  };
  const xopen = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (method, url) {
    try {
      if (WATCH.test(String(url))) {
        this.addEventListener("load", () => {
          try { if (this.status < 300) scan(JSON.parse(this.responseText), 0); } catch (e) {}
        });
      }
    } catch (e) {}
    return xopen.apply(this, arguments);
  };

  // ------------------------------------------------------------------ panel
  const css = document.createElement("style");
  css.textContent = `
#llm-docs-panel{position:fixed;top:0;right:0;bottom:0;width:var(--llm-docs-w,48vw);z-index:9990;display:none;flex-direction:column;
  background:#fff;color:#151821;border-left:1px solid rgba(128,128,128,.25);box-shadow:-8px 0 30px rgba(0,0,0,.08)}
html.dark #llm-docs-panel{background:#16181d;color:#e8eaf0}
html.llm-docs-open #llm-docs-panel{display:flex}
@media (min-width:900px){html.llm-docs-open body{padding-right:var(--llm-docs-w,48vw)!important}}
@media (max-width:899px){#llm-docs-panel{width:100vw!important;border-left:0}}
#llm-docs-panel .hd{display:flex;align-items:center;gap:8px;padding:10px 12px;border-bottom:1px solid rgba(128,128,128,.2);min-height:48px;box-sizing:border-box}
#llm-docs-panel .nm{flex:1;min-width:0;font:600 14px/1.3 system-ui,sans-serif;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#llm-docs-panel .hd button,#llm-docs-panel .hd a{border:0;background:rgba(128,128,128,.14);color:inherit;border-radius:8px;padding:6px 10px;
  font:13px system-ui,sans-serif;cursor:pointer;text-decoration:none;white-space:nowrap}
#llm-docs-panel .hd button:hover,#llm-docs-panel .hd a:hover{background:rgba(128,128,128,.26)}
#llm-docs-panel .hd .x{background:transparent;font-size:20px;line-height:1;padding:4px 8px}
#llm-docs-panel .bd{flex:1;min-height:0;overflow:auto;position:relative}
#llm-docs-panel .bd.fr{overflow:hidden}
#llm-docs-panel iframe{width:100%;height:100%;border:0;display:block;background:#525659}
#llm-docs-panel img{max-width:100%;display:block;margin:16px auto}
#llm-docs-panel pre{margin:0;padding:16px;font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre-wrap;word-break:break-word}
#llm-docs-panel .msg{padding:32px 20px;text-align:center;opacity:.75;font:14px/1.5 system-ui,sans-serif}
#llm-docs-panel .grip{position:absolute;left:-4px;top:0;bottom:0;width:8px;cursor:col-resize}
@media (max-width:899px){#llm-docs-panel .grip{display:none}}`;
  (document.head || document.documentElement).appendChild(css);

  let panel, cur = null;
  const DOCVIEW = (window.__llmDocsBase || "") + "/docview";   // set by loader.js when opened on localhost:8080
  const contentUrl = (f) => "/api/v1/files/" + encodeURIComponent(f.id) + "/content";
  const downloadUrl = (f) => contentUrl(f) + "?attachment=true";

  function setWidth(px) {
    const w = Math.max(340, Math.min(px, window.innerWidth - 360));
    document.documentElement.style.setProperty("--llm-docs-w", w + "px");
    try { localStorage.setItem("llm-docs-w", String(w)); } catch (e) {}
  }
  function build() {
    panel = document.createElement("aside");
    panel.id = "llm-docs-panel";
    panel.setAttribute("aria-label", "File preview");
    panel.innerHTML = '<div class="grip" title="Drag to resize"></div><div class="hd"><span class="nm"></span>' +
      '<a class="nt" target="_blank" rel="noopener" title="Open in a new tab">New tab</a>' +
      '<button type="button" class="dl">Download</button><button type="button" class="x" aria-label="Close">&times;</button></div>' +
      '<div class="bd"></div>';
    document.body.appendChild(panel);
    panel.querySelector(".x").addEventListener("click", close);
    panel.querySelector(".dl").addEventListener("click", () => cur && download(cur));
    const grip = panel.querySelector(".grip");
    grip.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      grip.setPointerCapture(e.pointerId);
      const iframes = panel.querySelectorAll("iframe");
      iframes.forEach((f) => (f.style.pointerEvents = "none"));
      const move = (ev) => setWidth(window.innerWidth - ev.clientX);
      const up = () => { grip.removeEventListener("pointermove", move); iframes.forEach((f) => (f.style.pointerEvents = "")); };
      grip.addEventListener("pointermove", move);
      grip.addEventListener("pointerup", up, { once: true });
    });
    let w = 0;
    try { w = parseInt(localStorage.getItem("llm-docs-w") || "0", 10); } catch (e) {}
    setWidth(w || Math.round(window.innerWidth * 0.46));
  }
  function close() {
    document.documentElement.classList.remove("llm-docs-open");
    if (panel) panel.querySelector(".bd").innerHTML = "";
    cur = null;
  }
  function download(f) {
    const a = document.createElement("a");
    a.href = downloadUrl(f);
    a.download = f.name;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }
  function message(text) {
    const d = document.createElement("div");
    d.className = "msg";
    d.textContent = text;
    return d;
  }
  async function open(f) {
    if (!panel) build();
    cur = f;
    panel.querySelector(".nm").textContent = f.name;
    panel.querySelector(".nm").title = f.name;
    const body = panel.querySelector(".bd");
    body.innerHTML = "";
    body.classList.remove("fr");
    const isPdf = /\.pdf$/i.test(f.name) || f.mime === "application/pdf";
    const nt = panel.querySelector(".nt");
    nt.href = isPdf ? contentUrl(f) : OFFICE.test(f.name) ? DOCVIEW + "/preview/" + encodeURIComponent(f.id) : downloadUrl(f);
    document.documentElement.classList.add("llm-docs-open");
    if (isPdf || OFFICE.test(f.name)) {
      const loading = message(OFFICE.test(f.name) ? "Converting for preview…" : "Loading…");
      body.appendChild(loading);
      const fr = document.createElement("iframe");
      body.classList.add("fr");
      fr.title = f.name;
      fr.style.visibility = "hidden";
      fr.addEventListener("load", () => { loading.remove(); fr.style.visibility = ""; });
      fr.src = isPdf ? contentUrl(f) : DOCVIEW + "/preview/" + encodeURIComponent(f.id);
      body.appendChild(fr);
    } else if (IMAGE.test(f.name) || (f.mime || "").startsWith("image/")) {
      const img = document.createElement("img");
      img.alt = f.name;
      img.src = contentUrl(f);
      body.appendChild(img);
    } else if (TEXT.test(f.name) || (f.mime || "").startsWith("text/")) {
      body.appendChild(message("Loading…"));
      try {
        const r = await of(contentUrl(f), { credentials: "same-origin" });
        if (!r.ok) throw new Error(String(r.status));
        let t = await r.text();
        if (t.length > 400000) t = t.slice(0, 400000) + "\n\n… (truncated; download for the full file)";
        if (cur !== f) return;
        const pre = document.createElement("pre");
        pre.textContent = t;                        // shown as text, never rendered
        body.innerHTML = "";
        body.appendChild(pre);
      } catch (e) {
        body.innerHTML = "";
        body.appendChild(message("Couldn't load this file."));
      }
    } else {
      body.appendChild(message("No preview for this file type. Use Download to open it."));
    }
  }
  window.llmDocsOpen = open;

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && document.documentElement.classList.contains("llm-docs-open") &&
        !document.querySelector('[role="dialog"]')) close();
  });

  // ------------------------------------------------------------------ cards from the Documents tool
  function fromFrame(win) {
    for (const f of document.querySelectorAll("iframe")) if (f.contentWindow === win) return f;
    return null;
  }
  window.addEventListener("message", (e) => {
    const d = e.data;
    if (!d || d.source !== "llm-docs" || !d.file || !fromFrame(e.source)) return;
    const f = { id: String(d.file.id || ""), name: String(d.file.name || "file"), mime: String(d.file.mime || "") };
    if (!ID_RE.test(f.id)) return;
    known.set(f.name, f);
    if (d.action === "open") open(f);
    else if (d.action === "download") download(f);
    else if (d.action === "hello") {
      // Cards saved before 2026-11-29 01:50 could report a height of 0 (frame collapsed to nothing) or never
      // resize (150 px gap). Repair the frame from here once the card has had its chance to report.
      const frame = fromFrame(e.source);
      const fix = () => {
        const h = frame.getBoundingClientRect().height;
        if (h < 40) frame.style.height = "64px";
      };
      [300, 1500].forEach((t) => setTimeout(fix, t));
      try { e.source.postMessage({ source: "llm-docs-host", dark: document.documentElement.classList.contains("dark") }, "*"); } catch (err) {}
      const fresh = typeof d.created === "number" && Math.abs(Date.now() / 1000 - d.created) < 90;
      if (fresh && !autoOpened.has(f.id)) { autoOpened.add(f.id); open(f); }
    }
  });

  // ------------------------------------------------------------------ attached files: open here, not in the pop-up
  document.addEventListener("click", (e) => {
    if (e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey) return;
    const t = e.target;
    if (!t || !t.closest || t.closest("#llm-docs-panel")) return;
    const btn = t.closest("button");
    if (!btn) return;
    // the small "remove" button inside a chip is its own nested button / has an aria-label
    if (btn.getAttribute("aria-label") && /remove|delete/i.test(btn.getAttribute("aria-label"))) return;
    if (btn.closest('[role="menu"], nav, #sidebar')) return;
    const text = (btn.textContent || "").trim();
    if (!text || text.length > 400) return;
    let hit = null;
    for (const [name, f] of known) {
      if (text === name || text.startsWith(name)) { if (!hit || name.length > hit.name.length) hit = f; }
    }
    if (!hit) return;
    e.preventDefault();
    e.stopPropagation();
    open(hit);
  }, true);
})();
