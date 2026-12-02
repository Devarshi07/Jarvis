/* Private LLM customizations for Open WebUI:
 *  - "API keys" in the user menu (click your name, bottom left), opening /keys in a pop-up
 *  - the model name is a fixed label (one model; no picker)
 *  - an effort switch (Fast / Low / Medium / High) next to the model name, and in the Admin Panel bar
 *  - Admin Panel: "Invites" (invite links) and "API keys" (all users' keys) tabs
 *  - the same chat restrictions for admins as for users (no Model controls, no Advanced Parameters)
 *  - no suggestions / recent chats under the message box on a new chat
 *  - finished thinking blocks ("Thought for 3 seconds") are hidden; the live "Thinking..." indicator stays

 * Open WebUI loads /static/loader.js on every page as its customization hook; Tailscale Funnel routes that one
 * path to the key service (services/api_keys, 127.0.0.1:8002), so Open WebUI itself is not modified.
 * It opens the /keys page in a same-origin pop-up. If a future Open WebUI changes the menu, the item simply
 * doesn't appear; /keys keeps working directly.
 */
(() => {
  if (window.__llmKeysLoader) return;
  window.__llmKeysLoader = true;

  const KEY_ICON = '<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="size-3.5" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M15.75 5.25a3 3 0 0 1 3 3m3 0a6 6 0 0 1-7.029 5.912c-.563-.097-1.159.026-1.563.43L10.5 17.25H8.25v2.25H6v2.25H2.25v-2.818c0-.597.237-1.17.659-1.591l6.499-6.499c.404-.404.527-1 .43-1.563A6 6 0 1 1 21.75 8.25Z"/></svg>';

  function closeModal() {
    const m = document.getElementById("llm-keys-modal");
    if (m) m.remove();
    document.removeEventListener("keydown", onKey, true);
  }
  function onKey(e) { if (e.key === "Escape") { e.stopPropagation(); closeModal(); } }

  // The key manager (/keys) is served only on the public URL (Funnel routes it to the key service). When the
  // chat is opened another way (http://localhost:8080, the tailnet IP, …) open it there in a new tab instead.
  const PUBLIC_URL = "https://your-host.ts.net";

  function openModal(view) {
    if (location.origin !== PUBLIC_URL) {
      window.open(PUBLIC_URL + "/keys" + (view === "admin" ? "?view=admin" : ""), "_blank", "noopener");
      return;
    }
    closeModal();
    const dark = document.documentElement.classList.contains("dark");
    const m = document.createElement("div");
    m.id = "llm-keys-modal";
    m.setAttribute("role", "dialog");
    m.setAttribute("aria-modal", "true");
    m.setAttribute("aria-label", "API keys");
    m.style.cssText = "position:fixed;inset:0;z-index:99999;display:flex;align-items:center;justify-content:center;" +
      "background:rgba(0,0,0,.55);padding:16px";
    m.innerHTML =
      '<div style="position:relative;width:100%;max-width:960px;height:min(88vh,900px);border-radius:16px;overflow:hidden;' +
      'box-shadow:0 20px 60px rgba(0,0,0,.4);background:' + (dark ? "#0f1115" : "#f6f7fb") + '">' +
      '<button type="button" aria-label="Close" style="position:absolute;top:10px;right:12px;z-index:1;width:32px;height:32px;' +
      'border:0;border-radius:8px;cursor:pointer;font-size:20px;line-height:32px;background:transparent;color:' +
      (dark ? "#e8eaf0" : "#151821") + '">&times;</button>' +
      '<iframe title="API keys" src="/keys?embed=1&theme=' + (dark ? "dark" : "light") + (view === "admin" ? "&view=admin" : "") +
      '" style="width:100%;height:100%;border:0;display:block"></iframe></div>';
    m.addEventListener("click", (e) => { if (e.target === m) closeModal(); });
    m.querySelector("button").addEventListener("click", closeModal);
    document.body.appendChild(m);
    document.addEventListener("keydown", onKey, true);
  }

  function addMenuItem(menu) {
    if (menu.querySelector("[data-llm-keys]")) return;
    const items = [...menu.querySelectorAll('[role="menuitem"]')];
    const signOut = items[items.length - 1];
    const settings = items[items.length - 2];
    // Only the user menu: its last two items are Settings and Sign Out (English UI; other menus are left alone).
    // Match the label element, not the whole item: items also hold an icon and a keyboard-shortcut hint.
    const hasLabel = (el, text) => [el, ...el.querySelectorAll("div, span")].some((d) => d.textContent.trim() === text);
    if (!signOut || !settings || !hasLabel(settings, "Settings") || !hasLabel(signOut, "Sign Out")) return;
    const item = document.createElement("button");
    item.type = "button";
    item.setAttribute("role", "menuitem");
    item.dataset.llmKeys = "1";
    item.className = settings.className;
    item.innerHTML = '<div class="self-center">' + KEY_ICON + '</div><div class="self-center truncate">API keys</div>';
    item.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));   // close the menu
      setTimeout(() => openModal(), 0);
    });
    settings.after(item);
  }

  // ------------------------------------------------------------------ single model: no picker
  // The service runs one model, so the model name in the chat header is a fixed label, not a dropdown.
  // (Open WebUI's own settings also turn off multi-model chats and the chat controls panel for users.)
  const MODEL_BTN = "model-selector-model-button";
  const style = document.createElement("style");
  style.textContent =
    "#" + MODEL_BTN + "{cursor:default!important} #" + MODEL_BTN + " svg{display:none!important}" +
    ".llm-effort{display:inline-flex;flex-shrink:0;align-self:center;margin-left:10px;padding:2px;gap:2px;border-radius:999px;" +
    "border:1px solid rgba(128,128,128,.28);font-size:12.5px;line-height:1;user-select:none}" +
    ".llm-effort button{border:0;background:transparent;color:inherit;opacity:.65;padding:5px 10px;border-radius:999px;cursor:pointer;font:inherit}" +
    ".llm-effort button:hover{opacity:1}" +
    ".llm-effort button[aria-pressed=true]{opacity:1;background:rgba(128,128,128,.2);font-weight:600}";
  (document.head || document.documentElement).appendChild(style);
  document.addEventListener("click", (e) => {               // capture phase: runs before the dropdown's own handler
    if (e.target.closest && e.target.closest("#" + MODEL_BTN)) { e.preventDefault(); e.stopPropagation(); }
  }, true);
  document.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " " || e.key === "ArrowDown") && document.activeElement &&
        document.activeElement.id === MODEL_BTN) { e.preventDefault(); e.stopPropagation(); }
  }, true);

  // ------------------------------------------------------------------ effort: Fast / Low / Medium / High
  // Stored per browser. Each chat request carries reasoning_effort (the gateway turns it into a thinking-token
  // budget for vLLM) plus chat_template_kwargs.enable_thinking (so Fast still works on a gateway without the
  // reasoning_effort mapping). Open WebUI passes both through. Default is High = Qwen3.5's own unlimited thinking.
  const EFFORTS = [
    { id: "fast", effort: "none", label: "Fast", title: "Fast: answers right away, no thinking. Best for chat, rewriting, quick facts." },
    { id: "low", effort: "low", label: "Low", title: "Low effort: thinks briefly (about 1,000 tokens) before answering." },
    { id: "medium", effort: "medium", label: "Medium", title: "Medium effort: thinks up to about 4,000 tokens. Good for most questions." },
    { id: "high", effort: "high", label: "High", title: "High effort: thinks as long as it needs. Slowest; best for hard math, code and puzzles." },
  ];
  const getEffort = () => {
    let v = null;
    try { v = localStorage.getItem("llm-effort"); } catch {}
    if (v === "think") v = "high";                               // setting saved by the earlier Fast/Think switch
    return EFFORTS.some((e) => e.id === v) ? v : "high";
  };
  const setEffort = (v) => { try { localStorage.setItem("llm-effort", v); } catch {} renderEffort(); };

  function renderEffort() {
    const cur = getEffort();
    document.querySelectorAll(".llm-effort button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.effort === cur)));
  }

  function addEffort() {
    const btn = document.getElementById(MODEL_BTN);
    if (!btn) return;
    btn.title = "This service uses one model";
    const root = btn.closest(".flex-col") || btn.parentElement;     // ModelSelector's root; its first child is the row
    const row = (root && root.firstElementChild) || btn.parentElement;
    if (!row || row.querySelector(".llm-effort")) return;
    row.appendChild(effortBox());
    renderEffort();
  }

  function effortBox() {
    const box = document.createElement("div");
    box.className = "llm-effort";
    box.setAttribute("role", "group");
    box.setAttribute("aria-label", "Effort");
    for (const ef of EFFORTS) {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.effort = ef.id;
      b.textContent = ef.label;
      b.title = ef.title;
      b.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); setEffort(ef.id); });
      box.appendChild(b);
    }
    return box;
  }

  // ------------------------------------------------------------------ same restrictions for admins
  // Open WebUI never applies permissions to admins. Users already lose these through permissions
  // (chat.controls / chat.params off); hide them for admins too so every account sees the same chat.
  //   - "Model controls" (knob button next to the model name in the message bar) and its Controls panel
  //   - Settings -> General -> Advanced Parameters
  //   - the area under the message box on a new chat (prompt suggestions, or recent chats when there are none;
  //     recent chats stay in the sidebar). Open WebUI's only container with this height class.
  const HIDE_FOR_EVERYONE = 'button[aria-label="Model controls"]{display:none!important}' +
    '.min-h-\\[10\\.5rem\\]{display:none!important}';
  style.textContent += HIDE_FOR_EVERYONE;

  function hideAdvancedParams() {
    // A settings section whose heading is "Advanced Parameters" (Settings -> General)
    // Settings sections are <section><h3>Title</h3>…</section>; a narrow selector keeps streaming updates cheap
    document.querySelectorAll("section > h3").forEach((el) => {
      if (el.textContent.trim() === "Advanced Parameters") {
        const section = el.parentElement;
        if (section && !section.dataset.llmHidden && section.textContent.includes("Model parameters")) {
          section.dataset.llmHidden = "1";
          section.style.display = "none";
        }
      }
    });
  }

  // ------------------------------------------------------------------ hide finished thinking
  // Open WebUI shows the model's reasoning as a collapsible "Thought for N seconds" block above each answer.
  // Hide it once thinking is done (the block's header button then reads "Thought..."); while the model is still
  // thinking the header says "Thinking..." and stays visible, so users can see it working.
  const THOUGHT_RE = /^Thought( for .+)?$/;
  function hideThoughts() {
    document.querySelectorAll("button[aria-expanded]").forEach((b) => {
      const block = b.parentElement;
      if (!block || block.dataset.llmThought || !THOUGHT_RE.test(b.textContent.trim())) return;
      block.dataset.llmThought = "1";
      block.style.display = "none";
    });
  }

  // ------------------------------------------------------------------ Admin Panel: API keys tab + effort switch
  function adminBar() {
    const evals = document.querySelector('a[href="/admin/evaluations"]');
    if (!evals) return;
    const tabs = evals.parentElement;
    if (!tabs.querySelector("[data-llm-invites-tab]")) {
      // Invite links (services/invite_gateway, /invites). Served only on the public URL via Funnel.
      const inactive = [...tabs.querySelectorAll("a")].find((a) => a.className.includes("text-base-300")) || evals;
      const inv = document.createElement("a");
      inv.href = PUBLIC_URL + "/invites";
      inv.dataset.llmInvitesTab = "1";
      inv.draggable = false;
      inv.className = inactive.className;
      inv.textContent = "Invites";
      inv.title = "Create and manage invite links";
      inv.addEventListener("click", (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.button === 1) return;   // browser handles new-tab clicks
        e.preventDefault();
        if (location.origin === PUBLIC_URL) location.href = "/invites";
        else window.open(PUBLIC_URL + "/invites", "_blank", "noopener");
      });
      tabs.appendChild(inv);
    }
    if (!tabs.querySelector("[data-llm-keys-tab]")) {
      const inactive = [...tabs.querySelectorAll("a")].find((a) => a.className.includes("text-base-300")) || evals;
      const tab = document.createElement("a");
      tab.href = "/keys";
      tab.dataset.llmKeysTab = "1";
      tab.draggable = false;
      tab.className = inactive.className;
      tab.textContent = "API keys";
      tab.addEventListener("click", (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.button === 1) return;   // new tab: open the full page
        e.preventDefault();
        openModal("admin");
      });
      tabs.appendChild(tab);
    }
    const bar = tabs.parentElement;                                   // the full-width row holding the tabs
    if (bar && !bar.querySelector(".llm-effort")) {
      const wrap = document.createElement("div");
      wrap.style.cssText = "margin-left:auto;display:flex;align-items:center;gap:6px;font-size:12.5px;opacity:.9";
      wrap.innerHTML = '<span style="opacity:.6">Effort</span>';
      wrap.appendChild(effortBox());
      wrap.querySelector(".llm-effort").style.marginLeft = "0";
      bar.appendChild(wrap);
      renderEffort();
    }
  }

  const origFetch = window.fetch;
  window.fetch = function (input, init) {
    try {
      const url = typeof input === "string" ? input : (input && input.url) || "";
      if (init && typeof init.body === "string" && /\/api\/chat\/completions(\?|$)/.test(url) &&
          String(init.method || "GET").toUpperCase() === "POST") {
        const body = JSON.parse(init.body);
        const ef = EFFORTS.find((e) => e.id === getEffort());
        body.reasoning_effort = ef.effort;
        body.chat_template_kwargs = Object.assign({}, body.chat_template_kwargs, { enable_thinking: ef.id !== "fast" });
        init = Object.assign({}, init, { body: JSON.stringify(body) });
      }
    } catch (err) { /* never break chat: send the request unchanged */ }
    return origFetch.call(this, input, init);
  };

  const scan = () => {
    document.querySelectorAll('[role="menu"]').forEach(addMenuItem);
    addEffort();
    adminBar();
    hideAdvancedParams();
    hideThoughts();
  };
  let queued = false;                                   // at most one scan per animation frame
  new MutationObserver(() => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; scan(); });
  }).observe(document.documentElement, { childList: true, subtree: true });
  window.llmOpenApiKeys = openModal;   // also callable from the console or a banner link

  // ------------------------------------------------------------------ file side panel (services/docs)
  // Previews for attached files and for documents the model makes. Served by llm-docs at /docview/panel.js;
  // if that service is down, the script fails to load and Open WebUI's own file pop-up keeps working.
  // On the public URL Funnel routes /docview to llm-docs. Opened directly on this machine (localhost:8080),
  // Open WebUI has no /docview, so fall back to the docs service's own port.
  const loadPanel = (src, onerror) => {
    const s = document.createElement("script");
    s.src = src;
    s.async = true;
    if (onerror) s.onerror = onerror;
    (document.head || document.documentElement).appendChild(s);
  };
  loadPanel("/docview/panel.js", () => {
    if (!/^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname)) return;
    window.__llmDocsBase = location.protocol + "//" + location.hostname + ":8003";
    loadPanel(window.__llmDocsBase + "/docview/panel.js");
  });
})();
