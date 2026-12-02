"""Jarvis source display for Open WebUI's built-in web tools (imported by scripts/webui.sh before the app starts).

What the user asked for (2026-11-30): source icons in the activity area next to the thinking, NOT
Perplexity-style [1] markers or links inside the answer text.

1. search_web: after each search, emit Open WebUI's native `web_search` status ("Searched N sites" with a
   favicon per site; click to expand the list). Results accumulate per message, so 3 searches show one
   growing list instead of three entries. Upstream only emits this status in the legacy (non-native)
   search mode, never for the native search_web tool.
2. fetch_url: keep emitting the opened page as a source (the favicon chips under the answer), but drop the
   RAG citation template upstream appends to the tool result. That template asks the model to write
   [1]-style markers after every statement.

Monkeypatches by module attribute, so an Open WebUI upgrade that renames these functions makes the patch
log a warning and do nothing, rather than breaking chats. Re-check after upgrading (see the README).
"""

import json
import logging
from collections import OrderedDict
from typing import Optional

from fastapi import Request

log = logging.getLogger("jarvis_sources")
_MAX_MESSAGES = 256
_seen: "OrderedDict[str, list[dict]]" = OrderedDict()


def _install() -> None:
    from open_webui.tools import builtin as B
    from open_webui.utils import middleware as M
    from open_webui.utils import tools as T

    orig_search = getattr(B, "search_web", None)
    if orig_search is None or getattr(T, "search_web", None) is not orig_search:
        log.warning("jarvis_sources: search_web not found where expected; source status disabled")
    else:
        async def search_web(
            query: str,
            count: Optional[int] = None,
            __request__: Request = None,
            __user__: dict = None,
            __event_emitter__: callable = None,
            __metadata__: dict = None,
        ) -> str:
            out = await orig_search(query, count, __request__=__request__, __user__=__user__)
            try:
                res = json.loads(out)
                if __event_emitter__ and isinstance(res, list) and res:
                    key = str((__metadata__ or {}).get("message_id") or id(__event_emitter__))
                    items = _seen.setdefault(key, [])
                    _seen.move_to_end(key)
                    while len(_seen) > _MAX_MESSAGES:
                        _seen.popitem(last=False)
                    known = {i["link"] for i in items}
                    for r in res:
                        link = r.get("link")
                        if link and link not in known:
                            items.append({"title": r.get("title") or link, "link": link})
                            known.add(link)
                    await __event_emitter__({"type": "status", "data": {
                        "action": "web_search", "description": "Searched {{count}} sites",
                        "urls": [i["link"] for i in items], "items": list(items), "done": True}})
            except Exception as e:  # never let display code break a search
                log.warning(f"jarvis_sources: status emit failed: {e}")
            return out

        search_web.__name__ = "search_web"
        search_web.__doc__ = orig_search.__doc__
        B.search_web = search_web
        T.search_web = search_web

    orig_twc = getattr(M, "tool_result_with_citations", None)
    if orig_twc is None or not hasattr(M, "get_citation_source_from_tool_result"):
        log.warning("jarvis_sources: citation hook not found; [n] markers stay on for fetch_url")
        return

    async def tool_result_with_citations(name, params, result, tool, model, source_ids, user_message, event_emitter):
        if name != "fetch_url" or not result:
            return await orig_twc(name, params, result, tool, model, source_ids, user_message, event_emitter)
        content = M.tool_result_content(result)
        capabilities = model.get("info", {}).get("meta", {}).get("capabilities") or {}
        if capabilities.get("citations", True) and event_emitter:
            try:
                for source in M.get_citation_source_from_tool_result(name, params, result, (tool or {}).get("tool_id", "")):
                    await event_emitter({"type": "source", "data": source})
            except Exception as e:
                log.warning(f"jarvis_sources: source emit failed: {e}")
        return content  # no citation template: the answer stays free of [n] markers

    M.tool_result_with_citations = tool_result_with_citations
    log.info("jarvis_sources: installed (search status + fetch sources, no inline markers)")


_install()
