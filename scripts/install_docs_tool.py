#!/usr/bin/env python3
"""Install or update the "Documents" tool (services/docs/openwebui_tool.py) in Open WebUI's database,
share it with all users (read), and turn it on by default for the qwen3.5-9b model.

Safe while Open WebUI is running: one short SQLite transaction (WAL). No restart is needed after an update: Open
WebUI reads the tool row on every request and reloads the module when the stored code changes (open_webui/utils/
tools.py get_tools). Backs up webui.db first.
Usage:  envs/webui/bin/python scripts/install_docs_tool.py
"""
from __future__ import annotations

import inspect
import json
import re
import shutil
import sqlite3
import sys
import time
import types
import typing
import uuid
from pathlib import Path

ROOT = Path.home() / "llm-inference"
DB = ROOT / "webui-data/webui.db"
SRC = ROOT / "services/docs/openwebui_tool.py"
TOOL_ID = "documents"
MODELS = ["qwen3.5-9b"]
JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def frontmatter(src: str) -> dict:
    m = re.match(r'\s*"""(.*?)"""', src, re.S)
    out = {}
    for line in (m.group(1) if m else "").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


def load_tools_class(src: str):
    """Exec the tool with Open WebUI's imports stubbed out: only signatures and docstrings are needed here."""
    for name in ("open_webui", "open_webui.models", "open_webui.models.files", "open_webui.storage",
                 "open_webui.storage.provider"):
        mod = types.ModuleType(name)
        mod.FileForm = mod.Files = mod.Storage = object
        sys.modules.setdefault(name, mod)
    ns: dict = {}
    exec(compile(src, str(SRC), "exec"), ns)
    return ns["Tools"]


def spec_for(fn) -> dict:
    """OpenAI function spec in the shape Open WebUI stores (name, description, parameters)."""
    doc = inspect.getdoc(fn) or ""
    desc_lines, params = [], {}
    for line in doc.splitlines():
        m = re.match(r"\s*:param (\w+):\s*(.*)", line)
        if m:
            params[m.group(1)] = m.group(2).strip()
        elif not params:
            desc_lines.append(line.strip())
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn)
    props, required = {}, []
    for name, p in sig.parameters.items():
        if name == "self" or name.startswith("__"):
            continue
        props[name] = {"type": JSON_TYPES.get(hints.get(name, str), "string"), "description": params.get(name, "")}
        if p.default is inspect.Parameter.empty:
            required.append(name)
        else:
            props[name]["default"] = p.default
    return {"name": fn.__name__, "description": " ".join(l for l in desc_lines if l),
            "parameters": {"type": "object", "properties": props, "required": required}}


def main() -> int:
    src = SRC.read_text()
    fm = frontmatter(src)
    Tools = load_tools_class(src)
    specs = [spec_for(getattr(Tools, n)) for n in dir(Tools)
             if not n.startswith("_") and callable(getattr(Tools, n)) and not inspect.isclass(getattr(Tools, n))]
    meta = {"description": fm.get("description", ""), "manifest": fm, "has_user_valves": False}

    backup = DB.with_name(f"webui.db.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(DB, backup)
    print(f"backup: {backup}")
    con = sqlite3.connect(DB, timeout=30)
    now = int(time.time())
    admin = con.execute("select id from user where role = 'admin' order by created_at limit 1").fetchone()[0]
    names = ", ".join(s["name"] for s in specs)
    if con.execute("select 1 from tool where id = ?", (TOOL_ID,)).fetchone():
        con.execute("update tool set name=?, content=?, specs=?, meta=?, updated_at=? where id=?",
                    (fm.get("title", "Documents"), src, json.dumps(specs), json.dumps(meta), now, TOOL_ID))
        print(f"  ~ tool {TOOL_ID} updated ({names}); Open WebUI picks up the new code on the next tool call")
    else:
        con.execute("insert into tool (id, user_id, name, content, specs, meta, valves, updated_at, created_at, is_active)"
                    " values (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (TOOL_ID, admin, fm.get("title", "Documents"), src, json.dumps(specs), json.dumps(meta), "{}", now, now))
        print(f"  + tool {TOOL_ID} installed ({names})")
    if not con.execute("select 1 from access_grant where resource_type='tool' and resource_id=? and principal_id='*'",
                       (TOOL_ID,)).fetchone():
        con.execute("insert into access_grant (id, resource_type, resource_id, principal_type, principal_id, permission,"
                    " created_at) values (?, 'tool', ?, 'user', '*', 'read', ?)", (str(uuid.uuid4()), TOOL_ID, now))
        print(f"  + tool {TOOL_ID} shared with all users (read)")
    for model_id in MODELS:
        row = con.execute("select meta from model where id = ?", (model_id,)).fetchone()
        if row is None:
            print(f"  ! model {model_id} not in DB, skipped")
            continue
        m = json.loads(row[0] or "{}")
        ids = list(m.get("toolIds") or [])
        if TOOL_ID not in ids:
            m["toolIds"] = ids + [TOOL_ID]
            con.execute("update model set meta = ?, updated_at = ? where id = ?", (json.dumps(m), now, model_id))
            print(f"  + model {model_id}: toolIds -> {m['toolIds']}")
    con.commit()
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
