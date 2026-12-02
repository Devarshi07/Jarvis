"""Extracts the /keys page template from services/api_keys/app.py into src/page_shell.html and
src/page_body.html (byte-exact, as the Python app renders them). Markers: @@THEME@@ @@EMBED@@ @@TITLE@@ @@BODY@@.
Run: envs/gateway/bin/python rust/apikeys/tools/gen_page.py
"""
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "services" / "api_keys"))
os.environ.setdefault("GATEWAY_API_KEY", "unused")
sys.dont_write_bytecode = True
import app  # noqa: E402

shell = app.page("@@TITLE@@", "@@BODY@@").body.decode()
needle = 'data-theme="" class=""'
assert shell.count(needle) == 1 and shell.count("@@TITLE@@") == 1 and shell.count("@@BODY@@") == 1
shell = shell.replace(needle, 'data-theme="@@THEME@@" class="@@EMBED@@"')
src = Path(__file__).resolve().parent.parent / "src"
(src / "page_shell.html").write_bytes(shell.encode())
(src / "page_body.html").write_bytes(app.PAGE_BODY.encode())
print("ok")
