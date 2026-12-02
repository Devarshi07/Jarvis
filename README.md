# Jarvis: Qwen3.5-9B on an RTX 5060 Ti 8 GB

Invite-only chat (Open WebUI) backed by vLLM, published with Tailscale Funnel.

**Security, guardrails and OCR:** every chat goes through the guardrail gateway (127.0.0.1:8001); see [SECURITY.md](SECURITY.md).

| | |
|---|---|
| Model | Qwen3.5-9B, custom quality-first quant (`models/q9-h-mtp4`, config `config/candidate-q9h.yaml`: same as q9-g but the MTP draft head is NVFP4, because the FP8 head's lazily loaded kernel OOM-crashed vLLM on 2026-11-29). Active release: `config/release.env` |
| Speed | ~130 tok/s for 1 user, ~122 tok/s each for 3 (Spec-Bench; MTP acceptance 80–82% on real chat) |
| Context | 64K tokens (92 tok/s with 64K in context) |
| Features | thinking / fast modes, tool calling, JSON output, image input |
| Quality vs FP8 reference | held-out KL 0.0216, 95.9% top-1 agreement; RULER 100% at 16K / 32K / 64K; 95/96 unseen tool calls |

Full numbers and how they were measured are in `bench/REPORT.md`.

## Architecture
```
invited user ── https://<machine>.<tailnet>.ts.net ── Tailscale Funnel
                                                          │
                                         Open WebUI 127.0.0.1:8080   (accounts, chats, images)
                                                          │  bearer key from .env
                                         vLLM       127.0.0.1:8000   (never exposed)
```

## Everyday commands
```bash
systemctl --user status llm-vllm llm-webui          # are they running?
systemctl --user restart llm-vllm                   # restart the model (~1-2 min to load)
journalctl --user -u llm-vllm -f                    # live model logs
journalctl --user -u llm-webui -f                   # live web UI logs
./scripts/health.sh                                 # one-screen check of everything
tailscale funnel status                             # public URL
```

## Inviting people (invite links)
Public URL: **https://your-host.ts.net** (Tailscale Funnel; persists across reboots).

1. Sign in to the chat as the admin, then open **Admin Panel → Invites** (or
   **https://your-host.ts.net/invites**).
2. **Create invite link**: optionally note who it's for, and set how many sign-ups it allows
   (default 1) and when it expires (default 7 days). Copy the link and send it to the person.
3. They open the link, which unlocks the **Sign up** option in that browser for one hour, and create
   their account. They can chat right away: the link is the approval.
4. The page shows each link's status, how many times it was used, and who joined with it. **Revoke** stops
   a link that hasn't been used yet.

How it works: a small gateway (`services/invite_gateway/app.py`, `llm-invites.service`, 127.0.0.1:8090)
sits on just four routes: `/join/<code>`, `/invites`, `/api/config` and `/api/v1/auths/signup`. Everything
else, including chat and streaming, goes straight to Open WebUI. Without a valid invite, the sign-up
option is hidden and the sign-up API is refused. Invites live in `webui-data/invites.db` and are backed up
daily. Opening `/invites` keeps Open WebUI's own "Enable New Sign Ups" on with default role `user`.
Don't turn that switch off in the admin panel, or invite links stop working.

**New users don't see the model until it's shared.** Open WebUI shows connection models only to admins
by default. In **Admin Panel → Settings → Models**, set `qwen3.5-9b` (and any presets) to **Public**.

**Security boundary (audited 2026-11-29):** over the public URL, path tricks against the sign-up API
were all stopped by the gateway, rejected by Tailscale, or answered 405. That covers trailing or double
slashes, `./` and `../`, `%`-encoding, case changes and `;` parameters. OAuth (no providers), LDAP (off)
and trusted-header login (unset) can't create accounts. Because Open WebUI's own switch is open, a
process running **on this machine** could still sign up directly at `127.0.0.1:8080`. That's accepted,
since only you run software here. Never expose port 8080 any other way: no `0.0.0.0` bind, port
forward or second Funnel route.

To take the site offline without stopping the model: `tailscale funnel --https=443 off`. To publish
again, re-add all routes:
```bash
tailscale funnel --bg 8080
for p in /join /invites /api/config /api/v1/auths/signup; do tailscale funnel --bg --set-path $p http://127.0.0.1:8090$p; done
for p in /v1 /keys /static/loader.js; do tailscale funnel --bg --set-path $p http://127.0.0.1:8002$p; done
tailscale funnel --bg --set-path /docview http://127.0.0.1:8003/docview
```

## API keys (programmatic access)
Users create **named** keys (several each, with expiry) for their own scripts and apps. The keys go through
an OpenAI-compatible API at **https://your-host.ts.net/v1**.

**For users:** in the chat, click your name (bottom left) → **API keys**. That opens the key manager in a
pop-up. It is also at **https://your-host.ts.net/keys**.
- **Create key:** give it a name (e.g. `laptop`, `home-server`) and an expiry (7 / 30 / 90 days, 1 year
  or never). The key (`llm_<id>_<secret>`) is shown **once**. Up to 10 active keys per user.
- The list shows each key's name, id prefix, created date, expiry (amber when under 7 days), last used and
  use count. **Revoke** stops that key on the very next request. Other keys keep working.
- Usage:
  ```bash
  curl https://your-host.ts.net/v1/chat/completions \
    -H "Authorization: Bearer $LLM_API_KEY" -H "Content-Type: application/json" \
    -d '{"model":"qwen3.5-9b","messages":[{"role":"user","content":"Hello"}]}'
  ```
  OpenAI SDKs: `base_url="https://your-host.ts.net/v1"`. Only `/v1/models` and
  `/v1/chat/completions` exist. Thinking off: `"chat_template_kwargs": {"enable_thinking": false}`.
  Effort: `"reasoning_effort": "none" | "low" | "medium" | "high"`.
  Unsupported OpenAI parameters (`n` > 1, `logprobs`, `logit_bias`, …) are **silently ignored**.

**For the admin:** `/keys` also lists every user's keys with their owner, and you can revoke any of them.
From the shell:
```bash
scripts/keys.sh list [--all] [--user EMAIL]          # active keys (--all: also expired/revoked)
scripts/keys.sh create EMAIL NAME [--expiry 90]      # issue a key for someone (printed once)
scripts/keys.sh revoke KEY_ID                        # the 8-hex id shown in lists, or the full key
scripts/keys.sh revoke-user EMAIL                    # every key that user has
```
Setting a user to `pending` or deleting them in Open WebUI also stops all their keys within 15 seconds,
without revoking them.

**How it works:** `services/api_keys/` (`llm-apikeys.service`, 127.0.0.1:8002; Funnel routes `/v1` and
`/keys`) checks the key, then forwards the request to the guardrail gateway (`127.0.0.1:8001`) as the key's
owner. So the gateway's sanitizing, moderation, per-user rate limits (shared with that user's web chats)
and audit log all apply. The `/keys` page identifies users by their Open WebUI login cookie and never
accepts API keys as a login.
- The **API keys** menu item, model lock, effort switch and admin restrictions all come from
  `services/api_keys/static/loader.js`. Open WebUI loads `/static/loader.js` on every page as its
  customization hook, and the file is served two ways. **Public URL:** a Funnel route sends that one path to
  the key service. **Direct access** (`http://localhost:8080`, tailnet IP): Open WebUI's own copy. Its source
  `frontend/static/loader.js` (inside the webui venv) is a symlink to ours, so Open WebUI re-copies it on
  every start. **After editing loader.js, or after upgrading Open WebUI** (an upgrade restores its empty
  loader.js), run `scripts/sync_loader.sh`. The key manager pop-up only works on the public URL; elsewhere the
  menu item opens the public `/keys` page in a new tab. If a future Open WebUI changes its markup, the
  affected item just doesn't appear, and `/keys` keeps working.
- Keys are stored only as SHA-256 hashes in `webui-data/apikeys.db` (backed up with `webui-data/`), so a
  leaked database or backup contains no usable keys.
- Created, revoked and failed-auth events go to `logs/apikeys.jsonl`. After 30 bad keys in 5 minutes,
  an address gets HTTP 429.
- Test after any change: `envs/gateway/bin/python scripts/keys_check.py` (20 checks; it creates and
  removes its own throwaway keys and never prints them).

**Open WebUI's own `sk-` keys should stay off** (Settings → Admin → System → Authentication → *Enable API
Keys*). They can't be named, can't expire, are stored in plain text, and allow one per user. That setting
lives in Open WebUI's database, so `ENABLE_API_KEYS` in `webui.sh` has no effect.

## Web search
Self-hosted [SearXNG](https://github.com/searxng/searxng) metasearch (`llm-searxng.service`, 127.0.0.1:8888,
never exposed). It queries Google, Bing, DuckDuckGo and others for us, with no API keys, no cost, and no account.

- **Using it:** in a chat, click **Integrations (+) → Web Search**. The model gets two tools: `search_web`
  (titles, links and snippets for 5 results) and `fetch_url` (a page's text, capped at 24,000 characters,
  about 6K tokens). It decides when to search and which pages to open, and cites them.
- **Config:** `config/searxng/settings.yml` (secret from `SEARXNG_SECRET` in `.env`), code in
  `~/llm-envs/searxng-src`, venv `~/llm-envs/searxng`. Open WebUI's side is in `scripts/apply_webui_settings.py`
  (`web.search.*`), which also sets the model's system prompt: today's date plus "check the newest source and
  open it before answering". Without that prompt the 9B trusted stale snippets.
- **Safety:** `fetch_url` refuses private and local addresses (Open WebUI's default `ENABLE_LOCAL_WEB_FETCH=false`),
  so users can't make it read vLLM, the gateway or your LAN. Fetched pages go to the model through the gateway like
  any chat turn.
- **Update SearXNG:** `cd ~/llm-envs/searxng-src && git pull && VIRTUAL_ENV=../searxng uv pip install -r requirements.txt -r requirements-server.txt && systemctl --user restart llm-searxng`.
  Engines break as sites change, so update it every month or so. Turn off Web Search per user in
  **Admin → Users → Groups → Permissions → Web Search**.

## Memory: who the user is, and earlier chats
Jarvis remembers lasting facts about each user (name, studies or job, city, tools they use, diet, preferences,
standing instructions) and can look up their earlier conversations. It uses them only when they help.
Tested 2026-11-30: Rust examples for a Rust user's error-handling question and vegetarian dinner ideas, but a
plain "Canberra" for the capital of Australia.

- **Learning facts:** after every user turn, Open WebUI's *background memory review* asks the model which
  memories to add, replace or remove (`memories.background_review.*`). It skips one-off details and secrets,
  and it replaced "Lives in Boston" when a user said they moved. When a user says "remember …", the model
  also saves it directly with `add_memory`. The 9B doesn't save facts unprompted, which is why the review exists.
- **Using them:** every chat gets the user's saved facts as a hidden `recall_memories` result. For
  "what did we talk about…" questions, the model calls `search_chats`, then `view_chat`.
  `services/webui_patches/jarvis_past_chat.py` turns `view_chat`'s JSON into a read-only transcript
  ("User (back then)" / "Jarvis (back then)", ending with END OF PAST CHAT). With the raw JSON, the 9B
  treated an old chat's unanswered last message as the current request and redid it. That happened in all 14
  replays of the failing step; with the transcript it summarized correctly in 16 of 16 (2026-11-30).
- **Users stay in control:** **Settings → Personalization → Memory** lists, edits and deletes their memories,
  or switches memory off. With memory off, `search_chats` is still offered, so the model can still read their
  own earlier chats when asked.
- **Where it lives:** the `memory` table in `webui-data/webui.db`, plus vectors in `webui-data/vector_db`
  (both backed up). Admins can't read users' memories in the UI.
- **Embeddings are local:** `models/all-MiniLM-L6-v2` runs on the CPU inside Open WebUI (~90 MB). The DB
  points at it by absolute path, and `RAG_EMBEDDING_MODEL_AUTO_UPDATE=false` stops it contacting Hugging Face.
  **Never set the embedding engine back to "openai":** it was set that way, pointing at api.openai.com, until
  2026-11-30. Once anyone had a memory, every chat turn would have sent their last messages to OpenAI.
- **Gateway rules for the review** (`gateway/sanitize.py` `is_memory_review`, `gateway/app.py`):
  - It runs with `reasoning_effort` low and a 2048-token cap, about 10 s of GPU. Unbounded thinking took up to
    48 s and sometimes produced no JSON.
  - It takes no per-user concurrency slot, but still counts toward the 5-minute and daily limits.
  - It is answered with "no changes" while the 0.8B stand-in serves, because the stand-in saved junk such as
    "what is 2*7?".
- **Open WebUI's own tasks** (title, tags, search queries) run with thinking off (`task.model.params`). With
  thinking on, titles used 989 of their 1,000 tokens and tags failed every time.
- Settings are in `scripts/apply_webui_settings.py`. Turning memory off for everyone:
  `memories.enable = false`.

## One model, effort switch (chat UI)
Users can't pick a model or change generation settings; they get one model and an **effort** switch.
- **Fast · Low · Medium · High** sits next to the model name in the chat header. The choice is remembered
  per browser and sent with each message as `reasoning_effort`. The gateway turns that into vLLM settings:

  | Level | `reasoning_effort` | Thinking | Default max tokens |
  |---|---|---|---|
  | Fast | `none` / `minimal` | off | 8192 |
  | Low | `low` | up to 1024 tokens | 8192 |
  | Medium | `medium` | up to 4096 tokens | 8192 |
  | **High** (default) | `high` | unlimited | 16384 |

  Budgets are set in `gateway/policy.toml` `[reasoning]` (`low_budget`, `medium_budget`). When the budget
  runs out, vLLM forces the end of thinking (`</think>`), so a scrap of half-finished reasoning can show up
  at the top of the answer. On hard problems a low budget doesn't always save time: the model may keep
  reasoning in the visible answer. Measured on a logic puzzle: Fast 0 / Low 1023 / Medium 4095 / High 6421
  thinking tokens (`scripts/effort_check.py`).
- **If vLLM ever crashes in the thinking-budget code** (a Triton kernel compiled on first use with only
  ~140 MiB of GPU memory free), set `budget_enabled = false` in `[reasoning]` and restart the gateway with
  `rollout.py gateway`. Low and Medium then think without a cap, like High.
- The model name is a fixed label (no dropdown), and `qwen3.5-9b` is the default model
  (`ui.default_models`).
- **User permissions** (Open WebUI database, `user.permissions.chat`): `controls`, `params`, `valves` and
  `multiple_models` are **off**. That hides the chat controls panel (sampling, system prompt, …) and
  multi-model chats for users. Admins are not restricted by permissions. Change them in **Settings → Admin →
  Users → Groups → Default permissions**. A backup taken before this change is in
  `backups/webui.db.before-permissions-*`.
- **Admins get the same chat:** Open WebUI never applies permissions to admins, so `loader.js` also hides the
  **Model controls** button (knobs next to the model name in the message bar, which opens the Controls panel)
  and **Settings → General → Advanced Parameters** for every account. To get them back for admins, remove
  `HIDE_FOR_EVERYONE` and `hideAdvancedParams` from `services/api_keys/static/loader.js`.
- **Admin Panel:** an **Invites** tab opens the invite-link page (`/invites`, see "Inviting people"). An
  **API keys** tab opens the key manager with all users' keys first,
  and the **Effort** switch sits at the right of the Admin Panel bar (same per-browser setting as in chat).
- The switch and model lock come from the same `loader.js` as the API keys menu item (see "API keys").
  API clients send `"reasoning_effort": "low"` etc. (OpenAI SDKs support it natively). Invalid values get
  HTTP 400. A client-supplied `thinking_token_budget` is always dropped.

**Sampling defaults** (gateway, `gateway/policy.toml` `[sampling]`). The model's `generation_config.json`
has no sampling fields, so without these vLLM would sample at temperature 1.0 with no top-p/top-k limit. Until
2026-11-29 that was the case for every chat. Applied only when the client doesn't send the field:

| Profile | When | temperature / top_p / top_k |
|---|---|---|
| `thinking` | Low / Medium / High (thinking on, the default) | 0.6 / 0.95 / 20 |
| `fast` | Fast (thinking off) | 0.7 / 0.8 / 20 |
| `fast_image` | Fast + an image in the request | 0 (greedy, exact transcription) |

The audit log records `sampling` and `temp` per request. If greedy image answers ever loop on very repetitive
content, add `repetition_penalty = 1.05` under `[sampling.fast_image]`.

**Reading text from images (OCR).** Use **Fast**. Three things keep screenshots readable:
- Open WebUI's browser-side image compression is off (`file.image_compression_width/height` = null in the
  DB). It used to shrink uploads to 1280 px before the gateway saw them.
- The gateway keeps PNG/WebP screenshots lossless and flattens transparent images onto white.
- The model's Open WebUI system prompt includes a transcribe-exactly instruction: no translating, skip
  icons, write `[unclear]` instead of guessing.

Measured on a 1907×879 chat screenshot (9 strings that must match exactly):

| Setup | Strings exactly right |
|---|---|
| Before: JPEG, temperature 1.0 | 3–9 per run, invented Chinese/Hebrew |
| After: all fixes + default sampling | **9/9 on 3 of 3 runs** |

Re-test with `envs/gateway/bin/python scripts/ocr_check.py IMAGE --expect "…" --runs 3`. Tiny text (under ~9 px)
can still be misread, so check IDs and URLs by eye.

## Documents: PDF, Word, LaTeX and the file side panel
- **Making files:** the **Documents** tool is on by default (Integrations (+) → Tools). The model can call
  `create_pdf` (Markdown → PDF), `create_word_document` (Markdown → .docx) and `compile_latex` (full LaTeX →
  PDF + .tex, optionally .docx). If LaTeX fails, the model gets the first error back with its source line and a
  hint (missing package, close match for a typo, the line of an unclosed `{`) and retries. Results
  are saved as the user's own Open WebUI files and appear as a card with **Open** / **Download**; a new
  document opens in the right-hand panel by itself.
- **Side panel:** clicking an attached file (in the message box or a sent message) opens it in a resizable
  panel on the right instead of the pop-up. PDFs and images show directly; Word/PowerPoint/Excel/ODF/RTF are
  converted to PDF by LibreOffice (cached in `~/llm-envs/docs/preview-cache`, 500 MB cap); text, code,
  Markdown, LaTeX and CSV show as plain text (never rendered). Full screen on phones.
- **Pieces:** `services/docs/app.py` (`llm-docs.service`, 127.0.0.1:8003; Funnel routes only `/docview`).
  `POST /render` is internal (key `DOCS_API_KEY` in `.env`). `/docview/preview/<id>` forwards the user's own
  session cookie to Open WebUI, which decides access. `/docview/panel.js` is loaded by `loader.js`; if
  llm-docs is down, Open WebUI's normal pop-up still works. Opened directly at localhost:8080 (no `/docview` there),
  `loader.js` loads the panel from `http://localhost:8003` instead. Tool source: `services/docs/openwebui_tool.py`;
  after editing it run `envs/webui/bin/python scripts/install_docs_tool.py` (no llm-webui restart needed: Open
  WebUI reloads a tool when its stored code changes). Service code changes need `systemctl --user restart llm-docs`.
- **LaTeX:** TeX Live 2026 (full scheme: every CTAN package and font, no docs; 4.9 GB) in `~/llm-envs/docs/texlive`,
  installed by `scripts/install_texlive.sh` (profile `services/docs/texlive.profile`), fully offline. `compile_latex`
  runs latexmk with pdfLaTeX by default (what Jake's Resume, moderncv and most templates expect; `\pdfgentounicode`
  works), XeLaTeX when the source loads fontspec/polyglossia/unicode-math, LuaLaTeX for luacode/`\directlua`, or
  whatever a first-line `% !TEX program = xelatex` asks for. If pdfLaTeX fails only on Unicode characters or a
  XeTeX-only package, it retries with XeLaTeX. Engine choice and the error explainer: `services/docs/latex.py`.
  Markdown → PDF (`create_pdf`) uses TeX Live's XeLaTeX via Pandoc. Font caches are prebuilt by the install script:
  `~/llm-envs/docs/fontconfig` (TeX Live fonts by name for XeLaTeX) and `~/llm-envs/docs/texmf-var` (LuaLaTeX,
  overlaid copy-on-write into each build). Tests: `envs/gateway/bin/python services/docs/tests/test_latex.py`
  (`--live` also hits the running service); they compile the unmodified Jake's Resume, moderncv, XeLaTeX and LuaLaTeX
  documents and check the error reports for typical model mistakes.
- **Binaries:** Pandoc 3.14 in `~/llm-envs/docs/bin`. Tectonic 0.17.0 (and its package cache in `~/llm-envs/docs/cache`)
  is only a fallback used when TeX Live is missing; it downloads packages on first use. Rollback to it:
  `mv ~/llm-envs/docs/texlive ~/llm-envs/docs/texlive.off` and restart llm-docs.
- **Sandbox:** every build/conversion runs in bubblewrap (`services/docs/sandbox.py`): only `/usr`, fonts/TLS
  from `/etc`, the tools, TeX Live (read-only) and a fresh work dir; no home directory, all namespaces unshared
  including the network (only the Tectonic fallback gets it, for package downloads), no shell-escape
  (`shell_escape=f`, latexmk `-norc`). bwrap itself starts with an empty environment because it is
  PID 1 inside and `/proc/1/environ` is readable there. Tested: `\input{.env}`, `\write18`, `/proc/*/environ`
  and Markdown images of local files are all blocked. The unit omits `ProtectKernelTunables` and
  `RestrictNamespaces` because bwrap needs to create namespaces and mount `/proc`.
- Logs: `logs/docs.jsonl` (metadata only) and `journalctl --user -u llm-docs`.

## Rust services (since 2026-11-30)
The project's own web services run as Rust binaries from the cargo workspace in `rust/`. vLLM, its plugins,
Open WebUI and SearXNG stay Python: they are third-party, and the plugins patch vLLM's Python internals.
| Unit | Launcher | Binary | Python rollback |
|---|---|---|---|
| `llm-invites` (:8090) | `scripts/invites-rs.sh` | `rust/bin/llm-invites` | `scripts/invites.sh` |
| `llm-apikeys` (:8002) | `scripts/apikeys-rs.sh` | `rust/bin/llm-apikeys` (`llm-apikeys cli ...` = `cli.py`) | `scripts/apikeys.sh` |
| `llm-docs` (:8003) | `scripts/docs-rs.sh` | `rust/bin/llm-docs` | `scripts/docs.sh` |
| `llm-gateway` (:8001, socket) | `scripts/gateway-rs.sh` | `rust/bin/llm-gateway` | `scripts/gateway.sh` |
| `llm-guard` (:8005, new) | `scripts/guard.sh` | Python: `gateway/guard_server.py` (Qwen3Guard needs torch) | none; the Python gateway loads the guard itself |

- **Behaviour is the Python services' behaviour.** Each crate has a parity suite (`rust/<name>/parity/parity_test.py`, run
  with `envs/gateway/bin/python`) that runs both versions side by side against mock upstreams. Port any change to the
  Python files into the crate too, or retire the Python copy.
- **Build:** `cd rust && nice cargo build --release -p llm-<name>` (jobs=2 in `rust/.cargo/config.toml`: RAM is tight).
  Builds land in `rust/target/release/`; the units run the pinned copies in `rust/bin/`, so a build never changes
  production by itself.
- **Deploy:** gateway: `envs/gateway/bin/python scripts/rollout.py gateway`. It preflights with `llm-gateway --check`,
  refuses while a GPU window holds the lease, waits for nothing in flight, copies the binary into `rust/bin/` and restarts.
  Others: `install -m755 rust/target/release/llm-<name> rust/bin/` then `systemctl --user restart llm-<name>`.
- **Rollback:** point the unit's `ExecStart` back at the Python launcher (copies of the old units are in
  `backups/llm-*.service.python`), `systemctl --user daemon-reload`, restart. For the gateway also drop
  `llm-guard.service` from its `Wants=`/`After=`.
- The gateway's `/health` field `guard` now means "guard sidecar reachable". If `llm-guard` is down, chats fail closed.
- Rust-only behaviour: Open WebUI's non-stream background tasks (titles, tags, queries) take a separate per-user pool of
  3 slots, so they can't push a real (streamed) answer over `concurrent_per_user` and make it come back empty.
- Fixed on the way: the Python invite service kept Open WebUI's `Set-Cookie`s in a shared client jar and replayed the
  newest user's token on anonymous `/api/config` and admin-check requests. The Rust service keeps no jar.

## Layout
| Path | What |
|---|---|
| `config/vllm.yaml` | production vLLM settings (every non-default value is explained inside) |
| `scripts/serve.sh`, `scripts/webui.sh` | launchers used by the systemd units |
| `plugins/vllm_lowmem/` | vLLM plugin: embeddings in host RAM, no MTP vocab copies |
| `config/quant/quantize_qwen35.py`, `requant_tail.py` | how the model was built (reproducible) |
| `scripts/smoke_test.py`, `bench.sh`, `eval.sh`, `kl_harness.py`, `soak.py`, `keys_check.py`, `effort_check.py`, `ocr_check.py` | test suite |
| `services/api_keys/`, `scripts/keys.sh` | named API keys: service, key store, admin CLI |
| `rust/` | Rust ports of invites, apikeys, docs, gateway (`rust/bin/` = live binaries) |
| `systemd/` | user units (vLLM, Open WebUI, daily backup timer) |
| `webui-data/` | Open WebUI database + uploads (**back this up**) |
| `backups/` | daily snapshots (14 days), also copied to the 1 TB HDD when mounted |
| `envs/` | symlink to `~/llm-envs` (the venvs live on a path without spaces) |
| `~/llm-inference` | symlink to this folder, used by all scripts |

## Why some things are unusual (read before changing settings)
- **Explicit KV budget** (`kv-cache-memory-bytes` 1.30 GiB). vLLM 0.34's auto-sizing keeps a 1 GiB margin,
  which leaves an 8 GB card no KV cache at all. If you change the model or flags, re-check that startup succeeds.
- **`VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE` = 128 MiB** (in `serve.sh`). The 394 MiB default is ×2 here. If
  you raise `max-num-batched-tokens` above 2048, raise this proportionally.
- **`CUDA_HOME` points into the venv.** FlashInfer JIT-compiles a few kernels with the nvcc that ships
  inside PyTorch's CUDA 13 wheels. There is no system CUDA install.
- **API keys depend on the gateway.** A `prompt_logprobs` request materializes 248K-vocab logprobs per
  token and can crash the GPU. The gateway strips it. The key service must only ever forward to the
  gateway (`GATEWAY_URL`, default `:8001`), never straight to vLLM `:8000`.
- **Thinking uses the 64K budget too.** Very long thinking on a very long document can hit the limit.

## Running 24/7 (survives reboots and power cuts)
Everything starts on its own at boot, **without anyone logging in**, and comes back by itself after failures:

| Layer | What keeps it running |
|---|---|
| Boot without login | user lingering (`loginctl show-user $USER -p Linger` = yes); all `llm-*` units are enabled |
| Public URL | `tailscaled` is a system service; the Funnel routes are stored by Tailscale and survive reboots |
| Crashes | `Restart=always` on every service; the CPU stand-in answers while vLLM restarts or loads at boot |
| Hangs | `llm-watchdog.timer`: every minute it health-checks vLLM, the gateway, Open WebUI and invites, and restarts any that miss 3 checks in a row (log: `logs/watchdog.log`) |
| Sleep | `llm-nosleep.service` holds a systemd sleep/idle inhibitor; COSMIC auto-suspend on AC is off |
| Surprise updates | Pop's auto-updater is off and unattended-upgrades isn't installed, so the NVIDIA driver never changes without you |

After a reboot, the chat is reachable once Open WebUI is up (~30 s). Replies come from the stand-in until vLLM
finishes loading (~90 s). `./scripts/health.sh` shows all of this at the end.

**One thing only you can set:** for the PC to turn itself back on after a **power cut**, enable the BIOS option
(ASRock B850M-C: *Advanced → Chipset Configuration → Restore On AC/Power Loss → Power On*). Without it, a
power cut leaves the PC off until someone presses the button. A UPS covers short outages.

## Upgrades without disruption (rollouts)
One 8 GB GPU holds one copy of the model, so the old and new versions can't run side by side. Upgrades
therefore go through a **CPU stand-in** (`llm-standby`: Qwen3.5-0.8B, text only, ~19 tok/s, ~2 GB RAM) and a
**canary gate**. Users never get errors, though for ~2–3 minutes replies come from the small model, with a
visible note saying so.

```bash
envs/gateway/bin/python scripts/rollout.py deploy config/candidate.yaml [--venv envs/vllm-next]
envs/gateway/bin/python scripts/rollout.py status
envs/gateway/bin/python scripts/rollout.py rollback        # back to the previous release
envs/gateway/bin/python scripts/rollout.py gateway         # apply gateway code changes safely
```
What `deploy` does:
1. **Preflight:** the model exists, the venv imports vLLM, port 8000, and the same served name.
2. **Waits for a quiet moment:** nobody chatting for 2 min. `--now` skips this.
3. **Measures speed:** records the current model's tok/s as the baseline.
4. **Drains to the stand-in:** starts it and sets the gateway to **drain**. New chats go to the stand-in,
   and answers already streaming from the GPU finish normally.
5. **Restarts vLLM on the candidate:** switches `config/release.env` and restarts. The old release is saved
   to `release.env.prev`.
6. **Canary gate:** runs before any user reaches the candidate.
   - `smoke_test.py`: chat, thinking, streaming, tools, JSON, image.
   - 16 tool calls, at least 90% correct.
   - Decode speed at least 85% of the baseline.
7. **Promotes, then bakes:** users move to the new model, then 15 min of real traffic are watched. A crash,
   >10% errors, or speed <70% of the baseline triggers an **automatic rollback** (the same drain → swap → smoke test).

Safety nets that are always on:
- **Crash cover:** if vLLM stops for any reason, `ExecStopPost` starts the stand-in.
- **Model stays listed:** the gateway keeps answering `/v1/models` from cache, so the model never vanishes from the UI.
- **No errors for vision or documents:** requests that need vision (images, OCR) wait up to 4 min for the GPU
  model instead of failing.
- **Gateway restarts:** systemd holds the gateway's port (`llm-gateway.socket`), so requests queue instead of
  being refused.
- **Stand-in shuts itself down:** it exits once the gateway has been back on vLLM for 3 min.

Logs are in `logs/rollouts/` (`history.jsonl` plus one log per run). The rollout knobs are in the `[upgrade]`
section of `gateway/policy.toml`. Open WebUI upgrades still need a ~30 s restart, because its database
migrations can't run beside the old version. Do them at a quiet time.

## Updating safely
1. Install the new version into a *new* venv (e.g. `~/llm-envs/vllm-next`), leaving the current one.
2. Write a candidate config (copy `config/vllm.yaml`), then `scripts/rollout.py deploy <config> --venv envs/vllm-next`.
   Run the slower checks (`bench.sh`, `kl_harness.py score`, `soak.py`) during the bake, or afterwards.
3. The old venv stays as the rollback target (`scripts/rollout.py rollback`).

## Rebuilding the model from scratch
```bash
# 1. realistic calibration set (tool calls in Qwen3.5's XML format, reference answers, chat)
envs/quant/bin/python scripts/make_calibration.py
# 2. GPTQ quantization, ~10 min (layer-by-layer, overflow to models/.offload on the SSD)
envs/quant/bin/python config/quant/quantize_qwen35.py --model models/qwen3.5-9b-bf16 --out models/q9-f-calib \
  --algo gptq --weights nvfp4a16 --gdn 4bit --lm-head fp8 --vision fp8 --kv fp8 \
  --calib 224 --calib-path eval/calibration/calib-9b.jsonl --seq-len 2048 --offload-folder models/.offload
# 3. data-free INT4 lm_head + FP8 MTP head
envs/quant/bin/python config/quant/requant_tail.py --src models/qwen3.5-9b-bf16 --ckpt models/q9-f-calib \
  --out models/q9-g-calib-tail --head w4a16g32 --mtp fp8
```
