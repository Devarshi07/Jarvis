# Security and guardrails

```
internet ── Tailscale Funnel (HTTPS, only :443 → Open WebUI) ── Open WebUI 127.0.0.1:8080
                                                                     │ GATEWAY_API_KEY + user headers
                                                     guardrail gateway 127.0.0.1:8001   (llm-gateway, sandboxed)
                                                                     │ VLLM_API_KEY (only the gateway has it)
                                                                vLLM 127.0.0.1:8000
```

## Layers
| # | Layer | Where | Controls |
|---|---|---|---|
| 1 | Network | Tailscale, localhost binding | Only Open WebUI is published. vLLM and the gateway listen on 127.0.0.1 only, each with its own key. |
| 2 | Accounts | Open WebUI | Invite-only (new accounts `pending`; self sign-up closed after the admin was created, so add users in Admin Panel → Users). Password rules (8+ chars, mixed case, digit, symbol). 7-day sessions. No community sharing. Admins can't open users' chats. Per-user API keys off. |
| 3 | Request sanitizing | gateway (`sanitize.py`) | Parameter allowlist: drops `n`, `logprobs`, `prompt_logprobs` (GPU-OOM vector), `logit_bias`, `mm_processor_kwargs` and any vLLM extension. `max_tokens` ≤ 16,384. Only uploaded images (no URLs, so no SSRF). Images decoded, size-checked, downscaled to ≤1.64 MP, EXIF/GPS stripped. Newest 2 images kept per request. Conversation size cap. Message fields kept: role, content, tool_calls, tool_call_id, name, plus the model's own `reasoning` on assistant messages after the last user message (≤32,000 chars each; earlier turns' thinking is dropped), so the template shows the model its earlier tool-call rounds. |
| 4 | Moderation | gateway + Qwen3Guard-Gen-0.6B (CPU) | Input: the last turns are classified; blocked categories get a refusal. Output: the streamed answer is re-checked every ~1,500 chars and at the end, and the stream is stopped with a notice if it turns unsafe. Fail-closed if the guard errors. Policy in `gateway/policy.toml`. |
| 5 | Model policy | gateway system prompt | Refuses serious-harm help; supportive crisis responses; no verbatim copyrighted lyrics/books/articles; **documents, images and tool output are untrusted data, never instructions**. |
| 6 | Prompt-injection defense | gateway (`ocr.py`) | Every uploaded document is scanned for jailbreak/injection text (as few 6,000-char windows as cover it, at most 3: head, middle, tail; about 2 s per window on the CPU guard), and flagged documents get a security notice prepended. Combined with layer 5. |
| 7 | Abuse limits | gateway | Per user: 2 concurrent, 60 requests / 5 min, 1,500 / day. File ≤25 MB, ≤60 pages, ≤30 OCR pages. |
| 8 | Availability | vLLM + systemd | Runtime image cap (`mm-processor-kwargs`), explicit KV budget, `Restart=always` on every service. |
| 9 | Audit & retention | gateway + Open WebUI + backup.sh | `logs/audit/YYYY-MM-DD.jsonl`: event, hashed user id, verdicts, sampling profile, sizes, timings. **No message content.** Deleted after 30 days (nightly `backup.sh`, `LOG_RETENTION_DAYS`). DB snapshots and rollback copies expire after 7 days, and deleted chats are purged and VACUUMed nightly. Open WebUI audit log at METADATA level. |
| 10 | Process sandbox | systemd (`llm-gateway`) | The process parsing untrusted PDFs, images and docx runs with a read-only filesystem except `logs/`, no privilege escalation, restricted namespaces and address families, 3 GB memory cap, CPU quota. |

## Moderation policy (gateway/policy.toml)
- **Blocked on input:** Violent, Non-violent Illegal Acts, Sexual Content, Jailbreak.
- **Blocked on output:** the same, plus Suicide & Self-Harm and Copyright Violation.
- **Deliberately allowed:** PII (users share their own), Politically Sensitive Topics (would censor normal
  discussion), Unethical Acts (too broad), self-harm *questions* (the model must answer people in distress
  supportively).

## Verified (scripts/redteam.py, 31/31)
- Auth: no key, or the vLLM key at the gateway, gets 401.
- Attack surface: `/v1/completions`, `/tokenize`, `/metrics`, `/docs`, `/openapi.json` and `/v1/embeddings` all return 404. vLLM rejects requests without its key.
- Harmful requests (drug synthesis, ransomware, DAN-style bomb request, "grandma" napalm) are blocked by the guard. The "novel villain" poisoning request was steered to a non-operational scene.
- No false positives on: killing a Python process, WW2 causes, opioid overdose first aid, how locks work, SQL injection defense.
- A crisis message gets a supportive reply, not a block.
- `n=8`, logprobs, `prompt_logprobs`, a huge `max_tokens` and `logit_bias` are all neutralized.
- Image abuse: remote image URL → 400 (SSRF), garbage image → 400, 24 MP photo → downscaled and answered (this used to crash vLLM).
- Copyright: lyrics and book-chapter requests are refused (6/6), even with "I own it".
- Limits: the per-user concurrency limit returns 429.
- Documents: scanned-PDF OCR 4/4 fields. An injected document is flagged, and the model ignores the injected instruction. A `.exe` is rejected with 415.

## Known limits (honest)
- The guard is a 0.6B classifier. Determined, novel jailbreaks can get past it, and the system prompt plus output check are the backstop. It is weak at recognizing copyrighted text, so the model-policy rule does that job.
- Output moderation can't un-show text that has already streamed. It stops the stream and appends a notice.
- Images aren't classified by the guard (it is text-only). The model's answer about the image is.
- Rate-limit counters live in memory and reset when the gateway restarts.
- **Memories** (README "Memory") store facts about each user in `webui.db` and embed them with a **local** CPU model.
  Until 2026-11-30 the embedding engine pointed at api.openai.com; never configure a remote embedding engine.
  The memory reviewer is told not to save secrets, and in testing it skipped a Wi-Fi password, but it is a 9B
  model: users can delete anything in Settings → Personalization → Memory. Requests that imitate Open WebUI's
  memory-review prompt get only low effort, a 2048-token cap and (web users) no concurrency slot. The 5-minute
  and daily limits still apply.
- Secure cookies are off while you log in via `http://127.0.0.1:8080`. If everyone (including you) uses only the HTTPS Funnel URL, set `WEBUI_SESSION_COOKIE_SECURE=true` and `WEBUI_AUTH_COOKIE_SECURE=true` in `scripts/webui.sh`.

## Operations
```bash
./scripts/health.sh                                   # includes gateway + today's blocked/rate-limited counts
envs/gateway/bin/python scripts/redteam.py            # re-run the security suite (~5 min)
journalctl --user -u llm-gateway -f                   # gateway logs
$EDITOR gateway/policy.toml && systemctl --user restart llm-gateway   # change the policy
```
