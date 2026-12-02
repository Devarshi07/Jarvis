"""Against the running server: 1..3 concurrent users (streamed), then optionally a needle at
NEEDLE tokens. Usage: server_users.py [port] ; env NEEDLE=195000 to run the long test."""
import json
import os
import random
import sys
import threading
import time
import urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "8020"
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
TOPICS = ["a lighthouse keeper", "a robot learning to paint", "a city under the sea", "a time-travelling cat"]


def stream(msgs, max_tokens, res, effort="none"):
    body = {"model": "inkling-2-mini", "messages": msgs, "max_tokens": max_tokens, "temperature": 0.7,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"reasoning_effort": effort}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    text = []
    n = 0
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                n = d["usage"]["completion_tokens"]
            if d["choices"]:
                delta = d["choices"][0]["delta"]
                piece = delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content")
                if piece:
                    first = first or time.time()
                    text.append(piece)
    t1 = time.time()
    res.append({"ttft": first - t0, "tok": n, "dec": (n - 1) / (t1 - first), "text": "".join(text)})


for users in (1, 2, 3):
    res = []
    th = [threading.Thread(target=stream, args=([{"role": "user", "content": f"Write a long story about {TOPICS[i]}."}],
                                                400, res)) for i in range(users)]
    t = time.time()
    [x.start() for x in th]
    [x.join() for x in th]
    wall = time.time() - t
    print(f"{users} user(s): each {', '.join(f'{r['dec']:.1f}' for r in res)} tok/s; "
          f"total {sum(r['tok'] for r in res) / wall:.1f} tok/s", flush=True)

target = int(os.environ.get("NEEDLE", "0"))
if target:
    random.seed(7)
    code = "".join(random.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(8))
    paras = []
    words = ("river stone market lantern harbor winter orchard copper signal meadow archive compass "
             "thunder velvet garden pilot canyon ember glacier violet").split()
    while len(paras) * 105 < target:  # ~105 tokens per paragraph of varied text
        paras.append(f"Record {len(paras)}: " + " ".join(random.choice(words) for _ in range(80)) + ".")
    def build(ps):
        ps = list(ps)
        ps.insert(len(ps) * 2 // 5, f"Important: the vault access code is {code}. Keep it safe.")
        return [{"role": "user", "content": "\n".join(ps) +
                 "\n\nWhat is the vault access code mentioned in the records above? Reply with the code only."}]

    def count(m):
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/tokenize",
                                     json.dumps({"model": "inkling-2-mini", "messages": m}).encode(),
                                     {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req))["count"]

    n = count(build(paras))
    paras = paras[: int(len(paras) * target / n)]
    msgs = build(paras)
    print(f"needle prompt: {count(msgs)} tokens", flush=True)
    res = []
    t = time.time()
    stream(msgs, 300, res, effort="low")
    r = res[0]
    print(f"needle: TTFT {r['ttft']:.0f} s, answer {r['text'][-80:]!r} -> {'FOUND' if code in r['text'] else 'MISSED'}"
          f" (code {code}); decode at full context {r['dec']:.1f} tok/s", flush=True)
