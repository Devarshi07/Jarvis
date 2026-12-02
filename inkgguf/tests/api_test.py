import json, time, urllib.request
URL = "http://127.0.0.1:8020/v1/chat/completions"
def post(body, stream=False):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)
# 1) reasoning split
r = json.load(post({"model": "inkling-2-mini", "messages": [{"role": "user", "content": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much is the ball?"}],
                    "max_tokens": 600, "temperature": 0.0, "chat_template_kwargs": {"reasoning_effort": "low"}}))
m = r["choices"][0]["message"]
print("REASONING:", (m.get("reasoning") or m.get("reasoning_content") or "")[:300].replace("\n", " "))
print("ANSWER:", m["content"][:300])
print("usage:", r["usage"])
# 2) streaming speed
t0 = time.time(); first = None; n = 0
with post({"model": "inkling-2-mini", "messages": [{"role": "user", "content": "Write a 400-word story about a lighthouse keeper."}],
           "max_tokens": 600, "temperature": 0.7, "stream": True, "chat_template_kwargs": {"reasoning_effort": "none"}}) as resp:
    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"): continue
        d = json.loads(line[5:])
        if d["choices"] and (d["choices"][0]["delta"].get("content") or d["choices"][0]["delta"].get("reasoning") or d["choices"][0]["delta"].get("reasoning_content")):
            n += 1; first = first or time.time()
dt = time.time() - first
print(f"stream: TTFT {first - t0:.2f}s, {n} chunks in {dt:.1f}s -> {n/dt:.1f} tok/s")
# 3) tool call
r = json.load(post({"model": "inkling-2-mini", "messages": [{"role": "user", "content": "What's the weather in Boston right now?"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
                    "max_tokens": 400, "temperature": 0.0, "chat_template_kwargs": {"reasoning_effort": "low"}}))
print("TOOL CALLS:", json.dumps(r["choices"][0]["message"].get("tool_calls"))[:300])
