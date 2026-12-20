#!/usr/bin/env python3
"""8-check live correctness, reasoning, tool-calling, and 64K needle verifier for GLM-5.3 & GLM-5.3-Flash."""

import argparse
import json
import random
import re
import sys
import time

import requests


def make_client(base_url: str, model: str, label: str):
    def chat(messages, max_tokens=256, effort="low", temperature=0.0, tools=None, timeout=180):
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"reasoning_effort": effort},
        }
        if tools is not None:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        r = requests.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()

    return chat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pos_url", nargs="?", default=None, help="OpenAI base URL, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("pos_label", nargs="?", default=None, help="Tag for log lines")
    ap.add_argument("--url", dest="opt_url", default=None, help="OpenAI base URL")
    ap.add_argument("--label", dest="opt_label", default=None, help="Tag for log lines")
    ap.add_argument("--model", default=None, help="Served model name (auto-detected from /models if omitted)")
    ap.add_argument("--skip-64k", action="store_true")
    args = ap.parse_args()
    args.url = args.opt_url or args.pos_url or "http://127.0.0.1:8000/v1"
    args.label = args.opt_label or args.pos_label or "glm53"

    url = args.url.rstrip("/")
    model = args.model
    if not model:
        ms = requests.get(f"{url}/models", timeout=15).json()
        model = ms["data"][0]["id"]
    print(f"[{args.label}] url={url} model={model}", flush=True)

    chat = make_client(url, model, args.label)
    passed = 0
    total = 0

    def check(name, ok, detail=""):
        nonlocal passed, total
        total += 1
        if ok:
            passed += 1
            print(f"[{args.label}] PASS {name}: {detail}", flush=True)
        else:
            print(f"[{args.label}] FAIL {name}: {detail}", flush=True)

    # 1. BOS / short factual probe
    r = chat([{"role": "user", "content": "What is the capital of France? Reply with ONLY the single word."}], max_tokens=256, effort="low")
    msg = r["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    check("bos_probe_paris", "Paris" in content, repr(content[:80]))

    # 2. Thinking arithmetic + verify reasoning_content populated
    r = chat([{"role": "user", "content": "Compute (147 * 23) - (89 * 4). Give ONLY the integer."}], max_tokens=512, effort="low")
    msg = r["choices"][0]["message"]
    c2 = (msg.get("content") or "").strip()
    rc2 = msg.get("reasoning_content") or msg.get("reasoning") or ""
    check("arith_3025_think", "3025" in c2 and len(rc2) > 0, f"content={c2!r} reason_len={len(rc2)}")

    # 3. Prime factorization
    r = chat([{"role": "user", "content": "Give the prime factorization of 2026 as 'p * q' with p < q. Output ONLY the expression."}], max_tokens=512, effort="low")
    c3 = (r["choices"][0]["message"].get("content") or "").strip()
    check("factor_2026", ("2" in c3 and "1013" in c3), repr(c3[:80]))

    # 4. Structured JSON bug analysis
    code_snip = (
        "type Cache struct { mu sync.Mutex; m map[string]string; loader func(string) string }\n"
        "func (c *Cache) GetOrLoad(k string) string {\n"
        "  c.mu.Lock(); defer c.mu.Unlock()\n"
        "  if v, ok := c.m[k]; ok { return v }\n"
        "  v := c.loader(k) // loader may call c.GetOrLoad\n"
        "  c.m[k] = v; return v\n"
        "}\n"
    )
    r = chat(
        [{"role": "user", "content": f"Identify the concurrency bug in this Go code and return ONLY valid JSON with keys 'bug' and 'fix':\n```go\n{code_snip}```"}],
        max_tokens=1024,
        effort="low",
    )
    c4 = (r["choices"][0]["message"].get("content") or "").strip()
    m4 = re.search(r"\{.*\}", c4, re.S)
    j4 = None
    try:
        j4 = json.loads(m4.group(0)) if m4 else None
    except Exception:
        j4 = None
    ok4 = isinstance(j4, dict) and "bug" in j4 and "fix" in j4 and any(
        w in (str(j4["bug"]) + str(j4["fix"])).lower() for w in ("deadlock", "mutex", "lock", "re-ent", "reent")
    )
    check("json_bug_analysis", ok4, repr(str(j4)[:140] if j4 else c4[:140]))

    # 5. 4x Parallel tool calls
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get local time for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        },
    ]
    r = chat(
        [{"role": "user", "content": "Call get_weather and get_time for both Paris and Tokyo right now using parallel tool calls."}],
        max_tokens=1024,
        effort="low",
        tools=tools,
    )
    tcs = r["choices"][0]["message"].get("tool_calls") or []
    pairs = []
    for tc in tcs:
        fn = tc.get("function", {})
        try:
            a = json.loads(fn.get("arguments") or "{}")
        except Exception:
            a = {}
        pairs.append((fn.get("name"), a.get("city")))
    want_pairs = {("get_weather", "Paris"), ("get_weather", "Tokyo"), ("get_time", "Paris"), ("get_time", "Tokyo")}
    check("parallel_tool_calls", want_pairs.issubset(set(pairs)), repr(sorted(pairs)))

    # 6. Uncached 64K random-nonce needle
    if not args.skip_64k:
        rng = random.Random(int(time.time() * 1000) & 0xFFFFFFFF)
        needle = f"VERIFY-{rng.randint(100000, 999999)}-{rng.randint(100, 999)}"
        nonce = f"RUN-{rng.randint(100000, 999999)}"
        words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"]
        lines = [f"[{nonce} L{i:05d}] " + " ".join(rng.choices(words, k=28)) for i in range(1550)]
        lines[775] = f"[{nonce} L00775] The secret verification code is {needle}. Remember {needle}."
        doc = "\n".join(lines)
        t0 = time.perf_counter()
        r = chat(
            [{"role": "user", "content": f"Read the log carefully and reply with ONLY the exact VERIFY-... code.\n\n{doc}\n\nWhat is the exact VERIFY code?"}],
            max_tokens=512,
            effort="low",
            timeout=240,
        )
        wall = time.perf_counter() - t0
        c6 = (r["choices"][0]["message"].get("content") or "").strip()
        ptok = (r.get("usage") or {}).get("prompt_tokens", 0)
        check("needle_64k_uncached", needle in c6, f"want={needle} got={c6[:60]!r} prompt_tok={ptok} wall={wall:.2f}s")

    # 7. Executable Python LRU cache
    r = chat(
        [{"role": "user", "content": "Write a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if missing) and `put(key: int, value: int) -> None`. Output ONLY a ```python code block."}],
        max_tokens=1536,
        effort="low",
    )
    c7 = (r["choices"][0]["message"].get("content") or "").strip()
    m7 = re.search(r"```(?:python)?\s*(.*?)```", c7, re.S)
    code7 = m7.group(1) if m7 else c7
    got7 = None
    ok7 = False
    try:
        ns = {}
        exec(code7, ns)
        lru = ns["LRUCache"](2)
        lru.put(1, 1)
        lru.put(2, 2)
        g1 = lru.get(1)
        lru.put(3, 3)
        g2 = lru.get(2)
        lru.put(4, 4)
        g3 = lru.get(1)
        g4 = lru.get(3)
        g5 = lru.get(4)
        got7 = [g1, g2, g3, g4, g5]
        ok7 = got7 == [1, -1, -1, 3, 4]
    except Exception as e:
        got7 = repr(e)
    check("python_lru_exec", ok7, f"got={got7}")

    # 8. Greedy Fibonacci + coherent sample
    r = chat(
        [{"role": "user", "content": "List the first 12 Fibonacci numbers starting from 0, comma-separated, ONLY the numbers."}],
        max_tokens=512,
        effort="low",
    )
    c8 = (r["choices"][0]["message"].get("content") or "").strip()
    nums = re.findall(r"\d+", c8)
    ok8 = nums[:12] == ["0", "1", "1", "2", "3", "5", "8", "13", "21", "34", "55", "89"]
    check("greedy_fib12", ok8, repr(c8[:80]))

    print(f"\n[{args.label}] SUMMARY: {passed}/{total} PASSED", flush=True)
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
