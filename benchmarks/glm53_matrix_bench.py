#!/usr/bin/env python3
"""Apples-to-apples Thinking Effort (low/high/max) x Concurrency streaming SSE benchmark for GLM-5.3 & GLM-5.3-Flash."""

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import statistics
import time
import urllib.request

PROMPT = (
    "Write a complete, production-ready Go HTTP reverse proxy with consistent hashing "
    "(Rendezvous / HRW), active health checks, bounded retry on idempotent GETs, graceful "
    "shutdown, Prometheus metrics, and thorough unit tests."
)

DEFAULT_MAX_TOK = {
    1: 1024,
    2: 512,
    4: 512,
    8: 512,
    16: 512,
    32: 512,
    64: 512,
    128: 512,
    256: 1024,
    384: 1024,
    512: 1024,
    768: 1024,
    1024: 1024,
    1536: 1024,
    2048: 1024,
    2560: 1024,
    3072: 1024,
    4096: 1024,
}


def run_one(url: str, model: str, effort: str, max_tok: int, idx: int, timeout_s: int):
    # Unique trailing comment prevents artificial 100% prefix cache collapse across identical prompts
    # while keeping prompt length identical across all concurrencies (~65 tokens).
    user_msg = f"[req-{idx:04d}] {PROMPT}" if idx > 0 else PROMPT
    body = {
        "model": model,
        "messages": [{"role": "user", "content": user_msg}],
        "max_tokens": max_tok,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    itls = []
    t_prev = None
    out_tok = 0
    reason_ch = 0
    content_ch = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                ev = json.loads(d)
            except Exception:
                continue
            if ev.get("usage") and ev["usage"].get("completion_tokens"):
                out_tok = int(ev["usage"]["completion_tokens"])
            cs = ev.get("choices") or []
            if not cs:
                continue
            delta = cs[0].get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            ct = delta.get("content") or ""
            if rc or ct:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                else:
                    itls.append((now - t_prev) * 1000.0)
                t_prev = now
                chunks += 1
                reason_ch += len(rc)
                content_ch += len(ct)
    t_end = time.perf_counter()
    if out_tok <= 0:
        out_tok = chunks
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else ((t_end - t0) * 1000.0)
    dec_s = max(t_end - (t_first or t0), 1e-6)
    dec_tps = max(out_tok - 1, 1) / dec_s
    return {
        "out_tok": out_tok,
        "ttft_ms": ttft_ms,
        "wall_s": t_end - t0,
        "dec_tps": dec_tps,
        "itls": itls,
        "chunks": chunks,
        "reason_ch": reason_ch,
        "content_ch": content_ch,
    }


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(len(s) * p))]


def _run_shard(args):
    urls, model, effort, max_tok, indices, timeout_s = args
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(indices)) as ex:
        return list(
            ex.map(
                lambda i: run_one(urls[i % len(urls)], model, effort, max_tok, i, timeout_s),
                indices,
            )
        )


def bench_cell(ports, model, effort, c, max_tok, timeout_s, procs=1):
    urls = [f"http://127.0.0.1:{p}/v1/chat/completions" for p in ports]
    use_procs = min(procs, c) if c >= 64 else 1
    t0 = time.perf_counter()
    if use_procs <= 1:
        res = _run_shard((urls, model, effort, max_tok, list(range(c)), timeout_s))
    else:
        shards = [list(range(w, c, use_procs)) for w in range(use_procs)]
        with mp.get_context("fork").Pool(processes=use_procs) as pool:
            parts = pool.map(
                _run_shard,
                [(urls, model, effort, max_tok, s, timeout_s) for s in shards],
            )
        res = [r for part in parts for r in part]
    wall = time.perf_counter() - t0
    tot_out = sum(r["out_tok"] for r in res)
    all_itls = [x for r in res for x in r["itls"]]
    ttfts = [r["ttft_ms"] for r in res]
    decs = [r["dec_tps"] for r in res]
    chunks_tot = sum(r["chunks"] for r in res)
    row = {
        "ports": ports,
        "effort": effort,
        "c": c,
        "max_tok": max_tok,
        "tot_out": tot_out,
        "wall_s": round(wall, 3),
        "agg_tps": round(tot_out / wall, 1),
        "per_user_tps": round((tot_out / wall) / c, 1),
        "per_user_dec_p50_tps": round(statistics.median(decs), 1),
        "ttft_p50_ms": round(pct(ttfts, 0.50), 1),
        "ttft_p95_ms": round(pct(ttfts, 0.95), 1),
        "itl_p50_ms": round(pct(all_itls, 0.50), 2),
        "itl_p95_ms": round(pct(all_itls, 0.95), 2),
        "tok_per_chunk": round(tot_out / max(chunks_tot, 1), 2),
        "reason_ch": int(statistics.median(r["reason_ch"] for r in res)),
        "content_ch": int(statistics.median(r["content_ch"] for r in res)),
    }
    print(json.dumps(row), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ports", default="8000", help="Comma-separated ports (e.g. 8000 or 8100,8101)")
    ap.add_argument("--c1-port", type=int, default=None)
    ap.add_argument("--model", default=None, help="Auto-detected from first port /v1/models if omitted")
    ap.add_argument("--efforts", default="low,high,max")
    ap.add_argument("--concurrencies", default="1,4,16,32,64,256")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--procs", type=int, default=8, help="Worker processes for high-C SSE parsing (avoids Python GIL bottleneck)")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()]
    model = args.model
    if not model:
        with urllib.request.urlopen(f"http://127.0.0.1:{ports[0]}/v1/models", timeout=15) as r:
            model = json.loads(r.read().decode())["data"][0]["id"]

    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]

    if args.warmup:
        for p in ports:
            for eff in efforts:
                run_one(f"http://127.0.0.1:{p}/v1/chat/completions", model, eff, 64, 0, args.timeout)

    rows = []
    for eff in efforts:
        for c in concurrencies:
            use_ports = [args.c1_port] if (c == 1 and args.c1_port is not None) else ports
            mt = args.max_tokens if args.max_tokens is not None else DEFAULT_MAX_TOK.get(c, 1024)
            rows.append(bench_cell(use_ports, model, eff, c, mt, args.timeout, procs=args.procs))

    out_obj = {
        "tag": args.tag,
        "model": model,
        "ports": ports,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rows": rows,
    }
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"SAVED {args.out}", flush=True)


if __name__ == "__main__":
    main()
