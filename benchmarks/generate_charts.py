#!/usr/bin/env python3
"""Generate dark-mode GitHub-ready SVG charts and interactive HTML curve explorer
from raw benchmark JSONs in `benchmarks/results/`.

Outputs:
  - assets/glm53_flash_curves.svg           (Aggregate & Per-User tok/s, low thinking, C=1..2560)
  - assets/glm53_flash_thinking_matrix.svg  (low / high / max side-by-side, C=1..2560)
  - docs/glm53_flash_curves.html            (Interactive explorer: effort, metric, hover tooltips)
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
ASSETS = ROOT / "assets"
DOCS = ROOT / "docs"


def load_rows(*filenames: str) -> dict[str, dict[int, dict[str, Any]]]:
    """Load and merge one or more matrix JSON files -> {effort: {c: row}}."""
    merged: dict[str, dict[int, dict[str, Any]]] = {"low": {}, "high": {}, "max": {}}
    for fn in filenames:
        p = RESULTS / fn
        if not p.exists():
            continue
        data = json.load(p.open())
        rows = data["rows"] if isinstance(data, dict) else data
        for r in rows:
            eff = r["effort"]
            c = int(r["c"])
            merged.setdefault(eff, {})[c] = r
    return merged


SERIES_SPEC = [
    {
        "id": "vllm_dp8_ep8_bf16kda_mtp1",
        "label": "vLLM DP8+EP8 SM90 MegaMoE + SM90 Fused KDA + BF16 KDA (MTP=1, Peak 58.6K)",
        "short": "vLLM SM90 MegaMoE + FusedKDA + BF16 (MTP=1)",
        "color": "#38bdf8",
        "width": 3.0,
        "dash": "",
        "files": [
            "vllm_glm53_flash_dp8_ep8_megamoe_sm90_bf16kda_mtp1.json",
            "vllm_glm53_flash_dp8_ep8_megamoe_sm90_bf16kda_mtp1_api8.json",
        ],
    },
    {
        "id": "vllm_dp8_ep8_fp32kda_mtp2",
        "label": "vLLM DP8+EP8 SM90 MegaMoE + SM90 Fused KDA + FP32 KDA (MTP=2)",
        "short": "vLLM SM90 MegaMoE + FusedKDA + FP32 (MTP=2)",
        "color": "#a78bfa",
        "width": 2.6,
        "dash": "",
        "files": ["vllm_glm53_flash_dp8_ep8_megamoe_sm90_kda_mtp2.json"],
    },
    {
        "id": "vllm_2xtp4_sm90_fusedkda",
        "label": "2× vLLM TP=4 + sglang-router + SM90 Fused KDA + TMA Conv (MTP=3, 401 @ C=1)",
        "short": "2× vLLM TP=4 + SM90 FusedKDA (MTP=3)",
        "color": "#34d399",
        "width": 2.5,
        "dash": "",
        "files": ["vllm_glm53_flash_2xtp4_sm90_fusedkda_mtp3.json"],
    },
    {
        "id": "sglang_tp8_eagle5_kdaptpc",
        "label": "SGLang TP=8 EAGLE k=5 + Hopper KDA FP8 PTPC + Fused Verify (368 @ C=1)",
        "short": "SGLang TP=8 EAGLE-5 + KDA-PTPC",
        "color": "#f472b6",
        "width": 2.2,
        "dash": "",
        "files": ["sglang_glm53_flash_tp8_eagle5_kdaptpc.json"],
    },
    {
        "id": "vllm_tp8_h8_mtp5",
        "label": "vLLM TP=8 DeepGEMM + SM90 Fused KDA (H=8) + MTP=5 (2.39s 88K needle)",
        "short": "vLLM TP=8 DeepGEMM + SM90 FusedKDA (MTP=5)",
        "color": "#fbbf24",
        "width": 2.2,
        "dash": "6,4",
        "files": ["vllm_glm53_flash_tp8_sm90_fusedkda_h8_mtp5.json"],
    },
    {
        "id": "vllm_2xtp4_stock_triton",
        "label": "Baseline: Stock 2× vLLM TP=4 Triton KDA (MTP=3, FP8 KV)",
        "short": "Baseline: 2× vLLM TP=4 Triton KDA",
        "color": "#f87171",
        "width": 2.2,
        "dash": "5,4",
        "files": ["vllm_glm53_flash_2xtp4_stock_tritonkda_mtp3.json"],
    },
]


def x_map(c: int, x0: float, w: float, c_max: int = 3072) -> float:
    return x0 + (math.log2(max(c, 1)) / math.log2(c_max)) * w


def y_map(val: float, y0: float, h: float, y_max: float) -> float:
    return y0 + h - (max(val, 0.0) / y_max) * h


def esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_two_panel_svg(series_data: list[dict[str, Any]]) -> str:
    W, H = 1240, 588
    p1_x, p1_y, p1_w, p1_h = 84, 92, 515, 340
    p2_x, p2_y, p2_w, p2_h = 684, 92, 515, 340

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }",
        "  .title { fill: #f8fafc; font-size: 18px; font-weight: 700; }",
        "  .sub { fill: #94a3b8; font-size: 12px; }",
        "  .ptitle { fill: #e2e8f0; font-size: 14px; font-weight: 600; }",
        "  .tick { fill: #94a3b8; font-size: 11px; }",
        "  .axis { fill: #cbd5e1; font-size: 12px; font-weight: 600; }",
        "  .leg { fill: #e2e8f0; font-size: 11.5px; }",
        "  .anno { font-size: 11px; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" rx="12" fill="#0d1117"/>',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="12" fill="none" stroke="#21262d" stroke-width="1.5"/>',
        '<text x="32" y="36" class="title">GLM-5.3-Flash (320B Hybrid 34 KDA + 11 DSA, 8× H200 SXM) — Hopper SM90 Megakernels</text>',
        '<text x="32" y="56" class="sub">All configurations 8/8 verified (incl. 88K uncached needle) · Effort: low thinking · Fixed 8× H200 budget</text>',
    ]

    for px, py, pw, ph, title in [
        (p1_x, p1_y, p1_w, p1_h, "Aggregate Output Throughput (tok/s) — Higher is Better"),
        (p2_x, p2_y, p2_w, p2_h, "Per-User Decode Speed (tok/s/user) vs OpenRouter Reference"),
    ]:
        out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="#161b22" stroke="#30363d" stroke-width="1"/>')
        out.append(f'<text x="{px}" y="{py - 12}" class="ptitle">{esc(title)}</text>')

    y1_max = 65000.0
    for yv in [0, 10000, 20000, 30000, 40000, 50000, 60000]:
        yy = y_map(yv, p1_y, p1_h, y1_max)
        out.append(f'<line x1="{p1_x}" y1="{yy:.1f}" x2="{p1_x+p1_w}" y2="{yy:.1f}" stroke="#21262d" stroke-width="1"/>')
        lbl = f"{yv//1000}k" if yv > 0 else "0"
        out.append(f'<text x="{p1_x-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{lbl}</text>')

    y2_max = 450.0
    for yv in [0, 100, 200, 300, 400]:
        yy = y_map(yv, p2_y, p2_h, y2_max)
        out.append(f'<line x1="{p2_x}" y1="{yy:.1f}" x2="{p2_x+p2_w}" y2="{yy:.1f}" stroke="#21262d" stroke-width="1"/>')
        out.append(f'<text x="{p2_x-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}</text>')

    # OpenRouter reference band (143..200 tok/s)
    or_top = y_map(200.0, p2_y, p2_h, y2_max)
    or_bot = y_map(143.0, p2_y, p2_h, y2_max)
    out.append(f'<rect x="{p2_x}" y="{or_top:.1f}" width="{p2_w}" height="{or_bot - or_top:.1f}" fill="#f59e0b" fill-opacity="0.13"/>')
    out.append(f'<line x1="{p2_x}" y1="{or_top:.1f}" x2="{p2_x+p2_w}" y2="{or_top:.1f}" stroke="#f59e0b" stroke-width="1" stroke-dasharray="4,3"/>')
    out.append(f'<line x1="{p2_x}" y1="{or_bot:.1f}" x2="{p2_x+p2_w}" y2="{or_bot:.1f}" stroke="#f59e0b" stroke-width="1" stroke-dasharray="4,3"/>')
    out.append(f'<text x="{p2_x+p2_w-8}" y="{or_top+14:.1f}" text-anchor="end" fill="#fbbf24" font-size="11" font-weight="600">OpenRouter GLM-5.3-Flash range: 143–200 tok/s</text>')

    for px, py, pw, ph in [(p1_x, p1_y, p1_w, p1_h), (p2_x, p2_y, p2_w, p2_h)]:
        for c in [1, 4, 16, 64, 128, 256, 512, 1024, 2048]:
            xx = x_map(c, px, pw)
            out.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="#21262d" stroke-width="1"/>')
            out.append(f'<text x="{xx:.1f}" y="{py+ph+16}" text-anchor="middle" class="tick">{c}</text>')
        out.append(f'<text x="{px + pw/2:.1f}" y="{py+ph+34}" text-anchor="middle" class="axis">Concurrent Requests (log₂ scale)</text>')

    for s in series_data:
        pts_map = s["efforts"].get("low", {})
        if not pts_map:
            continue
        cs = sorted(pts_map.keys())
        dash_attr = f' stroke-dasharray="{s["dash"]}"' if s["dash"] else ""

        poly1 = " ".join(f"{x_map(c, p1_x, p1_w):.1f},{y_map(pts_map[c]['agg_tps'], p1_y, p1_h, y1_max):.1f}" for c in cs)
        out.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{s["width"]}"{dash_attr} points="{poly1}"/>')
        for c in cs:
            cx = x_map(c, p1_x, p1_w)
            cy = y_map(pts_map[c]["agg_tps"], p1_y, p1_h, y1_max)
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="{s["color"]}" stroke="#0d1117" stroke-width="1"/>')

        poly2 = " ".join(
            f"{x_map(c, p2_x, p2_w):.1f},{y_map(pts_map[c].get('per_user_dec_p50_tps', pts_map[c]['per_user_tps']), p2_y, p2_h, y2_max):.1f}"
            for c in cs
        )
        out.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{s["width"]}"{dash_attr} points="{poly2}"/>')
        for c in cs:
            cx = x_map(c, p2_x, p2_w)
            cy = y_map(pts_map[c].get("per_user_dec_p50_tps", pts_map[c]["per_user_tps"]), p2_y, p2_h, y2_max)
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="{s["color"]}" stroke="#0d1117" stroke-width="1"/>')

    # Callout annotations
    ax = x_map(2048, p1_x, p1_w)
    ay = y_map(58592.0, p1_y, p1_h, y1_max)
    out.append(f'<text x="{ax-8:.1f}" y="{ay-10:.1f}" text-anchor="end" fill="#38bdf8" class="anno">58,592 tok/s (7,324/GPU, 4.3× stock)</text>')

    bx = x_map(512, p1_x, p1_w)
    by = y_map(9026.0, p1_y, p1_h, y1_max)
    out.append(f'<text x="{bx+8:.1f}" y="{by+12:.1f}" fill="#f87171" class="anno">Stock 2×TP4 collapses 9.0k</text>')

    cx = x_map(1, p2_x, p2_w)
    cy = y_map(408.6, p2_y, p2_h, y2_max)
    out.append(f'<text x="{cx+10:.1f}" y="{cy+4:.1f}" fill="#34d399" class="anno">401 tok/s @ C=1 (2.0×–2.8× OR)</text>')

    for idx, s in enumerate(series_data):
        col = idx % 2
        row = idx // 2
        lx = 36 + col * 600
        ly = 492 + row * 24
        dash_attr = f' stroke-dasharray="{s["dash"]}"' if s["dash"] else ""
        out.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+22}" y2="{ly-4}" stroke="{s["color"]}" stroke-width="{s["width"]}"{dash_attr}/>')
        out.append(f'<circle cx="{lx+11}" cy="{ly-4}" r="3" fill="{s["color"]}"/>')
        out.append(f'<text x="{lx+30}" y="{ly}" class="leg">{esc(s["label"])}</text>')

    out.append("</svg>")
    return "\n".join(out)


def build_thinking_matrix_svg(series_data: list[dict[str, Any]]) -> str:
    W, H = 1240, 504
    pw, ph, py = 362, 290, 92
    xs = [68, 456, 844]
    efforts = [("low", "Low Thinking"), ("high", "High Thinking"), ("max", "Max Thinking")]
    y_max = 65000.0

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }",
        "  .title { fill: #f8fafc; font-size: 18px; font-weight: 700; }",
        "  .sub { fill: #94a3b8; font-size: 12px; }",
        "  .ptitle { fill: #e2e8f0; font-size: 14px; font-weight: 600; }",
        "  .tick { fill: #94a3b8; font-size: 10.5px; }",
        "  .axis { fill: #cbd5e1; font-size: 11.5px; font-weight: 600; }",
        "  .leg { fill: #e2e8f0; font-size: 11.5px; }",
        "</style>",
        f'<rect width="{W}" height="{H}" rx="12" fill="#0d1117"/>',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="12" fill="none" stroke="#21262d" stroke-width="1.5"/>',
        '<text x="32" y="36" class="title">GLM-5.3-Flash Thinking Effort Matrix (low / high / max) — Aggregate tok/s on 8× H200</text>',
        '<text x="32" y="56" class="sub">DP8+EP8 SM90 MegaMoE + SM90 Fused KDA + BF16 KDA hits 58.6K (low), 52.4K (high), and 53.5K (max) — 4.1×–4.3× stock peak</text>',
    ]

    for (eff, title), px in zip(efforts, xs):
        out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="#161b22" stroke="#30363d" stroke-width="1"/>')
        out.append(f'<text x="{px}" y="{py - 12}" class="ptitle">{title}</text>')
        for yv in [0, 10000, 20000, 30000, 40000, 50000, 60000]:
            yy = y_map(yv, py, ph, y_max)
            out.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#21262d" stroke-width="1"/>')
            if px == xs[0]:
                lbl = f"{yv//1000}k" if yv > 0 else "0"
                out.append(f'<text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{lbl}</text>')
        for c in [1, 16, 64, 256, 1024, 2048]:
            xx = x_map(c, px, pw)
            out.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="#21262d" stroke-width="1"/>')
            out.append(f'<text x="{xx:.1f}" y="{py+ph+15}" text-anchor="middle" class="tick">{c}</text>')
        out.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+32}" text-anchor="middle" class="axis">Concurrency (log₂)</text>')

        for s in series_data:
            pts_map = s["efforts"].get(eff, {})
            if not pts_map:
                continue
            cs = sorted(pts_map.keys())
            dash_attr = f' stroke-dasharray="{s["dash"]}"' if s["dash"] else ""
            poly = " ".join(f"{x_map(c, px, pw):.1f},{y_map(pts_map[c]['agg_tps'], py, ph, y_max):.1f}" for c in cs)
            out.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{s["width"]}"{dash_attr} points="{poly}"/>')
            for c in cs:
                cx = x_map(c, px, pw)
                cy = y_map(pts_map[c]["agg_tps"], py, ph, y_max)
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="{s["color"]}" stroke="#0d1117" stroke-width="0.9"/>')

    for idx, s in enumerate(series_data):
        col = idx % 2
        row = idx // 2
        lx = 36 + col * 600
        ly = 436 + row * 22
        dash_attr = f' stroke-dasharray="{s["dash"]}"' if s["dash"] else ""
        out.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+20}" y2="{ly-4}" stroke="{s["color"]}" stroke-width="{s["width"]}"{dash_attr}/>')
        out.append(f'<text x="{lx+28}" y="{ly}" class="leg">{esc(s["short"])}</text>')

    out.append("</svg>")
    return "\n".join(out)


def build_interactive_html(series_data: list[dict[str, Any]]) -> str:
    payload = json.dumps(series_data)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>GLM-5.3-Flash (320B, 8× H200) — Interactive Performance Curves</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Inter,Roboto,sans-serif; }}
  .wrap {{ max-width:1200px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:18px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:14px; }}
  .pill-group {{ display:inline-flex; background:var(--card); border:1px solid var(--border); border-radius:8px; padding:3px; }}
  .pill {{ border:0; background:transparent; color:var(--muted); padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px; font-weight:600; }}
  .pill.active {{ background:#1f6feb; color:#fff; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; position:relative; }}
  svg {{ width:100%; height:auto; display:block; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:10px 18px; margin-top:12px; font-size:12.5px; }}
  .leg-item {{ display:inline-flex; align-items:center; gap:7px; cursor:pointer; user-select:none; }}
  .leg-item.dim {{ opacity:0.32; }}
  .swatch {{ width:14px; height:4px; border-radius:2px; display:inline-block; }}
  .tip {{ position:fixed; pointer-events:none; background:#0d1117ee; border:1px solid #38bdf8; border-radius:8px; padding:8px 11px; font-size:12px; line-height:1.45; display:none; z-index:20; box-shadow:0 8px 24px rgba(0,0,0,.5); }}
  table {{ width:100%; border-collapse:collapse; margin-top:16px; font-size:12.5px; }}
  th, td {{ padding:7px 10px; border-bottom:1px solid var(--border); text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>GLM-5.3-Flash (320B, 8× NVIDIA H200 SXM) — Interactive Throughput &amp; Latency Curves</h1>
  <div class="sub">All configurations verified 8/8 (including uncached ~88K-token needle) · Fixed 8× H200 budget · Click legend items to toggle curves</div>
  <div class="controls">
    <div class="pill-group" id="eff-btns">
      <button class="pill active" data-eff="low">Low Thinking</button>
      <button class="pill" data-eff="high">High Thinking</button>
      <button class="pill" data-eff="max">Max Thinking</button>
    </div>
    <div class="pill-group" id="met-btns">
      <button class="pill active" data-met="agg_tps">Aggregate tok/s</button>
      <button class="pill" data-met="per_user_dec_p50_tps">Per-User Decode tok/s</button>
      <button class="pill" data-met="ttft_p50_ms">TTFT p50 (ms)</button>
      <button class="pill" data-met="itl_p50_ms">ITL p50 (ms)</button>
    </div>
  </div>
  <div class="card">
    <svg id="chart" viewBox="0 0 1120 440"></svg>
    <div class="legend" id="legend"></div>
  </div>
  <div class="card" style="margin-top:14px; overflow-x:auto;">
    <table id="tbl"></table>
  </div>
</div>
<div class="tip" id="tip"></div>
<script>
const SERIES = {payload};
let effort = "low", metric = "agg_tps";
const hidden = new Set();
const CS = [1, 4, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 2560, 3072];

function render() {{
  const svg = document.getElementById("chart");
  const W = 1120, H = 440, x0 = 76, y0 = 24, pw = 1012, ph = 365;
  const vis = SERIES.filter(s => !hidden.has(s.id));
  let yMax = 1;
  for (const s of vis) {{
    const m = s.efforts[effort] || {{}};
    for (const c of Object.keys(m)) {{
      const v = m[c][metric] ?? m[c].per_user_tps ?? 0;
      if (v > yMax) yMax = v;
    }}
  }}
  yMax = metric === "agg_tps" ? Math.ceil(yMax / 5000) * 5000 : (metric === "per_user_dec_p50_tps" ? Math.max(420, Math.ceil(yMax / 50) * 50) : Math.ceil(yMax / 50) * 50);
  const xm = c => x0 + (Math.log2(Math.max(c, 1)) / Math.log2(3072)) * pw;
  const ym = v => y0 + ph - (Math.max(v, 0) / yMax) * ph;

  let h = `<rect x="${{x0}}" y="${{y0}}" width="${{pw}}" height="${{ph}}" rx="6" fill="#0d1117" stroke="#30363d"/>`;
  const steps = 6;
  for (let i = 0; i <= steps; i++) {{
    const yv = (yMax * i) / steps, yy = ym(yv);
    h += `<line x1="${{x0}}" y1="${{yy}}" x2="${{x0+pw}}" y2="${{yy}}" stroke="#21262d"/>`;
    const lbl = metric === "agg_tps" ? (yv >= 1000 ? (yv/1000).toFixed(0)+"k" : "0") : yv.toFixed(0);
    h += `<text x="${{x0-10}}" y="${{yy+4}}" text-anchor="end" fill="#8b949e" font-size="11">${{lbl}}</text>`;
  }}
  if (metric === "per_user_dec_p50_tps") {{
    const top = ym(200), bot = ym(143);
    h += `<rect x="${{x0}}" y="${{top}}" width="${{pw}}" height="${{bot-top}}" fill="#f59e0b" fill-opacity="0.14"/>`;
    h += `<text x="${{x0+pw-10}}" y="${{top+14}}" text-anchor="end" fill="#fbbf24" font-size="11.5" font-weight="600">OpenRouter GLM-5.3-Flash range (143–200 tok/s)</text>`;
  }}
  for (const c of [1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 2560]) {{
    const xx = xm(c);
    h += `<line x1="${{xx}}" y1="${{y0}}" x2="${{xx}}" y2="${{y0+ph}}" stroke="#21262d"/>`;
    h += `<text x="${{xx}}" y="${{y0+ph+18}}" text-anchor="middle" fill="#8b949e" font-size="11">${{c}}</text>`;
  }}
  h += `<text x="${{x0+pw/2}}" y="${{H-6}}" text-anchor="middle" fill="#c9d1d9" font-size="12" font-weight="600">Concurrent Requests (log₂ scale)</text>`;

  for (const s of vis) {{
    const m = s.efforts[effort] || {{}};
    const cs = Object.keys(m).map(Number).sort((a,b) => a-b);
    if (!cs.length) continue;
    const pts = cs.map(c => `${{xm(c).toFixed(1)}},${{ym(m[c][metric] ?? m[c].per_user_tps).toFixed(1)}}`).join(" ");
    const dash = s.dash ? `stroke-dasharray="${{s.dash}}"` : "";
    h += `<polyline fill="none" stroke="${{s.color}}" stroke-width="${{s.width}}" ${{dash}} points="${{pts}}"/>`;
    for (const c of cs) {{
      const r = m[c], v = r[metric] ?? r.per_user_tps;
      h += `<circle cx="${{xm(c).toFixed(1)}}" cy="${{ym(v).toFixed(1)}}" r="4.5" fill="${{s.color}}" stroke="#0d1117" stroke-width="1.2" class="pt" data-sid="${{s.id}}" data-c="${{c}}"/>`;
    }}
  }}
  svg.innerHTML = h;

  const tip = document.getElementById("tip");
  svg.querySelectorAll(".pt").forEach(el => {{
    el.addEventListener("mouseenter", e => {{
      const s = SERIES.find(x => x.id === el.dataset.sid);
      const c = Number(el.dataset.c);
      const r = s.efforts[effort][c];
      tip.innerHTML = `<b style="color:${{s.color}}">${{s.short}}</b><br/>Effort: <b>${{effort}}</b> · C=<b>${{c}}</b><br/>Agg: <b>${{r.agg_tps.toFixed(1)}} tok/s</b> (${{(r.agg_tps/8).toFixed(0)}}/GPU)<br/>Per-User Decode: <b>${{(r.per_user_dec_p50_tps ?? r.per_user_tps).toFixed(1)}} tok/s</b><br/>TTFT p50/p95: <b>${{r.ttft_p50_ms.toFixed(0)}} / ${{(r.ttft_p95_ms ?? 0).toFixed(0)}} ms</b><br/>ITL p50/p95: <b>${{r.itl_p50_ms.toFixed(2)}} / ${{(r.itl_p95_ms ?? 0).toFixed(2)}} ms</b>`;
      tip.style.display = "block";
    }});
    el.addEventListener("mousemove", e => {{
      tip.style.left = (e.clientX + 14) + "px";
      tip.style.top = (e.clientY - 10) + "px";
    }});
    el.addEventListener("mouseleave", () => tip.style.display = "none");
  }});

  const leg = document.getElementById("legend");
  leg.innerHTML = SERIES.map(s => `<span class="leg-item ${{hidden.has(s.id)?'dim':''}}" data-id="${{s.id}}"><span class="swatch" style="background:${{s.color}}"></span>${{s.label}}</span>`).join("");
  leg.querySelectorAll(".leg-item").forEach(el => {{
    el.onclick = () => {{ const id = el.dataset.id; hidden.has(id) ? hidden.delete(id) : hidden.add(id); render(); }};
  }});

  const tbl = document.getElementById("tbl");
  let th = `<thead><tr><th>Configuration (${{effort}})</th>` + CS.map(c => `<th>C=${{c}}</th>`).join("") + `</tr></thead><tbody>`;
  for (const s of SERIES) {{
    const m = s.efforts[effort] || {{}};
    th += `<tr><td><span class="swatch" style="background:${{s.color}};margin-right:6px"></span>${{s.short}}</td>` + CS.map(c => {{
      const r = m[c];
      if (!r) return `<td style="color:#484f58">—</td>`;
      const v = r[metric] ?? r.per_user_tps;
      return `<td>${{metric === "agg_tps" || metric === "ttft_p50_ms" ? v.toFixed(0) : v.toFixed(1)}}</td>`;
    }}).join("") + `</tr>`;
  }}
  tbl.innerHTML = th + "</tbody>";
}}

document.querySelectorAll("#eff-btns .pill").forEach(b => b.onclick = () => {{
  document.querySelectorAll("#eff-btns .pill").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); effort = b.dataset.eff; render();
}});
document.querySelectorAll("#met-btns .pill").forEach(b => b.onclick = () => {{
  document.querySelectorAll("#met-btns .pill").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); metric = b.dataset.met; render();
}});
render();
</script>
</body>
</html>"""


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    series_data = []
    for spec in SERIES_SPEC:
        effs = load_rows(*spec["files"])
        series_data.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "width": spec["width"],
                "dash": spec["dash"],
                "efforts": effs,
            }
        )

    (ASSETS / "glm53_flash_curves.svg").write_text(build_two_panel_svg(series_data))
    (ASSETS / "glm53_flash_thinking_matrix.svg").write_text(build_thinking_matrix_svg(series_data))
    (DOCS / "glm53_flash_curves.html").write_text(build_interactive_html(series_data))
    print("Generated assets/glm53_flash_curves.svg, assets/glm53_flash_thinking_matrix.svg, docs/glm53_flash_curves.html")


if __name__ == "__main__":
    main()
