# GLM-5.3-Flash — Hopper (`sm_90a`, 8× H200) Inference Optimization

High-throughput and low-latency serving recipes, **custom Hopper `sm_90a` megakernel unlocks**, reproducible launchers, correctness harnesses, and thinking-level × concurrency benchmarks for **`zai-org/GLM-5.3-Flash`** (`320B`, 45L hybrid **34 KDA linear-attention + 11 DSA sparse-attention + 288 experts + mHC**, 128×128 block-FP8) on a fixed **8× NVIDIA H200 SXM (`sm_90a`, NV18 NVLink, 141 GiB/GPU)** node.

> Looking for the full `743B` flagship model? See [`tchaton/GLM-5.3`](https://github.com/tchaton/GLM-5.3) (`31,098 tok/s` peak, `270.3 tok/s` at `C=1`).

All reported stacks pass **8/8 end-to-end correctness checks** ([`benchmarks/verify_correctness_glm53.py`](benchmarks/verify_correctness_glm53.py)), including greedy math, reasoning trace separation, structured JSON, parallel tool calls, Python LRU execution, and an **uncached ~88K-token needle-in-a-haystack** retrieval test.

---

## Key Results — `GLM-5.3-Flash` (320B, 8× H200 SXM)

| Regime | Winning Configuration (8× H200) | `low` Thinking | `high` Thinking | `max` Thinking | vs Baseline / OpenRouter |
|---|---|---:|---:|---:|---|
| **Low-Latency & Fault-Isolated (`C=1..32`)** | **`2× vLLM TP=4` + `sglang-router` + SM90 `packed_fused_kda_decode` + TMA `planar` conv1d (`MTP=3`)** | **`401.0 tok/s`** (`C=1`, `48 ms` TTFT) → **`3,201`** (`C=16`) | **`291.1 tok/s`** (`C=1`) → **`2,463`** (`C=16`) | **`316.7 tok/s`** (`C=1`) → **`2,634`** (`C=16`) | **2.0×–2.8× OpenRouter** (`143–200 tok/s`), **`3.30s`** on 88K needle (`+22.4%` faster prefill), **`+82.5%`** vs stock at `C=512` |
| **Interactive High-Throughput (`C=64..512`)** | **Patched vLLM `DP=8 EP=8` + `MEGA_MOE_FP8_BLOCK_SM90` + SM90 Fused KDA + BF16 KDA (`MTP=1`)** | **`6,879`** (`C=64`) → **`11,612`** (`C=128`) → **`34,380`** (`C=512`, `70.7/user`, `27 ms` ITL) | **`10,534`** (`C=128`) → **`29,607`** (`C=512`) | **`10,696`** (`C=128`) → **`30,564`** (`C=512`) | **`3.81×`** stock `2× TP=4` at `C=512` (`34.4K` vs `9.0K`), `201 tok/s` even at `C=1` |
| **Peak Aggregate Throughput (`C=1,024..1,536`)** | **Patched vLLM `DP=8 EP=8` + `MEGA_MOE_FP8_BLOCK_SM90` + SM90 Fused KDA + BF16 KDA (`MTP=1`)** | **`47,501.8 tok/s`** (`5,938/GPU`, `C=1,024`, `433 ms` TTFT) | **`41,639.3 tok/s`** (`5,205/GPU`, `C=1,024`) | **`50,011.3 tok/s`** (**`6,251/GPU`**, `C=1,536`) | **`3.5×–3.8×`** stock peak, **`+47.5%`** over FP32 KDA at `C=1,024`, **`24×` lower p95 TTFT** (`20.8s → 0.86s`), `5.72s` on 88K needle |

![GLM-5.3-Flash Hopper SM90 Throughput & Per-User Curves](assets/glm53_flash_curves.svg)

![GLM-5.3-Flash Thinking Effort Matrix (low / high / max)](assets/glm53_flash_thinking_matrix.svg)

> **Interactive curve explorer:** Open [`docs/glm53_flash_curves.html`](docs/glm53_flash_curves.html) locally in any browser to switch thinking efforts (`low`/`high`/`max`), compare Aggregate `tok/s`, Per-User Decode `tok/s`, TTFT p50, and ITL p50, toggle curves, and inspect hover metrics.

---

## What Unlocked `50,011 tok/s` on Hopper H200 (`sm_90a`)

### 1. Custom Hopper SM90 CuTeDSL Fused KDA Decode Patch ([`patches/apply_glm53_flash_sm90_fused_kda.py`](patches/apply_glm53_flash_sm90_fused_kda.py))
`GLM-5.3-Flash` has **34 KDA linear-attention layers** out of 45. Upstream `vLLM 0.35.0` gates FlashInfer's CuTeDSL `fused_kda_decode` (`T=1`) and `packed_fused_kda_decode` (`T=2..8` speculative MTP verify) behind `is_device_capability_family(100)`, and FlashInfer's `fused_kda_decode_multitoken.py` contains a soft `if major != 10:` check despite containing **zero SM100-only PTX instructions**.

Our reversible patch lifts both guards on Hopper (`sm_90a`), fusing `causal_conv1d_update + SiLU + KDA recurrence + gated RMSNorm` into **1 single CuTeDSL launch per KDA layer**:
- **Numerical parity vs 4-kernel Triton KDA:** `out_max_diff = 0.00195` (**1 BF16 ULP**), `state_max_diff = 0.00012–0.00027`
- **`T=1` Fused KDA (`H=16`, `TP=4`):** `275.8 → 29.4 µs` (`B=1`, **`9.37×`**), `293.5 → 29.0 µs` (`B=16`, **`10.13×`**, saving **`8.99 ms/step`**), `350.7 → 39.6 µs` (`B=64`, **`8.85×`**, saving **`10.58 ms/step`**)
- **`T=1` Fused KDA (`H=64`, `DP=8 EP=8`):** `267.5 → 30.7 µs` (`B=1`, **`8.71×`**), `298.8 → 39.9 µs` (`B=16`, **`7.49×`**, saving **`8.80 ms/step`**), `328.3 → 142.3 µs` (`B=64`, **`2.31×`**)
- **`T=4` Speculative Verify (`MTP=3`, `packed_fused_kda_decode`):** `42.8–44.0 µs/layer` at `H=16, N=1..16` (**`1.45–1.50 ms` total across all 34 KDA layers**)

### 2. Hopper TMA `planar` Prefill Conv1d (`--additional-config '{"kda_prefill_conv": "planar"}'`)
Replaces the default causal conv1d prefill kernel with Hopper TMA planar conv1d, cutting uncached **88.6K-token needle prefill wall time by `22.4%`** (`4.04s → 3.30s` = `26,851 input tok/s` on `TP=4`).

### 3. BF16 Recurrent KDA State (`--mamba-ssm-cache-dtype bfloat16 --gpu-memory-utilization 0.94`)
Under `DP=8 EP=8`, default `fp32` KDA state forces vLLM's hybrid KV allocator to align attention pages to **`8,704` tokens**, capping concurrent KDA slots to ~100 reqs/GPU and triggering `20–26s` queuing at `C >= 1,024`. Switching KDA recurrent state to `bfloat16`:
- Halves hybrid page alignment (`8,704 → 4,480` tokens), doubling active concurrent seats per GPU (`71.23 GiB` KV pool/GPU).
- **Passes 8/8 correctness** (including exact 88,427-token uncached needle retrieval in `5.72s`).
- Boosts `C=1,024` throughput by **`+47.5%` to `+60.1%`** (`32.2K → 47.5K` low, `26.0K → 41.6K` high, `27.3K → 43.4K` max, peaking at **`50,011 tok/s`** at `C=1,536` max) while dropping `p95` TTFT by **`24×`** (`20.8s → 0.86s`).

### 4. DeepGEMM Persistent SM90 MegaMoE (`MEGA_MOE_FP8_BLOCK_SM90`)
In `DP=8 EP=8` (`--moe-backend deep_gemm_mega_moe`), NVLink symmetric-memory EP dispatch/combine, lossless 128×128 block-FP8 WGMMA, and the **shared expert** execute inside a single persistent Hopper kernel across all MoE layers.

---

## Complete `GLM-5.3-Flash` (320B) Benchmark Matrix (`low` / `high` / `max` Aggregate `tok/s`)

| Concurrency | Baseline: Stock `2× vLLM TP=4` Triton KDA (`MTP=3`) | `2× vLLM TP=4` + `sglang-router` + SM90 Fused KDA (`MTP=3`) | `vLLM DP8+EP8` SM90 MegaMoE + Fused KDA + FP32 KDA (`MTP=2`) | **Champion: `vLLM DP8+EP8` SM90 MegaMoE + Fused KDA + BF16 KDA (`MTP=1`)** |
|---:|---:|---:|---:|---:|
| **`C=1`** | **402.5** / **298.8** / 311.0 | 401.0 / 291.1 / **316.7** | 242.0 / 195.8 / 198.9 | 200.7 / 179.9 / 186.4 |
| **`C=4`** | **1,059** / 921 / 968 | 1,013 / **938** / **974** | 752 / 650 / 630 | — |
| **`C=16`** | 3,149 / 2,459 / 2,616 | **3,201** / **2,463** / **2,634** | 2,083 / 1,887 / 2,006 | — |
| **`C=32`** | 4,832 / 3,890 / 4,036 | **4,981** / **3,954** / **4,161** | 3,769 / 3,473 / 3,532 | — |
| **`C=64`** | 2,848 / 5,742 / 5,956 | 7,006 / 5,999 / 6,154 | **7,036** / 5,993 / 6,411 | 6,879 / **6,529** / **6,492** |
| **`C=128`** | 5,239 / 8,502 / 9,605 | 5,933 / 9,109 / 9,580 | 11,153 / **10,686** / **10,964** | **11,612** / 10,534 / 10,696 |
| **`C=256`** | 13,533 / 12,379 / 13,098 | 16,965 / 12,777 / 13,337 | 20,119 / 16,540 / 16,971 | **20,668** / **18,624** / **19,041** |
| **`C=512`** | 9,026 / 7,649 / 8,177 *(collapsed)* | 18,463 / 13,960 / 14,704 | 31,028 / 25,297 / 26,317 | **34,380** / **29,607** / **30,564** |
| **`C=1,024`** | — | — | 32,206 / 26,007 / 27,251 | **47,502** / **41,639** / **43,426** |
| **`C=1,536`** | — | — | 39,040 / 31,094 / 32,406 | **42,600** / **39,557** / **50,011** |
| **`C=2,048`** | — | — | 37,010 / 29,186 / 30,650 | **44,145** / **39,913** / **40,426** |
| **`C=2,560`** | — | — | — | **45,637** / **35,078** / **38,113** |

*Active investigation note:* At `C >= 1,024`, `--api-server-count 4` + single-process SSE client saturates Python HTTP/JSON serialization (`itl_p50 = 0.02 ms`, `itl_p95 = 200–323 ms`). Scaling to `--api-server-count 8` + multi-process load generation, benchmarking `SGLang TP=8 EAGLE k=5` & `DP=8 EP=8 megamoe`, and adding Fireworks-parity multi-tenant LoRA benchmarks are next.

---

## Reproducing Our Results

### 1. Apply Hopper SM90 Fused KDA Patch (`vLLM 0.35.0` venv)
```bash
python3 patches/apply_glm53_flash_sm90_fused_kda.py
```
*(Creates `.orig_*` backups automatically; supports `--revert`.)*

### 2. Launch Serving Stacks (8× H200 SXM)
```bash
# Peak Throughput Champion (50,011 tok/s @ C=1,536; 47,502 tok/s @ C=1,024):
MODEL_PATH=/path/to/GLM-5.3-Flash bash scripts/serve_glm53_flash_vllm_megamoe.sh

# Low-Latency & Fault-Isolated 2x TP=4 + sglang-router (401 tok/s @ C=1, 3.30s 88K needle):
MODEL_PATH=/path/to/GLM-5.3-Flash bash scripts/serve_glm53_flash_2x_tp4_router.sh
```

### 3. Verify 8/8 Correctness & Run Benchmarks
```bash
python3 benchmarks/verify_correctness_glm53.py http://127.0.0.1:8000/v1 GLM53_Flash_Verify --model glm-5.3-flash
python3 benchmarks/glm53_matrix_bench.py --tag my_run --ports 8000 --model glm-5.3-flash \
  --efforts low,high,max --concurrencies 1,64,128,256,512,1024,1536,2048,2560 --warmup \
  --out benchmarks/results/my_run.json
python3 benchmarks/generate_charts.py
```

---

## Active Roadmap
1. **Break the `50K` HTTP/SSE ceiling:** `--api-server-count 8` + multi-worker benchmark client + `MTP=2` BF16 KDA sweep (`target: 55K–65K+ tok/s`).
2. **Ultra-Low-Latency `C=1` Champion:** `SGLang TP=8 + EAGLE k=5` + `--enable-linear-replayssm-spec` and `vLLM TP=8 MTP=3 --moe-backend deep_gemm` + SM90 Fused KDA (`target: 550–750+ tok/s` at `C=1`).
3. **`SGLang` High-Concurrency Comparison:** `DP-Attn=8 EP=8 --moe-a2a-backend megamoe` with [`patches/apply_sglang_sm90_megamoe_bound.py`](patches/apply_sglang_sm90_megamoe_bound.py).
4. **Fireworks-Parity Multi-Tenant Customer LoRA:** `r ∈ [4, 64]` on attention/KDA projections + `shared_experts.{gate,up,down}_proj` + router gate, keeping `MEGA_MOE_FP8_BLOCK_SM90` & `packed_fused_kda_decode` intact, with live base vs 1-LoRA vs 16-mixed-LoRA throughput & hot-swap benchmarks.
