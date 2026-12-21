# GLM-5.3-Flash — Hopper (`sm_90a`, 8× H200) Inference Optimization

High-throughput and low-latency serving recipes, **custom Hopper `sm_90a` megakernel unlocks**, reproducible launchers, correctness harnesses, and thinking-level × concurrency benchmarks for **`zai-org/GLM-5.3-Flash`** (`320B`, 45L hybrid **34 KDA linear-attention + 11 DSA sparse-attention + 288 experts + mHC**, 128×128 block-FP8) on a fixed **8× NVIDIA H200 SXM (`sm_90a`, NV18 NVLink, 141 GiB/GPU)** node.

> Looking for the full `743B` flagship model? See [`tchaton/GLM-5.3`](https://github.com/tchaton/GLM-5.3) (`31,098 tok/s` peak, `270.3 tok/s` at `C=1`).

All reported stacks pass **8/8 end-to-end correctness checks** ([`benchmarks/verify_correctness_glm53.py`](benchmarks/verify_correctness_glm53.py)), including greedy math, reasoning trace separation, structured JSON, parallel tool calls, Python LRU execution, and an **uncached ~88K-token needle-in-a-haystack** retrieval test.

---

## Key Results — `GLM-5.3-Flash` (320B, 8× H200 SXM)

| Regime | Winning Configuration (8× H200) | `low` Thinking | `high` Thinking | `max` Thinking | vs Baseline / OpenRouter |
|---|---|---:|---:|---:|---|
| **Low-Latency & Fault-Isolated (`C=1..32`)** | **`2× vLLM TP=4` + `sglang-router` + SM90 `packed_fused_kda_decode` + TMA `planar` conv1d (`MTP=3`)** | **`401.0 tok/s`** (`C=1`, `48 ms` TTFT) → **`3,201`** (`C=16`) | **`291.1 tok/s`** (`C=1`) → **`2,463`** (`C=16`) | **`316.7 tok/s`** (`C=1`) → **`2,634`** (`C=16`) | **2.0×–2.8× OpenRouter** (`143–200 tok/s`), **`3.30s`** on 88K needle (`+22.4%` faster prefill), **`+82.5%`** vs stock at `C=512` |
| **Interactive High-Throughput (`C=64..512`)** | **Patched vLLM `DP=8 EP=8` + `MEGA_MOE_FP8_BLOCK_SM90` + SM90 Fused KDA + BF16 KDA (`MTP=1`, 8 API workers)** | **`6,879`** (`C=64`) → **`11,612`** (`C=128`) → **`34,378`** (`C=512`, `70.8/user`, `27.3 ms` p50 / `30.1 ms` p95 ITL) | **`10,534`** (`C=128`) → **`30,522`** (`C=512`) | **`10,696`** (`C=128`) → **`31,366`** (`C=512`) | **`3.81×`** stock `2× TP=4` at `C=512`, `201 tok/s` even at `C=1` |
| **Peak Aggregate Throughput (`C=1,024..2,048`)** | **Patched vLLM `DP=8 EP=8` + `MEGA_MOE_FP8_BLOCK_SM90` + SM90 Fused KDA + BF16 KDA (`MTP=1`, 8 API workers)** | **`58,592.0 tok/s`** (**`7,324/GPU`**, `C=2,048`, `960 ms` TTFT, `64.3 ms` p50 / `76.3 ms` p95 ITL) | **`52,388.9 tok/s`** (**`6,549/GPU`**, `C=2,048`, `948 ms` TTFT) | **`53,496.5 tok/s`** (**`6,687/GPU`**, `C=2,048`, `896 ms` TTFT) | **`4.1×–4.3×`** stock peak, **`+50%`** over FP32 KDA, **`24×` lower p95 TTFT**, `5.72s` on 88K needle |

![GLM-5.3-Flash Hopper SM90 Throughput & Per-User Curves](assets/glm53_flash_curves.svg)

![GLM-5.3-Flash Thinking Effort Matrix (low / high / max)](assets/glm53_flash_thinking_matrix.svg)

> **Interactive curve explorer:** Open [`docs/glm53_flash_curves.html`](docs/glm53_flash_curves.html) locally in any browser to switch thinking efforts (`low`/`high`/`max`), compare Aggregate `tok/s`, Per-User Decode `tok/s`, TTFT p50, and ITL p50, toggle curves, and inspect hover metrics.

---

## What Unlocked `58,592 tok/s` on Hopper H200 (`sm_90a`)

### 1. Custom Hopper SM90 CuTeDSL Fused KDA Decode Patch ([`patches/apply_glm53_flash_sm90_fused_kda.py`](patches/apply_glm53_flash_sm90_fused_kda.py))
`GLM-5.3-Flash` has **34 KDA linear-attention layers** out of 45. Upstream `vLLM 0.35.0` gates FlashInfer's CuTeDSL `fused_kda_decode` (`T=1`) and `packed_fused_kda_decode` (`T=2..8` speculative MTP verify) behind `is_device_capability_family(100)`, and FlashInfer's `fused_kda_decode_multitoken.py` contains a soft `if major != 10:` check despite containing **zero SM100-only PTX instructions**.

Our reversible patch lifts both guards on Hopper (`sm_90a`) and extends head-count support to `H=8` (unlocking `TP=8` with `MTP=1..7`), fusing `causal_conv1d_update + SiLU + KDA recurrence + gated RMSNorm` into **1 single CuTeDSL launch per KDA layer**:
- **Numerical parity vs 4-kernel Triton KDA:** `out_max_diff = 0.00195` (**1 BF16 ULP**), `state_max_diff = 0.00012–0.00027`
- **`T=1` Fused KDA (`H=16`, `TP=4`):** `275.8 → 29.4 µs` (`B=1`, **`9.37×`**), `293.5 → 29.0 µs` (`B=16`, **`10.13×`**, saving **`8.99 ms/step`**), `350.7 → 39.6 µs` (`B=64`, **`8.85×`**, saving **`10.58 ms/step`**)
- **`T=1` Fused KDA (`H=64`, `DP=8 EP=8`):** `267.5 → 30.7 µs` (`B=1`, **`8.71×`**), `298.8 → 39.9 µs` (`B=16`, **`7.49×`**, saving **`8.80 ms/step`**), `328.3 → 142.3 µs` (`B=64`, **`2.31×`**)
- **`T=4` Speculative Verify (`MTP=3`, `packed_fused_kda_decode`):** `42.8–44.0 µs/layer` at `H=16, N=1..16` (**`1.45–1.50 ms` total across all 34 KDA layers**)
- **`H=8` (`TP=8`, `MTP=5`) Prefill Record:** Combined with TMA `planar` conv1d, cuts uncached **88.5K-token needle prefill to `2.39s` (`37,037 input tok/s`)**

### 2. Hopper TMA `planar` Prefill Conv1d (`--additional-config '{"kda_prefill_conv": "planar"}'`)
Replaces the default causal conv1d prefill kernel with Hopper TMA planar conv1d, cutting uncached **88.6K-token needle prefill wall time by `22.4%`** (`4.04s → 3.30s` = `26,851 input tok/s` on `TP=4`, and `2.39s` on `TP=8`).

### 3. BF16 Recurrent KDA State (`--mamba-ssm-cache-dtype bfloat16 --gpu-memory-utilization 0.94`)
Under `DP=8 EP=8`, default `fp32` KDA state forces vLLM's hybrid KV allocator to align attention pages to **`8,704` tokens**, capping concurrent KDA slots to ~100 reqs/GPU and triggering `20–26s` queuing at `C >= 1,024`. Switching KDA recurrent state to `bfloat16`:
- Halves hybrid page alignment (`8,704 → 4,480` tokens), doubling active concurrent seats per GPU (`71.23 GiB` KV pool/GPU, **`2,048` active zero-queue seats** across 8× H200).
- **Passes 8/8 correctness** (including exact 88,427-token uncached needle retrieval in `5.72s`).
- Boosts `C=2,048` throughput by **`+58%` to `+80%`** over FP32 KDA (`37.0K → 58.6K` low, `29.2K → 52.4K` high, `30.7K → 53.5K` max) while dropping `p95` TTFT by **`24×`** (`20.8s → 0.96s`).

### 4. DeepGEMM Persistent SM90 MegaMoE (`MEGA_MOE_FP8_BLOCK_SM90`)
In `DP=8 EP=8` (`--moe-backend deep_gemm_mega_moe`), NVLink symmetric-memory EP dispatch/combine, lossless 128×128 block-FP8 WGMMA, and the **shared expert** execute inside a single persistent Hopper kernel across all MoE layers.

### 5. Breaking the `50K` HTTP/SSE & Python GIL Ceiling (`--api-server-count 8` + Multi-Process Client)
At `C >= 1,024`, 4 uvicorn API workers and a single-process client bottleneck on Python SSE framing (`44K–50K` plateau with `itl_p95 = 323 ms`). Scaling to **`--api-server-count 8`** (one API worker per DP engine) and benchmarking with `--procs 16` jumped `C=2,048` by **`+32.7%`** (`44.1K → 58,592 tok/s`) and flattened `itl_p95` by **`4.2×`** (`323 ms → 76.3 ms`).

---

## Fireworks-Parity Multi-Tenant Customer LoRA (16 Simultaneous Tenants, 8/8 Verified)

Following Fireworks AI's production MoE LoRA recipe (targeting all **326 non-routed linear projections** across all 45 layers — KDA `q/k/v/o_proj`, DSA `q_a/kv_a/q_b/kv_b/o_proj`, dense MLP + `shared_experts.{gate,up,down}_proj` — while keeping Hopper `deep_gemm` block-FP8 routed MoE untouched), we benchmarked **16 real PEFT `r=16` adapters** (`106.7 MiB` each) loaded dynamically on `SGLang TP=8` (`csgmv`, `max_rank=64`, `--max-device-loras 17`, `--max-host-loras 34`, `--enable-lora-overlap-loading`).

### Patch: [`patches/apply_sglang_lora_skip_routed_moe.py`](patches/apply_sglang_lora_skip_routed_moe.py)
Passing `gate_proj`/`up_proj`/`down_proj` to stock SGLang wraps every 288-expert `FusedMoE` layer (breaking Hopper `deep_gemm` MoE and allocating **96+ GiB/GPU** of unused 4D per-expert LoRA buffers). Our reversible 2-line patch (`SGLANG_LORA_SKIP_ROUTED_MOE=1`) skips routed `FusedMoE` wrapping while keeping `shared_experts` + dense MLP + all KDA/DSA projections LoRA-enabled, reducing LoRA pool HBM to `< 2 GiB/GPU`.

- **8/8 Correctness PASS** with live customer adapter `glm-5.3-flash:tenant_00_r16` (including uncached **88.4K-token needle in `3.30s`**)
- **Dynamic adapter lifecycle (`/load_lora_adapter` / `/unload_lora_adapter`):** **`66.9 ms` p50** (`58.1 ms` warm, `444.9 ms` cold first load), **`11.0 ms` unload**, **`56.3 ms` hot-reload**
- **Multi-tenant throughput retention (`base_only` vs `1-LoRA` vs `16 simultaneous customer LoRAs` in the same continuous batch):**

| Concurrency | `low`: Base | `low`: 1-LoRA | `low`: 16-LoRAs (Retention) | `high`: Base | `high`: 1-LoRA | `high`: 16-LoRAs (Retention) | ITL Overhead (`16-LoRAs` vs Base) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C=1`** | `141.8` | `125.9` (`88.8%`) | — | `142.8` | `126.4` (`88.5%`) | — | `+0.89 ms` (across 326 LoRA layers) |
| **`C=16`** | `1,007.3` | `953.9` (`94.7%`) | `816.8` (`91.4%` dec) | `1,025.6` | `964.2` (`94.0%`) | **`933.4` (`91.0%`)** | `+1.45–1.55 ms` |
| **`C=64`** | `2,312.6` | `2,316.5` (`100%`) | **`2,264.6` (`97.9%`)** | `2,457.1` | `2,354.2` (`95.8%`) | **`2,311.2` (`94.1%`)** | `+1.62–1.65 ms` |
| **`C=128`** | `4,283.2` | `4,130.3` (`96.4%`) | **`4,055.1` (`94.7%`)** | `4,362.6` | `4,225.7` (`96.9%`) | **`4,157.0` (`95.3%`)** | `+1.41–1.53 ms` |
| **`C=256`** | `5,261.2` | `5,046.9` (`95.9%`) | **`4,988.3` (`94.8%`)** | `5,344.0` | `5,096.0` (`95.4%`) | **`5,050.1` (`94.5%`)** | **`+1.53–1.54 ms`** |

*(Tip: SGLang's `--max-device-loras` reserves 1 slot for base requests, so serving `N` concurrent customer adapters without LRU thrashing requires `--max-device-loras N+1` and `--max-host-loras <= 2 * max-device-loras`.)*

---

## Complete `GLM-5.3-Flash` (320B) Benchmark Matrix (`low` / `high` / `max` Aggregate `tok/s`)

| Concurrency | Baseline: Stock `2× vLLM TP=4` Triton KDA (`MTP=3`) | `2× vLLM TP=4` + `sglang-router` + SM90 Fused KDA (`MTP=3`) | `SGLang TP=8` EAGLE-5 + Hopper KDA-PTPC | `vLLM TP=8` DeepGEMM + SM90 Fused KDA (`H=8`, `MTP=5`) | `vLLM DP8+EP8` SM90 MegaMoE + FP32 KDA (`MTP=2`) | **Champion: `vLLM DP8+EP8` SM90 MegaMoE + BF16 KDA (`MTP=1`, 8 API workers)** |
|---:|---:|---:|---:|---:|---:|---:|
| **`C=1`** | **402.5** / **298.8** / 311.0 | 401.0 / 291.1 / **316.7** | 367.5 / 253.6 / 283.2 | 335.1 / 245.8 / 278.7 | 242.0 / 195.8 / 198.9 | 200.7 / 179.9 / 186.4 |
| **`C=4`** | **1,059** / 921 / 968 | 1,013 / **938** / **974** | 713 / 538 / 609 | 815 / 670 / 753 | 752 / 650 / 630 | — |
| **`C=16`** | 3,149 / 2,459 / 2,616 | **3,201** / **2,463** / **2,634** | 1,885 / 1,350 / 1,467 | 2,494 / 1,802 / 1,931 | 2,083 / 1,887 / 2,006 | — |
| **`C=32`** | 4,832 / 3,890 / 4,036 | **4,981** / **3,954** / **4,161** | 3,199 / 2,224 / 2,521 | 3,756 / 2,785 / 3,033 | 3,769 / 3,473 / 3,532 | — |
| **`C=64`** | 2,848 / 5,742 / 5,956 | 7,006 / 5,999 / 6,154 | 4,822 / 3,361 / 3,828 | 5,884 / 4,303 / 4,675 | **7,036** / 5,993 / 6,411 | 6,879 / **6,529** / **6,492** |
| **`C=128`** | 5,239 / 8,502 / 9,605 | 5,933 / 9,109 / 9,580 | 4,501 / 3,466 / 3,974 | 8,541 / 6,610 / 6,930 | 11,153 / **10,686** / **10,964** | **11,612** / 10,534 / 10,696 |
| **`C=256`** | 13,533 / 12,379 / 13,098 | 16,965 / 12,777 / 13,337 | — | — | 20,119 / 16,540 / 16,971 | **20,668** / **18,624** / **19,041** |
| **`C=512`** | 9,026 / 7,649 / 8,177 *(collapsed)* | 18,463 / 13,960 / 14,704 | — | — | 31,028 / 25,297 / 26,317 | **34,378** / **30,522** / **31,366** |
| **`C=1,024`** | — | — | — | — | 32,206 / 26,007 / 27,251 | **47,198** / **42,878** / **43,052** |
| **`C=1,536`** | — | — | — | — | 39,040 / 31,094 / 32,406 | **55,824** / **48,970** / **49,795** |
| **`C=2,048`** | — | — | — | — | 37,010 / 29,186 / 30,650 | **58,592** / **52,389** / **53,497** |
| **`C=2,560`** | — | — | — | — | — | 50,560 / 45,237 / 46,118 |
| **`C=3,072`** | — | — | — | — | — | 53,441 / 47,920 / 49,131 |

*Key insight:* With only ~12B active parameters (`3 GB/GPU` at `TP=4`), `GLM-5.3-Flash` at `C=1` is dominated by 90 TP AllReduces per step rather than HBM weight bandwidth — so **`2× TP=4` (`MTP=3`) beats both `vLLM TP=8` (`MTP=5`) and `SGLang TP=8` (`EAGLE k=5`)** at `C=1..32` (`401` vs `368`/`335 tok/s`) while giving 2× fault isolation. Conversely, `vLLM TP=8` + our `H=8` SM90 Fused KDA + TMA `planar` conv1d sets the uncached **88.5K-token prefill record at `2.39s` (`37,037 input tok/s`)**, and `vLLM DP=8 EP=8` + `MEGA_MOE_FP8_BLOCK_SM90` + BF16 KDA + 8 API workers sets the aggregate record at **`58,592 tok/s` (`7,324/GPU`)** at `C=2,048` with `64.3 ms` p50 / `76.3 ms` p95 ITL.

---

## Reproducing Our Results

### 1. Apply Hopper SM90 Patches
```bash
# vLLM 0.35.0 venv: Hopper SM90 Fused KDA (H=8/16/64, T=1..8)
python3 patches/apply_glm53_flash_sm90_fused_kda.py

# SGLang venv (only needed for Fireworks-parity multi-tenant LoRA):
python3 patches/apply_sglang_lora_skip_routed_moe.py /path/to/sglang/python/sglang
```
*(Both create `.orig_*` backups automatically and support `--revert`.)*

### 2. Launch Serving Stacks (8× H200 SXM)
```bash
# Peak Throughput Champion (58,592 tok/s @ C=2,048; 7,324 tok/s/GPU; 8 API workers):
MODEL_PATH=/path/to/GLM-5.3-Flash bash scripts/serve_glm53_flash_vllm_megamoe.sh

# Low-Latency & Fault-Isolated 2x TP=4 + sglang-router (401 tok/s @ C=1, 3.30s 88K needle):
MODEL_PATH=/path/to/GLM-5.3-Flash bash scripts/serve_glm53_flash_2x_tp4_router.sh

# SGLang TP=8 Low-Latency EAGLE-5 + Hopper KDA-PTPC (367.5 tok/s @ C=1, 3.38s 88K needle):
MODEL_PATH=/path/to/GLM-5.3-Flash bash scripts/serve_glm53_flash_sglang_lowlat.sh

# Fireworks-Parity Multi-Tenant Customer LoRA (16 simultaneous r=16 tenants, 94.5-97.9% retention):
MODEL_PATH=/path/to/GLM-5.3-Flash bash scripts/serve_glm53_flash_sglang_lora.sh
```

### 3. Verify 8/8 Correctness & Run Benchmarks
```bash
python3 benchmarks/verify_correctness_glm53.py http://127.0.0.1:8000/v1 GLM53_Flash_Verify --model glm-5.3-flash
python3 benchmarks/glm53_matrix_bench.py --tag my_run --ports 8000 --model glm-5.3-flash \
  --efforts low,high,max --concurrencies 1,64,128,256,512,1024,1536,2048,2560,3072 \
  --procs 16 --warmup --out benchmarks/results/my_run.json
python3 benchmarks/bench_lora_fireworks.py --model-dir /path/to/GLM-5.3-Flash \
  --lora-dir /tmp/glm53_flash_loras_r16 --num-adapters 16 --rank 16 \
  --admin-key fireworks-lora-bench --out benchmarks/results/lora_run.json
python3 benchmarks/generate_charts.py
```

---

## Future Explorations
1. **`SGLang` High-Concurrency `DP-Attn=8 EP=8` + MegaMoE:** Compare against our `58.6K` `vLLM DP=8 EP=8` champion using [`patches/apply_sglang_sm90_megamoe_bound.py`](patches/apply_sglang_sm90_megamoe_bound.py).
2. **`vLLM` Multi-Tenant LoRA + `DP=8 EP=8` MegaMoE:** Combine `MEGA_MOE_FP8_BLOCK_SM90` with Fireworks-parity non-routed LoRA (`csgmv`) to push multi-tenant aggregate throughput past `40K+ tok/s`.
3. **Sub-`5 ms` `C=1` AllReduce Fusion:** Fuse Hopper NVLink symmetric-memory AllReduce directly into `o_proj` / `shared_experts.down_proj` epilogues to eliminate the 90 TP AllReduces dominating `C=1` decode.
