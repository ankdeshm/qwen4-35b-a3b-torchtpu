# Analytic TPU v5p Roofline Model: Qwen/Qwen4-35B-A3B (`qwen4_moe`, BF16)

**Provenance:** Every roofline number in this report is **modelled** from tensor shapes, TPU v5p hardware limits cited from `tpu-knowledge-base`, and `cost_estimator/collective.py` (`kernel_efficiency = 1.0`, compute/HBM overlapped within an op, collectives fully exposed). Measured `vllm-torchtpu` Iter 1A/1B numbers and XProf breakdowns are cited purely as empirical reference anchors for gap/headroom calculation.

## Reproduce Commands

```bash
OUT=~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/roofline
SCRIPTS=~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/tpu-roofline
SOL=~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/scripts/sol_analyzer

# 1. Package roofline.py selftest + GQA/DSA/MoE baseline artifacts (roofline_data.json & serving.py)
python3 "$SCRIPTS/roofline.py" --selftest
python3 "$SCRIPTS/roofline.py" "$OUT/qwen4-35b-a3b-v5p-tp4.json" --layer-csv "$OUT/qwen4-v5p-tp4.layers.csv" > "$OUT/qwen4-v5p-tp4.raw.txt"
python3 "$SCRIPTS/roofline.py" "$OUT/qwen4-35b-a3b-v5p-tp16-cells.json" --layer-csv "$OUT/qwen4-v5p-tp16-cells.layers.csv" > "$OUT/qwen4-v5p-tp16-cells.raw.txt"
python3 "$SCRIPTS/roofline_data.py" --run "$OUT/qwen4-35b-a3b-v5p-tp4.json" "$OUT/qwen4-v5p-tp4.layers.csv" --run "$OUT/qwen4-35b-a3b-v5p-tp16-cells.json" "$OUT/qwen4-v5p-tp16-cells.layers.csv" -o "$OUT/roofline_data.json"
python3 "$SCRIPTS/serving.py" "$OUT/qwen4-35b-a3b-v5p-tp4.json" --concurrency 64 --both > "$OUT/qwen4-v5p-tp4.serving.txt"

# 2. sol_analyzer --e2e_sweep (v5p 2x2x1 & 2x2x4)
python3 "$SOL/cli.py" --e2e_sweep --hf_config docs/qwen4-35b-a3b-config.json --hardware v5p=2x2x1 --min_tp 1 --gpu_memory_utilization 0.90 --allowed_precisions current --concurrency 64 --isl 1024 --osl 256 --chunk_budget 8192 --json_out "$OUT/sol_e2e_sweep_v5p_2x2x1.json"
python3 "$SOL/cli.py" --e2e_sweep --hf_config docs/qwen4-35b-a3b-config.json --hardware v5p=2x2x4 --min_tp 1 --gpu_memory_utilization 0.90 --allowed_precisions current --concurrency 64 --isl 32768 --osl 256 --chunk_budget 8192 --json_out "$OUT/sol_e2e_sweep_v5p_2x2x4.json"

# 3. Complete Qwen4-35B-A3B exact roofline (GDN + QSA pooled indexer + sigmoid gate + HC + PLE + MoE + collective.py) + hand-recompute verification
python3 "$OUT/qwen4_v5p_roofline.py"
python3 "$OUT/verify_hand_recomputes.py"
```

---

## 1. Inputs & Provenance

### 1.1 Model Shapes & Numerics (`Qwen/Qwen4-35B-A3B`)

Full architecture spec written to `arch-spec-qwen4-35b-a3b.md` (since `tpu-knowledge-base` had no `qwen4-35b-a3b-architecture` entry).

| Input | Value | Source |
| --- | --- | --- |
| Architecture | `qwen4_moe` (`Qwen4MoeForConditionalGeneration`): **40 layers** = **30 GDN** (`linear_attention`) + **10 QSA** (`full_attention`, every 4th layer: 3, 7, ..., 39) | `docs/qwen4-35b-a3b-config.json` |
| Backbone & Vocab | `hidden_size = 2048`, `vocab_size = 248320`, `tie_word_embeddings = false`; **34.85 B total / 3.13 B active** text params | `qwen4-35b-a3b-config.json` |
| QSA (10 layers) | `H_q = 16`, `H_kv = 2`, `D_h = 256`, `D_rope = 64` (`0.25 × 256`), `output_gate_type = "sigmoid"`; Indexer: `H_idx = 4`, `H_idx_kv = 1`, `D_idx = 128`, `indexer_compress_ratio = 4`, `indexer_budget = 2048` (**512 pooled blocks**) | `qwen4-35b-a3b-config.json` |
| GDN (30 layers) | `H_k = 16`, `D_k = 128` (`2048`), `H_v = 32`, `D_v = 128` (`4096`), `K_conv = 4` (`D_conv = 8192`), chunk size `C = 64`, `mamba_ssm_dtype = float32` (4 B recurrent state) | `qwen4-35b-a3b-config.json` & `model/common/attention/gdn/gdn.md` |
| MoE (all 40 layers) | `E = 256` routed experts, `top_k = 8`, `F_e = 512`, 1 shared expert `F_s = 512`, SwiGLU (3 proj) | `qwen4-35b-a3b-config.json` |
| Hyper-Connections & PLE | `hc_count = 4`, `hc_lowrank = 256` (all 40 layers × 2 sublayers); PLE on layer 2 (`ple_embed_dim = 2048`, `ple_conv_kernel_size = 4`) | `qwen4-35b-a3b-config.json` |
| Numerics | Weights **BF16 (2 B)**, activations **BF16 (2 B)**, QSA KV & indexer K cache **BF16 (2 B)**, indexer top-k indices **int32 (4 B)**, GDN recurrent state **FP32 (4 B)**, GDN conv state **BF16 (2 B)** | `qwen4-35b-a3b-config.json` + `launch_vllm_single_host.sh` (`--kv-cache-dtype auto`) + `TYPE_PROMOTION.md` |
| `roofline.py` numerics line | `! numerics defaulted to bf16 at: dcp_lse, dcp_combine` | verbatim from `qwen4-v5p-tp4.raw.txt` |

### 1.2 Hardware Specs (TPU v5p, Megacore: 1 Logical Device = 1 Chip = 2 TensorCores)

All hardware specs come from `tpu-knowledge-base` (queried 2026-12-25); none is carried from another generation.

| Field | Value (per chip, Megacore) | Source |
| --- | --- | --- |
| `gen`, `d2d` | `v5p`, `d2d = false` (Megacore unified chip, 2 TensorCores sharing HBM) | `jax-tpu-info` (`https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py`, retrieved 2026-12-25): `supports_megacore=True`; `cloud-tpu-v5p` |
| `slice_dims` | `2x2x1` (4 chips, 1 host `ct5p-hightpu-4t`) and `2x2x4` (16 chips, 4 hosts) — **both are sub-cube 3D meshes with NO wraparound** (OCS wraparound requires multiples of `4x4x4`) | `cloud-tpu-v5p` (`https://docs.cloud.google.com/tpu/docs/v5p`, retrieved 2026-12-25) & `ici.md` (`https://jax-ml.github.io/scaling-book/tpus/`) |
| `peak_bf16`, `peak_fp8` | **459 TFLOP/s** BF16 (`4.59e14` FLOP/s/chip); 459 TFLOP/s FP8 (unused; model is BF16) | `cloud-tpu-v5p` (`https://docs.cloud.google.com/tpu/docs/v5p`, retrieved 2026-12-25); `jax-tpu-info` (`4.59e14 // 2` per TC) |
| `hbm_bw` | **2,765 GB/s** (`2.765e12` B/s/chip; note `jax-tpu-info` lists `2.46e12`, scaling-book `2.8e12`) | `cloud-tpu-v5p` (`https://docs.cloud.google.com/tpu/docs/v5p`, retrieved 2026-12-25) |
| `hbm_capacity` | **95 GiB** user-allocatable (`102,005,473,280` B) out of 96 GiB physical per chip | `cloud-tpu-v5p` (`https://docs.cloud.google.com/tpu/docs/v5p`, retrieved 2026-12-25) |
| `ici_bw` (one-way / link) | **90 GB/s** (`9.0e10` B/s one-way per link; `180 GB/s` bidi/axis across 3 axes; vendor total 1200 GBps bidi/chip = 100 GB/s sensitivity noted in §5) | `ici.md` & `critical-batch-size.md` (`https://jax-ml.github.io/scaling-book/tpus/`) |
| `peak_vpu_fp32`, `peak_vpu_bf16` | **14.0 TFLOP/s** per chip (`7.0e12` FLOP/s per TensorCore × 2 cores; pre-v6e VPUs execute FP32 only, no packed BF16 VPU) | `vpu.md` (`https://jax-ml.github.io/scaling-book/tpus/`) |
| `mxu_min_dim` | **128** (`128 × 128` systolic array; 4 MXUs/TC = 8 MXUs/chip) | `mxu.md` & `jax-tpu-info` (`mxu_column_size=128`, retrieved 2026-12-25) |
| `vmem` & `sparsecore_vmem_bytes` | TC usable scoped VMEM: **63.94 MiB** (`65,472 KiB` per TC; 64 MiB physical/TC); SparseCore VMEM: **8 MiB** (`512 KiB × 16` subcores, 4 SCs/chip) | `xla-scoped-vmem` (`https://github.com/openxla/xla/blob/main/docs/errors/error_1001.md`) & `jax-tpu-info` |
| **Assumed modelling constants** | `hop_latency=1e-6`, `d2d_hop_latency=0.0`, `ici_contention=1.0`, `memory_utilization=0.90` (`launch_vllm_single_host.sh`), `resident_overhead_gb=4.0`, `kernel_efficiency=1.0` | starting config defaults (`glm-5.2-fp8-8k1k-2x2x2.json`) & `launch_vllm_single_host.sh` |

### 1.3 Sharding & Workload

- **TP=4 (`2x2x1`, 4 chips, 1 host):** `TP=4, DP=1, EP=1` (baseline `launch_vllm_single_host.sh`) and `TP=4, DP=1, EP=4` (`--enable-expert-parallel` on TP=4: `E_loc=64`, `F_e_loc=512`, `R_loc=2T`, zero cross-DP EP AG because residual stream is replicated across TP; plus `TP=4, EP=4 + HCSP` and `DP=4, EP=4` comparisons). Note QSA has `H_kv = 2`, so **`H_kv_loc = max(1, 2/4) = 1` (KV heads replicated 2× across TP=4)**.
- **TP=16 (`2x2x4`, 16 chips, 4 hosts):** `TP=16, DP=1, EP=16` (`E_loc=16`, `F_e_loc=512`, `R_loc=0.5T`) vs `TP=16, DP=1, EP=1` (`E_loc=256`, `F_e_loc=32` -> **4× MXU contraction padding on FFo!**). Note QSA KV heads replicate **8×** (`H_kv_loc = 1`).
- **Workload:** Decode at `batch=1 ctx=1024`, `batch=1 ctx=32768`, `batch=64 ctx=1024`; Prefill at `isl=1024` (single pass, dense QSA since `1024 <= 2048`) and `isl=32768` (chunked `mnbt=8192` -> **4 chunks of 8,192 tokens**, sparse QSA selecting 512 pooled blocks = 2,048 KV tokens/query).

---

## 2. Headline Roofline Floors & Exact Gap/Headroom vs Measured `vllm-torchtpu` Iter 1A/1B

### 2.1 Master Roofline Table (All Requested Cells — Exact Qwen4-35B-A3B Model)

| Cell / Sharding | Regime | Floor (ms) | Bound Split (HBM / MXU / VPU / ICI) | Padded GFLOP | HBM Traffic (GB) | ICI Time (ms) | Notes |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| **TP=4, EP=1** (`2x2x1`) | Decode `b=1, ctx=1K` | **1.035** | 68.0% / 0.0% / 0.0% / 32.0% | 2.0 | 1.95 | 0.331 | Sparse active-8 experts; all-256 read = 6.678 ms |
| **TP=4, EP=4** (`2x2x1`) | Decode `b=1, ctx=1K` | **1.033** | 68.0% / 0.0% / 0.0% / 32.0% | 2.0 | 1.94 | 0.331 | Balanced mean (2 exp/chip); straggler (`E[max]=3.54` exp) = **1.174 ms** |
| **TP=4, EP=1** (`2x2x1`) | Decode `b=1, ctx=32K` | **1.047** | 68.4% / 0.0% / 0.0% / 31.6% | 2.1 | 1.98 | 0.331 | Sparse QSA: only **+0.012 ms** over 1K! (all-256 = 6.689 ms) |
| **TP=4, EP=4** (`2x2x1`) | Decode `b=1, ctx=32K` | **1.044** | 68.3% / 0.0% / 0.0% / 31.7% | 2.1 | 1.97 | 0.331 | Balanced mean; straggler = **1.185 ms** |
| **TP=4, EP=1** (`2x2x1`) | Decode `b=64, ctx=1K` | **7.606** | 91.6% / 0.0% / 0.0% / 8.4% | 126.1 | 19.27 | 0.635 | 222.5/256 experts hit; all-256 read = 8.370 ms; GDN FP32 state = 0.732 ms |
| **TP=4, EP=4** (`2x2x1`) | Decode `b=64, ctx=1K` | **7.470** | 91.5% / 0.0% / 0.0% / 8.5% | 126.0 | 18.90 | 0.635 | -0.136 ms from 4× less MoE permute/unpermute/combine |
| *DP=4, EP=4 (`2x2x1`, ref)* | *Decode `b=64` (16/chip), 1K* | *7.946* | *95.7% / 0.0% / 0.0% / 4.3%* | *104.9* | *21.03* | *0.338* | *Unsharded GDN/QSA weights + 3 EP collectives/layer* |
| **TP=4, EP=1** (`2x2x1`) | Prefill `isl=1K` (dense QSA) | **17.215** | 66.4% / 15.2% / 0.0% / 18.4% | 1,755.5 | 35.47 | 3.159 | Single chunk; MoE weights + permute dominate HBM |
| **TP=4, EP=4** (`2x2x1`) | Prefill `isl=1K` (dense QSA) | **15.030** | 61.5% / 17.4% / 0.0% / 21.0% | 1,754.5 | 29.43 | 3.159 | **1.15× faster** than EP=1 (4× less MoE permute/act) |
| **TP=4, EP=1** (`2x2x1`) | Prefill `isl=32K` (4×8192, sparse QSA SoL) | **384.647** | 51.9% / 23.9% / 0.3% / 23.9% | 59,878.6 | 645.62 | 91.897 | Paged sparse FlashAttn + tiled indexer (`QSA+Idx = 35.98 ms`) |
| **TP=4, EP=4** (`2x2x1`) | Prefill `isl=32K` (4×8192, sparse QSA SoL) | **317.343** | 34.2% / 36.5% / 0.4% / 29.0% | 59,846.4 | 452.35 | 91.897 | **1.21× faster** than EP=1 (-67.3 ms MoE HBM) |
| **TP=4, EP=4 + HCSP** | Prefill `isl=32K` (4×8192, sparse QSA SoL) | **252.777** | 24.5% / 38.7% / 0.5% / 36.4% | 51,286.0 | 290.28 | 91.897 | **1.52× faster** than TP=4 EP=1 (-64.6 ms HC sharding) |
| *TP=4, EP=1 (NON-SoL)* | *Prefill `isl=32K` w/ Materialized KV Gather* | *1104.381* | *83.5% / 7.8% / 0.4% / 8.3%* | *59,917.1* | *2,648.65* | *91.897* | *Diagnostic: 100% HBM BW ceiling if `[T,2048,1,256]` K+V is materialized* |
| **TP=16, EP=16** (`2x2x4`) | Decode `b=1, ctx=1K` | **1.117** | 26.7% / 0.0% / 0.0% / 73.3% | 0.8 | 0.83 | 0.819 | **Slower than TP=4!** 3D-mesh 5-hop ICI lat = 0.819 ms; straggler (`2.06` exp) = **1.260 ms** |
| **TP=16, EP=1** (`2x2x4`) | Decode `b=1, ctx=1K` | **1.120** | 26.9% / 0.0% / 0.0% / 73.1% | 1.0 | 0.83 | 0.819 | Same ICI latency floor |
| **TP=16, EP=16** (`2x2x4`) | Decode `b=64, ctx=1K` | **3.228** | 66.8% / 0.0% / 0.0% / 33.2% | 53.9 | 5.96 | 1.073 | **2.31× faster** than TP=4 EP=4 (MoE HBM ÷ 4: 5.08 -> 1.27 ms) |
| **TP=16, EP=1** (`2x2x4`) | Decode `b=64, ctx=1K` | **3.401** | 68.5% / 0.0% / 0.0% / 31.5% | 62.1 | 6.44 | 1.073 | +0.17 ms extra local permute/act traffic |
| **TP=16, EP=16** (`2x2x4`) | Prefill `isl=32K` (4×8192, sparse QSA SoL) | **214.795** | 37.7% / 25.2% / 0.4% / 36.7% | 27,737.0 | 310.86 | 78.744 | **1.48× faster** than TP=4 EP=4 (**134.1 ms** w/ HCSP!); 3D Z-axis cuts ICI BW |
| **TP=16, EP=1** (`2x2x4`) | Prefill `isl=32K` (4×8192, sparse QSA SoL) | **302.491** | 57.8% / 15.9% / 0.3% / 26.0% | 31,900.4 | 555.14 | 78.744 | **4× MXU padding on MoE FFo (`32->128`)** + 16× MoE permute HBM (+87.7 ms penalty vs EP=16!) |

### 2.2 Exact Gap & Headroom vs Measured `vllm-torchtpu` Iter 1A / 1B (TPU v5p TP=4)

| Benchmark Point (TP=4, BF16) | Measured `vllm-torchtpu` | Roofline SoL Floor (TP=4, EP=1) | Roofline SoL (EP=4 / +HCSP) | Gap (`Meas / SoL`) | Headroom (`ms` / `%`) | Primary Root Cause of Gap |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **1K c=1 TPOT** (`isl1k_osl256_c1`) | **10.19 ms** | **1.035 ms** *(all-256: 6.68)* | 1.033 ms | **9.85×** | **9.15 ms (89.8%)** | Non-GEMM XLA overhead: XProf decode shows `loop fusion` (37.4%) + `data formatting` (11.8%) + `custom-call`/`conv` only 2.05 ms/step (confirming MoE IS sparse) |
| **32K c=1 TPOT** (`isl32k_osl256_c1`) | **14.49 ms** *(XProf: 14.93/step)* | **1.047 ms** | 1.044 ms | **13.84×** | **13.44 ms (92.8%)** | 1K→32K delta is **+4.30 ms measured vs +0.012 ms SoL (358×!)** — XProf decode shows `gather_offload_async_done` (1.70 ms/step) + `top_k` sort (0.81 ms/step) + `slice_bitcast` |
| **1K c=64 Decode ITL / TPOT** | **22.59 ms ITL** *(27.33 TPOT)* | **7.606 ms** | 7.470 ms | **2.97×** *(3.59×)* | **14.98 ms (66.3%)** | Fixed per-step loop/layout overhead amortizes as real MoE (5.13 ms) + FP32 GDN state (0.73 ms) HBM work grows 10× |
| **1K c=1 TTFT** (`isl1k_osl256_c1`) | **98.60 ms** | **17.215 ms** | 15.030 ms | **5.73×** | **81.39 ms (82.5%)** | Dense QSA (no sparse gather); gap is MoE/GDN/HC layout & unfused loop overhead |
| **32K c=1 TTFT** (`isl32k_osl256_c1`) | **10,202 ms** *(XProf: 21,295 self / 2 TCs = 10,648 wall)* | **384.647 ms** | 317.343 / **252.777 ms** | **26.52×** *(32.15× / 40.36×)* | **9,817 ms (96.2%)** | **QSA materialized KV gather** (`gather_offload_async_done` = 12,456 ms self / **6,228 ms wall = 58.5%**, achieving ~7.7% HBM BW) + `data formatting` (1,476 ms wall) + `sort` (460 ms wall) |

### 2.3 Serving Throughput, HBM Resident Footprint, and `sol_analyzer --e2e_sweep` Summary

- **Per-Chip HBM Footprint (Exact Qwen4, BF16, 95 GiB × 0.90 − 4 GiB = 81.5 GiB budget):**
  - **TP=4 (`2x2x1`):** Weights = **16.52 GiB** (MoE routed `15.00 GiB`, GDN `0.47 GiB`, Embed+LM Head `0.47 GiB`, HC `0.31 GiB`, QSA `0.15 GiB`, Shared `0.06 GiB`, Router `0.04 GiB`, PLE `0.01 GiB`). KV + GDN state pool = **64.98 GiB**. Per 32K sequence = **355.4 MiB** (`320.0 MiB` QSA KV + `20.0 MiB` QSA pooled indexer K + `15.35 MiB` GDN FP32+conv state) → fits **187 concurrent 32K requests** (vs only 51 in `roofline.py`'s 40-GQA-layer approximation!).
  - **TP=16 (`2x2x4`):** Weights = **4.43 GiB**, KV+state pool = **77.07 GiB**, per 32K sequence = **343.8 MiB** (`GDN = 3.84 MiB`, QSA KV unchanged at `340.0 MiB` because `H_kv=2` replicates 8×!) → fits **229 concurrent 32K requests**.
- **Model-1 Serving Throughput (Exact Qwen4 Floor, TP=4, 1K/256 @ c=64):**
  - `T_prefill = 17.215 ms`, `T_step = 7.606 ms` → `QPS_prefill = 58.09 req/s`, `QPS_decode = 32.87 req/s` → **`QPS = 20.99 req/s`**, **`output throughput = 5,373.6 tok/s`** (**1,343.4 tok/s/chip**; total `26,868 tok/s`, prefill share `36.1%`) vs measured **`2,036.5 tok/s`** (`509.1 tok/s/chip`, **2.64× headroom**). With `EP=4`: **5,700.3 tok/s** (`1,425.1/chip`).
- **`sol_analyzer --e2e_sweep` Results (`sol_e2e_sweep_v5p_2x2x1.json`, `sol_e2e_sweep_v5p_2x2x4.json`, current BF16, L1 derated `0.95/0.90`):**
  - **v5p `2x2x1` (`1K:256 @ c=64`, `mnbt=8192`):** `same_precision_sol_tps = 6725.9 tok/s`, `recommended_sharding = TP4xDP1·EP4`, `sharding_changes_with_precision = False`, `peak_capacity = TP1xDP4·EP4 @ c=2048 -> 23762.0 tok/s` (`ep_overlap_gain_pct = 23.6%` >= 15% overlap upside!).
  - **v5p `2x2x4` (`32K:256 @ c=64`, `mnbt=8192`):** `same_precision_sol_tps = 4015.5 tok/s`, `recommended_sharding = TP1xDP16·EP1` (at c=64; `TP16xDP1·EP16` gives 1,471.0 tok/s with TTFT 215 ms vs 835 ms on DP16), `peak_capacity = TP1xDP16·EP1 @ c=256 -> 4611.9 tok/s`. *(Caveat: `sol_analyzer` does not recognize `qwen4_moe`'s QSA indexer, sigmoid output gate, `hc_count=4`, or PLE keys — see §6.)*

---

## 3. Where the Time Goes — By Block & Boundness Split, Per Regime

Every block total equals the exact sum of its leaf ops in `qwen4_v5p_roofline_results.json`.

| Regime | Embed/Head | PLE (L2) | Hyper-Conn | GDN (30L) | QSA (10L) | QSA Indexer (10L) | MoE (40L) | **Total ms** | Bound Split (HBM / MXU / VPU / ICI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| TP=4 EP=1 Decode b=1 1K | 0.100 | 0.003 | 0.124 | 0.316 | 0.097 | 0.010 | 0.385 | **1.035** | 68.0% / 0.0% / 0.0% / 32.0% |
| TP=4 EP=1 Decode b=1 32K | 0.100 | 0.003 | 0.124 | 0.316 | 0.101 | 0.017 | 0.385 | **1.047** | 68.4% / 0.0% / 0.0% / 31.6% |
| TP=4 EP=1 Decode b=64 1K | 0.247 | 0.004 | 0.274 | 1.142 | 0.366 | 0.011 | 5.562 | **7.606** | 91.6% / 0.0% / 0.0% / 8.4% |
| TP=4 EP=4 Decode b=64 1K | 0.247 | 0.004 | 0.274 | 1.142 | 0.366 | 0.011 | 5.425 | **7.470** | 91.5% / 0.0% / 0.0% / 8.5% |
| TP=4 EP=1 Prefill 1K (dense QSA) | 0.138 | 0.025 | 2.690 | 2.603 | 0.814 | 0.059 | 10.886 | **17.215** | 66.4% / 15.2% / 0.0% / 18.4% |
| TP=4 EP=4 Prefill 1K (dense QSA) | 0.138 | 0.025 | 2.690 | 2.603 | 0.814 | 0.059 | 8.701 | **15.030** | 61.5% / 17.4% / 0.0% / 21.0% |
| TP=4 EP=1 Prefill 32K (SoL) | 1.328 | 0.793 | 86.088 | 79.904 | 29.640 | 6.345 | 180.549 | **384.647** | 51.9% / 23.9% / 0.3% / 23.9% |
| TP=4 EP=4 Prefill 32K (SoL) | 1.328 | 0.793 | 86.088 | 79.904 | 29.640 | 6.345 | 113.246 | **317.343** | 34.2% / 36.5% / 0.4% / 29.0% |
| TP=4 EP=4+HCSP Prefill 32K (SoL) | 1.328 | 0.793 | 21.522 | 79.904 | 29.640 | 6.345 | 113.246 | **252.777** | 24.5% / 38.7% / 0.5% / 36.4% |
| TP=4 EP=1 Prefill 32K (Mat. Gather) | 1.328 | 0.793 | 86.088 | 79.904 | 746.624 | 9.095 | 180.549 | **1104.381** | 83.5% / 7.8% / 0.4% / 8.3% |
| TP=16 EP=16 Decode b=1 1K | 0.040 | 0.003 | 0.124 | 0.350 | 0.123 | 0.010 | 0.468 | **1.117** | 26.7% / 0.0% / 0.0% / 73.3% |
| TP=16 EP=16 Decode b=64 1K | 0.163 | 0.004 | 0.274 | 0.600 | 0.384 | 0.011 | 1.792 | **3.228** | 66.8% / 0.0% / 0.0% / 33.2% |
| TP=16 EP=16 Prefill 32K (SoL) | 1.099 | 0.793 | 86.088 | 41.722 | 15.599 | 6.345 | 63.149 | **214.795** | 37.7% / 25.2% / 0.4% / 36.7% |
| TP=16 EP=1 Prefill 32K (SoL) | 1.099 | 0.793 | 86.088 | 41.722 | 15.599 | 6.345 | 150.845 | **302.491** | 57.8% / 15.9% / 0.3% / 26.0% |

---

## 4. Detailed Per-Op Roofline Tables

### 4.1 Regime (1): TP=4 and EP=4 Decode (`b=1 ctx=1K`, `b=1 ctx=32K`, `b=64 ctx=1K`)

#### A. TP=4, EP=1 — Decode `batch=1, ctx=1024` (Floor = **1.035 ms**)
*(TP=4, EP=4 balanced floor is **1.033 ms** — virtually identical; straggler-chip expectation `E[max]=3.40` of 8 experts on 4 chips adds +0.141 ms -> **1.174 ms**. If MoE reads all 256 experts instead of 8 active, `MoE: FFi+FFg` jumps 0.122 -> 3.884 ms and `FFo` jumps 0.061 -> 1.942 ms, totaling **6.678 ms**.)*

| Block | Operator | Count | Padded GFLOP | HBM MB | Coll MB | Comp ms | HBM ms | ICI ms | Floor ms | Share | Bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Embed/Head | Embed: TP All-Reduce | 1 | 0.00 | 0.00 | 0.00 | 0.000 | 0.000 | 0.004 | **0.004** | 0.4% | ICI |
| PLE (L2) | PLE: N-gram Lookup + Conv1D (k=4) | 1 | 0.00 | 0.06 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| PLE (L2) | PLE: Fusion Projection | 1 | 0.01 | 8.40 | 0.00 | 0.000 | 0.003 | 0.000 | **0.003** | 0.3% | HBM |
| Hyper-Conn | HC: Low-Rank Mix Proj (8192->256->24) x2 | 40 | 0.34 | 337.88 | 0.00 | 0.001 | 0.122 | 0.000 | **0.122** | 11.8% | HBM |
| Hyper-Conn | HC: 4-Stream Pre-Collapse + Post-Mix + RMSNorm x2 | 40 | 0.01 | 5.24 | 0.00 | 0.001 | 0.002 | 0.000 | **0.002** | 0.2% | HBM |
| GDN (30L) | GDN: in_proj_qkvz | 30 | 0.38 | 377.79 | 0.00 | 0.001 | 0.137 | 0.000 | **0.137** | 13.2% | HBM |
| GDN (30L) | GDN: in_proj_ba | 30 | 0.00 | 2.09 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.1% | HBM |
| GDN (30L) | GDN: Causal Conv1D (k=4) | 30 | 0.00 | 1.47 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.1% | HBM |
| GDN (30L) | GDN: Recurrent Delta Rule (FP32 state r+w) | 30 | 0.03 | 31.64 | 0.00 | 0.002 | 0.011 | 0.000 | **0.011** | 1.1% | HBM |
| GDN (30L) | GDN: Gated RMSNorm (o * SiLU(z)) | 30 | 0.00 | 0.25 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| GDN (30L) | GDN: out_proj | 30 | 0.13 | 126.01 | 0.00 | 0.000 | 0.046 | 0.000 | **0.046** | 4.4% | HBM |
| GDN (30L) | GDN: TP All-Reduce (exit) | 30 | 0.00 | 0.00 | 0.12 | 0.000 | 0.000 | 0.121 | **0.121** | 11.7% | ICI |
| QSA (10L) | QSA: QKV + Sigmoid-Gate Proj | 10 | 0.10 | 104.95 | 0.00 | 0.000 | 0.038 | 0.000 | **0.038** | 3.7% | HBM |
| QSA (10L) | QSA: QK Norm + Partial RoPE (64/256) + KV Write | 10 | 0.00 | 0.06 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| QSA Indexer (10L) | QSA Indexer: Q + K (+ HeadW) Proj & Pool | 10 | 0.03 | 26.43 | 0.00 | 0.000 | 0.010 | 0.000 | **0.010** | 0.9% | HBM |
| QSA (10L) | QSA: Flash Attention QK | 10 | 0.02 | 5.26 | 0.00 | 0.000 | 0.002 | 0.000 | **0.002** | 0.2% | HBM |
| QSA (10L) | QSA: Flash Attention Softmax (fused) | 10 | 0.00 | 0.00 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | VPU |
| QSA (10L) | QSA: Flash Attention AV | 10 | 0.02 | 5.26 | 0.00 | 0.000 | 0.002 | 0.000 | **0.002** | 0.2% | HBM |
| QSA (10L) | QSA: Sigmoid Output Gate | 10 | 0.00 | 0.06 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| QSA (10L) | QSA: O Proj | 10 | 0.04 | 42.00 | 0.00 | 0.000 | 0.015 | 0.000 | **0.015** | 1.5% | HBM |
| QSA (10L) | QSA: TP All-Reduce (exit) | 10 | 0.00 | 0.00 | 0.04 | 0.000 | 0.000 | 0.040 | **0.040** | 3.9% | ICI |
| MoE (40L) | MoE: Router GEMM | 40 | 0.04 | 42.13 | 0.00 | 0.000 | 0.015 | 0.000 | **0.015** | 1.5% | HBM |
| MoE (40L) | MoE: Router Softmax + Top-8 | 40 | 0.00 | 0.04 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| MoE (40L) | MoE: Permute (local gather) | 40 | 0.00 | 1.47 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.1% | HBM |
| MoE (40L) | MoE: Routed FFi + FFg (Gate/Up) | 40 | 0.34 | 337.02 | 0.00 | 0.001 | 0.122 | 0.000 | **0.122** | 11.8% | HBM |
| MoE (40L) | MoE: Routed SwiGLU | 40 | 0.00 | 0.25 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| MoE (40L) | MoE: Routed FFo (Down) | 40 | 0.17 | 169.16 | 0.00 | 0.000 | 0.061 | 0.000 | **0.061** | 5.9% | HBM |
| MoE (40L) | MoE: Unpermute | 40 | 0.00 | 2.62 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.1% | HBM |
| MoE (40L) | MoE: Combine (weighted sum) | 40 | 0.00 | 1.47 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.1% | HBM |
| MoE (40L) | MoE: Shared FFi + FFg | 40 | 0.04 | 42.13 | 0.00 | 0.000 | 0.015 | 0.000 | **0.015** | 1.5% | HBM |
| MoE (40L) | MoE: Shared SwiGLU | 40 | 0.00 | 0.03 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| MoE (40L) | MoE: Shared FFo | 40 | 0.02 | 21.15 | 0.00 | 0.000 | 0.008 | 0.000 | **0.008** | 0.7% | HBM |
| MoE (40L) | MoE+Shared: TP All-Reduce (exit) | 40 | 0.00 | 0.00 | 0.16 | 0.000 | 0.000 | 0.161 | **0.161** | 15.6% | ICI |
| Embed/Head | Head: Final RMSNorm | 1 | 0.00 | 0.01 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| Embed/Head | Head: LM Head GEMM | 1 | 0.25 | 254.41 | 0.00 | 0.001 | 0.092 | 0.000 | **0.092** | 8.9% | HBM |
| Embed/Head | Head: Logits All-Gather | 1 | 0.00 | 0.00 | 0.50 | 0.000 | 0.000 | 0.004 | **0.004** | 0.4% | ICI |
| Embed/Head | Head: Greedy Argmax | 1 | 0.00 | 0.50 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| **TOTAL** | **All Ops** | — | **1.97** | **1,947.27** | **0.83** | — | — | **0.331** | **1.035** | **100.0%** | HBM 68.0% / MXU 0.0% / VPU 0.0% / ICI 32.0% |

#### B. TP=4, EP=1 — Decode `batch=1, ctx=32768` (Floor = **1.047 ms**, only **+0.012 ms** above 1K!)
Only three QSA ops change between `ctx=1K` (dense) and `ctx=32K` (sparse 512 pooled blocks = 2048 KV tokens):
- `QSA Indexer: Pooled-Key QK Scan` (10L): `0.04 GFLOP`, **`20.99 MB`** pooled K read (`8192 × 128 × 2B × 10L`) → **`0.008 ms` (HBM)**
- `QSA Indexer: Score Reduce + Top-512` (10L): **`0.02 MB`** int32 indices → **`<0.001 ms`**
- `QSA: Flash Attention QK` + `AV` (10L): `scan` doubles `1024 -> 2048` (`10.50 MB -> 20.99 MB` total K+V across 10L) → `0.002 + 0.002 = 0.004 ms` → **`0.004 + 0.004 = 0.008 ms` (+0.004 ms)**
- **Total 1K → 32K SoL delta = `+0.012 ms`** vs **`+4.30 ms` measured (`10.19 -> 14.49 ms`)**!

#### C. TP=4, EP=1 vs EP=4 — Decode `batch=64, ctx=1024` (EP=1 = **7.606 ms**; EP=4 = **7.470 ms**)
At `batch=64`, `E_hit(64) = 256 × (1 - (248/256)^64) = 222.45` distinct experts are hit (86.9% of all 256 experts). Routed MoE weight reads (`5.13 ms`) and FP32 GDN recurrent state r+w (`0.732 ms`, 2.03 GB across 30L) drive **91.6% HBM-bound** execution. Under `EP=4`, local MoE rows drop `512 -> 128`, cutting `Permute + Unpermute + Combine + intermediate acts` by **-0.136 ms**.

| Block | Operator | Count | Padded GFLOP | HBM MB | Coll MB | Comp ms | HBM ms | ICI ms | Floor ms | Share | Bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Embed/Head | Embed: Token Lookup (vocab-TP) | 1 | 0.00 | 0.52 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| Embed/Head | Embed: TP All-Reduce | 1 | 0.00 | 0.00 | 0.26 | 0.000 | 0.000 | 0.006 | **0.006** | 0.1% | ICI |
| PLE (L2) | PLE: N-gram Lookup + Conv1D (k=4) | 1 | 0.00 | 2.64 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.0% | HBM |
| PLE (L2) | PLE: Fusion Projection | 1 | 0.54 | 8.91 | 0.00 | 0.001 | 0.003 | 0.000 | **0.003** | 0.0% | HBM |
| Hyper-Conn | HC: Low-Rank Mix Proj (8192->256->24) x2 | 40 | 21.47 | 423.03 | 0.00 | 0.047 | 0.153 | 0.000 | **0.153** | 2.0% | HBM |
| Hyper-Conn | HC: 4-Stream Pre-Collapse + Post-Mix + RMSNorm x2 | 40 | 0.82 | 335.54 | 0.00 | 0.058 | 0.121 | 0.000 | **0.121** | 1.6% | HBM |
| GDN (30L) | GDN: in_proj_qkvz | 30 | 24.16 | 397.15 | 0.00 | 0.053 | 0.144 | 0.000 | **0.144** | 1.9% | HBM |
| GDN (30L) | GDN: in_proj_ba | 30 | 0.13 | 9.89 | 0.00 | 0.000 | 0.004 | 0.000 | **0.004** | 0.0% | HBM |
| GDN (30L) | GDN: Causal Conv1D (k=4) | 30 | 0.03 | 63.41 | 0.00 | 0.002 | 0.023 | 0.000 | **0.023** | 0.3% | HBM |
| GDN (30L) | GDN: Recurrent Delta Rule (FP32 state r+w) | 30 | 1.76 | 2,025.12 | 0.00 | 0.126 | 0.732 | 0.000 | **0.732** | 9.6% | HBM |
| GDN (30L) | GDN: Gated RMSNorm (o * SiLU(z)) | 30 | 0.02 | 11.86 | 0.00 | 0.001 | 0.004 | 0.000 | **0.004** | 0.1% | HBM |
| GDN (30L) | GDN: out_proj | 30 | 8.05 | 137.63 | 0.00 | 0.018 | 0.050 | 0.000 | **0.050** | 0.7% | HBM |
| GDN (30L) | GDN: TP All-Reduce (exit) | 30 | 0.00 | 0.00 | 7.86 | 0.000 | 0.000 | 0.186 | **0.186** | 2.4% | ICI |
| QSA (10L) | QSA: QKV + Sigmoid-Gate Proj | 10 | 6.71 | 110.76 | 0.00 | 0.015 | 0.040 | 0.000 | **0.040** | 0.5% | HBM |
| QSA (10L) | QSA: QK Norm + Partial RoPE (64/256) + KV Write | 10 | 0.01 | 3.93 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.0% | HBM |
| QSA Indexer (10L) | QSA Indexer: Q + K (+ HeadW) Proj & Pool | 10 | 1.69 | 29.82 | 0.00 | 0.004 | 0.011 | 0.000 | **0.011** | 0.1% | HBM |
| QSA (10L) | QSA: Flash Attention QK | 10 | 1.34 | 336.86 | 0.00 | 0.003 | 0.122 | 0.000 | **0.122** | 1.6% | HBM |
| QSA (10L) | QSA: Flash Attention Softmax (fused) | 10 | 0.01 | 0.00 | 0.00 | 0.001 | 0.000 | 0.000 | **0.001** | 0.0% | VPU |
| QSA (10L) | QSA: Flash Attention AV | 10 | 1.34 | 336.86 | 0.00 | 0.003 | 0.122 | 0.000 | **0.122** | 1.6% | HBM |
| QSA (10L) | QSA: Sigmoid Output Gate | 10 | 0.00 | 3.93 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.0% | HBM |
| QSA (10L) | QSA: O Proj | 10 | 2.68 | 45.88 | 0.00 | 0.006 | 0.017 | 0.000 | **0.017** | 0.2% | HBM |
| QSA (10L) | QSA: TP All-Reduce (exit) | 10 | 0.00 | 0.00 | 2.62 | 0.000 | 0.000 | 0.062 | **0.062** | 0.8% | ICI |
| MoE (40L) | MoE: Router GEMM | 40 | 2.68 | 53.74 | 0.00 | 0.006 | 0.019 | 0.000 | **0.019** | 0.3% | HBM |
| MoE (40L) | MoE: Router Softmax + Top-8 | 40 | 0.01 | 2.79 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.0% | HBM |
| MoE (40L) | MoE: Permute (local gather) | 40 | 0.00 | 94.37 | 0.00 | 0.000 | 0.034 | 0.000 | **0.034** | 0.4% | HBM |
| MoE (40L) | MoE: Routed FFi + FFg (Gate/Up) | 40 | 21.47 | 9,424.29 | 0.00 | 0.047 | 3.408 | 0.000 | **3.408** | 44.8% | HBM |
| MoE (40L) | MoE: Routed SwiGLU | 40 | 0.02 | 15.73 | 0.00 | 0.001 | 0.006 | 0.000 | **0.006** | 0.1% | HBM |
| MoE (40L) | MoE: Routed FFo (Down) | 40 | 10.74 | 4,754.09 | 0.00 | 0.023 | 1.719 | 0.000 | **1.719** | 22.6% | HBM |
| MoE (40L) | MoE: Unpermute | 40 | 0.00 | 167.77 | 0.00 | 0.000 | 0.061 | 0.000 | **0.061** | 0.8% | HBM |
| MoE (40L) | MoE: Combine (weighted sum) | 40 | 0.08 | 94.37 | 0.00 | 0.006 | 0.034 | 0.000 | **0.034** | 0.4% | HBM |
| MoE (40L) | MoE: Shared FFi + FFg | 40 | 2.68 | 53.74 | 0.00 | 0.006 | 0.019 | 0.000 | **0.019** | 0.3% | HBM |
| MoE (40L) | MoE: Shared SwiGLU | 40 | 0.00 | 1.97 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.0% | HBM |
| MoE (40L) | MoE: Shared FFo | 40 | 1.34 | 32.11 | 0.00 | 0.003 | 0.012 | 0.000 | **0.012** | 0.2% | HBM |
| MoE (40L) | MoE+Shared: TP All-Reduce (exit) | 40 | 0.00 | 0.00 | 10.49 | 0.000 | 0.000 | 0.247 | **0.247** | 3.3% | ICI |
| Embed/Head | Head: Final RMSNorm | 1 | 0.00 | 0.53 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| Embed/Head | Head: LM Head GEMM | 1 | 16.27 | 262.49 | 0.00 | 0.035 | 0.095 | 0.000 | **0.095** | 1.2% | HBM |
| Embed/Head | Head: Logits All-Gather | 1 | 0.00 | 0.00 | 31.78 | 0.000 | 0.000 | 0.134 | **0.134** | 1.8% | ICI |
| Embed/Head | Head: Greedy Argmax | 1 | 0.02 | 31.78 | 0.00 | 0.001 | 0.011 | 0.000 | **0.011** | 0.2% | HBM |
| **TOTAL** | **All Ops** | — | **126.08** | **19,273.50** | **53.02** | — | — | **0.635** | **7.606** | **100.0%** | HBM 91.6% / MXU 0.0% / VPU 0.0% / ICI 8.4% |

---

### 4.2 Regime (2): TP=4 Prefill (`isl=1024` Dense QSA & `isl=32768` Chunked 4×8192 Sparse QSA)

#### A. TP=4, EP=1 — Prefill `isl=1024` (Single Chunk, Dense QSA; Floor = **17.215 ms**; EP=4 = **15.030 ms**)

| Block | Operator | Count | Padded GFLOP | HBM MB | Coll MB | Comp ms | HBM ms | ICI ms | Floor ms | Share | Bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Embed/Head | Embed: Token Lookup (vocab-TP) | 1 | 0.00 | 8.39 | 0.00 | 0.000 | 0.003 | 0.000 | **0.003** | 0.0% | HBM |
| Embed/Head | Embed: TP All-Reduce | 1 | 0.00 | 0.00 | 4.19 | 0.000 | 0.000 | 0.039 | **0.039** | 0.2% | ICI |
| PLE (L2) | PLE: N-gram Lookup + Conv1D (k=4) | 1 | 0.02 | 16.81 | 0.00 | 0.001 | 0.006 | 0.000 | **0.006** | 0.0% | HBM |
| PLE (L2) | PLE: Fusion Projection | 1 | 8.59 | 16.78 | 0.00 | 0.019 | 0.006 | 0.000 | **0.019** | 0.1% | MXU |
| Hyper-Conn | HC: Low-Rank Mix Proj (8192->256->24) x2 | 40 | 343.60 | 1,720.65 | 0.00 | 0.749 | 0.622 | 0.000 | **0.749** | 4.3% | MXU |
| Hyper-Conn | HC: 4-Stream Pre-Collapse + Post-Mix + RMSNorm x2 | 40 | 13.09 | 5,368.71 | 0.00 | 0.935 | 1.942 | 0.000 | **1.942** | 11.3% | HBM |
| GDN (30L) | GDN: in_proj_qkvz | 30 | 386.55 | 692.06 | 0.00 | 0.842 | 0.250 | 0.000 | **0.842** | 4.9% | MXU |
| GDN (30L) | GDN: in_proj_ba | 30 | 2.01 | 128.78 | 0.00 | 0.004 | 0.047 | 0.000 | **0.047** | 0.3% | HBM |
| GDN (30L) | GDN: Causal Conv1D (k=4) | 30 | 0.50 | 252.52 | 0.00 | 0.036 | 0.091 | 0.000 | **0.091** | 0.5% | HBM |
| GDN (30L) | GDN: Chunked Delta Rule (C=64) | 30 | 48.32 | 205.46 | 0.00 | 0.105 | 0.074 | 0.000 | **0.105** | 0.6% | MXU |
| GDN (30L) | GDN: Gated RMSNorm (o * SiLU(z)) | 30 | 0.25 | 188.81 | 0.00 | 0.018 | 0.068 | 0.000 | **0.068** | 0.4% | HBM |
| GDN (30L) | GDN: out_proj | 30 | 128.85 | 314.57 | 0.00 | 0.281 | 0.114 | 0.000 | **0.281** | 1.6% | MXU |
| GDN (30L) | GDN: TP All-Reduce (exit) | 30 | 0.00 | 0.00 | 125.83 | 0.000 | 0.000 | 1.169 | **1.169** | 6.8% | ICI |
| QSA (10L) | QSA: QKV + Sigmoid-Gate Proj | 10 | 107.37 | 199.23 | 0.00 | 0.234 | 0.072 | 0.000 | **0.234** | 1.4% | MXU |
| QSA (10L) | QSA: QK Norm + Partial RoPE (64/256) + KV Write | 10 | 0.10 | 62.91 | 0.00 | 0.007 | 0.023 | 0.000 | **0.023** | 0.1% | HBM |
| QSA Indexer (10L) | QSA Indexer: Q + K (+ HeadW) Proj & Pool | 10 | 27.01 | 81.51 | 0.00 | 0.059 | 0.029 | 0.000 | **0.059** | 0.3% | MXU |
| QSA (10L) | QSA: Flash Attention QK | 10 | 10.74 | 26.21 | 0.00 | 0.023 | 0.009 | 0.000 | **0.023** | 0.1% | MXU |
| QSA (10L) | QSA: Flash Attention Softmax (fused) | 10 | 0.06 | 0.00 | 0.00 | 0.004 | 0.000 | 0.000 | **0.004** | 0.0% | VPU |
| QSA (10L) | QSA: Flash Attention AV | 10 | 10.74 | 26.21 | 0.00 | 0.023 | 0.009 | 0.000 | **0.023** | 0.1% | MXU |
| QSA (10L) | QSA: Sigmoid Output Gate | 10 | 0.05 | 62.91 | 0.00 | 0.004 | 0.023 | 0.000 | **0.023** | 0.1% | HBM |
| QSA (10L) | QSA: O Proj | 10 | 42.95 | 104.86 | 0.00 | 0.094 | 0.038 | 0.000 | **0.094** | 0.5% | MXU |
| QSA (10L) | QSA: TP All-Reduce (exit) | 10 | 0.00 | 0.00 | 41.94 | 0.000 | 0.000 | 0.390 | **0.390** | 2.3% | ICI |
| MoE (40L) | MoE: Router GEMM | 40 | 42.95 | 230.69 | 0.00 | 0.094 | 0.083 | 0.000 | **0.094** | 0.5% | MXU |
| MoE (40L) | MoE: Router Softmax + Top-8 | 40 | 0.08 | 44.56 | 0.00 | 0.006 | 0.016 | 0.000 | **0.016** | 0.1% | HBM |
| MoE (40L) | MoE: Permute (local gather) | 40 | 0.00 | 1,509.95 | 0.00 | 0.000 | 0.546 | 0.000 | **0.546** | 3.2% | HBM |
| MoE (40L) | MoE: Routed FFi + FFg (Gate/Up) | 40 | 343.60 | 12,247.37 | 0.00 | 0.749 | 4.429 | 0.000 | **4.429** | 25.7% | HBM |
| MoE (40L) | MoE: Routed SwiGLU | 40 | 0.25 | 251.66 | 0.00 | 0.018 | 0.091 | 0.000 | **0.091** | 0.5% | HBM |
| MoE (40L) | MoE: Routed FFo (Down) | 40 | 171.80 | 6,794.77 | 0.00 | 0.374 | 2.457 | 0.000 | **2.457** | 14.3% | HBM |
| MoE (40L) | MoE: Unpermute | 40 | 0.00 | 2,684.35 | 0.00 | 0.000 | 0.971 | 0.000 | **0.971** | 5.6% | HBM |
| MoE (40L) | MoE: Combine (weighted sum) | 40 | 1.34 | 1,509.95 | 0.00 | 0.096 | 0.546 | 0.000 | **0.546** | 3.2% | HBM |
| MoE (40L) | MoE: Shared FFi + FFg | 40 | 42.95 | 230.69 | 0.00 | 0.094 | 0.083 | 0.000 | **0.094** | 0.5% | MXU |
| MoE (40L) | MoE: Shared SwiGLU | 40 | 0.03 | 31.46 | 0.00 | 0.002 | 0.011 | 0.000 | **0.011** | 0.1% | HBM |
| MoE (40L) | MoE: Shared FFo | 40 | 21.47 | 199.23 | 0.00 | 0.047 | 0.072 | 0.000 | **0.072** | 0.4% | HBM |
| MoE (40L) | MoE+Shared: TP All-Reduce (exit) | 40 | 0.00 | 0.00 | 167.77 | 0.000 | 0.000 | 1.558 | **1.558** | 9.1% | ICI |
| Embed/Head | Head: Final RMSNorm | 1 | 0.00 | 0.01 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| Embed/Head | Head: LM Head GEMM | 1 | 0.25 | 254.41 | 0.00 | 0.001 | 0.092 | 0.000 | **0.092** | 0.5% | HBM |
| Embed/Head | Head: Greedy Argmax | 1 | 0.00 | 0.50 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| **TOTAL** | **All Ops** | — | **1,755.53** | **35,466.97** | **340.24** | — | — | **3.159** | **17.215** | **100.0%** | HBM 66.4% / MXU 15.2% / VPU 0.0% / ICI 18.4% |

#### B. TP=4, EP=1 — Prefill `isl=32768` (4 Chunks × 8,192 Tokens, Sparse QSA SoL; Floor = **384.647 ms**)
*(Per-chunk times: Chunk 0 = `95.31 ms`, Chunk 1 = `95.97 ms`, Chunk 2 = `96.41 ms`, Chunk 3 = `96.95 ms`. Switching to **TP=4, EP=4** cuts `MoE: Permute/Unpermute/Combine` 4× (`66.0 -> 17.7 ms`) and `MoE: FFi+FFg/FFo` activation traffic (`57.3 -> 38.3 ms`), dropping the floor to **317.343 ms** (-67.3 ms). Adding **HCSP** shards 4-stream HC across TP=4 (`86.1 -> 21.5 ms`), dropping the floor to **252.777 ms**!)*

| Block | Operator | Count | Padded GFLOP | HBM MB | Coll MB | Comp ms | HBM ms | ICI ms | Floor ms | Share | Bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Embed/Head | Embed: Token Lookup (vocab-TP) | 1 | 0.00 | 268.44 | 0.00 | 0.000 | 0.097 | 0.000 | **0.097** | 0.0% | HBM |
| Embed/Head | Embed: TP All-Reduce | 1 | 0.00 | 0.00 | 134.22 | 0.000 | 0.000 | 1.134 | **1.134** | 0.3% | ICI |
| PLE (L2) | PLE: N-gram Lookup + Conv1D (k=4) | 1 | 0.54 | 536.99 | 0.00 | 0.038 | 0.194 | 0.000 | **0.194** | 0.1% | HBM |
| PLE (L2) | PLE: Fusion Projection | 1 | 274.88 | 301.99 | 0.00 | 0.599 | 0.109 | 0.000 | **0.599** | 0.2% | MXU |
| Hyper-Conn | HC: Low-Rank Mix Proj (8192->256->24) x2 | 40 | 10,995.12 | 45,637.96 | 0.00 | 23.955 | 16.506 | 0.000 | **23.955** | 6.2% | MXU |
| Hyper-Conn | HC: 4-Stream Pre-Collapse + Post-Mix + RMSNorm x2 | 40 | 418.76 | 171,798.69 | 0.00 | 29.911 | 62.133 | 0.000 | **62.133** | 16.2% | HBM |
| GDN (30L) | GDN: in_proj_qkvz | 30 | 12,369.51 | 11,576.28 | 0.00 | 26.949 | 4.187 | 0.000 | **26.949** | 7.0% | MXU |
| GDN (30L) | GDN: in_proj_ba | 30 | 64.42 | 4,065.85 | 0.00 | 0.140 | 1.470 | 0.000 | **1.470** | 0.4% | HBM |
| GDN (30L) | GDN: Causal Conv1D (k=4) | 30 | 16.11 | 8,057.61 | 0.00 | 1.150 | 2.914 | 0.000 | **2.914** | 0.8% | HBM |
| GDN (30L) | GDN: Chunked Delta Rule (C=64) | 30 | 1,546.19 | 6,181.36 | 0.00 | 3.369 | 2.236 | 0.000 | **3.369** | 0.9% | MXU |
| GDN (30L) | GDN: Gated RMSNorm (o * SiLU(z)) | 30 | 8.05 | 6,040.04 | 0.00 | 0.575 | 2.184 | 0.000 | **2.184** | 0.6% | HBM |
| GDN (30L) | GDN: out_proj | 30 | 4,123.17 | 6,543.11 | 0.00 | 8.983 | 2.366 | 0.000 | **8.983** | 2.3% | MXU |
| GDN (30L) | GDN: TP All-Reduce (exit) | 30 | 0.00 | 0.00 | 4,026.53 | 0.000 | 0.000 | 34.034 | **34.034** | 8.8% | ICI |
| QSA (10L) | QSA: QKV + Sigmoid-Gate Proj | 10 | 3,435.97 | 3,439.33 | 0.00 | 7.486 | 1.244 | 0.000 | **7.486** | 1.9% | MXU |
| QSA (10L) | QSA: QK Norm + Partial RoPE (64/256) + KV Write | 10 | 3.15 | 2,013.27 | 0.00 | 0.225 | 0.728 | 0.000 | **0.728** | 0.2% | HBM |
| QSA Indexer (10L) | QSA Indexer: Q + K (+ HeadW) Proj & Pool | 10 | 864.36 | 1,869.74 | 0.00 | 1.883 | 0.676 | 0.000 | **1.883** | 0.5% | MXU |
| QSA Indexer (10L) | QSA Indexer: Pooled-Key QK Scan | 10 | 1,717.99 | 387.97 | 0.00 | 3.743 | 0.140 | 0.000 | **3.743** | 1.0% | MXU |
| QSA Indexer (10L) | QSA Indexer: Score Reduce + Top-512 (Fused SoL) | 10 | 10.07 | 673.71 | 0.00 | 0.719 | 0.244 | 0.000 | **0.719** | 0.2% | VPU |
| QSA (10L) | QSA: Flash Attention QK | 10 | 1,331.44 | 1,090.52 | 0.00 | 2.901 | 0.394 | 0.000 | **2.901** | 0.8% | MXU |
| QSA (10L) | QSA: Flash Attention Softmax (fused) | 10 | 7.80 | 0.00 | 0.00 | 0.557 | 0.000 | 0.000 | **0.557** | 0.1% | VPU |
| QSA (10L) | QSA: Flash Attention AV | 10 | 1,331.44 | 1,090.52 | 0.00 | 2.901 | 0.394 | 0.000 | **2.901** | 0.8% | MXU |
| QSA (10L) | QSA: Sigmoid Output Gate | 10 | 1.68 | 2,013.27 | 0.00 | 0.120 | 0.728 | 0.000 | **0.728** | 0.2% | HBM |
| QSA (10L) | QSA: O Proj | 10 | 1,374.39 | 2,181.04 | 0.00 | 2.994 | 0.789 | 0.000 | **2.994** | 0.8% | MXU |
| QSA (10L) | QSA: TP All-Reduce (exit) | 10 | 0.00 | 0.00 | 1,342.18 | 0.000 | 0.000 | 11.345 | **11.345** | 2.9% | ICI |
| MoE (40L) | MoE: Router GEMM | 40 | 1,374.39 | 6,207.57 | 0.00 | 2.994 | 2.245 | 0.000 | **2.994** | 0.8% | MXU |
| MoE (40L) | MoE: Router Softmax + Top-8 | 40 | 2.68 | 1,426.06 | 0.00 | 0.192 | 0.516 | 0.000 | **0.516** | 0.1% | HBM |
| MoE (40L) | MoE: Permute (local gather) | 40 | 0.00 | 48,318.38 | 0.00 | 0.000 | 17.475 | 0.000 | **17.475** | 4.5% | HBM |
| MoE (40L) | MoE: Routed FFi + FFg (Gate/Up) | 40 | 10,995.12 | 91,268.06 | 0.00 | 23.955 | 33.008 | 0.000 | **33.008** | 8.6% | HBM |
| MoE (40L) | MoE: Routed SwiGLU | 40 | 8.05 | 8,053.06 | 0.00 | 0.575 | 2.913 | 0.000 | **2.913** | 0.8% | HBM |
| MoE (40L) | MoE: Routed FFo (Down) | 40 | 5,497.56 | 67,108.86 | 0.00 | 11.977 | 24.271 | 0.000 | **24.271** | 6.3% | HBM |
| MoE (40L) | MoE: Unpermute | 40 | 0.00 | 85,899.35 | 0.00 | 0.000 | 31.067 | 0.000 | **31.067** | 8.1% | HBM |
| MoE (40L) | MoE: Combine (weighted sum) | 40 | 42.95 | 48,318.38 | 0.00 | 3.068 | 17.475 | 0.000 | **17.475** | 4.5% | HBM |
| MoE (40L) | MoE: Shared FFi + FFg | 40 | 1,374.39 | 6,207.57 | 0.00 | 2.994 | 2.245 | 0.000 | **2.994** | 0.8% | MXU |
| MoE (40L) | MoE: Shared SwiGLU | 40 | 1.01 | 1,006.63 | 0.00 | 0.072 | 0.364 | 0.000 | **0.364** | 0.1% | HBM |
| MoE (40L) | MoE: Shared FFo | 40 | 687.19 | 5,788.14 | 0.00 | 1.497 | 2.093 | 0.000 | **2.093** | 0.5% | HBM |
| MoE (40L) | MoE+Shared: TP All-Reduce (exit) | 40 | 0.00 | 0.00 | 5,368.71 | 0.000 | 0.000 | 45.379 | **45.379** | 11.8% | ICI |
| Embed/Head | Head: Final RMSNorm | 1 | 0.00 | 0.01 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| Embed/Head | Head: LM Head GEMM | 1 | 0.25 | 254.41 | 0.00 | 0.001 | 0.092 | 0.000 | **0.092** | 0.0% | HBM |
| Embed/Head | Head: Greedy Argmax | 1 | 0.00 | 0.50 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| **TOTAL** | **All Ops** | — | **59,878.62** | **645,624.67** | **10,872.13** | — | — | **91.897** | **384.647** | **100.0%** | HBM 51.9% / MXU 23.9% / VPU 0.3% / ICI 23.9% |

---

### 4.3 QSA Pooled-Key Indexer Scan & Sparse KV Gather+Attention Deep-Dive (`isl=32768`, TP=4, 10 QSA Layers)

**This is the smoking gun behind our measured 10,202 ms 32K TTFT and XProf 21,295 ms device self-time (`12,456 ms` in `gather_offload_async_done`).**

#### Per-Chunk QSA Geometry (`mnbt = 8192`, `indexer_compress_ratio = 4`, `budget = 2048 = 512 blocks`)

| Chunk | Query Range | Context `S_max` | Pooled Blocks `N_blk = S_max/4` | Eff. `scan` / Query | Unique KV Cache Read (10L, `H_kv=1`) | Materialized `[T, scan, 1, 256]` K+V r+w (10L, NON-SoL) |
| :---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `0 .. 8191` | 8,192 | 2,048 | 1,792 *(2K dense + 6K sparse)* | 83.9 MB | 300.6 GB |
| 1 | `8192 .. 16383` | 16,384 | 4,096 | 2,048 | 167.8 MB | 343.6 GB |
| 2 | `16384 .. 24575` | 24,576 | 6,144 | 2,048 | 251.7 MB | 343.6 GB |
| 3 | `24576 .. 32767` | 32,768 | 8,192 | 2,048 | 335.5 MB | 343.6 GB |
| **Sum** | **32,768 toks** | — | **20,480** | — | **838.9 MB (0.84 GB)** | **1,331.4 GB (1.33 TB — 1,587× amplification!)** |

#### QSA + Indexer Roofline Floor vs Materialized Gather vs Measured XProf (10 Layers, 32K Prefill, TP=4)

| Implementation Tier | QSA Indexer (10L) | QSA Sparse KV Gather | QSA QK + Softmax + AV (10L) | QSA Proj + Gate + AR (10L) | **Total QSA + Indexer (10L)** | **Whole-Model 32K Prefill** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Ideal Paged/Block-Sparse FlashAttn + Tiled Indexer (SoL)** | **6.35 ms** *(Proj 1.88, QK 3.74, TopK 0.72)* | **0.00 ms** *(unique KV read = 0.84 GB inside Flash kernel)* | **6.36 ms** *(MXU: 2.90+2.90 + VPU 0.56)* | **23.28 ms** | **35.98 ms** | **384.6 ms** *(EP=4+HCSP: 252.8)* |
| **2. Unfused Spilled Indexer (`[T,N_blk]` spill to HBM) + Paged FlashAttn** | **9.10 ms** *(spills 6.71 GB scores -> VPU sort 3.47 ms)* | **0.00 ms** | 6.36 ms | 23.28 ms | **38.74 ms** | **387.4 ms** |
| **3. Materialized Per-Query KV Gather (`[T,2048,1,256]` @ 100% HBM BW)** | 9.10 ms | **481.5 ms** *(1,331.4 GB r+w @ 2,765 GB/s)* | **241.8 ms** *(reads 665.7 GB materialized K+V)* | 23.28 ms | **755.7 ms** *(20.9× over SoL!)* | **1104.4 ms** |
| **4. Measured `vllm-torchtpu` Iter 1A/1B (XProf 2-TC self / wall)** | XProf `sort`: `919.7 ms` self (**~460 ms** wall; **133×** VPU floor) | XProf `gather_offload_async_done`: `12,456 ms` self (**~6,228 ms** wall; **214 GB/s = 7.7% HBM BW!**) | + `data formatting` `2,952 ms` self (**~1,476 ms** wall) | `all-reduce`: `225.8 ms` self (**~113 ms** wall vs **91.9 ms** ICI floor!) | **~8,200+ ms wall** *(~80% of TTFT!)* | **10,202 ms TTFT** *(XProf self: 21,295 ms ≈ 10,648 ms wall)* |

**Key diagnostic insight:** Notice that XProf's measured `all-reduce` self-time (`225.8 ms` across 2 TensorCores ≈ **`112.9 ms` wall time**) agrees within **1.23×** of our `collective.py` ICI All-Reduce floor (**`91.9 ms`**), validating both our v5p Megacore model and the 2-TensorCore self-time conversion (`wall ≈ self / 2`). Meanwhile, **materializing per-query gathered KV tensors amplifies HBM traffic 1,587×** (`0.84 GB -> 1,331.4 GB`), and offloading that uncoalesced gather to SparseCore (`gather_offload_async_done`) achieves only **~7.7% of HBM bandwidth (~214 GB/s)**, inflating a **6.35 ms** sparse attention core into **6,228 ms** of wall time (**980×** above ideal sparse FlashAttention!). Replacing materialized gather with a **block-tiled Pallas/Mosaic paged-sparse FlashAttention kernel** (iterating over unique selected 4-token blocks in VMEM) plus a **query-tiled top-512 indexer kernel** unlocks **>96% of the 32K TTFT gap**.

---

### 4.4 Regime (3): TP=16 (`2x2x4`, 16 Chips, 4 Hosts) — EP=16 vs EP=1

- **Why `TP=16` is SLOWER than `TP=4` at `batch=1` decode (`1.117` vs `1.035 ms`):** `2x2x4` is a sub-cube 3D mesh (no wraparound) with diameter `1+1+3 = 5` hops (`10 µs`/All-Reduce vs `4 µs` on `2x2x1`). Across 80 layer ARs + Embed AR + Logits AG, ICI latency jumps `0.331 -> 0.819 ms` (**73.3% of step**), outweighing the `-0.405 ms` HBM weight reduction. Under `EP=16`, straggler load (`E[max] = 2.06` experts on the busiest of 16 chips vs mean `0.50`) raises `b=1` decode to **1.260 ms**.
- **Why `TP=16, EP=16` shines at `batch=64` decode (`3.228 ms`, 2.31× faster than TP=4 EP=4):** At `b=64`, 86.9% of all 256 experts are read; dividing 64.4 GB of BF16 expert weights across 16 chips drops MoE HBM reads 4× (`5.08 -> 1.27 ms`), easily overcoming the `+0.44 ms` extra ICI latency.
- **Why `EP=16` is MANDATORY at `TP=16` 32K prefill (`214.795` vs `302.491 ms`):** Without EP, `F_e_loc = 512 / 16 = 32` incurs **4× MXU contraction padding (`32 -> 128`)** on `MoE: Routed FFo` (**5,497.6 GFLOP charged for 1,374.4 GFLOP of useful work — 75% pure zeros!**) and leaves all 16 chips permuting/unpermuting `8T` rows (**66.0 ms**). `EP=16` eliminates the 4× padding (`F_e_loc = 512`) and cuts MoE permute/combine **16×** (`66.0 -> 6.8 ms`). Furthermore, the 3rd Z-axis on `2x2x4` provides **3 active ICI axes (`270 GB/s` egress vs `180 GB/s` on `2x2x1`)**, so bandwidth-bound 32K prefill ICI time actually **drops** from `91.9 ms` (`TP=4`) to **`78.7 ms` (`TP=16`)**! With **HCSP** on `TP=16, EP=16`, 4-stream HC drops `86.1 -> 5.4 ms`, giving a **`134.1 ms`** 32K prefill floor!

#### A. TP=16, EP=16 — Decode `batch=64, ctx=1024` (Floor = **3.228 ms**)

| Block | Operator | Count | Padded GFLOP | HBM MB | Coll MB | Comp ms | HBM ms | ICI ms | Floor ms | Share | Bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Embed/Head | Embed: Token Lookup (vocab-TP) | 1 | 0.00 | 0.52 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| Embed/Head | Embed: TP All-Reduce | 1 | 0.00 | 0.00 | 0.26 | 0.000 | 0.000 | 0.012 | **0.012** | 0.4% | ICI |
| PLE (L2) | PLE: N-gram Lookup + Conv1D (k=4) | 1 | 0.00 | 2.64 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.0% | HBM |
| PLE (L2) | PLE: Fusion Projection | 1 | 0.54 | 8.91 | 0.00 | 0.001 | 0.003 | 0.000 | **0.003** | 0.1% | HBM |
| Hyper-Conn | HC: Low-Rank Mix Proj (8192->256->24) x2 | 40 | 21.47 | 423.03 | 0.00 | 0.047 | 0.153 | 0.000 | **0.153** | 4.7% | HBM |
| Hyper-Conn | HC: 4-Stream Pre-Collapse + Post-Mix + RMSNorm x2 | 40 | 0.82 | 335.54 | 0.00 | 0.058 | 0.121 | 0.000 | **0.121** | 3.8% | HBM |
| GDN (30L) | GDN: in_proj_qkvz | 30 | 6.04 | 105.19 | 0.00 | 0.013 | 0.038 | 0.000 | **0.038** | 1.2% | HBM |
| GDN (30L) | GDN: in_proj_ba | 30 | 0.03 | 8.37 | 0.00 | 0.000 | 0.003 | 0.000 | **0.003** | 0.1% | HBM |
| GDN (30L) | GDN: Causal Conv1D (k=4) | 30 | 0.01 | 15.85 | 0.00 | 0.001 | 0.006 | 0.000 | **0.006** | 0.2% | HBM |
| GDN (30L) | GDN: Recurrent Delta Rule (FP32 state r+w) | 30 | 0.44 | 506.28 | 0.00 | 0.031 | 0.183 | 0.000 | **0.183** | 5.7% | HBM |
| GDN (30L) | GDN: Gated RMSNorm (o * SiLU(z)) | 30 | 0.00 | 2.96 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.0% | HBM |
| GDN (30L) | GDN: out_proj | 30 | 2.01 | 40.30 | 0.00 | 0.004 | 0.015 | 0.000 | **0.015** | 0.5% | HBM |
| GDN (30L) | GDN: TP All-Reduce (exit) | 30 | 0.00 | 0.00 | 7.86 | 0.000 | 0.000 | 0.355 | **0.355** | 11.0% | ICI |
| QSA (10L) | QSA: QKV + Sigmoid-Gate Proj | 10 | 2.68 | 45.88 | 0.00 | 0.006 | 0.017 | 0.000 | **0.017** | 0.5% | HBM |
| QSA (10L) | QSA: QK Norm + Partial RoPE (64/256) + KV Write | 10 | 0.00 | 1.97 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.0% | HBM |
| QSA Indexer (10L) | QSA Indexer: Q + K (+ HeadW) Proj & Pool | 10 | 1.69 | 29.82 | 0.00 | 0.004 | 0.011 | 0.000 | **0.011** | 0.3% | HBM |
| QSA (10L) | QSA: Flash Attention QK | 10 | 0.34 | 335.87 | 0.00 | 0.001 | 0.121 | 0.000 | **0.121** | 3.8% | HBM |
| QSA (10L) | QSA: Flash Attention Softmax (fused) | 10 | 0.00 | 0.00 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | VPU |
| QSA (10L) | QSA: Flash Attention AV | 10 | 0.34 | 335.87 | 0.00 | 0.001 | 0.121 | 0.000 | **0.121** | 3.8% | HBM |
| QSA (10L) | QSA: Sigmoid Output Gate | 10 | 0.00 | 0.98 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| QSA (10L) | QSA: O Proj | 10 | 0.67 | 13.43 | 0.00 | 0.001 | 0.005 | 0.000 | **0.005** | 0.2% | HBM |
| QSA (10L) | QSA: TP All-Reduce (exit) | 10 | 0.00 | 0.00 | 2.62 | 0.000 | 0.000 | 0.118 | **0.118** | 3.7% | ICI |
| MoE (40L) | MoE: Router GEMM | 40 | 2.68 | 53.74 | 0.00 | 0.006 | 0.019 | 0.000 | **0.019** | 0.6% | HBM |
| MoE (40L) | MoE: Router Softmax + Top-8 | 40 | 0.01 | 2.79 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.0% | HBM |
| MoE (40L) | MoE: Permute (local gather) | 40 | 0.00 | 10.49 | 0.00 | 0.000 | 0.004 | 0.000 | **0.004** | 0.1% | HBM |
| MoE (40L) | MoE: Routed FFi + FFg (Gate/Up) | 40 | 5.37 | 2,340.34 | 0.00 | 0.012 | 0.846 | 0.000 | **0.846** | 26.2% | HBM |
| MoE (40L) | MoE: Routed SwiGLU | 40 | 0.00 | 3.93 | 0.00 | 0.000 | 0.001 | 0.000 | **0.001** | 0.0% | HBM |
| MoE (40L) | MoE: Routed FFo (Down) | 40 | 2.68 | 1,172.79 | 0.00 | 0.006 | 0.424 | 0.000 | **0.424** | 13.1% | HBM |
| MoE (40L) | MoE: Unpermute | 40 | 0.00 | 10.49 | 0.00 | 0.000 | 0.004 | 0.000 | **0.004** | 0.1% | HBM |
| MoE (40L) | MoE: Combine (weighted sum) | 40 | 0.01 | 15.73 | 0.00 | 0.000 | 0.006 | 0.000 | **0.006** | 0.2% | HBM |
| MoE (40L) | MoE: Shared FFi + FFg | 40 | 0.67 | 21.30 | 0.00 | 0.001 | 0.008 | 0.000 | **0.008** | 0.2% | HBM |
| MoE (40L) | MoE: Shared SwiGLU | 40 | 0.00 | 0.49 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| MoE (40L) | MoE: Shared FFo | 40 | 1.34 | 15.89 | 0.00 | 0.003 | 0.006 | 0.000 | **0.006** | 0.2% | HBM |
| MoE (40L) | MoE+Shared: TP All-Reduce (exit) [reduces EP+Shared partials] | 40 | 0.00 | 0.00 | 10.49 | 0.000 | 0.000 | 0.473 | **0.473** | 14.6% | ICI |
| Embed/Head | Head: Final RMSNorm | 1 | 0.00 | 0.53 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| Embed/Head | Head: LM Head GEMM | 1 | 4.07 | 65.82 | 0.00 | 0.009 | 0.024 | 0.000 | **0.024** | 0.7% | HBM |
| Embed/Head | Head: Logits All-Gather | 1 | 0.00 | 0.00 | 31.78 | 0.000 | 0.000 | 0.115 | **0.115** | 3.6% | ICI |
| Embed/Head | Head: Greedy Argmax | 1 | 0.02 | 31.78 | 0.00 | 0.001 | 0.011 | 0.000 | **0.011** | 0.4% | HBM |
| **TOTAL** | **All Ops** | — | **53.94** | **5,959.55** | **53.02** | — | — | **1.073** | **3.228** | **100.0%** | HBM 66.8% / MXU 0.0% / VPU 0.0% / ICI 33.2% |

#### B. TP=16, EP=16 — Prefill `isl=32768` (4×8192, Sparse QSA SoL; Floor = **214.795 ms**; +HCSP = **134.09 ms**)

| Block | Operator | Count | Padded GFLOP | HBM MB | Coll MB | Comp ms | HBM ms | ICI ms | Floor ms | Share | Bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Embed/Head | Embed: Token Lookup (vocab-TP) | 1 | 0.00 | 268.44 | 0.00 | 0.000 | 0.097 | 0.000 | **0.097** | 0.0% | HBM |
| Embed/Head | Embed: TP All-Reduce | 1 | 0.00 | 0.00 | 134.22 | 0.000 | 0.000 | 0.972 | **0.972** | 0.5% | ICI |
| PLE (L2) | PLE: N-gram Lookup + Conv1D (k=4) | 1 | 0.54 | 536.99 | 0.00 | 0.038 | 0.194 | 0.000 | **0.194** | 0.1% | HBM |
| PLE (L2) | PLE: Fusion Projection | 1 | 274.88 | 301.99 | 0.00 | 0.599 | 0.109 | 0.000 | **0.599** | 0.3% | MXU |
| Hyper-Conn | HC: Low-Rank Mix Proj (8192->256->24) x2 | 40 | 10,995.12 | 45,637.96 | 0.00 | 23.955 | 16.506 | 0.000 | **23.955** | 11.2% | MXU |
| Hyper-Conn | HC: 4-Stream Pre-Collapse + Post-Mix + RMSNorm x2 | 40 | 418.76 | 171,798.69 | 0.00 | 29.911 | 62.133 | 0.000 | **62.133** | 28.9% | HBM |
| GDN (30L) | GDN: in_proj_qkvz | 30 | 3,092.38 | 5,913.97 | 0.00 | 6.737 | 2.139 | 0.000 | **6.737** | 3.1% | MXU |
| GDN (30L) | GDN: in_proj_ba | 30 | 16.11 | 4,036.36 | 0.00 | 0.035 | 1.460 | 0.000 | **1.460** | 0.7% | HBM |
| GDN (30L) | GDN: Causal Conv1D (k=4) | 30 | 4.03 | 2,014.40 | 0.00 | 0.288 | 0.729 | 0.000 | **0.729** | 0.3% | HBM |
| GDN (30L) | GDN: Chunked Delta Rule (C=64) | 30 | 386.55 | 1,545.34 | 0.00 | 0.842 | 0.559 | 0.000 | **0.842** | 0.4% | MXU |
| GDN (30L) | GDN: Gated RMSNorm (o * SiLU(z)) | 30 | 2.01 | 1,510.01 | 0.00 | 0.144 | 0.546 | 0.000 | **0.546** | 0.3% | HBM |
| GDN (30L) | GDN: out_proj | 30 | 1,030.79 | 4,655.68 | 0.00 | 2.246 | 1.684 | 0.000 | **2.246** | 1.0% | MXU |
| GDN (30L) | GDN: TP All-Reduce (exit) | 30 | 0.00 | 0.00 | 4,026.53 | 0.000 | 0.000 | 29.162 | **29.162** | 13.6% | ICI |
| QSA (10L) | QSA: QKV + Sigmoid-Gate Proj | 10 | 1,374.39 | 2,181.04 | 0.00 | 2.994 | 0.789 | 0.000 | **2.994** | 1.4% | MXU |
| QSA (10L) | QSA: QK Norm + Partial RoPE (64/256) + KV Write | 10 | 1.26 | 1,006.63 | 0.00 | 0.090 | 0.364 | 0.000 | **0.364** | 0.2% | HBM |
| QSA Indexer (10L) | QSA Indexer: Q + K (+ HeadW) Proj & Pool | 10 | 864.36 | 1,869.74 | 0.00 | 1.883 | 0.676 | 0.000 | **1.883** | 0.9% | MXU |
| QSA Indexer (10L) | QSA Indexer: Pooled-Key QK Scan | 10 | 1,717.99 | 387.97 | 0.00 | 3.743 | 0.140 | 0.000 | **3.743** | 1.7% | MXU |
| QSA Indexer (10L) | QSA Indexer: Score Reduce + Top-512 (Fused SoL) | 10 | 10.07 | 673.71 | 0.00 | 0.719 | 0.244 | 0.000 | **0.719** | 0.3% | VPU |
| QSA (10L) | QSA: Flash Attention QK | 10 | 332.86 | 587.20 | 0.00 | 0.725 | 0.212 | 0.000 | **0.725** | 0.3% | MXU |
| QSA (10L) | QSA: Flash Attention Softmax (fused) | 10 | 1.95 | 0.00 | 0.00 | 0.139 | 0.000 | 0.000 | **0.139** | 0.1% | VPU |
| QSA (10L) | QSA: Flash Attention AV | 10 | 332.86 | 587.20 | 0.00 | 0.725 | 0.212 | 0.000 | **0.725** | 0.3% | MXU |
| QSA (10L) | QSA: Sigmoid Output Gate | 10 | 0.42 | 503.32 | 0.00 | 0.030 | 0.182 | 0.000 | **0.182** | 0.1% | HBM |
| QSA (10L) | QSA: O Proj | 10 | 343.60 | 1,551.89 | 0.00 | 0.749 | 0.561 | 0.000 | **0.749** | 0.3% | MXU |
| QSA (10L) | QSA: TP All-Reduce (exit) | 10 | 0.00 | 0.00 | 1,342.18 | 0.000 | 0.000 | 9.721 | **9.721** | 4.5% | ICI |
| MoE (40L) | MoE: Router GEMM | 40 | 1,374.39 | 6,207.57 | 0.00 | 2.994 | 2.245 | 0.000 | **2.994** | 1.4% | MXU |
| MoE (40L) | MoE: Router Softmax + Top-8 | 40 | 2.68 | 1,426.06 | 0.00 | 0.192 | 0.516 | 0.000 | **0.516** | 0.2% | HBM |
| MoE (40L) | MoE: Permute (local gather) | 40 | 0.00 | 5,368.71 | 0.00 | 0.000 | 1.942 | 0.000 | **1.942** | 0.9% | HBM |
| MoE (40L) | MoE: Routed FFi + FFg (Gate/Up) | 40 | 2,748.78 | 14,763.95 | 0.00 | 5.989 | 5.340 | 0.000 | **5.989** | 2.8% | MXU |
| MoE (40L) | MoE: Routed SwiGLU | 40 | 2.01 | 2,013.27 | 0.00 | 0.144 | 0.728 | 0.000 | **0.728** | 0.3% | HBM |
| MoE (40L) | MoE: Routed FFo (Down) | 40 | 1,374.39 | 8,724.15 | 0.00 | 2.994 | 3.155 | 0.000 | **3.155** | 1.5% | HBM |
| MoE (40L) | MoE: Unpermute | 40 | 0.00 | 5,368.71 | 0.00 | 0.000 | 1.942 | 0.000 | **1.942** | 0.9% | HBM |
| MoE (40L) | MoE: Combine (weighted sum) | 40 | 2.68 | 8,053.06 | 0.00 | 0.192 | 2.913 | 0.000 | **2.913** | 1.4% | HBM |
| MoE (40L) | MoE: Shared FFi + FFg | 40 | 343.60 | 5,578.42 | 0.00 | 0.749 | 2.018 | 0.000 | **2.018** | 0.9% | HBM |
| MoE (40L) | MoE: Shared SwiGLU | 40 | 0.25 | 251.66 | 0.00 | 0.018 | 0.091 | 0.000 | **0.091** | 0.0% | HBM |
| MoE (40L) | MoE: Shared FFo | 40 | 687.19 | 5,473.57 | 0.00 | 1.497 | 1.980 | 0.000 | **1.980** | 0.9% | HBM |
| MoE (40L) | MoE+Shared: TP All-Reduce (exit) [reduces EP+Shared partials] | 40 | 0.00 | 0.00 | 5,368.71 | 0.000 | 0.000 | 38.883 | **38.883** | 18.1% | ICI |
| Embed/Head | Head: Final RMSNorm | 1 | 0.00 | 0.01 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| Embed/Head | Head: LM Head GEMM | 1 | 0.06 | 63.61 | 0.00 | 0.000 | 0.023 | 0.000 | **0.023** | 0.0% | HBM |
| Embed/Head | Head: Greedy Argmax | 1 | 0.00 | 0.50 | 0.00 | 0.000 | 0.000 | 0.000 | **0.000** | 0.0% | HBM |
| **TOTAL** | **All Ops** | — | **27,736.95** | **310,861.78** | **10,872.13** | — | — | **78.744** | **214.795** | **100.0%** | HBM 37.7% / MXU 25.2% / VPU 0.4% / ICI 36.7% |

---

## 5. Independent Hand Recomputes & Sensitivities

Executed in `verify_hand_recomputes.py` — all 7 independent formula checks match `qwen4_v5p_roofline_results.json` to `< 1e-6`:

| # | Check | Closed-Form Formula | Recomputed | Script Output | Status |
| :---: | --- | --- | ---: | ---: | :---: |
| 1 | Largest prefill MXU op (`GDN: in_proj_qkvz`, 30L, TP=4 32K) | `30 × 2 × 32768 × 2048 × 3072 / 459e12 × 1e3` | **26.9488 ms** | 26.9488 ms | PASS |
| 2 | MXU-padded op (`MoE: Routed FFo`, 40L, TP=16 EP=1 32K, `32->128` = **4× pad**) | `40 × 2 × (32768×8) × max(32,128) × 2048 / 1e9` *(useful: 1,374.39 GF; **4,123.17 GF padding**)* | **5,497.5581 GF** | 5,497.5581 GF | PASS |
| 3 | Decode MoE weight+act read (`FFi+FFg`, 40L, TP=4 b=64, `E_hit=222.45`) | `40 × (222.4455×2×2048×128×2 + 512×(2048+256)×2) / 2.765e12 × 1e3` | **3.4084 ms** | 3.4084 ms | PASS |
| 4 | QSA Pooled-Key Indexer QK Scan (10L, 4 chunks, `ΣN_blk=20480`) | `10 × 2 × 8192 × 4 × 128 × (2048+4096+6144+8192) / 459e12 × 1e3` | **3.7429 ms** | 3.7429 ms | PASS |
| 5 | Materialized QSA KV gather r+w floor (10L, 32K prefill @ 100% HBM BW) | `10 × 8192 × (1792+3×2048) × 2 × 1 × 256 × 2 × 2 / 2.765e12 × 1e3` | **481.5334 ms** | 481.5334 ms | PASS |
| 6 | Model-1 throughput (TP=4 EP=1, 1K/256 c=64) | `256 / (0.017215 + 256×0.007606 / 64)` (`prefill_share = 36.1%`) | **5,373.5894 tok/s** | 5,373.5894 tok/s | PASS |
| 7 | `collective.py` TP=4 `2x2x1` AR `[8192,2048]` × 4 chunks × 40L | `160 × all_reduce(v5p 2x2x1, 33.55 MB) = 160 × 0.28362 ms` | **45.3792 ms** | 45.3792 ms | PASS |

### Sensitivity Checks
- **Hyper-Connections `hc_lowrank=256` layout:** Primary model charges `[8192 -> 256 -> 24]` (`23.95 ms` MXU at 32K prefill, `0.122 ms` HBM at b=1 decode). If Qwen4 uses direct mHC `[8192 -> 24]` instead, the op is still **15.59 ms HBM-bound** at 32K prefill (reading `[32768, 8192]` × 80) and `0.012 ms` at b=1 decode — a delta of `-8.36 ms` (-2.2%) at 32K prefill and `-0.110 ms` at b=1 decode. Under HCSP, both drop by `TP` (`4×` or `16×`).
- **ICI link bandwidth (`90 GB/s` scaling-book vs `100 GB/s` vendor 1200 GBps / 12 links):** At `100 GB/s` one-way, the 80 layer ARs at 32K prefill drop from `90.76 -> 81.81 ms` on `TP=4` (`-8.95 ms`) and `77.77 -> 70.31 ms` on `TP=16` (`-7.46 ms`).
- **MXU padding summary on TPU v5p (`mxu_min_dim = 128`):** Because v5p uses `128×128` MXUs (not TPU7x's `256×256`), `D_idx=128`, `GDN D_k=D_v=128`, `QSA D_h=256`, and `TP=4 F_e=128` incur **zero MXU padding**. Padding strikes ONLY at **`TP=16, EP=1`** (`F_e_loc=32 -> 128`, **4× padding** on `MoE FFo` and `Shared FFo`), on **`GDN Chunked Delta Rule`** (`C=64 -> 128`, 2× padding on intra/inter-chunk `C`-contracting matmuls: `1,546.2 GF` padded vs `1,159.6 GF` useful = 1.33× overall), and on tiny projections (`in_proj_ba`, `Shared FFo` at TP=16).

---

## 6. Caveats, `roofline.py` Unmodelled Components, and Step-Model Delta

1. **Ceiling assumptions:** `kernel_efficiency = 1.0`, compute/HBM perfectly overlapped within each op, collectives fully exposed (`ICI` share: `32%` TP=4 b=1 decode, `8.4%` TP=4 b=64 decode, `23.9%–36.4%` TP=4 32K prefill, `73.3%` TP=16 b=1 decode, `33.2%` TP=16 b=64 decode, `36.7%` TP=16 32K prefill). Layout/copy overhead (~7% prefill, ~5% decode in real XLA profiles), host dispatch overhead, collective fixed launch overhead (`~13.5 µs` measured vs `1 µs/hop` assumed — ~3× underpriced for tiny b=1 decode ARs!), and non-uniform MoE routing tails are excluded from the floor.
2. **Source code unverified items:** `vllm/model_executor/models/qwen4_moe.py` is not on disk; the exact `hc_lowrank=256` projection topology (sensitivity `-8.4 ms` prefill / `-0.11 ms` decode above) and whether Layer-2 PLE's N-gram table (`ngram_vocab_size_base=10M`) lives in host RAM or HBM are noted explicitly.
3. **Components unmodelled by package `roofline.py` (reported in `unmodelled`):** The standard `roofline.py` run (`qwen4-v5p-tp4.raw.txt`, `roofline_data.json`: `325.22 ms` 32K prefill, `7.83 ms` b=64 decode) models 40 GQA+MoE layers with uncompressed DSA on 10 layers and has **no ops** for:
   - **GatedDeltaNet (GDN, 30 of 40 layers)** — linear attention projections, causal `conv1d (k=4)`, chunked WY scan / FP32 recurrent state r+w (`15.35 MiB/seq` at TP=4; `0.732 ms` at b=64 decode).
   - **QSA pooled-key compression (`indexer_compress_ratio = 4`)** — `roofline.py` scans all `S` uncompressed keys instead of `S/4` pooled blocks.
   - **QSA sigmoid output gate (`output_gate_type = "sigmoid"`)** — doubles Q projection width and adds elementwise `sigmoid(gate) * o`.
   - **Hyper-Connections (`hc_count = 4, hc_lowrank = 256`)** — 4-stream residual HBM traffic (`62.1 ms` at 32K prefill without HCSP) + mix projection.
   - **PLE on layer 2 (`ple_embed_dim = 2048, ple_conv_kernel_size = 4`)** — N-gram lookup + conv1d + fusion projection.
   - **Sparse active-expert MoE weight loading (`ragged_dot` / `gmm`)** — `roofline.py` always reads all `E_loc` experts (`6.68 ms` at b=1 vs `1.04 ms` sparse SoL).
   - **Outer spine (Embedding + LM Head + Logits All-Gather + Argmax)** — `0.10 ms` at b=1 decode, `0.25 ms` at b=64 decode.
   *(All seven are explicitly modelled in `qwen4_v5p_roofline.py` and in every table of §§2–4 above.)*
4. **`serving.py --both` Model 1 vs Model 2 Delta (from `qwen4-v5p-tp4.serving.txt`, 32K/256 @ C=64 on `roofline.py` config):**
   - **Model 1 (native separate prefill/decode):** `running = 51.2` (KV-gated under `roofline.py`'s 40-GQA overestimate), `T_step = 9.846 ms`, `TTFT = 5,104.7 ms` (queue `4,779.5 ms`), `E2E = 7.62 s`, **`684 out tok/s`** (`2.671 req/s`).
   - **Model 2 (mixed fused step, `50.4 decode + 6,456.6 prefill` tokens/step):** `T_step = 65.879 ms` (chunked prefill stalls decode step `6.7×`!), `TTFT = 4,597.3 ms`, `E2E = 21.40 s`, **`766 out tok/s`** (`2.991 req/s`, **+12.0% throughput** by sharing MoE weight reads across decode+prefill in one step, agreeing with Little's Law to `-0.02 steps`). Model 2 better matches `vllm-torchtpu`'s real chunked-prefill scheduler (explaining why measured `c=64` TPOT `27.33 ms` exceeds pure-decode ITL `22.59 ms`!).
