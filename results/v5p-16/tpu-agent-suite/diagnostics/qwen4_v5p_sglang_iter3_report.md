# XProf Diagnostic Report: SGLang Iter 3 — Qwen4-35B-A3B on TPU v5p (TP=4)

- **Profiler:** `xprof 2.24.4` (`~/.tpu-agent-suite/venvs/py312-478f73f1d84a/bin/python -m xprof.cli.xprof_cli`)
- **Workload:** `Qwen/Qwen4-35B-A3B` (BF16 weights/activations/KV, 40 layers: 30 GDN linear-attention + 10 full-attention, 256 routed experts top-8 + 1 shared expert, Hyper-Connections `hc_count=4, hc_lowrank=256`, Layer-2 PLE `ple_embed_dim=2048, ple_conv_kernel_size=4`)
- **Engine & Flags:** `sglang-torchtpu nightly-dev-tpu-20261225-b502d91`, TP=4 on 4 TPU v5p chips (`2x2x1`, 8 TensorCores + 16 SparseCores), `--context-length 2048 --max-running-requests 128 --mem-fraction-static 0.65 --enable-torch-compile --moe-runner-backend pallas_tpu_fused_decode --attention-backend pallas_tpu_rpa_batched` (RadixAttention ON)
- **Hardware Constants (`get_roofline_model.device_info`):** TPU v5 (`v5p`), per-core peak `236,700 GFLOP/s`, per-core peak HBM `1,287.45 GiB/s` (`1,382.39 GB/s`), HBM ridge point `171.225 FLOP/byte`; per-chip (2 TensorCores in Megacore/SPMD) peak HBM `2,574.9 GiB/s` (`2,764.8 GB/s`).

## 1. Executive Summary & Measured Latency vs. TPU v5p Roofline Floors

> **Measured vs. Inferred Separation:** All per-step durations, op timings, HLO tensor shapes/layouts, and KPI metrics below are **measured** directly from the 4 XProf traces (`query_events_db`, `get_hlo_stats`, `get_kpi_metrics`, `get_overview`, `get_roofline_model`, `get_graph_viewer`). Roofline-gap attribution, HBM bandwidth percentages for opaque Pallas kernels, and optimization savings estimates are **inferred/computed** from those measurements plus HLO shapes and `sol_analyzer`.

| Trace / Phase | Compiled Main Module (`pid`) | Tokens / Step | Steady Active Ops (ms) | Steady Main Fwd (ms) | Post-Fwd Modules (ms) | Steady Host/Idle Gap (ms) | Steady Step-to-Step (ms) | Roofline Floor (ms) | Ratio vs. Floor | Session Duty Cycle |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sglang_iter3_c1_1k decode` | `qwen4_exp_L2369_split0_fwd` | 1 | 8.082 | 8.431 | 0.299 | 0.809 | **9.539** (9.07–9.71*) | 1.035 (b=1 1K) | **9.22×** (8.15× fwd) | 32.2% (43.1% r0*) |
| `sglang_iter3_c64_1k extend` | `qwen4_exp_L2369_split4_fwd` | 2,048 | 121.625 | 122.250 | 2.100 | 0.992 | **125.342** (62.67/1K) | 17.215 (1K) / 24.85 (2K) | **3.64×** (1K) / **5.04×** (2K) | 85.5% |
| `split2_fwd` (step 1 of c64/c128 dec) | `qwen4_exp_L2369_split2_fwd` | 1,024 | 57.224 | 57.344 | — | — | **57.344** (fwd only) | 17.215 (1K) | **3.33×** (1K fwd) | — |
| `sglang_iter3_c64_1k decode` | `qwen4_exp_L2369_split8_fwd` | 64 | 12.334 | 12.582 | 0.770 | **0.072** | **13.424** (13.38–13.60) | 7.606 (b=64 1K) | **1.76×** (1.65× fwd) | **98.4%** |
| `sglang_iter3_c128_1k decode` | `qwen4_exp_L2369_split10_fwd` | 128 | 16.441 | 16.619 | 1.261 | **0.073** | **17.953** (17.82–18.07) | — | — (7,130 tok/s dec) | **99.0%** |

*Notes on session outliers:*
- **`c1_decode` step 3 barrier stall:** Steps 5–8 run cleanly at `8.40–8.51 ms` forward (`8.07–8.11 ms` active ops) + `0.30 ms` post-forward + `0.31–0.99 ms` host/idle (`9.07–9.71 ms` step-to-step, matching the reported `108.7 tok/s` / `~8.9 ms` TPOT). However, step 3 on `rank0` had a **`55.271 ms` pre-first-op barrier wait** inside `qwen4_exp_L2369_split0_fwd` (while `ops_span_ms` remained `8.301 ms`), and capture spans varied across ranks (`154.6–256.5 ms`), pulling all-hosts duty cycle down to `32.2%` (`43.1%` on `rank0`).
- **Stray 1K extend step in `c64_decode` and `c128_decode`:** Both decode trace sessions open with 1 extend step (`qwen4_exp_L2369_split2_fwd`, `1,024` tokens, `m=8192`, `57.34–57.41 ms`) before 8 identical pure decode steps (`split8_fwd` / `split10_fwd`). All pure-decode breakdowns below filter strictly to `split8_fwd` (`pid=15676736288305566127`) and `split10_fwd` (`pid=9020832516140086049`) so the 57.4 ms extend step (~30–35% of session wall time) does not contaminate decode attribution.

## 2. Trace Coverage, Cross-Rank Balance & Profiler Blind Spots

### Coverage Across All 4 TP Ranks (4 Chips = 8 TensorCores + 16 SparseCores)
Every trace directory holds 4 `.xplane.pb` files (`rank0`..`rank3`), one per TPU v5p chip, with **100% TensorCore and SparseCore XLA op coverage** and **0 hardware counter events** (`VF_CHIP_*` / `*COUNTER*`) polluting `XLA Ops`:

| Trace | Rank0 TPU:0 / TPU:1 XLA Ops | Rank1–3 TPU:0 XLA Ops | SC0 Sparse Core Ops (per rank) | Steady Main Fwd Spread Across 4 Ranks | Read Time |
|---|---:|---:|---:|---|---:|
| `c1_decode` | 51,880 / 51,880 | 51,880 / 51,880 / 51,880 | 640 (`17.1–17.7 ms`) | Steady steps 6–8: `8.40–9.29 ms` (step 3 stall `63.58 ms` on r0) | 89.3 s |
| `c64_extend` | 74,560 / 74,560 | 74,568 / 74,568 / 74,560 | 1,488 (`115.9–117.2 ms`) | Steady steps 4–8: `121.85–122.92 ms` (<0.9% spread) | 122.1 s |
| `c64_decode` | 66,226 / 66,226 | 66,344 / 66,207 / 66,281 | 798–800 (`11.2–11.4 ms`) | Steady steps 4–9: `12.53–12.70 ms` (<0.01 ms rank skew!) | 169.4 s |
| `c128_decode` | 66,004 / 66,004 | 66,039 / 65,901 / 65,963 | 812–814 (`13.3–13.4 ms`) | Steady steps 3–9: `16.52–16.74 ms` (<0.01 ms rank skew!) | 169.8 s |

Cross-rank load imbalance in steady-state high-batch decode (`c=64`, `c=128`) is **essentially zero (<0.01 ms)**; every chip executes synchronously in 2-core Megacore/SPMD mode.

### What XProf Could Not See (Measured Limitations)
1. **No LLO debug info (`status: UNAVAILABLE`, `reason: LLO_DATA_ABSENT`):** All 4 traces were captured without `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"`. Every Pallas/Mosaic custom call (`gmm_v2`, `RPAd`, `RPAm`, `fused_conv1d_gdn_*`, `twoshot_all_reduce_tp4`, `sc_ragged_gather_v2`) is therefore measured as an opaque timeline block — internal VLIW bundle utilization, register spills, and DMA stalls inside kernels are not visible.
2. **No hardware performance counters (`mxu_utilization_percent: null`):** Both `get_kpi_metrics` and single-rank `get_kernel_utilization` (`devices: []`) report MXU utilization as **unavailable (unknown, not 0%)**.
3. **Opaque custom-call cost model (`flops_provenance: mixed`):** XProf derives contraction FLOPs from tensor shapes for `gmm_v2` (`derived_flops_fraction`: `0.9829` at c=1, `0.0409` at c=64 extend, `0.3302` at c=64 decode, `0.2638` at c=128 decode), while `RPAd`/`RPAm`, `fused_conv1d_gdn`, `twoshot_all_reduce_tp4`, and `sc_ragged_gather_v2` carry `0` cost-model FLOPs (`has_opaque_custom_calls: true` on all 3 decode traces). Program `roofline_utilization` and `compute_efficiency_percent` are therefore **lower bounds**.
4. **No HBM memory-profile telemetry (`peak_hbm_gib: -1.0`):** Single-rank `get_memory_profile` returned `-1.0` across all fields (unmeasured).
5. **No XProf step markers (`step_time_ms: "0.00"`, `tc_idle_ms_average: "0.00"`, `sc_idle_ms_average: null`):** Standard overview step averages read `0.00` (`get_step_trace` and `check_host_boundness` return `INSUFFICIENT_DATA`). All per-step timing was therefore extracted directly from `XLA Modules` and `XLA Ops` via `query_events_db`.

## 3. Requested KPI Metrics (Exact Verbatim Tool Output)

| Field | `c1_decode` | `c64_extend` | `c64_decode` | `c128_decode` | Source Tool |
|---|---|---|---|---|---|
| `duty_cycle_percent` | 32.2% | 85.5% | 98.4% | 99.0% | `get_kpi_metrics` |
| `mxu_utilization_percent` | null (`unavailable`) | null (`unavailable`) | null (`unavailable`) | null (`unavailable`) | `get_kpi_metrics` |
| `roofline_utilization` | 25.93% (`mixed`) | 42.60% (`mixed`) | 51.52% (`mixed`) | 60.90% (`mixed`) | `get_kpi_metrics` |
| `peak_hbm_gib` | -1.0 | -1.0 | -1.0 | -1.0 | `get_kpi_metrics` |
| `tc_idle_ms_average` | 0.00 | 0.00 | 0.00 | 0.00 | `get_overview` |
| `sc_idle_ms_average` | null | null | null | null | `none` |
| `tc_infeed_ms_average` | 0.00 | 0.00 | 0.00 | 0.00 | `get_overview` |

## 4. Complete 100%-Accounted Per-Step Subsystem Breakdown (Rank0 Per-TC Measured)

Every HLO op in each trace's steady-state compiled forward module (`split0_fwd`, `split4_fwd`, `split8_fwd`, `split10_fwd`) is classified below using HLO metadata (`get_hlo_stats --limit=0`) plus HLO graph shape/consumer verification (`get_graph_viewer --output_type=short_txt`), followed by post-forward `tt_jit_*` device modules and true host/idle gap (`query_events_db`):

| Subsystem | `c1_decode` ms (% step) | `c64_extend` (2K) ms (% step) | `c64_decode` ms (% step) | `c128_decode` ms (% step) |
|---|---:|---:|---:|---:|
| **Hyper-Connections (TOTAL)** | **1.086** (11.4%) | **42.322** (33.8%) | **3.164** (23.6%) | **4.660** (26.0%) |
|   - HC compute & fusions (`hyperconnection.py`) | 0.540 (5.7%) | 36.052 (28.8%) | 2.534 (18.9%) | 3.803 (21.2%) |
|   - HC `T(4,128)->T(8,128)` retile copies (81+80 ops) | 0.167 (1.8%) | 6.269 (5.0%) | 0.630 (4.7%) | 0.857 (4.8%) |
|   - HC b=1 VPU matvec `convert_reduce_fusion` | 0.379 (4.0%) | 0.000 (0.0%) | 0.000 (0.0%) | 0.000 (0.0%) |
| **MoE (TOTAL)** | **3.659** (38.4%) | **29.973** (23.9%) | **3.840** (28.6%) | **4.447** (24.8%) |
|   - MoE `gmm_v2` (gate/up + down, 40×2 calls) | 0.862 (9.0%) | 15.232 (12.2%) | 2.163 (16.1%) | 2.301 (12.8%) |
|   - MoE `sc_ragged_gather_v2` (SparseCore permute) | 2.110 (22.1%) | 4.677 (3.7%) | 0.129 (1.0%) | 0.314 (1.7%) |
|   - MoE `dense_gather_reduce` (combine) | 0.167 (1.7%) | 7.065 (5.6%) | 0.476 (3.5%) | 0.789 (4.4%) |
|   - MoE router / topk / sort / `fused_moe_op` | 0.520 (5.5%) | 2.998 (2.4%) | 1.071 (8.0%) | 1.043 (5.8%) |
| **GDN Linear Attention — 30 layers (TOTAL)** | **0.374** (3.9%) | **4.925** (3.9%) | **1.369** (10.2%) | **2.327** (13.0%) |
|   - GDN `fused_conv1d_gdn_*` Pallas kernel (30 calls) | 0.080 (0.8%) | 3.395 (2.7%) | 1.007 (7.5%) | 1.909 (10.6%) |
|   - GDN gated norm / wrapper / misc | 0.294 (3.1%) | 1.530 (1.2%) | 0.362 (2.7%) | 0.418 (2.3%) |
| **Full Attention `pallas_tpu_rpa_batched` — 10 layers (TOTAL)** | **0.265** (2.8%) | **1.746** (1.4%) | **0.615** (4.6%) | **0.970** (5.4%) |
|   - `RPAd-p256-b8-q1-k1792` (10 calls) | 0.139 (1.5%) | 0.074 (0.1%) | 0.473 (3.5%) | 0.816 (4.5%) |
|   - `RPAm-p256-b1-q1664-k1536` (10 calls; no-op in pure decode) | 0.107 (1.1%) | 1.548 (1.2%) | 0.105 (0.8%) | 0.105 (0.6%) |
|   - `rpa_metadata_schedule` & misc | 0.018 (0.2%) | 0.123 (0.1%) | 0.037 (0.3%) | 0.049 (0.3%) |
| **Layer-2 PLE (TOTAL)** | **0.170** (1.8%) | **21.003** (16.8%) | **0.547** (4.1%) | **0.726** (4.0%) |
|   - PLE conv / pad / transpose / gather (`qwen4_exp.py:1326-1450`) | 0.029 (0.3%) | 17.462 (13.9%) | 0.173 (1.3%) | 0.329 (1.8%) |
|   - PLE 4.295 GB `bf16[262144,8192]` zero-broadcast & scatter | 0.000 (0.0%) | 3.064 (2.4%) | 0.000 (0.0%) | 0.000 (0.0%) |
|   - PLE 160.9 MB `ple_state_pool` round-trip retile copy | 0.142 (1.5%) | 0.476 (0.4%) | 0.374 (2.8%) | 0.397 (2.2%) |
| TP All-Reduce Collectives (80–81 calls) | **0.860** (9.0%) | **8.610** (6.9%) | **0.935** (7.0%) | **1.102** (6.1%) |
| Dense Projections (QKV / O / GDN in-out / Shared / Router) | **0.520** (5.5%) | **5.681** (4.5%) | **0.561** (4.2%) | **0.748** (4.2%) |
| Hook: `sglang_tpu/hooks/fp4_kv_exact.py:40` (400–440 ops) | **0.353** (3.7%) | **1.332** (1.1%) | **0.417** (3.1%) | **0.462** (2.6%) |
| mRoPE 134.2 MB `bf16[1048576,64]` Table Transpose Copy | **0.176** (1.9%) | **0.176** (0.1%) | **0.176** (1.3%) | **0.176** (1.0%) |
| RoPE (`mrope.py`) + RMSNorm (`layernorm.py`) | **0.101** (1.1%) | **0.735** (0.6%) | **0.174** (1.3%) | **0.239** (1.3%) |
| Model Glue + Async `copy-done` + Remaining Small Ops | **0.516** (5.4%) | **5.123** (4.1%) | **0.534** (4.0%) | **0.584** (3.3%) |
| **Total Active Device Ops (`main_fwd`)** | **8.082** (84.7%) | **121.625** (97.0%) | **12.334** (91.9%) | **16.441** (91.6%) |
| Inside-Module Overhead (`fwd - active`) | 0.349 (3.7%) | 0.625 (0.5%) | 0.248 (1.8%) | 0.178 (1.0%) |
| Post-Fwd `tt_jit_*` Modules (LM Head + Logits AG + Argmax) | 0.299 (3.1%) | 2.100 (1.7%) | 0.770 (5.7%) | 1.261 (7.0%) |
| True Inter-Step Host / Idle Gap | 0.809 (8.5%) | 0.992 (0.8%) | 0.072 (0.5%) | 0.073 (0.4%) |
| **Steady-State Step-to-Step Wall Time** | **9.539** (100.0%) | **125.342** (100.0%) | **13.424** (100.0%) | **17.953** (100.0%) |

## 5. Deep Diagnosis: Answering the Four Core Questions

### Question 1: Why SGLang achieves 108.7 tok/s (~8.9 ms TPOT) at c=1 and 4,025.6 tok/s (1,006 tok/s/chip) at c=128 vs. `vllm-torchtpu`

1. **Near-zero host bubble at high batch (72–73 µs/step, 98.4–99.0% duty cycle):** SGLang compiles all 40 decoder layers into a single monolithic XLA executable (`qwen4_exp_L2369_split{0,4,8,10}_fwd`). At `c=64` and `c=128`, SGLang's async overlap scheduler keeps the TPU fed with **only `72–73 µs` of true inter-step host/idle gap (`0.41%–0.54%` of step time)** — compared to multi-millisecond host/dispatch bubbles common in un-overlapped serving loops. At `c=128`, steady-state step-to-step decode takes **`17.95 ms`** (`7,130 tok/s` pure decode = `1,783 tok/s/chip`), yielding `4,025.6 tok/s` (`1,006 tok/s/chip`) end-to-end once amortized with `1K/2K` extend steps.
2. **Custom Pallas two-shot TP=4 All-Reduce (`twoshot_all_reduce_tp4`):** In all 3 decode regimes, SGLang bypasses standard XLA `all-reduce` and dispatches `sglang_tpu/kernels/twoshot_all_reduce.py:106:11` 80 times/step at just **`9.1 µs` (c=1), `11.6 µs` (c=64), and `13.6 µs` (c=128)** (`0.73–1.09 ms/step`, `6.1%–9.0%` of step time). (By contrast, `c64_extend` falls back to standard XLA `distributed_all_reduce` at `106.2 µs/call` = `8.39 ms/step`.)
3. **Sparse active-expert skipping in `gmm_v2`:** At `c=1`, `gmm_v2` runs in `0.862 ms/step` (`11.5 µs` gate/up + `10.0 µs` down); at `c=64` (`m=512`), `gmm_v2` takes `2.163 ms/step` — well below the `5.52 ms` uniform-routing MoE HBM floor (`sol_analyzer` flagged this as sparse/Zipf expert routing + empty-group skipping); at `c=128` (`m=1024`), `gmm_v2` grows by only `+0.14 ms` to `2.301 ms/step` (near-free batching across 128 tokens!).
4. **Why `c=1` still sits at `8.43 ms` fwd / `~9.1–9.5 ms` TPOT (`9.2×` above the `1.035 ms` SoL floor):** Four specific overheads stack at batch=1:
   - **Severe `sc_ragged_gather_v2` padding bug (`2.110 ms/step`, `26.1%` of active time!):** Even for 1 token (`m=8` routed rows from `bf16[2,2048]`), `sc_ragged_gather_v2` pads output & indices to **512 rows** (`bf16[512,2048]`, `s32[512]`). All 512 SparseCore gather requests hammer the same 2 HBM rows, triggering a **`10×` `ep_wait_in` stall** (`14.84 µs × 3` vs `1.49 µs × 3` at `c=64`, making `c=1` **16× slower** on TensorCore wait: **`49.5 µs/layer`** vs **`3.1 µs/layer`** at `c=64`!!).
   - **Unfused small-op floor (`6,406` HLO ops/step):** Hyper-Connections (`1.087 ms`, including `0.379 ms` b=1 VPU `convert_reduce_fusion` matvecs and `0.167 ms` retile copies), MoE router/topk/sort/combine (`0.687 ms`), `fp4_kv_exact.py` (`0.353 ms`), and `mRoPE`+`ple_state_pool` full-buffer copies (`0.318 ms`) add `~3.8 ms` of batch-independent fixed latency.
   - **Host/dispatch & worker jitter:** `0.809 ms` steady inter-step host gap + `0.299 ms` across 30 tiny post-forward `tt_jit_*` modules, plus sporadic multi-rank launch stalls (e.g., `55.27 ms` pre-first-op wait on step 3 of `rank0`).

### Question 2: `pallas_tpu_rpa_batched` Cost vs. Dense RPA Overhead

`pallas_tpu_rpa_batched` runs only on the **10 full-attention layers** (30 of 40 layers are GDN linear attention) and is **NOT a primary bottleneck in any regime**:

| Trace | `RPAd-p256-b8-q1-k1792` (10 calls) | `RPAm-p256-b1-q1664-k1536` (10 calls) | `rpa_metadata_schedule` + misc | **Total RPA** | % of Step | Inferred Chip HBM BW (`RPAd`, 1K ctx) |
|---|---:|---:|---:|---:|---:|---:|
| `c1_decode` | 0.139 ms (`13.9 µs`) | 0.107 ms (`10.7 µs`, **wasted no-op**) | 0.018 ms | **0.265 ms** | **2.78%** | Latency-bound (1.05 MB/layer) |
| `c64_extend` (2K) | 0.074 ms (`7.4 µs`, **wasted no-op**) | 1.548 ms (`154.8 µs`) | 0.123 ms | **1.745 ms** | **1.39%** | Prefill mixed kernel |
| `c64_decode` | 0.473 ms (`47.3 µs`) | 0.105 ms (`10.5 µs`, **wasted no-op**) | 0.037 ms | **0.615 ms** | **4.58%** | `1,419 GB/s` (**51.3%** of 2,765 GB/s chip peak) |
| `c128_decode` | 0.816 ms (`81.6 µs`) | 0.105 ms (`10.5 µs`, **wasted no-op**) | 0.049 ms | **0.970 ms** | **5.40%** | `1,645 GB/s` (**59.5%** of 2,765 GB/s chip peak) |

- **Key takeaway on `--attention-backend pallas_tpu_rpa_v3`:** Even an infinitely fast attention backend can save at most `2.8%–5.4%` in decode (`1.4%` in 2K extend). Still, `pallas_tpu_rpa_batched` pays a **`0.105 ms/step` wasted no-op `RPAm` launch** in every pure decode step (and `0.074 ms` wasted `RPAd` in extend). Skipping the inactive phase kernel immediately recovers `0.105 ms/step`; A/B benchmarking `pallas_tpu_rpa_v3` is an easy secondary config check, while **FP8 KV cache** would halve `RPAd`'s HBM read traffic (saving `~0.4 ms` at `c=128`, and far more at longer contexts).

### Question 3: Hyper-Connections vs. Layer-2 PLE vs. Collectives — What Dominates Remaining Headroom?

1. **Hyper-Connections (`hyperconnection.py`) is the #1 dominant bottleneck across `c=64` decode, `c=128` decode, and `1K/2K` extend:**
   - **Measured totals:** **`3.164 ms/step` (`23.6%` of step / `25.7%` active)** at `c=64` decode, **`4.660 ms/step` (`26.0%` of step / `28.3%` active)** at `c=128` decode, **`42.321 ms/step` (`33.8%` of step / `34.8%` active)** at `c=64` 2K extend, and `20.625 ms` (+ `~3.1 ms` retiles = `~41%`) in the 1K extend step (`split2_fwd`)!
   - **Root cause (verified from HLO):** Executed **81 times/step** (2 per layer + 1) as **13 separate unfused HLO ops** (`1,047` ops/step) over the 4-stream residual tensor `bf16[N, 4, 2048]` (`[N, 8192]`): low-rank projections (`line:226` `8192→256`, `line:228` `256→8192`+sigmoid, `line:246` `8192→4`), an unfused `as_strided` reshape (`line:232`) forcing `T(8,128) → T(4,128)` HBM retiling, standalone `f32[N,4,2048]` `rsqrt` broadcast (`line:92`), `convert_reduce_fusion` (`line:233`), `broadcast_multiply_fusion` (`line:248`), residual update (`line:94`), PLUS **161 unattributed HLO copies (`f32`/`bf16[N/8, 8, 4, 2048]`, `{3,2,1,0:T(4,128)} → {3,1,2,0:T(8,128)}`)** adding `0.63 ms` (c=64), `0.86 ms` (c=128), and `6.27 ms` (2K extend)!! Every sublayer round-trips the 4-stream state through HBM ~8–10 times instead of once in VMEM.
2. **Layer-2 PLE is HUGE in `c=64` 2K extend (`21.00 ms/step`, `16.8%` of step / `17.3%` active) and a pure-waste layout copy in decode (`0.14–0.40 ms`):**
   - **Extend root cause (verified from HLO):** For **only 2,048 active tokens** (`33.5 MB`), `qwen4_exp.py:1360–1450` broadcasts a **4.295 GB** zero tensor (`broadcast.29291: bf16[262144,8192]`, `1.660 ms`), scatters the 2,048 tokens into it (`scatter_fusion.5`, `1.127 ms`, **99.2% zeros!**), transposes all 4.295 GB `{2,1,0}→{2,0,1}` (`copy.105776`, `3.562 ms`), pads/merges the 9-token state into `bf16[128,8192,2057]` (`pad_maximum_fusion`, `3.650 ms`), runs the depthwise 1D conv over all 4.295 GB (`fusion.3093`, `3.628 ms`), transposes all 4.295 GB back (`copy.104452`, `3.623 ms`), and gathers the 2,048 active tokens back out (`qwen4_exp.py:1432`, `2.439 ms`) — **~400× above hardware SoL (`~0.05 ms` for 33.5 MB)!**
   - **Decode root cause (verified from HLO):** Layer-2 PLE compute itself is small in decode (`0.03 ms` c=1, `0.17 ms` c=64, `0.33 ms` c=128), **but** `Arg_44.1` (`ple_state_pool`: `bf16[1,1091,8192,9]` = **160.87 MB**) is retiled `{2,1,3,0} → {2,3,1,0}` and back on EVERY decode step (`copy.21604` + `copy.21084` = **`0.374 ms`** at c=64; `copy.24253` + `copy.23497` = **`0.397 ms`** at c=128; non-aliased `copy.761` = **`0.142 ms`** at c=1) — 2× larger than PLE compute itself!
3. **TP All-Reduce Collectives do NOT dominate decode (`6.1%–9.0%`) thanks to `twoshot_all_reduce_tp4`, but remain `6.9%` (`8.61 ms`) in 2K extend:**
   - Decode uses Pallas `twoshot_all_reduce_tp4` (`0.86 ms` c=1, `0.94 ms` c=64, `1.10 ms` c=128). Extend falls back to XLA `distributed_all_reduce` (`8.61 ms`).
4. **MoE non-GEMM overhead (`topk`/`sort`/`permute`/`combine`) & Post-Forward Logits All-Gather are major secondary bottlenecks:**
   - Even with `--moe-runner-backend pallas_tpu_fused_decode`, SGLang launches separate `topk.py`/`fused_moe_op.py` sorts, `sc_ragged_gather_v2` permute, 2× `gmm_v2`, and `dense_gather_reduce` combine. Non-GEMM MoE overhead consumes **`2.80 ms` (`34.6%` active) at c=1**, **`1.68 ms` (`13.6%` active) at c=64**, **`2.15 ms` (`13.1%` active) at c=128**, and **`14.74 ms` (`12.1%` active) at 2K extend**.
   - Post-forward full-vocab logits `all_gather` (`bf16[128, 248320]` = `63.6 MB` at `5.59%` roofline = `0.569 ms`) + `to_copy` (`0.242 ms`) + `argmax` (`0.143 ms`) consumes **`1.261 ms/step` (`7.0%`) at c=128** (`0.770 ms` / `5.7%` at c=64).
   - Meanwhile, `fused_conv1d_gdn_batched_b16_c1` (`1.909 ms` at c=128, `1.007 ms` at c=64) is **already running at ~76%–80% of v5p chip HBM roofline** (`2,091–2,209 GB/s` reading/writing `f32` recurrent state) — not a kernel efficiency defect unless recurrent state precision is reduced from `f32` to `bf16`.

### Question 4: Ranked Concrete Optimization Levers (Config/Code Wins & `tpu-kernel-development` Targets)

| Priority | Lever / Target | Route | Measured Cost (`c1` / `c64` / `c128` / `2K ext`) | Estimated Recoverable Headroom (Inferred) | Concrete Next Step |
|---:|---|---|---|---|---|
| **1** | **Fused Pallas/VMEM Hyper-Connections (`hyperconnection.py`)** | **`tpu-kernel-development`** | `1.09` / **`3.16`** / **`4.66`** / **`42.32 ms`** (`26%` c128 dec, `34%` 2K ext) | **`~2.2–3.5 ms/step`** dec (`18–20%`), **`~30–35 ms/step`** ext (`25–28%`) | Write a single fused Pallas kernel keeping `[tile_N, 4, 2048]` in VMEM for RMSNorm + low-rank mix + stream combine + residual update, eliminating ~8 HBM passes and 161 `T(4,128)→T(8,128)` retiles. |
| **2** | **Ragged/Packed Layer-2 PLE 1D Conv (`qwen4_exp.py:1360–1450`)** | **Code (`tpu-code-arm`)** | `0.03` / `0.17` / `0.33` / **`21.00 ms`** (`16.8%` 2K ext) | **`~20 ms/step`** in 2K extend (`~16%` prefill!) | Replace `[128, 2048, 8192]` (`4.295 GB`, 99.2% zero) dense scatter+conv+gather with packed/ragged 1D depthwise conv over `[num_tokens, 8192]` with sequence boundary masks. |
| **3** | **Fix `c=1` `sc_ragged_gather_v2` 512-row Padding Cliff (`ragged_gather_v2.py:267`)** | **Code / Kernel** | **`2.11 ms`** (`22.1%` c1) / `0.13` / `0.31` / `4.68 ms` | **`~1.9–2.0 ms/step`** at `c=1` (`~20%` c1 TPOT!) | Bypass SparseCore `sc_ragged_gather_v2` for `M <= 64` (direct TC gather from `bf16[2,2048]`) instead of padding to 512 rows and stalling SC `ep_wait_in` 10×. |
| **4** | **Fuse MoE Router/TopK/Permute/Combine (`fused_moe_op.py`, `dense_gather_reduce.py`)** | **`tpu-kernel-development` / Code** | `0.69` / **`1.68`** / **`2.15`** / **`14.74 ms`** (non-GEMM MoE) | **`~1.0–1.4 ms/step`** dec (`~8%`), **`~8–10 ms/step`** ext | Fuse topk/sort/permute into `gmm_v2` prologue and combine into `gmm_v2` down epilogue (or verify why `pallas_tpu_fused_decode` did not dispatch a fused single-kernel MoE path). |
| **5** | **Quick Code Win Bundle (Zero Kernel Risk):** (a) Pre-transpose `1M×64` mRoPE table (`-0.18 ms`), (b) Fix `ple_state_pool` `{2,3,1,0}` layout/alias (`-0.14–0.40 ms`), (c) Disable BF16 `fp4_kv_exact.py` hook (`-0.35–0.46 ms`), (d) Skip no-op `RPAm` in pure decode (`-0.11 ms`) | **Code / Config** | **`0.78`** / **`1.07`** / **`1.14`** / `1.98 ms` | **`~0.75–1.14 ms/step`** (`6.4–8.2%` across ALL decode batches!) | 4 targeted config/code fixes in `mrope.py`, `ple_state_pool.py`, `fp4_kv_exact.py`, and `batched_rpa/kernel.py`; immediately verifiable in 1 run. |
| **6** | **Local-Shard Argmax Before TP Gather (Post-Fwd Sampler)** | **Code** | `0.03` / **`0.49`** / **`0.95`** / `0.71 ms` | **`~0.45 ms`** (c64) / **`~0.90 ms`** (c128, `~5%`!) | Compute per-shard `(max_val, max_idx)` on each TP rank before 4-way all-gather (1 KB vs 63.6 MB full-vocab logits transfer + `to_copy`). |
| **7** | **Config/Precision Swaps:** (a) FP8 KV cache + W8A16/W8A8 MoE weights; (b) `twoshot_all_reduce_tp4` for extend; (c) A/B test `--attention-backend pallas_tpu_rpa_v3` | **Config (`tpu-sharding`)** | RPA `0.26–0.97 ms`; Ext AR `8.61 ms`; `gmm_v2` `2.16–2.30 ms` | RPA v3 `<5%` cap; FP8 weights+KV `~1.0–1.5 ms` dec; Ext AR `~3–4 ms` | Test `pallas_tpu_rpa_v3` as low-effort A/B (capped at `<5.4%`); prioritize FP8 weight/KV quantization and extend `twoshot_all_reduce` for higher gain. |

*Combined impact projection (inferred):* Applying Levers #1 + #4 + #5 + #6 targets reducing `c=128` decode from `17.95 ms` toward `~11–12 ms` (`~1.5–1.6×` decode speedup, approaching `~10,500–11,500 tok/s` pure decode), `c=64` decode from `13.42 ms` toward `~8.5–9.0 ms` (approaching the `7.606 ms` SoL floor), and `2K` extend from `125.3 ms` toward `~60–65 ms` (`~2×` faster prefill), pushing end-to-end `c=128` throughput well past `6,000+ tok/s` (`1,500+ tok/s/chip`).

## 6. Deterministic Roofline-Gap Attribution (`sol_analyzer --e2e_gaps`)

Ran `sol_analyzer --e2e_gaps` against `c64_extend` (`prefill`) and `c64_decode` (`decode`) with `sol_context` (`v5p=2x2x1`, `TP=4, DP=1, EP=1`, `ISL=1024, OSL=256, c=64, chunk_budget=2048, BF16`). Note `--allow_hlo_mismatch` was required because SGLang's decode path replaces standard XLA `all-reduce` with Pallas `twoshot_all_reduce_tp4`, causing the strict XLA collective check to report `hlo_check: prefill_ok=False, decode_ok=False`.

- **Artifact:** `~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/tpu-diagnostics/sglang_iter3/sol/sol_e2e_gaps.json`
- **Sharding:** `TP4xDP1·EP1xETP4` | **Modeled Coverage:** `50.42%` (`low_coverage_guard: true`, `unmodeled_upper_bound_pct: 49.58%`, `sol_violation_count: 18`)
- **Ceilings (`c=64`, `f_mix=0.129`):** `current_config_sol_tps = 6,291.0 tok/s`, `target_sol_tps = 11,447.4 tok/s`, `predicted_e2e_tps = 2,316.9 tok/s` (`36.8%` of current SoL / `20.2%` of target SoL; `T_mix = 125.03 ms` vs `24.85 ms` SoL; `T_dec = 13.07 ms` vs `7.95 ms` SoL).
- **Stopping Signal:** `continue_recommended = true`, `top_actionable_gap_key = moe_permute` (`4.12%` E2E), `top_decode_gap_key = moe_router_topk` (`2.98%` E2E), `recommended_route = code`, **`low_coverage_guard = true`**.
- **Why `low_coverage_guard` triggered (critical context):** Nearly half (`49.58%`) of E2E step time sits in `sol_analyzer`'s unmodeled/runtime lane (`U1 ovh_runtime = 29.18%`, `U2 ovh_unmodeled = 15.82%`, `U3 ovh_attn_misc = 4.55%`) — which our raw XProf + HLO analysis above **completely resolved**: it is overwhelmingly **Hyper-Connections (`25.7%–34.8%`)**, **Layer-2 PLE (`16.8%` in 2K extend + `3.0%` pool copy)**, **`twoshot_all_reduce_tp4` (`7.6%`)**, and **`fp4_kv_exact` / `mRoPE` copy (`4.5%`)**. Do NOT ignore the `low_coverage_guard`: Hyper-Connections and Layer-2 PLE are far larger than any single op inside `sol_analyzer`'s modeled 50.4% slice.

| Rank | Modeled Op Key | E2E Delta (ms) | E2E Delta (%) | Lever Hint | Route |
|---:|---|---:|---:|---|---|
| 1 | `moe_permute` | 1.134 | 4.12% | `fuse_permute_into_gmm_or_fastmoe` | `code` |
| 2 | `moe_combine` | 1.006 | 3.66% | `fuse_combine_into_gmm_down` | `code` |
| 3 | `gdn_in_norm` | 0.862 | 3.13% | `gemm_or_kernel` | `None` |
| 4 | `moe_router_topk` | 0.820 | 2.98% | `fastmoe_routing_patch` | `code` |
| 5 | `attn_qk_norm_rope` | 0.466 | 1.69% | `gemm_or_kernel` | `None` |
| 6 | `moe_gate_up` | 0.432 | 1.57% | `gmm_v2_tuning_or_ep` | `kernel` |
| 7 | `mlp_in_norm` | 0.416 | 1.51% | `gemm_or_kernel` | `None` |
| 8 | `gdn_prefill` | 0.410 | 1.49% | `pallas_kernel` | `kernel` |
| 9 | `moe_down` | 0.403 | 1.47% | `gmm_v2_tuning_or_ep` | `kernel` |
| 10 | `attn_core` | 0.274 | 1.00% | `pallas_kernel_or_k_eq_v_or_fp8kv` | `kernel` |
| 11 | `moe_out_comm` | 0.197 | 0.72% | `collective_overlap_or_sharding` | `code` |
| 12 | `gdn_recurrence` | 0.174 | 0.63% | `pallas_kernel` | `kernel` |

## 7. Top Operations: Provenance, Fusion Context & Custom-Call Shapes

Each trace below lists the top distinct hot ops plus every Pallas/Mosaic custom call (`get_hlo_stats` + `get_graph_viewer`). Complete machine-readable arrays (including every operand/output layout string) are returned in `traces[*].hot_ops`.

### sglang_iter3_c1_1k decode (`session_0`)

| Trace Name | HLO Op | Per-Call (µs) | Source (`file:line`) | Fusion | Fused With | Call Shapes (Custom Calls) |
|---|---|---:|---|---|---|---|
| `copy.154` | `copy` | 176.53 | `empty in trace` | `null` | — | — |
| `copy.761` | `copy` | 141.93 | `empty in trace` | `null` | — | — |
| `sc_ragged_gather_v2.call-done.29` | `call-done` | 58.48 | `sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267:11` | `null` | — | in: `s32[1]{0}, s32[1]{0}, bf16[2,2048]{1,0}, s32[512]{0}` → out: `bf16[512,2048]{1,0:T(8,128)(2,1)}` |
| `convert_reduce_fusion` | `fusion` | 20.54 | `empty in trace` | `convert_reduce_fusion` | broadcast, convert, multiply, reduce, reduce-precision | — |
| `twoshot_all_reduce_tp4.141` | `custom-call` | 15.16 | `sglang_tpu/kernels/twoshot_all_reduce.py:106:11` | `null` | — | in: `bf16[1,2048]{1,0:T(2,128)(2,1)}` → out: `bf16[1,2048]{1,0:T(2,128)(2,1)}` |
| `RPAd-p256-b8-q1-k1792.10` | `custom-call` | 13.99 | `sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112:11` | `null` | — | in: `s32[2]{0:T(128)}, s32[1]{0:T(128)S(6)}, s32[9]{0:T(128)}, s32[32768]{0:T(1024)}, … (19 ops)` → out: `bf16[1,1,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[7620,256,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `gmm_v2-g_256-m_8-k_2048-act_silu-n_128-tm_8-tk_2048-tn_128.55.lhs_ref` | `custom-call` | 11.66 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | — | in: `s32[256]{0:T(256)S(1)}, s32[1]{0:T(128)}, bf16[8,2048]{1,0:T(8,128)(2,1)}, bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}` → out: `bf16[8,128]{1,0:T(8,128)(2,1)}` |
| `RPAm-p256-b1-q1664-k1536.11` | `custom-call` | 11.04 | `sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112:11` | `null` | — | in: `s32[2]{0:T(128)}, s32[1]{0:T(128)S(6)}, s32[9]{0:T(128)}, s32[24576]{0:T(1024)}, … (19 ops)` → out: `bf16[1,1,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[7620,256,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `gmm_v2-g_256-m_8-k_128-act_None-n_2048-tm_8-tk_128-tn_2048.47` | `custom-call` | 10.08 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | — | in: `s32[256]{0:T(256)S(1)}, s32[1]{0:T(128)}, bf16[8,128]{1,0:T(8,128)(2,1)}, bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}` → out: `bf16[8,2048]{1,0:T(8,128)(2,1)}` |
| `index_put_.47` | `dynamic-update-slice` | 8.96 | `python/sglang/srt/models/qwen4_exp.py:1348:0` | `null` | — | — |
| `gather_fusion.44` | `fusion` | 8.14 | `sglang_tpu/hooks/qwen4_ngram_shift.py:26:0` | `gather_fusion.44` | and, broadcast, concatenate, custom-call, gather, reshape, shift-right-logical, transpose | — |
| `add_xor_fusion` | `fusion` | 7.05 | `python/sglang/srt/models/qwen4_exp.py:884:0` | `add_xor_fusion` | add, and, bitcast, broadcast, compare, iota, multiply, or… | — |
| `rpa_metadata_schedule.2` | `custom-call` | 6.84 | `sglang_tpu/attention/pallas/batched_rpa/schedule.py:1000:11` | `null` | — | in: `s32[2]{0:T(128)S(1)}, s32[1]{0:T(128)S(6)}, s32[3]{0:T(128)S(1)}` → out: `s32[24576]{0:T(1024)}, s32[24576]{0:T(1024)}, s32[24576]{0:T(1024)}, … (13 outs)` |
| `convert_reduce_fusion.11` | `fusion` | 6.82 | `empty in trace` | `convert_reduce_fusion.11` | broadcast, convert, multiply, reduce, reduce-precision | — |
| `convert_reduce_fusion.35` | `fusion` | 6.57 | `empty in trace` | `convert_reduce_fusion.35` | broadcast, convert, multiply, reduce, reduce-precision | — |
| `rsqrt.1554` | `broadcast` | 5.98 | `python/sglang/srt/layers/attention/native_torch/layernorm_gated.py:32:0` | `null` | — | — |
| `distributed_all_reduce.6` | `all-reduce` | 5.79 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | — | — |
| `broadcast_select_fusion.1` | `fusion` | 5.68 | `empty in trace` | `broadcast_select_fusion.1` | bitcast, broadcast, convert, dynamic-slice, maximum, pad, reduce-precision, select | — |
| `copy.159` | `copy` | 5.56 | `empty in trace` | `null` | — | — |
| `copy-start.335` | `copy-start` | 4.54 | `empty in trace` | `null` | — | — |
| `add_add_fusion` | `fusion` | 3.99 | `python/sglang/srt/layers/hyperconnection.py:251:0` | `add_add_fusion` | add, bitcast, broadcast, convert, divide, exponential, negate, reduce-precision | — |
| `convert_reduce_fusion.475` | `fusion` | 3.88 | `python/sglang/srt/layers/hyperconnection.py:233:0` | `convert_reduce_fusion.475` | add, broadcast, convert, multiply, reduce, reduce-precision | — |
| `sort_prefixfusion.3` | `fusion` | 3.81 | `python/sglang/srt/layers/moe/topk.py:1135:0` | `sort_prefixfusion.3` | slice, sort | — |
| `convert_reduce_fusion.45` | `fusion` | 3.73 | `empty in trace` | `convert_reduce_fusion.45` | broadcast, convert, multiply, reduce, reduce-precision | — |
| `fusion.4` | `fusion` | 3.62 | `python/sglang/srt/models/qwen4_exp.py:1353:0` | `fusion.4` | bitcast, broadcast, convert, dynamic-slice, maximum, pad, reduce-precision, select | — |
| `convert_reduce_fusion.86` | `fusion` | 3.38 | `empty in trace` | `convert_reduce_fusion.86` | broadcast, convert, multiply, reduce, reduce-precision | — |
| `convert_reduce_fusion.159` | `fusion` | 2.9 | `empty in trace` | `convert_reduce_fusion.159` | broadcast, convert, multiply, reduce, reduce-precision | — |
| `fused_conv1d_gdn_batched_b1_c1.30` | `custom-call` | 2.77 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817:15` | `null` | — | in: `s32[11]{0:T(128)S(1)}, bf16[1,1,2048]{2,1,0:T(2,128)(2,1)S(1)}, bf16[1,1,128]{2,1,0:T(2,128)(2,1)S(1)}, bf16[1,1,128]{2,1,0:T(2,128)(2,1)S(1)}, … (10 ops)` → out: `bf16[1,8,128]{2,1,0:T(8,128)(2,1)}, f32[1091,3,1,2048]{3,2,1,0:T(1,128)}, f32[1091,8,128,128]{3,2,1,0:T(8,128)}` |
| `convert_reduce_fusion.29` | `fusion` | 2.64 | `empty in trace` | `convert_reduce_fusion.29` | broadcast, convert, multiply, reduce, reduce-precision | — |
| `convert_reduce_fusion.398` | `fusion` | 2.62 | `empty in trace` | `convert_reduce_fusion.398` | broadcast, convert, multiply, reduce, reduce-precision | — |

### sglang_iter3_c64_1k extend (`session_0`)

| Trace Name | HLO Op | Per-Call (µs) | Source (`file:line`) | Fusion | Fused With | Call Shapes (Custom Calls) |
|---|---|---:|---|---|---|---|
| `pad_maximum_fusion` | `fusion` | 3650.48 | `python/sglang/srt/models/qwen4_exp.py:1361:0` | `pad_maximum_fusion` | convert, maximum, pad | — |
| `fusion.3093` | `fusion` | 3627.6 | `python/sglang/srt/models/qwen4_exp.py:1450:0` | `fusion.3093` | convolution, fusion | — |
| `copy.105776` | `copy` | 3561.98 | `python/sglang/srt/models/qwen4_exp.py:1360:0` | `null` | — | — |
| `copy.104452` | `copy` | 3560.25 | `python/sglang/srt/models/qwen4_exp.py:1450:0` | `null` | — | — |
| `broadcast.29291` | `broadcast` | 1660.11 | `empty in trace` | `null` | — | — |
| `scatter_fusion.5` | `fusion` | 1126.53 | `empty in trace` | `scatter_fusion.5` | reshape, scatter, transpose | — |
| `gather_offload_async_done.2` | `call-done` | 787.87 | `python/sglang/srt/layers/quantization/unquant.py:919:0` | `null` | — | — |
| `reshape.17849` | `reshape` | 358.29 | `python/sglang/srt/models/qwen4_exp.py:1432:0` | `null` | — | — |
| `fusion.1` | `fusion` | 310.52 | `python/sglang/srt/models/qwen4_exp.py:1432:0` | `fusion.1` | broadcast, clamp, iota, or, shift-left | — |
| `gmm_v2-g_256-m_16384-k_2048-act_silu-n_128-tm_128-tk_2048-tn_128.79.lhs_ref` | `custom-call` | 299.32 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | — | in: `s32[256]{0:T(256)S(1)}, s32[1]{0:T(128)}, bf16[16384,2048]{1,0:T(8,128)(2,1)}, bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}` → out: `bf16[16384,128]{1,0:T(8,128)(2,1)}` |
| `copy.105777` | `copy` | 280.09 | `empty in trace` | `null` | — | — |
| `gmm_v2-g_256-m_16384-k_128-act_None-n_2048-tm_128-tk_128-tn_2048.40` | `custom-call` | 243.28 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | — | in: `s32[256]{0:T(256)S(1)}, s32[1]{0:T(128)}, bf16[16384,128]{1,0:T(8,128)(2,1)S(1)}, bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}` → out: `bf16[16384,2048]{1,0:T(8,128)(2,1)}` |
| `all-reduce.81` | `all-reduce` | 216.88 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | — | — |
| `fusion.83` | `fusion` | 210.44 | `python/sglang/srt/models/qwen4_exp.py:640:0` | `fusion.83` | add, broadcast, convert, multiply, reduce, reduce-precision | — |
| `copy.105136` | `copy` | 196.01 | `empty in trace` | `null` | — | — |
| `copy.104480` | `copy` | 176.41 | `empty in trace` | `null` | — | — |
| `convert_multiply_fusion.203` | `fusion` | 159.51 | `python/sglang/srt/layers/quantization/unquant.py:1036:0` | `convert_multiply_fusion.203` | convert, convolution, fusion, multiply | — |
| `RPAm-p256-b1-q1664-k1536.10` | `custom-call` | 155.39 | `sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112:11` | `null` | — | in: `s32[129]{0:T(256)}, s32[128]{0:T(128)}, s32[1152]{0:T(1024)}, s32[24576]{0:T(1024)}, … (19 ops)` → out: `bf16[1,2048,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[7620,256,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `convert_reduce_fusion.76` | `fusion` | 132.57 | `python/sglang/srt/layers/hyperconnection.py:233:0` | `convert_reduce_fusion.76` | add, broadcast, convert, multiply, reduce, reduce-precision | — |
| `copy.104450` | `copy` | 127.66 | `python/sglang/srt/models/qwen4_exp.py:1432:0` | `null` | — | — |
| `sc_ragged_gather_v2.call-done.9.lhs_ref` | `call-done` | 127.52 | `sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267:11` | `null` | — | in: `s32[1]{0}, s32[1]{0}, bf16[2048,2048]{1,0}, s32[16384]{0}` → out: `bf16[16384,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c128.41` | `custom-call` | 117.18 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817:15` | `null` | — | in: `s32[10881]{0:T(1024)S(1)}, f32[2048,1,2048]{2,1,0:T(1,128)}, f32[2048,1,128]{2,1,0:T(1,128)}, f32[2048,1,128]{2,1,0:T(1,128)}, … (10 ops)` → out: `bf16[2048,8,128]{2,1,0:T(8,128)(2,1)}, f32[1091,3,1,2048]{3,2,1,0:T(1,128)}, f32[1091,8,128,128]{3,2,1,0:T(8,128)}` |
| `distributed_all_reduce.496` | `all-reduce` | 115.69 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | — | — |
| `fusion.84` | `fusion` | 105.06 | `python/sglang/srt/layers/hyperconnection.py:90:0` | `fusion.84` | add, broadcast, convert, divide, exponential, multiply, negate, reduce… | — |
| `fusion.170` | `fusion` | 84.61 | `python/sglang/srt/layers/hyperconnection.py:94:0` | `fusion.170` | add, broadcast, convert, divide, exponential, multiply, negate, reduce-precision… | — |
| `as_strided.16322` | `reshape` | 70.77 | `python/sglang/srt/layers/hyperconnection.py:232:0` | `null` | — | — |
| `fusion.761` | `fusion` | 69.52 | `python/sglang/srt/layers/quantization/unquant.py:1036:0` | `fusion.761` | convolution, fusion | — |
| `add_bitcast_fusion.1` | `fusion` | 64.53 | `python/sglang/srt/models/qwen4_exp.py:894:0` | `add_bitcast_fusion.1` | add, and, bitcast, bitcast-convert, broadcast, compare, or, select… | — |
| `reshape.16922` | `reshape` | 62.8 | `python/sglang/srt/models/qwen4_exp.py:1450:0` | `null` | — | — |
| `pow.313` | `reshape` | 61.09 | `python/sglang/srt/models/qwen4_exp.py:640:0` | `null` | — | — |
| `RPAd-p256-b8-q1-k1792.18` | `custom-call` | 7.46 | `sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112:11` | `null` | — | in: `s32[129]{0:T(256)}, s32[128]{0:T(128)}, s32[1152]{0:T(1024)}, s32[32768]{0:T(1024)}, … (19 ops)` → out: `bf16[1,2048,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[7620,256,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `rpa_metadata_schedule.2` | `custom-call` | 7.34 | `sglang_tpu/attention/pallas/batched_rpa/schedule.py:1000:11` | `null` | — | in: `s32[129]{0:T(256)S(1)}, s32[128]{0:T(128)S(1)}, s32[3]{0:T(128)S(1)}` → out: `s32[24576]{0:T(1024)}, s32[24576]{0:T(1024)}, s32[24576]{0:T(1024)}, … (13 outs)` |
| `sc_ragged_gather_v2.call-done.lhs_ref` | `call-done` | 0.18 | `sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267:11` | `null` | — | in: `s32[1]{0}, s32[1]{0}, bf16[2048,2048]{1,0}, s32[16384]{0}` → out: `bf16[16384,2048]{1,0:T(8,128)(2,1)}` |

### sglang_iter3_c64_1k decode (`session_0`)

| Trace Name | HLO Op | Per-Call (µs) | Source (`file:line`) | Fusion | Fused With | Call Shapes (Custom Calls) |
|---|---|---:|---|---|---|---|
| `copy.21604` | `copy` | 190.96 | `empty in trace` | `null` | — | — |
| `copy.21084` | `copy` | 183.49 | `empty in trace` | `null` | — | — |
| `copy.20411` | `copy` | 176.32 | `empty in trace` | `null` | — | — |
| `RPAd-p256-b8-q1-k1792.16` | `custom-call` | 47.47 | `sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112:11` | `null` | — | in: `s32[65]{0:T(128)}, s32[64]{0:T(128)}, s32[576]{0:T(1024)}, s32[32768]{0:T(1024)}, … (19 ops)` → out: `bf16[1,64,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[7620,256,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `scatter_fusion.2` | `fusion` | 46.19 | `python/sglang/srt/models/qwen4_exp.py:1348:0` | `scatter_fusion.2` | reshape, scatter, transpose | — |
| `gmm_v2-g_256-m_512-k_2048-act_silu-n_128-tm_128-tk_2048-tn_128.76.lhs_ref` | `custom-call` | 40.4 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | — | in: `s32[256]{0:T(256)S(1)}, s32[1]{0:T(128)}, bf16[512,2048]{1,0:T(8,128)(2,1)}, bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}` → out: `bf16[512,128]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b8_c1.49` | `custom-call` | 34.49 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817:15` | `null` | — | in: `s32[641]{0:T(1024)S(1)}, bf16[64,1,2048]{2,1,0:T(2,128)(2,1)}, bf16[64,1,128]{2,1,0:T(2,128)(2,1)}, bf16[64,1,128]{2,1,0:T(2,128)(2,1)}, … (10 ops)` → out: `bf16[64,8,128]{2,1,0:T(8,128)(2,1)}, f32[1091,3,1,2048]{3,2,1,0:T(1,128)}, f32[1091,8,128,128]{3,2,1,0:T(8,128)}` |
| `gather_fusion.5` | `fusion` | 31.62 | `python/sglang/srt/layers/quantization/unquant.py:919:0` | `gather_fusion.5` | custom-call, gather, reshape, slice, transpose | — |
| `gmm_v2-g_256-m_512-k_128-act_None-n_2048-tm_128-tk_128-tn_2048.76` | `custom-call` | 28.74 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | — | in: `s32[256]{0:T(256)S(1)}, s32[1]{0:T(128)}, bf16[512,128]{1,0:T(8,128)(2,1)}, bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}` → out: `bf16[512,2048]{1,0:T(8,128)(2,1)}` |
| `rpa_metadata_schedule.3` | `custom-call` | 15.07 | `sglang_tpu/attention/pallas/batched_rpa/schedule.py:1000:11` | `null` | — | in: `s32[65]{0:T(128)S(1)}, s32[64]{0:T(128)S(1)}, s32[3]{0:T(128)S(1)}` → out: `s32[32768]{0:T(1024)}, s32[32768]{0:T(1024)}, s32[32768]{0:T(1024)}, … (13 outs)` |
| `twoshot_all_reduce_tp4.133` | `custom-call` | 13.35 | `sglang_tpu/kernels/twoshot_all_reduce.py:106:11` | `null` | — | in: `bf16[64,2048]{1,0:T(8,128)(2,1)}` → out: `bf16[64,2048]{1,0:T(8,128)(2,1)}` |
| `copy.20377` | `copy` | 11.97 | `python/sglang/srt/models/qwen4_exp.py:1326:0` | `null` | — | — |
| `RPAm-p256-b1-q1664-k1536.14` | `custom-call` | 11.0 | `sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112:11` | `null` | — | in: `s32[65]{0:T(128)}, s32[64]{0:T(128)}, s32[576]{0:T(1024)}, s32[24576]{0:T(1024)}, … (19 ops)` → out: `bf16[1,64,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[7620,256,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `copy.20378` | `copy` | 9.92 | `python/sglang/srt/models/qwen4_exp.py:1348:0` | `null` | — | — |
| `distributed_all_reduce.6` | `all-reduce` | 8.66 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | — | — |
| `copy.20353` | `copy` | 8.27 | `sglang_tpu/hooks/qwen4_ngram_shift.py:26:0` | `null` | — | — |
| `fusion.87` | `fusion` | 8.06 | `python/sglang/srt/layers/hyperconnection.py:90:0` | `fusion.87` | add, broadcast, convert, divide, exponential, multiply, negate, reduce… | — |
| `add_xor_fusion` | `fusion` | 7.94 | `python/sglang/srt/models/qwen4_exp.py:884:0` | `add_xor_fusion` | add, and, broadcast, compare, multiply, or, pad, select… | — |
| `convert_multiply_fusion.205` | `fusion` | 7.59 | `python/sglang/srt/layers/quantization/unquant.py:1036:0` | `convert_multiply_fusion.205` | convert, convolution, fusion, multiply | — |
| `convert_reduce_fusion.28` | `fusion` | 7.32 | `python/sglang/srt/layers/hyperconnection.py:233:0` | `convert_reduce_fusion.28` | add, broadcast, convert, multiply, reduce, reduce-precision | — |
| `fusion.423` | `fusion` | 6.68 | `python/sglang/srt/models/qwen4_exp.py:1339:0` | `fusion.423` | convert, convolution, fusion | — |
| `copy.21432` | `copy` | 6.46 | `empty in trace` | `null` | — | — |
| `fusion.1288` | `fusion` | 5.92 | `python/sglang/srt/layers/moe/topk.py:1153:0` | `fusion.1288` | broadcast, convert, exponential, multiply, subtract | — |
| `copy-done.650` | `copy-done` | 5.17 | `empty in trace` | `null` | — | — |
| `sort_prefixfusion.26` | `fusion` | 5.12 | `python/sglang/srt/layers/moe/topk.py:1135:0` | `sort_prefixfusion.26` | slice, sort | — |
| `divide_convert_fusion.80` | `fusion` | 4.95 | `python/sglang/srt/layers/hyperconnection.py:228:0` | `divide_convert_fusion.80` | add, broadcast, convert, convolution, divide, exponential, fusion, negate | — |
| `as_strided.1585` | `reshape` | 4.49 | `python/sglang/srt/layers/hyperconnection.py:232:0` | `null` | — | — |
| `reshape.43463` | `reshape` | 4.41 | `python/sglang/srt/models/qwen4_exp.py:1354:0` | `null` | — | — |
| `pow.629` | `reshape` | 4.36 | `python/sglang/srt/models/qwen4_exp.py:640:0` | `null` | — | — |
| `fusion.727.x_ref` | `fusion` | 4.32 | `python/sglang/srt/layers/quantization/unquant.py:1036:0` | `fusion.727.x_ref` | convolution, fusion | — |
| `sc_ragged_gather_v2.call-done.33.lhs_ref` | `call-done` | 3.72 | `sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267:11` | `null` | — | in: `s32[1]{0}, s32[1]{0}, bf16[64,2048]{1,0}, s32[512]{0}` → out: `bf16[512,2048]{1,0:T(8,128)(2,1)}` |
| `sc_ragged_gather_v2.call-done.lhs_ref` | `call-done` | 0.19 | `sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267:11` | `null` | — | in: `s32[1]{0}, s32[1]{0}, bf16[64,2048]{1,0}, s32[512]{0}` → out: `bf16[512,2048]{1,0:T(8,128)(2,1)}` |

### sglang_iter3_c128_1k decode (`session_0`)

| Trace Name | HLO Op | Per-Call (µs) | Source (`file:line`) | Fusion | Fused With | Call Shapes (Custom Calls) |
|---|---|---:|---|---|---|---|
| `copy.24253` | `copy` | 212.92 | `empty in trace` | `null` | — | — |
| `copy.23497` | `copy` | 183.78 | `empty in trace` | `null` | — | — |
| `copy.22797` | `copy` | 176.17 | `empty in trace` | `null` | — | — |
| `scatter_fusion.2` | `fusion` | 88.77 | `python/sglang/srt/models/qwen4_exp.py:1348:0` | `scatter_fusion.2` | reshape, scatter, transpose | — |
| `RPAd-p256-b8-q1-k1792.14` | `custom-call` | 81.84 | `sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112:11` | `null` | — | in: `s32[129]{0:T(256)}, s32[128]{0:T(128)}, s32[1152]{0:T(1024)}, s32[32768]{0:T(1024)}, … (19 ops)` → out: `bf16[1,128,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[7620,256,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b16_c1.32` | `custom-call` | 64.26 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817:15` | `null` | — | in: `s32[1281]{0:T(1024)S(1)}, bf16[128,1,2048]{2,1,0:T(2,128)(2,1)}, bf16[128,1,128]{2,1,0:T(2,128)(2,1)}, bf16[128,1,128]{2,1,0:T(2,128)(2,1)}, … (10 ops)` → out: `bf16[128,8,128]{2,1,0:T(8,128)(2,1)}, f32[1091,3,1,2048]{3,2,1,0:T(1,128)}, f32[1091,8,128,128]{3,2,1,0:T(8,128)}` |
| `gather_offload_async_done` | `call-done` | 61.68 | `python/sglang/srt/layers/quantization/unquant.py:919:0` | `null` | — | — |
| `gmm_v2-g_256-m_1024-k_2048-act_silu-n_128-tm_128-tk_2048-tn_128.68.lhs_ref` | `custom-call` | 40.6 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | — | in: `s32[256]{0:T(256)S(1)}, s32[1]{0:T(128)}, bf16[1024,2048]{1,0:T(8,128)(2,1)}, bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}` → out: `bf16[1024,128]{1,0:T(8,128)(2,1)}` |
| `gather_fusion.4` | `fusion` | 32.65 | `python/sglang/srt/models/qwen4_exp.py:1326:0` | `gather_fusion.4` | custom-call, gather, reshape, slice, transpose | — |
| `gmm_v2-g_256-m_1024-k_128-act_None-n_2048-tm_128-tk_128-tn_2048.74` | `custom-call` | 32.29 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | — | in: `s32[256]{0:T(256)S(1)}, s32[1]{0:T(128)}, bf16[1024,128]{1,0:T(8,128)(2,1)}, bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}` → out: `bf16[1024,2048]{1,0:T(8,128)(2,1)}` |
| `rpa_metadata_schedule.3` | `custom-call` | 24.36 | `sglang_tpu/attention/pallas/batched_rpa/schedule.py:1000:11` | `null` | — | in: `s32[129]{0:T(256)S(1)}, s32[128]{0:T(128)S(1)}, s32[3]{0:T(128)S(1)}` → out: `s32[32768]{0:T(1024)}, s32[32768]{0:T(1024)}, s32[32768]{0:T(1024)}, … (13 outs)` |
| `copy.22762` | `copy` | 23.89 | `python/sglang/srt/models/qwen4_exp.py:1326:0` | `null` | — | — |
| `copy.22763` | `copy` | 17.29 | `python/sglang/srt/models/qwen4_exp.py:1348:0` | `null` | — | — |
| `fusion.87` | `fusion` | 14.88 | `python/sglang/srt/layers/hyperconnection.py:90:0` | `fusion.87` | add, broadcast, convert, divide, exponential, multiply, negate, reduce… | — |
| `twoshot_all_reduce_tp4.151` | `custom-call` | 14.61 | `sglang_tpu/kernels/twoshot_all_reduce.py:106:11` | `null` | — | in: `bf16[128,2048]{1,0:T(8,128)(2,1)}` → out: `bf16[128,2048]{1,0:T(8,128)(2,1)}` |
| `distributed_all_reduce.6` | `all-reduce` | 14.08 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | — | — |
| `fusion.423` | `fusion` | 11.65 | `python/sglang/srt/models/qwen4_exp.py:1339:0` | `fusion.423` | convert, convolution, fusion | — |
| `convert_multiply_fusion.205` | `fusion` | 11.36 | `python/sglang/srt/layers/quantization/unquant.py:1036:0` | `convert_multiply_fusion.205` | convert, convolution, fusion, multiply | — |
| `RPAm-p256-b1-q1664-k1536.18` | `custom-call` | 10.91 | `sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112:11` | `null` | — | in: `s32[129]{0:T(256)}, s32[128]{0:T(128)}, s32[1152]{0:T(1024)}, s32[24576]{0:T(1024)}, … (19 ops)` → out: `bf16[1,128,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[7620,256,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `fusion.79` | `fusion` | 10.45 | `sglang_tpu/moe/pallas/sparse_core/dense_gather_reduce.py:261:10` | `fusion.79` | bitcast, broadcast, convert, multiply, reduce, select | — |
| `convert_reduce_fusion.36` | `fusion` | 10.27 | `python/sglang/srt/layers/hyperconnection.py:233:0` | `convert_reduce_fusion.36` | add, broadcast, convert, multiply, reduce, reduce-precision | — |
| `pad_maximum_fusion` | `fusion` | 8.86 | `python/sglang/srt/models/qwen4_exp.py:1348:0` | `pad_maximum_fusion` | convert, maximum, pad | — |
| `sc_ragged_gather_v2.call-done.6.lhs_ref` | `call-done` | 8.73 | `sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267:11` | `null` | — | in: `s32[1]{0}, s32[1]{0}, bf16[128,2048]{1,0}, s32[1024]{0}` → out: `bf16[1024,2048]{1,0:T(8,128)(2,1)}` |
| `copy.23961` | `copy` | 8.39 | `empty in trace` | `null` | — | — |
| `fusion.85` | `fusion` | 7.22 | `python/sglang/srt/models/qwen4_exp.py:640:0` | `fusion.85` | add, broadcast, convert, multiply, reduce, reduce-precision | — |
| `as_strided.175` | `reshape` | 6.55 | `python/sglang/srt/layers/hyperconnection.py:232:0` | `null` | — | — |
| `reshape.43463` | `reshape` | 6.46 | `python/sglang/srt/models/qwen4_exp.py:1354:0` | `null` | — | — |
| `pow.629` | `reshape` | 6.01 | `python/sglang/srt/models/qwen4_exp.py:640:0` | `null` | — | — |
| `copy.23216` | `copy` | 5.94 | `python/sglang/srt/layers/hyperconnection.py:245:0` | `null` | — | — |
| `divide_convert_fusion.36` | `fusion` | 5.7 | `python/sglang/srt/layers/hyperconnection.py:228:0` | `divide_convert_fusion.36` | add, broadcast, convert, convolution, divide, exponential, fusion, negate | — |
| `sc_ragged_gather_v2.call-done.lhs_ref` | `call-done` | 0.19 | `sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267:11` | `null` | — | in: `s32[1]{0}, s32[1]{0}, bf16[128,2048]{1,0}, s32[1024]{0}` → out: `bf16[1024,2048]{1,0:T(8,128)(2,1)}` |

## 8. Saved Raw Tool Outputs

All raw XProf JSONs, Events DB queries, HLO graph references, and `sol_analyzer` outputs are saved under `~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/tpu-diagnostics/sglang_iter3/`:
- `c1_decode/`, `c64_extend/`, `c64_decode/`, `c128_decode/` (each containing `get_kpi_metrics.json`, `get_overview.json`, `get_roofline_model.json`, `get_step_trace.json`, `get_top_hlo_ops.json`, `get_hlo_stats.json`, `get_hlo_stats_rank0_all.json`, `get_hlo_op_profile.json`, `get_kernel_stats.json`, `get_kernel_utilization_rank0.json`, `get_memory_profile_rank0.json`, `get_llo_analysis.json`, `analyze_async_overlap_rank0.json`, `graph_viewer_main.json`, `events_db_info_rank{0..3}.json`, `step_active_breakdown_tpu0.json`)
- `sol/sol_e2e_gaps.json` (and refreshed `artifacts/e2e_gap_closure.{json,md}`)
- `complete_subsystem_tables_v2.json`, `hot_ops_clean.json`, `profiling_result.json`
