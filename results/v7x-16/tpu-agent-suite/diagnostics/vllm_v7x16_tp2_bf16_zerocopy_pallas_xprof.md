# XProf 3-Phase Diagnostic Report: Qwen4-35B-A3B on TPU v7x (TP=2, EP=2, BF16, Pallas QSA Sub-Page Opt)

- **XProf Version:** `xprof 2.24.4` (`<XPROF_VENV>/bin/python -m xprof.cli.xprof_cli`)
- **Hardware & Serving Config (from request + trace metadata):** 1 TPU v7x chip (2 TensorCores: `/device:TPU:0`, `/device:TPU:1`; 4 SparseCores; 3,433 GiB/s peak HBM BW, 1,028,750 GFLOP/s peak compute, 279.085 FLOP/byte HBM ridge point), TP=2, EP=2, BF16 weights, `--enable-hc-sp --block-size 512 --enable-prefix-caching --max-num-seqs 128`, stock v7x SparseCore `ple_state.py` + `tpu_pallas_qsa_subpage_compact.patch`.
- **Run Artifact Root:** `~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/`
- **Note on Container Kernel Source Tracing:** The request supplied standalone `.xplane.pb` traces (no running `server` job for `introspect_kernel.py`). The container paths reported in HLO metadata (`/workspace/vllm-torchtpu/src/vllm_torchtpu/...`) are not mounted on this host, so `hot_ops[].source` records the exact HLO metadata `file:line` verbatim while `source_file` is omitted rather than guessed.

---

## 1. Executive Summary (Measured vs. Inferred)

### Measured Headline Findings

| Trace | Actual Captured Workload (`ModelForward` host annotation) | Compiled HLO Bucket (Program ID) | Steady-State Fwd Time on `TPU:1` (ms/step) | Active HLO Self-Time (ms/core-step) | Hardware Counters (`get_kernel_utilization`: MXU / HBM / VPU) | #1 Bottleneck (Measured Share of Active HLO Self-Time) |
|---|---|---|---:|---:|---|---|
| **`decode_c16`** | Pure decode: `16 reqs, 16 toks`, `kv_len` min 650 / avg 661–665 | `16` tokens (`14407149235750972024`) | **9.970 p50** (9.880–10.041) | **10.038** | 0.73% MXU / 16.18% HBM / 3.41% VPU | **`ple_state.py:74` + `pad_maximum_fusion` + `ple_state.py:186`**: **2.545 ms/step (25.35%)** (2.179 ms/step full-pool 1.76 GB `mini-gather-slice` copy!) |
| **`decode_c256`** | **Mixed chunked prefill + decode** (NOT pure decode!): `113–118 reqs, 8,192 toks`, `kv_len` min 0 / avg 451–538 | `8,192` tokens (`14486256212094458404`) | **222.666 p50** (222.197–223.203) | **223.130** | 12.32% MXU / 30.74% HBM / 17.59% VPU | **`hyperconnection.py`** (40 layers @ 8K toks): **62.366 ms/step (27.95%)**; #2 **`layers/ple.py:199` SparseCore `gather_offload_async_done`**: **48.450 ms/step (21.71%)** |
| **`prefill_32k`** | 32K chunked prefill + 2–3 concurrent 32K decode reqs: `3–4 reqs, 8,192 toks`, `kv_len` max 32,983–32,987 | `8,192` tokens (`14486256212094458404`) | **615.220 p50** (avg 625.695; range 351.891–929.813) | **626.514** | 9.97% MXU / 12.21% HBM / 15.29% VPU | **`qsa_prefill_fused`** (`qsa.py:1420`, 20 calls/step): **388.649 ms/step (62.03% active / 61.68% total)**, reaching **666.93 ms (71.7%)** on chunk 4 |

### Direct Answers to the Three Diagnostic Questions

1. **Where does the remaining +1.58 ms/step decode overhead at c=1 / c=16 come from?**
   - **Measured in `decode_c16` (16 reqs, 16 toks, `kv_len` 650–665 < 2,048 sparse threshold `topk_blocks = 512`):**
     - **Total `qsa.py` self-time is only `0.292 ms/step` (2.90% of active step time)** across all 10 QSA layers:
       - `_pallas_update_index_pool`: **`0.245 ms/step`** (`qsa_gather_prior_raw` `0.1622 ms/step` [10 layers × 16.2 µs, output padded to `bf16[128,8,128]` = `max_num_seqs` even at `c=16`/`c=1`], `qsa_write_index_pool_small` `0.0537 ms/step` [10 layers × 5.4 µs], pooling/gather/norm fusions at `qsa.py:482–493` `0.029 ms/step`).
       - `index_q` prep (`qsa.py:2762–2776`): **`0.033 ms/step`**.
       - **Virtual 2× sub-page table doubling (`qsa.py:2131–2133`)**: **`0.0074 ms/step` (7.4 µs/step)** — negligible.
       - **Scatter / compaction (`qsa.py:2310, 2314, 2329`)**: **`0.000 ms/step`** — skipped completely because `((positions + 1) // 4) <= 512` (`topk_blocks = 512`, i.e., 2,048 tokens), so `lax.cond` (`qsa.py:2395`, `0.1 µs/step`) takes the dense branch.
       - **Zero-copy buffer donation**: **100% preserved** (`20/20` pool-sized `bf16[1578,1088,1,2,256]` parameters are aliased in `input_output_alias`; zero full-pool copies on `main_pool` or `index_pool`).
       - **Host critical path at c=16**: **0.008 ms** steady-state inter-step gap on device (steps 2–5); the 24.0 ms idle spike on `TPU:0` step 1 is a one-time profiler-start `barrier-cores` skew waiting for `TPU:1`.
     - **Where the multi-millisecond decode costs actually live in `decode_c16`:**
       1. **`ple_state.py:74` (`read_states`) + XLA-generated `pad_maximum_fusion`: `2.179 ms/step` (21.71% of active time; `2.545 ms/step` = 25.35% including `ple_state.py:186` `while.43` `write_states`)** — **BATCH-SIZE INDEPENDENT** (`c=1` pays the same ~2.18 ms/step!). Because `ple_state.py:74` gathers `pool[page_ids]` across the full `1088`-token page before slicing `[:73728]` (144 tokens = 13.2% of a page), XLA's `mini-gather-slice` splits the entire 1.76 GB pool (`bf16[1578,1088,1,2,256]`) into two full-pool copies (`slice_bitcast_fusion` `[1578,640,2,256]` = `0.8085 ms` + `slice_bitcast_fusion.1` `[1578,448,2,256]` = `0.6392 ms`, **3.52 GB HBM traffic/step**), gathers 128 blocks from each (`gather_fusion.63/64` = `0.2813 ms`), and recombines them in `pad_maximum_fusion` (`0.4496 ms`, 348 KB static LLO spills), only for `slice.932` (`0.012 ms`) to discard 86.8% of the result.
       2. **`RPAd-p_1088-bq_1_1-bkv_17408_17408` (`ragged_paged_attention/v3/kernel.py:1916`): `1.100 ms/step` (10.96%, 110.0 µs/layer × 10 layers)** — uses `bkv = 17,408` (16 pages) on `kv_len = 663` (< 1 page); static LLO analysis (`static_modelled_schedule`) reveals **5.68 MB of register spills (`2,400` spill + `2,408` fill bundles out of `12,885` = 37.3% spill/fill bundles, `VREG=66`)**.
       3. **`fused_conv1d_gdn_batched_b4_c1` (`gdn/v3/wrapper.py:780`): `0.561 ms/step` (5.59%, 30 layers)** — static LLO analysis reveals **1.90 MB of register spills (`1,490` spill + `1,514` fill bundles out of `8,055` = 37.3% spill/fill bundles, `VREG=67`)**, plus `fused_conv1d_gdn_per_seq_b1_c16` (`0.082 ms/step`) executing alongside it.
   - **Inferred comparison against reported `5.86 ms` stock QSA baseline (stock QSA trace was not provided):**
     - Because `qsa.py` itself totals only **`0.292 ms/step`** in `decode_c16` (and sub-page doubling is `7.4 µs`, scatter/compaction is `0 µs`, buffer donation is intact), the Pallas QSA kernels themselves **cannot** directly account for `+1.58 ms/step`. At most ~`0.16–0.29 ms/step` (principally `qsa_gather_prior_raw`'s 128-row gather + launch overhead if stock QSA's `_update_index_pool` was cheaper) comes directly from `qsa.py`.
     - The remaining `~1.3+ ms/step` delta versus stock QSA (`5.86 ms → 7.44 ms` at `c=1`) must arise from either (a) a difference in `ple_state.py:74` (`2.179 ms/step` batch-independent full-pool `mini-gather-slice` if stock QSA avoided the `640+448` split), (b) XLA compiler scheduling / VMEM / layout / spill side-effects on `RPAd` (`1.100 ms/step`) or `GDN`/`MoE` caused by compiling `qsa_decode_fused`/`qsa_prefill_fused` into the graph, or (c) `c=1` bucket-specific behavior not present in `decode_c16`. Capturing a matched `decode_c1`/`decode_c16` trace of stock QSA for `xprof diff_session` would isolate the exact delta, while fixing **`ple_state.py:74`** (slice `pool[:, :144, ...]` before gathering) immediately reclaims **~2.0–2.1 ms/step** across **all** decode batch sizes (`c=1`, `c=16`, `c=64`).

2. **Is Pallas QSA active and dominating/accelerating `prefill_32k`?**
   - **Measured: YES — definitively active and the #1 dominant op in `prefill_32k`.**
   - `qsa_prefill_fused` (`qsa.py:1420`) runs **20 times per 8,192-token forward step** (2 calls per QSA layer × 10 QSA layers) and consumes **`388.649 ms/step` (`61.68%` of total device time / `62.03%` of active HLO self-time)**, scaling linearly with KV context from **`132.48 ms` (37.6%)** on early chunk 0 (`351.89 ms` step) to **`666.93 ms` (71.7%)** on chunk 4 (`929.81 ms` step). The 4 chunked prefill steps (`415.3 + 615.2 + 816.3 + 929.8 = 2,776.6 ms`) match the measured 32K `c=1` TTFT of `2.95 s`.
   - **Root cause of remaining `qsa_prefill_fused` cost (major optimization opportunity):** HLO inspection proves `fusion.5492` slices Q (`bf16[8192,8,256]`) into two 4-head halves (`[0:4]` and `[4:8]`) and invokes `qsa_prefill_fused` **twice per layer** (`bf16[64,4,128,256]` each) with identical `index_q`, `pos_ref`, `vis_ref`, `pk_main_hbm` (`bf16[244,128,128]`), `pk_tail`, and `main_pool_hbm` — **duplicating all pooled-key scoring, top-k block selection, and KV gathers 2× per layer**. Static LLO analysis of `qsa_prefill_fused.168` (`static_modelled_schedule`) shows **39.7% vector + 21.1% load/store + 18.2% crosslane** (`COMBINE_LOW`, `MULTI_SUBLANE_ROTATE_TZ`) vs only **8.4% matrix** instructions, with `94.2 KB` spills (`VREG=64`), and measured hardware counters in `prefill_32k` read only **9.97% MXU / 12.21% HBM BW / 15.29% VPU**.
   - `qsa_decode_fused` (`qsa.py:2017`) is also active in `prefill_32k` for the 2–3 concurrent 32K decode sequences (`2.035 ms/step`, `0.32%`), using the patch's compacted path (`compact_k = 128`, `bf16[128,8,256]`; compaction `sort` + `gather` + `scatter` costs `0.302 ms/step`).

3. **What remaining bottlenecks exist in `decode_c16`, `decode_c256`, and `prefill_32k` on TPU v7x?**
   - **`decode_c16` (`10.038 ms/core-step`):** (1) `ple_state.py:74` + `pad_maximum_fusion` + `ple_state.py:186` (**25.35%**, `2.545 ms/step`); (2) `moe.py` (**23.66%**, `2.375 ms/step`, led by `routing_gmm` `1.419 ms/step` + exposed `reduce-scatter` `0.233 ms/step`); (3) `RPAd-bkv17408` (**11.42%**, `1.147 ms/step`, 5.68 MB static LLO spills); (4) `hyperconnection.py` (**10.75%**, `1.079 ms/step`); (5) dense linears + LM head (**9.68%**, `0.971 ms/step`); (6) `gdn` (**6.87%**, `0.690 ms/step`, 1.90 MB static LLO spills); (7) `tpu_compiler.py` TP collectives (**2.96%**, `0.297 ms/step`); (8) `qsa.py` (**2.90%**, `0.292 ms/step`).
   - **`decode_c256` (actually 8,192-token mixed prefill+decode steps, `223.130 ms/core-step`):** (1) `hyperconnection.py` (**27.95%**, `62.366 ms/step`: HBM-bound FP32/BF16 loop fusions + `7.93 ms` `as_strided` copies); (2) `layers/ple.py:199` SparseCore `gather_offload_async_done.1..10` (**21.91%**, `48.893 ms/step`: 10 sequential SparseCore chunk gathers of `bf16[131072,128]` stalling TensorCore with `ov=0.00`); (3) `gdn/v3/wrapper.py` (**11.85%**, `26.438 ms/step`, led by `fused_conv1d_gdn_per_seq_b1_c128` `16.84 ms`); (4) `moe.py` (**10.99%**, `24.518 ms/step`); (5) `<empty>` data formatting + `async-done` (**7.00%**, `15.619 ms/step`); (6) `RPAd`/`RPAm` (**4.65%**, `10.380 ms/step`).
   - **`prefill_32k` (`626.514 ms/core-step`):** (1) `qsa_prefill_fused` (**62.03%** active / **61.68%** total, `388.649 ms/step`, 2× duplicated per layer); (2) `hyperconnection.py` (**9.94%**, `62.298 ms/step`); (3) `layers/ple.py:199` SparseCore `gather_offload_async_done.1..10` (**7.80%**, `48.895 ms/step`); (4) `RPAm-p_1088-bq_256_128-bkv_2176_1088` (**4.52%**, `28.290 ms/step`); (5) `gdn/v3/wrapper.py` (**3.53%**, `22.106 ms/step`); (6) `moe.py` (**3.48%**, `21.796 ms/step`).

---

## 2. Trace Coverage & Profiler Limitations

### Trace Coverage (100% of TP=2 / 1-Chip Deployment Covered in `rank0`)

Each phase directory contains two files (`rank0_gke-tpu-node.xplane.pb` and `rank1_gke-tpu-node.xplane.pb`). In all three phases:
- **`rank0`** captures **both** TensorCores on the TPU v7x chip (`/device:TPU:0` and `/device:TPU:1` — full coverage of TP=2 / EP=2) with **identical** `XLA Ops` event counts on both cores, plus all four SparseCore planes (`TPU:{0,1} SparseCore {0,1}`) and `/host:CPU`.
- **`rank1`** contains `/host:CPU` timelines only (`0` `/device:TPU` planes; in `decode_c16` it is 261 MB because it also embeds compiled LLO debug info).
- **Profiler-Start Skew on Step 1:** In all three traces, `TPU:0` enters step 1 early and sits in `barrier-cores` (`XLA TraceMe`) waiting for `TPU:1` (`23.996 ms` in `decode_c16`, `33.566 ms` in `decode_c256`, `32.014 ms` in `prefill_32k`). Steps 2–5 execute in lockstep on both cores with `0.008 ms` inter-step gap. Because of this one-time step-1 skew, `TPU:1` step durations reflect true steady-state compute time, while `get_overview` `duty_cycle` and `IDLE` (`30.95%` in `decode_c16`) include the step-1 skew.

| Trace | File Read (`rank0`) | `TPU:0` `XLA Ops` Count | `TPU:1` `XLA Ops` Count | SparseCore Op Counts (`SC 0 Ops / TEC 0`) | Counter Events Excluded (`counters_0`) | LLO Debug Info (`get_llo_analysis`) | Read Duration (s) |
|---|---|---:|---:|---|---:|---|---:|
| `decode_c16` | `rank0` (127 MB) + `rank1` (261 MB, CPU+LLO) | 42,850 | 42,850 | `SC0: 60 (TEC0: 30)`, `SC1: 10`, `TPU1 SC0: 30`, `SC1: 10` | 94,039 | **PRESENT** (`43.19 MiB`, 728 LLO ops) | 56 |
| `decode_c256` | `rank0` (92 MB) + `rank1` (201 KB, CPU only) | 70,410 | 70,410 | `SC0: 1,180 (TEC0: 590)`, `SC1: 575`, `TPU1 SC0: 590`, `SC1: 575` | 94,039 | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | 51 |
| `prefill_32k` | `rank0` (101 MB) + `rank1` (216 KB, CPU only) | 60,139 | 60,139 | `SC0: 1,470 (TEC0: 735)`, `SC1: 570`, `TPU1 SC0: 735`, `SC1: 570` | 94,039 | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | 52 |

### What the Cost Model Cannot See
- **Opaque Custom Calls (`has_opaque_custom_calls: true` in all 3 traces):** Pallas/Mosaic custom calls (`qsa_prefill_fused`, `qsa_decode_fused`, `qsa_gather_prior_raw`, `qsa_write_index_pool_*`, `RPAd`, `RPAm`, `fused_conv1d_gdn_*`, `routing_gmm`, `output_reduce`, `input_pack`, `_softmax_topk_op`) carry **0 FLOPs and 0 bytes** in XLA's static cost model (`flops_provenance`: `mixed` with `derived_flops_fraction: 0.0` in `decode_c16`, `opaque_custom_call` in `decode_c256`, `mixed` with `derived_flops_fraction: 0.0029` in `prefill_32k`). Consequently, `get_roofline_model` / `get_kpi_metrics` `roofline_utilization` (`16.06%`, `26.72%`, `9.75%`) and `compute_efficiency_percent` (`0.28%`, `6.53%`, `2.35%`) are **strict lower bounds** and exclude custom-call compute and memory traffic (39.1% of device time in `decode_c16`, 24.6% in `decode_c256`, 73.3% in `prefill_32k`).
- **Hardware Performance Counters (`get_kpi_metrics` vs `get_kernel_utilization`):** `get_kpi_metrics` and `get_overview` report `mxu_utilization_percent: null` (`status: unavailable`) because the periodic TPU v7x counters (`counters_0`, 94,039 samples) were not reduced into the overview summary. However, `get_kernel_utilization` successfully reads the raw TPU v7x hardware counters on `device_id=0` for all three traces (reporting whole-session measured MXU, HBM BW, VPU, Vector ALU, Scalar Unit, and XLU utilization).
- **LLO Static Analysis Scope:** `get_llo_analysis` and `get_llo_static_analysis` succeeded on `decode_c16` (728 compiled ops, including `qsa_prefill_fused.168`, `qsa_decode_fused.13`, `qsa_gather_prior_raw.10`, `qsa_write_index_pool_small.10`, `RPAd`, `fused_conv1d_gdn_batched`, `routing_gmm`, `slice_bitcast_fusion`, `pad_maximum_fusion`). All `get_llo_static_analysis` figures carry `semantics: "static_modelled_schedule"` (compiler schedule, not runtime counters). `decode_c256` and `prefill_32k` returned `status: UNAVAILABLE`, `reason: LLO_DATA_ABSENT`.

---

## 3. Consolidated Metrics Across All Three Phases

| Metric (Measured) | `decode_c16` | `decode_c256` (8K Mixed) | `prefill_32k` | Source Tool |
|---|---:|---:|---:|---|
| Forward step p50 on `TPU:1` (ms) | **9.970** (min 9.880, max 10.041) | **222.666** (min 222.197, max 223.203) | **615.220** (avg 625.695, min 351.891, max 929.813) | `aggregate_xplane_events` / `query_events_db` |
| Full step cycle (fwd + logits + sample + prep, ms) | **10.21** | **223.25** | **626.11** (avg) | `query_events_db` |
| `duty_cycle_percent` (includes step-1 skew) | `64.4%` | `96.8%` | `98.9%` | `get_kpi_metrics` / `get_overview` |
| `device_idle_time_percent` | `23.3%` (`IDLE` cat `30.95%`) | `1.8%` (`IDLE` cat `10.86%`) | `0.6%` (`IDLE` cat `3.65%`) | `get_overview` / `get_hlo_op_profile` |
| `mxu_utilization_percent` (`get_kpi_metrics`) | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `get_kpi_metrics` |
| Measured MXU Utilization (HW counters) | **0.73%** (`MXU0` 0.79%, `MXU1` 0.68%) | **12.32%** (`MXU0` 12.35%, `MXU1` 12.29%) | **9.97%** (`MXU0`/`MXU1`) | `get_kernel_utilization` |
| Measured HBM BW Utilization (HW counters) | **16.18%** (76.8% Rd / 23.2% Wr) | **30.74%** (60.5% Rd / 39.5% Wr) | **12.21%** | `get_kernel_utilization` |
| Measured VPU / Vector ALU / Scalar Util | **3.41%** VPU / **9.74%** VALU / **1.88%** Scalar | **17.59%** VPU / **26.54%** VALU / **8.68%** Scalar | **15.29%** VPU / **21.30%** VALU / **4.65%** Scalar | `get_kernel_utilization` |
| Measured Avg XLU Busy / Clocks Skipped | 0.53% / 0.04% | 6.23% / 0.85% | 6.38% / — | `get_kernel_utilization` |
| Cost-Model `roofline_utilization` (lower bound) | `16.06%` (`mixed`, `derived=0.0`) | `26.72%` (`opaque_custom_call`) | `9.75%` (`mixed`, `derived=0.0029`) | `get_kpi_metrics` / `get_roofline_model` |
| Cost-Model `compute_efficiency_percent` (lower bound) | `0.28%` | `6.53%` | `2.35%` | `get_roofline_model` |
| `peak_hbm_gib` | `87.95` GiB | `88.12` GiB | `88.01` GiB | `get_kpi_metrics` |
| Custom-Call Share (`get_kernel_stats`) | `39.11%` (`37.128 ms` / 10 core-steps) | `24.63%` (`522.013 ms` / 10 core-steps) | `73.28%` (`4,532.300 ms` / 10 core-steps) | `get_kernel_stats` / `get_hlo_stats` |
| Async Overlap Ratio (`analyze_async_overlap`) | `89.52%` (`77.16 ms` exposed across 2 cores) | `92.97%` (`478.91 ms` exposed; `376.1 ms` SC `call`) | `90.84%` (`601.07 ms` exposed; `420.0 ms` SC `call`) | `analyze_async_overlap` |
| TC / SC Concurrent Ratio (`analyze_async_overlap`) | `77.51%` (`SC0` busy `1.46 ms`) | `99.91%` (`SC0` busy `281.64 ms`) | `99.90%` (`SC0` busy `280.89 ms`) | `analyze_async_overlap` |

---

## 4. Deep Dive 1: `decode_c16` — Pure Decode Attribution & +1.58 ms Overhead Diagnosis

### 4.1 Complete Source-File Attribution (`10.038 ms/core-step`, 5 steps × 2 cores = 10 core-steps)

| Rank | Subsystem / Source File | Self-Time (ms/step) | Share of Active HLO (%) | Dominant Ops & Notes |
|---:|---|---:|---:|---|
| 1 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py` + `<empty>` `pad_maximum_fusion` | **2.545** | **25.35%** | `ple_state.py:74` `slice_bitcast_fusion` (`0.8085 ms`) + `slice_bitcast_fusion.1` (`0.6392 ms`) + `gather_fusion.63/64` (`0.2813 ms`) + `pad_maximum_fusion` (`0.4496 ms`) = **`2.179 ms/step`**; `ple_state.py:186` `while.43` + loop body (`0.336 ms/step`); `slice.932`/`copy.1773` (`0.031 ms/step`) |
| 2 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py` | **2.375** | **23.66%** | `routing_gmm-m128` ×40 (`1.419 ms`), `reduce-scatter` `async-done` (`0.233 ms`), `sort` (`0.123 ms`), `output_reduce` (`0.110 ms`), `reshape` (`0.098 ms`), `all_gather` (`0.086 ms`), `input_pack` (`0.060 ms`), `reduce` (`0.055 ms`), `topk_all_gather` (`0.047 ms`) |
| 3 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py` | **1.147** | **11.42%** | `RPAd-p_1088-bq_1_1-bkv_17408_17408` ×10 (`1.100 ms`, `110.0 µs/layer`, **5.68 MB static LLO spills**); `RPAm` ×10 (`0.011 ms`); formatting (`0.034 ms`) |
| 4 | `vllm/models/qwen4_exp/common/hyperconnection.py` | **1.079** | **10.75%** | `convolution fusion` (`0.585 ms`), `loop fusion` (`0.384 ms`), `data formatting` (`0.095 ms`) across 40 layers |
| 5 | Dense linears & LM head (`utils.py` + `unquantized.py`) | **0.971** | **9.68%** | `utils.py:91` (`0.624 ms`, incl. LM head `fusion` `bf16[16,124160]` `0.184 ms`) + `unquantized.py:144` (`0.347 ms`) |
| 6 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py` | **0.690** | **6.87%** | `fused_conv1d_gdn_batched_b4_c1` ×30 (`0.561 ms`, **1.90 MB static LLO spills**); `fused_conv1d_gdn_per_seq_b1_c16` ×30 (`0.082 ms`); formatting (`0.041 ms`) |
| 7 | `vllm_torchtpu/compilation/tpu_compiler.py` | **0.297** | **2.96%** | `distributed_all_gather_into_tensor` (`0.191 ms`), `reduce-scatter` `async-done` (`0.097 ms`) |
| 8 | **`vllm_torchtpu/models/qwen4_exp/kernels/qsa.py`** (+ `layers/attention/qsa.py`) | **0.292** | **2.90%** | `qsa_gather_prior_raw` ×10 (`0.162 ms`), `qsa_write_index_pool_small` ×10 (`0.054 ms`), pooling/norm (`0.029 ms`), `index_q` prep (`0.033 ms`), sub-page doubling (`0.0074 ms`), `lax.cond` (`0.0001 ms`) |
| 9 | Remaining `<empty>` (excl. `pad_maximum_fusion`) + `layers/ple.py` + `layernorm.py` + `router.py` + misc | **0.642** | **6.40%** | `layers/ple.py` (`0.125 ms`), `layernorm.py` (`0.104 ms`), `router.py` (`0.091 ms`), `<empty>` copies/copy-done (`0.157 ms`), `ops/ple.py` (`0.032 ms`), `gdn/metadata.py` (`0.031 ms`), `token_padding.py` (`0.024 ms`), `tpu_runner.py` (`0.022 ms`) |

### 4.2 Exact Line-Level Audit of `qsa.py` in `decode_c16` (0.292 ms/step Total)

| Mechanism | Source Line(s) | Measured Cost (ms/step) | Verdict |
|---|---|---:|---|
| `_pallas_update_index_pool` — prior raw gather | `qsa.py:197` (`qsa_gather_prior_raw.10..19`) | **0.1622** | Active (10 layers × 16.2 µs). Output is `bf16[128,8,128]` (`max_num_seqs=128`), 66.8% scalar ops, 0 spills. |
| `_pallas_update_index_pool` — index pool write | `qsa.py:574` (`qsa_write_index_pool_small.10..19`) | **0.0537** | Active (10 layers × 5.4 µs). 411 static insns, 0 spills, 219 bundles. |
| `_pallas_update_index_pool` — pooling/norm/select | `qsa.py:482–493` | **0.0290** | Minor (`gather_fusion` + `maximum_select_fusion`). |
| `index_q` prep & scaling | `qsa.py:2762–2776`, `2452–2467`, `layers/attention/qsa.py:189,191` | **0.0394** | Minor (`convert_add_fusion`, `slice_convert_fusion`, `pad_maximum_fusion.14..30`). |
| **Virtual 2× sub-page table doubling** | `qsa.py:2131–2133` (`mul.27909`, `gt.544`, `copy.1801.bt_smem`) | **0.0074** | **Negligible (7.4 µs/step).** |
| **Zero-copy HBM pool buffer donation** | `HloModule input_output_alias` (`20/20` pool params aliased) | **0.0000** | **100% preserved** (zero full-pool copies on `main_pool` or `index_pool`). |
| **Scatter / compaction + sparse decode** | `qsa.py:2310, 2314, 2329, 2395` (`conditional.10..19`) | **0.0001** | **Not executed** (`kv_len` 650–665 < `512 × 4 = 2,048` token sparse threshold). |

### 4.3 HLO Proof of the `ple_state.py:74` 1.76 GB Full-Pool Copy Bug (`2.179 ms/step`)

In `main.647_spmd`, `param.122` (`bf16[1578,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, 1.758 GB) feeds:
1. `slice_bitcast_fusion` (`fused_computation.223`, `ple_state.py:74`): `mini-gather-slice.2` slices `[0:1578, 0:640, 0:1, 0:2, 0:256]` → **`0.8085 ms/step`**.
2. `slice_bitcast_fusion.1` (`fused_computation.224`, `ple_state.py:74`): `mini-gather-slice.3` slices `[0:1578, 640:1088, 0:1, 0:2, 256]` → **`0.6392 ms/step`**.
3. `gather_fusion.63` (`[128,640,2,256]`, `0.1654 ms/step`) + `gather_fusion.64` (`[128,448,2,256]`, `0.1159 ms/step`) gather 128 request blocks from each full-pool copy.
4. `pad_maximum_fusion` (`fused_computation.225`, `<empty>` source): pads both back to `[128,1088,1,2,256]` with `-inf` and takes `maximum` → **`0.4496 ms/step`** (348 KB static spills, 603 spill/fill bundles).
5. `sparse-core-data-format-call.1.cloned.1` reformats `[128,1088,1,2,256]` on SparseCore (`0.101 ms` on SC0), and **`slice.932` (`ple_state.py:76`) immediately slices `[0:128, 0:73728]` out of `557,056` elements (keeping only 144 of 1,088 tokens = 13.2%!)**.

Slicing `pool[:, :144, ...]` **before** indexing `pool[page_ids]` (or gathering via `dynamic_slice` / Pallas kernel for only live requests) eliminates both 1.76 GB full-pool copies and `pad_maximum_fusion`, saving **~2.0–2.1 ms/step** at every concurrency (`c=1`, `c=16`, `c=64`).

### 4.4 LLO Static Schedule Analysis (`decode_c16`, `semantics: "static_modelled_schedule"`)

| Kernel (`hlo_instruction_name`) | Total Insns | Total Bundles | Opcode Mix (Top Categories) | Peak VREG | Static Spill Bytes | Spill / Fill Bundles | Takeaway (Modelled Schedule) |
|---|---:|---:|---|---:|---:|---|---|
| `RPAd-p_1088-bq_1_1-bkv_17408_17408.10` | 44,620 | 12,885 | 48.7% vector, 30.6% load/store, 11.0% matrix | 66 | **5,681,196 (5.68 MB)** | **2,400 / 2,408 (37.3%)** | Severe register spilling; oversized `bkv=17,408` for short decode context |
| `fused_conv1d_gdn_batched_b4_c1.30` | 27,240 | 8,055 | 48.0% load/store, 23.4% vector, 14.8% scalar, 4.7% matrix | 67 | **1,904,728 (1.90 MB)** | **1,490 / 1,514 (37.3%)** | High VREG pressure and spilling |
| `pad_maximum_fusion` | 16,003 | 3,180 | 72.6% vector, 23.1% load/store (`SELECT`/`UNPACK`/`PACK`) | 68 | **348,160 (348 KB)** | **85 / 518 (19.0%)** | Recombining XLA's `640+448` `ple_state` split |
| `qsa_prefill_fused.168` | 5,265 | 4,328 | **39.7% vector, 21.1% load/store, 18.2% crosslane**, 8.4% matrix | 64 | **94,224 (94 KB)** | **23 / 23 (1.1%)** | Heavy VPU + crosslane (`COMBINE_LOW`, `ROTATE_TZ`), low MXU ratio |
| `qsa_decode_fused.13` | 1,578 | 3,917 | 30.9% scalar, 28.7% vector, 12.9% load/store, 10.5% matrix | 54 | 52 | 0 / 0 | Clean register budget; scalar/vector-heavy |
| `routing_gmm-m128...rows_hbm` | 5,085 | 2,891 | 39.7% load/store, **33.0% matrix**, 21.4% scalar | 68 | 56 | 0 / 0 | Clean MXU schedule; 0 spill bundles |
| `qsa_write_index_pool_small.10` | 411 | 219 | 28.2% scalar, 27.3% crosslane, 18.7% load/store | 23 | 0 | 0 / 0 | Lightweight, zero spills |
| `qsa_gather_prior_raw.10` | 229 | 219 | **66.8% scalar**, 10.5% predicate, 3.5% DMA | 2 | 0 | 0 / 0 | Tiny DMA/scalar kernel; per-call 16.2 µs dominated by 128-seq loop/launch |
| `slice_bitcast_fusion` | 4,259 | 814 | 48.4% load/store, 48.1% vector (`LOAD`/`PACK`/`STORE`/`UNPACK`) | 20 | 0 | 0 / 0 | Pure HBM streaming copy of 1.03 GB (`640/1088` of pool) |

---

## 5. Deep Dive 2: `decode_c256` (8,192-Token Mixed Prefill+Decode Bucket)

Host `ModelForward` annotations prove `decode_c256` captured **5 mixed chunked-prefill + decode steps** (`113–118 reqs, 8,192 toks, kv_len min=0 avg=451..538`), hitting the 8,192-token bucket (`14486256212094458404`, steady-state forward = `222.666 ms/step` p50). Because all contexts remained below the 2,048-token QSA sparse threshold, `qsa_prefill_fused` and `qsa_decode_fused` did **not** run (`qsa.py` totaled only `3.681 ms/step` = `1.65%`).

| Rank | Subsystem / Source File | Self-Time (ms/step) | Share of Active HLO (%) | Dominant Bottleneck Mechanism |
|---:|---|---:|---:|---|
| 1 | **`hyperconnection.py`** (40 layers) | **62.366** | **27.95%** | `:232` `convert_reduce_fusion` (`15.96 ms`), `:94` `bitcast_reduce_fusion` (`11.21 ms`), `:98` `multiply_convert_fusion` (`10.30 ms`), `:231` `as_strided` (`7.93 ms` pure layout copy), `:227/:249/:224` matmuls (`9.69 ms`), `:96/:252` (`7.20 ms`). High HBM traffic from unfused FP32/BF16 4-stream HC ops & `as_strided` at 8K tokens. |
| 2 | **`layers/ple.py:199` SparseCore `gather_offload_async_done.1..10`** | **48.893** (`48.450` in `async-done`) | **21.91%** | 10 sequential SparseCore chunk gathers of `bf16[131072,128]` (`8,192 toks × 16 n-gram heads`). Each chunk takes `~4.84 ms` on SparseCore (`ov=0.00`, 100% exposed on SC and blocking TensorCore in `async-done`). |
| 3 | **`gdn/v3/wrapper.py`** (30 layers) | **26.438** | **11.85%** | `fused_conv1d_gdn_per_seq_b1_c128` (`16.84 ms`), `fused_conv1d_gdn_batched_b8_c1` (`2.64 ms`), `data formatting` (`4.78 ms`, e.g., `reshape.50298.qkv_ref`), `loop fusion` (`2.18 ms`). |
| 4 | **`adapter/moe.py`** (40 layers) | **24.518** | **10.99%** | `routing_gmm-m65536` (`~16.0 ms`), `output_reduce-t_8192` (`3.34 ms`), `all-gather` (`1.19 ms`), `sort` (`1.06 ms`), `input_pack` (`0.55 ms`). |
| 5 | `<empty>` data formatting + `async-done` | **15.619** | **7.00%** | `data formatting` (`9.94 ms`), `async-done` (`3.91 ms`), `pad_maximum_fusion.10` (`0.45 ms`). |
| 6 | **`ragged_paged_attention/v3/kernel.py`** | **10.380** | **4.65%** | `RPAd-p_1088-bq_1_1-bkv_17408_17408` (`6.58 ms`), `RPAm-p_1088-bq_256_128-bkv_2176_1088` (`2.57 ms`), `data formatting` (`1.21 ms`). |
| 7 | Dense linears (`utils.py` + `unquantized.py`) | **16.046** | **7.19%** | `utils.py` (`8.21 ms`) + `unquantized.py` (`7.83 ms`). |
| 8 | `ple_state.py` + `qsa.py` + `ops/ple.py` + `tpu_compiler.py` + misc | **18.870** | **8.46%** | `ple_state.py` (`4.15 ms`), `qsa.py` (`3.68 ms`), `ops/ple.py` (`2.34 ms`), `tpu_compiler.py` (`2.25 ms`), `layernorm.py` (`1.98 ms`), `router.py` (`0.93 ms`). |

---

## 6. Deep Dive 3: `prefill_32k` — Pallas QSA Activity & Per-Chunk Scaling

### 6.1 Per-Step Breakdown on `TPU:1` (Clean of Step-1 Barrier Skew)

| Step | Host `ModelForward` Batch | Step Time (ms) | `qsa_prefill_fused` (20 calls) | `ple` `gather_offload` | `RPAm` (10 calls) | `GDN` (60 calls) | `routing_gmm` (40 calls) | `qsa_decode_fused` (10 calls) | Other (incl. `hyperconnection` ~62.3 ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `3 reqs, 8192 toks, kv min=3264 avg=23063 max=32983` | **415.27** | **192.25 ms (46.3%)** | 48.84 ms (11.8%) | 13.09 ms (3.2%) | 14.97 ms (3.6%) | 12.73 ms (3.1%) | 1.86 ms (0.4%) | 131.55 ms (31.7%) |
| 2 | `3 reqs, 8192 toks, kv min=10880 avg=25603 max=32984` | **615.22** | **377.60 ms (61.4%)** | 48.84 ms (7.9%) | 25.86 ms (4.2%) | 14.97 ms (2.4%) | 12.68 ms (2.1%) | 1.85 ms (0.3%) | 133.21 ms (21.7%) |
| 3 | `3 reqs, 8192 toks, kv min=18496 avg=28142 max=32985` | **816.28** | **564.02 ms (69.1%)** | 48.84 ms (6.0%) | 38.61 ms (4.7%) | 14.97 ms (1.8%) | 12.66 ms (1.6%) | 1.86 ms (0.2%) | 135.55 ms (16.6%) |
| 4 | `4 reqs, 8192 toks, kv min=0 avg=23011 max=32986` | **929.81** | **666.93 ms (71.7%)** | 48.83 ms (5.3%) | 46.05 ms (5.0%) | 15.69 ms (1.7%) | 14.08 ms (1.5%) | 1.86 ms (0.2%) | 136.61 ms (14.7%) |
| 5 | `4 reqs, 8192 toks, kv min=1088 avg=24998 max=32987` | **351.89** | **132.48 ms (37.6%)** | 48.83 ms (13.9%) | 9.44 ms (2.7%) | 15.02 ms (4.3%) | 13.00 ms (3.7%) | 2.74 ms (0.8%) | 130.03 ms (37.0%) |

### 6.2 Why `qsa_prefill_fused` Dominates `prefill_32k` (`388.65 ms/step`, 61.68% of Device Time)
1. **2× Per-Layer Head-Split Duplication (Measured in HLO `14486256212094458404`):** Each of the 10 QSA layers runs `fusion.5492` (`fused_computation.8797.clone.1`), splitting `q` (`bf16[8192,8,256]`) into two `[8192,4,256]` slices (`[0:4]` and `[4:8]`), and invokes **two** `qsa_prefill_fused` kernels (`qsa_prefill_fused.{160,161}` … `{178,179}`) with identical `index_q` (`bf16[64,4,128,128]`), `pos_ref`, `vis_ref`, `pk_main_hbm` (`bf16[244,128,128]`), `pk_tail`, and `main_pool_hbm` (`bf16[1716864,1,2,256]`). Every pooled-key score matmul, top-k block selection, and sparse KV gather over the 244 virtual sub-pages is therefore paid **twice per layer**.
2. **Low Hardware Utilization Inside the Kernel:** Whole-trace measured hardware counters show only **9.97% MXU** and **12.21% HBM BW** (`15.29%` VPU / `21.30%` Vector ALUs), matching the static LLO schedule (`39.7%` vector + `18.2%` crosslane `COMBINE_LOW`/`MULTI_SUBLANE_ROTATE_TZ` + `21.1%` load/store vs only `8.4%` matrix ops). Fusing all 8 Q-heads into one `qsa_prefill_fused` call (sharing index scoring + top-k + KV loads across all 8 heads) and streamlining the crosslane/VPU top-k loop targets up to ~50% of the `388.65 ms/step` kernel cost.

---

## 7. Hot Ops Provenance, Fusion Context & Call Shapes

*(Full operand/output shape lists with verbatim `{layout}` suffixes are included in the structured `profiling-result` JSON `hot_ops` arrays for each trace.)*

### 7.1 `decode_c16` Top Ops & Custom Calls

| Trace Name | HLO Op | Source (`file:line`) | Per-Call (µs) | Fusion | Fused With | Key Call Shapes (`operands` → `outputs`) |
|---|---|---|---:|---|---|---|
| `slice_bitcast_fusion` | `fusion` (`kLoop`) | `.../kernels/ple_state.py:74` | 808.46 | `fused_computation.223` | `slice` (`mini-gather-slice.2`), `bitcast` | `bf16[1578,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` → `bf16[1578,640,2,256]{3,2,1,0:T(2,128)(2,1)}` |
| `slice_bitcast_fusion.1` | `fusion` (`kLoop`) | `.../kernels/ple_state.py:74` | 639.20 | `fused_computation.224` | `slice` (`mini-gather-slice.3`), `bitcast` | `bf16[1578,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` → `bf16[1578,448,2,256]{3,2,1,0:T(2,128)(2,1)}` |
| `pad_maximum_fusion` | `fusion` (`kLoop`) | `empty in trace` | 449.59 | `fused_computation.225` | `constant`, `pad`, `pad`, `maximum` | `bf16[128,448,1,2,256]{4,3,1,0,2:T(2,128)(2,1)}`, `bf16[128,640,1,2,256]{4,3,1,0,2:T(2,128)(2,1)}` → `bf16[128,1088,1,2,256]{4,3,1,0,2:T(2,128)(2,1)}` |
| `fusion` (LM head) | `fusion` (`kOutput`) | `.../layers/utils.py:91` | 183.92 | `fused_computation.2` | `convolution` / `dot` (output fusion) | `bf16[16,2048]{1,0:T(16,128)(2,1)S(1)}`, `bf16[124160,2048]{1,0:T(8,128)(2,1)}` → `bf16[16,124160]{1,0:T(8,128)(2,1)S(1)}` |
| `gather_fusion.63` | `fusion` (`kCustom`) | `.../kernels/ple_state.py:74` | 165.37 | `fused_computation.63` | `custom-call(AssumeGatherIndicesInBound)`, `slice`, `reshape`, `transpose`, `gather` | `bf16[1578,640,2,256]{3,2,1,0:T(2,128)(2,1)}`, `s32[1024]{0:T(1024)S(1)}` → `bf16[128,640,2,256]{3,2,1,0:T(2,128)(2,1)}` |
| `while.43` | `while` | `.../kernels/ple_state.py:186` | 135.71 (309.5 incl.) | `null` | `[]` | Loop over valid PLE checkpoints (`dynamic-update-slice` into `bf16[1578,1088,1,2,256]`) |
| `RPAd-p_1088-bq_1_1-bkv_17408_17408.11` | `custom-call` | `.../ragged_paged_attention/v3/kernel.py:1916` | 111.86 | `null` | `[]` | 10 operands incl. `bf16[1,16,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[1578,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` → tuple of both |
| `routing_gmm-...m128...54.rows_hbm` | `custom-call` | `.../adapter/moe.py:208` | 50.09 | `null` | `[]` | 8 operands incl. `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)S(1)}`, `bf16[128,2048,1024]`, `bf16[128,512,2048]` → `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.47` | `custom-call` | `.../gdn/v3/wrapper.py:780` | 19.55 | `null` | `[]` | 18 operands incl. `f32[16,1,4096]{2,1,0:T(1,128)S(1)}`, `bf16[1578,1088,1,2,256]` → `(bf16[16,16,128]{2,1,0:T(8,128)(2,1)S(1)}, bf16[1578,1088,1,2,256])` |
| `qsa_gather_prior_raw.19` | `custom-call` | `.../kernels/qsa.py:197` | 17.34 | `null` | `[]` | `s32[128,244]{1,0:T(8,128)S(1)}`, `s32[129]{0:T(256)S(1)}`, `s32[16]{0:T(128)S(1)}`, `bf16[1716864,1,2,256]{3,2,1,0:T(2,128)(2,1)}` → `bf16[128,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| `output_reduce-t_16_k_8-h_2048.75` | `custom-call` | `.../adapter/moe.py:208` | 8.35 | `null` | `[]` | `s32[768]{0:T(1024)}`, `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}` → `bf16[16,2048]{1,0:T(8,128)(2,1)}` |
| `qsa_write_index_pool_small.11` | `custom-call` | `.../kernels/qsa.py:574` | 5.47 | `null` | `[]` | 7 operands incl. `s32[128,244]{1,0:T(8,128)S(1)}`, `bf16[16,128]`, `bf16[1716864,1,2,256]` → `bf16[1716864,1,2,256]{3,2,1,0:T(2,128)(2,1)}` |

### 7.2 `decode_c256` & `prefill_32k` Key Hot Ops & Custom Calls (8K Bucket `14486256212094458404`)

| Trace Name | HLO Op | Source (`file:line`) | `decode_c256` (µs/call) | `prefill_32k` (µs/call) | Fusion / Fused With | Key Call Shapes |
|---|---|---|---:|---:|---|---|
| `qsa_prefill_fused.177` | `custom-call` | `.../kernels/qsa.py:1420` | — (not taken) | **19,590.30** | `null` / `[]` | 12 operands incl. `s32[244]{0:T(256)S(1)}`, `bf16[64,4,128,128]`, `bf16[64,4,128,256]`, `bf16[244,128,128]`, `bf16[1716864,1,2,256]` → `bf16[64,4,128,256]{3,2,1,0:T(8,128)(2,1)}` |
| `gather_offload_async_done.10` | `call-done` (SC offload) | `.../layers/ple.py:199` | **4,954.26** | **4,956.64** | `null` / `[]` | → `bf16[131072,128]{1,0:T(8,128)(2,1)}` (10 chunks/step) |
| `RPAm-p_1088-bq_256_128-bkv_2176_1088.11` | `custom-call` | `.../ragged_paged_attention/v3/kernel.py:1916` | 257.77 | **2,674.15** | `null` / `[]` | 10 operands incl. `bf16[1,8192,4,2,256]`, `bf16[1578,1088,1,2,256]` → tuple of both |
| `bitcast_reduce_fusion.10` | `fusion` (`kLoop`) | `.../common/hyperconnection.py:94` | **729.04** | **729.68** | `fused_computation.954` | `convert`, `pad`, `slice`, `select`, `multiply`, `add`, `exponential`, `divide`, `reduce-precision`, `reduce`, `copy` |
| `RPAd-p_1088-bq_1_1-bkv_17408_17408.10` | `custom-call` | `.../ragged_paged_attention/v3/kernel.py:1916` | **658.29** | 38.25 | `null` / `[]` | 10 operands incl. `bf16[1,8192,4,2,256]`, `bf16[1578,1088,1,2,256]` → tuple of both |
| `fused_conv1d_gdn_per_seq_b1_c128.56` | `custom-call` | `.../gdn/v3/wrapper.py:780` | **565.99** | **498.31** | `null` / `[]` | 20 operands incl. `f32[8192,1,4096]`, `bf16[1578,1088,1,2,256]` → `(bf16[8192,16,128], bf16[1578,1088,1,2,256])` |
| `routing_gmm-...m65536...rows_hbm` | `custom-call` | `.../adapter/moe.py:208` | **443.98** | **377.60** | `null` / `[]` | 7 operands incl. `bf16[8192,8,2,128]`, `bf16[128,2048,1024]`, `bf16[128,512,2048]` → `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `convert_reduce_fusion.90` | `fusion` (`kLoop`) | `.../common/hyperconnection.py:232` | **226.26** | **226.25** | `fused_computation.1601` | `broadcast`, `multiply`, `add`, `convert`, `reduce` (161 ops/step = `15.96 ms/step`) |
| `qsa_decode_fused.23` | `custom-call` | `.../kernels/qsa.py:2017` | — (not taken) | **216.99** | `null` / `[]` | 10 operands incl. `s32[128,244]`, `bf16[128,8,128]`, `bf16[128,8,256]`, `bf16[1716864,1,2,256]` (×2) → `bf16[128,8,256]{2,1,0:T(8,128)(2,1)S(1)}` |
| `qsa_write_index_pool_prefill.17` | `custom-call` | `.../kernels/qsa.py:521` | **110.14** | **110.60** | `null` / `[]` | 8 operands incl. `s32[128,244]`, `bf16[8192,128]` (×2), `bf16[1716864,1,2,256]` → `bf16[1716864,1,2,256]{3,2,1,0:T(2,128)(2,1)}` |
| `qsa_gather_prior_raw.12` | `custom-call` | `.../kernels/qsa.py:197` | **123.59** | **10.22** | `null` / `[]` | `s32[128,244]`, `s32[129]`, `s32[8192]`, `bf16[1716864,1,2,256]` → `bf16[128,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| `qsa_extract_pooled_keys_split.81` | `custom-call` | `.../kernels/qsa.py:751` | — (not taken) | **23.46** | `null` / `[]` | `s32[244]{0:T(256)S(1)}`, `s32[1]{0:T(128)}`, `bf16[1716864,1,2,256]` → `(bf16[244,128,128], bf16[16,16,8,128])` |

---

## 8. Ranked Optimization Levers by Phase

### 8.1 `decode_c16` (Ranked by Decode Active HLO Step Share)

| Rank | Kind | Share (%) | Measured Cost | Summary | Next Step |
|---:|---|---:|---:|---|---|
| 1 | `kernel-block` | **25.35%** | `2.545 ms/step` (`2.179 ms` in `:74` + `pad_maximum_fusion`) | `ple_state.py:74` triggers XLA `mini-gather-slice` copying the entire 1.76 GB pool twice (`640+448`) + `pad_maximum_fusion` every step before keeping only 144/1,088 tokens; batch-size independent (`c=1` pays the same ~2.18 ms/step). | Slice `pool[:, :144, ...]` before indexing `pool[page_ids]` (or gather only needed 144-token prefix per live req via `dynamic_slice` / Pallas kernel) to immediately reclaim ~2.0–2.1 ms/step across `c=1`/`c=16`/`c=64`. |
| 2 | `kernel-block` | **23.66%** | `2.375 ms/step` (`1.419 ms` `routing_gmm`) | 40 MoE layers (`routing_gmm-m128`, `reduce-scatter`, `sort`, `output_reduce`, `input_pack`, `all_gather`). | Fuse MoE routing/pack/reduce metadata overhead (~0.62 ms/step) and evaluate `routing_gmm` tiling / weight quantization (FP8) for memory-bound decode. |
| 3 | `kernel-block` | **11.42%** | `1.147 ms/step` (`1.100 ms` `RPAd`) | `RPAd-p_1088-bq_1_1-bkv_17408_17408` uses oversized `bkv=17,408` on `kv_len=663` with **5.68 MB static LLO register spills** (37.3% spill/fill bundles). | Retune `RPAd` `bkv` tile size for short decode contexts (e.g., `bkv=1088` or `2176` instead of `17408`) to eliminate VREG spilling. |
| 4 | `kernel-block` | **10.75%** | `1.079 ms/step` | 40 layers of 4-stream `hyperconnection.py` unfused FP32/BF16 loop fusions & dense projections. | Fuse `hyperconnection.py` pre/post-residual reductions into a single Pallas kernel or keep activations in BF16 where numerically safe. |
| 5 | `kernel-block` | **6.87%** | `0.690 ms/step` | 30 GDN layers: `fused_conv1d_gdn_batched_b4_c1` (`0.561 ms`, 1.90 MB static LLO spills) + `fused_conv1d_gdn_per_seq_b1_c16` (`0.082 ms`) both launch every decode step. | Skip `per_seq` GDN launch via `lax.cond` on pure-decode batches and reduce VREG pressure in `batched_b4_c1`. |
| 6 | `exposed-collective` | **2.96%** | `0.297 ms/step` | `tpu_compiler.py` TP=2 `distributed_all_gather_into_tensor` (`0.191 ms`) + `reduce-scatter` `async-done` (`0.097 ms`) (plus `0.366 ms` collectives inside `moe.py`). | Overlap TP/EP collectives with hyperconnection/residual math where data dependencies permit. |
| 7 | `kernel-block` | **2.90%** | `0.292 ms/step` | `qsa.py` always-on index pool update (`qsa_gather_prior_raw` `0.162 ms` padded to 128 seqs + `qsa_write_index_pool_small` `0.054 ms` + pooling/prep `0.076 ms`). | Fuse `qsa_gather_prior_raw` + pooling + `qsa_write_index_pool_small` into one Pallas kernel bounded by live `num_reqs` (saves ~0.15–0.20 ms/step). |

### 8.2 `decode_c256` (8,192-Token Mixed Prefill+Decode Bucket — Ranked by Active HLO Step Share)

| Rank | Kind | Share (%) | Measured Cost | Summary | Next Step |
|---:|---|---:|---:|---|---|
| 1 | `kernel-block` | **27.95%** | `62.366 ms/step` | `hyperconnection.py` (40 layers @ 8K tokens): HBM-bound loop fusions (`40.84 ms`), matmuls (`9.69 ms`), and `as_strided` copies (`7.93 ms`). | Fuse `hyperconnection.py:94,98,231,232` into a fused Pallas kernel avoiding `as_strided` materialization and intermediate HBM round-trips. |
| 2 | `kernel-block` | **21.91%** | `48.893 ms/step` | `layers/ple.py:199` SparseCore `gather_offload_async_done.1..10`: 10 sequential chunked SparseCore gathers of `bf16[131072,128]` stalling TensorCore (`ov=0.00`). | Coalesce or pipeline the 10 chunked PLE embedding gathers (overlap with layer compute or replace 10 full-mask scans with bucketed/routed lookup). |
| 3 | `kernel-block` | **11.85%** | `26.438 ms/step` | `gdn/v3/wrapper.py`: `fused_conv1d_gdn_per_seq_b1_c128` (`16.84 ms`) + `batched_b8_c1` (`2.64 ms`) + `reshape.50298.qkv_ref` formatting (`4.78 ms`). | Optimize `per_seq_b1_c128` chunking and eliminate the `f32[8192,1,4096]` `qkv_ref` reshape/copy. |
| 4 | `kernel-block` | **10.99%** | `24.518 ms/step` | `adapter/moe.py`: `routing_gmm-m65536` (`~16.0 ms`) + `output_reduce-t_8192` (`3.34 ms`) + collectives/sort. | Quantize expert weights (FP8) or tune `routing_gmm` tile sizes (`tm256`). |
| 5 | `scheduler-batching` | **4.65%** | `10.380 ms/step` | `decode_c256` captured 8,192-token chunked-prefill/mixed steps (`113–118 reqs`, `isl=512` admission) rather than pure decode, paying `222.7 ms/step` (`RPAd` `6.58 ms` + `RPAm` `2.57 ms` + 8K HC/PLE). | Separate pure-decode capture (after prefill drains) and tune `--max-num-batched-tokens` if ITL during mixed prefill+decode burst is constrained. |

### 8.3 `prefill_32k` (32K Chunked Prefill — Ranked by Active HLO Step Share)

| Rank | Kind | Share (%) | Measured Cost | Summary | Next Step |
|---:|---|---:|---:|---|---|
| 1 | `kernel-block` | **62.03%** (`61.68%` total) | `388.649 ms/step` (up to `666.93 ms` = `71.7%` at chunk 4) | `qsa_prefill_fused` (`qsa.py:1420`) runs **2× per QSA layer (20 calls/step)** because `fusion.5492` splits 8 Q-heads into two 4-head calls, duplicating all pooled-key scoring, top-k block selection, and sparse KV gathers; measured HW utilization is only 9.97% MXU / 12.21% HBM BW (LLO static: 39.7% vector + 18.2% crosslane vs 8.4% matrix). | Fuse all 8 Q-heads into a single `qsa_prefill_fused` call per layer to halve index-scoring/top-k/KV-gather work (~190 ms/step avg, ~330 ms on chunk 4 potential savings) and optimize the VPU/crosslane top-k inner loop. |
| 2 | `kernel-block` | **9.94%** | `62.298 ms/step` | `hyperconnection.py` (40 layers @ 8K tokens): identical 8K-bucket HBM-bound fusion + `as_strided` bottleneck as `decode_c256`. | Fuse `hyperconnection.py` residual/reduction chain into a Pallas kernel. |
| 3 | `kernel-block` | **7.80%** | `48.895 ms/step` | `layers/ple.py:199` SparseCore `gather_offload_async_done.1..10`: 10 exposed SparseCore gathers stalling TensorCore. | Pipeline/overlap PLE embedding gather with early transformer layers or reduce chunked full-batch scans. |
| 4 | `kernel-block` | **4.52%** | `28.290 ms/step` (up to `46.05 ms` at chunk 4) | `RPAm-p_1088-bq_256_128-bkv_2176_1088`: dense attention in QSA layers scaling with chunk context. | Check whether dense `RPAm` can be skipped for tokens already covered by `qsa_prefill_fused` (`sparse == True`) when all tokens in a chunk exceed 2,048 context. |
| 5 | `kernel-block` | **3.53%** | `22.106 ms/step` | `gdn/v3/wrapper.py` (`fused_conv1d_gdn_per_seq_b1_c128` `14.85 ms` + formatting `4.79 ms`). | Eliminate `qkv_ref` copy and optimize `per_seq` chunked GDN. |
