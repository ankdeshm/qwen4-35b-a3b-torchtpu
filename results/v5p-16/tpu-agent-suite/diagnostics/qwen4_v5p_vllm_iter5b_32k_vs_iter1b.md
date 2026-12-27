# TPU v5p XProf Diagnostic Report: vLLM-TorchTPU Iter 5B (QSA Code-Arm + `ple_state` `fori_loop` Patch) vs Baseline Iter 1B — 32K Prefill & Decode

**Profiler:** `xprof 2.24.4` (`~/.tpu-agent-suite/venvs/py312-478f73f1d84a/bin/python -m xprof.cli.xprof_cli`)  
**Workload:** `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, 40 layers = 30 GDN + 10 QSA, BF16 weights/KV, `TP=4`, `EP=1`, prefix caching ON, 4 TPU v5p chips `2x2x1` = 8 TensorCores + SparseCores, `max_num_batched_tokens=8192`, `max_num_seqs=64`, `max_model_len=131072`)  
**Trace Analyzed:** `vllm_iter5b_32k_qsa_ple` (`scratch_traces/vllm_iter5b_32k/plugins/profile/2026_12_26_07_50_34`, 4 ranks, 1.87 GB total, read wall time **242.2 s**)  
**Baseline Reference Traces:** `iter1b_bf16_tp4 prefill` (`2026_12_25_23_54_12`) and `iter1b_bf16_tp4 decode` (`2026_12_25_23_56_00`) from `qwen4_v5p_32k_report.md`; `iter3b_qsa64_rs prefill` (`2026_12_26_02_48_54`) for complete 4-chunk comparison.  
**Provenance Rule:** All latencies, shares, occurrences, HBM bandwidths, memory footprints, and HLO tensor shapes/layouts below are **measured** from `xprof 2.24.4` (`get_kpi_metrics`, `get_overview`, `get_roofline_model`, `get_hlo_stats`, `get_top_hlo_ops`, `get_hlo_op_profile`, `get_kernel_stats`, `get_memory_profile`, `get_kernel_utilization`, `get_llo_analysis`, `get_llo_static_analysis`, `analyze_async_overlap`, `events_db_info`, `query_events_db`, `get_graph_viewer`). Roofline floors (`35.98 ms` 10-layer QSA SoL, `384.65 ms` TP=4 EP=1 32K prefill SoL, `252.78 ms` TP=4 EP=4+HCSP SoL, `1.047 ms` c=1 32K decode SoL) are **modelled** reference anchors from `artifacts/roofline/qwen4_35b_a3b_v5p_roofline.md`. Bottleneck classifications and next-step recommendations are **inferred** from the measured data.

---

## 1. Executive Summary & Direct Before/After Verdict (`Iter 1B` → `Iter 5B`)

Both the `tpu-code-arm` QSA patch (`hyp-1-qsa-code-4495d93.patch`: MXU one-hot BF16 byte LUT `_lookup_table`, 4-token block-granularity page lookup, `_SPARSE_ATTN_BATCH=32`, fused native-layout `read_kv`, `pad_s` to multiple of 8, and `single_tok()` decode fast path) and the `ple_state` `fori_loop` `dynamic_slice` patch landed cleanly in serving and delivered **massive, IR-verified wins on both 32K prefill and 32K decode**:

| Regime & Metric | Iter 1B Baseline (Measured) | Iter 5B Post-Fix (Measured) | Delta / Speedup | Roofline SoL Floor (Modelled) | Remaining Gap vs SoL |
|---|---:|---:|---:|---:|---:|
| **32K Prefill — Chunk 0 (`0..8191`)** | `2,036.55 ms` | **`847.24 ms`** | **-1,189.3 ms (-58.4%, 2.40×)** | `95.3 ms` | `8.89×` |
| **32K Prefill — Chunk 1 (`8192..16383`)** | `2,579.69 ms` | **`1,047.97 ms`** | **-1,531.7 ms (-59.4%, 2.46×)** | `96.0 ms` | `10.92×` |
| **32K Prefill — Chunk 2 (`16384..24575`)** | `2,801.93 ms` | **`1,216.63 ms`** | **-1,585.3 ms (-56.6%, 2.30×)** | `96.4 ms` | `12.62×` |
| **32K Prefill — Chunk 3 (`24576..32767`)** | *trunc. 1,192.3 ms* *(est. ~2,820; Iter 3B: 2,530.29)* | **`1,235.33 ms`** | **-1,295.0 ms vs Iter 3B (2.05×)** | `97.0 ms` | `12.74×` |
| **32K Prefill — Full 4-Chunk Total** | *est. ~10,238 ms* *(Iter 3B: 9,152.25 ms)* | **`4,347.17 ms`** *(+ 48.70 ms 256-tok tail)* | **~2.36× vs Iter 1B (2.11× vs Iter 3B)** | **`384.65 ms`** *(EP=4+HCSP: `252.78 ms`)* | **`11.30×`** *(17.20× vs EP=4+HCSP)* |
| **32K Prefill — `qsa.py` Chunk 2 / 4-Chunk** | `2,572.64 ms` (**91.8%**) / *~9,380 ms* | **`893.91 ms` (73.5%)** / **`3,110.84 ms` (71.6%)** | **-1,678.7 ms on C2 (2.88×); ~3.0× 4C** | **`35.98 ms`** (10L QSA) | **`86.5×`** (down from ~250×) |
| **32K Prefill — `_PagedRows.slots` (`block_tables`)** | `910.20 ms` C2 (*~3,350 ms* 4C; Iter 3B `3,904 ms`) | **`41.44 ms` C2** / **`144.87 ms` 4C** (MXU LUT) | **-868.8 ms C2 (22.0×); ~-3.2 s 4C!** | `0.00 ms` | SparseCore offload **100% GONE** |
| **32K Decode — Steady Step (`XLA Modules`)** | `14.30 ms/step` *(self: `14.189 ms`)* | **`10.308 ms/step`** *(min 10.302, max 10.312; self: `10.196 ms`; +0.189 ms runner = 10.50 ms)* | **-3.99 ms/step (-27.9%, 1.39×)** | **`1.047 ms/step`** | **`9.85×`** (down from 13.7×) |
| **32K Decode — Layer-2 `ple_state.py`** | **`2.870 ms/step` (20.23%)** (`slice_bitcast_fusion` 3.19 GB copy!) | **`0.339 ms/step` (3.33%)** (`fori_loop` `dynamic_slice`) | **-2.531 ms/step (-88.2%, 8.46×)** | `~0.02 ms` | `mini-gather-slice` **100% GONE** |
| **32K Decode — `qsa.py` Sparse Decode** | `4.338 ms/step` (30.57%) | **`3.042 ms/step` (29.83%)** | **-1.296 ms/step (-29.9%, 1.43×)** | `~0.012 ms` delta | Still **#1** decode bottleneck (62% in 3-tile indexer) |
| **SparseCore Exposed Time (`rank0 SC 0`)** | `4,141.6 ms` (prefill) + `6.77 ms` (decode) | **`928.6 ms`** (entire 4-chunk + 31-step trace!) | **4.46× collapse** in exposed SC stalls | `0 ms` | Remaining SC time is `read_kv` + `ple.py` |

### Three Headline Diagnostic Findings in Iter 5B

1. **Question 1 Verified — `_PagedRows.slots` SparseCore offload is 100% GONE, and a NEW 549.4 ms retile copy (`copy.5245`) + `top_k` sort (563.4 ms) now dominate `qsa.py` prefill!**
   - `_PagedRows.slots` (`qsa.py:471`, `910.20 ms` on Chunk 2 in Iter 1B @ 0.38 GB/s; `1,056.84 ms` in Iter 3B @ 1.3 GB/s) disappeared completely. In its place, `_lookup_table` (`qsa.py:550`, `fusion.110` fused on-the-fly `iota_compare_fusion` + MXU BF16 matmul over `bf16[244,2]`) executes in **`6.30 µs/call` (`78.13 ms` across all 4 chunks = `1.80%` of prefill)**, plus `block_start_slots_for_table` (`qsa.py:604`, `59.34 ms` + minor math `7.4 ms` = `144.87 ms` total across 4 chunks) — a **22.0× speedup on Chunk 2 (`910.20 → 41.44 ms`)**!
   - **New Smoking Gun in Iter 5B Prefill (`copy.5245..5317`, `549.38 ms` across 4 chunks = `12.64%` of 32K prefill!):** Directly in `graph_viewer_prefill.txt` (L30840–L30846), `read_kv` (`qsa.py:620`) gathers `bf16[65792,2,256]` (67.37 MB) in native KV-pool layout **`{2,1,0:T(2,128)(2,1)}`** (`gather_offload_async_done`, **`653.31 ms` across 4 chunks** @ **415–479 GB/s**, 3.46× faster than Iter 1B's `599.9 ms/chunk` @ 211 GB/s!), **and then `jnp.moveaxis(kv, -2, 0)` forces XLA to insert `copy.5245..5317` converting `{2,1,0:T(2,128)(2,1)} → {2,0,1:T(8,128)(2,1)}`** (`56.36 µs/call × 956 calls × 10 layers` @ `1,113.3 GB/s` = **`549.38 ms`**!). Even though `pad_s` (`2051 → 2056`) made the `[65792] → [32,2056]` reshape a zero-cost `bitcast.50`, the `pack=2` tiling (`T(2,128)`) vs `T(8,128)` transpose still costs **146.5 ms/chunk**!
   - Together, **`qsa.py` is still `3,110.84 ms` (`71.60%` of 4-chunk 32K prefill, `86.5×` above the 35.98 ms QSA SoL)**: `#1` `read_kv` gather **`653.3 ms`** (`15.0%`), `#2` `top_k` bitonic sort **`563.4 ms`** (`13.0%`), `#3` `read_kv` retile copy `copy.5245` **`549.4 ms`** (`12.6%`), `#4` indexer other (`qsa.py:250-271/609`) **`410.2 ms`** (`9.4%`), `#5` QSA control/slices **`399.2 ms`** (`9.2%`), `#6` unfused sparse attn einsums/softmax **`345.0 ms`** (`7.9%`), `#7` MXU page LUT **`144.9 ms`** (`3.3%`). **Closing the remaining 11.3× gap to SoL now requires a Pallas/Mosaic block-sparse paged FlashAttention + tiled top-512 indexer kernel** (which eliminates materialized gather + `copy.5245` retile + unfused einsums + full bitonic sort simultaneously!).

2. **Question 2 Verified — `ple_state.py:74` `mini-gather-slice` full 3.19 GB pool copy is 100% GONE!**
   - In Iter 1B decode, `ple_state.py:74` consumed **`2.870 ms/step` (`20.23%`)** because XLA lowered `pool[page_ids]` via `slice_bitcast_fusion` (`1,867.6 µs` @ 1,123.6 GB/s) + `slice_bitcast_fusion.1` (`792.7 µs` @ 1,103.0 GB/s), copying the entire 3.19 GB `bf16[5730,544,1,2,256]` pool every decode step.
   - In Iter 5B decode (`graph_viewer_decode.txt` L102219–L102223 & L1774–L1777), there are **ZERO** `slice_bitcast_fusion` ops in `ple_state.py` (`read_states`). Instead, `while.556` (`ple_state.py:100`, `118.40 µs`) executes a 4×-unrolled `fori_loop` (16 iterations × 4 `dynamic-slice_dynamic-update-slice_fusion.8..11` ops at `ple_state.py:98`, `1.53–1.62 µs/call` @ 89–95 GB/s = `99.7 µs` total) slicing ONLY `bf16[64,152,1,2,256]` (155.6 KiB/req). Total `ple_state.py` time dropped **8.46×** from **`2.870 ms/step` → `0.339 ms/step`** (**`-2.531 ms/step` reclaimed!**), and dropped **6.8×** in prefill (`3.00 → 0.44 ms/chunk`).

3. **Question 3 — Remaining Top Bottlenecks & Exact Accounting of the `-3.99 ms/step` Decode Win (Plus New Decode Smoking Gun `copy.2875`!):**
   - **Exact 32K Decode Accounting (`14.189 → 10.196 ms` self / `14.30 → 10.308 ms` wall, `-3.993 ms/step`):** `ple_state.py` saved **`-2.531 ms/step`**, `qsa.py` saved **`-1.296 ms/step`** (MXU LUT saved `-0.696 ms`, `single_tok()` skipping 16-tok `per_token` scan saved `-0.593 ms`), and misc/MoE saved `-0.166 ms`.
   - **Remaining 32K Decode (`10.308 ms` vs `1.047 ms` SoL = 9.85×):** `#1` **QSA sparse decode `3.042 ms/step` (`29.8%`)** — of which **62% (`~1.88 ms/step`) is now the 3-tile pure-JAX indexer** (`top_k` sort `0.815 ms` + `qsa.py:609` pooled-key gather `0.319 ms` over-reading 4× wider `bf16[4096,2,256]` + `qsa.py:250` mask `0.307 ms` + tile loop `0.204 ms` + `qsa.py:263` gather `0.186 ms` + score `0.042 ms`, running **3 tiles** because `32,768 + generated tokens > 32,768` crosses into a 3rd 4,096-block tile!). `#2` **Unsharded 4-stream Hyper-Connections `2.006 ms/step` (`19.7%`, 16.2× above `0.124 ms` SoL)**; `#3` **MoE + router glue `1.615 ms/step` (`15.8%`: `routing_gmm` only `0.348 ms`, router+dispatch glue `1.267 ms`)**; `#4` **Non-QSA data formatting/copies `0.778 ms/step` (`7.6%`), led by the `#1` individual op left in decode: `copy.2875` (`180.0 µs`, `Arg_102.1`, copying the entire 134 MB `bf16[1048576,64]` PLE N-gram table every step just to gather 16 rows!)**; `#5` **81 TP `all-reduce` `0.564 ms/step` (`5.5%`)**; `#6` **Residual `ple_state` `0.339 ms/step` (`3.3%`)**; `#7` **GDN `0.337 ms/step` (`3.3%`, at `0.316 ms` SoL)**; `#8` **Wasted dense `rpa_v3` `0.257 ms/step` (`2.5%`)**.
   - **Remaining 32K Prefill (`4,347.17 ms` vs `384.65 ms` SoL = 11.30×):** `#1` **QSA `3,110.8 ms` (`71.6%`)**; `#2` **Unsharded Hyper-Connections `374.4 ms` (`8.6%`, 93.6 ms/chunk)**; `#3` **MoE `169.4 ms` (`3.9%`, near 135.2 ms EP=1 SoL)**; `#4` **Wasted dense `rpa_v3` `157.6 ms` (`3.6%`, 41.0% of full-model SoL — still unfixed!)**; `#5` **Collectives `133.8 ms` (`3.1%`, 324 AR)**; `#6` **Layer-2 PLE `ple.py:199` `102.6 ms` (`2.4%`, 5× SparseCore gather @ 3.2 GB/s vs 0.79 ms SoL)**; `#7` **GDN `82.2 ms` (`1.9%`, at 79.9 ms SoL)**.

---

## 2. Trace Coverage, Unified Timeline & Cross-Rank Audit

Unlike the phased Iter 1B captures (`prefill_only` + `decode_only`), `vllm_iter5b_32k` (`2026_12_26_07_50_34`) is a single unified 4.74-second trace covering **all 4 TPU v5p chips (`rank0`..`rank3`, 8 TensorCores + 4 SparseCores)** with **complete, untruncated** execution of the entire 32K prefill + tail chunk + 31 steady decode steps!

### 2.1 Device Coverage (`events_db` Non-Counter Op Counts)

| Rank | `TPU:0` `XLA Ops` | `TPU:1` `XLA Ops` | `TPU:0 SC 0` `Sparse Core Ops` | `XLA Modules` Runs (`TPU:0`) | 4-Chunk Prefill Sum (`TPU:0`) | 31-Step Decode Median / Min–Max (`TPU:0`) | Tail 256-Tok Chunk (`TPU:0`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`rank0`** | `1,397,619` | `1,397,619` | `51,774` (`928.4 ms`) | `183` | `4,347.17 ms` | `10.308 ms` (`10.302–10.312`) | `48.702 ms` |
| **`rank1`** | `1,397,619` | `1,397,619` | `51,774` (`930.3 ms`) | `183` | `4,346.91 ms` | `10.308 ms` (`10.302–10.312`) | `48.651 ms` |
| **`rank2`** | `1,397,619` | `1,397,619` | `51,774` (`931.5 ms`) | `183` | `4,345.71 ms` | `10.307 ms` (`10.302–10.358`) | `48.649 ms` |
| **`rank3`** | `1,397,619` | `1,397,619` | `51,774` (`928.7 ms`) | `183` | `4,347.53 ms` | `10.308 ms` (`10.302–10.361`) | `48.652 ms` |

- **Zero rank skew or partial capture:** Every single rank (`rank0`..`rank3`) and every TensorCore (`TPU:0`, `TPU:1`) carries identical `1,397,619` XLA op events and `51,774` SparseCore events, agreeing to `<0.05%` on prefill wall time and `<0.01 ms` on median decode step time.
- **Chronological timeline (`rank0` `TPU:0`):** `t = 13.25..4,361.46 ms`: 4 complete 8,192-token prefill chunks (`847.24`, `1,047.97`, `1,216.63`, `1,235.33 ms`, separated by `0.32 ms` of runner/sampler/checkpoint-id kernels) → `t = 4,361.82..4,410.52 ms`: 1 tail 256-token prefill chunk (`48.70 ms`, `bf16[1,256,2,2,256]`) → `t = 4,410.73..4,736.77 ms`: 31 consecutive 16-token-bucket decode steps (`10.308 ms` median forward + `0.189 ms` runner/sampler/argmax/placeholder scatter = `10.50 ms` step-to-step; **<0.01 ms** inter-module host gap!).

---

## 3. Requested KPI Metrics & What XProf Cannot See

All values copied verbatim from `xprof 2.24.4` (`get_kpi_metrics` and `get_overview` on the 4-rank session; single-rank `rank0` values match and are saved in `iter5b_32k/rank0_get_kpi_metrics.json`).

| Requested Field | `iter1b_prefill` (Ref) | `iter1b_decode` (Ref) | **`vllm_iter5b_32k_qsa_ple`** (Unified) | Source Tool | Provenance / Interpretation |
|---|---|---|---|---|---|
| `duty_cycle_percent` | `"98.3%"` | `"91.2%"` | **`"99.3%"`** | `get_kpi_metrics` | Whole-session `device_idle_time_percent = 0.4%` (`device_tf_op_percent = 99.9%`); zero host starvation (inter-step gaps are `~0.01 ms`). |
| `mxu_utilization_percent` | `null` *(unavailable)* | `null` *(unavailable)* | **`null`** *(unavailable)* | `get_kpi_metrics`, `get_kernel_utilization` | Hardware performance counters were not captured (`get_kernel_utilization` returned `devices: []`). Unknown, **not 0%**. Cost-model `compute_efficiency_percent` more than doubled from `1.34%` (`iter1b_prefill`) to **`2.86%`** (strict lower bound because Pallas custom calls carry 0 FLOPs). |
| `roofline_utilization` | `"563.55%"` | `"312.86%"` | **`"475.51%"`** | `get_kpi_metrics` | `provenance: "opaque_custom_call"`. **>100% is a static-cost-model artifact:** `async-update` (`gather_offload_async_start.*.update`) charges the full 3.19 GB KV pool on every call-update (**`438.44 TB` = 91.96% of all counted bytes** across the 8 TCs, reading `21.2M GB/s` per op!), inflating program BW above TPU v5p's `1,287.45 GiB/s` per-TC peak. |
| `peak_hbm_gib` | `90.02` GiB | `89.96` GiB | **`88.07`** GiB | `get_kpi_metrics` | `get_memory_profile` (`rank0`): `95.73 GiB` capacity, `86.94 GiB` heap + `1.13 GiB` stack (`92.0%` used, `7.66 GiB` free, `0.38%` frag) — **1.95 GiB lower peak HBM** than Iter 1B (`stack_reservation` fell `3.05 → 1.13 GiB`!). |
| `tc_idle_ms_average` | `"0.00"` ms | `"0.00"` ms | **`"0.00"`** ms | `get_overview` | Serving trace emits no step markers (`steptime_ms_average = "0.00"`). |
| `sc_idle_ms_average` | `null` | `null` | **`null`** | `none` | Not emitted by `xprof 2.24.4`. Measured `rank0 SparseCore 0` busy time (`analyze_async_overlap`): **`928.6 ms`** (25,887 calls, 100% exposed) — down **4.46×** from Iter 1B prefill's `4,141.6 ms`! |
| `tc_infeed_ms_average` | `"0.00"` ms | `"0.00"` ms | **`"0.00"`** ms | `get_overview` | Serving trace emits no step markers. |

### Opaque Custom Calls & LLO Debug Info Status
- **Opaque custom calls (`flops_provenance = "opaque_custom_call"`, `derived_flops_fraction = 0.0`):** `RPAm`, `RPAd`, `routing_gmm`, `fused_conv1d_gdn_per_seq`, `fused_conv1d_gdn_batched`, `output_reduce`, and `input_pack` account for `8.66%` (`3,280.7 ms` across 8 TCs) of whole-session device time with 0 cost-model FLOPs/bytes.
- **LLO Debug Info (`get_llo_analysis` & `get_llo_static_analysis` on `rank0`):** Returned **`status: UNAVAILABLE` (`reason: LLO_DATA_ABSENT`)** — this serving capture was taken without `--xla_xprof_register_llo_debug_info=true`, so Pallas custom calls are reported as opaque blocks with verbatim HLO shapes/layouts and wall times. (No re-capture needed for QSA/PLE diagnosis because both are pure-JAX HLO fully visible in `get_hlo_stats` and `get_graph_viewer`!)

---

## 4. Question 1: 32K Prefill — Before (`Iter 1B`) vs After (`Iter 5B`) & What Dominates `qsa.py` Now

### 4.1 Per-Chunk Breakdown Across All 4 Prefill Chunks (`Iter 5B`, `rank0` `TPU:0`, Reconciled to 99.8% of Wall Clock)

*(Note: Raw `Events` DB `self_time_ns` double-counts parent `conditional`/`while` wrappers by ~98 ms on Chunk 2; the table below reconciles per-chunk `Events` against exact non-overlapping `get_hlo_stats` self-time so every column sums to 99.6–99.9% of measured `XLA Modules` wall time.)*

| Prefill Subsystem / `qsa.py` Component | Iter 5B Chunk 0 (`0..8K`) | Iter 5B Chunk 1 (`8K..16K`) | **Iter 5B Chunk 2 (`16K..24K`)** | **Iter 1B Chunk 2 (Baseline)** | **Chunk 2 Delta (`5B − 1B`)** | Iter 5B Chunk 3 (`24K..32K`) | **Iter 5B 4-Chunk Sum (% 4C)** | Roofline SoL (32K EP=1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **QSA `read_kv` Gather (`qsa.py:620` SC `async-done`)** | `132.70 ms` | `173.56 ms` | **`173.63 ms`** | `599.92 ms` (`qsa.py:477`) | **-426.3 ms (3.46×)** | `173.41 ms` | **`653.31 ms` (15.03%)** | `0.00 ms` *(Flash)* |
| **QSA `top_k` Sort (`qsa.py:259/262`)** | `74.64 ms` | `99.44 ms` | **`194.30 ms`** | `244.28 ms` (`qsa.py:258/262`) | **-50.0 ms (1.26×)** | `194.98 ms` | **`563.36 ms` (12.96%)** | `0.72 ms` *(VPU)* |
| **QSA `read_kv` Retile Copy (`qsa.py:620` `copy.5245..5317`)** | `109.77 ms` | `146.54 ms` | **`146.53 ms`** | `172.11 ms` (`remat_comp`) | **-25.6 ms (1.17×)** | `146.54 ms` | **`549.38 ms` (12.64%)** | `0.00 ms` *(Flash)* |
| **QSA Indexer Other (`qsa.py:250-271/609`)** | `64.27 ms` | `85.39 ms` | **`130.37 ms`** | `50.49 ms` *(score only)* | *(incl. tile loop + pool gather)* | `130.20 ms` | **`410.23 ms` (9.44%)** | `~4.5 ms` |
| **QSA Control / Slices / Masks (`qsa.py` misc)** | `82.57 ms` | `104.93 ms` | **`105.68 ms`** | `402.23 ms` | **-216.7 ms** *(comb. w/ above)* | `105.98 ms` | **`399.17 ms` (9.18%)** | `~2.4 ms` |
| **QSA Sparse Attn Einsums + Softmax (`qsa.py:330-336`)** | `68.93 ms` | `92.04 ms` | **`92.04 ms`** | `193.41 ms` | **-101.4 ms (2.10×)** | `92.04 ms` | **`345.04 ms` (7.94%)** | `6.36 ms` |
| **QSA Page-Table LUT (`qsa.py:550` MXU + `:604`)** | `26.51 ms` | `35.44 ms` | **`41.44 ms`** | **`910.20 ms` (`qsa.py:471` SC!)** | **-868.8 ms (22.0×!!)** | `41.49 ms` | **`144.87 ms` (3.33%)** | `0.00 ms` |
| **QSA `read_kv` Other (`qsa.py:620` reshape/misc)** | `7.42 ms` | `9.91 ms` | **`9.92 ms`** | *(in above)* | — | `9.93 ms` | **`37.18 ms` (0.86%)** | `0.00 ms` |
| **SUBTOTAL: Pure-JAX `qsa.py`** | **`566.81 ms`** (66.9%) | **`747.25 ms`** (71.3%) | **`893.91 ms` (73.5%)** | **`2,572.64 ms` (91.8%)** | **-1,678.7 ms (2.88×!)** | **`894.57 ms`** (72.4%) | **`3,102.54 ms` (71.37%)** *(`get_hlo_stats`: `3,110.84 ms` = `71.60%`)* | **`35.98 ms`** *(10L QSA)* |
| **Hyper-Connections (`hyperconnection.py`, unsharded)** | `93.58 ms` | `93.55 ms` | **`93.60 ms`** | `93.52 ms` | `+0.08 ms` | `93.61 ms` | **`374.35 ms` (8.61%)** | `86.0 ms` *(HCSP: `21.5 ms`)* |
| **MoE (`routing_moe` + router, EP=1)** | `44.05 ms` | `41.90 ms` | **`41.83 ms`** | `43.98 ms` | `-2.15 ms` | `41.62 ms` | **`169.40 ms` (3.90%)** | `135.2 ms` *(EP=4: `68 ms`)* |
| **Wasted Dense `rpa_v3` (`RPAm`, `layers/attention/qsa.py:156`)** | `11.03 ms` | `29.95 ms` | **`48.87 ms`** | `48.47 ms` | `+0.40 ms` | `67.80 ms` | **`157.64 ms` (3.63%)** | **`0.00 ms`** *(discarded!)* |
| **Collectives (81 TP `all-reduce`/chunk = 324 AR)** | `32.92 ms` | `33.87 ms` | **`33.68 ms`** | `32.37 ms` | `+1.31 ms` | `33.29 ms` | **`133.75 ms` (3.08%)** | `91.9 ms` *(ICI floor)* |
| **Layer-2 PLE N-Gram (`ple.py:199` 5× SC gather)** | `25.61 ms` | `25.67 ms` | **`25.67 ms`** | `25.68 ms` | `-0.01 ms` | `25.67 ms` | **`102.61 ms` (2.36%)** | **`0.79 ms`** |
| **GDN Linear Attention (30 layers)** | `20.47 ms` | `20.57 ms` | **`20.57 ms`** | `20.59 ms` | `-0.02 ms` | `20.57 ms` | **`82.19 ms` (1.89%)** | **`79.9 ms`** *(at SoL!)* |
| **Layer-2 `ple_state.py` (`fori_loop` `dynamic_slice`)** | `0.44 ms` | `0.44 ms` | **`0.44 ms`** | `3.00 ms` | **-2.56 ms (6.8×)** | `0.44 ms` | **`1.77 ms` (0.04%)** | `~0.1 ms` |
| **Other (dense proj, norms, logits, copies)** | `49.32 ms` | `52.86 ms` | **`56.09 ms`** | `~55 ms` | `~0 ms` | `56.08 ms` | **`214.35 ms` (4.93%)** | — |
| **Sum of Attributed Ops** | `844.23 ms` | `1,046.05 ms` | `1,214.67 ms` | — | — | `1,233.65 ms` | `4,338.61 ms` | — |
| **Measured `XLA Modules` Wall Clock (`TPU:0`)** | **`847.24 ms`** | **`1,047.97 ms`** | **`1,216.63 ms`** | **`2,801.93 ms`** | **-1,585.30 ms (-56.6%, 2.30×)** | **`1,235.33 ms`** | **`4,347.17 ms` (100%)** | **`384.65 ms`** |

### 4.2 HLO IR Proof of What Changed Inside `qsa.py`

1. **Proof `_PagedRows.slots` SparseCore Offload Is 100% Gone (`qsa.py:550` `_lookup_table`):**
   - In `graph_viewer_prefill.txt` (L30809, `fused_computation.307`), the 2-D `s32[64,244]` gather (`gather_offload_async_done`, `79.7 µs/call`, 0.38 GB/s in Iter 1B; `767.4 µs/call` 71%-scalar TC `gather_fusion` in Iter 3B) is completely gone and replaced by:
     ```
     fusion.110 = s32[32,513,2]{1,2,0:T(2,128)} fusion(add_select_fusion.5, get-tuple-element.9737)
       fused_computation.307:
         param_0 = s32[32,513]{1,0:T(8,128)S(1)}              // VMEM-resident block->page indices (513 = 512 top + 1 tail!)
         iota_compare_fusion.13 = pred[32,513,244]            // fused on-the-fly one-hot (never spilled to HBM!)
         param_1 = bf16[244,2]{0,1:T(2,128)(2,1)}             // 976 B hoisted 2-byte page table LUT
         convolution.628 = f32[32,513,2]                      // MXU one-hot matmul!
         ROOT convert_element_type = s32[32,513,2]
     ```
   - Measured latency: **`6.30–6.33 µs/call` × 956 calls × 10 layers = `60.2 ms` (plus `17.9 ms` in indexer LUT calls = `78.13 ms` across ALL 4 chunks!)**. Page-table lookup dropped **22.0×** on Chunk 2 (`910.20 → 41.44 ms`).

2. **New Smoking Gun in Iter 5B Prefill: `copy.5245..5317` Retile/Transpose Copy After `read_kv` (`549.38 ms` = `12.64%` of 32K Prefill!):**
   - In `graph_viewer_prefill.txt` (L30840–L30846):
     ```
     L30840: gather_offload_async_done = bf16[65792,2,256]{2,1,0:T(2,128)(2,1)} call-done(gather_offload_async_start.update)  // 65.6-75.6 us @ 415-479 GB/s (653.3 ms / 4C)
     L30841: copy.5245                 = bf16[65792,2,256]{2,0,1:T(8,128)(2,1)} copy(gather_offload_async_done)               // 56.36 us @ 1,113.3 GB/s (549.4 ms / 4C!)
     L30846: bitcast.50                = bf16[32,2,2056,1,256]{4,2,0,3,1:T(8,128)(2,1)} bitcast(copy.5245)                    // zero-cost reshape thanks to pad_s -> 2056!
     ```
   - **Root cause:** `read_kv()` (`qsa.py:620`) gathers `65,792` token slots (`32 × 2,056`) in one native-layout SparseCore gather (`bf16[65792,2,256]{2,1,0:T(2,128)(2,1)}`, 67.37 MB, **2.2× faster BW** than Iter 1B: `415–479 GB/s` vs `211 GB/s`). Padding to `2,056` (multiple of 8) succeeded in making `[65792] → [32,2056]` a zero-cost `bitcast.50`, **but** `jnp.moveaxis(kv, -2, 0)` (separating `K` and `V` along `pack=2`) forces XLA to re-tile and transpose the entire 67.37 MB tensor from `{2,1,0:T(2,128)(2,1)}` to `{2,0,1:T(8,128)(2,1)}` in HBM on every single call (`56.36 µs × 9,560 calls = 549.38 ms`, running at `1,113.3 GB/s` = 86.5% HBM peak!).
   - **Why pure-JAX hits a wall here:** Even if a code-arm tweak eliminated `copy.5245` (`-549 ms`), pure-JAX `qsa.py` would still spend `653 ms` (materialized KV gather) + `563 ms` (`top_k` sort) + `410 ms` (indexer loop/gather) + `399 ms` (control) + `345 ms` (unfused einsums) = **`~2,560 ms`** vs the **`35.98 ms` QSA SoL**! Moving QSA to a **Pallas/Mosaic block-sparse paged FlashAttention + tiled indexer kernel** eliminates `read_kv` gather + `copy.5245` + unfused einsums + full bitonic sort simultaneously!

---

## 5. Question 2: 32K Decode — Before (`Iter 1B`) vs After (`Iter 5B`) & Verification of `ple_state` Fix

### 5.1 Direct Per-Step 32K Decode Comparison (`Iter 1B` `14.30 ms` → `Iter 5B` `10.308 ms`, `-3.99 ms/step` / `1.39×`)

| Decode Subsystem | Iter 1B Decode (`ms/step`, % of `14.189 ms` self) | **Iter 5B Decode (`ms/step`, % of `10.196 ms` self)** | **Delta (`5B − 1B`)** | Speedup | Roofline SoL (`c=1, 32K`) |
|---|---:|---:|---:|---:|---:|
| **1. `qsa.py` Sparse Decode (all lines)** | `4.3378 ms` (30.57%) | **`3.0416 ms` (29.83%)** | **`-1.2962 ms`** | **1.43×** | `~0.012 ms` delta |
| **2. `hyperconnection.py` (unsharded 4-stream)** | `1.8900 ms` (13.32%) | **`2.0062 ms` (19.68%)** | `+0.1162 ms` | 0.94× | `0.124 ms` (`16.2×` gap) |
| **3. MoE + Router (`moe.py` + `router.py`)** | `1.6906 ms` (11.91%) | **`1.6153 ms` (15.84%)** (`gmm` 0.348 + glue 1.267) | `-0.0753 ms` | 1.05× | `~0.24 ms` |
| **4. Other (dense proj, norms, `copy.2875` 180 µs, misc)** | `2.0473 ms` (14.43%) | **`1.8671 ms` (18.31%)** (`empty` copies 1.152 + proj/norm 0.715) | `-0.1802 ms` | 1.10× | — |
| **5. Collectives (81 TP `all-reduce`)** | `0.5739 ms` (4.04%) | **`0.5639 ms` (5.53%)** | `-0.0100 ms` | 1.02× | `0.331 ms` |
| **6. Layer-2 `ple_state.py`** | **`2.8704 ms` (20.23%)** | **`0.3393 ms` (3.33%)** | **`-2.5311 ms`** | **8.46×!!** | `~0.02 ms` |
| **7. GDN Linear Attention (30 layers)** | `0.3506 ms` (2.47%) | **`0.3368 ms` (3.30%)** | `-0.0138 ms` | 1.04× | `0.316 ms` *(at SoL!)* |
| **8. Wasted Dense `rpa_v3` (`RPAd` + `RPAm`)** | `0.2689 ms` (1.90%) | **`0.2574 ms` (2.52%)** | `-0.0115 ms` | 1.04× | `0.000 ms` |
| **9. Layer-2 PLE N-Gram (`ple.py`)** | `0.1600 ms` (1.13%) | **`0.1465 ms` (1.44%)** | `-0.0135 ms` | 1.09× | — |
| **Total Self Time (`get_hlo_stats` / TC-step)** | `14.189 ms/step` | **`10.196 ms/step`** | **`-3.993 ms/step`** | **1.39×** | — |
| **Measured Forward Wall (`XLA Modules` `TPU:0`)** | **`14.30 ms/step`** *(steady)* | **`10.308 ms/step`** *(31 steps: 10.302–10.312)* | **`-3.992 ms/step` (-27.9%)** | **1.39×** | **`1.047 ms/step`** |

### 5.2 HLO IR Verification: `ple_state.py:74` `mini-gather-slice` Full-Pool Copy Is 100% GONE!

- **Iter 1B Baseline (`ple_state.py:74` = `2.8704 ms/step`):**
  - `slice_bitcast_fusion` (`bf16[5730,384,2,256]`, 2.25 GB): **`1,867.61 µs`** @ `1,123.6 GB/s`
  - `slice_bitcast_fusion.1` (`bf16[5730,160,2,256]`, 0.94 GB): **`792.68 µs`** @ `1,103.0 GB/s`
  - `gather_fusion.61` + `gather_fusion.62`: **`127.41 µs`**
  - Other (`write_states` / `slice` / `copy`): `82.7 µs`
- **Iter 5B Post-Fix (`ple_state.py` = `0.3393 ms/step`, -88.2% / 8.46× faster):**
  - **Zero** `slice_bitcast_fusion` ops in `read_states` (the only matching op in `ple_state.py` is a 1.0 µs `dynamic-slice_bitcast_fusion.2` on `[9, 8192]` inside `write_states` at `ple_state.py:207`).
  - Exact IR in `graph_viewer_decode.txt` (L102219–L102223, L1774–L1777):
    ```
    empty.2 = bf16[64,152,1,2,256]{4,3,2,1,0:T(2,128)(2,1)} custom-call(), custom_call_target="AllocateBuffer"
    while.556 = (... bf16[64,152,1,2,256], s32[64], bf16[5730,544,1,2,256] ...) while(tuple.5824)          // 118.40 us (16 iters, 4x unrolled = 64 req slots)
      dynamic-slice_dynamic-update-slice_fusion.8..11 = bf16[64,152,1,2,256] fusion(...)                    // 1.53-1.62 us x 16 x 4 = 99.7 us @ 89-95 GB/s!
    copy.2840 = bf16[64,152,1,2,256]{0,4,3,1,2:T(8,128)(2,1)} copy(get-tuple-element.8648)                  // 19.18 us @ 484 GB/s
    ```
  - **Remaining residual (`0.339 ms/step`, 3.33%):** `while.556` runs 16 unrolled iterations over all `max_num_seqs=64` slots (and slices `152` tokens instead of `48` needed for `state_elems=24,592`) even at `c=1`. This is now tiny (`0.34 ms` vs `2.87 ms`), leaving `-2.53 ms/step` cleanly banked.

### 5.3 Decode `qsa.py` Attribution (`4.338 → 3.042 ms/step`, `-1.296 ms/step`) & New Decode Smoking Gun (`copy.2875`)

- **What `hyp-1-qsa-code-4495d93.patch` saved in 32K decode:**
  - `_PagedRows.slots` (`qsa.py:471` `0.835 ms`) → `_lookup_table` (`qsa.py:550` `0.086 ms` + `:590/591` `0.053 ms` = `0.139 ms`): **`-0.696 ms/step` (6.0× faster!)**.
  - Serial 16-token `per_token` scan (`qsa.py:417` `0.710 ms`) → `single_tok()` fast path (`qsa.py:488/498` `0.117 ms`): **`-0.593 ms/step` (6.1× faster!)**.
- **What now dominates 32K decode `qsa.py` (`3.042 ms/step` = 29.8%):**
  - **62% (`~1.88 ms/step`) is the 3-tile pure-JAX Indexer (`_topk_for_req`):**
    1. `top_k` bitonic sort (`qsa.py:259` `0.608 ms` + `:262` `0.208 ms`): **`0.815 ms/step`** (`19.0 µs/call × 3 tiles × 10L` @ 1.6 GB/s). Runs **3 tiles** because prompt + generated tokens exceeds 32,768 (`visible_blocks > 8,192` → 3rd 4,096-block tile!).
    2. Indexer pooled-key gather (`qsa.py:609`, `gather_offload_async_done`, `bf16[4096,2,256]`): **`0.319 ms/step`** (`8.5–9.1 µs/call × 3 tiles × 10L` @ 214–237 GB/s) — **over-reads 4× wider width (`2×256 = 512 bf16`) just to extract `_POOLED_KEY_HEAD` (`128 bf16`)**!
    3. Pooled-key mask/slice (`qsa.py:250`, `broadcast_select_fusion` `bf16[4096,1,1,128]`): **`0.307 ms/step`** (`10.2 µs/call × 3 tiles × 10L` @ 96 GB/s).
    4. Indexer tile loop (`qsa.py:271` `while` + `dynamic_slice`): **`0.204 ms/step`**.
    5. Top-512 block-ID merge gather (`qsa.py:263` `gather_fusion`): **`0.186 ms/step`**.
  - Actual sparse attention KV read (`qsa.py:620`, `0.118 ms`) + attention mask/einsums (`qsa.py:326/330/336`, `0.209 ms`) is only **`0.33 ms/step`**!
- **New Decode Smoking Gun — `#1` Individual Op in Iter 5B Decode (`copy.2875`, `0.180 ms/step` = `1.77%`):**
  - In `graph_viewer_decode.txt` (L102734–L102741): `copy.2875 = bf16[1048576,64]{1,0:T(8,128)(2,1)} copy(param.448)` (`op_name="Arg_102.1"`, `180.02 µs @ 694.3 GB/s`) feeds `gather_fusion.55/60/61` (`bf16[16,64]`). XLA is copying a **134.2 MB PLE N-gram embedding table** on every single decode step to retile it before gathering 16 rows! Fixing its parameter layout eliminates `0.18 ms/step` (`1.75%` decode) for free.

---

## 6. Ranked Bottleneck Levers (Prefill & Decode) vs TPU v5p Roofline Floor

### 6.1 Unified Lever Ranking (Strictly Descending by Phase Share, Matching `profiling-result.levers`)

| Rank | Phase | Kind | Target / Trace Name | Share % | Measured Cost | Roofline Floor / % Peak | Next Actionable Step |
|---:|---|---|---|---:|---|---|---|
| **1** | **Prefill** | `kernel-block` | `qsa.py` `read_kv` gather (`653.3 ms`) + `copy.5245` retile (`549.4 ms`) + sparse attn einsums (`345.0 ms`) + control (`436.4 ms`) (`gather_offload_async_done.8`) | **45.80%** | `1,984.1 ms` / 4 chunks (`496 ms/chunk` avg) | `35.98 ms` 10L QSA SoL (`read_kv` @ 32–37% HBM peak) | **Pallas/Mosaic block-sparse paged FlashAttention kernel** coalescing unique 4-token blocks across a query tile in VMEM (eliminates gather + `copy.5245` + unfused einsums simultaneously!). |
| **2** | **Decode** | `kernel-block` | `qsa.py` sparse decode (`3.042 ms/step`: 3-tile indexer `1.88 ms` [`top_k.457` `0.815 ms`, `qsa.py:609` `0.319 ms`, `qsa.py:250` `0.307 ms`], attn `0.33 ms`, LUT `0.14 ms`) | **29.77%** | `3.042 ms/step` | `~0.012 ms` 1K→32K SoL delta (`top_k` @ 0.1% HBM) | **Pallas/Mosaic fused tiled indexer + block-sparse decode kernel** (also cap indexer tiles to `ceil(visible_blocks/tile)` / eliminate 4× over-read of `bf16[4096,2,256]` for 128-dim pooled keys). |
| **3** | **Prefill** | `kernel-block` | `qsa.py` indexer (`top_k.185` sort `563.4 ms` + indexer loop/pool gather `410.2 ms` + MXU page LUT `144.9 ms`) | **25.73%** | `1,118.5 ms` / 4 chunks (`366 ms` on Chunk 2) | `0.72 ms` VPU sort SoL (`top_k` @ 2.5% HBM peak) | **Pallas/Mosaic query-tiled pooled-key scoring + partial top-512 kernel** (replaces full `f32[64,4096]` XLA bitonic sort). |
| **4** | **Decode** | `sharding-overhead` | Unsharded 4-stream Hyper-Connections (`hyperconnection.py`) | **19.68%** | `2.006 ms/step` | `0.124 ms` SoL (`16.2×` gap) | Fuse Hyper-Connection 4-stream mix/combine/RMSNorm into a single Pallas/VMEM kernel (or evaluate `--enable-hc-sp` for prefill+decode trade-off). |
| **5** | **Decode** | `other` | MoE router (`0.608 ms`) + dispatch/padding glue (`0.659 ms`) vs `routing_gmm` (`0.348 ms`) | **15.84%** | `1.615 ms/step` | `~0.24 ms` SoL | Fuse router `softmax_topk` + dispatch glue and avoid 16-token padding work for `c=1` decode. |
| **6** | **Prefill** | `sharding-overhead` | Unsharded 4-stream Hyper-Connections (`hyperconnection.py`, `[8192, 8192]`) | **8.61%** | `374.4 ms` / 4 chunks (`93.6 ms/chunk`) | `86.0 ms` EP=1 / `21.5 ms` HCSP SoL | Enable `--enable-hc-sp` (proven 2.59× win in Iter 3A once redundant HCSP `all-gather`s are fixed) or fuse HC in Pallas. |
| **7** | **Decode** | `exposed-collective` | 81 synchronous TP `all-reduce` collectives (`bf16[16,2048]`) | **5.53%** | `0.564 ms/step` (`7.0 µs/AR`) | `0.331 ms` ICI floor | Keep TP=4 for low-latency decode; overlap collectives where possible. |
| **8** | **Prefill** | `kernel-block` | Unconditional dense `rpa_v3` (`RPAm-p_544-bq_256_128-bkv_1088_544.14`, `layers/attention/qsa.py:156`, 100% discarded on sparse tokens!) | **3.63%** | `157.6 ms` / 4 chunks (`11.0+30.0+48.9+67.8 ms`) | `0.00 ms` SoL (**41.0% of full-model SoL!**) | **Immediate code-arm fix (`layers/attention/qsa.py:156`):** lightweight KV-cache scatter + gate `rpa_v3` on `jnp.any(~sparse)` to reclaim `~150 ms` on 32K prefill (and `>2.5 s` at 128K!). |
| **9** | **Decode** | `kernel-block` | Residual Layer-2 `ple_state.py` (`while.556` 16-iter `fori_loop` over 64 req slots + `dynamic-slice` `bf16[64,152,1,2,256]`) | **3.33%** | `0.339 ms/step` *(down 8.46× from `2.870 ms`!)* | `~0.02 ms` | Optional minor follow-up: slice 48 tokens instead of 152 and cap loop to active seqs (`~0.25 ms/step` max headroom; low priority vs QSA & HC). |
| **10** | **Prefill** | `kernel-block` | Layer-2 PLE N-gram lookup (`ple.py:199`, 5× SparseCore `gather_offload` @ 3.2–4.3 GB/s) | **2.36%** | `102.6 ms` / 4 chunks (`25.7 ms/chunk`) | `0.79 ms` SoL (`0.3%` HBM peak) | Coalesce/deduplicate token IDs or optimize PLE N-gram table layout to raise gather BW above 3.2 GB/s. |
| **11** | **Decode** | `other` | Full 134 MB PLE N-gram table layout copy (`copy.2875`, `Arg_102.1`, `bf16[1048576,64]` @ 694 GB/s) before 16-row gather | **1.77%** | `0.180 ms/step` (`#1` individual decode op!) | `0.00 ms` | Pre-pack `Arg_102.1` embedding table in `{1,0:T(8,128)(2,1)}` layout at load time so XLA never copies 134 MB per decode step. |

*(Note: For Pallas custom calls whose files reside only in the server container image — `RPAm`, `RPAd`, `routing_gmm`, `fused_conv1d_gdn`, `output_reduce`, `input_pack` — `source_file` is omitted because no running server was provided for container introspection. For `qsa.py` and `ple_state.py`, host source paths point to the local baseline files in `scratch_src/qwen4_exp/kernels/`; Iter 5B ran with `hyp-1-qsa-code-4495d93.patch` and the `ple_state` `fori_loop` `dynamic_slice` patch applied.)*

---

## 7. Top-30 HLO Operations & Custom-Call Shapes (`vllm_iter5b_32k_qsa_ple`)

### 7.1 32K Prefill Top-30 HLO Ops (`pid=12253850093656105157`, All 4 Chunks per TC)

| # | Trace Name | HLO Op | Category | Self % | Self ms (4 Chunks) | Occ/Unit | Per-Call (µs) | HBM BW (GB/s) | Fusion | Fused With | Source (`file:line`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `gather_offload_async_done.8` | `call-done` | async-done | 1.66% | 72.2384 | 956.0 | 75.56 | 415.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 2 | `gather_offload_async_done.7` | `call-done` | async-done | 1.57% | 68.0812 | 956.0 | 71.21 | 440.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 3 | `gather_offload_async_done.6` | `call-done` | async-done | 1.51% | 65.5876 | 956.0 | 68.61 | 457.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 4 | `gather_offload_async_done.9` | `call-done` | async-done | 1.50% | 65.2236 | 956.0 | 68.23 | 459.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 5 | `gather_offload_async_done.5` | `call-done` | async-done | 1.50% | 65.1145 | 956.0 | 68.11 | 460.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 6 | `gather_offload_async_done.4` | `call-done` | async-done | 1.49% | 64.8590 | 956.0 | 67.84 | 462.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 7 | `gather_offload_async_done` | `call-done` | async-done | 1.47% | 63.9661 | 956.0 | 66.91 | 468.9 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 8 | `gather_offload_async_done.2` | `call-done` | async-done | 1.47% | 63.7909 | 956.0 | 66.73 | 470.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 9 | `gather_offload_async_done.3` | `call-done` | async-done | 1.44% | 62.7698 | 956.0 | 65.66 | 477.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 10 | `gather_offload_async_done.1` | `call-done` | async-done | 1.44% | 62.6644 | 956.0 | 65.55 | 478.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 11 | `copy.5245` | `copy` | data formatting | 1.24% | 53.8906 | 956.0 | 56.37 | 1113.1 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 12 | `copy.5293` | `copy` | data formatting | 1.24% | 53.8830 | 956.0 | 56.36 | 1113.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 13 | `copy.5309` | `copy` | data formatting | 1.24% | 53.8800 | 956.0 | 56.36 | 1113.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 14 | `copy.5285` | `copy` | data formatting | 1.24% | 53.8793 | 956.0 | 56.36 | 1113.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 15 | `copy.5269` | `copy` | data formatting | 1.24% | 53.8786 | 956.0 | 56.36 | 1113.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 16 | `copy.5277` | `copy` | data formatting | 1.24% | 53.8780 | 956.0 | 56.36 | 1113.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 17 | `copy.5261` | `copy` | data formatting | 1.24% | 53.8738 | 956.0 | 56.35 | 1113.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 18 | `copy.5301` | `copy` | data formatting | 1.24% | 53.8701 | 956.0 | 56.35 | 1113.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 19 | `copy.5253` | `copy` | data formatting | 1.24% | 53.8675 | 956.0 | 56.35 | 1113.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 20 | `copy.5317` | `copy` | data formatting | 1.24% | 53.8363 | 956.0 | 56.31 | 1114.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:620:15` |
| 21 | `top_k.185` | `sort` | sort | 1.05% | 45.5207 | 735.0 | 61.93 | 31.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 22 | `top_k.265` | `sort` | sort | 1.03% | 44.6468 | 735.0 | 60.74 | 32.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 23 | `top_k.449` | `sort` | sort | 1.03% | 44.6452 | 735.0 | 60.74 | 32.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 24 | `top_k.493` | `sort` | sort | 1.03% | 44.6452 | 735.0 | 60.74 | 32.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 25 | `top_k.537` | `sort` | sort | 1.03% | 44.6447 | 735.0 | 60.74 | 32.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 26 | `top_k.585` | `sort` | sort | 1.03% | 44.6431 | 735.0 | 60.74 | 32.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 27 | `top_k.337` | `sort` | sort | 1.03% | 44.6423 | 735.0 | 60.74 | 32.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 28 | `top_k.401` | `sort` | sort | 1.03% | 44.6416 | 735.0 | 60.74 | 32.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 29 | `top_k.641` | `sort` | sort | 1.03% | 44.6409 | 735.0 | 60.74 | 32.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 30 | `top_k.689` | `sort` | sort | 1.03% | 44.6355 | 735.0 | 60.73 | 32.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |

#### Distinct Custom-Call Shapes & Layouts — 8,192-Token Prefill (`pid=12253850093656105157`)

| Custom Call Trace Name | Per-Call (µs) | Source Dispatcher | Operands (verbatim `dtype[dims]{layout}`) | Outputs (verbatim `dtype[dims]{layout}`) |
|---|---:|---|---|---|
| `RPAm-p_544-bq_256_128-bkv_1088_544.14` | 3899.64 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `routing_gmm-local-local-g256-m65536-k2048-k2128-n2048-tm256-tk2128-tn2048.40.rows_hbm` | 1289.75 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[256]{0:T(256)}`; `s32[1]{0:T(128)}`; `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}`; `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`; `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`; `s32[65792]{0:T(1024)}`; `s32[65792]{0:T(1024)}` | `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `output_reduce-t_8192_k_8-h_2048.40` | 587.21 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[84480]{0:T(1024)}`; `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}` | `bf16[8192,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c64.47` | 514.80 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[8192,1,2048]{2,1,0:T(1,128)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `input_pack_b8192_d2048_t512.41.in_hbm_ref_x` | 29.96 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `bf16[8192,2048]{1,0:T(8,128)(2,1)}` | `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `RPAd-p_544-bq_1_1-bkv_16864_16864.15` | 2.12 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.32` | 1.28 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)S(6)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `f32[8192,1,2048]{2,1,0:T(1,128)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

#### Distinct Custom-Call Shapes & Layouts — 256-Token Tail Prefill (`pid=4838167726369240992`)

| Custom Call Trace Name | Per-Call (µs) | Source Dispatcher | Operands (verbatim `dtype[dims]{layout}`) | Outputs (verbatim `dtype[dims]{layout}`) |
|---|---:|---|---|---|
| `RPAm-p_544-bq_128_128-bkv_1088_544.12` | 277.77 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,256,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[256,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,256,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `routing_gmm-local-local-g256-m2048-k2048-k2128-n2048-tm32-tk2128-tn2048.47.rows_hbm` | 90.97 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[256]{0:T(256)}`; `s32[1]{0:T(128)}`; `bf16[256,8,2,128]{3,2,1,0:T(2,128)(2,1)}`; `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`; `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`; `s32[2048]{0:T(1024)}`; `s32[2048]{0:T(1024)}` | `bf16[2048,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c64.30` | 16.39 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)}`; `s32[256]{0:T(256)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[256,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[256,1,128]{2,1,0:T(1,128)S(1)}`; `f32[256,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[256,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[256,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `output_reduce-t_256_k_8-h_2048.52` | 10.05 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[5120]{0:T(1024)}`; `bf16[2048,8,2,128]{3,2,1,0:T(2,128)(2,1)}` | `bf16[256,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.59` | 4.56 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)S(6)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `f32[256,1,2048]{2,1,0:T(1,128)}`; `f32[256,1,128]{2,1,0:T(1,128)S(1)}`; `f32[256,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[256,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[256,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `input_pack_b256_d2048_t128.50.in_hbm_ref_x` | 2.44 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `bf16[256,2048]{1,0:T(8,128)(2,1)}` | `bf16[256,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `RPAd-p_544-bq_1_1-bkv_16864_16864.10` | 1.93 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,256,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[256,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,256,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

---

### 7.2 32K Decode Top-30 HLO Ops (`pid=10550531293462408290`, 31-Step Average per TC)

| # | Trace Name | HLO Op | Category | Self % | Self ms / Step | Occ/Unit | Per-Call (µs) | HBM BW (GB/s) | Fusion | Fused With | Source (`file:line`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `copy.2875` | `copy` | data formatting | 1.77% | 0.1800 | 1.0 | 180.02 | 694.3 | `null` | — | `empty in trace` |
| 2 | `while.556` | `while` | while | 1.16% | 0.1184 | 1.0 | 118.40 | 2.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:100:15` |
| 3 | `top_k.457` | `sort` | sort | 0.56% | 0.0572 | 3.0 | 19.08 | 1.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 4 | `top_k.369` | `sort` | sort | 0.56% | 0.0572 | 3.0 | 19.08 | 1.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 5 | `top_k.561` | `sort` | sort | 0.56% | 0.0571 | 3.0 | 19.05 | 1.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 6 | `top_k.609` | `sort` | sort | 0.56% | 0.0571 | 3.0 | 19.04 | 1.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 7 | `top_k.653` | `sort` | sort | 0.56% | 0.0571 | 3.0 | 19.03 | 1.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 8 | `top_k.697` | `sort` | sort | 0.56% | 0.0571 | 3.0 | 19.02 | 1.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 9 | `top_k.413` | `sort` | sort | 0.56% | 0.0571 | 3.0 | 19.02 | 1.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 10 | `top_k.505` | `sort` | sort | 0.56% | 0.0571 | 3.0 | 19.02 | 1.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 11 | `top_k.217` | `sort` | sort | 0.50% | 0.0506 | 3.0 | 16.86 | 1.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 12 | `top_k.291` | `sort` | sort | 0.49% | 0.0503 | 3.0 | 16.76 | 1.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:259:32` |
| 13 | `broadcast_select_fusion.30` | `fusion` | loop fusion | 0.30% | 0.0308 | 3.0 | 10.25 | 95.5 | `broadcast_select_fusion.30` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:250:19` |
| 14 | `broadcast_select_fusion.3` | `fusion` | loop fusion | 0.30% | 0.0307 | 3.0 | 10.23 | 95.6 | `broadcast_select_fusion.3` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:250:19` |
| 15 | `broadcast_select_fusion.6` | `fusion` | loop fusion | 0.30% | 0.0307 | 3.0 | 10.23 | 95.6 | `broadcast_select_fusion.6` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:250:19` |
| 16 | `broadcast_select_fusion.27` | `fusion` | loop fusion | 0.30% | 0.0307 | 3.0 | 10.23 | 95.7 | `broadcast_select_fusion.27` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:250:19` |
| 17 | `broadcast_select_fusion.21` | `fusion` | loop fusion | 0.30% | 0.0307 | 3.0 | 10.23 | 95.7 | `broadcast_select_fusion.21` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:250:19` |
| 18 | `broadcast_select_fusion.18` | `fusion` | loop fusion | 0.30% | 0.0307 | 3.0 | 10.22 | 95.7 | `broadcast_select_fusion.18` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:250:19` |
| 19 | `broadcast_select_fusion.15` | `fusion` | loop fusion | 0.30% | 0.0306 | 3.0 | 10.20 | 95.9 | `broadcast_select_fusion.15` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:250:19` |
| 20 | `broadcast_select_fusion.9` | `fusion` | loop fusion | 0.30% | 0.0306 | 3.0 | 10.20 | 95.9 | `broadcast_select_fusion.9` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:250:19` |
| 21 | `broadcast_select_fusion.24` | `fusion` | loop fusion | 0.30% | 0.0306 | 3.0 | 10.20 | 96.0 | `broadcast_select_fusion.24` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:250:19` |
| 22 | `broadcast_select_fusion.12` | `fusion` | loop fusion | 0.30% | 0.0306 | 3.0 | 10.20 | 96.0 | `broadcast_select_fusion.12` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:250:19` |
| 23 | `gather_offload_async_done.37` | `call-done` | async-done | 0.27% | 0.0274 | 3.0 | 9.12 | 214.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:609:15` |
| 24 | `gather_offload_async_done.29` | `call-done` | async-done | 0.26% | 0.0268 | 3.0 | 8.92 | 218.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:609:15` |
| 25 | `gather_offload_async_done.33` | `call-done` | async-done | 0.26% | 0.0262 | 3.0 | 8.72 | 223.9 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:609:15` |
| 26 | `dynamic-slice_dynamic-update-slice_fusion.8` | `fusion` | loop fusion | 0.25% | 0.0260 | 16.0 | 1.62 | 89.3 | `dynamic-slice_dynamic-update-slice_fusion.8` | dynamic-slice, dynamic-update-slice | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:98:19` |
| 27 | `gather_offload_async_done.41` | `call-done` | async-done | 0.25% | 0.0255 | 3.0 | 8.50 | 229.9 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:609:15` |
| 28 | `gather_offload_async_done.25` | `call-done` | async-done | 0.25% | 0.0254 | 3.0 | 8.48 | 230.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:609:15` |
| 29 | `gather_offload_async_done.45` | `call-done` | async-done | 0.24% | 0.0248 | 3.0 | 8.25 | 236.7 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:609:15` |
| 30 | `dynamic-slice_dynamic-update-slice_fusion.11` | `fusion` | loop fusion | 0.24% | 0.0247 | 16.0 | 1.54 | 94.0 | `dynamic-slice_dynamic-update-slice_fusion.11` | dynamic-slice, dynamic-update-slice | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:98:19` |

#### Distinct Custom-Call Shapes & Layouts — 16-Token Decode Bucket (`pid=10550531293462408290`)

| Custom Call Trace Name | Per-Call (µs) | Source Dispatcher | Operands (verbatim `dtype[dims]{layout}`) | Outputs (verbatim `dtype[dims]{layout}`) |
|---|---:|---|---|---|
| `RPAd-p_544-bq_1_1-bkv_16864_16864.10` | 23.36 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[16]{0:T(128)}`; `s32[3904]{0:T(1024)}`; `s32[17]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.74.rows_hbm` | 8.78 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[256]{0:T(256)S(1)}`; `s32[1]{0:T(128)}`; `s32[128]{0:T(128)}`; `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)S(1)}`; `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`; `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`; `s32[128]{0:T(128)S(1)}`; `s32[128]{0:T(128)}` | `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.32` | 4.45 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)S(6)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `f32[16,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `output_reduce-t_16_k_8-h_2048.53` | 2.21 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[768]{0:T(1024)}`; `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}` | `bf16[16,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c16.30` | 1.86 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[16,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `input_pack_b16_d2048_t8.42.in_hbm_ref_x` | 1.33 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `bf16[16,2048]{1,0:T(8,128)(2,1)}` | `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `RPAm-p_544-bq_8_8-bkv_1088_544.10` | 0.99 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[16]{0:T(128)}`; `s32[3904]{0:T(1024)}`; `s32[17]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

---

## 8. Saved Raw Tool Artifacts (`iter5b_32k/`)

All 19 raw XProf outputs, Events DB queries, HLO graph dumps, and clean per-phase attribution JSONs are saved under `~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/tpu-diagnostics/iter5b_32k/`.
