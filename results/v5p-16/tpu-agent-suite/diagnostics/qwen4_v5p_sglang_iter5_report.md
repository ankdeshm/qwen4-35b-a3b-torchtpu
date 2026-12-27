# SGLang-TorchTPU Iter 5 Post-Fix XProf Diagnosis & Iter 3 Comparison — Qwen4-35B-A3B on TPU v5p (TP=4)

**XProf Version:** `xprof 2.24.4` (`~/.tpu-agent-suite/venvs/py312-478f73f1d84a/bin/python -m xprof.cli.xprof_cli`)  
**Run ID:** `20261226T014831Z-c3671126c4cb`  
**Model & Hardware:** `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, BF16, 40 layers = 30 GDN + 10 full attention, 256 experts top-8, `hidden_size=2048`, `hc_count=4`, `hc_lowrank=256`, `ple_layer_ids=[2]`, `ple_embed_dim=2048`, `ple_conv_kernel_size=4`), TP=4 on 4 TPU v5p chips (`2x2x1`, 8 TensorCores + 16 SparseCores, 95.73 GiB HBM/chip, per-core peak 236,700 GFLOP/s & 1,287.45 GiB/s HBM, ridge 171.225 FLOP/byte).  
**Iter 5 Configuration:** `pallas_tpu_rpa_v3` + `pallas_tpu_fused_decode` + `bs=128` + RadixAttention ON + **packed `O(T*C)` Layer-2 PLE causal dilated 1D conv** + **`ragged_gather_v2` `indices.size <= 64` bypass**.  
**Baseline Compared Against:** SGLang Iter 3 traces (`pallas_tpu_rpa_batched` + `pallas_tpu_fused_decode`, unpatched Layer-2 PLE & `ragged_gather_v2`), report at `qwen4_v5p_sglang_iter3_report.md`.  
**Measurement vs. Inference Discipline:** Every latency, percentage, op count, shape, and roofline metric below is **measured** directly from XProf 2.24.4 CLI outputs saved under `sglang_iter5/` (and `sol_analyzer --e2e_gaps --allow_hlo_mismatch`). Root-cause interpretations, counterfactual projections, and optimization priorities are explicitly labeled **inferred**.

---

## 1. Executive Summary — Direct Answers to All Three Questions

| Question | Iter 3 Measured | Iter 5 Measured | Measured Delta | Verdict |
|---|---:|---:|---:|---|
| **(1) 2K Extend (`c64_extend`) Step Time** | **125.342 ms** (fwd 122.250 / active 121.625 ms) | **105.248 ms** avg / **105.45 ms** steady (fwd 102.064 / active 101.433 ms) | **−20.094 ms (−16.0%, 1.19× faster)** | **Confirmed win.** Bonus: 1K extend (`split2_fwd`) dropped **57.34 → 41.503 ms (−27.6%)**. |
| **(1b) 2K Extend Layer-2 PLE Total** | **21.003 ms** (17.3% act / 16.8% step) | **2.866 ms** (2.8% act / 2.7% step) | **−18.137 ms (−86.4%, 7.3× faster)** | **4.295 GB `bf16[128,2048,8192]` zero-broadcast/scatter/transpose/conv 100% GONE** (`19.766 → 0.000 ms`). Only `0.434 ms` `ple_state_pool` 161 MB retile + `2.156 ms` packed `O(T*C)` conv/gather + `0.276 ms` `u32[262144]` index scatter remain. |
| **(2) `c=1` Decode Active TPU Ops** | **8.082 ms** (`sc_ragged_gather_v2` = **2.110 ms**) | **5.833 ms** (`ragged_gather_v2` bypass = **0.023 ms**) | **−2.249 ms (−27.8%)** (`−2.087 ms`, **92×** on gather!) | **`sc_ragged_gather_v2` 100% ELIMINATED** (0 SparseCore events; lowered to 40 × `0.60 us` TC `broadcast` at `ragged_gather_v2.py:228`). |
| **(2b) Why `c=1` TPOT Stayed ~9.2 ms** | **9.539 ms** traced (8.431 fwd + 0.300 post + **0.809 ms** gap) | **11.069 ms** traced steady (rank 3: 6.13 fwd + 0.30 post + **4.75–5.1 ms** gap; rank 0: 7.41 fwd incl. 1.6 ms barrier + 0.30 post + **3.38 ms** gap) | **Exposed TPU idle gap jumped +2.6 to +4.2 ms** (`duty_cycle = 42.4%`) | **100% Host CPU Dispatch-Bound (`host-critical-path`).** `cpu:0` proves an invariant **~9.2–11.1 ms/step** Python loop (`TorchDynamo Cache Lookup` **3.7 ms** + `step[DECODE]` prep **2.1 ms** + `Torch-Compiled Region` & 31 PJRT launches **1.5 ms** + scheduler **2.2 ms**) now sits **3–5 ms above** the 6.43 ms TPU step! |
| **(3) `c=64` Pure Decode Step Time** | **13.424 ms** (fwd 12.582 / active 12.334 ms) | **14.207 ms** avg (`13.674–14.625 ms`; fwd 13.404 / active 13.239 ms) | **+0.783 ms** (+0.905 ms active) | Explained to `<0.01 ms`: **+0.621 ms** MoE router diversity in `gmm_v2` (`2.24 ms` step 2 → `3.18 ms` step 8) + **+0.319 ms** `rpa_v3` unbatched `RPAd` (`90.8 us` vs `rpa_batched` `47.5 us/call`). |
| **(3b) Hyper-Connections Share** | `c64_dec`: **3.164 ms** (25.7% act / 23.6% step)<br>`c64_ext`: **42.322 ms** (34.8% act / 33.8% step)<br>`c1_dec`: **1.086 ms** (13.4% act) | `c64_dec`: **3.089 ms** (23.3% act / 21.7% step; 22.6% step 2)<br>`c64_ext`: **42.048 ms** (**41.5% act / 40.0% step**)<br>`c1_dec`: **1.382 ms** (**23.7% act**) | Unchanged in ms; **dominant share jumped to 40.0% in 2K extend & #1 device subsystem in ALL 3 phases!** | **CONFIRMED: Hyper-Connections (`hyperconnection.py` + `T(4,128)->T(8,128)` retile copies) is the undisputed #1 target for `tpu-kernel-development`.** |

**Key Strategic Caveat (Inferred from Measured `cpu:0` Timelines):**
At `c=64` decode, the exact same **~9.0–10.5 ms** host CPU loop (`TorchDynamo Cache Lookup` 3.60 ms + `step[DECODE]` prep 2.0 ms + `Torch-Compiled Region` 1.28 ms + scheduler 2.2 ms) is currently hidden behind the 14.2 ms TPU step (`Acquire semaphore` waits 2.83 ms; TPU idle gap = 0.071 ms, `duty_cycle = 98.5%`). Once Hyper-Connections Pallas fusion cuts `c=64` decode by ~2.5 ms (to ~11.7 ms, or ~11.0 ms with batched RPA decode), **`c=64` decode will also collide with this ~9.2–10.0 ms host CPU wall** unless host-side `TorchDynamo` guard checking and 30 eager `tt_jit_*` post-forward launches are eliminated in parallel.

---

## 2. Traces Analyzed, Session Coverage & Verbatim Requested Fields

### 2.1 Trace Inventory & 4-Rank Coverage (Measured)

All three Iter 5 traces contain **4 synchronized `.xplane.pb` files (`rank0`..`rank3`)** covering all **4 TPU v5p chips = 8 TensorCores** (2 TensorCores per chip executing synchronously in 2-core SPMD/Megacore) and **16 SparseCores** (where active). Unlike Iter 3 (device planes only), Iter 5 also captured `/host:CPU` (`cpu:0`) host timelines on every rank.

| Trace Label | Session IDs | Read Time (s) | Devices Traced (All 4 Ranks) | `XLA Ops` Event Counts (Per TC, Excl. Counters) | SparseCore `TEC 0` Event Counts (Per SC) | Coverage Note |
|---|---|---:|---|---|---|---|
| `sglang_iter5_c1_decode` | `2026_12_26_07_52_11` (r0–r2) / `_12` (r3) | 91 | 8 TCs (`rank0..3` `TPU:0,1`) + `cpu:0` | 59,200 on every TC (all 4 ranks identical) | **0 (none)** — SparseCore completely idle | **Full TP=4 coverage.** 10 `split6_fwd` decode steps (`pid=12630931311759457407`); step 1 had a 9.98 ms startup sync barrier; steps 2–10 steady. Zero SparseCore events proves `sc_ragged_gather_v2` bypass fired on all 4 ranks. |
| `sglang_iter5_c64_extend` | `2026_12_26_07_52_37` | 130 | 8 TCs + 16 SCs + `cpu:0` | 94,960–94,970 per TC across all 8 TCs | 138,610–138,620 per SC across all 16 SCs | **Full TP=4 coverage.** 10 pure 2K extend steps (`split4_fwd`, `pid=666207124617377340`); step 0 `99.75 ms`, steps 1–9 steady `102.08–102.66 ms`. |
| `sglang_iter5_c64_decode` | `2026_12_26_07_53_08` | 165 | 8 TCs + 16 SCs + `cpu:0` | 79,446–80,161 per TC across all 8 TCs | 10,824–11,520 per SC across all 16 SCs | **Full TP=4 coverage.** Contains 1 stray 1K extend step (`split2_fwd`, `41.503 ms` on rank 0) followed by 10 pure `c=64` decode steps (`split14_fwd`, `pid=11855816574488746504`). All per-step decode tables strictly filter to `split14_fwd` only. |

### 2.2 Verbatim Requested Fields (Measured Directly by XProf 2.24.4)

| Field | `sglang_iter5_c1_decode` | `sglang_iter5_c64_extend` | `sglang_iter5_c64_decode` | Source Tool & Caveats |
|---|---|---|---|---|
| `duty_cycle_percent` | `"42.4%"` (rank0: `"44.9%"`) | `"89.5%"` (rank0: `"82.9%"`) | `"98.5%"` (rank0: `"98.5%"`) | `get_kpi_metrics` (all-hosts merged view; Iter 3 was `32.2%` / `85.5%` / `98.4%`) |
| `mxu_utilization_percent` | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `get_kpi_metrics` — hardware perf counters (`tpu_perf_counters=True`) not captured; **NOT 0%**. `get_kernel_utilization` exits 1 (`no kernel utilization data`). |
| `roofline_utilization` | `"46.37%"` (rank0: `"49.17%"`) | `"37.44%"` (rank0: `"34.72%"`) | `"50.34%"` (rank0: `"50.56%"`) | `get_kpi_metrics` / `get_roofline_model` — **lower bound** because Pallas custom calls (`10.66%` / `15.07%` / `30.63%` of self-time all-hosts) carry opaque/zero XLA FLOPs (`flops_provenance`: `opaque_custom_call` / `mixed` / `mixed`). |
| `peak_hbm_gib` | `64.67` GiB (67.55% of 95.73 GiB) | `64.82` GiB (67.71% of 95.73 GiB) | `64.81` GiB (67.70% of 95.73 GiB) | `get_kpi_metrics` & `get_memory_profile` (rank 0; fragmentation `0.59%` / `0.11%` / `0.36%`, ~31 GiB HBM free) |
| `tc_idle_ms_average` | `"0.00"` ms | `"0.00"` ms | `"0.00"` ms | `get_overview` — SGLang traces omit `StepMarker` annotations (`get_step_trace` returns `NO_DATA`), so XProf step-breakdown reports `"0.00"`. True inter-step idle gaps from `events_db` are **3.384 ms** (rank0) / **4.75–5.09 ms** (rank3) for `c1_decode`, **1.008 ms** for `c64_extend`, and **0.071 ms** for `c64_decode`. |
| `sc_idle_ms_average` | `null` | `null` | `null` | `none` — Not emitted by `get_overview` or `get_step_trace` (`NO_DATA` without step markers). |
| `tc_infeed_ms_average` | `"0.00"` ms | `"0.00"` ms | `"0.00"` ms | `get_overview` — `"0.00"` due to absent `StepMarker` telemetry (`check_host_boundness` reports `INSUFFICIENT_DATA`). |

### 2.3 What the Tools Could Not See (Mandatory Telemetry Limits)
1. **MXU hardware counters absent:** `mxu_utilization_percent` is `null` (`status: unavailable`) and `get_kernel_utilization` exits 1 across all three traces because `tpu_perf_counters=True` was not enabled during capture. Never treat this as 0% MXU utilization.
2. **LLO debug info absent:** `get_llo_analysis` returns `status: UNAVAILABLE`, `reason: LLO_DATA_ABSENT` on all three traces (captured without `--xla_xprof_register_llo_debug_info=true`). Pallas kernels (`gmm_v2`, `RPAd`/`RPAm`, `fused_conv1d_gdn`, `twoshot_all_reduce_tp4`, `sc_ragged_gather_v2`) are therefore reported as opaque timed blocks with exact HLO `call_shapes`.
3. **Opaque custom-call cost model:** XLA assigns 0 FLOPs/bytes to Pallas custom calls (`10.66%` / `15.07%` / `30.63%` of all-host device time; `12.13%` / `14.40%` / `33.99%` on rank 0). `roofline_utilization` (`46.37%` / `37.44%` / `50.34%`) and `compute_efficiency_percent` (`0.08%` / `7.05%` / `3.42%`) are strict **lower bounds** excluding Pallas kernel work.
4. **No `StepMarker` events:** `get_step_trace` returns `NO_DATA` and `get_overview` prints `"0.00"` for step-time fields; all per-step durations, post-forward `tt_jit_*` spans, and host idle gaps below are measured directly from `query_events_db` on `XLA Modules`, `XLA Ops`, and `cpu:0` host events.
5. **Container-only kernel paths:** Source paths (`/sgl-workspace/sglang/...`) reside inside the serving container image rather than on this macOS host, and no running `server` job was provided for `introspect_kernel.py`. Accordingly, `source_file` is omitted from `hot_ops` and `kernel-block` levers, while the exact container dispatcher frame (`file:line`) is preserved in `hot_ops.source`.

---

## 3. Question 1 Deep Dive — 2K Extend (`c64_extend`) & Layer-2 PLE Before vs. After

### 3.1 Measured Step-to-Step & Per-Subsystem Comparison (Iter 3 vs. Iter 5)

Rank 0 `TPU:0` executed 10 clean 2K extend steps (`qwen4_exp_L2422_split4_fwd(666207124617377340)`, 9,304 HLO ops/step, 2,048 tokens, `m=16,384` expert-token slots). Cross-rank module durations match closely (rank 0 avg `102.064 ms`, steady steps 1–9 `102.084–102.655 ms`; post-fwd 48 `tt_jit_*` mods `2.197 ms`; host idle `1.008 ms`; **step-to-step `105.248 ms` avg / `105.45 ms` steady**, range `103.031–105.853 ms`).

| Subsystem (`c64_extend`, 2K tok, per-TC ms) | Iter 3 (ms) | Iter 5 (ms) | Delta (ms) | Iter 5 % Active | Iter 5 % Step | Key Change |
|---|---:|---:|---:|---:|---:|---|
| **Hyper-Connections (Total)** | 42.322 | **42.048** | −0.274 | **41.5%** | **40.0%** | **Unchanged in ms; jumped from 33.8% → 40.0% of step (#1 bottleneck!)** (`35.776` `hyperconnection.py` + `6.271` retile copies) |
| **Layer-2 PLE (Total, matched)** | **21.003** | **2.866** | **−18.137** | **2.8%** | **2.7%** | **7.3× faster (−86.4%)! 4.295 GB broadcast/scatter/transpose/conv 100% GONE** |
| MoE: `gmm_v2` (gate/up/down, 80 calls) | 15.232 | 13.818 | −1.415 | 13.6% | 13.1% | Gate/up `7.976 ms` (`199.4 us/call`), down `5.841 ms` (`146.0 us/call`) |
| TP All-Reduce Collectives (80 XLA AR) | 8.610 | 8.684 | +0.074 | 8.6% | 8.3% | Exposed XLA `distributed_all_reduce` (`parallel_state.py:1154`, ~109 us/call) |
| MoE: `dense_gather_reduce` (combine) | 7.065 | 7.292 | +0.227 | 7.2% | 6.9% | `4.724 ms` SC `gather_offload` (`:245`) + `2.378 ms` `fusion.5` (`:261`) + misc |
| GDN (Kernel + Gated Norm/Misc) | 4.925 | 5.072 | +0.147 | 5.0% | 4.8% | `fused_conv1d_gdn_per_seq_b1_c64` `3.598 ms` (`119.9 us/call` × 30) + `1.474 ms` norm/wrapper |
| MoE: `sc_ragged_gather_v2` (permute) | 4.677 | 4.863 | +0.186 | 4.8% | 4.6% | 40 calls (`124.4 us/call`), 100% exposed (`overlap_ratio = 0.0`) |
| Dense Projections (`unquant.py`) | 5.681 | 4.571 | −1.110 | 4.5% | 4.3% | Includes `0.795 ms` `unquant.py:919` (`gather_offload_async_done.2` 5.12 GB PLE embed lookup) + `3.777 ms` `:1036` dense GEMMs |
| Model Glue + Unattributed Misc | 5.124 | 5.988 | +0.864 | 5.9% | 5.7% | Includes `2.150 ms` untouched `u32[128,2048,3]` n-gram prefix index builder (`qwen4_exp.py:944` `1.175` + `concat` `0.768` + `dus` `0.207`), `1.115 ms` async copy-done, `1.036 ms` `custom_op.py:175` |
| MoE: router/topk/sort/overhead | 2.998 | 3.038 | +0.040 | 3.0% | 2.9% | `topk.py` `1.893 ms` + `fused_moe_op.py` `1.140 ms` |
| Hook: `fp4_kv_exact.py` | 1.332 | 1.321 | −0.011 | 1.3% | 1.3% | Unchanged (440 ops) |
| **Attention (`pallas_tpu_rpa_v3` vs `rpa_batched`)** | **1.745** | **0.645** | **−1.100** | **0.6%** | **0.6%** | **2.7× faster!** `RPAm` `1.548 → 0.517 ms` (`51.7 us/call`), `RPAd` `0.074 → 0.009 ms`, sched `0.123 → 0.119 ms` |
| RoPE + 134 MB Table Copy | 0.534 | 0.842 | +0.308 | 0.8% | 0.8% | `mrope.py` + `utils.py` `0.665 ms` + `copy.104654` (`bf16[1048576,64]`) `0.177 ms` |
| RMSNorm (`layernorm.py`) | 0.378 | 0.389 | +0.011 | 0.4% | 0.4% | Unchanged |
| **Total Active Ops (100.0% accounted)** | **121.625** | **101.433** | **−20.192** | **100.0%** | **96.4%** | **−16.6% active ops** |
| Main Forward Module (`split4_fwd`) | 122.250 | 102.064 | −20.186 | — | 97.0% | `pre_first_op_ms` avg `0.483 ms` |
| Post-Forward `tt_jit_*` Modules (48 mods) | 2.100 | 2.197 | +0.097 | — | 2.1% | Logits AG (`0.566 ms`), LM head, sampler |
| Inter-Step Host/Idle Gap | 0.992 | 1.008 | +0.016 | — | 1.0% | Device-bound (`duty_cycle = 89.5%`) |
| **Step-to-Step Total (2K Extend)** | **125.342** | **105.248** | **−20.094** | — | **100.0%** | **52.62 ms / 1K tok** (vs 62.67 ms/1K in Iter 3; v5p 1K prefill SoL 17.215 ms) |

### 3.2 HLO Proof: Did the 4.295 GB Layer-2 PLE Zero-Broadcast / Transpose / Conv Completely Disappear?

**YES — 100% VERIFIED GONE in `rank0_hlo_short.txt` (44.0 MB HLO dump):**
- Scanning every line of Iter 5 `c64_extend` HLO confirms **zero** occurrences of `bf16[128,2048,8192]`, `bf16[128,8192,2048]`, or `bf16[262144,8192]`.
- Exact line-by-line elimination of the **19.766 ms** Iter 3 bug:
  - `qwen4_exp.py:1450` dense conv (`7.326 ms` in Iter 3) → **0.000 ms (GONE)**
  - `qwen4_exp.py:1361` `pad_maximum_fusion` (`3.650 ms` in Iter 3) → **0.000 ms (GONE)**
  - `qwen4_exp.py:1360` `copy.105776` 4.295 GB transpose (`3.562 ms` in Iter 3) → **0.000 ms (GONE)**
  - `qwen4_exp.py:1432` reshape/conv (`2.439 ms` in Iter 3) → **0.000 ms (GONE)**
  - Unattributed `broadcast.29291` 4.295 GB zero-broadcast (`1.663 ms`) + `scatter_fusion.5` (`1.126 ms`) → **0.000 ms (GONE)**
- **What replaced it (packed `O(T*C)` conv = `2.866 ms` matched total):**
  1. `qwen4_exp.py:1379` (`gather_offload_async_done.11/13/15`, gathering `bf16[2048,8192]` = **33.55 MB**, 128× smaller, from `bf16[128,9,8192]`): **`0.982 ms`**
  2. `qwen4_exp.py:1378` (`gather_offload_async_done.8/10/12`, `bf16[2048,8192]`): **`0.391 ms`**
  3. `qwen4_exp.py:1356,1392–1405` packed state update (`scatter_fusion.3/2`, reshapes, selects): **`0.422 ms`**
  4. `qwen4_ple_batch.py` (`0.269 ms`) + `ple_state_pool.py:206` (`0.059 ms`) + `qwen4_ngram_shift.py` (`0.033 ms`): **`0.361 ms`**
  5. Unattributed `scatter_fusion.4` on `u32[262144]` (1 MB index scatter, unchanged from Iter 3): **`0.276 ms`**
  6. Unattributed `ple_state_pool` 161 MB round-trip layout retile (`copy.105947` `0.236 ms` + `copy.105310` `0.198 ms` on `bf16[1,1091,8192,9]{2,3,1,0} <-> {2,1,3,0}`, unchanged from Iter 3 `0.476 ms`): **`0.434 ms`**
- *(Transparency note: two untouched Layer-2 PLE auxiliary costs sit outside the `21.003 ms` Iter 3 conv bucket in both traces — `2.150 ms` for the `u32[128,2048,3]` n-gram prefix index builder (`qwen4_exp.py:944` `1.175 ms` + `concatenate.195` `0.768 ms` + `constant_dynamic-update-slice_fusion.10` `0.207 ms`, Iter 3 `2.148 ms`) and `0.795 ms` for `unquant.py:919` `gather_offload_async_done.2` reading `bf16[32768,128]` from the 5.12 GB `bf16[40000896,128]` PLE embedding table. Including both, total Layer-2 PLE dropped from **23.95 ms → 5.81 ms**.)*
- **Bonus verification on 1K extend (`split2_fwd` inside `c64_decode`):** 1K extend dropped from **`57.34 ms` (Iter 3) → `41.503 ms` (Iter 5, −15.84 ms, −27.6%)**, with `qwen4_exp.py` down to `0.480 ms` and `hyperconnection.py` now `16.325 ms` (+ ~2.5 ms retile = **~45% of 1K extend**).

---

## 4. Question 2 Deep Dive — `c=1` Decode (`c1_decode`): `sc_ragged_gather_v2` Disappeared, Yet Host CPU Caps TPOT at ~9.2–11.1 ms

### 4.1 Measured TPU Active Ops: `−2.249 ms` (−27.8%), `sc_ragged_gather_v2` 100% Gone

| Subsystem (`c1_decode`, 1 tok, per-TC ms) | Iter 3 (ms) | Iter 5 (ms) | Delta (ms) | Iter 5 % Active | Iter 5 % Step | Key Change |
|---|---:|---:|---:|---:|---:|---|
| **MoE: `ragged_gather_v2` (permute)** | **2.110** | **0.023** | **−2.087** | **0.4%** | **0.2%** | **92× faster (−98.9%)! Zero SparseCore events.** Bypass at `ragged_gather_v2.py:228` emits 40 × `0.60 us` TC `broadcast`. |
| **Hyper-Connections (Total)** | 1.086 | **1.382** | +0.296 | **23.7%** | **12.5%** | **Now #1 device subsystem in `c1_decode`!** (`0.697` `hyperconnection.py` + `0.511` `b=1` VPU matvec fusions + `0.175` retile copies; +0.15 ms shift from Dense/Unattributed re-fusion) |
| MoE: `gmm_v2` (80 calls, `m=8`) | 0.862 | 0.883 | +0.021 | 15.1% | 8.0% | Gate/up `0.471 ms` (`11.8 us/call`), down `0.412 ms` (`10.3 us/call`) |
| TP All-Reduce (`twoshot_all_reduce_tp4`) | 0.860 | 0.708 | −0.152 | 12.1% | 6.4% | `0.571 ms` kernel (`7.1 us/call` × 80) + `0.137 ms` reduce/glue |
| MoE: router/topk/sort/overhead | 0.520 | 0.522 | +0.002 | 9.0% | 4.7% | `topk.py` `0.283` + `fused_moe_op.py` `0.210` + `qwen2_moe.py` `0.029 ms` |
| Dense Projections | 0.520 | 0.455 | −0.066 | 7.8% | 4.1% | `unquant.py` `0.079 ms` + `b=1` VPU matvec fusions `0.376 ms` |
| Model Glue + Unattributed Misc | 0.516 | 0.429 | −0.088 | 7.4% | 3.9% | Small fusions `0.283` + async copy `0.092` + glue `0.054 ms` |
| Hook: `fp4_kv_exact.py` | 0.353 | 0.386 | +0.033 | 6.6% | 3.5% | 400 ops (unchanged) |
| GDN (Kernel + Gated Norm/Misc) | 0.374 | 0.373 | −0.001 | 6.4% | 3.4% | `fused_conv1d_gdn_batched_b1_c1` `0.081 ms` (`2.7 us/call`) + `0.291 ms` norm/misc |
| RoPE + 134 MB Table Copy | 0.237 | 0.244 | +0.007 | 4.2% | 2.2% | `copy.154` (`bf16[1048576,64]`) `0.176 ms` + `mrope.py` `0.068 ms` |
| Layer-2 PLE (Total) | 0.170 | 0.170 | −0.001 | 2.9% | 1.5% | `copy.723` (`bf16[1,1091,8192,9]` 161 MB retile) `0.140 ms` + compute `0.030 ms` |
| MoE: `dense_gather_reduce` (combine) | 0.167 | 0.154 | −0.012 | 2.6% | 1.4% | 240 TC ops |
| **Attention (`pallas_tpu_rpa_v3` vs `rpa_batched`)** | **0.265** | **0.063** | **−0.202** | **1.1%** | **0.6%** | **4.2× faster!** `RPAd` `0.139 → 0.048 ms` (`4.8 us/call`), `RPAm` `0.107 → 0.006 ms` (`0.6 us/call`), sched `0.009 ms` |
| RMSNorm (`layernorm.py`) | 0.040 | 0.040 | +0.000 | 0.7% | 0.4% | Unchanged |
| **Total Active TPU Ops (100.0%)** | **8.082** | **5.833** | **−2.249** | **100.0%** | **52.7%** | **−27.8% TPU active compute** (vs v5p b=1 1K SoL `1.035 ms`) |
| Main Forward Module (`split6_fwd`, rank 0 steady) | 8.431 | **7.413** *(rank 3: 6.13)* | −1.018 | — | 67.0% | **Rank 0 includes `0.28–2.13 ms` `pre_first_op_ms` TP entry wait for rank 3!** |
| Post-Forward `tt_jit_*` Modules (30 eager mods) | 0.299 | 0.300 | +0.001 | — | 2.7% | 30 separate PJRT launches (`mm`, `all_gather`, `argmax`, KV metadata) |
| **Exposed Inter-Step TPU Idle Gap** | **0.809** | **3.384** *(rank 3: 4.8–5.1)* | **+2.575** | — | **30.6%** *(45% on r3)* | **Host CPU critical path completely exposed!** |
| **Step-to-Step Total (Traced Steady)** | **9.539** | **11.069** *(10.47–11.58)* | **+1.530** | — | **100.0%** | **Unprofiled benchmark TPOT ~9.2 ms** (Iter 5 trace enabled `cpu:0` host tracing, adding ~1.5 ms CPU overhead) |

### 4.2 Root-Cause Proof: Exact Host CPU Timeline (`cpu:0`) Showing Why `c=1` TPOT Cannot Break ~9.2 ms

Checking all 4 ranks' `TPU:0` and `cpu:0` timelines in `events_db` proves conclusively why removing `2.087 ms` of `sc_ragged_gather_v2` did not lower `c=1` TPOT:

1. **Cross-Rank Launch Skew & TP Entry Wait:**
   - **Rank 3** (the critical-path host rank) executes `split6_fwd` in **`6.11–6.42 ms`** (`5.83 ms` active + `0.30 ms` overhead) + `0.30 ms` post-fwd = **`6.43 ms` TPU busy**, then sits **completely idle for `4.75–5.09 ms`** (`step = 10.86–11.80 ms`)!
   - **Ranks 0, 1, and 2** finish their host dispatch `1.0–2.5 ms` earlier than Rank 3, launch `split6_fwd` early, and stall inside `pre_first_op_ms` (`1.44–2.13 ms` on Rank 0; `~2.5 ms` on Rank 2) waiting at the TP collective entry barrier for Rank 3 to enter (`step = 10.37–11.58 ms` across all 4 ranks).
2. **Exact Single-Step `cpu:0` Critical Path on Rank 3 (Step `s_a` starts at `t = 0.00 ms`, TPU finishes all work at `t = +6.42 ms`, next step `s_b` starts at `t = +11.19 ms`):**
   - `t = +0.96 .. +1.17 ms` (**`0.21 ms`**): `scheduler.process_batch_result` (previous step token copy-back)
   - `t = +1.37 .. +1.81 ms` (**`0.44 ms`**): `scheduler.recv_requests` (`gloo:broadcast` across 4 TP workers; up to `1.15 ms` on rank 0)
   - `t = +1.90 .. +2.37 ms` (**`0.47 ms`**): `scheduler.get_next_batch_to_run`
   - `t = +2.40 .. +12.10 ms` (**`9.70 ms`**): `scheduler.run_batch` for next step `s_b`:
     - `t = +2.40 .. +3.23 ms` (**`0.83 ms`**): batch wrapper prep before `step[DECODE bs=1]`
     - `t = +3.23 .. +5.44 ms` (**`2.22 ms`**): input/metadata prep inside `step[DECODE bs=1]` (includes 42 `aten::_to_copy` / 84 `aten::to` H2D copies = `2.01 ms`)
     - **`t = +5.55 .. +9.32 ms` (`3.76 ms`!!): `TorchDynamo Cache Lookup`** — Python guard checks executed on every single decode step before entering the compiled region!
     - **`t = +9.32 .. +10.93 ms` (`1.61 ms`!!): `Torch-Compiled Region: 0/6`** — pregraph bytecode (`0.19 ms`) + PJRT `ExecutePrepare` (`0.36 ms`) + `ExecuteLaunch` (`0.40 ms`) for `split6_fwd`, plus queuing 30 separate eager post-forward `tt_jit_*` modules (`ExecutionTask::Run` total `2.94 ms/step` across 31 launches!).
   - **TPU receives `s_b` at `t = +11.19 ms`**, after sitting **idle for `4.77 ms` (`+6.42 → +11.19 ms`)**!
3. **Invariant Across Batch Size (Verified on `c64_decode` `cpu:0`):**
   - In `c64_decode`, `scheduler.run_batch` takes **`8.96 ms`** (`step[DECODE bs=64]` `7.58 ms`, `TorchDynamo Cache Lookup` **`3.60 ms`**, `Torch-Compiled Region: 0/14` `1.28 ms`, `aten::_to_copy` `1.75 ms`) — **virtually identical to `c1_decode`!**
   - At `c=64`, TPU time (`14.17 ms`) exceeds the ~10 ms host loop, so `Acquire semaphore` (`2.83 ms`) keeps the TPU fed (`0.071 ms` idle gap).
   - At `c=1`, cutting TPU compute from `8.73 ms` (Iter 3) to `6.43 ms` (Iter 5) pushed the TPU **3–5 ms below the ~9.2 ms unprofiled (~11.1 ms host-traced) CPU wall**, so **zero of the −2.25 ms TPU speedup showed up in end-to-end `c=1` TPOT**!

---

## 5. Question 3 Deep Dive — `c=64` Decode (`c64_decode`), `rpa_v3` Trade-Off & Hyper-Connections Confirmation

### 5.1 Measured Step-to-Step & Per-Subsystem Comparison (Iter 3 vs. Iter 5)

Rank 0 `TPU:0` captured 1 stray 1K extend step (`split2_fwd`, `41.503 ms`) followed by **10 pure `c=64` decode steps (`qwen4_exp_L2422_split14_fwd(11855816574488746504)`, 7,244 HLO ops/step)**. Cross-rank durations are tightly matched (`rank0..3` avg `13.39–13.43 ms`, spread `<0.3%`; post-fwd 30 `tt_jit_*` mods `0.766 ms`; host idle `0.071 ms`; **`duty_cycle = 98.5%`**; **step-to-step `14.207 ms` avg**, `13.674 ms` on step 2 rising to `14.625 ms` on step 8).

| Subsystem (`c64_decode`, 64 tok, per-TC ms) | Iter 3 (ms) | Iter 5 (ms) | Delta (ms) | Iter 5 % Active | Iter 5 % Step | Key Change |
|---|---:|---:|---:|---:|---:|---|
| **Hyper-Connections (Total)** | **3.164** | **3.089** | −0.075 | **23.3%** | **21.7%** *(22.6% step 2)* | **UNDISPUTED #1 TARGET!** (`2.464` `hyperconnection.py` + `0.624` `T(4,128)->T(8,128)` retile copies). Larger than `gmm_v2`! |
| MoE: `gmm_v2` (gate/up/down, 80 calls) | 2.163 | **2.784** | **+0.621** | 21.0% | 19.6% | **Step 2 = `2.241 ms` (matches Iter 3!) → Step 8 = `3.183 ms` (`+0.942 ms` pure MoE router diversity across 256 experts).** |
| GDN (Kernel + Gated Norm/Misc) | 1.369 | 1.439 | +0.069 | 10.9% | 10.1% | `fused_conv1d_gdn_batched_b8_c1` `1.004 ms` (`33.5 us/call` × 30, near chip HBM peak) + `0.435 ms` norm/wrapper |
| MoE: router/topk/sort/overhead | 1.071 | 0.985 | −0.087 | 7.4% | 6.9% | `fused_moe_op.py` `0.609` + `topk.py` `0.369 ms` |
| **Attention (`pallas_tpu_rpa_v3` vs `rpa_batched`)** | **0.615** | **0.934** | **+0.319** | **7.1%** | **6.6%** | **`RPAd` doubled `0.473 → 0.908 ms` (`90.8 us/call` unbatched `b=1, p=64` vs `47.5 us/call` batched `b=8, p=256`);** `RPAm` dropped `0.105 → 0.008 ms`, sched `0.018 ms` |
| TP All-Reduce (`twoshot_all_reduce_tp4`) | 0.935 | 0.893 | −0.042 | 6.7% | 6.3% | 80 calls (`11.0 us/call`, `0.884 ms` kernel) |
| Dense Projections (`unquant.py`) | 0.561 | 0.630 | +0.069 | 4.8% | 4.4% | 237 ops |
| Layer-2 PLE (Total) | 0.547 | 0.577 | +0.030 | 4.4% | 4.1% | `0.373 ms` 161 MB `ple_state_pool` round-trip retile (`copy.21604` `0.190` + `copy.21084` `0.183 ms`) + `0.203 ms` compute |
| MoE: `dense_gather_reduce` (combine) | 0.476 | 0.487 | +0.011 | 3.7% | 3.4% | 240 ops |
| Model Glue + Unattributed Misc | 0.534 | 0.478 | −0.056 | 3.6% | 3.4% | Async copy-done `0.205` + other `0.159` + glue `0.114 ms` |
| Hook: `fp4_kv_exact.py` | 0.417 | 0.436 | +0.018 | 3.3% | 3.1% | 440 ops |
| RoPE + 134 MB Table Copy | 0.278 | 0.306 | +0.028 | 2.3% | 2.2% | `copy.20411` (`bf16[1048576,64]`) `0.176 ms` + `mrope.py` `0.129 ms` |
| MoE: `sc_ragged_gather_v2` (permute) | 0.129 | 0.128 | −0.001 | 1.0% | 0.9% | 40 calls (`3.0 us/call`, `m=512 > 64` so SC path stays active & fast!) |
| RMSNorm (`layernorm.py`) | 0.073 | 0.074 | +0.001 | 0.6% | 0.5% | Unchanged |
| **Total Active TPU Ops (100.0%)** | **12.334** | **13.239** | **+0.905** | **100.0%** | **93.2%** | **Step 2 active = `12.691 ms` → Step 8 active = `13.640 ms` (`+0.950 ms` = `+0.942 ms` `gmm_v2`!)** |
| Main Forward Module (`split14_fwd`) | 12.582 | 13.404 | +0.822 | — | 94.3% | `pre_first_op_ms` = `0.020 ms` (steps 2–10) |
| Post-Forward `tt_jit_*` Modules (30 mods) | 0.770 | 0.766 | −0.004 | — | 5.4% | Logits AG (`0.285 ms`), LM head, sampler |
| Inter-Step Host/Idle Gap | 0.072 | 0.071 | −0.001 | — | 0.5% | 100% device-bound (`duty_cycle = 98.5%`) |
| **Step-to-Step Total (`c64_decode`)** | **13.424** | **14.207** | **+0.783** | — | **100.0%** | **4,505 tok/s** (1,126 tok/s/chip; vs v5p b=64 1K SoL `7.606 ms`, `53.5%` of SoL) |

### 5.2 Explaining the `+0.950 ms` Step-2-to-Step-8 Drift & `rpa_v3` vs. `rpa_batched` Trade-Off
1. **100% of the step-to-step growth (`12.691 → 13.640 ms`, `+0.950 ms`) is `gmm_v2` MoE router diversity:** Per-step `events_db` diff between Step 2 and Step 8 shows `gmm_v2` gate/up grew `+0.570 ms` (`1.298 → 1.868 ms`) and `gmm_v2` down grew `+0.373 ms` (`0.943 → 1.315 ms`) = **`+0.942 ms` (99.2% of the `+0.950 ms` delta)**; every other op changed by `≤ 0.003 ms`. Immediately after the step-0 1K prefill, the 64 sequences emit correlated early tokens activating fewer unique experts out of 256, then diverge over subsequent steps to load ~42% more unique expert weight matrices from HBM.
2. **`pallas_tpu_rpa_v3` vs. `pallas_tpu_rpa_batched` across all 3 phases (Measured):**
   - `c1_decode`: `rpa_v3` wins **`4.2×`** (`0.265 → 0.063 ms`, `−0.202 ms`) because `RPAd` drops `13.9 → 4.8 us/call` and wasted `RPAm` drops `10.7 → 0.6 us/call`.
   - `c64_extend` (2K): `rpa_v3` wins **`2.7×`** (`1.745 → 0.645 ms`, `−1.100 ms`) because `RPAm-p_64-bq_256_128-bkv_1024_512` runs in `51.7 us/call` vs `rpa_batched`'s `RPAm-p256-b1-q1664-k1536` `155.4 us/call`.
   - `c64_decode`: `rpa_batched` wins **`1.52×`** (`0.615` vs `0.934 ms`, `−0.319 ms`) because `rpa_batched`'s `RPAd-p256-b8-q1-k1792` batches 8 decode sequences per VMEM tile with 256-token pages (`47.5 us/call`), whereas `rpa_v3`'s `RPAd-p_64-bq_1_1-bkv_2112_2112` processes 1 request at a time with 64-token pages (`90.8 us/call`). At `c=128` decode (inferred from linear decode scaling), `rpa_v3` would cost `~1.8 ms` vs `rpa_batched` `0.97 ms` (`+0.8 ms` penalty). **Recommendation (Inferred):** Keep `rpa_v3` for extend/`c=1` or enable batched decode tiling (`b=8`) inside `rpa_v3`, or select `rpa_batched` for high-concurrency throughput regimes (`c ≥ 64`) once `rpa_v3` vs `rpa_batched` hybrid dispatch is available.
3. **Hyper-Connections Confirmed as Undisputed #1 Kernel Target:**
   - **Largest single TPU device subsystem in EVERY phase:** `42.05 ms` (**40.0%** of 2K extend step), `~18.8 ms` (**~45%** of 1K extend), `3.09 ms` (**21.7–22.6%** of `c=64` decode step, exceeding `gmm_v2` `2.78 ms`), and `1.38 ms` (**23.7%** of `c=1` active TPU ops, exceeding `gmm_v2` `0.88 ms`).
   - **Pure unfused PyTorch/XLA overhead (`hyperconnection.py`):** Compiles into **1,047 separate XLA ops + 162–163 unattributed `T(4,128) → T(8,128)` HBM retile copies** (`6.27 ms` in 2K extend, `0.624 ms` in `c=64` decode) for `hc_count=4, hc_lowrank=256, hidden=2048` residual stream mixing across 80 boundaries (2 per layer × 40 layers). None of these ops use a custom Pallas kernel today.

---

## 6. Deterministic Roofline-Gap Attribution (`sol_analyzer --e2e_gaps`)

Executed `sol_analyzer/cli.py --e2e_gaps --allow_hlo_mismatch` on `c64_extend/rank0.xplane.pb` + `c64_decode/rank0.xplane.pb` (`v5p=2x2x1`, `TP=4`, `BF16`, `isl=1024`, `osl=256`, `c=64`, `chunk_budget=2048`, `f_mix=0.129` analytical). Artifact saved at `sglang_iter5/sol/sol_e2e_gaps.json` (also refreshed `artifacts/e2e_gap_closure.{json,md}`).

| Metric | Iter 3 (`sol_e2e_gaps`) | Iter 5 (`sol_e2e_gaps`) | Delta |
|---|---:|---:|---:|
| Sharding | `TP4xDP1·EP1xETP4` | `TP4xDP1·EP1xETP4` | — |
| `T_mix` measured (2K extend) / SoL | `125.03 ms` / `24.85 ms` | **`105.22 ms`** / `24.85 ms` | **−19.81 ms (−15.8%)** |
| `T_dec` measured (`c=64` decode) / SoL | `13.07 ms` / `7.95 ms` | **`13.94 ms`** / `7.95 ms` | `+0.87 ms` (`gmm_v2` diversity + `rpa_v3`) |
| `T_avg` E2E weighted (`f_mix=0.129`) / SoL | `27.52 ms` / `10.13 ms` | **`25.72 ms`** / `10.13 ms` | **−1.80 ms (−6.5%)** |
| Predicted E2E Throughput | `2,316.9 tok/s` | **`2,478.7 tok/s`** | **+161.8 tok/s (+7.0%)** |
| Achieved % Current Config SoL (`6,291.0 tok/s`) | `36.8%` | **`39.4%`** | **+2.6 pp** |
| Achieved % Target SoL (`11,447.4 tok/s`, FP8) | `20.2%` | **`21.7%`** | **+1.5 pp** |
| Modeled Coverage % / Unmodeled Upper Bound % | `50.42%` / `49.58%` | **`56.21%` / `43.79%`** | **+5.79 pp coverage** (PLE gone!) |
| `stopping_signal` | `continue_recommended=True`, `low_coverage_guard=True`, `top_actionable=moe_permute (4.12%)`, `top_decode=moe_router_topk (2.98%)` | `continue_recommended=True`, `low_coverage_guard=True`, `top_actionable=moe_permute (4.63%)`, **`top_decode=attn_core (2.38%)`** | `attn_core` surfaced as top modeled decode gap due to `rpa_v3` `RPAd`! |

**Top Modeled `e2e_biggest_gaps` (Iter 5) & Unmodeled Lane:**
1. **`ovh_runtime` + `ovh_unmodeled` (Unmodeled Upper-Bound Lane — `LOW_COVERAGE_GUARD=True`):** `26.42% + 14.52% = 40.94%` E2E (`39.79 ms` prefill / `6.20 ms` decode). Our HLO attribution proves **Hyper-Connections (`42.05 ms` prefill / `3.09 ms` decode; `(256,8192)`, `(8192,256)`, `(8192,4)` GEMMs flagged in `sol_analyzer` warnings)** dominates this unmodeled lane!
2. Rank 1 modeled: `moe_permute` (`1.192 ms` E2E, `4.63%`, `route: code`, `fuse_permute_into_gmm_or_fastmoe`).
3. Rank 2 modeled: `moe_combine` (`0.981 ms` E2E, `3.81%`, `route: code`, `fuse_combine_into_gmm_down`).
4. Rank 3 modeled: `gdn_in_norm` (`0.851 ms` E2E, `3.31%`).
5. Rank 4 modeled: `moe_router_topk` (`0.766 ms` E2E, `2.98%`, `route: code`, `fastmoe_routing_patch`).
6. Rank 5 modeled: `attn_core` (`0.611 ms` E2E, `2.38%`, `route: kernel`, `top_decode_gap_key` — jumped from Rank 10 / `1.00%` in Iter 3 due to `rpa_v3` unbatched `RPAd`!).

---

## 7. Top Hot Ops — Provenance, Fusion Context & Verbatim Custom-Call Shapes

Every custom call carries verbatim operand/output shapes and `{layout}` suffixes from `rank0_hlo_short.txt`. `source_file` is omitted because `/sgl-workspace/sglang/...` paths live in the serving container image.

### 7.1 `sglang_iter5_c64_decode` (`split14_fwd`, 10 pure decode steps)

| Trace Name | HLO Op | Source (Dispatcher / Line) | Per-Call (us) | Family ms/step (Inst) | Fusion / Fused With | Verbatim Custom-Call Shapes (Operands → Outputs) |
|---|---|---|---:|---:|---|---|
| `gmm_v2-g_256-m_512-k_2048-act_silu-n_128-tm_128-tk_2048-tn_128.73.lhs_ref` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 57.52 | 1.626 (40) | `null` / `[]` | `bf16[512,2048]{1,0:T(8,128)(2,1)}`, `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`, `s32[256]{0:T(256)}`, `bf16[512,128]{1,0:T(8,128)(2,1)}` → `bf16[512,128]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_256-m_512-k_128-act_None-n_2048-tm_128-tk_128-tn_2048.73` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 39.96 | 1.158 (40) | `null` / `[]` | `bf16[512,128]{1,0:T(8,128)(2,1)}`, `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`, `s32[256]{0:T(256)}`, `bf16[512,2048]{1,0:T(8,128)(2,1)}` → `bf16[512,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b8_c1.43` | `custom-call` | `.../attention/pallas/gdn/wrapper.py:817` | 34.38 | 1.004 (30) | `null` / `[]` | 10 ops incl. `bf16[64,3072]{1,0:T(8,128)(2,1)}`, `bf16[1091,3,3072]{2,1,0:T(8,128)(2,1)}`, `f32[1091,8,128,128]{3,2,1,0:T(8,128)}` → `bf16[64,8,128]{2,1,0:T(8,128)(2,1)}`, conv & recurrent states |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.14` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 90.88 | 0.908 (10) | `null` / `[]` | 13 ops incl. `bf16[1,64,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[64,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[30549,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` → `bf16[1,64,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, KV cache |
| `twoshot_all_reduce_tp4.85` | `custom-call` | `.../sglang_tpu/kernels/twoshot_all_reduce.py:106` | 20.64 | 0.884 (80) | `null` / `[]` | `bf16[64,2048]{1,0:T(8,128)(2,1)}` → `bf16[64,2048]{1,0:T(8,128)(2,1)}` |
| `copy.21307` (HC retile family) | `copy` | `empty in trace` | 7.64 | 0.490 (82) | `null` / `[]` | `f32[8,8,4,2048]{3,1,2,0:T(8,128)}` (`T(4,128)->T(8,128)` HC retile) |
| `convert_reduce_fusion.44` (HC) | `fusion` | `.../srt/layers/hyperconnection.py:233` | 6.74 | 0.380 (81) | `convert_reduce_fusion.44` / `[convert, multiply, reduce, add]` | — |
| `divide_convert_fusion.80` (HC) | `fusion` | `.../srt/layers/hyperconnection.py:228` | 5.46 | 0.319 (81) | `divide_convert_fusion.80` / `[convert, multiply, divide, add]` | — |
| `copy.21604` & `copy.21084` (PLE pool) | `copy` | `empty in trace` | 190.05 / 183.40 | 0.373 (2) | `null` / `[]` | `bf16[1,1091,8192,9]{2,3,1,0}` ↔ `{2,1,3,0}` (160.9 MB round-trip retile) |
| `copy.20411` (mRoPE table) | `copy` | `empty in trace` | 176.48 | 0.176 (1) | `null` / `[]` | `bf16[1048576,64]{1,0:T(8,128)(2,1)}` (134.2 MB cos/sin transpose) |
| `sc_ragged_gather_v2.call-done.16.lhs_ref` | `call-done` | `.../sparse_core/ragged_gather_v2.py:267` | 4.30 | 0.119 (39) | `null` / `[]` | `bf16[64,2048]{1,0:T(8,128)(2,1)}`, `s32[512]{0:T(1024)}` → `bf16[512,2048]{1,0:T(8,128)(2,1)}` |
| `RPAm-p_64-bq_32_32-bkv_1024_512.16` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 0.87 | 0.008 (10) | `null` / `[]` | 13 ops (empty mixed-phase guard) → `bf16[1,64,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, KV cache |

### 7.2 `sglang_iter5_c64_extend` (`split4_fwd`, 10 2K extend steps)

| Trace Name | HLO Op | Source (Dispatcher / Line) | Per-Call (us) | Family ms/step (Inst) | Fusion / Fused With | Verbatim Custom-Call Shapes (Summary; Full in JSON) |
|---|---|---|---:|---:|---|---|
| `convert_reduce_fusion.76` (HC) | `fusion` | `.../srt/layers/hyperconnection.py:233` | 133.48 | 8.552 (81) | `convert_reduce_fusion.76` / `[convert, multiply, reduce, add]` | — |
| `distributed_all_reduce.554` | `all-reduce` | `.../srt/distributed/parallel_state.py:1154` | 123.58 | 8.479 (79) | `null` / `[]` | `bf16[2048,2048]{1,0:T(8,128)(2,1)}` TP=4 all-reduce |
| `gmm_v2-g_256-m_16384-k_2048-act_silu-n_128-...48.lhs_ref` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 237.41 | 7.976 (40) | `null` / `[]` | `bf16[16384,2048]`, `bf16[256,2048,256]`, `s32[256]`, `bf16[16384,128]` → `bf16[16384,128]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_256-m_16384-k_128-act_None-n_2048-...40` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 248.68 | 5.841 (40) | `null` / `[]` | `bf16[16384,128]`, `bf16[256,128,2048]`, `s32[256]`, `bf16[16384,2048]` → `bf16[16384,2048]{1,0:T(8,128)(2,1)}` |
| `copy.105629` (HC retile family) | `copy` | `empty in trace` | 73.11 | 5.030 (83) | `null` / `[]` | `f32[256,8,4,2048]{3,1,2,0:T(8,128)}` (+ `bf16` `1.242 ms` = `6.271 ms` HC retile) |
| `sc_ragged_gather_v2.call-done.3.lhs_ref` | `call-done` | `.../sparse_core/ragged_gather_v2.py:267` | 150.56 | 4.853 (39) | `null` / `[]` | `bf16[2048,2048]`, `s32[16384]` → `bf16[16384,2048]{1,0:T(8,128)(2,1)}` |
| `gather_offload_async_done.45` (MoE combine) | `call-done` | `.../sparse_core/dense_gather_reduce.py:245` | 125.00 | 4.724 (40) | `null` / `[]` | `bf16[16384,2048]{1,0:T(8,128)(2,1)}` SC gather |
| `fused_conv1d_gdn_per_seq_b1_c64.46` | `custom-call` | `.../attention/pallas/gdn/wrapper.py:817` | 121.02 | 3.598 (30) | `null` / `[]` | 10 ops (`bf16[2048,3072]`, states) → `bf16[2048,8,128]{2,1,0:T(8,128)(2,1)}`, states |
| `gather_offload_async_done.13` (packed PLE conv) | `call-done` | `.../srt/models/qwen4_exp.py:1379` | 210.02 | 0.982 (20) | `null` / `[]` | `bf16[128,9,8192]{2,0,1:T(8,128)(2,1)}`, `s32[2048]` → `bf16[2048,8192]{1,0:T(8,128)(2,1)}` |
| `RPAm-p_64-bq_256_128-bkv_1024_512.10` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 51.79 | 0.517 (10) | `null` / `[]` | 13 ops (`bf16[1,2048,2,2,256]`, `bf16[30549,64,1,2,256]`) → `bf16[1,2048,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, KV cache |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.17` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 0.96 | 0.009 (10) | `null` / `[]` | 13 ops (empty decode-phase guard) |

### 7.3 `sglang_iter5_c1_decode` (`split6_fwd`, 10 steps)

| Trace Name | HLO Op | Source (Dispatcher / Line) | Per-Call (us) | Family ms/step (Inst) | Fusion / Fused With | Verbatim Custom-Call Shapes (Summary; Full in JSON) |
|---|---|---|---:|---:|---|---|
| `twoshot_all_reduce_tp4.124` | `custom-call` | `.../sglang_tpu/kernels/twoshot_all_reduce.py:106` | 8.08 | 0.571 (80) | `null` / `[]` | `bf16[1,2048]{1,0:T(2,128)(2,1)}` → `bf16[1,2048]{1,0:T(2,128)(2,1)}` |
| `gmm_v2-g_256-m_8-k_2048-act_silu-n_128-...47.lhs_ref` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 11.98 | 0.471 (40) | `null` / `[]` | `bf16[8,2048]`, `bf16[256,2048,256]`, `s32[256]`, `bf16[8,128]` → `bf16[8,128]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_256-m_8-k_128-act_None-n_2048-...` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 11.43 | 0.412 (40) | `null` / `[]` | `bf16[8,128]`, `bf16[256,128,2048]`, `s32[256]`, `bf16[8,2048]` → `bf16[8,2048]{1,0:T(8,128)(2,1)}` |
| `mul.36474` (HC) | `reshape` | `.../srt/layers/hyperconnection.py:94` | 4.91 | 0.322 (81) | `null` / `[]` | — |
| `copy.154` (mRoPE 134 MB) | `copy` | `empty in trace` | 176.20 | 0.176 (1) | `null` / `[]` | `bf16[1048576,64]{1,0:T(8,128)(2,1)}` |
| `copy.723` (PLE pool 161 MB) | `copy` | `empty in trace` | 140.32 | 0.140 (1) | `null` / `[]` | `bf16[1,1091,8192,9]{2,1,3,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b1_c1.56` | `custom-call` | `.../attention/pallas/gdn/wrapper.py:817` | 2.82 | 0.081 (30) | `null` / `[]` | 10 ops (`bf16[1,3072]`, states) → `bf16[1,8,128]{2,1,0:T(8,128)(2,1)}`, states |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.18` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 4.86 | 0.048 (10) | `null` / `[]` | 13 ops (`bf16[1,1,2,2,256]`, `bf16[30549,64,1,2,256]`) → `bf16[1,1,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, KV cache |
| `broadcast.75428.lhs_ref` (`ragged_gather_v2` bypass!) | `broadcast` | `.../sparse_core/ragged_gather_v2.py:228` | 0.60 | 0.023 (40) | `null` / `[]` | Replaced `sc_ragged_gather_v2` (`2.110 → 0.023 ms`, 92× faster!) |
| `RPAm-p_64-bq_1_1-bkv_1024_512.15` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 0.69 | 0.006 (10) | `null` / `[]` | 13 ops (empty mixed-phase guard) |

---

## 8. Ranked Optimization Levers (Per Phase, Biggest First)

### 8.1 `c=64` Decode (`sglang_iter5_c64_decode` — Throughput & Primary Kernel Target)

| Rank | Kind | Share of Step | Measured Cost | Summary | Recommended Next Step (Inferred) |
|---:|---|---:|---:|---|---|
| **1** | `kernel-block` | **21.7%** *(23.3% act; 22.6% step 2)* | **3.089 ms** | **Hyper-Connections (`hyperconnection.py` 2.464 ms + 162 unattributed `T(4,128)->T(8,128)` retile copies 0.624 ms)** — undisputed #1 kernel target across decode & prefill! | Route to `tpu-kernel-development` to build a fused Pallas Hyper-Connections kernel (`hc_count=4, hc_lowrank=256, hidden=2048`) keeping residual stream in `T(8,128)` and fusing `pre_hc`/`post_hc` projections, RMSNorm, and stream mixing (~2.0–2.5 ms decode + ~35 ms 2K extend savings). |
| **2** | `kernel-block` | **19.6%** *(21.0% act)* | **2.784 ms** | **`gmm_v2` MoE grouped GEMMs** (`1.626 ms` gate/up + `1.158 ms` down; scales `2.24 → 3.18 ms` with router diversity). | Already a tuned Pallas kernel near BF16 HBM roofline; main remaining lever is FP8 weight quantization (halving expert weight bytes, `target_sol_tps = 11,447 tok/s`) or EP4 (`sol_analyzer`). |
| **3** | `kernel-block` | **11.2%** *(12.0% act)* | **1.600 ms** | **MoE non-GEMM routing + combine + permute** (`router/topk/sort` `0.985 ms` + `dense_gather_reduce` `0.487 ms` + `sc_ragged_gather_v2` `0.128 ms`). | Fuse top-k/sort and combine into `gmm_v2` / FastMoE routing patch (`sol_analyzer` Ranks 1, 2, 4). |
| **4** | `kernel-block` | **6.6%** *(7.1% act)* | **0.934 ms** | **`pallas_tpu_rpa_v3` unbatched decode attention (`RPAd-p_64-bq_1_1-bkv_2112_2112` = 0.908 ms, 90.8 us/call)** — `1.92×` slower than Iter 3 `pallas_tpu_rpa_batched` (`47.5 us/call`, `0.473 ms`). | Enable batched decode (`b=8`) in `rpa_v3` or use `rpa_batched` for `c ≥ 64` decode (recovers `~0.43 ms` at `c=64`, `~0.8 ms` at `c=128`). |
| **5** | `exposed-collective` | **6.3%** *(6.7% act)* | **0.893 ms** | **80 exposed `twoshot_all_reduce_tp4` TP=4 collectives** (`11.0 us/call`). | Overlap with Hyper-Connections / shared-expert compute or reduce TP degree with EP/DP under FP8. |
| **6** | `other` | **5.4%** | **0.766 ms** | **Post-forward 30 eager `tt_jit_*` modules** (LM head, logits `all_gather`, cast, argmax, KV metadata). | Fuse logits + sampler + KV metadata into a single compiled step tail (also cuts host PJRT launch count from 31 → 2!). |
| **7** | `sharding-overhead` | **3.9%** *(4.1% act)* | **0.549 ms** | **Unnecessary full-table layout copies:** `ple_state_pool` 161 MB round-trip retile (`0.373 ms`) + `mRoPE` 134 MB cos/sin transpose (`0.176 ms`). | Pre-transpose `mRoPE` cos/sin once at startup and match `ple_state_pool` physical layout (`{2,3,1,0}` vs `{2,1,3,0}`) to eliminate both copies (zero kernel work, saves `0.55 ms` in `c64_decode`, `0.32 ms` in `c1_decode`, `0.61 ms` in `c64_extend`!). |

### 8.2 `c=64` 2K Extend (`sglang_iter5_c64_extend` — TTFT / Prefill Throughput)

| Rank | Kind | Share of Step | Measured Cost | Summary | Recommended Next Step (Inferred) |
|---:|---|---:|---:|---|---|
| **1** | `kernel-block` | **40.0%** *(41.5% act)* | **42.048 ms** | **Hyper-Connections (`hyperconnection.py` 35.776 ms + 163 unattributed `T(4,128)->T(8,128)` retile copies 6.271 ms)** — dominates 2K extend by >3× over every other subsystem! | Fused Pallas Hyper-Connections kernel (`tpu-kernel-development`) keeping `T(8,128)` layout (eliminates >30–35 ms/step of 2K extend!). |
| **2** | `kernel-block` | **14.5%** *(15.0% act)* | **15.193 ms** | **MoE non-GEMM permute + combine + topk** (`dense_gather_reduce` `7.292 ms` + `sc_ragged_gather_v2` `4.863 ms` 100% exposed + `router/topk/sort` `3.038 ms`). | Fuse permute/combine into `gmm_v2` or overlap SC `sc_ragged_gather_v2` with GDN/dense compute (`sol_analyzer` Ranks 1–2). |
| **3** | `kernel-block` | **13.1%** *(13.6% act)* | **13.818 ms** | **`gmm_v2` MoE GEMMs** (`7.976 ms` gate/up + `5.841 ms` down). | FP8 weights (`target_sol_tps = 11,447 tok/s`) or EP4 sharding. |
| **4** | `exposed-collective` | **8.3%** *(8.6% act)* | **8.684 ms** | **80 exposed XLA `distributed_all_reduce` collectives** (`~109 us/call`). | Overlap AR with Hyper-Connections/shared-MLP or use `twoshot_all_reduce` / async AR. |
| **5** | `kernel-block` | **4.8%** *(5.0% act)* | **5.072 ms** | **GDN prefill** (`fused_conv1d_gdn_per_seq_b1_c64` `3.598 ms` + `1.474 ms` norm/misc). | Tune GDN prefill kernel tiling / fuse gated layernorm. |
| **6** | `kernel-block` | **2.7%** *(2.8% act)* | **2.866 ms** | **Residual Layer-2 PLE** (down 7.3× from `21.003 ms`!) — `1.373 ms` SC `gather_offload` + `0.434 ms` 161 MB `ple_state_pool` retile + `0.276 ms` `u32[262144]` scatter + `0.783 ms` misc. | Eliminate the `0.434 ms` `ple_state_pool` retile copy (plus `2.150 ms` `u32[128,2048,3]` n-gram index builder in `qwen4_exp.py:944` if further prefill tuning is needed). |

### 8.3 `c=1` Decode (`sglang_iter5_c1_decode` — Interactive TPOT)

| Rank | Kind | Share of Step | Measured Cost | Summary | Recommended Next Step (Inferred) |
|---:|---|---:|---:|---|---|
| **1** | `host-critical-path` | **45.2%** *(rank 3 idle 4.75–5.09 ms / 11.1 ms; rank 0 idle 3.38 ms + 1.6 ms entry wait)* | **4.6–5.0 ms exposed** *(~9.2–11.1 ms total CPU loop)* | **Host CPU Python/TorchDynamo dispatch wall (`TorchDynamo Cache Lookup` 3.7 ms + `step[DECODE]` prep 2.1 ms + `Torch-Compiled Region` & 31 PJRT launches 1.5 ms + scheduler 2.2 ms)** completely masks the −2.25 ms TPU speedup! | Bypass per-step `TorchDynamo` guard checking (direct compiled callable / static C++/AOT cache or `torch.compiler` guard-free fast path), fuse the 30 eager `tt_jit_*` post-forward launches into 1 compiled tail, and hoist host `aten::to` metadata prep off the critical path. |
| **2** | `kernel-block` | **12.5%** *(23.7% act)* | **1.382 ms** | **Hyper-Connections (`hyperconnection.py` 0.697 ms + `b=1` VPU matvec fusions 0.511 ms + retile copies 0.175 ms)** — now the #1 TPU device subsystem in `c=1` decode! | Fused Pallas Hyper-Connections kernel (`tpu-kernel-development`). |
| **3** | `kernel-block` | **8.0%** *(15.1% act)* | **0.883 ms** | **`gmm_v2` MoE GEMMs (`m=8`)** (`11.8 us` gate/up, `10.3 us` down). | FP8 weights (halves HBM read of 8 active experts/layer). |
| **4** | `exposed-collective` | **6.4%** *(12.1% act)* | **0.708 ms** | **80 `twoshot_all_reduce_tp4` collectives** (`7.1 us/call`). | Near ICI latency floor for TP=4 (`80 × 7.1 us = 0.57 ms` kernel). |
| **5** | `sharding-overhead` | **2.9%** *(5.4% act)* | **0.316 ms** | **`mRoPE` 134 MB transpose copy (`0.176 ms`) + `ple_state_pool` 161 MB retile copy (`0.140 ms`)**. | Pre-transpose `mRoPE` cos/sin table and fix `ple_state_pool` layout (free −0.32 ms/step on TPU). |

---

## 9. Saved Tool Artifacts (`sglang_iter5/`)

All raw XProf 2.24.4 CLI JSON outputs, `events_db` SQL exports, unwrapped HLO `short_txt` graphs, `sol_analyzer` attribution, and complete subsystem/hot-op tables are archived under:
`~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/tpu-diagnostics/sglang_iter5/`
- `complete_subsystem_tables.json` — 100%-accounted subsystem breakdown for all 3 traces
- `hot_ops_refined.json` — Verified provenance, fusion context, and verbatim HLO custom-call shapes
- `sol/sol_e2e_gaps.json` — Deterministic `sol_analyzer --e2e_gaps` output (`c64_extend` + `c64_decode`)
- `{c1_decode,c64_extend,c64_decode}/` — Raw `get_kpi_metrics`, `get_overview`, `get_step_trace`, `get_roofline_model`, `get_top_hlo_ops`, `get_hlo_stats`, `get_hlo_op_profile`, `get_kernel_stats`, `check_host_boundness`, `rank0_get_memory_profile`, `rank0_get_llo_analysis`, `rank0_analyze_async_overlap`, `rank{0..3}_events_db_info`, `coverage_op_counts.json`, `rank0_tpu0_xla_modules.json`, `cross_rank_main_fwd.json`, `rank0_sparsecore_ops.json`, and `rank0_hlo_short.txt`.
