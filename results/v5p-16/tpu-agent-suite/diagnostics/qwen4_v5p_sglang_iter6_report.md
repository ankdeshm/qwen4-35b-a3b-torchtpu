# SGLang-TorchTPU Iter 6 Post-Optimization XProf Diagnosis & Iter 5 Comparison (Updated with Clean `c64_decode_v2`) — Qwen4-35B-A3B on TPU v5p (TP=4)

**XProf Version:** `xprof 2.24.4` (`~/.tpu-agent-suite/venvs/py312-478f73f1d84a/bin/python -m xprof.cli.xprof_cli`)  
**Run ID:** `20261226T014831Z-c3671126c4cb`  
**Model & Hardware:** `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, BF16, 40 layers = 30 GDN + 10 full attention, 256 experts top-8, `hidden_size=2048`, `hc_count=4`, `hc_lowrank=256`, `ple_layer_ids=[2]`, `ple_embed_dim=2048`, `ple_conv_kernel_size=4`), TP=4 on 4 TPU v5p chips (`2x2x1`, 8 TensorCores + 16 SparseCores, 95.73 GiB HBM/chip, 2-core SPMD).  
**Iter 6 Launch Configuration:** `pallas_tpu_rpa_v3` + `pallas_tpu_fused_decode` + `--max-running-requests 128` + `--mem-fraction-static 0.65` + `--context-length 2048 --chunked-prefill-size 2048` + `--enable-torch-compile --tpu-compile-tokens 512 1024 2048 --tpu-compile-bs 1 2 4 8 16 32 64 128` + RadixAttention ON + Iter 5 patches (packed `O(T*C)` Layer-2 PLE conv + `ragged_gather_v2 <= 64` bypass) **PLUS Iter 6 custom Pallas Hyper-Connections kernels (`sglang_tpu/kernels/hc_gated_residual.py`: fused grouped-RMSNorm + low-rank gated mix + combine injection gate `_mix_gate`, plus Megacore Pallas `hc_combine_pallas` `_combine`)**.  
**Baseline Compared Against:** SGLang Iter 5 baseline report at `results/v5p-16/tpu-agent-suite/diagnostics/qwen4_v5p_sglang_iter5_report.md` (plus `sglang_iter5/complete_subsystem_tables.json` and `sglang_iter5/sol/sol_e2e_gaps.json`).  
**Revision Note:** This v2 report updates Sections 1, 2, 4, 6, and 7 with the clean recaptured 4-rank `c=64` decode trace (`sglang_iter6_c64_decode_v2`, 12 pure `DECODE bs=64` steps via `qwen4_exp_L2422_split18_fwd`) and adds Section 8 (`sol_analyzer --e2e_gaps` deterministic roofline-gap attribution pairing Iter 6 `c64_extend` + `c64_decode_v2`). The original v1 report (`qwen4_v5p_sglang_iter6_report.md`) is preserved intact per non-overwrite artifact policy.  
**Measurement vs. Inference Discipline:** Every latency, op count, percentage, shape, layout, and roofline number below is **measured** directly from XProf 2.24.4 CLI and `sol_analyzer` outputs saved under `sglang_iter6/`. Root-cause interpretations, steady-state router-diversity comparisons, and optimization recommendations are explicitly labeled **inferred**.

---

## 1. Executive Summary — Direct Answers to All Four Questions

| Question | Iter 5 Measured | Iter 6 Measured | Measured Delta | Verdict |
|---|---:|---:|---:|---|
| **(1) 2K Extend (`c64_extend`) Step Time** | **105.248 ms** avg / **105.45 ms** steady (fwd `102.064` / active `101.433 ms`) | **74.503 ms** avg / **74.614 ms** steady (fwd `70.682` / `70.819` steady; active `70.293` / `70.511 ms` steady) | **−30.745 ms (−29.2%, 1.41× faster)** (active `−31.140 ms`, **−30.7%**) | **Confirmed major win.** Closely matches live unprofiled **−29.6% TTFT** gain (`74.61 vs 105.45 ms = −29.2%`). |
| **(1b) 2K Extend Hyper-Connections & Retile Copies** | **42.048 ms** (`41.5%` act / `40.0%` step; `35.776` `hyperconnection.py` + **163** `T(4,128)->T(8,128)` retile copies = **`6.272 ms`**) | **11.380 ms** (`16.2%` act / `15.3%` step: 80× `_mix_gate` **`7.998 ms`** + 80× `_combine` **`2.733 ms`** + 81st residual `0.381 ms` + **5** copies **`0.269 ms`**) | **−30.667 ms (−72.9%, 3.69× faster)**; retiles **163 → 5 copies (`−6.003 ms`, −95.7%)** | **Verified 100% active.** All 80 transformer-layer HC boundaries now run Pallas `_mix_gate` (`99.97 us/call`) + `_combine` (`34.17 us/call`). |
| **(2) `c=64` Pure Decode (`c64_decode_v2`) Step Time & HC** | **14.207 ms** avg (`13.674–14.625 ms`; fwd `13.404` / active **`13.239 ms`**; **HC `3.089 ms` = 21.7% step**; `gmm_v2` `2.784 ms` ramping `2.24→3.18 ms`; **`non-gmm` `10.455 ms`**) | **13.938 ms** steady (`s01..s10`, `13.682–14.194 ms`, identical across all 4 ranks; fwd `13.089` steady; active **`12.967 ms`** avg / `12.961 ms` steady; **HC `1.100 ms` = 7.9% step**; `gmm_v2` **`4.171 ms`** steady; **`non-gmm` `8.797 ms`**) | **HC: −1.989 ms (−64.4%, 2.81× faster; retiles 162→4, −98.0%)!**<br>**Non-`gmm_v2` active: −1.658 ms (−15.9%)**<br>Raw step: −0.269 ms (offset by `+1.387 ms` mid-gen `gmm_v2` router diversity, `+0.232 ms` 161→260 MB `ple_state_pool` copy, `+0.233 ms` `sc_ragged_gather_v2` wait) | **Confirmed 2.81× HC win + key decode finding.** Matched to steady-state expert diversity (`gmm_v2 = 4.171 ms`), Iter 5 would be ~`15.59 ms`, so Iter 6 saves **~1.66 ms (−10.6%)** steady decode! `_mix_gate` still runs a redundant `nc=1` 2-stage HBM split (`0.830 ms`; fusing recovers ~`0.35–0.43 ms`). |
| **(2b) `c=64` Decode Host-Wall Margin (`cpu:0`)** | `scheduler.run_batch` `8.96 ms`, `TorchDynamo` `3.60 ms`, `Acquire semaphore` `2.83 ms`, idle gap `0.071 ms` | `scheduler.run_batch` **`9.41 ms`** (`8.97–9.63 ms` across ranks), `TorchDynamo` **`3.86 ms`**, `Acquire semaphore` **`2.20 ms/step`** (`1.88–2.52 ms` across ranks), steady TPU idle gap **`0.0718 ms` (99.48% steady duty cycle)** | **Zero TPU idle gap opened up** (`0.071 → 0.072 ms`); host-ahead margin is **`~2.2–2.7 ms` traced / `~4.1–4.7 ms` unprofiled** above ~9.2–9.8 ms CPU wall | **Still firmly TPU-bound today, but ~2.5–4.2 ms from the host wall.** Further TPU decode cuts (FP8 MoE + fused `_mix_gate` + retile fixes) WILL hit the host wall unless `TorchDynamo` lookup (`3.86 ms`) is removed. |
| **(3) `c=1` Decode (`c1_decode`) Active TPU vs. Host CPU Wall** | Active **`5.833 ms`** (HC **`1.382 ms`**); traced steady **`11.069 ms`** (unprofiled ~9.2 ms; exposed idle gap `3.38–5.09 ms`) | Active **`5.370 ms`** (HC **`1.018 ms`**, `−26.4%`); traced steady **`10.389 ms`** (rank0, `10.09–10.77 ms`; exposed idle gap **`4.225 ms`** rank0 / **`4.316 ms`** rank2) | Active **−0.463 ms (−7.9%)**; HC **−0.365 ms (−26.4%)**; exposed TPU idle **43.2% of step** | **Host CPU Dispatch-Bound (`host-critical-path` #1).** `ragged_gather_v2 <= 64` bypass stays intact (0 SC events). Invariant ~10.4 ms traced (~9.2 ms unprofiled) `cpu:0` loop sits **~4.5 ms above** the 5.84 ms TPU busy time. |
| **(4) New Top Remaining Bottlenecks + `sol_analyzer`** | Extend: **HC (40.0%)** > MoE non-GEMM (14.5%) > `gmm_v2` (13.1%)<br>`c=64` Dec: **HC (21.7%)** > `gmm_v2` (19.6%) > GDN (10.1%)<br>SOL pred: `2,478.7 tok/s` (`39.4%` cur SOL) | **`c=64` Decode:** **`gmm_v2` (29.9% / 4.17 ms)** > **MoE non-GEMM (13.0% / 1.82 ms)** > GDN (9.9%) > Post-Pallas HC (7.9%) > RPA v3 (6.8%) > TP AR (6.0%) > Large retiles (5.6%)<br>**2K Extend:** **MoE non-GEMM (21.1%)** > **`gmm_v2` (18.6%)** > HC (15.3%) > TP AR (11.6%)<br>**`c=1` Decode:** **Host CPU (43.2%)** > HC (9.8%) > `gmm_v2` (8.1%)<br>**SOL pred:** **`2,959.7 tok/s` (+19.4%, `47.0%` cur SOL / `25.9%` tgt SOL)** | HC dethroned in **both** 2K extend (#1→#3) and `c=64` decode (#1→#4)! **MoE (GEMM + non-GEMM) is now 42.9% of `c=64` decode & 39.7% of 2K extend.** | **Next levers (Inferred):** (1) **FP8 weights + FP8 KV** (cuts #1 `gmm_v2` `4.17 ms` & #5 `RPAd` `0.91 ms`); (2) **FastMoE permute/combine/topk fusion** (`sol_analyzer` #1 & #2 E2E gaps: `6.84%` + `3.50%`); (3) **Fix `ple_state_pool` + `mRoPE` copies** (`−0.783 ms` free across all phases); (4) **Collapse `nc=1` 2-stage `_mix_gate`** (`−0.35–0.43 ms`); (5) **Bypass `TorchDynamo` cache lookup (`3.86 ms`)** before TPU decode drops below ~9.5 ms. |

---

## 2. Traces Analyzed, 4-Rank Coverage & Verbatim Requested Fields

### 2.1 Trace Inventory & 4-Rank Coverage (Measured)

All three clean Iter 6 traces contain **4 synchronized `.xplane.pb` files (`rank0`..`rank3`)** covering all **4 TPU v5p chips = 8 TensorCores** (2-core SPMD, 1 TC per XLA device half), **16 SparseCores**, and `/host:CPU` (`cpu:0`) timelines on every rank. Event counts strictly exclude hardware performance-counter events (`VF_CHIP_*`, `*COUNTER*`).

| Trace Label | Session ID | Read Time (s) | Devices Traced (All 4 Ranks) | `XLA Ops` Event Counts (Per TC, Excl. Counters) | SparseCore `TEC 0` Event Counts (Per SC) | Coverage & Phase Verification Note |
|---|---|---:|---|---|---|---|
| `sglang_iter6_c64_extend` | `sglang_iter6_c64_extend` | 97 | 8 TCs + 16 SCs + 4 `cpu:0` | 83,616–83,652 per TC (balanced across all 8 TCs) | 166,332–166,344 per SC across all 16 SCs | **Full TP=4 coverage.** 12 pure 2K-padded `EXTEND` steps (`split4_fwd`, `pid=2247666046869657511`): `s00` is `bs=1 toks=1030` (`67.90 ms` active), `s01..s11` are steady `bs=2..3 toks=1931..1990` (`70.51 ms` active). |
| **`sglang_iter6_c64_decode_v2`** *(clean recapture)* | `sglang_iter6_c64_decode_v2` | 92 | 8 TCs + 16 SCs + 4 `cpu:0` | **64,656–64,668 per TC** (`5,365–5,366` unique ops; balanced across all 8 TCs) | **6,720 per SC** across all 16 SCs (`40× sc_ragged_gather_v2/step` active at `m=512 > 64`) | **Full TP=4 coverage; 100% pure `DECODE bs=64` verified!** 12 consecutive `qwen4_exp_L2422_split18_fwd` steps (`pid=3916903540207024980` on rank0), 0 extend steps, 0 stalls; steady `s01..s10` step-to-step locked at **`13.9376–13.9377 ms`** across all 4 ranks. *(Replaces superseded v1 `c64_decode` which captured 12 extend steps.)* |
| `sglang_iter6_c1_decode` | `sglang_iter6_c1_decode` | 135 | 8 TCs + 16 SCs (s00 only) + 4 `cpu:0` | 59,287–59,290 per TC (balanced across all 8 TCs) | 6,970–6,971 per SC (**100% inside `s00` `split2_fwd`; 0 during `s01..s11` decode!**) | **Full TP=4 coverage.** 1 initial 1K extend step (`s00`: `split2_fwd`, `bs=1 toks=517`, `40.465 ms` rank0) + **11 `c=1` decode steps** (`s01..s11`: `split6_fwd`, `pid=3686199574703946955`, `5.370 ms` active; steady `10.389 ms` step-to-step). |

### 2.2 Verbatim Requested Fields (Measured Directly by XProf 2.24.4)

| Field | `sglang_iter6_c64_extend` | **`sglang_iter6_c64_decode_v2`** | `sglang_iter6_c1_decode` | Source Tool & Caveats |
|---|---|---|---|---|
| `duty_cycle_percent` | `"95.8%"` (rank0: `"95.7%"`) | **`"92.8%"`** (rank0: `"92.4%"`; **steady `s01..s10` busy share = `99.48%`**) | `"61.1%"` (rank0: `"61.2%"`) | `get_kpi_metrics` (all-hosts merged; Iter 5 was `"89.5%"` / `"98.5%"` / `"42.4%"`). `c64_decode_v2`'s `"92.8%"` reflects solely `s00`'s `0.20–3.24 ms` profiler-start offset across ranks; steady `s01..s10` idle gap is `0.0718 ms` (`99.48%` busy). |
| `mxu_utilization_percent` | `null` (`unavailable`) | **`null` (`unavailable`)** | `null` (`unavailable`) | `get_kpi_metrics` — hardware perf counters (`tpu_perf_counters=True`) not captured; **unknown, NOT 0%**. `get_kernel_utilization` on rank0 exits 1 (`INTERNAL_ERROR`). |
| `roofline_utilization` | `"29.34%"` (rank0: `"68.14%"`) | **`"50.08%"`** (rank0: `"49.87%"`) | `"53.05%"` (rank0: `"53.11%"`) | `get_kpi_metrics` (`flops_provenance`: `mixed` / `mixed` / `opaque_custom_call`) — **strict lower bound** (`custom_call_share_pct` = `23.25%` / **`47.07%`** / `12.69%` all-hosts; `38.09%` / **`54.39%`** / `23.88%` rank0; `c64_decode_v2` `compute_efficiency_percent = "1.69%"`, `bound_by = "HBM"`). |
| `peak_hbm_gib` | `86.95` GiB (`90.83%` of 95.73 GiB) | **`87.03` GiB** (`90.91%` of 95.73 GiB; heap `86.11`, stack `0.93`, free `8.69`, frag `1.9%`) | `86.93` GiB (`90.81%` of 95.73 GiB) | `get_kpi_metrics` & `get_memory_profile` (rank0). Up `+22.2 GiB` vs Iter 5 (`64.8 GiB`) because `--mem-fraction-static 0.65` allocated **49,185 KV pages & 1,761 recurrent/PLE slots** (vs 30,478–30,549 & 1,091 in Iter 5). |
| `tc_idle_ms_average` | `"0.00"` ms | **`"0.00"` ms** *(steady `events_db` gap: **`0.0718 ms`**)* | `"0.00"` ms | `get_overview` — SGLang omits `StepMarker` annotations (`get_step_trace` returns `NO_DATA`). Measured `events_db` steady inter-module TPU idle gaps: **`1.323 ms`** (`0.56–0.75 ms` ranks 1–3) for `c64_extend`; **`0.0718 ms`** (`0.0716–0.0719 ms` across all 4 ranks) for `c64_decode_v2`; **`4.225 ms`** (`3.99–4.32 ms`) for `c1_decode`. |
| `sc_idle_ms_average` | `null` (`NO_DATA`) | **`null` (`NO_DATA`)** | `null` (`NO_DATA`) | `none` — Not emitted by `get_overview`; `get_step_trace` returns `NO_DATA`. |
| `tc_infeed_ms_average` | `"0.00"` ms | **`"0.00"` ms** | `"0.00"` ms | `get_overview` — `"0.00"` due to absent `StepMarker` telemetry (`check_host_boundness` returns `INSUFFICIENT_DATA`). |

### 2.3 What the Tools Could Not See (Mandatory Telemetry & Scope Limits)
1. **MXU hardware counters absent:** `mxu_utilization_percent` is `null` (`status: unavailable`) and `get_kernel_utilization` exits 1 (`INTERNAL_ERROR: no data returned`) on `rank0.xplane.pb` across all traces because `tpu_perf_counters=True` was not enabled. Never interpret this as 0% MXU utilization.
2. **LLO debug info absent:** `get_llo_analysis` returns `status: UNAVAILABLE`, `reason: LLO_DATA_ABSENT` on all traces (captured without `--xla_xprof_register_llo_debug_info=true`). Pallas custom calls (`_mix_gate`, `_combine`, `gmm_v2`, `RPAd`/`RPAm`, `fused_conv1d_gdn`, `twoshot_all_reduce_tp4`) are measured as opaque timed blocks with verbatim HLO `call_shapes` rather than LLO bundle/register/spill schedules.
3. **Opaque custom-call roofline caveat:** In `c64_decode_v2`, Pallas custom calls now account for **`47.07%` all-hosts (`54.39%` rank0)** of device self-time with 0 XLA cost-model FLOPs (because `_mix_gate` and `_combine` moved Hyper-Connections into Pallas custom calls alongside `gmm_v2`, `fused_conv1d_gdn`, `RPAd`, and `twoshot_all_reduce_tp4`). `roofline_utilization` (`50.08%`) and `compute_efficiency_percent` (`1.69%`) are strict lower bounds on true hardware utilization.
4. **No `StepMarker` annotations:** `get_step_trace` returns `NO_DATA` and `get_overview` emits `"0.00"` for step timings; all per-step module durations, active op sums, post-forward `tt_jit_*` spans, and host idle gaps are measured directly via `query_events_db` on `XLA Modules`, `XLA Ops`, and `cpu:0`.
5. **Container-only kernel paths:** All dispatcher/kernel paths (`/sgl-workspace/sglang/...`) reside inside the serving container image rather than on this macOS host, and no running `server` job was provided for `introspect_kernel.py`. Accordingly, `source_file` is omitted from `hot_ops` and `kernel-block` levers while verbatim container dispatcher lines are preserved in `hot_ops.source`.
6. **Router diversity difference between Iter 5 & Iter 6 `c=64` decode captures:** Both captures are valid `c=64` decode runs, but Iter 5 captured early decode tokens right after prefill (`gmm_v2` ramping `2.24 → 3.18 ms`, avg `2.784 ms`), whereas Iter 6 `c64_decode_v2` waited until `num_running_reqs == 64`, `num_queue_reqs == 0` + `0.5s` settle (~35+ tokens into generation) where all 64 sequences had reached steady-state expert diversity (`gmm_v2` `3.914–4.435 ms`, avg **`4.171 ms`**). Both raw and router-diversity-matched comparisons are reported in §4.1.

---

## 3. Question 1 Deep Dive — 2K Extend (`c64_extend`) & Hyper-Connections Pallas Fusion Verification

### 3.1 Measured Step-to-Step & 100%-Accounted Subsystem Breakdown (Iter 5 vs. Iter 6)

Rank 0 `TPU:0` executed **12 pure 2K-padded extend steps** (`qwen4_exp_L2422_split4_fwd(2247666046869657511)`, **`6,779` HLO ops/step** — down **`−2,525` ops/step** from Iter 5's `9,304`!). Step 0 (`s00`: `step[EXTEND bs=1 toks=1030]`) ran `67.902 ms` active (`69.167 ms` main fwd) due to lower GDN (`2.037 vs 3.77 ms`), `gmm_v2` (`13.318 vs 13.83–14.01 ms`), and `RPAm` (`0.305 vs 0.50–0.58 ms`) work on 1 sequence; steady steps `s01..s11` (`bs=2..3 toks=1931..1990`) ran **`70.511 ms` active** (`70.288–70.734 ms`), **`70.819 ms` main fwd** on rank 0 (`71.43–71.62 ms` on ranks 1–3 due to `0.7–1.2 ms` TP entry skew), **`2.289 ms`** across 48 eager post-fwd `tt_jit_*` modules, **`1.323 ms`** steady gap on rank 0 (`0.56–0.73 ms` on ranks 1–3), and **`74.614 ms` steady step-to-step** (`74.503 ms` all-11 avg; ranks 0–3 steady step-to-step tightly locked at `74.614–74.652 ms`, `<0.05%` spread).

| Subsystem (`c64_extend`, 2K tok, per-TC ms, 12-step avg) | Iter 5 (ms) | Iter 6 (ms) | Delta (ms) | Iter 6 % Active | Iter 6 % Step | Verification & Key Change |
|---|---:|---:|---:|---:|---:|---|
| **Hyper-Connections (Total)** | **42.048** | **11.380** | **−30.667** | **16.2%** | **15.3%** | **3.69× faster (−72.9%)! Drops from #1 (40.0%) → #3 (15.3%).** Explains **98.5%** of active op gain! |
| &nbsp;&nbsp;↳ Pallas `_mix_gate` (`hc_gated_residual.py:615`, 80 calls) | 0.000 | **7.998** | +7.998 | 11.4% | 10.7% | **Verified active:** `99.97 us/call` mean (`7.996–7.998 ms` invariant across all 12 steps) |
| &nbsp;&nbsp;↳ Pallas `_combine` (`hc_gated_residual.py:959`, 80 calls) | 0.000 | **2.733** | +2.733 | 3.9% | 3.7% | **Verified active:** `34.17 us/call` mean (`2.728–2.736 ms` invariant across all 12 steps) |
| &nbsp;&nbsp;↳ Residual `hyperconnection.py` Python/XLA ops | 35.776 | **0.381** | −35.396 | 0.5% | 0.5% | **−98.9% eliminated!** Only 1 unfused exit/final HC reduction remains |
| &nbsp;&nbsp;↳ Unattributed `T(4,128)->T(8,128)` retile copies | 6.272 | **0.269** | −6.003 | 0.4% | 0.4% | **158 of 163 copies GONE (−95.7%)!** Only 5 copies remain (see §3.2) |
| **MoE: `gmm_v2` (gate/up/down, 80 calls)** | 13.818 | **13.872** | +0.054 | **19.7%** | **18.6%** | Unchanged (`8.001 ms` gate/up `200.0 us/call` + `5.870 ms` down `146.8 us/call`; `14.00 ms` steady) |
| **TP All-Reduce Collectives (80 XLA AR)** | 8.684 | **8.632** | −0.052 | **12.3%** | **11.6%** | Exposed `distributed_all_reduce` (`parallel_state.py:1154`, `107.9 us/call`) |
| **MoE: `dense_gather_reduce` (combine)** | 7.292 | **7.862** | +0.570 | **11.2%** | **10.6%** | 40 SC `gather_offload` (`:245`) + 40 `fusion.*` (`:261`, `57.9 us/call`) |
| **MoE: `sc_ragged_gather_v2` (permute)** | 4.863 | **4.861** | −0.002 | **6.9%** | **6.5%** | 40 calls (`121.5 us/call`), **100% exposed** (`1,224/1,224` call windows exposed in `analyze_async_overlap`) |
| Dense Projections (`unquant.py`) | 4.571 | **4.425** | −0.146 | 6.3% | 5.9% | Includes `0.789 ms` 5.12 GB PLE embed SC gather (`gather_offload_async_done.2`) + `3.637 ms` GEMMs |
| GDN (Kernel + Gated Norm/Misc) | 5.072 | **5.285** | +0.213 | 7.5% | 7.1% | `fused_conv1d_gdn_per_seq_b1_c64` `3.628 ms` (`120.9 us/call`, `3.77 ms` steady) + `1.657 ms` norm/misc |
| Model Glue + PLE n-gram index + Unattributed Misc | 5.988 | **4.920** | −1.068 | 7.0% | 6.6% | `2.188 ms` glue + `1.153 ms` PLE n-gram (`qwen4_exp.py:944`) + `1.268 ms` small fusions + `0.312 ms` async copy (**−0.803 ms** vs Iter 5 `1.115 ms`!) |
| MoE: router/topk/sort/overhead | 3.038 | **2.962** | −0.076 | 4.2% | 4.0% | Unchanged (`topk.py` + `fused_moe_op.py`) |
| Layer-2 PLE (Total, matched) | 2.866 | **2.902** | +0.036 | 4.1% | 3.9% | Packed conv `1.970 ms` (`−0.186 ms`) + `u32[262144]` scatter `0.277 ms` + **`ple_state_pool` copy `0.655 ms` (`+0.222 ms` from 161→260 MB pool growth)** |
| Hook: `fp4_kv_exact.py` | 1.321 | **1.349** | +0.028 | 1.9% | 1.8% | Unchanged |
| RoPE + 134 MB Table Copy | 0.842 | **0.839** | −0.003 | 1.2% | 1.1% | `mrope.py` `0.662 ms` + `copy.101480` (`bf16[1048576,64]`) `0.178 ms` |
| Attention (`pallas_tpu_rpa_v3`) | 0.645 | **0.648** | +0.003 | 0.9% | 0.9% | `RPAm` `0.524 ms` (`52.4 us/call`) + sched `0.115 ms` + `RPAd` guard `0.010 ms` |
| RMSNorm (`layernorm.py`) | 0.389 | **0.357** | −0.032 | 0.5% | 0.5% | Unchanged |
| **Total Active Ops (100.0% accounted)** | **101.433** | **70.293** *(70.511 steady)* | **−31.140** | **100.0%** | **94.3%** | **−30.7% active compute** (`−30.67 ms` HC + `−1.13 ms` unattributed/async relief, offset by `+0.57 ms` combine & `+0.22 ms` PLE pool copy) |
| Main Forward Module (`split4_fwd`, rank 0) | 102.064 | **70.682** *(70.819 steady)* | −31.382 | — | 94.9% | `pre_first_op_ms` avg `0.264 ms` on rank 0 (`0.9–1.2 ms` on ranks 1–3) |
| Post-Forward `tt_jit_*` Modules (48 mods) | 2.197 | **2.289** | +0.092 | — | 3.1% | `index_put_` `0.620`, logits AG `0.572`, AR `0.275`, `to_copy` `0.243`, `argmax` `0.143`, `mm` `0.129 ms` |
| Inter-Step Host/Idle Gap (rank 0) | 1.008 | **1.354** *(1.323 steady)* | +0.346 | — | 1.8% | `0.558–0.747 ms` on ranks 1–3; device-bound (`duty_cycle = 95.8%`) |
| **Step-to-Step Total (2K Extend)** | **105.248** *(105.45 steady)* | **74.503** *(74.614 steady)* | **−30.745** *(−30.84 steady)* | — | **100.0%** | **37.25 ms / 1K tok** (vs `52.62 ms/1K` in Iter 5, `62.67 ms/1K` in Iter 3; **1.41× vs Iter 5, 1.68× vs Iter 3**) |

### 3.2 HLO Proof: Both Pallas Kernels Active & 158 of 163 `T(4,128)->T(8,128)` Retile Copies Eliminated
Scanning every line of `c64_extend/rank0_hlo_short.txt` (`45.25 MB`, `83,078` lines, `14,701` ENTRY instructions) confirms:
1. **`_mix_gate` (`sglang_tpu/kernels/hc_gated_residual.py:615`, `jit(_mix_gate)/pallas_call`)**: **80 calls/step** (all 40 layers × 2 boundaries), taking **`7.9976 ms/step` (`99.97 us/call`)** on native 2D `bf16[2048,8192]{1,0:T(8,128)(2,1)}` inputs and producing `bf16[2048,2048]{1,0:T(8,128)(2,1)}` + `bf16[2048,4]{1,0:T(8,128)(2,1)}` with zero layout retiles.
2. **`_combine` (`sglang_tpu/kernels/hc_gated_residual.py:959`, `jit(_combine)/pallas_call`)**: **80 calls/step**, taking **`2.7334 ms/step` (`34.17 us/call`)** on native 2D `bf16[2048,8192]` + `bf16[2048,2048]` + `bf16[2048,4]`.
3. **158 of 163 `,4,2048]` HC retile copies completely vanished (`6.2715 → 0.2688 ms/step`, `−95.7%`):**
   - Exactly **5** `,4,2048]` copies remain in the entire 83,078-line HLO graph:
     - `copy.102206` (`68.3 us`), `copy.102208` (`68.1 us`), `copy.102210` (`58.5 us`), `copy.102209` (`15.2 us`) — **4 copies (`0.2102 ms`)** feeding `layers.1[Qwen4ExpLinearDecoderLayer]/attn_boundary` (Layer-2 PLE 0-indexed boundary).
     - `copy.102240` (`58.6 us`) — **1 copy** feeding `hyper_connection_mixer.hc_norm[GroupedGemmaRMSNorm]` (the 81st final HC exit reduction before the LM head, which also accounts for the `0.3806 ms` of residual `hyperconnection.py` ops).
   - Zero `,4,2048]` copies exist at any of the 80 transformer-layer HC boundaries.
4. **Bonus 1K Extend Check (`s00` `split2_fwd` inside `c1_decode`):** In `c1_decode`'s initial 1K-padded extend step (`step[EXTEND bs=1 toks=517]` → `split2_fwd`, `1024` tokens, `39.730 ms` active / `40.465 ms` rank0 main fwd), both Pallas HC kernels also fired across all 80 boundaries: `_mix_gate` = **`4.243 ms`** (`53.04 us/call`), `_combine` = **`1.037 ms`** (`12.97 us/call`), residual `hyperconnection.py` = `0.190 ms`, 5 copies = `0.146 ms` → **total HC = `5.617 ms`** (`14.1%` active; down **~3.3×** from Iter 5's `~18.8 ms` / `45%` in 1K extend!).

---

## 4. Question 2 Deep Dive — Clean `c=64` Decode (`c64_decode_v2`, `split18_fwd`): 2.81× HC Cut, Router-Diversity `gmm_v2` Shift, & Host-Wall Margin

### 4.1 Measured Step-to-Step & 100%-Accounted Subsystem Breakdown (Iter 5 vs. Iter 6 `c64_decode_v2`)

Across all 4 ranks, `sglang_iter6_c64_decode_v2` captured **12 pure `DECODE bs=64` steps** (`qwen4_exp_L2422_split18_fwd`, `pid=3916903540207024980` on rank0; **`5,365–5,366` unique ops / `~5,388` XLA Ops per step**, down **`−1,856` ops/step** from Iter 5's `7,244`!). Zero extend steps and zero stalls occurred. Only step 0 (`s00`) carried the initial `/start_profile` capture-alignment offset inside `pre_first_op_ms` (`2.774 ms` rank0, `1.213 ms` rank1, `0.200 ms` rank2, `3.243 ms` rank3 — the sole cause of whole-window `duty_cycle_percent = 92.8%`). On steady steps **`s01..s10`** (10 full step intervals), all 4 ranks were tightly locked to `<0.001 ms`:
- **Steady step-to-step (`s01..s10`):** **`13.9377 ms`** avg (`13.682–14.194 ms`; rank0 `13.9377`, rank1 `13.9376`, rank2 `13.9377`, rank3 `13.9377 ms`)
- **Steady main forward (`split18_fwd`):** **`13.0893 ms`** avg (`12.841–13.355 ms`; all-12 avg `13.3258 ms` including `s00` offset)
- **Active XLA Ops inside `split18_fwd`:** **`12.9674 ms`** all-12 avg (**`12.9605 ms`** steady `s01..s11`, range `12.713–13.226 ms`; across ranks: `12.9674 / 12.9672 / 12.9682 / 12.9677 ms`)
- **Post-forward 30 `tt_jit_*` modules:** **`0.7684 ms`** (`all_gather` `0.290`, `to_copy` `0.119`, `mm` `0.110`, `argmax` `0.087`, 26 small ops `0.162 ms`; vs Iter 5 `0.766 ms`)
- **Exposed steady TPU idle gap (`s01..s10`):** **`0.0718 ms`** (`0.0716–0.0719 ms` across ranks; `max_gap = 7.7 us`; **`99.48%` steady TPU duty cycle**, identical to Iter 5's `0.071 ms`!)

| Subsystem (`c=64` decode, 64 tok/step, per-TC ms, 12-step avg) | Iter 5 (ms) | Iter 6 `v2` (ms) | Delta (ms) | Iter 6 % Active | Iter 6 % Steady Step | Verification & Key Change |
|---|---:|---:|---:|---:|---:|---|
| **MoE: `gmm_v2` (gate/up/down, 80 calls)** | 2.784 | **4.171** | **+1.387** | **32.2%** | **29.9%** | **New #1 bottleneck!** Gate/up `2.466 ms` (`61.64 us/call`) + down `1.705 ms` (`42.62 us/call`). Steady-state mid-gen expert diversity (`3.914–4.435 ms`, vs Iter 5 early-decode ramp `2.24→3.18 ms`; still `< 5.51 ms` uniform-routing SOL floor). |
| **Non-`gmm_v2` Active Ops Subtotal** *(invariant across steps: `8.791–8.805 ms`!)* | **10.455** | **8.797** | **−1.658** | **67.8%** | **63.1%** | **True steady-state Iter 6 decode gain: −1.658 ms (−15.9% non-`gmm_v2`, −10.6% matched step)!** |
| **Hyper-Connections (Total)** | **3.089** | **1.100** | **−1.989** | **8.5%** | **7.9%** | **2.81× faster (−64.4%)! Drops from #1 (21.7%) → #4 (7.9%).** Retiles **162 → 4 copies (−98.0%)**! |
| &nbsp;&nbsp;↳ Pallas `_mix_gate` Stage 1 (`hc_gated_residual.py:713`, 80 calls) | 0.000 | **0.425** | +0.425 | 3.3% | 3.0% | `5.31 us/call` — outputs `f32[1,64,256]` (`nc=1`!) + `1.0 MiB` `x_norm` to HBM |
| &nbsp;&nbsp;↳ Pallas `_mix_gate` Stage 2 (`hc_gated_residual.py:778`, 80 calls) | 0.000 | **0.405** | +0.405 | 3.1% | 2.9% | `5.07 us/call` — reads Stage 1 HBM buffers right back (`0.830 ms` total; see §4.2!) |
| &nbsp;&nbsp;↳ Pallas `_combine` (`hc_gated_residual.py:988`, 80 calls) | 0.000 | **0.227** | +0.227 | 1.8% | 1.6% | `2.84 us/call` — Megacore Pallas `hc_combine_pallas` active on all 80 boundaries |
| &nbsp;&nbsp;↳ Residual `hyperconnection.py` (81st final exit/norm) | 2.465 | **0.031** | −2.434 | 0.2% | 0.2% | **−98.8% eliminated** (only 12 small ops at final exit HC collapse) |
| &nbsp;&nbsp;↳ Unattributed HC `T(4,128)->T(8,128)` retile copies | 0.624 | **0.013** | −0.612 | 0.1% | 0.1% | **158 of 162 copies GONE (−98.0%)!** Only 4 `[8,8,4,2048]` boundary copies remain |
| **GDN (Total: kernel + gated norm/wrapper)** | 1.439 | **1.385** | −0.054 | **10.7%** | **9.9%** | `fused_conv1d_gdn_batched_b8_c1` **`1.009 ms`** (`33.64 us/call` × 30) + `0.375 ms` norm/misc |
| **Attention (`pallas_tpu_rpa_v3` + 10 `[8,8,4,256]` copies)** | 0.934 | **0.966** | +0.032 | **7.4%** | **6.9%** | `RPAd-p_64-bq_1_1-bkv_2112_2112` **`0.913 ms`** (`91.31 us/call` × 10) + `0.025 ms` sched + `0.011 ms` `RPAm` + `0.017 ms` 10 attn-out `T(4,128)` copies |
| **MoE: router/topk/sort/overhead** | 0.985 | **0.920** | −0.065 | **7.1%** | **6.6%** | `fused_moe_op.py:1011` `0.207`, `topk.py:1135` `0.188`, `sort` `:1335` `0.166`, `topk.py:1153` `0.121 ms` |
| **TP All-Reduce Collectives** | 0.893 | **0.830** | −0.063 | **6.4%** | **6.0%** | 80× `twoshot_all_reduce_tp4` **`0.813 ms`** (`10.17 us/call`) + 1× XLA AR `0.017 ms` |
| **Layer-2 PLE (Total: 260 MB retile + compute)** | 0.577 | **0.793** | **+0.216** | **6.1%** | **5.7%** | **`copy.17725` + `copy.17442` grew `0.373 → 0.606 ms` (`+0.232 ms`, 1.62×)** directly matching `1,091 → 1,761` slot pool expansion (`160.9 → 259.6 MB`, 1.61×) under `--mem-fraction-static 0.65`! Compute/scatter/pool-meta = `0.188 ms` (`−0.016 ms`). |
| Dense Projections (`unquant.py`) | 0.630 | **0.612** | −0.017 | 4.7% | 4.4% | 232 linear fusions at `unquant.py:1036` (`0.576 ms`) + `0.037 ms` misc |
| MoE: `dense_gather_reduce` (combine) | 0.487 | **0.534** | +0.047 | 4.1% | 3.8% | `:245` `0.346 ms` (120 ops) + `:261` `0.145 ms` (40 reduce fusions) + misc `0.043 ms` |
| Hook: `fp4_kv_exact.py` | 0.436 | **0.434** | −0.002 | 3.3% | 3.1% | Unchanged (`:40` `0.298 ms` + `:37` `0.080 ms` + misc `0.057 ms`) |
| **MoE: `sc_ragged_gather_v2` (SparseCore permute)** | 0.128 | **0.362** | **+0.233** | 2.8% | 2.6% | 40× `call-done` **`0.350 ms` (`8.74 us/call`)** + `0.012 ms` `call-start/update` (SparseCore runs `~9.8 us/call` = `0.391 ms/step`; `call-done` now arrives `~1 us` after `call-start.update`, exposing `~8.74 us` of wait vs `3.20 us` in Iter 5). |
| Model Glue + Unattributed Misc + Async Copy | 0.478 | **0.459** | −0.019 | 3.5% | 3.3% | `0.177 ms` glue + `0.151 ms` small fusions + `0.131 ms` async `copy-done/start` (`−0.074 ms`) |
| RoPE + 134 MB Table Copy | 0.306 | **0.320** | +0.014 | 2.5% | 2.3% | `copy.16989` (`bf16[1048576,64]`) **`0.177 ms`** + `mrope.py` `0.143 ms` |
| RMSNorm (`layernorm.py`) | 0.074 | **0.082** | +0.008 | 0.6% | 0.6% | Unchanged |
| **Total Active TPU Ops (100.0% accounted)** | **13.239** | **12.967** *(12.961 steady)* | **−0.271** | **100.0%** | **93.0%** | **Exact reconciliation:** `−1.989 ms` HC + `−0.184 ms` minor savings, offset by `+1.387 ms` steady-state `gmm_v2` diversity + `+0.232 ms` 260 MB PLE copy + `+0.233 ms` `sc_ragged_gather_v2` wait + `+0.049 ms` misc. |
| Main Forward Module (`split18_fwd`, steady `s01..s11`) | 13.404 | **13.089** *(13.326 all-12)* | −0.315 | — | 93.9% | Steady `pre_first_op_ms = 0.019 ms` (`s00` only: `0.200–3.243 ms` capture start offset) |
| Post-Forward `tt_jit_*` Modules (30 eager mods) | 0.766 | **0.768** | +0.002 | — | 5.5% | Identical (`all_gather` `0.290`, `to_copy` `0.119`, `mm` `0.110`, `argmax` `0.087 ms`) |
| **Exposed Inter-Module TPU Idle Gap (`s01..s10`)** | 0.071 | **0.072** *(0.0716–0.0719)* | +0.001 | — | **0.5%** | **No host-starvation gap opened (`99.48%` steady TPU duty cycle)!** |
| **Step-to-Step Total (`c=64` Decode Steady)** | **14.207** *(13.67–14.63)* | **13.938** *(13.68–14.19)* | **−0.269** *(**−1.656 matched**)* | — | **100.0%** | **4,592 tok/s decode steady-state** (vs `~4,104 tok/s` at matched `gmm_v2` in Iter 5: **+11.9% steady decode**; combined with **+41% prefill**, explains live unprofiled `+16.1%` 1K/960 & `+27.2%` 1K/256 `c=64` gains!). |

**Per-Step `gmm_v2` vs. Invariant Non-`gmm_v2` Proof (`rank0`, `s00..s11`):** Across all 12 steps, `non-gmm_v2` active ops stayed locked within `±0.007 ms` (**`8.791–8.805 ms`**, mean **`8.797 ms`**), while 100% of step-to-step variance (`12.713–13.226 ms` active) came purely from `gmm_v2` (`3.914–4.435 ms`, mean `4.171 ms`: `2.311–2.625 ms` gate/up + `1.603–1.809 ms` down). Across all 4 ranks, `gmm_v2` was identical (`4.171 / 4.177 / 4.176 / 4.177 ms`), proving balanced TP=4 expert sharding with zero rank straggler.

### 4.2 HLO Proof: Both Pallas HC Kernels Active, 158/162 Retiles Gone, & `nc=1` 2-Stage `_mix_gate` Split Finding
Scanning `c64_decode_v2/rank0_hlo_short.txt` (`31.06 MB`, `44,824` lines, `7,909` ENTRY instructions) and DuckDB `Events` confirms:
1. **158 of 162 Iter 5 HC `T(4,128)->T(8,128)` retile copies completely vanished (`0.6242 → 0.0125 ms/step`, `−98.0%`):** Only **4** unattributed `[8,8,4,2048]` `T(4,128)->T(8,128)` copies remain (`copy.17637`, `copy.17594`, 1 other `f32[8,8,4,2048]` = `0.0112 ms`, plus `copy.17597` `bf16[8,8,4,2048]` = `0.0014 ms`), feeding Layer-2 PLE (`fusion.94.x_vmem_ref`, `qwen4_exp.py:1339`) and the 81st final `hyper_connection_mixer.hc_norm` (`fusion.91`). Another 10 unattributed `T(4,128)->T(8,128)` copies (`0.0170 ms`) are `bf16[8,8,4,256]` → `bf16[64,1024]` attention-output reshapes on the 10 full-attention layers (not HC).
2. **`_combine` (`hc_gated_residual.py:988`, `hc_combine_pallas`) runs cleanly across all 80 boundaries:** `80 calls/step` @ **`2.84 us/call`** = **`0.2269 ms/step`** directly on 2D `bf16[64,8192]` + `bf16[64,2048]` + `bf16[64,4]`.
3. **ACTIONABLE KERNEL FINDING — Redundant `nc=1` 2-stage HBM split inside `_mix_gate` at `c=64` decode:**
   - Stage 1 (`_mix_gate.254`, `hc_gated_residual.py:713`, 80 calls @ `5.31 us` = **`0.4247 ms/step`**) outputs `(bf16[64,8192], f32[1,64,256], f32[1,64,4])` to HBM.
   - Stage 2 (`_mix_gate.211`, `hc_gated_residual.py:778`, 80 calls @ `5.07 us` = **`0.4053 ms/step`**) immediately reads all three HBM tensors back plus `bf16[8192,256]` to produce `(bf16[64,2048], bf16[64,4])`.
   - Just like `c=1` decode (§5.2), the leading dimension **`1`** in `f32[1,64,256]` and `f32[1,64,4]` proves **`nc = 1`** (2-core SPMD v5p exposes 1 TensorCore per device). Splitting Stage 1 + Stage 2 unconditionally on `T <= 64` doubles Pallas launches (`80 → 160`) and writes+reads **`80 MiB/step` (`1.0 MiB × 80`) of `x_norm`** through HBM for zero Megacore parallelism! (Unlike `c=1`, no downstream `reduce` squeeze is emitted at `bs=64`.) **Inferred:** Collapsing Stage 1 + Stage 2 into a single fused Pallas kernel when `nc == 1` (`T <= 64`) should eliminate `~0.35–0.43 ms/step` at `c=64` decode and `~0.35–0.45 ms/step` at `c=1` decode.

### 4.3 `cpu:0` Host-Wall Margin Analysis Across All 4 Ranks (`c=64` Decode)

Deduplicated `cpu:0` timelines across all 4 ranks prove `c=64` decode is **still firmly TPU-device-bound today**, while quantifying the exact remaining headroom above the TorchDynamo host wall:

| `cpu:0` Host Span (Deduplicated Per-Step Avg Across 12 Steps) | `rank0` | `rank1` | `rank2` | `rank3` | Iter 5 (`rank0`) | Role in Critical Path |
|---|---:|---:|---:|---:|---:|---|
| **`scheduler.run_batch`** (main thread enqueue, async) | **9.411 ms** *(9.17–9.69)* | **8.973 ms** | **9.633 ms** | **9.427 ms** | 8.96 ms | Pure host CPU dispatch work |
| &nbsp;&nbsp;↳ `step[DECODE bs=64]` | **7.964 ms** *(7.76–8.20)* | 7.633 ms | 8.179 ms | 8.014 ms | 7.58 ms | Model runner forward enqueue |
| &nbsp;&nbsp;&nbsp;&nbsp;↳ `TorchDynamo Cache Lookup` | **3.858 ms** *(3.74–4.02)* | 3.732 ms | 3.668 ms | 3.586 ms | 3.60 ms | **#1 host CPU bottleneck (guard checks)** |
| &nbsp;&nbsp;&nbsp;&nbsp;↳ `Torch-Compiled Region: 0/18` | **1.338 ms** *(1.28–1.38)* | 1.264 ms | 1.495 ms | 1.473 ms | 1.28 ms | Compiled graph entry & tensor marshaling |
| &nbsp;&nbsp;&nbsp;&nbsp;↳ `aten::_to_copy` (20 dedup calls/step) | **0.896 ms** | 0.844 ms | 0.961 ms | 0.955 ms | ~0.88 ms *(1.75 raw)* | Metadata H2D prep |
| **`scheduler.get_next_batch_to_run`** | **1.020 ms** *(0.99–1.10)* | 0.984 ms | 1.060 ms | 1.017 ms | — | Pure host CPU batch scheduling |
| **`scheduler.recv_requests`** (`gloo:broadcast` `0.07 ms`) | **0.519 ms** *(0.29 steady)* | — | — | — | — | Pure host CPU IPC poll (1× `2.87 ms` spike) |
| **`scheduler.process_batch_result`** (incl. D2H TPU sync!) | **2.710 ms** *(1.06–3.16)* | **3.093 ms** | **2.353 ms** | **2.623 ms** | — | **~2.2–2.7 ms blocking wait for TPU D2H `next_token_ids`** (`0.006 ms` aten ops) |
| **`Acquire semaphore`** (PJRT async thread `tid=9491`, per-step total) | **2.195 ms** | **2.523 ms** | **1.877 ms** | **2.176 ms** | 2.83 ms | **Direct measured host-ahead margin (host waiting on TPU!)** |
| **Exposed Steady TPU Idle Gap (`s01..s10`)** | **0.0718 ms** | **0.0718 ms** | **0.0716 ms** | **0.0719 ms** | 0.071 ms | **0.51% of step — ZERO host starvation!** |

**Single-step `cpu:0` proof (`rank0` steady step `rb[02]`, `13.826 ms` wall):** `+0.000..+9.261 ms` `scheduler.run_batch` (`7.859 ms` `step[DECODE bs=64]`: `3.757 ms` `TorchDynamo Cache Lookup` + `1.318 ms` `Torch-Compiled Region: 0/18`) → `+9.331..+12.356 ms` `scheduler.process_batch_result` (**`3.025 ms`**, matching **`2.488 ms`** `Acquire semaphore` wait with `max=2.186 ms` waiting for TPU D2H completion) → `+12.456..+12.747 ms` `scheduler.recv_requests` (`0.291 ms`) → `+12.813..+13.801 ms` `scheduler.get_next_batch_to_run` (`0.988 ms`).
- **Host-wall margin verdict:** Total pure host CPU work per step is **`~11.0–11.5 ms` traced** (and **`~9.2–9.8 ms` unprofiled**, consistent with `c=1` unprofiled ~9.2 ms TPOT), leaving **`2.2–2.7 ms` traced / `~4.1–4.7 ms` unprofiled headroom** below the `13.938 ms` TPU decode step! However, this margin is now small enough that **cutting `~2.5–4.2 ms` more off `c=64` TPU decode time (e.g., FP8 MoE weights + fused `_mix_gate` + retile copy removal) WILL collide with the ~9.2–9.8 ms TorchDynamo host wall** unless `TorchDynamo Cache Lookup` (`3.86 ms`) and the 30 eager `tt_jit_*` launches are also eliminated.

### 4.4 Historical Note on Superseded `c64_decode` (v1) Capture
The prior capture at `sglang_iter6_merged/c64_decode` (analyzed in `qwen4_v5p_sglang_iter6_report.md`) triggered `/start_profile` during the initial ~2.4 s `c=64` prefill wave and recorded 12 2K `EXTEND` steps (`split4_fwd`, steady `74.018 ms`, HC `11.381 ms`) plus a `363.45 ms` `s00` stall (`rank2` `process_input_requests = 414.48 ms`). Waiting until `num_running_reqs == 64` and `num_queue_reqs == 0` (+0.5s settle) in `c64_decode_v2` completely resolved that anomaly.

---

## 5. Question 3 Deep Dive — `c=1` Decode (`c1_decode`): TPU Active Drops to 5.37 ms While Host CPU Wall Still Locks TPOT

### 5.1 Measured TPU Active Ops (`split6_fwd`, 11 Decode Steps): `−0.463 ms` (−7.9%)

All per-step numbers below strictly filter to the 11 `qwen4_exp_L2422_split6_fwd(3686199574703946955)` decode steps (`s01..s11`), separating out the 1 initial 1K extend step (`s00`: `split2_fwd`, `40.465 ms`). Active ops per step are rock-solid across all 4 ranks (`5.367–5.372 ms`, `4,670` HLO ops/step vs `5,920` in Iter 5). **Zero SparseCore events occurred during `s01..s11`** (all `28,063` SC events occurred strictly inside `s00` `split2_fwd`), confirming Iter 5's `ragged_gather_v2 <= 64` bypass remains 100% active.

| Subsystem (`c1_decode`, 1 tok, per-TC ms) | Iter 5 (ms) | Iter 6 (ms) | Delta (ms) | Iter 6 % Active | Iter 6 % Steady Step (10.39 ms) | Key Change |
|---|---:|---:|---:|---:|---:|---|
| **Hyper-Connections (Total)** | **1.382** | **1.018** | **−0.365** | **19.0%** | **9.8%** | **1.36× faster (−26.4%)!** Still #1 TPU device subsystem (see §5.2 for `nc=1` 2-stage finding!) |
| &nbsp;&nbsp;↳ Pallas `_mix_gate` Stage 1 (`:713`, 80 calls) | 0.000 | **0.310** | +0.310 | 5.8% | 3.0% | `3.88 us/call` (`f32[1,8,256]` output — `nc=1`!) |
| &nbsp;&nbsp;↳ Pallas `_mix_gate` Stage 2 (`:778`, 80 calls) | 0.000 | **0.385** | +0.385 | 7.2% | 3.7% | `4.81 us/call` |
| &nbsp;&nbsp;↳ Downstream `reduce` squeeze (`:778`, 80 calls) | 0.000 | **0.132** | +0.132 | 2.5% | 1.3% | **Surprise overhead:** `1.65 us/call` `bf16[1,2048] -> bf16[2048]` reduce after Stage 2! |
| &nbsp;&nbsp;↳ Pallas `_combine` (`:988`, 80 calls) | 0.000 | **0.180** | +0.180 | 3.4% | 1.7% | `2.25 us/call` |
| &nbsp;&nbsp;↳ Residual `hyperconnection.py` + `b=1` HC matvec + retiles | 1.382 | **0.011** | −1.372 | 0.2% | 0.1% | **−99.2% eliminated** (`0.0088` Python + `0.0002` VPU matvec + `0.0018` retiles) |
| **MoE: `gmm_v2` (80 calls, `m=8`)** | 0.883 | **0.844** | −0.039 | **15.7%** | **8.1%** | Gate/up `0.447 ms` (`11.17 us/call`), down `0.397 ms` (`9.92 us/call`) |
| **TP All-Reduce (`twoshot_all_reduce_tp4`)** | 0.708 | **0.586** | −0.122 | **10.9%** | **5.6%** | `0.580 ms` kernel (`7.25 us/call` × 80) + `0.006 ms` XLA AR (`−0.13 ms` glue eliminated) |
| Dense Projections (`unquant.py` + 232 `b=1` VPU matvecs) | 0.455 | **0.559** | +0.104 | **10.4%** | **5.4%** | `0.071 ms` `unquant.py` + `0.488 ms` 232 `b=1` Dense VPU matvec fusions (e.g. `convert_reduce_fusion`) |
| MoE: router/topk/sort/overhead | 0.522 | **0.531** | +0.009 | 9.9% | 5.1% | Unchanged |
| Hook: `fp4_kv_exact.py` | 0.386 | **0.366** | −0.019 | 6.8% | 3.5% | Unchanged |
| Model Glue + Unattributed Misc | 0.429 | **0.360** | −0.069 | 6.7% | 3.5% | `0.208 ms` small fusions + `0.086 ms` async copy + `0.067 ms` glue |
| GDN (Kernel + Gated Norm/Misc) | 0.373 | **0.313** | −0.060 | 5.8% | 3.0% | `fused_conv1d_gdn_batched_b1_c1` `0.078 ms` (`2.58 us/call`) + `0.235 ms` norm/misc |
| **Layer-2 PLE (Total)** | 0.170 | **0.247** | **+0.077** | 4.6% | 2.4% | **`copy.486` (`bf16[1,1761,8192,9]` 259.6 MB) grew `0.140 → 0.224 ms` (`+0.084 ms`)** + `0.023 ms` compute |
| RoPE + 134 MB Table Copy | 0.244 | **0.245** | +0.000 | 4.6% | 2.4% | `copy.154` (`bf16[1048576,64]`) `0.177 ms` + `mrope.py` `0.068 ms` |
| MoE: `dense_gather_reduce` (combine) | 0.154 | **0.152** | −0.002 | 2.8% | 1.5% | Unchanged |
| Attention (`pallas_tpu_rpa_v3`) | 0.063 | **0.063** | −0.001 | 1.2% | 0.6% | `RPAd` `0.048 ms` (`4.76 us/call`), `RPAm` guard `0.006 ms`, sched `0.009 ms` |
| MoE: `ragged_gather_v2` TC bypass | 0.023 | **0.047** | +0.023 | 0.9% | 0.4% | **0 SparseCore events** (40× TC `broadcast` at `ragged_gather_v2.py:228`) |
| RMSNorm (`layernorm.py`) | 0.040 | **0.041** | +0.000 | 0.8% | 0.4% | Unchanged |
| **Total Active TPU Ops (100.0% accounted)** | **5.833** | **5.370** | **−0.463** | **100.0%** | **51.7%** | **−7.9% active TPU compute** |
| Main Forward Module (`split6_fwd`, steady `s03..s10`) | 7.413 *(r3: 6.13)* | **5.803** *(r2: 5.703, r1: 6.043)* | −1.610 *(r0 skew fell)* | — | 55.9% | Includes `0.16–0.50 ms` `pre_first_op_ms` cross-rank skew |
| Post-Forward `tt_jit_*` Modules (30 eager mods) | 0.300 | **0.300** | 0.000 | — | 2.9% | 30 separate PJRT launches (`mm` `0.111 ms`, `all_gather`, `argmax`, KV metadata) |
| **Exposed Inter-Step TPU Idle Gap (steady `s03..s10`)** | 3.384 *(r3: 4.8–5.1)* | **4.225** *(r1: 3.99, r2: 4.32, r3: 4.23)* | **+0.841** *(rank0)* | — | **40.7%** *(43.2% w/ skew)* | **Host CPU critical path completely exposed on ALL 4 ranks!** |
| **Step-to-Step Total (Traced Steady `s03..s10`)** | **11.069** *(10.47–11.58)* | **10.389** *(10.02–10.77)* | **−0.680** *(traced jitter)* | — | **100.0%** | **Still host-bound ~10.4 ms traced (~9.2 ms unprofiled TPOT)** |

### 5.2 Key Kernel Finding Inside `c=1` Decode Hyper-Connections (`nc=1` Redundant 2-Stage Split + `reduce` Squeeze)
HLO inspection of `c1_decode/rank0_hlo_short_split6.txt` reveals two concrete optimization opportunities in `hc_gated_residual.py` decode mode:
1. **Redundant 2-stage HBM split when `nc=1`:** `_mix_gate.238` (Stage 1, `:713`) outputs `f32[1,8,256]` and `f32[1,8,4]` — leading dimension **`nc = 1`**, because v5p runs in **2-core SPMD** (1 TensorCore per XLA device, so `pltpu.get_tpu_info().num_cores == 1`). Yet the decode dispatcher unconditionally splits Stage 1 (`0.310 ms`) → HBM (`x_norm`, `down_partial`, `inj_partial`) → Stage 2 (`0.385 ms`), paying two Pallas launch overheads and an HBM round-trip even though there is no second Megacore core to reduce across! Collapsing Stage 1 + Stage 2 into a single kernel when `nc == 1` (Inferred) should save ~0.3–0.4 ms/step in `c=1` decode (and likely at `c=64` decode too!).
2. **80× downstream `reduce` squeeze (`0.132 ms/step`):** XLA emitted 80 instances of `reduce.* = bf16[2048]{0:T(1024)(128)(2,1)} reduce(get-tuple-element, constant), dimensions={0}` tagged `hc_gated_residual.py:778` (`1.65 us/call`) right after `_mix_gate` Stage 2 to convert `bf16[1,2048]{1,0:T(2,128)(2,1)}` to 1D `bf16[2048]{0:T(1024)(128)(2,1)}` for downstream `b=1` VPU matvec fusions and `ragged_gather_v2` broadcast.

### 5.3 Root-Cause Proof: Exact Host CPU Timeline (`cpu:0`) on Steady `c=1` Decode (`s05 → s06`)
On `rank2` (`s05` starts at `t = 0.000 ms`, TPU finishes all work at `t = +5.994 ms`, next step `s06` starts at `t = +10.270 ms`):
- `t = +1.129 .. +1.338 ms` (**`0.209 ms`**): `scheduler.process_batch_result` (steady avg `0.21–0.34 ms` across ranks)
- `t = +1.536 .. +1.919 ms` (**`0.383 ms`**): `scheduler.recv_requests` (`gloo:broadcast` `0.088 ms`; steady avg `0.47–0.93 ms` across ranks)
- `t = +1.982 .. +2.491 ms` (**`0.508 ms`**): `scheduler.get_next_batch_to_run` (steady avg `0.47–0.49 ms`)
- `t = +2.513 .. +11.339 ms` (**`8.826 ms`**): `scheduler.run_batch` for `s06` (steady avg `8.39–8.85 ms`):
  - `t = +2.513 .. +3.183 ms` (**`0.670 ms`**): batch wrapper prep
  - `t = +3.183 .. +5.333 ms` (**`2.150 ms`**): `step[DECODE bs=1]` metadata/H2D prep (`42 × aten::_to_copy` = `1.64–1.82 ms/step`)
  - **`t = +5.333 .. +8.799 ms` (`3.466 ms`):** `TorchDynamo Cache Lookup` (steady avg **`3.40–3.71 ms/step`** across all 4 ranks!)
  - **`t = +8.808 .. +10.234 ms` (`1.426 ms`):** `Torch-Compiled Region: 0/6` (steady avg **`1.26–1.41 ms/step`**, plus queuing 31 PJRT launches = `2.26–2.78 ms/step` `ExecutionTask::Run` across async dispatch thread!)
- **TPU sits 100% idle for `4.276 ms` (`+5.994 → +10.270 ms`)** — **`4.225 ms` (rank0) / `3.990 ms` (rank1) / `4.316 ms` (rank2) / `4.231 ms` (rank3)** steady across `s03..s10`! Every microsecond shaved off TPU compute in `c=1` decode simply widens this exposed host idle gap until `TorchDynamo Cache Lookup` and eager post-forward launches are removed.

---

## 6. Top Hot Ops — Provenance, Fusion Context & Verbatim Custom-Call Shapes

Every custom call carries verbatim operand and output shapes with `{layout}` suffixes extracted directly from `rank0_hlo_short*.txt` / DuckDB `Events`. `source_file` is omitted because `/sgl-workspace/sglang/...` paths reside inside the serving container image and no running server job was provided for `introspect_kernel.py`.

### 6.1 `sglang_iter6_c64_extend` (`split4_fwd`, 12 2K Extend Steps; corroborated by superseded `c64_decode` v1)

| Trace Name | HLO Op | Source (Dispatcher / Line) | Per-Call (us) | Family ms/step (Calls) | Fusion / Fused With | Verbatim Call Shapes (Operands → Outputs) |
|---|---|---|---:|---:|---|---|
| `gmm_v2-g_256-m_16384-k_2048-act_silu-n_128-...48.lhs_ref` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 239.29 | 8.001 (40) | `null` / `[]` | `s32[256]{0:T(256)S(1)}`, `s32[1]{0:T(128)}`, `bf16[16384,2048]{1,0:T(8,128)(2,1)}`, `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}` → `bf16[16384,128]{1,0:T(8,128)(2,1)}` |
| `_mix_gate.148` *(Iter 6 Pallas HC mix)* | `custom-call` | `.../sglang_tpu/kernels/hc_gated_residual.py:615` | 108.75 *(mean 99.97)* | **7.998 (80)** | `null` / `[]` | `bf16[2048,8192]{1,0:T(8,128)(2,1)}`, `f32[1,8192]{1,0:T(1,128)S(1)}`, `bf16[260,8192]{1,0:T(8,128)(2,1)}`, `bf16[8192,256]{1,0:T(8,128)(2,1)}` → `bf16[2048,2048]{1,0:T(8,128)(2,1)}`, `bf16[2048,4]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_256-m_16384-k_128-act_None-n_2048-...40` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 253.13 | 5.870 (40) | `null` / `[]` | `s32[256]{0:T(256)S(1)}`, `s32[1]{0:T(128)}`, `bf16[16384,128]{1,0:T(8,128)(2,1)S(1)}`, `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}` → `bf16[16384,2048]{1,0:T(8,128)(2,1)}` |
| `distributed_all_reduce.429.bo_vmem_ref` | `all-reduce` | `.../srt/distributed/parallel_state.py:1154` *(replaces `distributed_c10d.py:3245`)* | 122.20 | 8.632 (80) | `null` / `[]` | `bf16[2048,2048]{1,0:T(8,128)(2,1)}` → `bf16[2048,2048]{1,0:T(8,128)(2,1)}` |
| `gather_offload_async_done.37` (MoE combine SC) | `call-done` | `.../sparse_core/dense_gather_reduce.py:245` | 142.07 | 5.29 (40) | `null` / `[]` | `((bf16[16384,2048]{1,0:T(8,128)(2,1)}, s32[16384]{0:T(1024)}), bf16[16384,2048]{1,0:T(8,128)(2,1)})` → `bf16[16384,2048]{1,0:T(8,128)(2,1)}` |
| `fusion.11` (MoE combine reduce) | `fusion` | `.../sparse_core/dense_gather_reduce.py:261` | 57.88 | 2.32 (40) | `fusion.11` / `[broadcast, bitcast, convert, multiply, select, reduce]` | — |
| `sc_ragged_gather_v2.call-done.37.lhs_ref` | `call-done` | `.../sparse_core/ragged_gather_v2.py:267` | 128.85 | 4.861 (40) | `null` / `[]` | `((s32[1]{0:T(128)}, s32[1]{0:T(128)}, bf16[2048,2048]{1,0:T(8,128)(2,1)}, s32[16384]{0:T(1024)}), bf16[16384,2048]{1,0:T(8,128)(2,1)})` → `bf16[16384,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c64.49` | `custom-call` | `.../attention/pallas/gdn/wrapper.py:817` | 120.98 | 3.628 (30) | `null` / `[]` | 10 operands incl. `f32[2048,1,2048]{2,1,0:T(1,128)}`, `f32[1761,3,1,2048]{3,2,1,0:T(1,128)}`, `f32[1761,8,128,128]{3,2,1,0:T(8,128)}` → `bf16[2048,8,128]{2,1,0:T(8,128)(2,1)}`, states |
| `_combine.94.x_vmem_ref` *(Iter 6 Pallas HC combine)* | `custom-call` | `.../sglang_tpu/kernels/hc_gated_residual.py:959` | 35.62 *(mean 34.17)* | **2.733 (80)** | `null` / `[]` | `bf16[2048,8192]{1,0:T(8,128)(2,1)}`, `bf16[2048,2048]{1,0:T(8,128)(2,1)}`, `bf16[2048,4]{1,0:T(8,128)(2,1)S(1)}` → `bf16[2048,8192]{1,0:T(8,128)(2,1)}` |
| `gather_offload_async_done.2` (PLE embed 5.12 GB) | `call-done` | `.../srt/layers/quantization/unquant.py:919` | 788.68 | 0.789 (1) | `null` / `[]` | `((bf16[40000896,128]{1,0:T(8,128)(2,1)}, s32[32768]{0:T(1024)}), bf16[32768,128]{1,0:T(8,128)(2,1)})` → `bf16[32768,128]{1,0:T(8,128)(2,1)}` |
| `copy.102316` & `copy.101916` (PLE pool 259.6 MB) | `copy` | `empty in trace` | 354.54 / 300.85 | 0.655 (2) | `null` / `[]` | `bf16[1,1761,8192,9]{2,1,3,0:T(8,128)(2,1)}` ↔ `{2,3,1,0:T(8,128)(2,1)}` |
| `RPAm-p_64-bq_256_128-bkv_1024_512.12` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 52.63 | 0.524 (10) | `null` / `[]` | 13 ops incl. `bf16[1,2048,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[49185,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` → `bf16[1,2048,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, KV cache |
| `scatter_fusion.4` (PLE `u32[262144]`) | `fusion` | `empty in trace` | 276.92 | 0.277 (1) | `scatter_fusion.4` / `[reshape, transpose]` | — |
| `copy.101480` (mRoPE 134.2 MB) | `copy` | `empty in trace` | 177.47 | 0.177 (1) | `null` / `[]` | `bf16[1048576,64]{0,1:T(8,128)(2,1)}` → `bf16[1048576,64]{1,0:T(8,128)(2,1)}` |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.12` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 1.00 | 0.010 (10) | `null` / `[]` | 13 ops (empty decode guard) → `bf16[1,2048,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, KV cache |

### 6.2 `sglang_iter6_c64_decode_v2` (`split18_fwd`, 12 Pure `c=64` Decode Steps)

| Trace Name | HLO Op | Source (Dispatcher / Line) | Per-Call (us) | Family ms/step (Calls) | Fusion / Fused With | Verbatim Call Shapes (Operands → Outputs) |
|---|---|---|---:|---:|---|---|
| `gmm_v2-g_256-m_512-k_2048-act_silu-n_128-...69.lhs_ref` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 61.64 *(max 79.97)* | **2.466 (40)** | `null` / `[]` | `s32[256]{0:T(256)S(1)}`, `s32[1]{0:T(128)}`, `bf16[512,2048]{1,0:T(8,128)(2,1)}`, `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}` → `bf16[512,128]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_256-m_512-k_128-act_None-n_2048-...69` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 42.62 | **1.705 (40)** | `null` / `[]` | `s32[256]{0:T(256)S(1)}`, `s32[1]{0:T(128)}`, `bf16[512,128]{1,0:T(8,128)(2,1)}`, `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}` → `bf16[512,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b8_c1.44` | `custom-call` | `.../attention/pallas/gdn/wrapper.py:817` | 33.64 | **1.009 (30)** | `null` / `[]` | 10 ops incl. `s32[641]{0:T(1024)S(1)}`, `bf16[64,1,2048]{2,1,0:T(2,128)(2,1)}`, `f32[1761,3,1,2048]{3,2,1,0:T(1,128)}`, `f32[1761,8,128,128]{3,2,1,0:T(8,128)}` → `bf16[64,8,128]{2,1,0:T(8,128)(2,1)}`, states |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.13` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 91.31 | **0.913 (10)** | `null` / `[]` | 13 ops incl. `bf16[1,64,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[64,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[49185,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` → `bf16[1,64,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, KV cache |
| `twoshot_all_reduce_tp4.158.bo_vmem_ref` | `custom-call` | `.../sglang_tpu/kernels/twoshot_all_reduce.py:106` | 10.17 | **0.813 (80)** | `null` / `[]` | `bf16[64,2048]{1,0:T(8,128)(2,1)}` → `bf16[64,2048]{1,0:T(8,128)(2,1)}` |
| `fusion.2590` (Dense projections) | `fusion` | `.../srt/layers/quantization/unquant.py:1036` | 2.48 | 0.576 (232) | `fused_computation.5347` / `[fusion, convolution]` | — |
| `_mix_gate.254` *(Iter 6 HC dec Stage 1, `nc=1`)* | `custom-call` | `.../sglang_tpu/kernels/hc_gated_residual.py:713` | 5.31 | **0.425 (80)** | `null` / `[]` | `bf16[64,8192]{1,0:T(8,128)(2,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `bf16[260,8192]{1,0:T(8,128)(2,1)}` → `bf16[64,8192]{1,0:T(8,128)(2,1)}`, `f32[1,64,256]{2,1,0:T(8,128)}`, `f32[1,64,4]{2,1,0:T(8,128)}` |
| `_mix_gate.211` *(Iter 6 HC dec Stage 2, `nc=1`)* | `custom-call` | `.../sglang_tpu/kernels/hc_gated_residual.py:778` | 5.07 | **0.405 (80)** | `null` / `[]` | `f32[1,64,256]{2,1,0:T(8,128)}`, `f32[1,64,4]{2,1,0:T(8,128)}`, `bf16[64,8192]{1,0:T(8,128)(2,1)}`, `bf16[8192,256]{1,0:T(8,128)(2,1)}` → `bf16[64,2048]{1,0:T(8,128)(2,1)}`, `bf16[64,4]{1,0:T(8,128)(2,1)}` |
| `sc_ragged_gather_v2.call-done.38.lhs_ref` | `async-done` | `.../sparse_core/ragged_gather_v2.py:267` | 8.74 | **0.350 (40)** | `null` / `[]` | `((s32[1]{0:T(128)}, s32[1]{0:T(128)}, bf16[64,2048]{1,0:T(8,128)(2,1)}, s32[512]{0:T(512)}), bf16[512,2048]{1,0:T(8,128)(2,1)})` → `bf16[512,2048]{1,0:T(8,128)(2,1)}` |
| `gather_fusion.41` (MoE combine gather) | `fusion` | `.../sparse_core/dense_gather_reduce.py:245` | 2.88 | 0.346 (120) | `fused_computation.41` / `[custom-call, slice, reshape, transpose, gather]` | — |
| `copy.17725` & `copy.17442` (PLE pool 259.6 MB) | `copy` | `empty in trace` | 309.62 / 295.95 | **0.606 (2)** | `null` / `[]` | `bf16[1,1761,8192,9]{2,1,3,0:T(8,128)(2,1)}` ↔ `{2,3,1,0:T(8,128)(2,1)}` |
| `_combine.150.x_vmem_ref` *(Iter 6 HC combine)* | `custom-call` | `.../sglang_tpu/kernels/hc_gated_residual.py:988` | 2.84 | **0.227 (80)** | `null` / `[]` | `bf16[64,8192]{1,0:T(8,128)(2,1)}`, `bf16[64,2048]{1,0:T(8,128)(2,1)}`, `bf16[64,4]{1,0:T(8,128)(2,1)}` → `bf16[64,8192]{1,0:T(8,128)(2,1)}` |
| `copy.16989` (mRoPE 134.2 MB) | `copy` | `empty in trace` | 177.06 | 0.177 (1) | `null` / `[]` | `bf16[1048576,64]{0,1:T(8,128)(2,1)}` → `bf16[1048576,64]{1,0:T(8,128)(2,1)}` |
| `sort.2373` (MoE expert sort) | `sort` | `.../sglang_tpu/moe/pallas/fused_moe_op.py:1335` | 4.15 | 0.166 (40) | `null` / `[]` | — |
| `fusion.83` (MoE combine reduce) | `fusion` | `.../sparse_core/dense_gather_reduce.py:261` | 3.62 | 0.145 (40) | `fused_computation.182` / `[broadcast, bitcast, convert, multiply, select, reduce]` | — |
| `RPAm-p_64-bq_32_32-bkv_1024_512.14` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 1.09 | 0.011 (10) | `null` / `[]` | 13 ops (empty mixed-phase guard) → `bf16[1,64,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, KV cache |

### 6.3 `sglang_iter6_c1_decode` (`split6_fwd`, 11 `c=1` Decode Steps)

| Trace Name | HLO Op | Source (Dispatcher / Line) | Per-Call (us) | Family ms/step (Calls) | Fusion / Fused With | Verbatim Call Shapes (Operands → Outputs) |
|---|---|---|---:|---:|---|---|
| `twoshot_all_reduce_tp4.96.bo_vmem_ref` | `custom-call` | `.../sglang_tpu/kernels/twoshot_all_reduce.py:106` | 12.89 *(mean 7.25)* | 0.580 (80) | `null` / `[]` | `bf16[1,2048]{1,0:T(2,128)(2,1)}` → `bf16[1,2048]{1,0:T(2,128)(2,1)}` |
| `gmm_v2-g_256-m_8-k_2048-act_silu-n_128-...47.lhs_ref` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 11.26 | 0.447 (40) | `null` / `[]` | `s32[256]{0:T(256)S(1)}`, `s32[1]{0:T(128)}`, `bf16[8,2048]{1,0:T(8,128)(2,1)}`, `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}` → `bf16[8,128]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_256-m_8-k_128-act_None-n_2048-...47` | `custom-call` | `.../sglang_tpu/moe/pallas/gmm_v2.py:2497` | 10.05 | 0.397 (40) | `null` / `[]` | `s32[256]{0:T(256)S(1)}`, `s32[1]{0:T(128)}`, `bf16[8,128]{1,0:T(8,128)(2,1)}`, `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}` → `bf16[8,2048]{1,0:T(8,128)(2,1)}` |
| `_mix_gate.211` *(Iter 6 HC dec Stage 2)* | `custom-call` | `.../sglang_tpu/kernels/hc_gated_residual.py:778` | 11.01 *(mean 4.81)* | **0.385 (80)** | `null` / `[]` | `f32[1,8,256]{2,1,0:T(8,128)}`, `f32[1,8,4]{2,1,0:T(8,128)}`, `bf16[1,8192]{1,0:T(2,128)(2,1)}`, `bf16[8192,256]{1,0:T(8,128)(2,1)}` → `bf16[1,2048]{1,0:T(2,128)(2,1)}`, `bf16[1,4]{1,0:T(2,128)(2,1)}` |
| `_mix_gate.238` *(Iter 6 HC dec Stage 1)* | `custom-call` | `.../sglang_tpu/kernels/hc_gated_residual.py:713` | 4.75 *(mean 3.88)* | **0.310 (80)** | `null` / `[]` | `bf16[1,8192]{1,0:T(2,128)(2,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `bf16[260,8192]{1,0:T(8,128)(2,1)}` → `bf16[1,8192]{1,0:T(2,128)(2,1)}`, `f32[1,8,256]{2,1,0:T(8,128)}`, `f32[1,8,4]{2,1,0:T(8,128)}` |
| `copy.486` (PLE pool 259.6 MB) | `copy` | `empty in trace` | 223.78 | 0.224 (1) | `null` / `[]` | `bf16[1,1761,8192,9]{2,1,3,0:T(8,128)(2,1)}` → `bf16[1,1761,8192,9]{2,1,3,0:T(8,128)(2,1)}` |
| `_combine.96.x_vmem_ref` *(Iter 6 HC combine)* | `custom-call` | `.../sglang_tpu/kernels/hc_gated_residual.py:988` | 5.44 *(mean 2.25)* | **0.180 (80)** | `null` / `[]` | `bf16[1,8192]{1,0:T(2,128)(2,1)S(1)}`, `bf16[1,2048]{1,0:T(2,128)(2,1)}`, `bf16[1,4]{1,0:T(2,128)(2,1)S(1)}` → `bf16[1,8192]{1,0:T(2,128)(2,1)}` |
| `copy.154` (mRoPE 134.2 MB) | `copy` | `empty in trace` | 176.94 | 0.177 (1) | `null` / `[]` | `bf16[1048576,64]{0,1:T(8,128)(2,1)}` → `bf16[1048576,64]{1,0:T(8,128)(2,1)}` |
| `reduce.2339` (HC squeeze) | `reduce` | `.../sglang_tpu/kernels/hc_gated_residual.py:778` | 1.65 | 0.132 (80) | `null` / `[]` | `bf16[1,2048]` → `bf16[2048]{0:T(1024)(128)(2,1)}` |
| `convert_reduce_fusion` (Dense matvec) | `fusion` | `empty in trace` | 19.77 | 0.488 (232) | `convert_reduce_fusion` / `[broadcast, convert, multiply, reduce-precision, reduce]` | — |
| `fused_conv1d_gdn_batched_b1_c1.52` | `custom-call` | `.../attention/pallas/gdn/wrapper.py:817` | 2.67 | 0.078 (30) | `null` / `[]` | 10 ops incl. `f32[1761,3,1,2048]{3,2,1,0:T(1,128)}`, `f32[1761,8,128,128]{3,2,1,0:T(8,128)}` → `bf16[1,8,128]{2,1,0:T(8,128)(2,1)}`, states |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.10` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 4.81 | 0.048 (10) | `null` / `[]` | 13 ops incl. `bf16[1,1,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[49185,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` → `bf16[1,1,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, KV cache |
| `broadcast.6317.lhs_ref` (`ragged_gather_v2` bypass) | `broadcast` | `.../sparse_core/ragged_gather_v2.py:228` | 1.24 | 0.047 (40) | `null` / `[]` | `bf16[2048]{0:T(1024)(128)(2,1)}` → `bf16[8,2048]{1,0:T(8,128)(2,1)}` (0 SC events!) |
| `RPAm-p_64-bq_1_1-bkv_1024_512.18` | `custom-call` | `.../pallas/ragged_paged_attention_v3.py:2460` | 0.68 | 0.006 (10) | `null` / `[]` | 13 ops (empty mixed-phase guard) |

---

## 7. Question 4 — Ranked Remaining Bottlenecks & Optimization Levers (Per Phase, Biggest First)

### 7.1 `c=64` Decode (`sglang_iter6_c64_decode_v2` — Primary Throughput & Decode TPOT; 13.938 ms steady / 12.967 ms active)

| Rank | Kind | Share of Step | Measured Cost | Summary | Recommended Next Step (Inferred) |
|---:|---|---:|---:|---|---|
| **1** | `kernel-block` | **29.9%** *(32.2% act)* | **4.171 ms** | **`gmm_v2` MoE grouped GEMMs** (`2.466 ms` gate/up + `1.705 ms` down; 80 calls) — **new #1 `c=64` decode bottleneck** under steady-state expert diversity (HBM-bound on BF16 expert weights, still below `5.51 ms` uniform-routing floor). | Evaluate **W8A16 / W8A8 FP8 MoE weight quantization** (halves BF16 expert weight reads per layer) or EP=4 expert sharding. |
| **2** | `kernel-block` | **13.0%** *(14.0% act)* | **1.816 ms** | **MoE non-GEMM routing/combine/permute** (`router/topk/sort` `0.920 ms` + `dense_gather_reduce` `0.534 ms` + `sc_ragged_gather_v2` `0.362 ms`, with `call-done` exposed `8.74 us/call`). Combined with Rank 1, **MoE is now 42.9% (`5.99 ms`) of `c=64` decode**. | Apply FastMoE routing patch (`sort`/`topk` `0.920 ms`) and fuse `sc_ragged_gather_v2` permute + `dense_gather_reduce` combine into `gmm_v2` (`sol_analyzer` #1 & #2 E2E gaps). |
| **3** | `kernel-block` | **9.9%** *(10.7% act)* | **1.385 ms** | **GDN recurrent linear attention** (`30× fused_conv1d_gdn_batched_b8_c1` `1.009 ms` @ `33.64 us/call` + `0.375 ms` gated RMSNorm/wrapper). | Fuse `layernorm_gated.py` (`0.161 ms`) and wrapper copies/slices (`0.13 ms`) into `fused_conv1d_gdn_batched_b8_c1`. |
| **4** | `kernel-block` | **7.9%** *(8.5% act)* | **1.100 ms** | **Post-Iter-6 Hyper-Connections** (down **2.81× / −64.4%** from `3.089 ms`! Now `_mix_gate` Stage 1 `0.425 ms` + Stage 2 `0.405 ms` + `_combine` `0.227 ms` + 81st residual `0.031 ms` + 4 copies `0.013 ms`). Still launches a redundant `nc=1` 2-stage HBM split (`80 MiB/step` `x_norm` round-trip). | Collapse `_mix_gate` Stage 1 + Stage 2 into a **single fused Pallas kernel when `nc == 1`** (`T <= 64`), recovering `~0.35–0.43 ms/step` with zero quality impact. |
| **5** | `kernel-block` | **6.8%** *(7.3% act)* | **0.949 ms** | **Full Attention (`pallas_tpu_rpa_v3`)** (`10× RPAd-p_64-bq_1_1-bkv_2112_2112` `0.913 ms` @ `91.31 us/call` + `0.025 ms` sched + `0.011 ms` `RPAm`; `sol_analyzer` #1 decode-only gap at `0.620 ms` / `2.88%` E2E). | Enable **FP8 KV cache** (`kv_cache_dtype=fp8`, halves KV-cache HBM reads) or tune `RPAd` `bkv` tiling for 1K–2K decode contexts. |
| **6** | `exposed-collective` | **6.0%** *(6.4% act)* | **0.830 ms** | **80 TP=4 all-reduce collectives** (`80× twoshot_all_reduce_tp4` `0.813 ms` @ `10.17 us/call` + `0.017 ms` XLA AR). | Near TP=4 ICI latency floor (`~10 us/call`); only materially reducible via lower TP under FP8 weights. |
| **7** | `sharding-overhead` | **5.6%** *(6.0% act)* | **0.783 ms** | **Large unattributed layout-retile HBM copies** (`copy.17725` + `copy.17442` = **`0.606 ms`** for 259.6 MB `ple_state_pool` round-trip retile, `+0.232 ms` from `--mem-fraction-static 0.65`; plus `copy.16989` = **`0.177 ms`** for 134.2 MB mRoPE transpose). | Align `ple_state_pool` layout (`{2,3,1,0}` vs `{2,1,3,0}`) and pre-transpose `mRoPE` table at server startup — **recovers `0.783 ms/step` across all phases with zero algorithmic change!** |
| **8** | `other` | **5.5%** | **0.768 ms** | **30 eager post-forward `tt_jit_*` modules** (`all_gather` `0.290`, `to_copy` `0.119`, `mm` `0.110`, `argmax` `0.087 ms`, + 26 small ops). | Fuse LM head, TP logits all-gather, argmax sampler, and next-step embedding/KV update into 1 compiled step tail. |
| **9** | `kernel-block` | **4.4%** *(4.7% act)* | **0.612 ms** | **Dense linear projections** (`232` fusions at `unquant.py:1036` = `0.576 ms` + `0.037 ms` misc). | Evaluate FP8 weight quantization for dense QKV/O/GDN/shared-expert projections. |
| **10** | `kernel-block` | **3.1%** *(3.3% act)* | **0.434 ms** | **Hook `fp4_kv_exact.py`** (`380` ops/step, unchanged from Iter 5 `0.436 ms`). | Disable `fp4_kv_exact` hook when serving BF16 KV cache or fuse into attention prologue. |
| **11** | `host-critical-path` | **0.5% exposed** *(2.20 ms traced / ~4.4 ms unprofiled margin)* | **0.072 ms gap** *(~11.0–11.5 ms traced / ~9.2–9.8 ms unprofiled CPU)* | **Approaching Host TorchDynamo CPU Wall** (`TorchDynamo Cache Lookup` `3.86 ms` + `Torch-Compiled Region` `1.34 ms` + `aten::_to_copy` `0.90 ms` + `get_next_batch_to_run` `1.02 ms`). Not exposed today (`99.48%` steady duty cycle), but caps further TPU decode wins below ~9.5 ms! | Eliminate per-step `TorchDynamo` guard lookup (`3.86 ms`) and fuse 30 eager post-forward launches alongside/before FP8 MoE so `c=64` decode gains are not clipped. |

### 7.2 2K Extend (`sglang_iter6_c64_extend` — TTFT & Prefill Throughput; 74.503 ms avg / 74.614 ms steady)

| Rank | Kind | Share of Step | Measured Cost | Summary | Recommended Next Step (Inferred) |
|---:|---|---:|---:|---|---|
| **1** | `kernel-block` | **21.1%** *(22.3% act)* | **15.685 ms** | **MoE non-GEMM combine + permute + routing** (`dense_gather_reduce` `7.862 ms` + 100%-exposed `sc_ragged_gather_v2` `4.861 ms` + `router/topk/sort` `2.962 ms`) — **new #1 extend bottleneck!** | Fuse MoE permute/combine into `gmm_v2` (FastMoE) or overlap SparseCore `sc_ragged_gather_v2` & `dense_gather_reduce` with dense/HC compute. |
| **2** | `kernel-block` | **18.6%** *(19.7% act)* | **13.872 ms** | **`gmm_v2` MoE grouped GEMMs** (`8.001 ms` gate/up + `5.870 ms` down; 80 calls). Combined with Rank 1, **MoE is now 39.7% (`29.56 ms`) of 2K extend**. | Evaluate W8A8/W8A16 FP8 weight quantization (halves BF16 expert weight reads) or EP=4 sharding. |
| **3** | `kernel-block` | **15.3%** *(16.2% act)* | **11.380 ms** | **Post-Iter-6 Hyper-Connections** (`_mix_gate` `7.998 ms` + `_combine` `2.733 ms` + 81st residual `0.381 ms` + 5 remaining copies `0.269 ms` — down `3.69×` from `42.05 ms`!). | Optionally fuse the 81st exit HC reduction + 4 Layer-2 PLE attn-boundary copies (`−0.65 ms`) or fuse `_combine` into post-AR epilogue. |
| **4** | `exposed-collective` | **11.6%** *(12.3% act)* | **8.632 ms** | **80 exposed XLA `distributed_all_reduce` TP=4 collectives** (`107.9 us/call`). | Overlap TP all-reduce with shared-expert / HC compute or evaluate custom async / twoshot all-reduce for 2K prefill. |
| **5** | `kernel-block` | **7.1%** *(7.5% act)* | **5.285 ms** | **GDN prefill** (`fused_conv1d_gdn_per_seq_b1_c64` `3.628 ms` + `1.657 ms` gated norm/wrapper). | Fuse GDN gated RMSNorm into GDN output epilogue and tune prefill tiling. |
| **6** | `kernel-block` | **5.9%** *(6.3% act)* | **4.425 ms** | **Dense projections** (`unquant.py`, including `0.789 ms` 5.12 GB PLE embedding SparseCore gather). | Overlap the `0.789 ms` PLE embedding SparseCore gather with Layer 0–1 compute. |
| **7** | `kernel-block` | **3.9%** *(4.1% act)* | **2.902 ms** | **Residual Layer-2 PLE** (`1.970 ms` packed conv + `0.655 ms` 259.6 MB `ple_state_pool` round-trip retile + `0.277 ms` `u32[262144]` scatter; plus `1.153 ms` n-gram index builder). | Align `ple_state_pool` layout (`{2,3,1,0}` vs `{2,1,3,0}`) to eliminate the `0.655 ms` copy across all phases. |
| **8** | `other` | **3.1%** | **2.289 ms** | **48 eager post-forward `tt_jit_*` modules** (`index_put_` `0.620`, logits AG `0.572`, AR `0.275`, `to_copy` `0.243`, `argmax` `0.143`, `mm` `0.129 ms`). | Fuse LM head, logits AG, sampler, and KV/state updates into one compiled step tail. |

### 7.3 `c=1` Decode (`sglang_iter6_c1_decode` — Interactive TPOT; 10.389 ms steady traced / 5.370 ms active TPU)

| Rank | Kind | Share of Step | Measured Cost | Summary | Recommended Next Step (Inferred) |
|---:|---|---:|---:|---|---|
| **1** | `host-critical-path` | **43.2%** *(4.225 ms gap + 0.262 ms skew on r0; 4.316 + 0.161 on r2)* | **4.49 ms exposed** *(~10.4 ms traced / ~9.2 ms unprofiled CPU loop)* | **Host CPU Python/TorchDynamo dispatch wall** (`TorchDynamo Cache Lookup` `3.47–3.71 ms` + `step[DECODE]` prep `~2.1 ms` + `Torch-Compiled Region` `1.26–1.41 ms` + 31 PJRT launches + scheduler `~1.3–1.8 ms`) completely masks Iter 6's `−0.463 ms` TPU speedup! | Bypass per-step `TorchDynamo` guard checking (direct compiled callable / static AOT dispatch), fuse the 30 eager `tt_jit_*` post-forward launches into 1 compiled tail (31→2 launches), and hoist host `aten::_to_copy` prep off the critical path. |
| **2** | `kernel-block` | **9.8%** *(19.0% act)* | **1.018 ms** | **Post-Iter-6 Hyper-Connections** (`_mix_gate` Stage 1 `0.310 ms` + Stage 2 `0.385 ms` + downstream `reduce` squeeze `0.132 ms` + `_combine` `0.180 ms` + residual `0.011 ms`; down `−26.4%` vs Iter 5). | Collapse `_decode_stage1` + `_decode_stage2` into a **single Pallas kernel when `nc == 1`** (2-core SPMD v5p has `num_cores=1` per device) and eliminate the `0.132 ms` `reduce` squeeze (`−0.4–0.5 ms` recoverable on TPU). |
| **3** | `kernel-block` | **8.1%** *(15.7% act)* | **0.844 ms** | **`gmm_v2` MoE grouped GEMMs (`m=8`)** (`11.17 us` gate/up, `9.92 us` down). | FP8 MoE weights (halves HBM read of 8 active experts/layer). |
| **4** | `kernel-block` | **7.0%** *(13.6% act)* | **0.730 ms** | **MoE non-GEMM routing/combine/permute** (`router/topk/sort` `0.531 ms` + `dense_gather_reduce` `0.152 ms` + TC `ragged_gather_v2` bypass `0.047 ms`). | Fuse MoE routing top-k and weighted combine into `gmm_v2` / FastMoE. |
| **5** | `exposed-collective` | **5.6%** *(10.9% act)* | **0.586 ms** | **80 `twoshot_all_reduce_tp4` collectives** (`7.25 us/call`). | Near TP=4 ICI latency floor; only reducible via smaller TP under FP8. |
| **6** | `kernel-block` | **5.4%** *(10.4% act)* | **0.559 ms** | **Dense projections** (`0.071 ms` `unquant.py` + `0.488 ms` across 232 `b=1` VPU matvec fusions). | FP8 weights or fused QKV/GDN projection kernels. |
| **7** | `sharding-overhead` | **3.9%** *(7.5% act)* | **0.401 ms** | **Unnecessary full-table HBM copies:** `259.6 MB` `ple_state_pool` `copy.486` (`0.224 ms`, `+0.084 ms` vs Iter 5) + `134.2 MB` `mRoPE` transpose `copy.154` (`0.177 ms`). | Pre-transpose `mRoPE` cos/sin table at startup and fix `ple_state_pool` layout/aliasing (`−0.40 ms` in `c=1` decode, `−0.83 ms` in extend, zero kernel work!). |
| **8** | `kernel-block` | **3.5%** *(6.8% act)* | **0.366 ms** | **`fp4_kv_exact.py` hook overhead**. | Bypass/disable `fp4_kv_exact.py` hook when serving BF16 KV cache. |
| **9** | `other` | **2.9%** | **0.300 ms** | **30 eager `tt_jit_*` post-forward modules** (also drives host PJRT launch overhead). | Fuse into single compiled step tail. |

---

## 8. Deterministic Roofline-Gap Attribution (`sol_analyzer --e2e_gaps`: Iter 5 → Iter 6)

Paired Iter 6 `c64_extend/rank0.xplane.pb` + `c64_decode_v2/rank0.xplane.pb` against `qwen4-35b-a3b-config.json` (`v5p=2x2x1`, `TP4xDP1·EP1xETP4`, BF16 weights/acts/KV, `isl=1024`, `osl=256`, `c=64`, `chunk_budget=2048`, `f_mix=0.129` analytical, `--allow_hlo_mismatch`):

### 8.1 E2E Throughput & Ceiling Progression (Iter 5 vs. Iter 6)

| Metric (`sol_analyzer --e2e_gaps`) | SGLang Iter 5 | SGLang Iter 6 | Delta | SOL Floor / Ceiling |
|---|---:|---:|---:|---:|
| Prefill/Mixed Step `T_mix_measured_ms` | 105.22 ms | **74.33 ms** | **−30.89 ms (−29.4%)** | 24.85 ms |
| Decode Step `T_dec_measured_ms` | 13.94 ms | **13.72 ms** | −0.22 ms (−1.6%) | 7.95 ms |
| E2E Weighted Step `T_avg_measured_ms` (`f_mix=0.129`) | 25.72 ms | **21.54 ms** | **−4.18 ms (−16.3%)** | 10.13 ms |
| **Predicted E2E Throughput (`predicted_e2e_tps`)** | 2,478.7 tok/s | **2,959.7 tok/s** | **+481.0 tok/s (+19.4%)** | — |
| **Achieved % of Current-Config SOL (`6,291.0 tok/s`)** | 39.4% | **47.0%** | **+7.6 pp** | 100.0% (`6,291.0 tok/s`) |
| **Achieved % of Target SOL (`11,447.4 tok/s`)** | 21.7% | **25.9%** | **+4.2 pp** | 100.0% (`11,447.4 tok/s`) |
| **Modeled HLO Coverage (`coverage_pct`)** | 56.21% | **63.12%** | **+6.91 pp** | *(unmodeled HC shrank 3.69× / 2.81×)* |

### 8.2 Ranked `e2e_biggest_gaps` & `stopping_signal` (Iter 6)

**`stopping_signal` (verbatim):** `continue_recommended = true`, `top_gap_pct = 6.84%`, `below_2pct_floor = false`, `top_actionable_gap_key = "moe_permute"` (`6.84%` E2E), `top_decode_gap_key = "attn_core"` (`2.88%` E2E), `recommended_route = "code"`, `low_coverage_guard = true` (`coverage_pct = 63.12%`, `unmodeled_upper_bound_pct = 36.88%`), `sol_violation_count = 22`.

| Rank | Modeled Op Key | Prefill Gap (ms) | Decode Gap (ms) | E2E Delta (ms) | E2E % Step | Route | Lever Hint |
|---:|---|---:|---:|---:|---:|---|---|
| **1** | `moe_permute` | 8.955 | 0.366 | **1.474** | **6.84%** | `code` | `fuse_permute_into_gmm_or_fastmoe` |
| **2** | `moe_router_topk` | 2.607 | 0.481 | **0.755** | **3.50%** | `code` | `fastmoe_routing_patch` |
| **3** | `attn_core` | 0.000 | 0.620 | **0.620** | **2.88%** | `kernel` | `pallas_kernel_or_k_eq_v_or_fp8kv` |
| **4** | `gdn_prefill` | 3.418 | 0.000 | **0.441** | **2.05%** | `kernel` | `pallas_kernel` |
| **5** | `moe_down` | 2.562 | 0.000 | **0.331** | **1.53%** | `kernel` | `gmm_v2_tuning_or_ep` |
| **6** | `moe_gate_up` | 2.533 | 0.000 | **0.327** | **1.52%** | `kernel` | `gmm_v2_tuning_or_ep` |
| **7** | `attn_qk_norm_rope` | 0.533 | 0.166 | 0.213 | 0.99% | `null` | `gemm_or_kernel` |
| **8** | `moe_out_comm` | 1.491 | 0.000 | 0.192 | 0.89% | `code` | `collective_overlap_or_sharding` |
| **9** | `moe_combine` | 1.428 | 0.001 | 0.185 | 0.86% | `code` | `fuse_combine_into_gmm_down` |
| **10** | `gdn_recurrence` | 0.000 | 0.177 | 0.177 | 0.82% | `kernel` | `pallas_kernel` |
| **11** | `gdn_in_norm` | 0.000 | 0.132 | 0.115 | 0.53% | `null` | `gemm_or_kernel` |
| **12** | `gdn_out_comm` | 0.857 | 0.000 | 0.111 | 0.51% | `code` | `collective_overlap` |

- **Unmodeled / Overhead Upper-Bound Lane (`36.88%` unmodeled, driven by Qwen4-specific Hyper-Connections, Layer-2 PLE, `fp4_kv_exact`, and retiles):** `ovh_runtime` (`20.28 ms` pf / `4.21 ms` dec → `6.285 ms` = `29.18%` E2E), `ovh_unmodeled` (`2.25 ms` pf / `0.88 ms` dec → `1.054 ms` = `4.89%`), `ovh_attn_misc` (`1.70 ms` pf / `0.43 ms` dec → `0.592 ms` = `2.75%`), `ovh_impl_coll` (`0.014 ms` = `0.07%`).
- **Note on `moe_gate_up` decode SOL violation (`meas=2.47 ms < uniform floor=3.67 ms`):** `sol_analyzer` independently confirms that even at steady-state `c=64` decode (`4.17 ms` total `gmm_v2`), natural-text Zipf expert skew keeps `moe_gate_up` below the uniform-routing BF16 HBM floor (`3.67 ms`), meaning `gmm_v2` decode is already near its BF16 HBM bandwidth limit for the active experts loaded — so moving to **FP8 weights** (which raises the SOL ceiling itself from `6,291 → 11,447 tok/s`) is the primary lever to cut `gmm_v2` further.

---

## 9. Saved Tool Artifacts (`sglang_iter6/`)

All raw XProf 2.24.4 CLI JSON outputs, unwrapped HLO text dumps, DuckDB `events_db` SQL summaries, and `sol_analyzer` JSON outputs are saved under `~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/tpu-diagnostics/sglang_iter6/`:
- `c64_extend/`: `get_kpi_metrics.json`, `rank0_get_kpi_metrics.json`, `get_overview.json`, `get_step_trace.json`, `get_roofline_model.json`, `rank0_get_memory_profile.json`, `get_top_hlo_ops.json`, `get_hlo_stats.json`, `get_hlo_stats_custom_call.json`, `get_kernel_stats.json`, `rank0_get_kernel_utilization.json`, `rank0_get_llo_analysis.json`, `check_host_boundness.json`, `rank0_analyze_async_overlap.json`, `rank0_hlo_short.txt`, `coverage_op_counts.json`, `cross_rank_steps.json`, `rank0_sparsecore_ops.json`
- **`c64_decode_v2/` (clean recapture):** `get_kpi_metrics.json`, `rank0_get_kpi_metrics.json`, `get_overview.json`, `get_step_trace.json`, `get_roofline_model.json`, `rank0_get_memory_profile.json`, `get_top_hlo_ops.json`, `get_hlo_stats.json`, `get_hlo_stats_custom_call.json`, `get_hlo_op_profile.json`, `get_kernel_stats.json`, `rank0_get_kernel_utilization.json`, `rank0_get_llo_analysis.json`, `check_host_boundness.json`, `rank0_analyze_async_overlap.json`, `rank0_hlo_short.txt`, `coverage_op_counts.json`, `cross_rank_steps.json`, `cpu0_breakdown.json`, `rank0_sparsecore_ops.json`, `extracted_hot_ops_v2.json`
- `c1_decode/`: full Wave 1–3 outputs + `rank0_hlo_short_split6.txt` + `rank0_hlo_short_split2.txt` + `cpu0_single_step_breakdown.json`
- `c64_decode/`: preserved v1 anomalous capture artifacts
- **`sol/sol_e2e_gaps.json`** (and refreshed `../../e2e_gap_closure.{json,md}` in `artifacts/`)
- **`complete_subsystem_tables_v2.json`**, **`hot_ops_refined_v2.json`**, **`profiling_result_v2.json`**
- **Reports:** `../qwen4_v5p_sglang_iter6_v2_report.md` (this updated report; `../qwen4_v5p_sglang_iter6_report.md` preserved intact)
