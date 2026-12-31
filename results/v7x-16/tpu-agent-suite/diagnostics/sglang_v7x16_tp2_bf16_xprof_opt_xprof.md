# Post-Optimization XProf 3-Phase Profiling Report: Qwen/Qwen4-35B-A3B on TPU v7x (SGLang-TorchTPU `tp2-ep2-bf16-xprof-opt-bs128`)

**Measured with:** `xprof 2.24.4` (`<XPROF_VENV>/bin/python -m xprof.cli.xprof_cli`)
**Baseline Compared Against:** `results/v7x-16/tpu-agent-suite/diagnostics/sglang_v7x16_tp2_bf16_baseline_xprof.md` (`tp2-bf16-baseline-cold`)
**Workload:** `Qwen/Qwen4-35B-A3B` (40 layers: 30 GDN linear attention + 10 dense QSA attention + 40 MoE 256-expert top-8 + 4-stream HyperConnections + PLE/Canon conv1d), SGLang-TorchTPU on 1 TPU v7x chip (2 TensorCores, 4 SparseCores), **`TP=2, EP=2, BF16`**, `max_bs=128`.
**Hardware constants (`get_device_information`):** TPU v7x, peak compute `1,028,750 GFLOP/s` per core, peak HBM BW `3,433.0 GiB/s` (`3,686.16 GB/s`), HBM ridge point `279.085 FLOP/byte`, HBM capacity `94.74 GiB` per core.

---

## 1. Executive Summary & Critical Capture Verification Findings

### 1.1 Capture Regime Verification (Measured from `cpu:0` TraceMe & TPU `XLA Modules`)

1. **`decode_c16`: VERIFIED TRUE `step[DECODE bs=16]` (direct direct side-by-side vs baseline `decode_c16`).**
   - Captured **5 complete `step[DECODE bs=16]` steps** running compiled module `tt_jit_async_traverse_and_compile_compile_mlir_as_strided(13804177891974010509)` (`gmm_v2 g_128 m_128 n_512`, `fused_conv1d_gdn_batched_b4_c1`, `RPAd-p_64-bq_1_1-bkv_2112_2112`, `_mix_gate`, `_combine`, `twoshot_all_reduce_tp2`).
   - **Wall step time dropped `-25.9%` (`-2.019 ms/step`): `7.810 ms` -> `5.791 ms`** (`+34.9%` decode throughput: `2,049 -> 2,763 tok/s`; active device step time `7.773 ms -> 5.728 ms`, `-26.3%`; main forward `7.429 ms -> 5.352 ms`, `-28.0%`).
   - **Hardware counters (`get_kernel_utilization`) jumped:** MXU utilization **`3.83% -> 5.32%`** (`+38.9%` relative), HBM BW utilization **`15.74% -> 18.65%`** (`+18.5%` relative), while Vector ALU dropped `3.53% -> 2.68%` (confirming unfused HyperConnection VPU traffic was eliminated).

2. **`decode_c64`: VERIFIED TRUE DECODE — specifically `step[DECODE bs=48]` running inside the compiled `bs=64` bucket (25% batch padding; unlike baseline which captured `EXTEND` prefill!).**
   - Host `cpu:0` TraceMe markers show **5 complete `step[DECODE bs=48]` steps** (10 nested markers), executing compiled module `(3773079479432250930)`.
   - Verbatim HLO tensor shapes prove `(3773079479432250930)` is the **compiled `bs=64` decode bucket**: `gmm_v2 m_512` (`= 64 * 8` tokens×experts), `fused_conv1d_gdn_batched_b8_c1` (`bf16[64,1,4096]`), `RPAd` (`bf16[1,64,4,2,256]`), `_mix_gate`/`_combine` (`bf16[64,8192]`), `twoshot_all_reduce_tp2` (`bf16[64,2048]`), and LM head/logits `tt_jit_mm` (`bf16[64,2048] -> bf16[64,124160]`) / `tt_jit_argmax` (`f32[64,248320]`).
   - **Step time:** **`9.640 ms` main forward / `10.231 ms` active device / `10.297 ms` wall step** (`97.1 steps/s`; `4,661 tok/s` at 48 live sequences, `99.36%` steady-state duty cycle with `0.0659 ms = 0.64%` host gap). Hardware counters reach **`9.18%` MXU** and **`27.36%` HBM BW**.
   - **Why `bs=48` instead of `bs=64`:** During the capture window, 48 live requests were in steady-state decode (occupying 48 of 64 slots in the `bs=64` bucket — 16 padded slots). This is genuine high-batch decode (not prefill like baseline `decode_c64`), though a saturated `bs=64` load would add ~25% more active MoE/RPA work only where dynamic ragged masks skip padded slots.

3. **`prefill_2k`: CRITICAL CAPTURE REGIME MISMATCH — missed the full 2K prefill (`EXTEND`) body; captured a `1.024 ms` layer-40 `EXTEND` tail + 5 `step[DECODE bs=8]` steps.**
   - The trace opened mid-step on only the final **`1.024 ms` tail** (`20.100..21.124 ms`) of a `1024`-token `EXTEND` module `(4522249813755766232)` (executing only layer 40 MoE `gmm_v2-g_128-m_8192...79`, `sc_ragged_gather_v2.call-done.39`, final norm, plus `0.711 ms` padded `[128, 248320]` extend logits/sampling).
   - Immediately afterward, the server transitioned to **`step[DECODE bs=8]`** (`1446094238596110280`, `gmm_v2 m_64 = 8 * 8`, `fused_conv1d_gdn_batched_b2_c1`, `bf16[8,2048]` LM head), capturing **5 complete `bs=8` decode steps** (`4.073 ms` active forward / `4.396 ms` active device / **`5.353 ms` wall step** on `TPU:0`, exposing a **`0.957 ms` = `17.88%` host-critical-path idle gap** per step on `TPU:0` while `TPU:1` launched early and stalled inside the forward module for `4.17–8.18 ms`).
   - **What IS still provable for prefill from `(4522249813755766232)` HLO + `decode_c16` LLO:** Even though full-step prefill runtime cannot be measured from this trace, the complete compiled HLO graph of `(4522249813755766232)`, `get_peak_allocations`, `get_memory_profile`, and `decode_c16`'s 1,917-op LLO static database are all intact, allowing 100% structural and static verification of every prefill patch below. **Re-capture action needed:** trigger `/start_profile` while multi-request 2K prompt `EXTEND` steps are actively in flight to measure post-opt prefill step time and op shares.

---

### 1.2 Patch-by-Patch Verification Scorecard (`tp2-bf16-xprof-opt` vs `baseline` Baseline)

| # | Applied Patch / Config | Verified Active? | Measured Runtime / Memory / LLO Impact (`bf16-opt` vs `baseline` Baseline) | Remaining Caveat / Follow-Up |
|---:|---|---|---|---|
| **1** | Packed `O(T*C)` PLE/Canon conv1d in `qwen4_exp.py` | **YES (conv1d packed; N-gram still unrolled)** | **Peak HBM dropped `-12.25 GiB`** in `decode_c16` (`81.92 -> 69.67 GiB`) and **`-12.53 GiB`** in `decode_c64` & `prefill_2k` (`82.40 -> 69.87 GiB`). `stack_reservation_gib` plummeted **`12.56 -> 0.66 GiB` (`-11.90 GiB`)**; free HBM doubled to **`24.87–25.07 GiB`**. Main prefill module `(4522249813755766232)` peak buffers fell from `80.58 GiB -> 68.68 GiB` (`-11.90 GiB`), with **zero `[128, 2048, 8192]` / `[262144, 8192]` buffers** in HLO. In `decode_c16`, PLE/Canon conv1d is `0.057 ms` (`1.00%`, down from `0.100 ms` / `1.30%`). | **`qwen4_exp.py:943` (`compute_ngram_ids`) STILL emits `6,608` unrolled `u32[128,1,3]` slice ops** in the compiled prefill module `(4522249813755766232)`. Vectorizing `compute_ngram_ids` remains open for prefill! |
| **2** | Fused Pallas HyperConnection GatedResidual (`_mix_gate` + `_combine`) | **YES** | In `decode_c16`, HC dropped from **`1.469 ms` (`19.20%`) -> `0.384 ms` (`6.81%`) = `-1.085 ms/step` (`-73.9%` / `3.82x` faster, `-12.39 pp`)** (`0.333 ms` `_mix_gate` + `0.042 ms` `_combine` + `0.009 ms` glue; **all `[2,8,4,2048]` layout copies eliminated**). In `decode_c64` (`bs=64`), HC is only **`0.627 ms` (`6.19%`)**. | **Static LLO VREG spills in `_mix_gate`:** `_combine.80` (`0 B`) and decode stage-2 `_mix_gate.161` (`0 B`) are spill-free, **but decode stage-1 `_mix_gate.160` spills `1.00 MiB` (`414/420` bundles, `hc_gated_residual.py:471`)** and **prefill `_mix_gate.80` spills `6.66 MiB` (`7,483/7,582` bundles, `hc_gated_residual.py:163`)** + `_combine.159` spills `1.52 MiB` (`:898`). Also decode uses 2 `_mix_gate` calls/sublayer (160/step) and pads `bs=8 -> 16`. |
| **3** | `FUSED_MOE_SC_GATHER_MIN_ROWS=1024` + `PERMUTE_DENSE_THRESHOLD=1024` + **`EP=2`** | **YES** | **Zero `sc_ragged_gather_v2` calls in decode** (`m=64, 128, 512 < 1024`), while prefill `(4522249813755766232)` retains SC gather (`m=8192 >= 1024`). In `decode_c16`, **MoE routing/permute/sort dropped `-63.1%` (`-0.691 ms/step`): `1.096 ms` (`14.32%`) -> `0.405 ms` (`7.18%`)**, cutting exposed async waits `-59%` (`12.02 -> 4.93 ms`). **`EP=2` (`g=128, n=512`)** cut `gmm_v2` in `decode_c16` **`-14.4%` (`-0.390 ms/step`): `2.710 ms -> 2.320 ms`**, and shared expert fell `0.144 -> 0.063 ms`. | **Side-effect — EP=2 expert load imbalance doubled `twoshot_all_reduce_tp2`:** `0.222 ms` (`2.90%`) -> **`0.442 ms` (`7.83%`)** in `decode_c16` (`+0.220 ms/step`, `+99%`)! Post-MoE AR is **`8.39 us/call`** vs post-Attn AR **`2.50 us/call`** (`3.36x` slower; in `decode_c64`, `10.64 vs 2.86 us/call` = `3.72x`) due to **`0.469 ms/step`** (`decode_c16`) / **`0.620 ms/step`** (`decode_c64`) per-layer `gmm_v2` `sum(max-min)` imbalance across the two EP ranks! Also `gmm_v2` `act_silu` (`tn=512`) now has minor `152 KiB` (`41/44` bundles) spills. |
| **4** | `SGLANG_TPU_FORCE_RPA_PREFILL_BKV=512` (plus GDN `c64` change) | **NO on RPA (`bkv` stayed `1088`!)**; YES on GDN `c64` | **RPA `bkv` did NOT change:** both compiled prefill `(4522249813755766232)` and `decode_c16` LLO still compile **`RPAm-p_64-bq_256_128-bkv_1088_1088`** (`19.88 MiB` static spills, `16,254/21,264` bundles — **byte-for-byte identical to baseline!**) and `RPAd-p_64-bq_1_1-bkv_2112_2112` (`984 KiB` spills, identical). Meanwhile **GDN prefill chunk size halved `c128 -> c64` (`fused_conv1d_gdn_per_seq_b1_c64`)**, slashing GDN prefill static spills **`-51.2%`** (`11.78 MiB -> 5.75 MiB`, `7,349 -> 3,816` bundles). | Fix why `SGLANG_TPU_FORCE_RPA_PREFILL_BKV=512` did not propagate to `RPAm` (and tune `RPAd` `bkv=2112 -> 256/512`). GDN decode (`b8_c1` = `2.86 MiB`, `b4_c1` = `1.82 MiB`, `11.16%` of `decode_c64`!) still has unchanged VREG spills at `compute_gdn.py:28,113`. |
| **5** | `SGLANG_TPU_PADDED_LOGITS_SAMPLING=1` | **YES** | Decode logits/sampling run cleanly at the compiled decode bucket (`[16, 248320]` = `0.224 ms` + `0.026 ms` AG in `decode_c16`, identical to baseline; `[64, 248320]` = `0.361 ms` + `0.071 ms` AG = `4.27%` in `decode_c64`; `[8, 248320]` = `0.180 ms` + `0.018 ms` AG in `prefill_2k` `bs=8`). Extend tail `(4522249813755766232)` still runs `[128, 248320]` padded logits (`0.711 ms` incl. AG). | In `decode_c64`, `[64, 248320]` logits + AG + BF16->FP32 + argmax cost `0.432 ms/step` (`4.27%`); TP-sharded local argmax can eliminate the `[64, 248320]` all-gather and FP32 cast (`~0.24 ms/step`). |

---

## 2. Trace Coverage & Provenance (Measured)

| Trace Label | Path Read | Files in Dir | Devices Traced | Devices with XLA Ops | `op_event_counts` (excl. counters, `aggregate_xplane_events`) | LLO Static Data | Capture Regime (from `cpu:0` TraceMe & HLO) |
|---|---|---|---|---|---|---|---|
| `tp2-bf16-xprof-opt decode_c16` | `.../decode_c16` | `TP-0-EP-0` (254.4 MB), `TP-1-EP-1` (180.4 MB) | `/device:TPU:0`, `/device:TPU:1`, 4x SparseCores, `/host:CPU` | `/device:TPU:0`, `/device:TPU:1` (both inside `TP-0-EP-0`) | `TPU:0`: `27,095`; `TPU:1`: `27,035` (sum `54,130`) | **Present** (`1,917` LLO ops in `TP-0-EP-0`, covering all decode & prefill buckets) | **`step[DECODE bs=16]`** (5 complete steps, compiled `bs=16` bucket; `TPU:0`/`TPU:1` wall step balanced to `<0.001 ms`) |
| `tp2-bf16-xprof-opt decode_c64` | `.../decode_c64` | `TP-0-EP-0` (55.5 MB) | `/device:TPU:0`, `/device:TPU:1`, 4x SparseCores, `/host:CPU` | `/device:TPU:0`, `/device:TPU:1` | `TPU:0`: `27,515`; `TPU:1`: `27,448` (sum `54,963`) | Absent (`UNAVAILABLE`, `LLO_DATA_ABSENT`) | **`step[DECODE bs=48]` in compiled `bs=64` bucket** (5 complete decode steps, 25% batch padding; `TPU:0`/`TPU:1` wall balanced to `<0.001 ms`) |
| `tp2-bf16-xprof-opt prefill_2k` | `.../prefill_2k` | `TP-0-EP-0` (74.7 MB) | `/device:TPU:0`, `/device:TPU:1`, 4x SparseCores, `/host:CPU` | `/device:TPU:0`, `/device:TPU:1` | `TPU:0`: `29,047`; `TPU:1`: `29,047` (sum `58,094`) | Absent (`UNAVAILABLE`, `LLO_DATA_ABSENT`) | **`1.024 ms` layer-40 tail of 1024-tok `EXTEND` `(4522249813755766232)` + 5 complete `step[DECODE bs=8]` steps** (`0.957 ms` = `17.88%` host gap on `TPU:0`) |

- **Multi-rank coverage notes:**
  - All 3 captures cover **100% of the 1-chip `TP=2, EP=2` deployment** (`TPU:0` and `TPU:1` both carry full symmetric XLA Ops timelines inside `TP-0-EP-0_gke-tpu-node.xplane.pb`).
  - In `decode_c16`, `TP-1-EP-1_gke-tpu-node.xplane.pb` is **host-only** (`device_type: CPU`, `device_core_count: 0`, `/host:CPU` only; combined directory KPIs match `TP-0-EP-0` identically).
  - SparseCore activity dropped sharply in decode due to `FUSED_MOE_SC_GATHER_MIN_ROWS=1024`: `TPU:0 SparseCore 0` `Sparse Core Ops` fell from `415` events (`5.449 ms`) in baseline `decode_c16` to **`35` events (`2.295 ms`)** in `bf16-opt` `decode_c16` (`45` events / `2.639 ms` in `decode_c64`; `48` events / `2.635 ms` in `prefill_2k`), with `98.29%–98.68%` TC/SC concurrency (`analyze_async_overlap`).
  - Read durations (`read_duration_seconds`): `decode_c16` `400s` (`85s` core XProf suite + `294s` 23-kernel static LLO analysis + `21s` HLO/EventsDB), `decode_c64` `72s`, `prefill_2k` `67s`.

---

## 3. Requested Fields & Headline Step Metrics (Measured)

### 3.1 Caller-Requested `fields` (Verbatim Tool Outputs)

| Field | `decode_c16` (`DECODE bs=16`) | Baseline `decode_c16` (`baseline`) | `decode_c64` (`DECODE bs=48` in `bs=64`) | `prefill_2k` (`EXTEND tail + DECODE bs=8`) | Source Tool | Notes & Caveats |
|---|---|---|---|---|---|---|
| `duty_cycle_percent` | `"89.0%"` | `"93.3%"` | `"92.9%"` | `"74.5%"` | `get_kpi_metrics` | `decode_c16` & `decode_c64` depressed by one-time `2.958 ms` / `3.279 ms` pre-step-1 trace-start gaps; steady-state 4-step duty cycles are **`98.92%`** (`decode_c16`) and **`99.36%`** (`decode_c64`). `prefill_2k` steady-state `bs=8` duty is **`82.12%`** (`0.957 ms/step` host gap). |
| `mxu_utilization_percent` | **`5.32`** (`%`) | `3.83` (`%`) | **`9.18`** (`%`) | `4.98` (`%`) | `get_kernel_utilization` | Hardware performance counter aggregate on `TPU:0` (`100% BF16`, `MXU0=MXU1`). `get_kpi_metrics` returns `null` (`unavailable`: counters not reduced to overview_page). Cost-model `compute_efficiency_percent` (`0.86% / 1.93% / 0.74%`) is a strict lower bound excluding opaque custom calls. |
| `roofline_utilization` | `"143.88%"` (`mixed`) | `"108.87%"` (`mixed`) | `"84.21%"` (`mixed`) | `"152.48%"` (`mixed`) | `get_kpi_metrics` | **Static cost-model caveat:** XLA counts full 128-expert weight tensors on every `gmm_v2` call even when sparse decode (`m=64, 128`) touches only a subset of experts, pushing cost-model HBM BW above `100%`. Measured hardware HBM BW counter (`get_kernel_utilization`) is **`18.65%`** (`decode_c16`, up from `15.74%`), **`27.36%`** (`decode_c64`), and **`18.26%`** (`prefill_2k`). |
| `peak_hbm_gib` | **`69.67`** (`GiB`) | `81.92` (`GiB`) | **`69.87`** (`GiB`) | **`69.87`** (`GiB`) | `get_kpi_metrics`, `get_memory_profile` | **`-12.25 GiB` (`decode_c16`) / `-12.53 GiB` (`decode_c64`/`prefill_2k`) reduction!** Out of `94.74 GiB` (`73.54%` / `73.75%` util; `0.66 GiB` stack + `69.01–69.21 GiB` heap; **`25.07–24.87 GiB` free** vs `12.34–12.82 GiB` in baseline). |
| `tc_idle_ms_average` | `"0.00"` (`ms`) | `"0.00"` (`ms`) | `"0.00"` (`ms`) | `"0.00"` (`ms`) | `get_overview` | Serving traces emit no XProf `Steps` markers (`get_step_trace` = `NO_DATA`). Measured steady-state inter-module host gaps (`query_events_db`) are **`0.0624 ms`** (`decode_c16`), **`0.0659 ms`** (`decode_c64`), and **`0.9572 ms`** (`prefill_2k` `bs=8`). `device_idle_time_percent` is `15.8% / 13.5% / 28.4%`. |
| `sc_idle_ms_average` | `null` | `null` | `null` | `null` | `none` | Not reported by any XProf subcommand. `TPU:0 SparseCore 0` `Sparse Core Ops` busy time (`events_db_info`) is `2.295 ms` (`decode_c16`), `2.639 ms` (`decode_c64`), `2.635 ms` (`prefill_2k`). |
| `tc_infeed_ms_average` | `"0.00"` (`ms`) | `"0.00"` (`ms`) | `"0.00"` (`ms`) | `"0.00"` (`ms`) | `get_overview` | No step markers; SGLang runs directly on HBM buffers without TPU infeed queues. |

### 3.2 Step Timing, Host-Critical-Path Gap, & Hardware Counter Profile (Direct Baseline Comparison)

| Metric | `baseline` Baseline `decode_c16` | `bf16-opt` `decode_c16` (`DECODE bs=16`) | Delta (`c16` vs Baseline) | `bf16-opt` `decode_c64` (`DECODE bs=48` in `bs=64`) | `bf16-opt` `prefill_2k` (`DECODE bs=8` steady-state) | Source |
|---|---:|---:|---:|---:|---:|---|
| Complete steady-state steps analyzed (`TPU:0`) | 4 full (+1 tail = 5) | 4 full (+1 tail = 5) | — | 4 full (+1 tail = 5) | 4 full (+1 tail = 5; +1.024ms EXTEND tail) | `query_events_db` |
| **Main forward module (`TPU:0` 4-step mean)** | `7.429 ms` | **`5.352 ms`** (`5.337` all-5) | **`-2.077 ms` (`-28.0%`)** | **`9.640 ms`** (`9.632` all-5) | `4.073 ms` (`4.096` all-5) | `query_events_db` |
| Post-forward + batch-prep modules (`TPU:0`) | `0.344 ms` (8 mods) | `0.377 ms` (17 mods) | `+0.033 ms` (+9 mods) | `0.592 ms` (18 mods) | `0.323 ms` (17 mods) | `query_events_db` |
| **Active device step (`XLA Modules` sum)** | `7.773 ms` (`7.652` ops) | **`5.728 ms`** (`5.640` ops) | **`-2.045 ms` (`-26.3%`)** | **`10.231 ms`** (`10.124` ops) | `4.396 ms` (`4.311` ops) | `query_events_db` |
| **Wall step time (step-to-step `TPU:0` mean)** | `7.810 ms` | **`5.791 ms`** | **`-2.019 ms` (`-25.9%`)** | **`10.297 ms`** | `5.353 ms` | `query_events_db` |
| **Implied decode throughput (live seqs/wall)** | `2,049 tok/s` (`bs=16`) | **`2,763 tok/s`** (`bs=16`) | **`+34.9%`** | **`4,661 tok/s`** (`bs=48`; `6,215` @64) | `1,494 tok/s` (`bs=8`) | Arithmetic on `query_events_db` |
| **Steady-state host-critical-path gap** | `0.0369 ms` (`0.47%`) | `0.0624 ms` (`1.08%`) | `+0.0255 ms` | `0.0659 ms` (`0.64%`) | **`0.9572 ms` (`17.88%`)** | `query_events_db` (`wall - active`) |
| **Steady-state duty cycle (`active / wall`)** | `99.53%` | **`98.92%`** | `-0.61 pp` | **`99.36%`** | **`82.12%`** | Arithmetic on `query_events_db` |
| **HW Counter: MXU Utilization (`TPU:0`)** | `3.83%` | **`5.32%`** | **`+1.49 pp` (`+38.9%`)** | **`9.18%`** | `4.98%` | `get_kernel_utilization` |
| **HW Counter: HBM Bandwidth Utilization** | `15.74%` (`90.3/9.7`) | **`18.65%`** (`91.2/8.8`) | **`+2.91 pp` (`+18.5%`)** | **`27.36%`** (`88.7/11.3`) | `18.26%` (`85.9/14.1`) | `get_kernel_utilization` |
| **HW Counter: Vector ALUs / VPU / Scalar** | `3.53% / 2.39% / 4.97%` | **`2.68% / 1.82% / 3.56%`** | **`-0.85 pp` VecALU** | `5.65% / 4.11% / 5.19%` | `5.77% / 4.15% / 3.63%` | `get_kernel_utilization` |
| HW Counter: Clocks Skipped (LDIDT droop) | `1.85%` | `1.18%` | `-0.67 pp` | `2.24%` | `0.82%` | `get_kernel_utilization` |
| Custom-call share of device self-time | `40.34%` (kpi) | **`56.36%`** (kpi) | `+16.02 pp` | **`62.05%`** (kpi) | `37.92%` (kpi) | `get_kpi_metrics` |
| Async overlap ratio / exposed wait | `94.88%` (`12.02 ms`) | **`98.01%`** (**`4.93 ms`**) | **`-59.0%` exposed** | **`98.15%`** (`5.53 ms`) | `97.51%` (`5.98 ms`) | `analyze_async_overlap` |

- **What the cost model cannot see:** Custom calls (`gmm_v2`, `_mix_gate`, `_combine`, `fused_conv1d_gdn_*`, `RPAd`, `RPAm`, `twoshot_all_reduce_tp2`) now represent **`56.36%`** (`decode_c16`), **`62.05%`** (`decode_c64`), and **`37.92%`** (`prefill_2k`) of device self-time (`get_kpi_metrics`). XLA assigns 0 FLOPs to opaque custom calls (`has_opaque_custom_calls: true`), making cost-model `compute_efficiency_percent` (`0.86% / 1.93% / 0.74%`) a strict lower bound, while static byte counting over all 128 local MoE experts inflates cost-model roofline utilization to `143.88%` (`decode_c16`) and `152.48%` (`prefill_2k`). Hardware counters (`get_kernel_utilization`) and static LLO schedules (`get_llo_static_analysis`) are the authoritative utilization lenses.

---

## 4. Audited Functional Block Time & Share Attribution (Measured, `TPU:0` 4-Step Mean)

All times below are **steady-state single-step per-core (`TPU:0`) `XLA Ops` self-time** averaged over 4 complete steps (`query_events_db`, joined to `get_hlo_stats --limit=0` call stacks; **`>99.35%` directly attributed** with `<0.65%` unattributed residual across all 3 traces).

### 4.1 High-Level 7-Category Rollup (`tp2-bf16-xprof-opt` vs `baseline` Baseline)

| Architecture Block | `baseline` Baseline `decode_c16` (`7.652 ms`) | `bf16-opt` `decode_c16` (`5.640 ms`) | `c16` Delta (`ms` / `%` / `pp`) | `bf16-opt` `decode_c64` (`DECODE bs=48` in `bs=64`, `10.124 ms`) | `bf16-opt` `prefill_2k` (`DECODE bs=8`, `4.311 ms`) |
|---|---:|---:|---:|---:|---:|
| **1. MoE Total** | **`3.950 ms` (`51.61%`)** | **`2.788 ms` (`49.43%`)** | **`-1.162 ms` (`-29.4%`, `-2.18 pp`)** | **`5.429 ms` (`53.62%`)** | **`1.856 ms` (`43.05%`)** |
| — *MoE Routed Expert GEMMs (`gmm_v2`)* | `2.710 ms` (`35.41%`) | **`2.320 ms` (`41.14%`)** | **`-0.390 ms` (`-14.4%`, `+5.73 pp`)** | **`4.514 ms` (`44.58%`)** (`27.63%` gu + `16.95%` dn) | `1.204 ms` (`27.94%`) (`16.43%` gu + `11.51%` dn) |
| — *MoE Routing / Top-k / Dense Permute* | `1.096 ms` (`14.32%`) | **`0.405 ms` (`7.18%`)** | **`-0.691 ms` (`-63.1%`, `-7.14 pp`)** | **`0.847 ms` (`8.37%`)** | `0.573 ms` (`13.28%`) |
| — *MoE Shared Expert MLP* | `0.144 ms` (`1.88%`) | **`0.063 ms` (`1.11%`)** | **`-0.081 ms` (`-56.3%`, `-0.77 pp`)** | `0.068 ms` (`0.67%`) | `0.079 ms` (`1.84%`) |
| **2. HyperConnection (HC) Stream Mixing** | **`1.469 ms` (`19.20%`)** | **`0.384 ms` (`6.81%`)** | **`-1.085 ms` (`-73.9%`, `-12.39 pp`)** | **`0.627 ms` (`6.19%`)** | **`0.490 ms` (`11.36%`)** |
| — *Fused Pallas `_mix_gate` (160 calls/step)* | *(unfused `1.125 ms`)* | **`0.333 ms` (`5.90%`)** | — | **`0.557 ms` (`5.50%`)** | `0.402 ms` (`9.32%`) *(padded `8->16`)* |
| — *Fused Pallas `_combine` (80 calls/step)* | *(unfused)* | **`0.042 ms` (`0.75%`)** | — | **`0.059 ms` (`0.58%`)** | `0.059 ms` (`1.36%`) *(padded `8->16`)* |
| — *Remaining direct HC glue / layout copies* | *(copies `0.344 ms`)* | **`0.009 ms` (`0.16%`)** | **`-0.335 ms` copies gone!** | `0.012 ms` (`0.11%`) | `0.030 ms` (`0.68%`) |
| **3. PLE / Multi-Stream Canon Conv1D & Prep** | **`0.204 ms` (`2.66%`)** | **`0.197 ms` (`3.49%`)** | **`-0.007 ms` (`-3.4%`, `+0.83 pp`)** | **`0.385 ms` (`3.81%`)** | **`0.183 ms` (`4.25%`)** |
| — *Canon/PLE Conv1D (`qwen4_exp:1250..1715`)* | `0.100 ms` (`1.30%`) | **`0.057 ms` (`1.00%`)** | **`-0.043 ms` (`-43.0%`)** | `0.166 ms` (`1.64%`) | `0.041 ms` (`0.96%`) |
| — *PLE / Engram Embeds & N-gram Shift* | `0.025 ms` (`0.33%`) | `0.039 ms` (`0.68%`) | `+0.014 ms` | `0.099 ms` (`0.98%`) | `0.041 ms` (`0.95%`) |
| — *Standalone batch-prep modules (13 mods)* | `0.079 ms` (`1.03%`) | `0.102 ms` (`1.80%`) | `+0.023 ms` | `0.121 ms` (`1.19%`) | `0.101 ms` (`2.34%`) |
| **4. GDN / Mamba Linear Attention (30 layers)** | **`1.059 ms` (`13.85%`)** | **`0.972 ms` (`17.22%`)** | **`-0.088 ms` (`-8.3%`, `+3.37 pp`)** | **`1.689 ms` (`16.68%`)** | **`0.787 ms` (`18.25%`)** |
| — *Pallas `fused_conv1d_gdn_batched_*` kernel* | `0.457 ms` (`5.98%`) | **`0.470 ms` (`8.32%`)** (`b4_c1`) | `+0.013 ms` (`+2.7%`) | **`1.130 ms` (`11.16%`)** (`b8_c1`) | `0.303 ms` (`7.03%`) (`b2_c1`) |
| — *GDN QKVZ/ba/out projections & gated norm* | `0.569 ms` (`7.44%`) | `0.468 ms` (`8.30%`) | `-0.101 ms` (`-17.7%`) | `0.497 ms` (`4.90%`) | `0.454 ms` (`10.52%`) |
| — *GDN wrapper prep* | `0.033 ms` (`0.43%`) | `0.034 ms` (`0.60%`) | `+0.001 ms` | `0.063 ms` (`0.62%`) | `0.031 ms` (`0.71%`) |
| **5. Dense Attention / QSA (10 layers)** | **`0.469 ms` (`6.12%`)** | **`0.576 ms` (`10.20%`)** | **`+0.107 ms` (`+22.7%`, `+4.08 pp`)** | **`0.947 ms` (`9.35%`)** | **`0.469 ms` (`10.87%`)** |
| — *Pallas RPA kernel (`RPAd` + `RPAm`)* | `0.196 ms` (`2.56%`) | `0.184 ms` (`3.26%`) | `-0.012 ms` (`-6.1%`) | **`0.518 ms` (`5.11%`)** | `0.133 ms` (`3.09%`) |
| — *QKV/O projections, M-RoPE, Q/K norm* | `0.179 ms` (`2.34%`) | `0.259 ms` (`4.60%`) | `+0.080 ms` | `0.326 ms` (`3.22%`) | `0.280 ms` (`6.50%`) |
| — **`fp4_kv_exact.py` (STILL RUNNING IN BF16!)** | `0.094 ms` (`1.22%`) | **`0.132 ms` (`2.34%`)** | **`+0.038 ms` (`+1.12 pp`)** | **`0.104 ms` (`1.02%`)** | `0.055 ms` (`1.28%`) |
| **6. TP=2 / EP=2 Collectives** | **`0.248 ms` (`3.24%`)** | **`0.468 ms` (`8.30%`)** | **`+0.220 ms` (`+88.7%`, `+5.06 pp`)** | **`0.621 ms` (`6.13%`)** | **`0.319 ms` (`7.40%`)** |
| — *In-layer `twoshot_all_reduce_tp2` (81 calls)* | `0.222 ms` (`2.90%`) | **`0.442 ms` (`7.83%`)** | **`+0.220 ms` (`+99.1%` — EP=2 imbalance!)** | **`0.550 ms` (`5.43%`)** | `0.301 ms` (`6.99%`) |
| — *Logits vocab-parallel all-gather* | `0.026 ms` (`0.34%`) | `0.026 ms` (`0.46%`) | `0.000 ms` | `0.071 ms` (`0.70%`) | `0.018 ms` (`0.41%`) |
| **7. Sampling / Logits (excl. logits AG)** | **`0.223 ms` (`2.92%`)** | **`0.224 ms` (`3.97%`)** | **`+0.001 ms`** | **`0.361 ms` (`3.57%`)** | **`0.180 ms` (`4.18%`)** |
| — *LM head matmul (`tt_jit_mm`)* | `0.174 ms` (`2.28%`) | `0.175 ms` (`3.10%`) | `+0.001 ms` | `0.195 ms` (`1.93%`) | `0.155 ms` (`3.59%`) |
| — *Logits BF16 -> FP32 cast (`tt_jit_to_copy`)* | `0.031 ms` (`0.40%`) | `0.031 ms` (`0.54%`) | `0.000 ms` | `0.109 ms` (`1.08%`) | `0.014 ms` (`0.33%`) |
| — *Greedy `argmax` (`tt_jit_argmax`)* | `0.018 ms` (`0.24%`) | `0.018 ms` (`0.32%`) | `0.000 ms` | `0.057 ms` (`0.56%`) | `0.011 ms` (`0.26%`) |
| **8. Residual Unattributed Misc** | `0.031 ms` (`0.40%`) | `0.033 ms` (`0.58%`) | `+0.002 ms` | `0.065 ms` (`0.65%`) | `0.027 ms` (`0.63%`) |
| **TOTAL (`TPU:0` 4-step XLA Ops mean)** | **`7.652 ms` (`100%`)** | **`5.640 ms` (`100%`)** | **`-2.012 ms` (`-26.3%`)** | **`10.124 ms` (`100%`)** | **`4.311 ms` (`100%`)** |

### 4.2 Root-Cause Diagnosis: Why `twoshot_all_reduce_tp2` Doubled Under `EP=2` (Measured)

Cross-correlating `TPU:0` and `TPU:1` layer-by-layer across 4 complete steps (`query_events_db`) proves the `+0.220 ms/step` jump in `twoshot_all_reduce_tp2` is **EP=2 per-layer expert load imbalance waiting at the post-MoE all-reduce barrier**, NOT ICI bandwidth saturation:

| Trace | Attn `twoshot_all_reduce_tp2` (40 calls) | **MoE `twoshot_all_reduce_tp2` (40 calls)** | MoE / Attn AR Ratio | EP=2 Per-Layer `gmm_v2` Imbalance `sum(max - min)` (40 layers) | `sum_max` vs `sum_min` `gmm_v2` |
|---|---:|---:|---:|---:|---:|
| **`decode_c16` (`bs=16`)** | `100.1 us` (`2.50 us/call`) | **`335.5 us` (`8.39 us/call`)** | **`3.36x`** | **`0.469 ms/step`** (`11.7 us/layer`) | `2.584 ms` vs `2.115 ms` (`1.222x`) |
| **`decode_c64` (`bs=48` in `bs=64`)** | `114.3 us` (`2.86 us/call`) | **`425.5 us` (`10.64 us/call`)** | **`3.72x`** | **`0.620 ms/step`** (`15.5 us/layer`) | `4.861 ms` vs `4.241 ms` (`1.146x`) |
| **`prefill_2k` (`bs=8`)** | `95.5 us` (`2.39 us/call`) | **`200.2–251.1 us` (`5.01–6.28 us/call`)** | **`2.10–2.63x`** | **`0.253 ms/step`** (`6.3 us/layer`) | `1.306 ms` vs `1.053 ms` (`1.240x`) |

- Because the 256 experts are partitioned 128 on `TPU:0` and 128 on `TPU:1`, token-to-expert skew on every layer leaves one rank holding more active experts than the other (up to `37.5–39.9 us` skew on a single layer). The faster rank immediately enters `twoshot_all_reduce_tp2` and spins at the barrier waiting for the slower rank (`~0.24–0.31 ms/step` pure imbalance wait inside MoE AR, plus the slower rank's `gmm_v2` tail!).
- **Net EP=2 accounting in `decode_c16`:** `gmm_v2` saved **`-0.390 ms/step`**, MoE routing/SC-gather cut **`-0.691 ms/step`**, while EP=2 imbalance added **`+0.220 ms/step`** to post-MoE `twoshot_all_reduce_tp2` -> still a **large net win**, AND fixing EP=2 load balance (e.g. interleaved/offline-balanced expert placement across ranks 0 & 1, or overlapping shared expert MLP during the MoE AR barrier) can reclaim `~0.25–0.45 ms/step` (`4.5%–6.0%` of decode step time)!

---

## 5. Static LLO VREG Spill Analysis of Pallas/Mosaic Kernels (Modelled Schedule)

> **Semantics (`get_llo_static_analysis`):** All numbers below describe the compiler's **static, modelled LLO schedule** (`"semantics": "static_modelled_schedule"`), NOT measured runtime hardware counters. LLO debug info was embedded in `decode_c16/TP-0-EP-0_gke-tpu-node.xplane.pb` (`1,917` LLO modules covering ALL compiled decode and prefill buckets); `decode_c64` and `prefill_2k` return `status: UNAVAILABLE, reason: LLO_DATA_ABSENT`. Every query matched `matched_module_count = 1`.

| Kernel (`hlo_instruction_name`) | Active Regime | Static Spill Bytes | Spill / Fill Bundles | Spill Allocs / Total | Peak Live VREG / SREG / VMREG | Total Static Insts | `load_store` Share | Hottest Spilling Bundle & Source (`--mode=source_for_bundle`) | Baseline (`baseline`) Delta |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **`RPAm-p_64-bq_256_128-bkv_1088_1088.10`** | Prefill (`4522...`) | **`20,840,536 B` (`19.88 MiB`)** | **`16,254` / `21,264`** | `5,110 / 5,155` | `67 / 20 / 18` | `116,172` | `45.3%` (`52,677`) | Bundle `22226` -> `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:624` | **Unchanged** (`bkv=512` NOT active) |
| **`RPAm-p_64-bq_64_64-bkv_1088_1088.10`** | Mid-batch RPA | **`5,230,680 B` (`4.99 MiB`)** | **`3,525` / `4,502`** | `1,299 / 1,344` | `69 / 20 / 18` | `31,814` | `43.2%` (`13,728`) | Bundle `6386` -> `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:516` | Unchanged |
| **`RPAm-p_64-bq_32_32-bkv_1088_1088.10`** | `decode_c64` fallback RPA | **`2,625,624 B` (`2.50 MiB`)** | **`1,682` / `1,986`** | `663 / 708` | `65 / 20 / 18` | `18,750` | `43.1%` (`8,072`) | Bundle `4365` (inner loop) | Same `bkv=1088` |
| **`RPAm-p_64-bq_8_8-bkv_1088_1088.10`** | `decode_c16` fallback RPA | **`1,159,256 B` (`1.11 MiB`)** | **`396` / `437`** | `305 / 350` | `65 / 20 / 17` | `9,520` | `46.6%` (`4,432`) | Bundle `3673` -> `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:596` | Unchanged |
| **`RPAd-p_64-bq_1_1-bkv_2112_2112.10`** | All decode buckets (`c16`/`c64`/`bs=8`) | **`1,007,664 B` (`984 KiB`)** | **`338` / `350`** | `258 / 303` | `69 / 20 / 15` | `10,447` | `58.2%` (`6,078`) | Bundle `3565` -> `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:580` | Unchanged (`bkv=2112`) |
| **`fused_conv1d_gdn_per_seq_b1_c64.30`** | Prefill (`4522...`, NEW `c64`) | **`6,025,272 B` (`5.75 MiB`)** | **`3,816` / `4,754`** | `1,485 / 1,561` | `66 / 30 / 18` | `47,181` | `28.8%` (`13,598`) | Bundle `7625` -> `sglang_tpu/attention/pallas/gdn/compute_gdn.py:208` | **`-51.2%` spill bytes** vs `c128` (`11.78 -> 5.75 MiB`), `-48.1%` spill bundles (`7,349 -> 3,816`) |
| **`fused_conv1d_gdn_batched_b8_c1.30`** | **Decode (`decode_c64`)** | **`2,994,328 B` (`2.86 MiB`)** | **`3,070` / `3,136`** | `769 / 862` | `66 / 31 / 18` | `55,428` | `47.3%` (`26,227`) | Bundle `10620` -> `sglang_tpu/attention/pallas/gdn/compute_gdn.py:113` | Unchanged (`2.86 MiB`, `3,070/3,136`) |
| **`fused_conv1d_gdn_batched_b4_c1.30`** | **Decode (`decode_c16`)** | **`1,908,844 B` (`1.82 MiB`)** | **`1,507` / `1,539`** | `493 / 662` | `66 / 30 / 17` | `27,706` | `47.2%` (`13,089`) | Bundle `5299` -> `sglang_tpu/attention/pallas/gdn/compute_gdn.py:28` | Unchanged (`1.82 MiB`, `1,507/1,539`) |
| **`fused_conv1d_gdn_batched_b2_c1.30`** | **Decode (`prefill_2k` `bs=8`)** | **`1,523,800 B` (`1.45 MiB`)** | **`854` / `864`** | `394 / 521` | `64 / 28 / 17` | `14,224` | `47.4%` (`6,740`) | Bundle `2915` -> `sglang_tpu/attention/pallas/gdn/compute_gdn.py:28` | New bucket inspected (`1.45 MiB`) |
| **`fused_conv1d_gdn_batched_b1_c1.30`** | Decode (`b=1` tile) | **`1,306,692 B` (`1.25 MiB`)** | **`352` / `354`** | `336 / 406` | `63 / 28 / 17` | `7,056` | `45.9%` (`3,239`) | Bundle `1594` -> `sglang_tpu/attention/pallas/gdn/compute_gdn.py:113` | Unchanged (`1.25 MiB`) |
| **`_mix_gate.80`** | **Prefill HC fused kernel (NEW)** | **`6,979,588 B` (`6.66 MiB`)** | **`7,483` / `7,582`** | `1,705 / 1,729` | `67 / 22 / 1` | `99,215` | `37.8%` (`37,551`) | Bundle `1866` -> `sglang_tpu/kernels/hc_gated_residual.py:163` | **NEW severe spill (`6.66 MiB`, `7,483/7,582`)** |
| **`_mix_gate.160`** | **Decode HC stage 1 (NEW)** | **`1,028,096 B` (`1004 KiB`)** | **`414` / `420`** | `251 / 256` | `67 / 18 / 1` | `5,350` | `49.9%` (`2,668`) | Bundle `759` -> `sglang_tpu/kernels/hc_gated_residual.py:471` | **NEW moderate spill (`1,004 KiB`, `414/420`)** |
| **`_mix_gate.161`** | **Decode HC stage 2 (NEW)** | **`0 B`** | **`0` / `0`** | `0 / 5` | `66 / 20 / 1` | `4,886` | `39.2%` (`1,914`) | None (`0` spills) | **NEW — zero spills (`0 B`, `0/0`)** |
| **`_combine.80`** | **Decode HC combine (NEW)** | **`0 B`** | **`0` / `0`** | `0 / 2` | `54 / 16 / 2` | `325` | `34.8%` (`113`) | None (`0` spills) | **NEW — zero spills (`0 B`, `0/0`)** |
| `_combine.81` | Decode HC combine tail (2x/step, NEW) | `708,608 B` (`692 KiB`) | `183` / `183` | `173 / 175` | `60 / 16 / 2` | `2,560` | `49.6%` (`1,270`) | Bundle `252` -> `sglang_tpu/kernels/hc_gated_residual.py:928` | NEW (`692 KiB`, `183/183`) |
| **`_combine.159`** | Prefill HC combine tail (1x/step, NEW) | **`1,593,344 B` (`1.52 MiB`)** | **`724` / `1,563`** | `389 / 395` | `67 / 21 / 0` | `12,810` | `36.0%` (`4,608`) | Bundle `168` -> `sglang_tpu/kernels/hc_gated_residual.py:898` | NEW (`1.52 MiB`, `724/1,563`) |
| **`twoshot_all_reduce_tp2.80.bo_vmem_ref`** | All decode buckets (81 calls/step) | **`606,208 B` (`592 KiB`)** | **`233` / `294`** | `148 / 175` | `68 / 16 / 0` | `1,398` | **`57.4%` (`803`)** | `sglang_tpu/kernels/twoshot_all_reduce.py:79` *(note: tiny 122-inst `twoshot_all_reduce_tp2.80` has `0 B`)* | **Unchanged** (`592 KiB`, `233/294`) |
| `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.40.lhs_ref` | `decode_c16` MoE gate+up (`EP=2` `n=512`) | `155,696 B` (`152 KiB`) | `41` / `44` | `50 / 176` | `66 / 25 / 16` | `4,565` | `34.3%` (`1,567`) | Bundle `899` -> `sglang_tpu/moe/pallas/gmm_v2.py:427` | `+148 KiB` (`1 -> 41` spill bundles) from `tn=256->512` |
| `gmm_v2-g_128-m_128-k_512-act_None-n_2048-tm_128-tk_512-tn_2048.40` | `decode_c16` MoE down (`EP=2` `k=512`) | `48 B` | `0` / `0` | `12 / 90` | `66 / 25 / 19` | `3,164` | `28.0%` (`885`) | None (`0` spills) | **Zero spills (`48 B`, `0/0`)** |
| `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.40.lhs_ref` | `decode_c64` MoE gate+up (`EP=2` `n=512`) | `155,696 B` (`152 KiB`) | `41` / `44` | `50 / 176` | `66 / 25 / 16` | `4,565` | `34.3%` (`1,567`) | Bundle `899` -> `sglang_tpu/moe/pallas/gmm_v2.py:427` | `152 KiB` (`41/44` bundles) |
| `gmm_v2-g_128-m_512-k_512-act_None-n_2048-tm_128-tk_512-tn_2048.40` | `decode_c64` MoE down (`EP=2` `k=512`) | `48 B` | `0` / `0` | `12 / 90` | `66 / 25 / 19` | `3,164` | `28.0%` (`885`) | None (`0` spills) | **Zero spills (`48 B`, `0/0`)** |
| `gmm_v2-g_128-m_16384-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.40.lhs_ref` | Prefill MoE gate+up (`EP=2` `n=512`) | `155,696 B` (`152 KiB`) | `41` / `44` | `50 / 176` | `66 / 25 / 16` | `4,565` | `34.3%` (`1,567`) | Bundle `899` -> `sglang_tpu/moe/pallas/gmm_v2.py:427` | `152 KiB` (`41/44` bundles) |
| `gmm_v2-g_128-m_16384-k_512-act_None-n_2048-tm_128-tk_512-tn_2048.40` | Prefill MoE down (`EP=2` `k=512`) | `48 B` | `0` / `0` | `12 / 100` | `66 / 22 / 19` | `3,186` | `28.2%` (`897`) | None (`0` spills) | **Zero spills (`48 B`, `0/0`)** |

**Key Static LLO Takeaways:**
1. **`SGLANG_TPU_FORCE_RPA_PREFILL_BKV=512` did NOT take effect:** `RPAm-p_64-bq_256_128-bkv_1088_1088.10` still spills **`19.88 MiB` (`16,254/21,264` spill/fill bundles, `45.3%` `load_store`)** at `ragged_paged_attention_v3.py:624`, and `RPAd-p_64-bq_1_1-bkv_2112_2112.10` still spills **`984 KiB` (`338/350` bundles, `58.2%` `load_store`)** at `:580`.
2. **GDN prefill `c128 -> c64` cut static spills in half (`-51.2%`):** `fused_conv1d_gdn_per_seq_b1_c64.30` dropped from `11.78 MiB` (`7,349/9,896`) to **`5.75 MiB` (`3,816/4,754`)** at `compute_gdn.py:208`. However, **GDN decode kernels are unchanged and heavily spilling**: `b8_c1` (`decode_c64`, **`11.16%` of step!**) spills **`2.86 MiB` (`3,070/3,136` bundles, `47.3%` `load_store`)** at `compute_gdn.py:113`, and `b4_c1` (`decode_c16`, **`8.32%` of step!**) spills **`1.82 MiB` (`1,507/1,539` bundles, `47.2%` `load_store`)** at `compute_gdn.py:28`.
3. **New fused HyperConnection Pallas kernels (`hc_gated_residual.py`) have mixed spill hygiene:** `_combine.80` (`0 B`) and decode stage-2 `_mix_gate.161` (`0 B`) are spotless, **but prefill `_mix_gate.80` spills `6.66 MiB` (`7,483/7,582` bundles, `hc_gated_residual.py:163`)**, `_combine.159` spills `1.52 MiB` (`:898`), and decode stage-1 `_mix_gate.160` spills `1,004 KiB` (`414/420`, `:471`, `49.9%` `load_store`).
4. **EP=2 `gmm_v2` (`tn=512`) introduced minor gate+up spills (`152 KiB`, `41/44` bundles at `gmm_v2.py:427`)** vs `4 KiB` (`1/1`) at `tn=256`, while `gmm_v2` down (`act_None`) remains **zero-spill (`48 B`, `0/0`)**.
5. **`twoshot_all_reduce_tp2.80.bo_vmem_ref`** remains unchanged at **`592 KiB` (`233/294` bundles, `57.4%` `load_store`)**.

---

## 6. Ranked Remaining Bottlenecks & Actionable Optimization Levers (Inferred from Measured Shares)

### 6.1 Ranked for High-Batch Decode (`decode_c64` — `step[DECODE bs=48]` in `bs=64` bucket, `10.124 ms` active / `10.297 ms` wall)

| Rank | Lever Kind | Share (`decode_c64`) | Time (`ms/step`) | Target / Trace Name | Evidence & Next Action |
|---:|---|---:|---:|---|---|
| **1** | `kernel-block` | **`44.58%`** (`41.14%` in `c16`) | **`4.514 ms`** (`2.320 ms` `c16`) | MoE Routed Expert GEMMs (`gmm_v2-g_128-m_512-...`) | **Weight quantization (FP8/INT8 W8A8/W8A16) + tile/spill tune (`tn=512` `41/44` spills):** With `EP=2` active and `gmm_v2` at `27.36%` chip HBM BW / `9.18%` MXU, BF16 expert weights (`30.0 GiB/core`) dominate decode latency. Quantizing routed MoE weights to FP8 halves HBM weight traffic (directly targeting `~45%` of decode time!), and fixing the `152 KiB` (`41/44` bundles) spill at `gmm_v2.py:427` cleans up `tn=512`. *(Kernel files live in server container image; no local copy / live server for `introspect_kernel.py`, so `source_file` omitted.)* |
| **2** | `kernel-block` | **`11.16%`** (`16.68%` total GDN; `8.32%` in `c16`) | **`1.130 ms`** (`1.689 ms` total) | `fused_conv1d_gdn_batched_b8_c1` (`b4_c1` in `c16`) | **Eliminate VREG spills in `compute_gdn.py:28,113`:** Static LLO shows `2.86 MiB` spills (`3,070/3,136` bundles, `47.3%` `load_store`) in `b8_c1` and `1.82 MiB` (`1,507/1,539`, `47.2%` `load_store`) in `b4_c1`. Now the **#2 single kernel in decode** (`11.16%` of `decode_c64`!). Reducing live VREG pressure (splitting state/conv accumulators or reducing unroll in `compute_gdn.py:28,113`) directly accelerates all 30 linear-attention layers. |
| **3** | `kernel-block` | **`8.37%`** (`7.18%` in `c16`, `13.28%` in `bs=8`) | **`0.847 ms`** (`0.405 ms` `c16`) | MoE Routing, Top-k Sort & Dense Permute (`fused_moe_op.py:448..1169`, `topk.py:1134`) | **Fuse dense permute & top-k routing:** Although `SC_GATHER_MIN_ROWS=1024` cut routing by `-63%` in `c16`, dense permute (`fused_moe_op.py:448,462,467,490,1169`) + `topk.py:1134` (`sort_prefixfusion`) still cost `0.847 ms` (`8.37%`) in `decode_c64` (`0.405 ms` in `c16`). Fuse top-k + index-table build + dense gather/unpermute into a single VMEM Pallas kernel. |
| **4** | `kernel-block` | **`6.19%`** (`6.81%` in `c16`, `11.36%` in `bs=8`) | **`0.627 ms`** (`0.384 ms` `c16`) | Fused HC Pallas `_mix_gate` (`5.50%`) + `_combine` (`0.58%`) | **Fuse 2-stage decode `_mix_gate` (`160 -> 80` calls) & fix `hc_gated_residual.py:471` / `:163` VREG spills:** Decode runs 2 separate `_mix_gate` kernels per sublayer (`160` launches/step) with `1,004 KiB` spills (`414/420`, `49.9%` `load_store`) in stage 1 (`:471`), and prefill `_mix_gate.80` has `6.66 MiB` (`7,483/7,582`) spills (`:163`). Merging stages 1+2 and fixing spills cuts launch overhead + HBM/VMEM traffic (and removing `8->16` padding helps low-batch `bs=8`). |
| **5** | `load-imbalance` | **`5.43%`** (`7.83%` in `c16`, `6.99%` in `bs=8`) | **`0.550 ms`** (`0.442 ms` `c16`) | Post-MoE `twoshot_all_reduce_tp2` (`425.5 us` MoE AR vs `114.3 us` Attn AR) | **Mitigate EP=2 per-layer expert load imbalance & fix `twoshot_all_reduce.py:79` spills:** Per-layer EP=2 `gmm_v2` skew (`0.620 ms/step` `sum(max-min)` in `c64`; `0.469 ms/step` in `c16`) inflates post-MoE `twoshot_all_reduce_tp2` by `3.4x–3.7x` over post-Attn AR, plus `twoshot_all_reduce_tp2.80.bo_vmem_ref` still spills `592 KiB` (`233/294`, `57.4%` `load_store`). Use offline popularity-balanced expert-to-rank assignment (EPLB/interleaved placement) and fix `twoshot_all_reduce.py:79` spills. |
| **6** | `kernel-block` | **`5.11%`** RPA + **`1.02%`** `fp4_kv_exact` (`9.35%` total QSA; `3.26%+2.34%` in `c16`) | **`0.518 ms` + `0.104 ms`** (`0.184 + 0.132 ms` `c16`) | `RPAd-p_64-bq_1_1-bkv_2112_2112` + `fp4_kv_exact.py:39` | **Tune RPA `bkv` (`2112 -> 256/512`, fix `FORCE_RPA_PREFILL_BKV=512` wiring) & bypass `fp4_kv_exact.py` in BF16:** `RPAd` still uses `bkv=2112` with `984 KiB` spills (`58.2%` `load_store`, `ragged_paged_attention_v3.py:580`), `RPAm` still uses `bkv=1088` (`19.88 MiB` spills), and `fp4_kv_exact.py` wastes **`0.132 ms` (`2.34%`)** in `decode_c16` and **`0.104 ms` (`1.02%`)** in `decode_c64` on BF16 KV caches! Bypassing `fp4_kv_exact.py` in BF16 is an immediate free win. |
| **7** | `other` | **`4.27%`** (`3.57%` samp + `0.70%` AG; `4.43%` in `c16`) | **`0.432 ms`** (`0.250 ms` `c16`) | Logits & Sampling (`tt_jit_mm`, `all_gather`, `tt_jit_to_copy`, `tt_jit_argmax`) | **TP-sharded local argmax/top-k before tiny `[bs, 2]` gather:** Eliminates the `[64, 248320]` all-gather (`0.071 ms`) and full-vocab BF16->FP32 cast (`0.109 ms`) + reduces argmax work by 2x (`~0.20 ms/step` savings in `c64`). |
| **8** | `recompilation-padding` / `host-critical-path` | **`25%` batch pad (`c64`)**; **`17.88%` host gap (`bs=8`)** | `~0.957 ms` host gap (`bs=8`) | `decode_c64` (`bs=48` in `bs=64`) & `prefill_2k` (`bs=8` 17-mod batch prep + host dispatch) | At `bs=8` (`4.396 ms` device active), host dispatch (`~2.7–2.9 ms`) + 17 standalone tiny batch-prep modules (`0.101 ms`) create a **`0.957 ms` (`17.88%`) host-critical-path idle gap** on `TPU:0` (`duty_cycle` drops to `82.1%`). Consolidating the 13 small batch-prep modules (`arange`, `lt`, `clamp`, `sub`, `where`, `bitwise_and`, `fill_`, `index`, `index_put_`, `index_copy`) into the compiled step graph cuts host launch overhead and protects low-batch decode latency. |

### 6.2 Structural Prefill Follow-Ups (Inferred from Prefill Module `(4522249813755766232)` HLO + `decode_c16` LLO — Runtime Re-Capture Required)

1. **Fix `SGLANG_TPU_FORCE_RPA_PREFILL_BKV=512` wiring** — `RPAm-p_64-bq_256_128-bkv_1088_1088` is still compiled with `bkv=1088` and `19.88 MiB` (`16,254/21,264`) VREG spills.
2. **Eliminate `6.66 MiB` (`7,483/7,582`) VREG spills in prefill `_mix_gate.80`** (`hc_gated_residual.py:163`) and `1.52 MiB` in `_combine.159` (`:898`).
3. **Vectorize `compute_ngram_ids` (`qwen4_exp.py:943`)** — still emits **`6,608` unrolled `u32[128,1,3]` slice ops** in `(4522249813755766232)`.
4. **Re-capture `prefill_2k` during active `step[EXTEND]` steps** so post-opt prefill step time and op shares can be measured empirically against the `94.92 ms` baseline.

---

## 7. Top-30 HLO & Custom-Call Ops, Provenance, Fusions, and Verbatim Call Shapes (Measured)

> **Source attribution note:** All custom-call traces carry TorchTPU's internal wrapper (`/usr/local/lib/python3.12/site-packages/torch_tpu/_internal/pallas/pallas.py:1381` / `:939`) in their stack; the `Source` column below reports the innermost SGLang dispatcher/kernel frame replacing it. Kernel source files live inside the server container image (`/sgl-workspace/sglang/...`) and are not present on this local macOS host (no live server job was provided for `introspect_kernel.py`), so `source_file` is omitted from machine JSON rows.

### 7.1 `tp2-bf16-xprof-opt decode_c16` — Top 30 HLO Ops + All Pallas Custom-Call Families (`total_self_time_ms_all_records = 50.980 ms`)

| # | Trace Name | HLO Op | Category | Total Self (ms) | Share (%) | Occ | Per-Call (us) | Source (Dispatcher/Site) | Fusion / Fused With |
|---:|---|---|---|---:|---:|---:|---:|---|---|
| 1 | `fusion` | `fusion` | convolution fusion | 1.751 | 2.89% | 10 | 175.14 | `empty in trace` | `fusion` (fusion, convolution) |
| 2 | `gmm_v2-g_128-m_128-k_512-act_None-n_2048-tm_128-tk_512-tn_2048.40` | `custom-call` | custom-call | 0.480 | 0.79% | 9 | 53.34 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 3 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.54.lhs_ref` | `custom-call` | custom-call | 0.422 | 0.70% | 9 | 46.86 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 4 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.40.lhs_ref` | `custom-call` | custom-call | 0.382 | 0.63% | 9 | 42.45 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 5 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.71.lhs_ref` | `custom-call` | custom-call | 0.379 | 0.63% | 9 | 42.06 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 6 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.69.lhs_ref` | `custom-call` | custom-call | 0.360 | 0.60% | 9 | 40.01 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 7 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.76.lhs_ref` | `custom-call` | custom-call | 0.360 | 0.59% | 9 | 39.95 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 8 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.70.lhs_ref` | `custom-call` | custom-call | 0.358 | 0.59% | 9 | 39.73 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 9 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.72.lhs_ref` | `custom-call` | custom-call | 0.351 | 0.58% | 9 | 39.02 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 10 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.73.lhs_ref` | `custom-call` | custom-call | 0.347 | 0.57% | 9 | 38.52 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 11 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.67.lhs_ref` | `custom-call` | custom-call | 0.347 | 0.57% | 9 | 38.50 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 12 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.79.lhs_ref` | `custom-call` | custom-call | 0.346 | 0.57% | 9 | 38.41 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 13 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.68.lhs_ref` | `custom-call` | custom-call | 0.343 | 0.57% | 9 | 38.13 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 14 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.42.lhs_ref` | `custom-call` | custom-call | 0.333 | 0.55% | 9 | 37.01 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 15 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.60.lhs_ref` | `custom-call` | custom-call | 0.325 | 0.54% | 9 | 36.11 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 16 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.43.lhs_ref` | `custom-call` | custom-call | 0.324 | 0.53% | 9 | 35.96 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 17 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.48.lhs_ref` | `custom-call` | custom-call | 0.324 | 0.53% | 9 | 35.96 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 18 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.44.lhs_ref` | `custom-call` | custom-call | 0.322 | 0.53% | 9 | 35.80 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 19 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.65.lhs_ref` | `custom-call` | custom-call | 0.322 | 0.53% | 9 | 35.75 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 20 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.53.lhs_ref` | `custom-call` | custom-call | 0.318 | 0.53% | 9 | 35.37 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 21 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.59.lhs_ref` | `custom-call` | custom-call | 0.314 | 0.52% | 9 | 34.88 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 22 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.55.lhs_ref` | `custom-call` | custom-call | 0.312 | 0.52% | 9 | 34.72 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 23 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.56.lhs_ref` | `custom-call` | custom-call | 0.310 | 0.51% | 9 | 34.42 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 24 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.66.lhs_ref` | `custom-call` | custom-call | 0.310 | 0.51% | 9 | 34.40 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 25 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.75.lhs_ref` | `custom-call` | custom-call | 0.309 | 0.51% | 9 | 34.34 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 26 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.74.lhs_ref` | `custom-call` | custom-call | 0.307 | 0.51% | 9 | 34.16 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 27 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.46.lhs_ref` | `custom-call` | custom-call | 0.301 | 0.50% | 9 | 33.49 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 28 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.41.lhs_ref` | `custom-call` | custom-call | 0.297 | 0.49% | 9 | 33.03 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 29 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.47.lhs_ref` | `custom-call` | custom-call | 0.294 | 0.49% | 9 | 32.61 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 30 | `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.58.lhs_ref` | `custom-call` | custom-call | 0.291 | 0.48% | 9 | 32.32 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 31 | `fused_conv1d_gdn_batched_b4_c1.30` | `custom-call` | custom-call | 0.172 | 0.28% | 9 | 19.07 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | None (`null`) |
| 32 | `RPAd-p_64-bq_1_1-bkv_2112_2112.10` | `custom-call` | custom-call | 0.163 | 0.27% | 9 | 18.11 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |
| 33 | `twoshot_all_reduce_tp2.83.bo_vmem_ref` | `custom-call` | custom-call | 0.148 | 0.25% | 9 | 16.48 | `sglang_tpu/kernels/twoshot_all_reduce.py:106` | None (`null`) |
| 34 | `_mix_gate.221` | `custom-call` | custom-call | 0.070 | 0.12% | 9 | 7.76 | `sglang_tpu/kernels/hc_gated_residual.py:778` | None (`null`) |
| 35 | `_combine.93.x_vmem_ref` | `custom-call` | custom-call | 0.060 | 0.10% | 9 | 6.67 | `sglang_tpu/kernels/hc_gated_residual.py:988` | None (`null`) |
| 36 | `_mix_gate.188` | `custom-call` | custom-call | 0.049 | 0.08% | 9 | 5.39 | `sglang_tpu/kernels/hc_gated_residual.py:713` | None (`null`) |
| 37 | `RPAm-p_64-bq_8_8-bkv_1088_1088.10` | `custom-call` | custom-call | 0.008 | 0.01% | 9 | 0.91 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |

#### `decode_c16` Custom-Call Shapes (Verbatim HLO with Layouts)

| Custom-Call Family (Representative) | Per-Call (us) | Dispatcher Source | Operands (verbatim with layout) | Outputs (verbatim with layout) |
|---|---:|---|---|---|
| `gmm_v2-g_128-m_128-k_512-act_None-n_2048-tm_128-tk_512-tn_2048.40` | 53.34 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[128]{0:T(128)}`; `s32[1]{0:T(128)}`; `bf16[128,512]{1,0:T(8,128)(2,1)}`; `bf16[128,512,2048]{2,1,0:T(8,128)(2,1)}` | `bf16[128,2048]{1,0:T(16,128)(2,1)}` |
| `gmm_v2-g_128-m_128-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.54.lhs_ref` | 46.86 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[128]{0:T(128)}`; `s32[1]{0:T(128)}`; `bf16[128,2048]{1,0:T(8,128)(2,1)}`; `bf16[128,2048,1024]{2,1,0:T(8,128)(2,1)}` | `bf16[128,512]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.30` | 19.07 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | `s32[161]{0:T(256)S(1)}`; `bf16[16,1,4096]{2,1,0:T(2,128)(2,1)S(1)}`; `bf16[16,1,128]{2,1,0:T(2,128)(2,1)S(1)}`; `bf16[16,1,128]{2,1,0:T(2,128)(2,1)S(1)}`; `f32[242,3,1,4096]{3,2,1,0:T(1,128)}`; `f32[242,16,128,128]{3,2,1,0:T(8,128)}`; `bf16[16,16,128]{2,1,0:T(8,128)(2,1)S(1)}`; `f32[4,1,4096]{2,1,0:T(1,128)S(1)}`; `f32[16]{0:T(128)S(1)}`; `bf16[16]{0:T(256)(128)(2,1)S(1)}` | `bf16[16,16,128]{2,1,0:T(8,128)(2,1)S(1)}`; `f32[242,3,1,4096]{3,2,1,0:T(1,128)}`; `f32[242,16,128,128]{3,2,1,0:T(8,128)}` |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.10` | 18.11 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[16]{0:T(128)}`; `s32[528]{0:T(1024)}`; `s32[17]{0:T(128)}`; `s32[17]{0:T(128)}`; `s32[1]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,16,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `s32[2112,256]{1,0:T(8,128)}` | `bf16[1,16,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `twoshot_all_reduce_tp2.83.bo_vmem_ref` | 16.48 | `sglang_tpu/kernels/twoshot_all_reduce.py:106` | `bf16[16,2048]{1,0:T(8,128)(2,1)S(1)}` | `bf16[16,2048]{1,0:T(8,128)(2,1)S(1)}` |
| `_mix_gate.221` | 7.76 | `sglang_tpu/kernels/hc_gated_residual.py:778` | `f32[1,16,256]{2,1,0:T(8,128)S(1)}`; `f32[1,16,4]{2,1,0:T(8,128)S(1)}`; `bf16[16,8192]{1,0:T(8,128)(2,1)S(1)}`; `bf16[8192,256]{1,0:T(8,128)(2,1)S(1)}` | `bf16[16,2048]{1,0:T(16,128)(2,1)S(1)}`; `bf16[16,4]{1,0:T(8,128)(2,1)S(1)}` |
| `_combine.93.x_vmem_ref` | 6.67 | `sglang_tpu/kernels/hc_gated_residual.py:988` | `bf16[16,8192]{1,0:T(8,128)(2,1)S(1)}`; `bf16[16,2048]{1,0:T(8,128)(2,1)S(1)}`; `bf16[16,4]{1,0:T(8,128)(2,1)S(1)}` | `bf16[16,8192]{1,0:T(8,128)(2,1)S(1)}` |
| `_mix_gate.188` | 5.39 | `sglang_tpu/kernels/hc_gated_residual.py:713` | `bf16[16,8192]{1,0:T(8,128)(2,1)S(1)}`; `f32[1,8192]{1,0:T(1,128)S(1)}`; `bf16[260,8192]{1,0:T(8,128)(2,1)S(1)}` | `bf16[16,8192]{1,0:T(8,128)(2,1)S(1)}`; `f32[1,16,256]{2,1,0:T(8,128)S(1)}`; `f32[1,16,4]{2,1,0:T(8,128)S(1)}` |
| `RPAm-p_64-bq_8_8-bkv_1088_1088.10` | 0.91 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[16]{0:T(128)}`; `s32[528]{0:T(1024)}`; `s32[17]{0:T(128)}`; `s32[17]{0:T(128)}`; `s32[1]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,16,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `s32[1088,256]{1,0:T(8,128)}` | `bf16[1,16,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

### 7.2 `tp2-bf16-xprof-opt decode_c64` (`step[DECODE bs=48]` in `bs=64` bucket) — Top 30 HLO Ops + All Pallas Custom-Call Families (`total_self_time_ms_all_records = 91.606 ms`)

| # | Trace Name | HLO Op | Category | Total Self (ms) | Share (%) | Occ | Per-Call (us) | Source (Dispatcher/Site) | Fusion / Fused With |
|---:|---|---|---|---:|---:|---:|---:|---|---|
| 1 | `fusion` | `fusion` | convolution fusion | 1.951 | 1.84% | 10 | 195.13 | `empty in trace` | `fusion` (fusion, convolution) |
| 2 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.40.lhs_ref` | `custom-call` | custom-call | 0.902 | 0.85% | 9 | 100.24 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 3 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.54.lhs_ref` | `custom-call` | custom-call | 0.768 | 0.73% | 9 | 85.39 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 4 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.79.lhs_ref` | `custom-call` | custom-call | 0.755 | 0.71% | 9 | 83.89 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 5 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.69.lhs_ref` | `custom-call` | custom-call | 0.736 | 0.69% | 9 | 81.78 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 6 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.76.lhs_ref` | `custom-call` | custom-call | 0.683 | 0.64% | 9 | 75.91 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 7 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.42.lhs_ref` | `custom-call` | custom-call | 0.676 | 0.64% | 9 | 75.14 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 8 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.58.lhs_ref` | `custom-call` | custom-call | 0.671 | 0.63% | 9 | 74.53 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 9 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.75.lhs_ref` | `custom-call` | custom-call | 0.670 | 0.63% | 9 | 74.50 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 10 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.70.lhs_ref` | `custom-call` | custom-call | 0.667 | 0.63% | 9 | 74.11 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 11 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.66.lhs_ref` | `custom-call` | custom-call | 0.661 | 0.62% | 9 | 73.45 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 12 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.53.lhs_ref` | `custom-call` | custom-call | 0.653 | 0.62% | 9 | 72.54 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 13 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.78.lhs_ref` | `custom-call` | custom-call | 0.644 | 0.61% | 9 | 71.61 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 14 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.62.lhs_ref` | `custom-call` | custom-call | 0.639 | 0.60% | 9 | 71.01 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 15 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.63.lhs_ref` | `custom-call` | custom-call | 0.635 | 0.60% | 9 | 70.52 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 16 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.52.lhs_ref` | `custom-call` | custom-call | 0.634 | 0.60% | 9 | 70.42 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 17 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.44.lhs_ref` | `custom-call` | custom-call | 0.633 | 0.60% | 9 | 70.33 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 18 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.43.lhs_ref` | `custom-call` | custom-call | 0.632 | 0.60% | 9 | 70.21 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 19 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.73.lhs_ref` | `custom-call` | custom-call | 0.629 | 0.59% | 9 | 69.92 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 20 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.77.lhs_ref` | `custom-call` | custom-call | 0.629 | 0.59% | 9 | 69.91 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 21 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.61.lhs_ref` | `custom-call` | custom-call | 0.623 | 0.59% | 9 | 69.27 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 22 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.51.lhs_ref` | `custom-call` | custom-call | 0.619 | 0.58% | 9 | 68.75 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 23 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.65.lhs_ref` | `custom-call` | custom-call | 0.617 | 0.58% | 9 | 68.52 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 24 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.41.lhs_ref` | `custom-call` | custom-call | 0.616 | 0.58% | 9 | 68.43 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 25 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.71.lhs_ref` | `custom-call` | custom-call | 0.613 | 0.58% | 9 | 68.15 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 26 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.74.lhs_ref` | `custom-call` | custom-call | 0.611 | 0.58% | 9 | 67.90 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 27 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.57.lhs_ref` | `custom-call` | custom-call | 0.603 | 0.57% | 9 | 67.00 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 28 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.56.lhs_ref` | `custom-call` | custom-call | 0.601 | 0.57% | 9 | 66.79 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 29 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.48.lhs_ref` | `custom-call` | custom-call | 0.601 | 0.57% | 9 | 66.74 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 30 | `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.68.lhs_ref` | `custom-call` | custom-call | 0.594 | 0.56% | 9 | 66.00 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 31 | `gmm_v2-g_128-m_512-k_512-act_None-n_2048-tm_128-tk_512-tn_2048.54` | `custom-call` | custom-call | 0.473 | 0.45% | 9 | 52.50 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 32 | `RPAd-p_64-bq_1_1-bkv_2112_2112.15` | `custom-call` | custom-call | 0.458 | 0.43% | 9 | 50.87 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |
| 33 | `fused_conv1d_gdn_batched_b8_c1.30` | `custom-call` | custom-call | 0.369 | 0.35% | 9 | 40.96 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | None (`null`) |
| 34 | `twoshot_all_reduce_tp2.147.bo_vmem_ref` | `custom-call` | custom-call | 0.195 | 0.18% | 9 | 21.64 | `sglang_tpu/kernels/twoshot_all_reduce.py:106` | None (`null`) |
| 35 | `_mix_gate.188` | `custom-call` | custom-call | 0.081 | 0.08% | 9 | 8.95 | `sglang_tpu/kernels/hc_gated_residual.py:713` | None (`null`) |
| 36 | `_mix_gate.189` | `custom-call` | custom-call | 0.062 | 0.06% | 9 | 6.93 | `sglang_tpu/kernels/hc_gated_residual.py:778` | None (`null`) |
| 37 | `RPAm-p_64-bq_32_32-bkv_1088_1088.10` | `custom-call` | custom-call | 0.009 | 0.01% | 9 | 1.02 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |
| 38 | `_combine.159` | `custom-call` | custom-call | 0.007 | 0.01% | 9 | 0.75 | `sglang_tpu/kernels/hc_gated_residual.py:988` | None (`null`) |

#### `decode_c64` Custom-Call Shapes (Verbatim HLO with Layouts)

| Custom-Call Family (Representative) | Per-Call (us) | Dispatcher Source | Operands (verbatim with layout) | Outputs (verbatim with layout) |
|---|---:|---|---|---|
| `gmm_v2-g_128-m_512-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.40.lhs_ref` | 100.24 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[128]{0:T(128)}`; `s32[1]{0:T(128)}`; `bf16[512,2048]{1,0:T(8,128)(2,1)}`; `bf16[128,2048,1024]{2,1,0:T(8,128)(2,1)}` | `bf16[512,512]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_128-m_512-k_512-act_None-n_2048-tm_128-tk_512-tn_2048.54` | 52.50 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[128]{0:T(128)}`; `s32[1]{0:T(128)}`; `bf16[512,512]{1,0:T(8,128)(2,1)}`; `bf16[128,512,2048]{2,1,0:T(8,128)(2,1)}` | `bf16[512,2048]{1,0:T(16,128)(2,1)}` |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.15` | 50.87 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[64]{0:T(128)}`; `s32[2112]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[65]{0:T(128)}`; `s32[1]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,64,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[64,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `s32[2112,256]{1,0:T(8,128)}` | `bf16[1,64,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b8_c1.30` | 40.96 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | `s32[641]{0:T(1024)S(1)}`; `bf16[64,1,4096]{2,1,0:T(2,128)(2,1)S(1)}`; `bf16[64,1,128]{2,1,0:T(2,128)(2,1)S(1)}`; `bf16[64,1,128]{2,1,0:T(2,128)(2,1)S(1)}`; `f32[242,3,1,4096]{3,2,1,0:T(1,128)}`; `f32[242,16,128,128]{3,2,1,0:T(8,128)}`; `bf16[64,16,128]{2,1,0:T(8,128)(2,1)S(1)}`; `f32[4,1,4096]{2,1,0:T(1,128)S(1)}`; `f32[16]{0:T(128)S(1)}`; `bf16[16]{0:T(256)(128)(2,1)S(1)}` | `bf16[64,16,128]{2,1,0:T(8,128)(2,1)S(1)}`; `f32[242,3,1,4096]{3,2,1,0:T(1,128)}`; `f32[242,16,128,128]{3,2,1,0:T(8,128)}` |
| `twoshot_all_reduce_tp2.147.bo_vmem_ref` | 21.64 | `sglang_tpu/kernels/twoshot_all_reduce.py:106` | `bf16[64,2048]{1,0:T(8,128)(2,1)S(1)}` | `bf16[64,2048]{1,0:T(8,128)(2,1)S(1)}` |
| `_mix_gate.188` | 8.95 | `sglang_tpu/kernels/hc_gated_residual.py:713` | `bf16[64,8192]{1,0:T(8,128)(2,1)S(1)}`; `f32[1,8192]{1,0:T(1,128)S(1)}`; `bf16[260,8192]{1,0:T(8,128)(2,1)S(1)}` | `bf16[64,8192]{1,0:T(8,128)(2,1)S(1)}`; `f32[1,64,256]{2,1,0:T(8,128)S(1)}`; `f32[1,64,4]{2,1,0:T(8,128)S(1)}` |
| `_mix_gate.189` | 6.93 | `sglang_tpu/kernels/hc_gated_residual.py:778` | `f32[1,64,256]{2,1,0:T(8,128)S(1)}`; `f32[1,64,4]{2,1,0:T(8,128)S(1)}`; `bf16[64,8192]{1,0:T(8,128)(2,1)S(1)}`; `bf16[8192,256]{1,0:T(8,128)(2,1)S(1)}` | `bf16[64,2048]{1,0:T(16,128)(2,1)S(1)}`; `bf16[64,4]{1,0:T(8,128)(2,1)S(1)}` |
| `RPAm-p_64-bq_32_32-bkv_1088_1088.10` | 1.02 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[64]{0:T(128)}`; `s32[2112]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[65]{0:T(128)}`; `s32[1]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,64,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[64,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `s32[1088,256]{1,0:T(8,128)}` | `bf16[1,64,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `_combine.159` | 0.75 | `sglang_tpu/kernels/hc_gated_residual.py:988` | `bf16[64,8192]{1,0:T(8,128)(2,1)S(1)}`; `bf16[64,2048]{1,0:T(8,128)(2,1)S(1)}`; `bf16[64,4]{1,0:T(8,128)(2,1)S(1)}` | `bf16[64,8192]{1,0:T(16,128)(2,1)S(1)}` |

### 7.3 `tp2-bf16-xprof-opt prefill_2k` (`1.024 ms EXTEND tail + 5x step[DECODE bs=8]`) — Top 30 HLO Ops + All Pallas Custom-Call Families (`total_self_time_ms_all_records = 45.827 ms`)

| # | Trace Name | HLO Op | Category | Total Self (ms) | Share (%) | Occ | Per-Call (us) | Source (Dispatcher/Site) | Fusion / Fused With |
|---:|---|---|---|---:|---:|---:|---:|---|---|
| 1 | `fusion` | `fusion` | convolution fusion | 1.546 | 2.42% | 10 | 154.59 | `empty in trace` | `fusion` (fusion, convolution) |
| 2 | `fusion` | `fusion` | convolution fusion | 0.415 | 0.65% | 2 | 207.39 | `empty in trace` | `fusion` (fusion, convolution) |
| 3 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.54.lhs_ref` | `custom-call` | custom-call | 0.238 | 0.37% | 10 | 23.85 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 4 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.48.lhs_ref` | `custom-call` | custom-call | 0.227 | 0.35% | 10 | 22.68 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 5 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.44.lhs_ref` | `custom-call` | custom-call | 0.216 | 0.34% | 10 | 21.58 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 6 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.47.lhs_ref` | `custom-call` | custom-call | 0.213 | 0.33% | 10 | 21.34 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 7 | `iota_reduce_fusion` | `fusion` | loop fusion | 0.213 | 0.33% | 2 | 106.69 | `empty in trace` | `iota_reduce_fusion` (iota, constant, reduce, compare, select) |
| 8 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.42.lhs_ref` | `custom-call` | custom-call | 0.206 | 0.32% | 10 | 20.59 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 9 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.55.lhs_ref` | `custom-call` | custom-call | 0.203 | 0.32% | 10 | 20.35 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 10 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.50.lhs_ref` | `custom-call` | custom-call | 0.203 | 0.32% | 10 | 20.34 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 11 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.43.lhs_ref` | `custom-call` | custom-call | 0.201 | 0.31% | 10 | 20.09 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 12 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.40.lhs_ref` | `custom-call` | custom-call | 0.199 | 0.31% | 10 | 19.94 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 13 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.56.lhs_ref` | `custom-call` | custom-call | 0.198 | 0.31% | 10 | 19.77 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 14 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.60.lhs_ref` | `custom-call` | custom-call | 0.192 | 0.30% | 10 | 19.23 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 15 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.46.lhs_ref` | `custom-call` | custom-call | 0.190 | 0.30% | 10 | 19.00 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 16 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.67.lhs_ref` | `custom-call` | custom-call | 0.187 | 0.29% | 10 | 18.69 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 17 | `copy.1` | `copy` | data formatting | 0.187 | 0.29% | 2 | 93.32 | `empty in trace` | None (`null`) |
| 18 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.59.lhs_ref` | `custom-call` | custom-call | 0.184 | 0.29% | 10 | 18.42 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 19 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.58.lhs_ref` | `custom-call` | custom-call | 0.184 | 0.29% | 10 | 18.38 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 20 | `all-gather.2.cloned.1.call-done` | `call-done` | async-done | 0.182 | 0.28% | 2 | 91.15 | `empty in trace` | None (`null`) |
| 21 | `sparse-core-data-format-call.cloned.1.call-done` | `call-done` | async-done | 0.182 | 0.28% | 2 | 90.85 | `empty in trace` | None (`null`) |
| 22 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.45.lhs_ref` | `custom-call` | custom-call | 0.181 | 0.28% | 10 | 18.07 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 23 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.71.lhs_ref` | `custom-call` | custom-call | 0.180 | 0.28% | 10 | 17.98 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 24 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.41.lhs_ref` | `custom-call` | custom-call | 0.180 | 0.28% | 10 | 17.96 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 25 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.57.lhs_ref` | `custom-call` | custom-call | 0.179 | 0.28% | 10 | 17.91 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 26 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.70.lhs_ref` | `custom-call` | custom-call | 0.177 | 0.28% | 10 | 17.69 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 27 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.69.lhs_ref` | `custom-call` | custom-call | 0.177 | 0.28% | 10 | 17.65 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 28 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.61.lhs_ref` | `custom-call` | custom-call | 0.176 | 0.27% | 10 | 17.58 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 29 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.51.lhs_ref` | `custom-call` | custom-call | 0.176 | 0.27% | 10 | 17.56 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 30 | `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.65.lhs_ref` | `custom-call` | custom-call | 0.174 | 0.27% | 10 | 17.38 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 31 | `gmm_v2-g_128-m_64-k_512-act_None-n_2048-tm_64-tk_512-tn_2048.40` | `custom-call` | custom-call | 0.162 | 0.25% | 10 | 16.22 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 32 | `fused_conv1d_gdn_batched_b2_c1.35` | `custom-call` | custom-call | 0.135 | 0.21% | 10 | 13.54 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | None (`null`) |
| 33 | `RPAd-p_64-bq_1_1-bkv_2112_2112.10` | `custom-call` | custom-call | 0.132 | 0.21% | 10 | 13.21 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |
| 34 | `twoshot_all_reduce_tp2.107` | `custom-call` | custom-call | 0.103 | 0.16% | 10 | 10.27 | `sglang_tpu/kernels/twoshot_all_reduce.py:106` | None (`null`) |
| 35 | `_mix_gate.160` | `custom-call` | custom-call | 0.052 | 0.08% | 10 | 5.19 | `sglang_tpu/kernels/hc_gated_residual.py:713` | None (`null`) |
| 36 | `gmm_v2-g_128-m_8192-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.79.lhs_ref` | `custom-call` | custom-call | 0.039 | 0.06% | 1 | 39.40 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 37 | `gmm_v2-g_128-m_8192-k_512-act_None-n_2048-tm_128-tk_512-tn_2048.79` | `custom-call` | custom-call | 0.030 | 0.05% | 1 | 29.98 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 38 | `_mix_gate.161` | `custom-call` | custom-call | 0.016 | 0.02% | 10 | 1.56 | `sglang_tpu/kernels/hc_gated_residual.py:778` | None (`null`) |
| 39 | `_combine.105` | `custom-call` | custom-call | 0.013 | 0.02% | 10 | 1.32 | `sglang_tpu/kernels/hc_gated_residual.py:988` | None (`null`) |
| 40 | `RPAm-p_64-bq_4_4-bkv_1088_1088.10` | `custom-call` | custom-call | 0.009 | 0.01% | 10 | 0.87 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |

#### `prefill_2k` Custom-Call Shapes (Verbatim HLO with Layouts)

| Custom-Call Family (Representative) | Per-Call (us) | Dispatcher Source | Operands (verbatim with layout) | Outputs (verbatim with layout) |
|---|---:|---|---|---|
| `gmm_v2-g_128-m_64-k_2048-act_silu-n_512-tm_64-tk_2048-tn_512.54.lhs_ref` | 23.85 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[128]{0:T(128)}`; `s32[1]{0:T(128)}`; `bf16[64,2048]{1,0:T(8,128)(2,1)}`; `bf16[128,2048,1024]{2,1,0:T(8,128)(2,1)}` | `bf16[64,512]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_128-m_64-k_512-act_None-n_2048-tm_64-tk_512-tn_2048.40` | 16.22 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[128]{0:T(128)}`; `s32[1]{0:T(128)}`; `bf16[64,512]{1,0:T(8,128)(2,1)}`; `bf16[128,512,2048]{2,1,0:T(8,128)(2,1)}` | `bf16[64,2048]{1,0:T(16,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b2_c1.35` | 13.54 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | `s32[81]{0:T(128)S(1)}`; `bf16[8,1,4096]{2,1,0:T(2,128)(2,1)S(1)}`; `bf16[8,1,128]{2,1,0:T(2,128)(2,1)S(1)}`; `bf16[8,1,128]{2,1,0:T(2,128)(2,1)S(1)}`; `f32[242,3,1,4096]{3,2,1,0:T(1,128)}`; `f32[242,16,128,128]{3,2,1,0:T(8,128)}`; `bf16[8,16,128]{2,1,0:T(8,128)(2,1)S(1)}`; `f32[4,1,4096]{2,1,0:T(1,128)S(1)}`; `f32[16]{0:T(128)S(1)}`; `bf16[16]{0:T(256)(128)(2,1)S(1)}` | `bf16[8,16,128]{2,1,0:T(8,128)(2,1)S(1)}`; `f32[242,3,1,4096]{3,2,1,0:T(1,128)}`; `f32[242,16,128,128]{3,2,1,0:T(8,128)}` |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.10` | 13.21 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[8]{0:T(128)}`; `s32[264]{0:T(512)}`; `s32[9]{0:T(128)}`; `s32[9]{0:T(128)}`; `s32[1]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `s32[2112,256]{1,0:T(8,128)}` | `bf16[1,8,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `twoshot_all_reduce_tp2.107` | 10.27 | `sglang_tpu/kernels/twoshot_all_reduce.py:106` | `bf16[8,2048]{1,0:T(8,128)(2,1)S(1)}` | `bf16[8,2048]{1,0:T(8,128)(2,1)S(1)}` |
| `_mix_gate.160` | 5.19 | `sglang_tpu/kernels/hc_gated_residual.py:713` | `bf16[16,8192]{1,0:T(8,128)(2,1)S(1)}`; `f32[1,8192]{1,0:T(1,128)S(1)}`; `bf16[260,8192]{1,0:T(8,128)(2,1)S(1)}` | `bf16[16,8192]{1,0:T(8,128)(2,1)S(1)}`; `f32[1,16,256]{2,1,0:T(8,128)S(1)}`; `f32[1,16,4]{2,1,0:T(8,128)S(1)}` |
| `gmm_v2-g_128-m_8192-k_2048-act_silu-n_512-tm_128-tk_2048-tn_512.79.lhs_ref` | 39.40 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[128]{0:T(128)}`; `s32[1]{0:T(128)}`; `bf16[8192,2048]{1,0:T(8,128)(2,1)}`; `bf16[128,2048,1024]{2,1,0:T(8,128)(2,1)}` | `bf16[8192,512]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_128-m_8192-k_512-act_None-n_2048-tm_128-tk_512-tn_2048.79` | 29.98 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[128]{0:T(128)}`; `s32[1]{0:T(128)}`; `bf16[8192,512]{1,0:T(8,128)(2,1)}`; `bf16[128,512,2048]{2,1,0:T(8,128)(2,1)}` | `bf16[8192,2048]{1,0:T(8,128)(2,1)}` |
| `_mix_gate.161` | 1.56 | `sglang_tpu/kernels/hc_gated_residual.py:778` | `f32[1,16,256]{2,1,0:T(8,128)S(1)}`; `f32[1,16,4]{2,1,0:T(8,128)S(1)}`; `bf16[16,8192]{1,0:T(8,128)(2,1)S(1)}`; `bf16[8192,256]{1,0:T(8,128)(2,1)S(1)}` | `bf16[16,2048]{1,0:T(8,128)(2,1)S(1)}`; `bf16[16,4]{1,0:T(8,128)(2,1)S(1)}` |
| `_combine.105` | 1.32 | `sglang_tpu/kernels/hc_gated_residual.py:988` | `bf16[16,8192]{1,0:T(8,128)(2,1)S(1)}`; `bf16[16,2048]{1,0:T(8,128)(2,1)S(1)}`; `bf16[16,4]{1,0:T(8,128)(2,1)S(1)}` | `bf16[16,8192]{1,0:T(8,128)(2,1)S(1)}` |
| `RPAm-p_64-bq_4_4-bkv_1088_1088.10` | 0.87 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[8]{0:T(128)}`; `s32[264]{0:T(512)}`; `s32[9]{0:T(128)}`; `s32[9]{0:T(128)}`; `s32[1]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `s32[1088,256]{1,0:T(8,128)}` | `bf16[1,8,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[13513,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

---

## 8. Saved Raw Tool Output Artifacts

All raw XProf 2.24.4 CLI JSON outputs, HLO text dumps, Events DB queries, audited attribution JSONs, and static LLO analysis outputs are preserved under this run's artifact directory:
`~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/{decode_c16,decode_c64,prefill_2k}/`
