# XProf 3-Phase Profiling Report: Qwen/Qwen4-35B-A3B on TPU v7x (SGLang-TorchTPU `tp2-bf16-baseline-cold`)

**Measured with:** `xprof 2.24.4` (`<XPROF_VENV>/bin/python -m xprof.cli.xprof_cli`)
**Workload:** `Qwen/Qwen4-35B-A3B` (40 layers: 30 GDN linear attention + 10 dense QSA attention + 40 MoE 256-expert top-8 + 4-stream HyperConnections + PLE/Canon dilated conv1d), SGLang-TorchTPU `nightly-dev-tpu-20261230-9f14796`, 1 TPU v7x chip (2 TensorCores, 4 SparseCores), `TP=2`, `BF16`, dense QSA `context_length=2048`, `max_bs=128`, `mem_fraction_static=0.72`.
**Hardware constants (`get_device_information`):** TPU v7x, peak compute `1,028,750 GFLOP/s` per core, peak HBM BW `3,433.0 GiB/s` (`3,686.16 GB/s`), HBM ridge point `279.085 FLOP/byte`, HBM capacity `94.74 GiB` per core.

---

## 1. Executive Summary & Critical Capture Findings

### Critical Capture Finding (Measured)
1. **`decode_c64` captured ZERO decode steps — it captured 2048-token prefill (`EXTEND`) steps identical to `prefill_2k`.**
   - Host `cpu:0` TraceMe markers (`query_events_db`) prove:
     - `decode_c16`: `step[DECODE bs=16]` — **5 genuine decode steps** running compiled module `tt_jit_async_traverse_and_compile_compile_mlir_as_strided(16833495506081572888)` (`7.773 ms` steady-state active / `7.810 ms` wall per step, `gmm_v2 m=128`, `fused_conv1d_gdn_batched_b4_c1`, `RPAd-p_64-bq_1_1-bkv_2112_2112`, `twoshot_all_reduce_tp2`).
     - `decode_c64`: `step[EXTEND bs=4 toks=1874]` and `step[EXTEND bs=5 toks=1869..2042]` — **6 prefill/extend steps** running the **exact same HLO module hash `(18053524089364673087)`** as `prefill_2k` (`95.285 ms` steady-state active / `95.361 ms` wall per step, `gmm_v2 m=16384`, `fused_conv1d_gdn_per_seq_b1_c128`, `RPAm-p_64-bq_256_128-bkv_1088_1088`, XLA `distributed_all_reduce`). The 550 ms capture window fired while the server was still draining initial prompt prefills at concurrency 64 before reaching steady-state `bs=64` decode.
     - `prefill_2k`: `step[EXTEND bs=2 toks=1986..2001]` — **6 prefill/extend steps** running the exact same HLO module `(18053524089364673087)` (`94.920 ms` steady-state active / `94.996 ms` wall per step).
   - **Action needed for true `decode_c64` profiling:** Wait until concurrency-64 requests finish initial prefill and enter steady-state `step[DECODE bs=64]` before firing `/start_profile`.

2. **Headline Bottlenecks (Measured vs Inferred):**
   - **True Decode (`decode_c16`, `7.773 ms` active / `7.810 ms` wall):** Completely device-bound in steady state (`0.0369 ms/step = 0.47%` inter-module host gap; `99.53%` steady-state duty cycle; `93.3%` trace-wide duty cycle only due to a one-time `2.126 ms` startup gap before step 1). Time is dominated by **MoE (51.61% total: `35.41%` `gmm_v2` GEMMs + `14.32%` routing/sort/SC gather-scatter + `1.88%` shared expert)**, followed by **HyperConnection (HC) stream mixing (`19.20%`: `14.70%` direct `hyperconnection.py` + `4.50%` unattributed `[2,8,4,2048]` layout copies)** and **GDN linear attention (`13.85%`: `5.98%` Pallas kernel + `7.44%` QKVZ/out projections & gated norm + `0.43%` wrapper)**. Hardware counters (`get_kernel_utilization`) measure only **`3.83%` MXU** and **`15.74%` HBM BW utilization** (vs `108.87%` static roofline artifact caused by XLA counting all 256 MoE experts per `gmm_v2` call).
   - **2K Prefill / Extend (`prefill_2k` and `decode_c64`, `94.920 ms` / `95.285 ms` active):** Completely device-bound (`0.0765 ms/step = 0.08%` host gap, `99.8%` duty cycle). Time is dominated by TWO massive non-GEMM bottlenecks totaling **`59.22%` of the step**:
     1. **HyperConnection (HC) stream mixing (`36.26%` = `34.37 ms/step` in `prefill_2k`: `31.34%` direct + `4.92%` HC layout/SC copies)** — unfused RMSNorm + `as_strided` + `4x4` stream mixing across 80 sublayer boundaries.
     2. **Padded PLE / Multi-Stream Canon Conv1D & N-gram Prep (`22.96%` = `21.76 ms/step` in `prefill_2k`, `23.78%` incl. direct PLE + standalone prep)** — `qwen4_exp.py:1355..1449` scatters `[2048, 8192]` packed tokens into a **dense `[max_bs=128, max_seq_len=2048, 8192]` (`4.0 GiB`) tensor (`128x` padding waste!)**, consuming **`12.0 GiB` of peak HBM** across 3 buffers (`copy.*` 2x 4,096 MiB + `fusion.2228` 4,096 MiB) and **`14.11 ms/step`** + **`7.65 ms/step`** in unattributed broadcast/scatter/concat and **4,096 unrolled `u32[128,1,3]` slice-copies (`qwen4_exp.py:943`)**.
   - **Static LLO VREG Spills (`decode_c16/TP-0`, static modelled schedule):** **SEVERE VREG spills confirmed** in **RPA (`RPAm-bq_256`: `20.84 MiB`, `16,254` spill / `21,264` fill bundles; `RPAd-bkv_2112`: `1.01 MiB`, `338` spill / `350` fill bundles)**, **GDN (`per_seq_b1_c128`: `12.35 MiB`, `7,349` spill / `9,896` fill bundles; `batched_b4_c1`: `1.91 MiB`, `1,507` spill / `1,539` fill bundles)**, and **`twoshot_all_reduce_tp2` (`606 KiB`, `233` spill / `294` fill bundles out of only `1,398` instructions)**. **MoE `gmm_v2` is essentially spill-free** (`4,140 B` / `1` spill bundle for `act_silu`; `44 B` / `0` spill bundles for `act_None`).

---

## 2. Trace Coverage & Provenance (Measured)

| Trace Label | Path Read | Files in Dir | Devices Traced | Devices with XLA Ops | `op_event_counts` (excl. counters) | LLO Static Data | Capture Regime (from `cpu:0` TraceMe) |
|---|---|---|---|---|---|---|---|
| `decode_c16` | `.../decode_c16` | `TP-0` (290.8 MB), `TP-1` (214.7 MB) | `TPU:0`, `TPU:1`, 4x SparseCores, `cpu:0` (TP-0 & TP-1) | `TPU:0`, `TPU:1` (both inside `TP-0`) | `TPU:0`: `34,100`; `TPU:1`: `34,056` (sum `68,156`) | **Present** (`1,804` LLO ops in `TP-0`, covering both decode & prefill compiled buckets) | `step[DECODE bs=16]` (5 complete steps; TPU:0 vs TPU:1 balanced to `<0.002 ms`) |
| `decode_c64` | `.../decode_c64` | `TP-0` (107.0 MB) | `TPU:0`, `TPU:1`, 4x SparseCores, `cpu:0` | `TPU:0`, `TPU:1` | `TPU:0`: `76,141`; `TPU:1`: `76,141` (sum `152,282`) | Absent (`UNAVAILABLE`, `LLO_DATA_ABSENT`) | `step[EXTEND bs=4..5 toks=1869..2042]` (**6 prefill steps, 0 decode steps**; step 1 partial `71.59 ms`) |
| `prefill_2k` | `.../prefill_2k` | `TP-0` (106.6 MB) | `TPU:0`, `TPU:1`, 4x SparseCores, `cpu:0` | `TPU:0`, `TPU:1` | `TPU:0`: `75,553`; `TPU:1`: `75,553` (sum `151,106`) | Absent (`UNAVAILABLE`, `LLO_DATA_ABSENT`) | `step[EXTEND bs=2 toks=1986..2001]` (6 prefill steps; step 1 partial `66.29 ms`) |

- **Multi-rank coverage notes:**
  - All 3 captures cover **100% of the TP=2 deployment** (both `TPU:0` and `TPU:1` on the single TPU v7x chip carry full symmetric XLA Ops timelines inside `TP-0_gke-tpu-node.xplane.pb`). Per-step durations on `TPU:0` and `TPU:1` match within `0.002 ms` (`<0.03%`) across all 3 traces — **zero TP=2 core load imbalance**.
  - In `decode_c16`, `TP-1_gke-tpu-node.xplane.pb` is **host-only** (`device_type: CPU`, `device_core_count: 0`, `8,662` host events). Combined `get_overview` / `get_kpi_metrics` TPU numbers match `TP-0` single-file numbers identically; per-op attribution and Events DB queries use `TP-0` (`TPU:0` and `TPU:1`).
  - SparseCore coverage: `TPU:0 SparseCore 0` records `Sparse Core Ops` (`415` events / `5.449 ms` in `decode_c16`; `2,270` / `94.035 ms` in `decode_c64`; `2,230` / `92.751 ms` in `prefill_2k`), and all 4 SparseCores (`TPU:0/1 SparseCore 0/1`) record `TEC 0` tile events (`1,805` each in `decode_c16`; `~83.9k` in `decode_c64`; `~82.9k` in `prefill_2k`). `analyze_async_overlap` confirms `99.38%` TC/SC concurrency in `decode_c16` (`5.416 ms / 5.449 ms`).

---

## 3. Requested Fields & Headline Step Metrics (Measured)

### 3.1 Caller-Requested `fields` (Verbatim Tool Outputs)

| Field | `decode_c16` (`step[DECODE bs=16]`) | `decode_c64` (`step[EXTEND bs=4..5]`) | `prefill_2k` (`step[EXTEND bs=2]`) | Source Tool | Notes & Caveats |
|---|---|---|---|---|---|
| `duty_cycle_percent` | `"93.3%"` | `"99.8%"` | `"99.8%"` | `get_kpi_metrics` | `decode_c16` reads `93.3%` trace-wide due to a one-time `2.126 ms` pre-step-1 startup gap; steady-state duty cycle is **`99.53%`** (`TPU:0`) / **`99.57%`** (`TPU:1`). |
| `mxu_utilization_percent` | `3.83` (`%`) | `7.9` (`%`) | `8.01` (`%`) | `get_kernel_utilization` | Hardware performance counter aggregate on `TPU:0` (`100% BF16`, `MXU0=MXU1`). `get_kpi_metrics`/`get_overview` return `null` (`status: "unavailable"`, counters not reduced to overview_page). Cost-model `compute_efficiency_percent` (`0.62%` / `5.77%` / `5.81%`) is a lower bound excluding opaque custom calls. |
| `roofline_utilization` | `"108.87%"` (`provenance: "mixed"`) | `"50.85%"` (`provenance: "mixed"`) | `"51.34%"` (`provenance: "mixed"`) | `get_kpi_metrics` | **Caveat on `decode_c16` (`108.87%`):** XLA's static cost model counts full 256-expert weight tensors (`[256,2048,512]`/`[256,256,2048]`) on every `gmm_v2` call (`188%–361%` per op) even though `m=128` dynamically touches only a subset of experts. Hardware HBM BW counter (`get_kernel_utilization`) is **`15.74%`** (`decode_c16`), **`38.68%`** (`decode_c64`), **`38.65%`** (`prefill_2k`). |
| `peak_hbm_gib` | `81.92` (`GiB`) | `82.4` (`GiB`) | `82.4` (`GiB`) | `get_kpi_metrics`, `get_memory_profile` | Out of `94.74 GiB` capacity (`86.47%` / `86.97%` / `86.97%` utilization; `12.56 GiB` stack + `69.36`–`69.84 GiB` heap; `12.82`–`12.34 GiB` free). Main-module peak HBM buffers (`get_peak_allocations`) jump by **`+12.09 GiB`** from `68.48 GiB` (`decode_c16`) to `80.58 GiB` (`prefill_2k`) due to three `4,096 MiB` `[128,2048,8192]` buffers. |
| `tc_idle_ms_average` | `"0.00"` (`ms`) | `"0.00"` (`ms`) | `"0.00"` (`ms`) | `get_overview` | Serving trace emits no XProf `Steps` markers (`get_step_trace` = `NO_DATA`). Measured steady-state inter-module gap (`query_events_db`) is **`0.0369 ms/step`** (`decode_c16`), **`0.0766 ms/step`** (`decode_c64`), **`0.0765 ms/step`** (`prefill_2k`). `get_overview` `device_idle_time_percent` is `13.8%` / `6.7%` / `6.3%`. |
| `sc_idle_ms_average` | `null` | `null` | `null` | `none` | Not reported by any XProf subcommand on these traces. `TPU:0 SparseCore 0` `Sparse Core Ops` busy time (`events_db_info`) is `5.449 ms` / `41.173 ms` (`13.2%`, `decode_c16`), `94.035 ms` / `549.714 ms` (`17.1%`, `decode_c64`), `92.751 ms` / `542.045 ms` (`17.1%`, `prefill_2k`). |
| `tc_infeed_ms_average` | `"0.00"` (`ms`) | `"0.00"` (`ms`) | `"0.00"` (`ms`) | `get_overview` | No step markers; SGLang executes directly on HBM buffers without TPU infeed queues. |

### 3.2 Step Timing, Host-Critical-Path Gap, & Hardware Counter Profile (`query_events_db`, `get_kernel_utilization`, `get_roofline_model`)

| Metric | `decode_c16` (`DECODE bs=16`) | `decode_c64` (`EXTEND bs=4..5`) | `prefill_2k` (`EXTEND bs=2`) | Source |
|---|---:|---:|---:|---|
| Complete steady-state steps analyzed (`TPU:0`) | 4 full (+1 trailing = 5) | 4 full (+1 leading partial, +1 trailing = 6) | 4 full (+1 leading partial, +1 trailing = 6) | `query_events_db` (`XLA Modules`) |
| **Main forward module time (`TPU:0` mean)** | **`7.429 ms`** (`7.304–7.511`) | **`94.375 ms`** (`94.240–94.542`) | **`94.009 ms`** (`93.633–94.496`) | `query_events_db` (`XLA Modules`) |
| Post-forward + batch-prep modules (`TPU:0` mean) | `0.344 ms` (8 modules) | `0.910 ms` (21 modules) | `0.911 ms` (21 modules) | `query_events_db` (`XLA Modules`) |
| **Active device step time (`XLA Modules` sum)** | **`7.773 ms`** (`7.652 ms` XLA Ops self) | **`95.285 ms`** (`95.126 ms` XLA Ops self) | **`94.920 ms`** (`94.762 ms` XLA Ops self) | `query_events_db` |
| **Wall step time (step-to-step `TPU:0` mean)** | **`7.810 ms`** (`128.0 steps/s`, `2,049 tok/s`) | **`95.361 ms`** (`~20.2k prefill tok/s`) | **`94.996 ms`** (`~21.0k prefill tok/s`) | `query_events_db` |
| **Steady-state host-critical-path gap** | **`0.0369 ms` (`0.47%`)** | **`0.0766 ms` (`0.08%`)** | **`0.0765 ms` (`0.08%`)** | `query_events_db` (`wall - active`) |
| Pre-step-1 one-time trace-start gap (`TPU:0`) | `2.126 ms` (`1.518 + 0.608 ms`) | `0.000 ms` (mid-step start) | `0.000 ms` (mid-step start) | `query_events_db` |
| **HW Counter: MXU Utilization (`TPU:0`)** | **`3.83%`** (`100% BF16`) | **`7.90%`** (`100% BF16`) | **`8.01%`** (`100% BF16`) | `get_kernel_utilization` |
| **HW Counter: HBM Bandwidth Utilization** | **`15.74%`** (`90.3% R / 9.7% W`) | **`38.68%`** (`60.1% R / 40.0% W`) | **`38.65%`** (`59.9% R / 40.1% W`) | `get_kernel_utilization` |
| **HW Counter: Vector ALUs / VPU / Scalar Unit** | `3.53%` / `2.39%` / `4.97%` | **`28.55%` / `19.96%`** / `6.51%` | **`28.73%` / `20.06%`** / `6.53%` | `get_kernel_utilization` |
| HW Counter: Clocks Skipped (LDIDT droop) | `1.85%` | `1.70%` | `1.67%` | `get_kernel_utilization` |
| Roofline Cost-Model OI / Bottleneck OI (`FLOP/B`) | `1.85` / `1.60` (`HBM`, ridge `279.1`) | `20.91` / `31.65` (`HBM`, ridge `279.1`) | `20.88` / `31.59` (`HBM`, ridge `279.1`) | `get_roofline_model` |
| Custom-call share of device self-time | `40.34%` (op profile) / `47.00%` (hlo_stats) | `17.95%` / `19.32%` | `17.60%` / `18.87%` | `get_overview`, `get_hlo_stats` |
| Async overlap ratio (`analyze_async_overlap`) | `94.88%` (`12.02 ms` exposed: `8.26 ms` call, `3.75 ms` copy) | `89.57%` (`259.7 ms` exposed: `186.3 ms` call, `73.2 ms` copy) | `89.62%` (`257.3 ms` exposed: `184.5 ms` call, `72.6 ms` copy) | `analyze_async_overlap` |

- **What the cost model cannot see:** Custom calls (`gmm_v2`, `fused_conv1d_gdn_*`, `RPAd`, `RPAm`, `twoshot_all_reduce_tp2`) account for `47.00%` (`decode_c16`), `19.32%` (`decode_c64`), and `18.87%` (`prefill_2k`) of top-level TC self time (`get_hlo_stats`). XLA's roofline assigns 0 FLOPs to opaque custom calls (`has_opaque_custom_calls: true`, `derived_flops_fraction: 0.0355 / 0.0003 / 0.0003`), making cost-model `compute_efficiency_percent` (`0.62% / 5.77% / 5.81%`) a strict lower bound. Conversely, in `decode_c16`, static byte counting on `gmm_v2` overcounts active experts, inflating cost-model HBM BW to `108.87%` while hardware counters measure `15.74%`. Always use `get_kernel_utilization` for chip-level MXU/HBM/VPU utilization and `get_llo_static_analysis` for kernel-level static schedules.

---

## 4. Exact Functional Block Time & Share Attribution (Measured)

All times below are **steady-state single-step per-core (`TPU:0`) `XLA Ops` self-time** averaged over 4 complete steps (`query_events_db`, joined to `get_hlo_stats --limit=0` call stacks and `get_graph_viewer` HLO tensor shapes). Whole-trace `get_hlo_stats` shares agree within `±0.3%` across all categories.

### 4.1 High-Level 7-Category Rollup (Prompt Requirement #2)

| Architecture Block | `decode_c16` (`DECODE bs=16`, `7.652 ms/step`) | `decode_c64` (`EXTEND bs=4..5`, `95.126 ms/step`) | `prefill_2k` (`EXTEND bs=2`, `94.762 ms/step`) | Key Attribution Constituents |
|---|---:|---:|---:|---|
| **1. MoE Total** | **`3.950 ms` (`51.61%`)** | **`22.912 ms` (`24.09%`)** | **`22.400 ms` (`23.64%`)** | All 40 MoE layers |
| — *MoE Routed Expert GEMMs (`gmm_v2`)* | **`2.710 ms` (`35.41%`)** | **`13.818 ms` (`14.52%`)** | **`13.313 ms` (`14.05%`)** | `gmm_v2` gate+up (`19.60%` / `7.92%` / `7.65%`) + down (`15.81%` / `6.60%` / `6.40%`) |
| — *MoE Routing / Sort / SC Gather-Scatter* | `1.096 ms` (`14.32%`) | `8.636 ms` (`9.08%`) | `8.633 ms` (`9.11%`) | `ragged_gather_v2.py` SC gather, `dense_gather_reduce.py`, `fused_moe_op.py` sorts, `topk.py`, `qwen2_moe.py:583/739` router |
| — *MoE Shared Expert MLP* | `0.144 ms` (`1.88%`) | `0.458 ms` (`0.48%`) | `0.454 ms` (`0.48%`) | `qwen2_moe.py:237` gate_up + `:242` down |
| **2. HyperConnection (HC) Stream Mixing** | **`1.469 ms` (`19.20%`)** | **`34.382 ms` (`36.14%`)** | **`34.368 ms` (`36.26%`)** | 80 sublayer boundaries (`qwen4_exp:1909/1917/1927/1935` + `:1675`) |
| — *Direct `hyperconnection.py` ops* | `1.125 ms` (`14.70%`) | `29.714 ms` (`31.24%`) | `29.701 ms` (`31.34%`) | RMSNorm (`:89/:91/:93`), `as_strided` (`:231`), stream reduce/mix (`:225/:227/:232/:244/:245/:247`) |
| — *Unattributed 4-stream `[T,4,2048]` copies/SC* | `0.344 ms` (`4.50%`) | `4.668 ms` (`4.91%`) | `4.667 ms` (`4.92%`) | Compiler-inserted `f32`/`bf16` `[2,8,4,2048]` / `[256,8,4,2048]` layout copies & SC reformats |
| **3. PLE / Multi-Stream Canon Conv1D & Batch Prep** | **`0.204 ms` (`2.66%`)** | **`22.448 ms` (`23.60%`)** | **`22.540 ms` (`23.78%`)** | PLE embeddings + dilated conv1d (`qwen4_exp:1325..1655`) + standalone prep |
| — *Canon/PLE Dilated Conv1D (`qwen4_exp:1325..1655`)* | `0.063 ms` (`0.82%`) | **`14.076 ms` (`14.80%`)** | **`14.109 ms` (`14.89%`)** | **`bf16[128,2048,8192]` padded conv1d (`fusion.2228`, `pad_maximum_fusion`, `copy.167169`, `SC-reformat.93`)** |
| — *Unattributed Canon/N-gram `[128,2048,*]` ops* | `0.037 ms` (`0.48%`) | **`7.622 ms` (`8.01%`)** | **`7.650 ms` (`8.07%`)** | `broadcast.34902` (`bf16[262144,8192]`), `scatter_fusion.3`, **4,096 unrolled `u32[128,1,3]` copies** + 16 `concatenate` (`u32[128,256,3]`) |
| — *Direct PLE / Engram Embeds (`qwen4_ple_batch`, `vocab`)* | `0.025 ms` (`0.33%`) | `0.553 ms` (`0.58%`) | `0.583 ms` (`0.61%`) | `qwen4_ple_batch.py:59`, `vocab_parallel_embedding.py:561`, `qwen4_exp:872..948`, `ple_state_pool.py` |
| — *Standalone batch-prep/indexing modules* | `0.079 ms` (`1.03%`) | `0.197 ms` (`0.21%`) | `0.198 ms` (`0.21%`) | `tt_jit_execute_as_strided`, `index`, `index_put_`, `index_copy`, `cumsum`, `fill_`, `cat`, `zeros` |
| **4. GDN / Mamba Linear Attention (30 layers)** | **`1.059 ms` (`13.85%`)** | **`8.966 ms` (`9.43%`)** | **`8.890 ms` (`9.38%`)** | All 30 linear-attention layers |
| — *Pallas `fused_conv1d_gdn_*` kernel* | `0.457 ms` (`5.98%`) | `3.605 ms` (`3.79%`) | `3.557 ms` (`3.75%`) | `batched_b4_c1` (decode) vs `per_seq_b1_c128` (prefill) |
| — *GDN QKVZ/ba/out projections & gated norm* | `0.569 ms` (`7.44%`) | `3.430 ms` (`3.61%`) | `3.403 ms` (`3.59%`) | `qwen3_5.py:980/981/1148`, `layernorm_gated.py:30/31` |
| — *GDN wrapper prep / FP32 QKV cast* | `0.033 ms` (`0.43%`) | **`1.931 ms` (`2.03%`)** | **`1.930 ms` (`2.04%`)** | `gdn/wrapper.py:554` casts `bf16[2048,4096]` -> `f32[2048,1,4096]` in prefill |
| **5. Dense Attention / QSA (10 layers)** | **`0.469 ms` (`6.12%`)** | **`3.794 ms` (`3.99%`)** | **`3.930 ms` (`4.15%`)** | All 10 dense QSA layers |
| — *Pallas RPA kernel (`RPAd` / `RPAm`)* | `0.196 ms` (`2.56%`) | `0.593 ms` (`0.62%`) | `0.737 ms` (`0.78%`) | `RPAd-p_64-bq_1_1-bkv_2112_2112` (decode), `RPAm-p_64-bq_256_128-bkv_1088_1088` (prefill) |
| — *QKV/O projections, M-RoPE, Q/K norm, `fp4_kv_exact`* | `0.273 ms` (`3.56%`) | `3.201 ms` (`3.37%`) | `3.193 ms` (`3.37%`) | `qwen3_5.py:1582`, `qwen4_exp:2268/2269`, `mrope.py`, `layernorm.py`, **`fp4_kv_exact.py:39/43`** (`1.22%` decode / `0.95%` prefill even in BF16!) |
| **6. TP=2 Collectives** | **`0.248 ms` (`3.24%`)** | **`1.824 ms` (`1.92%`)** | **`1.837 ms` (`1.94%`)** | All cross-core communication on chip 0 (`TPU:0 <-> TPU:1`) |
| — *In-layer TP=2 all-reduce (81 calls/step)* | `0.222 ms` (`2.90%`) | `1.692 ms` (`1.78%`) | `1.705 ms` (`1.80%`) | `twoshot_all_reduce_tp2` (decode) vs XLA `distributed_all_reduce` (`parallel_state.py:1154`, prefill) |
| — *Logits vocab-parallel all-gather* | `0.026 ms` (`0.34%`) | `0.132 ms` (`0.14%`) | `0.132 ms` (`0.14%`) | `tt_jit_distributed.all_gather_into_tensor` (`[16,124160]` decode vs padded `[128,124160]` prefill) |
| **7. Sampling / Logits (excl. logits all-gather)** | **`0.223 ms` (`2.92%`)** | **`0.546 ms` (`0.57%`)** | **`0.547 ms` (`0.58%`)** | *(Including logits all-gather: `0.249 ms` / `3.26%` decode; `0.678 ms` / `0.71%` prefill)* |
| — *LM head matmul (`tt_jit_mm`)* | `0.174 ms` (`2.28%`) | `0.207 ms` (`0.22%`) | `0.207 ms` (`0.22%`) | `bf16[16,2048]x[124160,2048]` (decode) vs **padded `bf16[128,2048]x[124160,2048]`** (prefill) |
| — *Logits BF16 -> FP32 cast (`tt_jit_to_copy`)* | `0.031 ms` (`0.40%`) | `0.230 ms` (`0.24%`) | `0.231 ms` (`0.24%`) | `bf16[16,2,124160]->f32` (decode) vs **padded `bf16[128,2,124160]->f32` (121 MiB)** (prefill) |
| — *Greedy `argmax` (`tt_jit_argmax`)* | `0.018 ms` (`0.24%`) | `0.109 ms` (`0.11%`) | `0.109 ms` (`0.12%`) | `f32[16,248320]` (decode) vs **padded `f32[128,248320]`** (prefill) |
| **8. Residual Unattributed Misc / Norms** | `0.031 ms` (`0.40%`) | `0.253 ms` (`0.27%`) | `0.253 ms` (`0.27%`) | Small copy-start/done, misc scalars (`>99.6%` accounted for!) |
| **TOTAL (`TPU:0` steady-state XLA Ops)** | **`7.652 ms` (`100.00%`)** | **`95.126 ms` (`100.00%`)** | **`94.762 ms` (`100.00%`)** | Whole-trace `get_hlo_stats` totals: `69.074 ms` / `1025.365 ms` / `1015.331 ms` |

---

## 5. Static LLO VREG Spill Analysis of Pallas/Mosaic Kernels (Modelled Schedule — Prompt Requirement #3)

> **Semantics (`get_llo_static_analysis`):** All numbers in this section describe the compiler's **static, modelled LLO schedule** (`"semantics": "static_modelled_schedule"`), NOT measured runtime hardware counters. LLO debug info was embedded in `decode_c16/TP-0_gke-tpu-node.xplane.pb` (`1,804` LLO modules covering ALL compiled decode and prefill buckets); `decode_c64` and `prefill_2k` traces return `status: UNAVAILABLE, reason: LLO_DATA_ABSENT`.

| Kernel (`hlo_instruction_name`) | Active Regime | Static Spill Bytes | Spill / Fill Bundles | Spill Allocs / Total | Peak Live VREG / SREG / VMREG | Total Static Insts | `load_store` Share | Hottest Spilling Bundle & Source (`--mode=source_for_bundle`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`RPAm-p_64-bq_256_128-bkv_1088_1088.10`** | Prefill (`prefill_2k`/`decode_c64`) | **`20,840,536 B` (`19.88 MiB`)** | **`16,254` / `21,264`** | `5,110 / 5,155` | `67 / 20 / 18` | `116,172` | `45.3%` (`52,677`) | Bundle `22226` -> `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:624-625` |
| **`fused_conv1d_gdn_per_seq_b1_c128.30`** | Prefill (`prefill_2k`/`decode_c64`) | **`12,353,592 B` (`11.78 MiB`)** | **`7,349` / `9,896`** | `3,030 / 3,090` | `68 / 30 / 18` | `88,696` | `28.1%` (`24,915`) | Bundle `2419` -> `sglang_tpu/attention/pallas/gdn/compute_gdn.py:28` |
| `RPAm-p_64-bq_64_64-bkv_1088_1088.10` | Mid-batch RPA | `5,230,680 B` (`4.99 MiB`) | `3,525` / `4,502` | `1,299 / 1,344` | `69 / 20 / 18` | `31,814` | — | Inner loop (bundle `6386` / `4663`) |
| `fused_conv1d_gdn_batched_b8_c1.30` | Decode (`b=8` tile) | `2,994,324 B` (`2.86 MiB`) | `3,070` / `3,136` | `768 / 893` | `66 / 31 / 18` | `54,796` | — | Inner loop (bundle `10620`) |
| **`fused_conv1d_gdn_batched_b4_c1.30`** | **Decode (`decode_c16`)** | **`1,908,832 B` (`1.82 MiB`)** | **`1,507` / `1,539`** | `490 / 667` | `66 / 29 / 17` | `27,372` | **`47.4%` (`12,978`)** | Bundle `5298` -> `sglang_tpu/attention/pallas/gdn/compute_gdn.py:28` |
| `fused_conv1d_gdn_batched_b1_c1.30` | Decode (`b=1` tile) | `1,306,684 B` (`1.25 MiB`) | `352` / `354` | `334 / 388` | `63 / 29 / 17` | `6,951` | — | Inner loop (bundle `1594`) |
| `RPAm-p_64-bq_8_8-bkv_1088_1088.10` | Decode fallback RPA | `1,159,256 B` (`1.11 MiB`) | `396` / `437` | `305 / 350` | `65 / 20 / 17` | `9,520` | — | Inner loop (bundle `3673`) |
| **`RPAd-p_64-bq_1_1-bkv_2112_2112.10`** | **Decode (`decode_c16`)** | **`1,007,664 B` (`984 KiB`)** | **`338` / `350`** | `258 / 303` | `69 / 20 / 15` | `10,447` | **`58.2%` (`6,078`)** | Bundle `3565` -> `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:580,621,943-944` |
| **`twoshot_all_reduce_tp2.80`** | **Decode (`decode_c16`)** | **`606,208 B` (`592 KiB`)** | **`233` / `294`** | `148 / 175` | `68 / 16 / 0` | `1,398` | **`57.4%` (`803`)** | Bundle `90` -> `sglang_tpu/kernels/twoshot_all_reduce.py:79` |
| **`gmm_v2-...-act_silu-...`** (`m_128`/`512`/`16384`) | Decode & Prefill MoE | **`4,140 B` (`4 KiB`)** | **`1` / `1`** | `12 / 138` | `66 / 25 / 14` | `2,825` | `28.9%` (`817`) | Essentially **spill-free** (`832` matrix insts) |
| **`gmm_v2-...-act_None-...`** (`m_128`/`512`/`16384`) | Decode & Prefill MoE | **`44 B`** | **`0` / `0`** | `11 / 99` | `66 / 24 / 19` | `2,482` | `23.4%` (`580`) | **Zero VREG spills** (`640` matrix insts) |

**Key LLO Spill Verdict:**
- **YES — heavy VREG spilling is present in GDN, RPA, and `twoshot_all_reduce_tp2`**, where peak live VREGs hit `66–69` and `load_store` instructions consume `45%–58%` of the static instruction schedule.
- **NO — MoE `gmm_v2` is clean** (`0–1` static spill bundles across all `m` buckets). Optimizing MoE requires reducing redundant HBM weight traffic / sharding overhead (e.g. `EP=2`, FP8 weights, routing/SC gather fusion), NOT VREG spill tuning inside `gmm_v2`.

---

## 6. Ranked Actionable Optimization Levers (Inferred from Measured Shares)

### 6.1 Ranked for Decode Latency / Throughput (`decode_c16`, `7.652 ms` active / `7.810 ms` wall)

| Rank | Lever Kind | Share of Decode Step | Time (`ms/step`) | Target / Trace Name | Evidence & Next Action for Upcoming SGLang Qwen4 Iteration |
|---:|---|---:|---:|---|---|
| **1** | `sharding-overhead` | **`35.41%`** | `2.710 ms` | MoE Routed Expert GEMMs (`gmm_v2` `m_128`, `N=256`, 256 experts/core) | **EP=2 vs TP=2 for MoE (plus FP8 weight quant):** Under TP=2, both cores duplicate all 256 experts with narrow `N=256` (`30.0 GiB/core`), loading up to 128 active experts/core at `15.74%` chip HBM BW and `3.83%` MXU (`gmm_v2` has `0–1` VREG spills). Switching MoE to `EP=2` (128 experts/core, full `N=512`) halves active expert HBM weight loads per core in decode and doubles `N` tile width (`256 -> 512`). |
| **2** | `kernel-block` | **`19.20%`** (`36.26%` in prefill!) | `1.469 ms` (`34.37 ms` prefill) | HyperConnection stream mixing (`hyperconnection.py` + `[T,4,2048]` copies) | **Fused Pallas HyperConnection kernel:** 80 unfused sublayer boundaries emit separate RMSNorm (`mean`/`rsqrt`/`mul`), `as_strided`, `4x4` stream-mixing fusions, and 82 `f32[2,8,4,2048]` layout copies. Fusing stream RMSNorm + `H_pre`/`H_post`/`H_res` projection + residual mixing in VMEM eliminates repeated HBM traffic — **highest cross-phase ROI (`19.2%` decode + `36.3%` prefill)**. *(In-image source `/sgl-workspace/sglang/python/sglang/srt/layers/hyperconnection.py`; no local host copy / live server for `introspect_kernel.py`.)* |
| **3** | `kernel-block` | **`14.32%`** (`9.11%` prefill) | `1.096 ms` (`8.63 ms` prefill) | MoE Routing, Top-k Sort & SC Gather-Scatter (`sc_ragged_gather_v2.call-done`, `gather_fusion`, `sort.2505`) | **Fuse routing/sort/dispatch & overlap SC gather with shared expert:** `sc_ragged_gather_v2` (`4.85%`), two `fused_moe_op` sorts (`2.89%`), `dense_gather_reduce` (`2.73%`), and `topk.py` (`1.38%`) add `1.10 ms/step` (`8.26 ms` exposed async `call` wait across 215 calls in `analyze_async_overlap`). Overlap SC gather with shared-expert MLP (`0.144 ms`), eliminate redundant `sort` passes, and evaluate EP=2 fused dispatch. |
| **4** | `kernel-block` | **`5.98%`** kernel (`13.85%` total GDN) | `0.457 ms` (`1.059 ms` total) | `fused_conv1d_gdn_batched_b4_c1` (30 layers) | **Eliminate VREG spills in `compute_gdn.py:28` & remove prefill FP32 cast:** Static LLO shows `1.91 MiB` spills (`1,507` spill / `1,539` fill bundles, `47.4%` `load_store`) in decode `b4_c1` and `12.35 MiB` (`7,349` spill bundles) in prefill `per_seq_b1_c128`, plus `1.93 ms/step` (`2.04%`) FP32 QKV pre-casting in `gdn/wrapper.py:554`. Reduce live VREGs in `compute_gdn.py:28` and keep prefill QKV input in BF16. |
| **5** | `exposed-collective` | **`3.24%`** (`2.90%` AR + `0.34%` AG) | `0.248 ms` | `twoshot_all_reduce_tp2` (81 calls/step) + logits `all_gather` | **Fix VREG spills in `twoshot_all_reduce.py:79` & reduce AR count:** `twoshot_all_reduce_tp2` spills `606 KiB` (`233` spill / `294` fill bundles out of only `1,398` insts, `57.4%` `load_store`). Fixing spills + moving MoE to EP=2 cuts collective latency. |
| **6** | `other` | **`2.92%`** (`3.26%` incl. AG) | `0.223 ms` (`0.547 ms` prefill) | Logits & Sampling (`tt_jit_mm`, `tt_jit_to_copy`, `tt_jit_argmax`) | **Shard argmax / fuse BF16->FP32 & unpad prefill logits:** Decode runs `bs=16` (`[16,248320]`); prefill (`bs=2..5`) pads logits to `max_bs=128` (`[128,248320]`, `25x–64x` waste). Bucket/unpad extend logits and perform local TP-sharded argmax/top-k before tiny `[bs, 2]` gather to skip full `248,320`-vocab FP32 materialization. |
| **7** | `kernel-block` | **`2.56%`** RPA (`6.12%` total QSA) | `0.196 ms` (`0.469 ms` total) | `RPAd-p_64-bq_1_1-bkv_2112_2112` + `fp4_kv_exact.py` (`1.22%`) | **Tune RPA `bkv`/`bq` block sizes to kill VREG spills & disable `fp4_kv_exact` in BF16:** `RPAd` uses `bkv=2112` (exceeding 2048 context!) with `1.01 MiB` spills (`338` spill bundles, `58.2%` `load_store`, `ragged_paged_attention_v3.py:580`); `RPAm` (`bq=256`, `bkv=1088`) spills `20.84 MiB` (`16,254` spill bundles at `:624-625`). Tune `bkv` (`256/512`) and `bq` (`64/128`), and bypass `fp4_kv_exact.py` (`0.094 ms` decode / `0.90 ms` prefill) when KV cache is BF16. |

### 6.2 Ranked for 2K Prefill / TTFT (`prefill_2k` and `decode_c64`, `94.762 ms` / `95.126 ms` active)

| Rank | Lever Kind | Share (`prefill_2k`) | Time (`ms/step`) | Target | Next Action |
|---:|---|---:|---:|---|---|
| **1** | `kernel-block` | **`36.26%`** | `34.368 ms` | HyperConnection stream mixing (`hyperconnection.py` + HC copies) | **Fused Pallas HyperConnection kernel** (same kernel as decode #2 — cuts up to `~25–30 ms/step` in prefill!). |
| **2** | `recompilation-padding` | **`22.96%`** (`23.78%` total PLE/prep) | `21.759 ms` | Padded PLE/Canon Conv1D (`qwen4_exp.py:1355..1449`) + 4,096 unrolled `u32[128,1,3]` copies (`:943`) | **Packed ragged Canon/PLE Conv1D & vectorized N-gram batching:** Eliminates `[max_bs=128, max_seq=2048, 8192]` (`4.0 GiB`, `128x` padded) tensor materialization (`fusion.2228`, `pad_maximum_fusion`, `copy.167169`, `SC-reformat.93`, `broadcast.34902`, `scatter_fusion.3`) and 4,096 scalar-slice copies -> saves **`~20+ ms/step` (`>20%` of prefill)** AND frees **`12.0 GiB` of peak HBM/core**! |
| **3** | `sharding-overhead` | **`14.05%`** (`14.52%` `decode_c64`) | `13.313 ms` | MoE Routed Expert GEMMs (`gmm_v2` `m_16384`, `37.7%` of HBM roofline) | **EP=2 for MoE** (doubles `N=256->512`, halves expert count/core `256->128`). |
| **4** | `kernel-block` | **`9.11%`** | `8.633 ms` | MoE Routing / Top-k Sort / SC Gather-Scatter | Fuse top-k routing/sort (`topk.py:1134` = `1.88 ms/step`) and overlap/optimize SC gather-scatter (`5.3 ms/step`). |
| **5** | `kernel-block` | **`5.79%`** (`9.38%` total GDN) | `5.487 ms` | `fused_conv1d_gdn_per_seq_b1_c128` (`3.75%`) + `gdn/wrapper.py:554` f32 cast (`2.04%`) | Fix `12.35 MiB` VREG spills at `compute_gdn.py:28` and keep QKV input in BF16. |
| **6** | `exposed-collective` | **`1.94%`** | `1.837 ms` | XLA `distributed_all_reduce` (`parallel_state.py:1154`, 81 calls) + logits AG | Evaluate `twoshot_all_reduce_tp2` (after spill fix) or async collective overlap / EP=2. |
| **7** | `kernel-block` | **`0.78%`** RPA (`4.15%` total QSA) | `0.737 ms` (`3.930 ms` total) | `RPAm-p_64-bq_256_128-bkv_1088_1088` + `fp4_kv_exact.py` (`0.95%`) | Reduce `bq`/`bkv` to fix `20.84 MiB` VREG spills (`ragged_paged_attention_v3.py:624-625`) and disable `fp4_kv_exact.py` in BF16. |
| **8** | `recompilation-padding` | **`0.58%`** (`0.72%` incl. AG) | `0.547 ms` | Padded extend logits (`[128, 248320]` for `bs=2..5`) | Bucket/unpad extend logits from `max_bs=128` to actual sequence count. |

---

## 7. Top-30 HLO & Custom-Call Ops, Provenance, Fusions, and Custom-Call Shapes (Measured)

> **Source attribution note:** All custom-call traces carry TorchTPU's internal wrapper (`/usr/local/lib/python3.12/site-packages/torch_tpu/_internal/pallas/pallas.py:1381` / `:939`) in their stack; the `Source` column below reports the innermost SGLang kernel/dispatcher frame from the trace stack. Kernel files live in the server container image (`/sgl-workspace/sglang/...`) and are not present on this local macOS host (no live server job was supplied for `introspect_kernel.py`), so `source_file` is omitted from machine JSON rows.

### 7.1 `decode_c16` — Top 30 HLO Ops + All Pallas Custom-Call Families (`TP-0`, `total_self_time_ms_all_records = 69.074 ms`)

| # | Trace Name | HLO Op | Category | Total Self (ms) | Share (%) | Occ | Per-Call (us) | Source (Dispatcher/Site) | Fusion / Fused With |
|---:|---|---|---|---:|---:|---:|---:|---|---|
| 1 | `fusion` | `fusion` | convolution fusion | 1.746 | 2.18% | 10 | 174.62 | `empty in trace` | `fusion` () |
| 2 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.41.lhs_ref` | `custom-call` | custom-call | 0.696 | 0.87% | 9 | 77.37 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 3 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.71.lhs_ref` | `custom-call` | custom-call | 0.407 | 0.51% | 9 | 45.23 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 4 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.73.lhs_ref` | `custom-call` | custom-call | 0.402 | 0.50% | 9 | 44.68 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 5 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.69.lhs_ref` | `custom-call` | custom-call | 0.397 | 0.50% | 9 | 44.11 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 6 | `gmm_v2-g_256-m_128-k_256-act_None-n_2048-tm_128-tk_256-tn_2048.41` | `custom-call` | custom-call | 0.395 | 0.49% | 9 | 43.84 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 7 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.54.lhs_ref` | `custom-call` | custom-call | 0.385 | 0.48% | 9 | 42.80 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 8 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.70.lhs_ref` | `custom-call` | custom-call | 0.372 | 0.46% | 9 | 41.35 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 9 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.59.lhs_ref` | `custom-call` | custom-call | 0.366 | 0.46% | 9 | 40.66 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 10 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.68.lhs_ref` | `custom-call` | custom-call | 0.363 | 0.45% | 9 | 40.36 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 11 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.79.lhs_ref` | `custom-call` | custom-call | 0.362 | 0.45% | 9 | 40.18 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 12 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.72.lhs_ref` | `custom-call` | custom-call | 0.361 | 0.45% | 9 | 40.16 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 13 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.58.lhs_ref` | `custom-call` | custom-call | 0.359 | 0.45% | 9 | 39.83 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 14 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.60.lhs_ref` | `custom-call` | custom-call | 0.355 | 0.44% | 9 | 39.47 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 15 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.67.lhs_ref` | `custom-call` | custom-call | 0.352 | 0.44% | 9 | 39.06 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 16 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.76.lhs_ref` | `custom-call` | custom-call | 0.351 | 0.44% | 9 | 39.00 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 17 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.66.lhs_ref` | `custom-call` | custom-call | 0.350 | 0.44% | 9 | 38.93 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 18 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.46.lhs_ref` | `custom-call` | custom-call | 0.346 | 0.43% | 9 | 38.48 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 19 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.74.lhs_ref` | `custom-call` | custom-call | 0.340 | 0.42% | 9 | 37.73 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 20 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.48.lhs_ref` | `custom-call` | custom-call | 0.330 | 0.41% | 9 | 36.66 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 21 | `gmm_v2-g_256-m_128-k_256-act_None-n_2048-tm_128-tk_256-tn_2048.71` | `custom-call` | custom-call | 0.327 | 0.41% | 9 | 36.35 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 22 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.65.lhs_ref` | `custom-call` | custom-call | 0.327 | 0.41% | 9 | 36.32 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 23 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.75.lhs_ref` | `custom-call` | custom-call | 0.326 | 0.41% | 9 | 36.22 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 24 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.55.lhs_ref` | `custom-call` | custom-call | 0.325 | 0.41% | 9 | 36.10 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 25 | `gmm_v2-g_256-m_128-k_256-act_None-n_2048-tm_128-tk_256-tn_2048.73` | `custom-call` | custom-call | 0.324 | 0.40% | 9 | 36.03 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 26 | `gmm_v2-g_256-m_128-k_256-act_None-n_2048-tm_128-tk_256-tn_2048.69` | `custom-call` | custom-call | 0.323 | 0.40% | 9 | 35.91 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 27 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.56.lhs_ref` | `custom-call` | custom-call | 0.317 | 0.40% | 9 | 35.22 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 28 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.53.lhs_ref` | `custom-call` | custom-call | 0.317 | 0.40% | 9 | 35.20 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 29 | `gmm_v2-g_256-m_128-k_256-act_None-n_2048-tm_128-tk_256-tn_2048.54` | `custom-call` | custom-call | 0.316 | 0.39% | 9 | 35.09 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 30 | `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.42.lhs_ref` | `custom-call` | custom-call | 0.314 | 0.39% | 9 | 34.91 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 31 | `RPAd-p_64-bq_1_1-bkv_2112_2112.16` | `custom-call` | custom-call | 0.169 | 0.21% | 9 | 18.76 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |
| 32 | `fused_conv1d_gdn_batched_b4_c1.53` | `custom-call` | custom-call | 0.163 | 0.20% | 9 | 18.15 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | None (`null`) |
| 33 | `twoshot_all_reduce_tp2.81` | `custom-call` | custom-call | 0.048 | 0.06% | 9 | 5.29 | `sglang_tpu/kernels/twoshot_all_reduce.py:106` | None (`null`) |
| 34 | `RPAm-p_64-bq_8_8-bkv_1088_1088.15` | `custom-call` | custom-call | 0.008 | 0.01% | 9 | 0.88 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |

#### `decode_c16` Custom-Call Shapes (Verbatim HLO with Layouts)

| Custom-Call Family (Representative) | Per-Call (us) | Dispatcher Source | Operands (verbatim with layout) | Outputs (verbatim with layout) |
|---|---:|---|---|---|
| `gmm_v2-g_256-m_128-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.41.lhs_ref` | 77.37 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[256]{0}`; `s32[1]{0}`; `bf16[128,2048]{1,0}`; `bf16[256,2048,512]{2,1,0}` | `bf16[128,256]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_256-m_128-k_256-act_None-n_2048-tm_128-tk_256-tn_2048.41` | 43.84 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[256]{0}`; `s32[1]{0}`; `bf16[128,256]{1,0}`; `bf16[256,256,2048]{2,1,0}` | `bf16[128,2048]{1,0:T(8,128)(2,1)}` |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.16` | 18.76 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[16]{0}`; `s32[528]{0}`; `s32[17]{0}`; `s32[17]{0}`; `s32[1]{0}`; `s32[3]{0}`; `s32[3]{0}`; `s32[4]{0}`; `s32[6]{0}`; `bf16[1,16,4,2,256]{4,3,2,1,0}`; `bf16[16,1,2,256]{3,2,1,0}`; `bf16[19677,64,1,2,256]{4,3,2,1,0}`; `s32[2112,256]{1,0}` | `bf16[1,16,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[19677,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.53` | 18.15 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | `s32[129]{0}`; `bf16[16,1,4096]{2,1,0}`; `bf16[16,1,128]{2,1,0}`; `bf16[16,1,128]{2,1,0}`; `f32[129,3,1,4096]{3,2,1,0}`; `f32[129,16,128,128]{3,2,1,0}`; `bf16[16,16,128]{2,1,0}`; `f32[4,1,4096]{2,1,0}`; `f32[16]{0}`; `bf16[16]{0}` | `bf16[16,16,128]{2,1,0:T(8,128)(2,1)S(1)}`; `f32[129,3,1,4096]{3,2,1,0:T(1,128)}`; `f32[129,16,128,128]{3,2,1,0:T(8,128)}` |
| `twoshot_all_reduce_tp2.81` | 5.29 | `sglang_tpu/kernels/twoshot_all_reduce.py:106` | `bf16[16,2048]{1,0}` | `bf16[16,2048]{1,0:T(8,128)(2,1)S(1)}` |
| `RPAm-p_64-bq_8_8-bkv_1088_1088.15` | 0.88 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[16]{0}`; `s32[528]{0}`; `s32[17]{0}`; `s32[17]{0}`; `s32[1]{0}`; `s32[3]{0}`; `s32[3]{0}`; `s32[4]{0}`; `s32[6]{0}`; `bf16[1,16,4,2,256]{4,3,2,1,0}`; `bf16[16,1,2,256]{3,2,1,0}`; `bf16[19677,64,1,2,256]{4,3,2,1,0}`; `s32[1088,256]{1,0}` | `bf16[1,16,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[19677,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

### 7.2 `decode_c64` (`step[EXTEND bs=4..5]`) — Top 30 HLO Ops + All Pallas Custom-Call Families (`total_self_time_ms_all_records = 1,025.365 ms`)

| # | Trace Name | HLO Op | Category | Total Self (ms) | Share (%) | Occ | Per-Call (us) | Source (Dispatcher/Site) | Fusion / Fused With |
|---:|---|---|---|---:|---:|---:|---:|---|---|
| 1 | `fusion.2228` | `fusion` | convolution fusion | 37.280 | 3.39% | 10 | 3728.00 | `srt/models/qwen4_exp.py:1449` | `fusion.2228` (fusion, convolution) |
| 2 | `pad_maximum_fusion` | `fusion` | loop fusion | 29.302 | 2.67% | 11 | 2663.83 | `srt/models/qwen4_exp.py:1360` | `pad_maximum_fusion` (fusion, constant, pad, maximum) |
| 3 | `sparse-core-data-format-call.93.cloned.1.call-done` | `call-done` | async-done | 28.957 | 2.63% | 10 | 2895.67 | `srt/models/qwen4_exp.py:1449` | None (`null`) |
| 4 | `copy.167169` | `copy` | data formatting | 26.737 | 2.43% | 10 | 2673.66 | `srt/models/qwen4_exp.py:1359` | None (`null`) |
| 5 | `broadcast.34902` | `broadcast` | broadcast | 12.688 | 1.15% | 10 | 1268.76 | `empty in trace` | None (`null`) |
| 6 | `scatter_fusion.3` | `fusion` | custom fusion | 9.852 | 0.90% | 10 | 985.24 | `empty in trace` | `scatter_fusion.3` (reshape, transpose, scatter) |
| 7 | `reshape.27227` | `reshape` | data formatting | 5.683 | 0.52% | 11 | 516.66 | `srt/models/qwen4_exp.py:1431` | None (`null`) |
| 8 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.40.lhs_ref` | `custom-call` | custom-call | 4.705 | 0.43% | 10 | 470.49 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 9 | `reshape.27197` | `reshape` | data formatting | 4.487 | 0.41% | 11 | 407.90 | `srt/models/qwen4_exp.py:1431` | None (`null`) |
| 10 | `gmm_v2-g_256-m_16384-k_256-act_None-n_2048-tm_128-tk_256-tn_2048.40` | `custom-call` | custom-call | 2.645 | 0.24% | 10 | 264.52 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 11 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.79.lhs_ref` | `custom-call` | custom-call | 2.508 | 0.23% | 11 | 228.00 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 12 | `fusion` | `fusion` | convolution fusion | 2.486 | 0.23% | 12 | 207.14 | `empty in trace` | `fusion` (broadcast, multiply, add, convert, constant, reduce) |
| 13 | `copy.162403` | `copy` | data formatting | 2.179 | 0.20% | 11 | 198.13 | `srt/models/qwen4_exp.py:1431` | None (`null`) |
| 14 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.48.lhs_ref` | `custom-call` | custom-call | 2.140 | 0.19% | 11 | 194.51 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 15 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.69.lhs_ref` | `custom-call` | custom-call | 2.131 | 0.19% | 11 | 193.75 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 16 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.55.lhs_ref` | `custom-call` | custom-call | 2.125 | 0.19% | 11 | 193.19 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 17 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.61.lhs_ref` | `custom-call` | custom-call | 2.113 | 0.19% | 11 | 192.10 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 18 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.56.lhs_ref` | `custom-call` | custom-call | 2.090 | 0.19% | 11 | 190.00 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 19 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.44.lhs_ref` | `custom-call` | custom-call | 2.082 | 0.19% | 11 | 189.23 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 20 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.47.lhs_ref` | `custom-call` | custom-call | 2.071 | 0.19% | 11 | 188.28 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 21 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.70.lhs_ref` | `custom-call` | custom-call | 2.060 | 0.19% | 11 | 187.23 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 22 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.66.lhs_ref` | `custom-call` | custom-call | 2.058 | 0.19% | 11 | 187.08 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 23 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.51.lhs_ref` | `custom-call` | custom-call | 2.055 | 0.19% | 11 | 186.79 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 24 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.50.lhs_ref` | `custom-call` | custom-call | 2.053 | 0.19% | 11 | 186.64 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 25 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.59.lhs_ref` | `custom-call` | custom-call | 2.052 | 0.19% | 11 | 186.52 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 26 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.65.lhs_ref` | `custom-call` | custom-call | 2.045 | 0.19% | 11 | 185.87 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 27 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.46.lhs_ref` | `custom-call` | custom-call | 2.027 | 0.18% | 11 | 184.27 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 28 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.67.lhs_ref` | `custom-call` | custom-call | 2.024 | 0.18% | 11 | 184.03 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 29 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.53.lhs_ref` | `custom-call` | custom-call | 2.022 | 0.18% | 11 | 183.86 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 30 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.72.lhs_ref` | `custom-call` | custom-call | 2.015 | 0.18% | 11 | 183.21 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 31 | `fused_conv1d_gdn_per_seq_b1_c128.49` | `custom-call` | custom-call | 1.343 | 0.12% | 11 | 122.09 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | None (`null`) |
| 32 | `RPAm-p_64-bq_256_128-bkv_1088_1088.10` | `custom-call` | custom-call | 0.655 | 0.06% | 11 | 59.52 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |
| 33 | `RPAd-p_64-bq_1_1-bkv_2112_2112.11` | `custom-call` | custom-call | 0.013 | 0.00% | 11 | 1.15 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |

#### `decode_c64` Custom-Call Shapes (Verbatim HLO with Layouts)

| Custom-Call Family (Representative) | Per-Call (us) | Dispatcher Source | Operands (verbatim with layout) | Outputs (verbatim with layout) |
|---|---:|---|---|---|
| `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.40.lhs_ref` | 470.49 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[256]{0}`; `s32[1]{0}`; `bf16[16384,2048]{1,0}`; `bf16[256,2048,512]{2,1,0}` | `bf16[16384,256]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_256-m_16384-k_256-act_None-n_2048-tm_128-tk_256-tn_2048.40` | 264.52 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[256]{0}`; `s32[1]{0}`; `bf16[16384,256]{1,0}`; `bf16[256,256,2048]{2,1,0}` | `bf16[16384,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c128.49` | 122.09 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | `s32[10625]{0}`; `f32[2048,1,4096]{2,1,0}`; `f32[2048,1,128]{2,1,0}`; `f32[2048,1,128]{2,1,0}`; `f32[129,3,1,4096]{3,2,1,0}`; `f32[129,16,128,128]{3,2,1,0}`; `bf16[2048,16,128]{2,1,0}`; `f32[4,1,4096]{2,1,0}`; `f32[16]{0}`; `bf16[16]{0}` | `bf16[2048,16,128]{2,1,0:T(8,128)(2,1)}`; `f32[129,3,1,4096]{3,2,1,0:T(1,128)}`; `f32[129,16,128,128]{3,2,1,0:T(8,128)}` |
| `RPAm-p_64-bq_256_128-bkv_1088_1088.10` | 59.52 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[128]{0}`; `s32[4224]{0}`; `s32[129]{0}`; `s32[129]{0}`; `s32[1]{0}`; `s32[3]{0}`; `s32[3]{0}`; `s32[4]{0}`; `s32[6]{0}`; `bf16[1,2048,4,2,256]{4,3,2,1,0}`; `bf16[2048,1,2,256]{3,2,1,0}`; `bf16[19677,64,1,2,256]{4,3,2,1,0}`; `s32[1088,256]{1,0}` | `bf16[1,2048,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[19677,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.11` | 1.15 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[128]{0}`; `s32[4224]{0}`; `s32[129]{0}`; `s32[129]{0}`; `s32[1]{0}`; `s32[3]{0}`; `s32[3]{0}`; `s32[4]{0}`; `s32[6]{0}`; `bf16[1,2048,4,2,256]{4,3,2,1,0}`; `bf16[2048,1,2,256]{3,2,1,0}`; `bf16[19677,64,1,2,256]{4,3,2,1,0}`; `s32[2112,256]{1,0}` | `bf16[1,2048,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[19677,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

### 7.3 `prefill_2k` (`step[EXTEND bs=2]`) — Top 30 HLO Ops + All Pallas Custom-Call Families (`total_self_time_ms_all_records = 1,015.331 ms`)

| # | Trace Name | HLO Op | Category | Total Self (ms) | Share (%) | Occ | Per-Call (us) | Source (Dispatcher/Site) | Fusion / Fused With |
|---:|---|---|---|---:|---:|---:|---:|---|---|
| 1 | `fusion.2228` | `fusion` | convolution fusion | 37.283 | 3.44% | 10 | 3728.26 | `srt/models/qwen4_exp.py:1449` | `fusion.2228` (fusion, convolution) |
| 2 | `pad_maximum_fusion` | `fusion` | loop fusion | 29.302 | 2.70% | 11 | 2663.79 | `srt/models/qwen4_exp.py:1360` | `pad_maximum_fusion` (fusion, constant, pad, maximum) |
| 3 | `sparse-core-data-format-call.93.cloned.1.call-done` | `call-done` | async-done | 28.984 | 2.67% | 10 | 2898.39 | `srt/models/qwen4_exp.py:1449` | None (`null`) |
| 4 | `copy.167169` | `copy` | data formatting | 26.734 | 2.47% | 10 | 2673.44 | `srt/models/qwen4_exp.py:1359` | None (`null`) |
| 5 | `broadcast.34902` | `broadcast` | broadcast | 12.687 | 1.17% | 10 | 1268.65 | `empty in trace` | None (`null`) |
| 6 | `scatter_fusion.3` | `fusion` | custom fusion | 10.141 | 0.94% | 10 | 1014.11 | `empty in trace` | `scatter_fusion.3` (reshape, transpose, scatter) |
| 7 | `reshape.27227` | `reshape` | data formatting | 5.683 | 0.52% | 11 | 516.63 | `srt/models/qwen4_exp.py:1431` | None (`null`) |
| 8 | `reshape.27197` | `reshape` | data formatting | 4.484 | 0.41% | 11 | 407.60 | `srt/models/qwen4_exp.py:1431` | None (`null`) |
| 9 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.40.lhs_ref` | `custom-call` | custom-call | 4.408 | 0.41% | 10 | 440.82 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 10 | `gmm_v2-g_256-m_16384-k_256-act_None-n_2048-tm_128-tk_256-tn_2048.40` | `custom-call` | custom-call | 2.533 | 0.23% | 10 | 253.32 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 11 | `fusion` | `fusion` | convolution fusion | 2.485 | 0.23% | 12 | 207.10 | `empty in trace` | `fusion` (broadcast, multiply, add, convert, constant, reduce) |
| 12 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.79.lhs_ref` | `custom-call` | custom-call | 2.229 | 0.21% | 11 | 202.67 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 13 | `copy.162403` | `copy` | data formatting | 2.185 | 0.20% | 11 | 198.60 | `srt/models/qwen4_exp.py:1431` | None (`null`) |
| 14 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.48.lhs_ref` | `custom-call` | custom-call | 2.074 | 0.19% | 11 | 188.51 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 15 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.47.lhs_ref` | `custom-call` | custom-call | 2.067 | 0.19% | 11 | 187.93 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 16 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.55.lhs_ref` | `custom-call` | custom-call | 2.056 | 0.19% | 11 | 186.92 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 17 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.61.lhs_ref` | `custom-call` | custom-call | 2.023 | 0.19% | 11 | 183.92 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 18 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.46.lhs_ref` | `custom-call` | custom-call | 2.011 | 0.19% | 11 | 182.83 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 19 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.50.lhs_ref` | `custom-call` | custom-call | 2.006 | 0.19% | 11 | 182.38 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 20 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.69.lhs_ref` | `custom-call` | custom-call | 2.004 | 0.18% | 11 | 182.21 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 21 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.56.lhs_ref` | `custom-call` | custom-call | 1.982 | 0.18% | 11 | 180.19 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 22 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.51.lhs_ref` | `custom-call` | custom-call | 1.977 | 0.18% | 11 | 179.73 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 23 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.70.lhs_ref` | `custom-call` | custom-call | 1.959 | 0.18% | 11 | 178.11 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 24 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.60.lhs_ref` | `custom-call` | custom-call | 1.959 | 0.18% | 11 | 178.06 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 25 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.66.lhs_ref` | `custom-call` | custom-call | 1.955 | 0.18% | 11 | 177.73 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 26 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.59.lhs_ref` | `custom-call` | custom-call | 1.954 | 0.18% | 11 | 177.66 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 27 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.65.lhs_ref` | `custom-call` | custom-call | 1.952 | 0.18% | 11 | 177.47 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 28 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.75.lhs_ref` | `custom-call` | custom-call | 1.951 | 0.18% | 11 | 177.35 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 29 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.53.lhs_ref` | `custom-call` | custom-call | 1.933 | 0.18% | 11 | 175.74 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 30 | `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.58.lhs_ref` | `custom-call` | custom-call | 1.923 | 0.18% | 11 | 174.84 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | None (`null`) |
| 31 | `fused_conv1d_gdn_per_seq_b1_c128.41` | `custom-call` | custom-call | 1.324 | 0.12% | 11 | 120.38 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | None (`null`) |
| 32 | `RPAm-p_64-bq_256_128-bkv_1088_1088.16` | `custom-call` | custom-call | 0.793 | 0.07% | 11 | 72.08 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |
| 33 | `RPAd-p_64-bq_1_1-bkv_2112_2112.18` | `custom-call` | custom-call | 0.013 | 0.00% | 11 | 1.14 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | None (`null`) |

#### `prefill_2k` Custom-Call Shapes (Verbatim HLO with Layouts)

| Custom-Call Family (Representative) | Per-Call (us) | Dispatcher Source | Operands (verbatim with layout) | Outputs (verbatim with layout) |
|---|---:|---|---|---|
| `gmm_v2-g_256-m_16384-k_2048-act_silu-n_256-tm_128-tk_2048-tn_256.40.lhs_ref` | 440.82 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[256]{0}`; `s32[1]{0}`; `bf16[16384,2048]{1,0}`; `bf16[256,2048,512]{2,1,0}` | `bf16[16384,256]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_256-m_16384-k_256-act_None-n_2048-tm_128-tk_256-tn_2048.40` | 253.32 | `sglang_tpu/moe/pallas/gmm_v2.py:2497` | `s32[256]{0}`; `s32[1]{0}`; `bf16[16384,256]{1,0}`; `bf16[256,256,2048]{2,1,0}` | `bf16[16384,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c128.41` | 120.38 | `sglang_tpu/attention/pallas/gdn/wrapper.py:817` | `s32[10625]{0}`; `f32[2048,1,4096]{2,1,0}`; `f32[2048,1,128]{2,1,0}`; `f32[2048,1,128]{2,1,0}`; `f32[129,3,1,4096]{3,2,1,0}`; `f32[129,16,128,128]{3,2,1,0}`; `bf16[2048,16,128]{2,1,0}`; `f32[4,1,4096]{2,1,0}`; `f32[16]{0}`; `bf16[16]{0}` | `bf16[2048,16,128]{2,1,0:T(8,128)(2,1)}`; `f32[129,3,1,4096]{3,2,1,0:T(1,128)}`; `f32[129,16,128,128]{3,2,1,0:T(8,128)}` |
| `RPAm-p_64-bq_256_128-bkv_1088_1088.16` | 72.08 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[128]{0}`; `s32[4224]{0}`; `s32[129]{0}`; `s32[129]{0}`; `s32[1]{0}`; `s32[3]{0}`; `s32[3]{0}`; `s32[4]{0}`; `s32[6]{0}`; `bf16[1,2048,4,2,256]{4,3,2,1,0}`; `bf16[2048,1,2,256]{3,2,1,0}`; `bf16[19677,64,1,2,256]{4,3,2,1,0}`; `s32[1088,256]{1,0}` | `bf16[1,2048,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[19677,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `RPAd-p_64-bq_1_1-bkv_2112_2112.18` | 1.14 | `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py:2437` | `s32[128]{0}`; `s32[4224]{0}`; `s32[129]{0}`; `s32[129]{0}`; `s32[1]{0}`; `s32[3]{0}`; `s32[3]{0}`; `s32[4]{0}`; `s32[6]{0}`; `bf16[1,2048,4,2,256]{4,3,2,1,0}`; `bf16[2048,1,2,256]{3,2,1,0}`; `bf16[19677,64,1,2,256]{4,3,2,1,0}`; `s32[2112,256]{1,0}` | `bf16[1,2048,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[19677,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

---

## 8. Saved Raw Tool Output Artifacts

All raw XProf CLI JSON outputs and Events DB query results are preserved under:
`~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/{decode_c16,decode_c64,prefill_2k}/`
