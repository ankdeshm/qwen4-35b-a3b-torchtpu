# k03 Iteration 1 XProf Profile Summary

**Tooling:** `xprof 2.24.4` (local XProf CLI; `read_duration_seconds = 51.81s`)
**Run ID:** `20261226T215255Z-7134f90819ed`
**Resolved Trace Session:** `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/iter1/tensorboard/plugins/profile/2026_12_26_23_23_15` (`session_id = 2026_12_26_23_23_15`)
**Hardware:** TPU v5 (`TPU v5p` Megacore; `device_core_count = 8`, `host_count = 1`, host `<tpu-worker-node>`; `megacore = 1.0`; XProf `device_info` per-core `peak_flop_rate = 236,700 GFLOP/s`, `peak_hbm_bw_gibs = 1,287.45 GiB/s` = `1,382.39 GB/s`, `hbm_ridge_point = 171.225 FLOP/byte`, `peak_vmem_read_bw_gibs = 20,027.2 GiB/s`, `peak_vmem_write_bw_gibs = 6,675.72 GiB/s`).
**Workload:** `iter1/optimized.py` profiled via `iter1/profile_kernel.py` (`LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"`, `tpu_trace_mode="TRACE_COMPUTE_AND_SYNC"`, `NUM_WARMUPS=3`, `NUM_RUNS=3`) across all 4 input configs sequentially in one capture (`N=2048`, `N=64`, `N=1`, `N=128`; 12 `jit_wrapped` invocations total).
**Custom Calls:** **7** distinct `(module, op)` Pallas `tpu_custom_call` entries (`96.46%` of active `XLA Ops` device time; `17.53%` of total profile time including `81.83%` `IDLE`), plus **3** small `slice_bitcast_fusion` loop fusions (`3.54%` of active device time; `0.64%` of total profile time).

---

## 1. Requested Fields (Measured / Static-Modelled vs Tool Gaps)

### Counter-Integrity Check (`xprof-counters-that-mislead.md`)
- Hardware performance counters (`..._TC_...`, `COUNT_CYCLES`, `COUNT_MXU_BUSY_*`, `XLU_BUSY_*`, etc.) are **completely absent** from this trace (`get_perf_counters` -> `NO_PERF_COUNTERS`, `get_utilization_viewer` -> `NO_DATA`, `get_kernel_utilization` -> `devices: []`, `get_kpi_metrics.mxu_utilization_percent` -> `null`).
- Consequently, **zero** hardware counter denominators (`COUNT_CYCLES`, `COUNT_MXU_BUSY_*`, `XLU_BUSY_*`, or `COUNT_VECTOR_ISSUE / COUNT_SCALAR_ISSUE`) appear anywhere in this report.
- Every ratio below uses either (a) exact picosecond device timeline durations (`XLA Ops` and `Tensor Core Sync Flag` `SyncWait:*` from `list_xplane_events`), or (b) the compiler's static VLIW schedule (`total_bundles * slot_avail` from `get_llo_static_analysis`), explicitly tagged `static_modelled_schedule` rather than measured runtime occupancy.

| Requested Field | Value | Source Tool(s) | Status / Provenance | Interpretation & Formula |
|---|---|---|---|---|
| `alu_utilization_percent` | `tpu_custom_call.1` (N=2048): **80.79% VALU**, **0.66% SALU**; `tpu_custom_call.2` (N=128): **31.61% VALU**, **3.80% SALU**; `tpu_custom_call.3` (N=128): **65.36% VALU**, **4.73% SALU**; `slice_bitcast_fusion` (N=128): **0.00% VALU**, **25.89% SALU** | `get_llo_static_analysis`, `get_llo_analysis` | `OK` / `static_modelled_schedule` | **Modelled static schedule**, NOT measured hardware counters. Formula: `opcodes.vector / (4 * total_bundles) * 100` (v5p `vector_alu_avail=4`) and `opcodes.scalar / (2 * total_bundles) * 100` (`scalar_alu_avail=2`). Note: `get_llo_analysis.execution_unit_summary.VALU` folds in matrix-result/predicate ops (`44,389 / 46,208 = 96.06%` on `tpu_custom_call.1`; `4,134 / 9,632 = 42.92%` on `.2`; `4,996 / 6,764 = 73.86%` on `.3`). Runtime counters are absent (`NO_PERF_COUNTERS`). LLO schedules cover `N=2048` and `N=128` only. |
| `memory_bandwidth_utilization_percent` | **`"0.00%"`** | `get_roofline_model` | `flops_provenance = mixed`, `has_opaque_custom_calls = true` | **Unmeasured / lower bound for Pallas custom calls.** XLA's cost model assigns **0 HBM bytes** to all 7 `tpu_custom_call` ops (`96.46%` of active time), and hardware HBM perf counters are absent (`NO_PERF_COUNTERS`). Only the 3 `slice_bitcast_fusion` ops (`0.00%–0.06%` HBM roofline) have cost-model bytes. *(Analytical orientation only, not measured by XProf: `N=2048` external HBM bytes `58.93 MB / 65.400 us = 901.1 GB/s`, ~`39.6%` of external `hw_probes` `2.275 TB/s`.)* |
| `step_time_ms` | `config0_n2048`: **0.065400 ms** (`65.400 us`); `config1_n64`: **0.011511 ms** (`11.511 us`); `config2_n1`: **0.009033 ms** (`9.033 us`); `config3_n128`: **0.014782 ms** (`14.782 us`); `all_12_calls_mean`: **0.025180 ms** (`25.180 us`) | `get_kernel_stats`, `query_events_db` | Measured (`XLA Ops` active device time on `/device:TPU:0`) | `get_kpi_metrics.step_time_ms` and `get_overview.steptime_ms_average` read **`"0.00"`** (`get_step_trace` = `NO_DATA`) because `profile_kernel.py` emits no step markers and batches all 4 shapes in one trace. Formula: `SUM(XLA Ops duration_ps) / 3 / 1e9` per HLO module on `/device:TPU:0` (`TPU:1` agrees within `0.02 us/call`). |
| `dma_sync_wait_to_compute_ratio` | Overall active ops (`TPU:0`): **0.4132** (`TPU:1`: **0.3962**). Per config (`TPU:0`): `config0_n2048`: **0.1747**; `config1_n64`: **1.3540**; `config2_n1`: **1.8852**; `config3_n128`: **0.9492** | `list_xplane_events` | Measured (`Tensor Core Sync Flag` `SyncWait:*` overlapping `XLA Ops`) | Formula: `sync_wait_us / (active_op_us - sync_wait_us)`, counting strictly in-op DMA `SyncWait:52..59` events overlapping `XLA Ops` intervals and excluding out-of-op host/sequencer waits (`SyncWait:507` `1,161.71 us`, `SyncWait:511` `18.46 us`, `SyncWait:51` `3.28 us`). Note `get_roofline_model.program.dma_stall_percent` reads `"0.00%"` because XLA cost models cannot see Pallas DMA waits. |

---

## 2. Per-Config Device Time vs Baseline, Wall-Clock Benchmark & F2 Floors

*Measured:* Iter1 active `XLA Ops` device times, `XLA Modules` spans, and in-op `SyncWait` times are measured directly from `iter1/tensorboard` (`list_xplane_events`, `query_events_db`, `get_kernel_stats`). Baseline active device times are measured from `harness_check/profile_summary.md`. Wall-clock benchmark times are measured from `iter1/test_run.out`.
*Modelled / external to trace:* F2 floors (`bytes / 2.275 TB/s + 2.0 us` and `flops / 409.6 TFLOP/s + 2.0 us`) come from `iter1/kernel_plan.md` using standalone `hw_probes/` (`hbm_bandwidth_arms.txt` `2.275 TB/s`, `pallas_call_intercept_chained_clock.txt` `2.0 us/call`), NOT measured inside this trace.

| Config | HLO Module | Base Active Device (`us`, measured) | Iter1 Active Device `TPU:0` (`us`, measured) | Active Device Speedup | Iter1 `XLA Modules` Avg `TPU:0` / `TPU:1` (`us`) | Iter1 In-Op DMA `SyncWait` `TPU:0` (`us` / `%` / `wait:comp`) | Iter1 Non-Wait Compute `TPU:0` (`us`) | F2 Floor (`us`, external model) | Active / F2 Ratio | `test_run.out` Wall-Clock (`us`, measured) | Wall-Clock / F2 Ratio | Implied Host Dispatch Gap (`us`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Config 0 (`N=2048`) | `jit_wrapped(13407019897725719443)` | 431.768 | **65.400** (`65.27–65.47`) | **6.60x** | 65.920 / 86.619 | 9.728 (`14.87%`, **0.1747**) | **55.672** | 44.3 (MXU) | **1.48x** | 79.413 (`5.66x` vs base) | 1.79x | 14.01 |
| Config 3 (`N=128`) | `jit_wrapped(15185893190131958147)` | N/A | **14.782** (`13.71–15.75`) | N/A | 40.812 / 15.368 | 7.199 (`48.70%`, **0.9492**) | **7.584** | 6.9 (HBM) | **2.14x** | 53.848 (`1.18x` vs base) | **7.80x** | 39.07 |
| Config 1 (`N=64`) | `jit_wrapped(15830712317992997338)` | 33.580 | **11.511** (`11.28–11.78`) | **2.92x** | 17.620 / 15.093 | 6.621 (`57.52%`, **1.3540**) | **4.890** | 6.3 (HBM) | **1.83x** | 54.426 (`1.08x` vs base) | **8.64x** | 42.92 |
| Config 2 (`N=1`) | `jit_wrapped(17414774392086714610)` | 17.220 | **9.033** (`8.78–9.31`) | **1.91x** | 27.783 / 9.562 | 5.902 (`65.34%`, **1.8852**) | **3.131** | 5.7 (HBM) | **1.58x** | 55.647 (`0.95x` vs base) | **9.76x** | 46.61 |

**Key Measurement Observation:**
- Across all 4 configs, `TPU:0` and `TPU:1` active `XLA Ops` device times are tightly balanced (`65.400` vs `65.397 us`; `14.782` vs `14.791 us`; `11.511` vs `11.495 us`; `9.033` vs `9.053 us`), confirming balanced Megacore parallel execution.
- Host-side `PjitFunction(jit(wrapped))` (`50.29–176.93 us`, p50 **`56.10 us`**) and `PJRT_LoadedExecutable_Execute` (`39.37–111.90 us`, p50 **`44.38 us`**) dominate the unchained single-call harness for `N=128`, `N=64`, and `N=1`, causing `device_duty_cycle_percent = 18.2%` (`IDLE = 81.83%`) in the trace and pinning `test_run.out` decode wall-clock times at `53.8–55.6 us` despite genuine `1.91x–2.92x` device speedups.

---

## 3. Trace Coverage & What the Tools Could Not See

### Coverage (Measured)
- **Host & Devices Traced:** Single host `<tpu-worker-node>` with 8 TPU v5 TensorCore planes (`/device:TPU:0`..`/device:TPU:7`, 4 Megacore chips), `#Chip0..3 Misc`, `/device:CUSTOM:Megascale Trace`, and `/host:CPU` (`2,202` host events).
- **Devices with XLA Op Events:** Only Megacore chip 0 executed the workload: `/device:TPU:0` = **`30`** `XLA Ops` events (`12` `XLA Modules`, `727` `Tensor Core Sync Flag`), `/device:TPU:1` = **`30`** `XLA Ops` events (`12` `XLA Modules`, `709` `Tensor Core Sync Flag`). `/device:TPU:2` through `/device:TPU:7` hold **0** `XLA Ops` (only `Tensor Core Sync Flag` background events).
- **LLO Static Coverage Gap:** `get_llo_analysis` (21.1 MB, 30 modules) and `get_llo_static_analysis --mode=list_ops` contain full compile-time LLO schedules for **`jit_wrapped(92)::tpu_custom_call.1` (`N=2048`)** and **`jit_wrapped(129)::tpu_custom_call.2` / `tpu_custom_call.3` / `slice_bitcast_fusion` (`N=128`, verified by exact `total_allocation_bytes` match to HLO `15185893190131958147`'s `used_scoped_memory_configs`: `5,668,864 B` and `2,859,008 B`)**. Separate LLO static dumps for `N=64` (`15830712317992997338`) and `N=1` (`17414774392086714610`) are **not** present in the trace (deduplicated/overwritten under the shared `jit_wrapped` / `tpu_custom_call.{2,3}` names).

### What the Tools Could Not See (Visibility Limits & Misleading Tool Outputs)
1. **Hardware Performance Counters Absent:** `get_perf_counters` = `NO_PERF_COUNTERS`, `get_utilization_viewer` = `NO_DATA`, `get_kernel_utilization` = `devices: []`, `get_kpi_metrics.mxu_utilization_percent` = `null` (`status: unavailable`). Measured runtime MXU, VPU, and HBM counter utilization are **unknown** (not 0%).
2. **XProf Roofline `derived_from_shapes` 3.97x FLOP Over-Count (`443.93%` Bogus Efficiency):** On `tpu_custom_call.1` (`N=2048`), `get_roofline_model` and `get_top_hlo_ops` tagged `flops_provenance = "derived_from_shapes"` and inferred **`68,719,476,736` FLOPs/occurrence** (`= 2 * 2048 * 8192 * 2048`, assuming a full `8192 -> 2048` dense GEMM between operand 0 `bf16[2048,8192]` and output 0 `bf16[2048,2048]`) instead of the actual low-rank contractions `2 * 2048 * 8192 * (260 + 256) = 17,314,086,912` FLOPs (**`3.969x` over-count**), AND multiplied by 6 core-occurrences (`412.32 GFLOPs` over `0.3924 ms` 2-core time), yielding an impossible **`443.93%`** compute/roofline efficiency on `tpu_custom_call.1` and a distorted **`52.38%`** program roofline efficiency in `get_kpi_metrics`. Real achieved chip matmul rate at `65.400 us/call` is **`264.74 TFLOP/s`** (`57.68%` of `459 TFLOP/s` chip peak from `tpu_info_reported_constants.txt`, or `55.92%` of `473.4 TFLOP/s` 2-core XProf `device_info` peak).
3. **Zero Cost-Model HBM Bytes & Zero Cost-Model DMA Stalls on Custom Calls:** `get_roofline_model` reports `hbm_bw_gibs = 0.0`, `hbm_bw_utilization_percent = "0.00%"`, and `dma_stall_percent = "0.00%"` — completely blind to `tpu_custom_call` HBM transfers and the measured `14.9%–65.3%` in-op DMA `SyncWait` stalls visible on `Tensor Core Sync Flag`. All 6 decode custom calls (`N=128, 64, 1`) appear as `bound_by = "CustomCall (opaque)"` with `0.00%` efficiency and `flops = null`, `bytes_accessed = null`.
4. **No Step Markers & Mixed-Config Session:** `get_kpi_metrics.step_time_ms = "0.00"`, `get_overview.steptime_ms_average = "0.00"`, `get_step_trace = NO_DATA`, `check_host_boundness = INSUFFICIENT_DATA`.
5. **No Runtime LLO Lanes (`Pallas Primitives` = 0 events, `inspect_capture.capture_valid_for_llo_analysis = false`):** Expected and intentional because `--xla_xprof_enable_custom_call_tracing` was properly omitted to avoid trace inflation and HLO timing skew. Compile-time LLO static schedules (`get_llo_analysis` + `get_llo_static_analysis`) are intact.
6. **External Constants Not Measured by This Trace:** Achievable chip HBM bandwidth (`2.275 TB/s`), chip peak bf16 rate (`459 TFLOP/s`), and per-`pallas_call` device intercept (`2.0 us/call`) are taken from `hw_probes/`, not measured directly in this trace.

---

## 4. Where the Time Went: Category Breakdown & All 10 Ops (Measured)

### Category Breakdown (`get_hlo_op_profile`, Measured; 2 Megacore Cores x 3 Calls x 4 Configs)

| Category | Total Self Time (2 cores, `ms`) | Share of Total Profile Time (`3.3256 ms`) | Share of Active Device Time (`0.6044 ms`) | Op Count | Top Op |
|---|---:|---:|---:|---:|---|
| `IDLE` | 2.7212 | 81.83% | — | 1 | `IDLE` |
| `custom-call` | 0.5829 | 17.53% | **96.46%** | 7 | `tpu_custom_call.1` (`N=2048`) |
| `loop fusion` | 0.0214 | 0.64% | **3.54%** | 3 | `slice_bitcast_fusion` (`N=128`) |

### All 10 Ops by Device Time (Provenance, Fusion, Call Shapes & SyncWait; Measured)

All 7 custom calls originate from `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/iter1/optimized.py` (`source_file` verified verbatim from HLO metadata and source file). `per_call_us` is from `get_kernel_stats` (`/device:TPU:0`, 3 calls); `get_kernel_stats_all` (6 core-calls) matches within `0.015 us`.

| Rank | Config / Module | `trace_name` | `hlo_op` | `per_call_us` (`TPU:0`) | Profile % / Active % | In-Op `SyncWait` (`us` / `%` / `wait:comp`) | `source` | `fusion` | `fused_with` | `call_shapes` (`operands -> outputs`, exact HLO layouts) |
|---:|---|---|---|---:|---:|---:|---|---|---|---|
| 1 | `N=2048` (`13407019897725719443`) | `tpu_custom_call.1` | `custom-call` | **65.3997** | 11.80% / **64.92%** | 9.728 / 14.87% / **0.1747** | `.../iter1/optimized.py:393` | `null` | `[]` | (`bf16[2048,8192]{1,0:T(8,128)(2,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `bf16[260,8192]{1,0:T(8,128)(2,1)}`, `bf16[8192,256]{1,0:T(8,128)(2,1)}`) -> (`bf16[2048,2048]{1,0:T(8,128)(2,1)}`, `bf16[2048,4]{1,0:T(8,128)(2,1)}`) |
| 2 | `N=128` (`15185893190131958147`) | `tpu_custom_call.2` | `custom-call` | **7.0721** | 1.28% / **7.02%** | 3.015 / 42.63% / **0.7431** | `.../iter1/optimized.py:470` | `null` | `[]` | (`bf16[128,8192]{1,0:T(8,128)(2,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `bf16[260,8192]{1,0:T(8,128)(2,1)}`) -> (`bf16[128,8192]{1,0:T(8,128)(2,1)}`, `f32[2,128,256]{2,1,0:T(8,128)}`, `f32[2,128,4]{2,1,0:T(8,128)}`) |
| 3 | `N=128` (`15185893190131958147`) | `tpu_custom_call.3` | `custom-call` | **6.4067** | 1.16% / **6.36%** | 2.980 / 46.52% / **0.8698** | `.../iter1/optimized.py:534` | `null` | `[]` | (`f32[2,128,256]{2,1,0:T(8,128)}`, `f32[2,128,4]{2,1,0:T(8,128)}`, `bf16[128,8192]{1,0:T(8,128)(2,1)}`, `bf16[8192,256]{1,0:T(8,128)(2,1)}`) -> (`bf16[128,2048]{1,0:T(8,128)(2,1)}`, `bf16[2,128,4]{2,1,0:T(8,128)(2,1)}`) |
| 4 | `N=64` (`15830712317992997338`) | `tpu_custom_call.2` | `custom-call` | **5.1637** | 0.93% / **5.13%** | 2.577 / 49.90% / **0.9961** | `.../iter1/optimized.py:470` | `null` | `[]` | (`bf16[64,8192]{1,0:T(8,128)(2,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `bf16[260,8192]{1,0:T(8,128)(2,1)}`) -> (`bf16[64,8192]{1,0:T(8,128)(2,1)}`, `f32[2,64,256]{2,1,0:T(8,128)}`, `f32[2,64,4]{2,1,0:T(8,128)}`) |
| 5 | `N=64` (`15830712317992997338`) | `tpu_custom_call.3` | `custom-call` | **5.1195** | 0.92% / **5.08%** | 2.946 / 57.54% / **1.3552** | `.../iter1/optimized.py:534` | `null` | `[]` | (`f32[2,64,256]{2,1,0:T(8,128)}`, `f32[2,64,4]{2,1,0:T(8,128)}`, `bf16[64,8192]{1,0:T(8,128)(2,1)}`, `bf16[8192,256]{1,0:T(8,128)(2,1)}`) -> (`bf16[64,2048]{1,0:T(8,128)(2,1)}`, `bf16[2,64,4]{2,1,0:T(8,128)(2,1)}`) |
| 6 | `N=1` (`17414774392086714610`) | `tpu_custom_call.3` | `custom-call` | **4.2853** | 0.77% / **4.25%** | 2.573 / 60.03% / **1.5020** | `.../iter1/optimized.py:534` | `null` | `[]` | (`f32[2,8,256]{2,1,0:T(8,128)}`, `f32[2,8,4]{2,1,0:T(8,128)}`, `bf16[1,8192]{1,0:T(2,128)(2,1)}`, `bf16[8192,256]{1,0:T(8,128)(2,1)}`) -> (`bf16[1,2048]{1,0:T(2,128)(2,1)}`, `bf16[2,1,4]{2,1,0:T(2,128)(2,1)}`) |
| 7 | `N=1` (`17414774392086714610`) | `tpu_custom_call.2` | `custom-call` | **3.7192** | 0.67% / **3.69%** | 2.374 / 63.82% / **1.7641** | `.../iter1/optimized.py:470` | `null` | `[]` | (`bf16[1,8192]{1,0:T(2,128)(2,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `bf16[260,8192]{1,0:T(8,128)(2,1)}`) -> (`bf16[1,8192]{1,0:T(2,128)(2,1)}`, `f32[2,8,256]{2,1,0:T(8,128)}`, `f32[2,8,4]{2,1,0:T(8,128)}`) |
| 8 | `N=128` (`15185893190131958147`) | `slice_bitcast_fusion` | `fusion (kLoop)` | **1.3033** | 0.24% / **1.30%** | 1.203 / 92.32% / **12.0266** | `.../iter1/optimized.py:591` | `slice_bitcast_fusion (fused_computation)` | `slice.0 (slice)`, `bitcast.2 (bitcast)` | (`bf16[2,128,4]{2,1,0:T(8,128)(2,1)}`) -> (`bf16[128,4]{1,0:T(8,128)(2,1)}`) |
| 9 | `N=64` (`15830712317992997338`) | `slice_bitcast_fusion` | `fusion (kLoop)` | **1.2279** | 0.22% / **1.21%** | 1.098 / 89.46% / **8.4850** | `.../iter1/optimized.py:591` | `slice_bitcast_fusion (fused_computation)` | `slice.0 (slice)`, `bitcast.2 (bitcast)` | (`bf16[2,64,4]{2,1,0:T(8,128)(2,1)}`) -> (`bf16[64,4]{1,0:T(8,128)(2,1)}`) |
| 10 | `N=1` (`17414774392086714610`) | `slice_bitcast_fusion` | `fusion (kLoop)` | **1.0288** | 0.19% / **1.04%** | 0.956 / 92.94% / **13.1700** | `.../iter1/optimized.py:591` | `slice_bitcast_fusion (fused_computation)` | `slice.0 (slice)`, `bitcast.2 (bitcast)` | (`bf16[2,1,4]{2,1,0:T(2,128)(2,1)}`) -> (`bf16[1,4]{1,0:T(2,128)(2,1)}`) |

---

## 5. Static LLO Schedule, Register Pressure & Spill Analysis (`static_modelled_schedule`)

*All figures in this section come from `get_llo_static_analysis` and `get_llo_analysis` (`semantics = "static_modelled_schedule"`, compiler static VLIW schedule — NOT measured runtime hardware counters).*

| Kernel (`get_llo_analysis` name) | Static Bundles (Inner Body) | Total Insts | Static `vector` / `4*B` (VALU) | Static `scalar` / `2*B` (SALU) | EUP Issue / `1*B` | `VLD` / `3*B` | `VST` / `1*B` | MXU Push / `4*B` | `crosslane` (XLU) / `3*B` | Peak `VREG` | Spill Allocs / Bytes | Static Spill / Fill Bundles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tpu_custom_call.1` (`N=2048`, `jit_wrapped(92)`) | 11,552 (11,298) | 57,829 | **37,332 (80.79%)** | 152 (0.66%) | 2,208 (19.11%) | **7,305 (21.08%)** | **2,694 (23.32%)** | 3,136 (6.79%) | 145 (0.42%) | **67** | **681 (`679` VREGs) / 2.652 MiB** | **2,550 (22.07%) / 2,577 (22.31%)** |
| `tpu_custom_call.2` (`N=128`, `jit_wrapped(129)`) | 2,408 (2,165) | 6,763 | 3,045 (31.61%) | 183 (3.80%) | 16 (0.66%) | 1,268 (17.55%) | **638 (26.50%)** | 384 (3.99%) | 32 (0.44%) | **64** | **252 (`244` VREGs) / 976 KiB** | **366 (15.20%) / 494 (20.51%)** |
| `tpu_custom_call.3` (`N=128`, `jit_wrapped(129)`) | 1,691 (1,439) | 6,479 | **4,421 (65.36%)** | 160 (4.73%) | 352 (20.82%) | 707 (13.94%) | 354 (20.93%) | 128 (1.89%) | **0 (0.00%)** | 60 | 6 (`2` VREGs) / 8.0 KiB | 2 (0.12%) / 3 (0.18%) |
| `slice_bitcast_fusion` (`N=128`, `jit_wrapped(129)`) | 56 (56) | 66 | 0 (0.00%) | 29 (25.89%) | 0 (0.00%) | 4 (2.38%) | 4 (7.14%) | 0 (0.00%) | 0 (0.00%) | 4 | 0 / 0 B | 0 / 0 |

### Source-Line Hotspots in Static LLO Schedule (`get_llo_analysis.source_map` & `source_for_bundle`)
1. **`tpu_custom_call.1` (`N=2048`):**
   - `optimized.py:200` (`mix_gate_b = jax.nn.sigmoid(up_b).astype(jnp.bfloat16)`): **`19,456` instructions (`33.64%` of entire kernel)** — 19 VPU/EUP instructions per VREG across 1,024 f32 VREGs (`4 x [128, 2048]`).
   - `optimized.py:158` (`w_di_b = w_di_vmem_ref[...]`): `6,400` (`11.07%`); `optimized.py:192` (`up_b = dot_general(...)`): `6,272` (`10.85%`); `optimized.py:189` (`w_up_b = w_up_vmem_ref[...]`): `6,144` (`10.62%`); `optimized.py:162` (`proj_t_b = dot_general(...)`): `5,952` (`10.29%`).
   - RMSNorm (`lines 146, 151, 152, 154`): `12,800` instructions (`22.13%`).
   - **Spill origin (`source_for_bundle` on hottest VREG-67 bundles `375, 380, 384`, plus `3000, 6000, 9000`):** Peak VREG pressure (`67`) hits during `optimized.py:144, 151, 154` (loading full `[128, 2048] bf16` -> `f32`, `256` f32 VREGs = `1.0 MiB` live at once) and persists through `optimized.py:162, 192, 200` because `x_norm_branches` keeps all 4 `[128, 2048] bf16` tensors (`512` VREGs = `2.0 MiB`) live in registers across the entire Stage 1+2 and Stage 3 loops. Of `2,678` `OPCODE_VECTOR_STORE` instructions, only `144` are algorithmic output stores (`mixed_out` + `inject_out`); ~`2,534` (`~94.6%`) are spill stores!
2. **`tpu_custom_call.2` (`_decode_stage1_kernel`, `N=128`):**
   - `optimized.py:267` (`proj_b = dot_general(...)`): `2,352` (`34.78%`); `optimized.py:248` (`w_di_b = w_di_vmem_ref[...]`): `1,600` (`23.66%`); `optimized.py:254` (`x_norm_b = ...`): `1,280` (`18.93%`).
   - Peak VREG pressure (`64`) hits at bundles `651, 761, 872` (`optimized.py:254, 257, 267`) where `[128, 2048]` `x_b_f32` and `x_norm_b` overlap with `w_di_b` loads and `proj_b`, spilling `244` VREGs (`976 KiB`, `366` spill + `494` fill bundles).
3. **`tpu_custom_call.3` (`_decode_stage2_kernel`, `N=128`):**
   - `optimized.py:334` (`mix_gate_b = jax.nn.sigmoid(up_b).astype(jnp.bfloat16)`): **`2,560` instructions (`39.51%`)**. Because `bh = 1024` is half as wide and `mixed_acc_scratch` is explicit `pltpu.VMEM`, spills drop to only `2` VREGs (`8 KiB`).

---

## 6. Ranked Bottleneck Levers (Share Measured; Cause & Next Step Inferred)

| Rank | `kind` | `share_pct` (Total Profile / Active Device) | `source_tool` | `trace_name` | Summary | Recommended Next Step |
|---:|---|---:|---|---|---|---|
| 1 | `host-critical-path` | **81.83%** (IDLE) | `get_hlo_op_profile`, `aggregate_xplane_events` | — | Device sits 81.83% idle (`duty_cycle = 18.2%`) across the 12 unchained calls due to `~50–57 us` Python/PJRT host dispatch (`PjitFunction` p50 `56.1 us`, `SyncWait:507` `1,161.7 us`), pinning `test_run.out` decode times at `53.8–55.6 us` despite `1.91x–2.92x` device speedups. | Treat active XLA Ops device time as ground truth for decode (`9.0–14.8 us`) and prioritize `N=2048` (`65.4 us` device / `79.4 us` wall-clock) for benchmark `RESULT_TIME` impact. |
| 2 | `kernel-block` | **11.80%** / **64.92%** active | `get_hlo_stats`, `get_llo_static_analysis`, `list_xplane_events` | `tpu_custom_call.1` (`.../iter1/optimized.py`) | Prefill `N=2048` kernel (`65.40 us/call` vs `44.3 us` F2 floor) is co-bound by VPU saturation (`80.79%` static VALU, `33.64%` in `sigmoid(up_b)` line 200), heavy VREG spills (`679` VREGs = `2.652 MiB`, `2,550` spill / `2,577` fill bundles), and `9.73 us` (`14.87%`) cold-start DMA prologue/epilogue wait (`0.000 us` steady-state wait). | Put `x_norm` in explicit `pltpu.VMEM` scratch and sub-tile `H=2048` into `512`–`1024`-col chunks to kill the `2.65 MiB` spills; optimize `sigmoid(up_b)` VPU cost (parity-verified); async-prefetch `w_up` (`4 MiB`) during Stage 1+2 to hide `~3.7 us` of the `8.97 us` cold-start prologue. |
| 3 | `kernel-block` | **2.88%** / **15.84%** active | `get_hlo_stats`, `get_llo_static_analysis`, `list_xplane_events` | `tpu_custom_call.2` (`.../iter1/optimized.py`) | Decode Stage 1 (`_decode_stage1_kernel`, `3.72–7.07 us/call`) spends `42.6%–63.8%` (`2.37–3.02 us/call`, `wait/compute = 0.74–1.76`) in DMA `SyncWait` over a 2-step grid, and at `N=128` spills `244` VREGs (`976 KiB`, `366` spill / `494` fill bundles). | Sub-tile `H=2048` (`1024`-col chunks) in `_decode_stage1_kernel` to cut `N=128` spills, and evaluate 1-call fused decode for `N<=64` to eliminate the inter-stage HBM round-trip and second prologue. |
| 4 | `kernel-block` | **2.85%** / **15.70%** active | `get_hlo_stats`, `get_llo_static_analysis`, `list_xplane_events` | `tpu_custom_call.3` (`.../iter1/optimized.py`) | Decode Stage 2 (`_decode_stage2_kernel`, `4.29–6.41 us/call`) spends `46.5%–60.0%` (`2.57–2.98 us/call`, `wait/compute = 0.87–1.50`) in DMA `SyncWait` loading `x_norm`/partials + `w_up` across 4 branches, with `65.36%` static VALU (`39.51%` in `sigmoid(up_b)` line 334) and minimal spills (`2` VREGs). | Eliminate the duplicate `inject_dup` `[2, N, 4]` output (emit `inject_gate` `[N, 4]` directly from core 0) and apply the same `sigmoid(up_b)` VPU reduction used in prefill. |
| 5 | `other` | **0.64%** / **3.54%** active (**8.8%–11.4%** of decode) | `get_hlo_op_profile`, `list_xplane_events` | `slice_bitcast_fusion` | Standalone `slice_bitcast_fusion` (`inject_gate = inject_dup[0]` at `optimized.py:591`) costs `1.03–1.31 us/call` (`89.5%–93.7%` pure HBM DMA `SyncWait`) to slice `24–3,072 bytes` (`0.00%–0.06%` HBM roofline). | Remove `inject_dup[0]` outside `_decode_stage2_kernel` (write `[N_in, 4]` directly inside Stage 2 or predicate store to core 0) to eliminate this entire HLO op (`~1.1–1.3 us` direct decode device saving). |

---

## 7. Saved Raw XProf Tool Outputs

All raw XProf CLI JSONs, stderr logs, and Events DB query row dumps are saved under:
`~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-diagnostics/k03_iter1/tools/`

---

## What binds

Routing each Iteration 2 optimization by what the trace actually proves limits each regime:

1. **Relayouts / XLU transposes — NOT binding (do not chase):**
   - **Evidence (measured + static LLO):** `detect_layout_mismatch_copies` and `detect_unfused_reshapes` report zero bottlenecks (all 3 baseline `reshape`/`copy` ops costing `179.13 us/call` at `N=2048` are completely eliminated). Static `crosslane` (`XLU`) usage is `145` instructions (`0.42%` of XLU slots) in `tpu_custom_call.1`, `32` (`0.44%`) in `tpu_custom_call.2`, and `0` (`0.00%`) in `tpu_custom_call.3`.
   - **Route:** No layout or XLU transpose work needed.

2. **Saturated VPU on the critical path — CO-PRIMARY BINDING LIMIT for Prefill `N=2048` (`tpu_custom_call.1`) and compute bottleneck in Decode Stage 2 (`tpu_custom_call.3`):**
   - **Evidence (measured timeline + static LLO):** `tpu_custom_call.1` spends `55.67 us/call` in non-DMA compute (`6.96 us/tile` x 8 tiles, `0.000 us` steady-state DMA wait) vs the `42.3 us` external MXU floor. Its static VLIW schedule (`11,552` bundles) is packed to **`80.79%` VALU slot utilization** (`37,332 / 46,208` `vector` instructions; `82.61%` inside the `11,298`-bundle compute body), with **`19,456` instructions (`33.64%` of the entire kernel)** in a single line: `optimized.py:200` (`mix_gate_b = jax.nn.sigmoid(up_b).astype(jnp.bfloat16)`), which expands guarded logistic across `1,024` f32 VREGs plus bf16->f32 round-trip unpacks on line 201. In `tpu_custom_call.3` (`N=128`), `optimized.py:334` (`sigmoid(up_b)`) is similarly `39.51%` of all static instructions (`65.36%` VALU).
   - **Unmeasured caveat:** Because hardware counters are absent (`NO_PERF_COUNTERS`), runtime VPU stall cycles and actual TensorCore clock frequency are not directly measured by the trace; this conclusion rests on the compiler's `static_modelled_schedule` corroborated by `91,488` static loop bundles matching `55.67 us` at `~1.64 GHz` effective issue rate.
   - **Route:** Reduce VPU instructions in `sigmoid(up_b)` + `term_b` (test whether `0.5 * (1 + tanh(0.5 * x))` or fast reciprocal-exp `1 / (1 + exp(-x))` and/or keeping `mix_gate_b` in f32 without bf16 round-trip satisfies numerical parity) while keeping MXU matmuls overlapped.

3. **Register spills — CO-PRIMARY BINDING LIMIT for Prefill `N=2048` (`tpu_custom_call.1`) and Decode Stage 1 (`tpu_custom_call.2` at `N=128`):**
   - **Evidence (static LLO):** `tpu_custom_call.1` spills **`679` VREGs (`2.652 MiB`)** across **`2,550` static spill bundles (`22.07%`)** and **`2,577` static fill bundles (`22.31%`)**, reaching peak `VREG = 67` at `optimized.py:144, 151` (`source_for_bundle` on bundles `375, 380, 384`). Roughly **`94.6%` (`~2,534` of `2,678`) of all `OPCODE_VECTOR_STORE` instructions** (consuming `23.32%` of the 1-wide `vector_store` pipe) are register spills caused by (a) holding all 4 `[128, 2048]` `x_norm_branches` (`2.0 MiB` = `512` VREGs) as VREG values across Stage 1+2 into Stage 3, and (b) materializing full `[128, 2048]` f32 tiles (`256` VREGs) in registers at once. `tpu_custom_call.2` (`N=128`) similarly spills **`244` VREGs (`976 KiB`, `366` spill / `494` fill bundles = `15.2%/20.5%`)** at `optimized.py:254, 257, 267`, whereas `tpu_custom_call.3` (`bh=1024` + explicit `pltpu.VMEM` scratch) spills only `2` VREGs (`8 KiB`).
   - **Route:** Move `x_norm` storage into an explicit `pltpu.VMEM` scratch ref (`bf16[4, tn, H]` or per-branch scratch) and sub-tile the `H=2048` inner dimension into `512` or `1024` columns inside both `kernel` (`N=2048`) and `_decode_stage1_kernel` (`N=128`) to eliminate spill/fill traffic and free the 1-wide `VST` and VLD pipes.

4. **DMA wait — PRIMARY DEVICE-TIME LIMIT for Decode (`N=128, 64, 1`) and `9.73 us` (`14.87%`) Cold-Start/Drain Tax in Prefill (`N=2048`):**
   - **Evidence (measured `Tensor Core Sync Flag`):**
     - **Prefill `N=2048`:** Steady-state loop DMA wait is **`0.000 us`** (100% hidden), but cold-start prologue (`8.97 us`: `SyncWait:53` `2.42 us` + `SyncWait:52` `3.47 us` + `SyncWait:57` `3.08 us`, loading `10.16 MiB` of stationary `w_down_inject` + `w_up` + `norm_scale` + tile-0 `x`) plus epilogue drain (`0.76 us`: `SyncWait:56`) adds **`9.73 us/call` (`14.87%`, `wait/compute = 0.1747`)**.
     - **Decode (`N=128, 64, 1`):** In-op DMA `SyncWait` consumes **`48.70%` (`7.20 us`, ratio `0.949`) at `N=128`**, **`57.52%` (`6.62 us`, ratio `1.354`) at `N=64`**, and **`65.34%` (`5.90 us`, ratio `1.885`) at `N=1`** on `TPU:0`. Both `tpu_custom_call.2` and `tpu_custom_call.3` suffer exposed cold-start/drain waits across their 2-step and 4-step pipelines, AND `slice_bitcast_fusion` adds `0.96–1.21 us` (`90%–93%` DMA wait) per decode call for `24–3,072 bytes`.
   - **Unmeasured caveat:** The trace has no HBM bandwidth counters (`NO_PERF_COUNTERS`), so comparing decode's `5.90–7.20 us` DMA wait against the `3.74–4.88 us` single-pass HBM streaming floor relies on the external `2.275 TB/s` measurement from `hw_probes/hbm_bandwidth_arms.txt`, not a trace-measured bandwidth.
   - **Route:** (a) In Prefill `N=2048`, explicitly `pltpu.async_copy` `w_up` (`4.00 MiB`, `~3.7 us`) into VMEM scratch while tile 0 runs Stage 1+2 (`RMSNorm + w_down_inject`) instead of blocking the tile-0 prologue on `w_up`. (b) In Decode, immediately eliminate `slice_bitcast_fusion` (`~1.1–1.3 us` saving) by emitting `inject_gate` `[N_in, 4]` directly from Stage 2 without a `[2, N, 4]` duplicate slice, and test whether fusing `N<=64` into a single `pallas_call` (or keeping `w_up` prefetch overlapping Stage 1) beats the 2-call Megacore split's double prologue + HBM `x_norm` round-trip.

5. **Ratio to the floor widening as work is removed (Fixed cost binds, not the modelled resource) — BINDS HARNESS WALL-CLOCK TIME (`test_run.out`) FOR ALL DECODE SHAPES (`N=128, 64, 1`) AND LIMITS SMALL-`N` DEVICE SCALING:**
   - **Evidence (measured `cpu:0` host trace + `test_run.out` + `XLA Ops`):**
     - **Wall-clock benchmark (`test_run.out`):** As work shrinks from `N=2048 -> 128 -> 64 -> 1`, `OPT_TIME / F2_floor` widens monotonically: **`1.79x` (`79.4 us`) -> `7.80x` (`53.8 us`) -> `8.64x` (`54.4 us`) -> `9.76x` (`55.6 us`)**. Host timeline events in this trace directly prove why: `PjitFunction(jit(wrapped))` costs **`50.3–57.0 us` (p50 `56.1 us`)** and `PJRT_LoadedExecutable_Execute` costs **`39.4–54.7 us` (p50 `44.4 us`)** per unchained call, leaving TPU chip 0 `81.83%` idle (`SyncWait:507` `1,161.7 us`). Thus **host dispatch fixed cost (`~50–56 us`)**, not HBM or MXU, binds `test_run.out` for all 3 decode configs (`N=128, 64, 1`).
     - **Device-clock decode scaling:** Even on device (`XLA Ops`), `active / pure_HBM` (`3.03x` at `N=128`, `2.67x` at `N=64`, `2.41x` at `N=1`) is elevated by **3 separate HLO dispatches** (`tpu_custom_call.2` + `tpu_custom_call.3` + `slice_bitcast_fusion`) incurring per-call fixed launch/sync overhead.
   - **Unmeasured caveat:** While the `~50–56 us` host-dispatch floor IS directly measured in this trace (`cpu:0` events), the `2.0 us/pallas_call` device intercept used in the F2 floor model comes from external `hw_probes/pallas_call_intercept_chained_clock.txt` rather than a sweep inside this trace.
   - **Route:** Do NOT expect decode device-time optimizations (below `~15 us`) to break the `~53–56 us` unchained `test_run.out` wall-clock floor — validate decode improvements (such as removing `slice_bitcast_fusion`) via **XProf active device time** (which directly governs production serving steps where XLA chains ops on device with no Python/PJRT dispatch gap). For Iteration 2's largest win on **both** production step share (`40%` weight) and benchmark `RESULT_TIME`, focus first on `tpu_custom_call.1` (`N=2048`: `65.40 -> ~45–50 us` device time via spill elimination + `sigmoid` VPU reduction + `w_up` prologue overlap).
