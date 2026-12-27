# k03 Test-Harness Baseline Device Profile Summary

**Tooling:** `xprof 2.24.4` (local XProf CLI)
**Run ID:** `20261226T215255Z-7134f90819ed`
**Hardware:** TPU v5 (`TPU v5p` Megacore; `device_core_count=8`, `host_count=1`, host `<tpu-worker-node>`; `peak_flop_rate=236,700 GFLOP/s`, `peak_hbm_bw=1,287.45 GiB/s` = `1,382.39 GB/s`, `hbm_ridge_point=171.225 FLOP/byte`, `megacore=1.0`)
**Workload:** Standalone plain-JAX baseline (`base.py`, Qwen4-35B-A3B Hyper-Connections `GatedResidual`: grouped RMSNorm + merged low-rank down/inject projection + up projection + gated branch mix), 20 profiled invocations of `jit_wrapped` per config.
**Custom Calls:** **0** across all three traces (`custom_call_duration_us=0.0`, `has_opaque_custom_calls=false`, `flops_provenance=xla_cost_model`). All operations are standard XLA fusions, reshapes, copies, reductions, broadcasts, and async DMA prefetch copies.

## 1. Executive Summary & Base Kernel Device Time (Measured)

Because the test harness emits no XProf step markers, `get_overview` (`steptime_ms_average`) and `get_kpi_metrics` (`step_time_ms`) report `"0.00"`, and `get_step_trace` returns `NO_DATA`. True per-call device timing is measured directly from `get_kernel_stats`, `get_hlo_stats`, `aggregate_xplane_events`, and `query_events_db`.

On TPU v5 Megacore chip 0, each `jit_wrapped` invocation executes concurrently across both TensorCores (`/device:TPU:0` and `/device:TPU:1`), so `get_hlo_stats` counts `40` occurrences (`20 calls x 2 cores`) and sums self time across both cores. Active device op time per call (`XLA Ops` disjoint union / `SUM(self_time_ns)` per core) is tightly consistent across all 20 calls (`<1.8 us` spread), whereas `XLA Modules` and wall-to-wall trace spans for `config1` (`N=64`) and `config2` (`N=1`) include substantial host-dispatch idle and intra-module lead-in wait.

| Config | Token Count `N` | HLO Module | Active Device Time / Call (`TPU:0`, `us`) | Active Device Time / Call (`TPU:1`, `us`) | `XLA Modules` Avg / p50 (`TPU:0`, `us`) | Wall-to-Wall Span / Call (`TPU:0`, `us`) | Inter-Call Gap Avg (`TPU:0`, `us`) | Duty Cycle | `IDLE` Share (`get_hlo_op_profile`) | Roofline / HBM BW Eff. | `bound_by` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `config0` | 2048 | `jit_wrapped(1487489264434279677)` | **431.768** (p50 431.740, 429.00–434.45) | 431.790 | 432.660 / 432.559 | 433.84 | 1.24 | 98.8% | 0.82% | 77.03% (991.71 GiB/s) | HBM |
| `config1` | 64 | `jit_wrapped(15673274905604161611)` | **33.580** (p50 33.795, 32.52–34.27) | 33.566 | 40.411 / 34.805 | 54.03 | 14.33 | 61.0% | 39.48% | 21.51% (276.96 GiB/s) | HBM |
| `config2` | 1 | `jit_wrapped(10818765496349125790)` | **17.220** (p50 17.230, 16.81–17.51) | 17.228 | 36.227 / 23.569 | 60.85 | 25.92 | 28.6% | 71.79% | 5.20% (66.99 GiB/s) | HBM |

**Key Formulas (Arithmetic on Measured Tool Outputs):**
- `device_time_per_call_us` = `get_kernel_stats.total_device_duration_us / 20` on `/device:TPU:0`, identically confirmed by `query_events_db` `AVG(SUM(self_time_ns)/1000.0)` per `XLA Modules` invocation and by `get_hlo_stats.total_self_time_ms_all_records * 1000 / 40` across both Megacore cores.
- `wall_to_wall_span_per_call_us` = `(last_end_ns - first_start_ns) / 1000 / 20` on `TPU:0` (`XLA Modules`, from `events_db_info`).

## 2. Trace Coverage & What the Tools Could Not See

### Coverage (Measured)
- **Host & Devices Traced:** Single host `<tpu-worker-node>` carrying 8 TPU v5 TensorCore planes (`/device:TPU:0` through `/device:TPU:7`, representing 4 Megacore chips), plus `#Chip0..3 Misc`, `/device:CUSTOM:Megascale Trace`, and `/host:CPU`.
- **Devices with XLA Op Events:** Only Megacore chip 0 (`/device:TPU:0` and `/device:TPU:1`) executed the workload, with identical `XLA Ops` event counts on both halves:
  - `config0` (`N=2048`, session `2026_12_26_22_49_22`, read in `12.89s`): `/device:TPU:0` = **380**, `/device:TPU:1` = **380** (19 HLO ops x 20 calls). `/device:TPU:2..7`: **0** `XLA Ops` (only `Tensor Core Sync Flag` events).
  - `config1` (`N=64`, session `2026_12_26_22_49_44`, read in `11.63s`): `/device:TPU:0` = **420**, `/device:TPU:1` = **420** (21 HLO ops x 20 calls). `/device:TPU:2..7`: **0** `XLA Ops` (only `Tensor Core Sync Flag` events).
  - `config2` (`N=1`, session `2026_12_26_22_50_04`, read in `11.72s`): `/device:TPU:0` = **480**, `/device:TPU:1` = **480** (24 HLO ops x 20 calls). `/device:TPU:2..7`: **0** `XLA Ops` (only `Tensor Core Sync Flag` events).
- **Single-chip scope:** Because the standalone harness runs on 1 JAX device (Megacore chip 0 = 2 TensorCores), rankings cover chip 0 only; chips 1–3 (`/device:TPU:2..7`) were idle.

### Visibility Limits & Caveats (Measured)
- **Hardware Performance Counters (`mxu_utilization_percent`):** Reported as `null` (`status: unavailable`) by `get_overview` and `get_kpi_metrics` across all three traces, and `get_kernel_utilization` returned `devices: []` — hardware MXU/HBM performance counters were not captured or reduced. Therefore measured MXU utilization is **unknown** (not 0%). Do not substitute `compute_efficiency_percent` (`8.53%` / `2.09%` / `0.04%`), which is an XLA static cost-model FLOP rate.
- **Step Markers:** Absent from all three traces (`get_overview.steptime_ms_average="0.00"`, `get_step_trace` `NO_DATA`, `check_host_boundness` `INSUFFICIENT_DATA`).
- **Compile-Time LLO Info:** Present (`get_llo_analysis.success = true` on all three traces: 159,706 / 87,496 / 58,564 static LLO instructions across 38 / 39 / 45 modules, including 12 / 13 / 19 `jit_wrapped` kernels). Notably, static LLO instruction counts show **3,712 MXU instructions** for `config0`, **640 MXU instructions** for `config1`, and **0 MXU instructions** for `config2` (where XLA lowered both matmuls to VPU `multiply_reduce_fusion` loops). Runtime custom-call LLO lanes (`LLO Ops`) are absent (`inspect_capture.capture_valid_for_llo_analysis = false`), as expected because there are 0 custom calls.
- **Cost Model Coverage:** Because there are **0 custom calls** (`has_opaque_custom_calls=false`, `flops_provenance=xla_cost_model`), the XLA roofline model sees 100% of executed HLO ops.

## 3. Per-Trace Breakdown, Top 10 Hot Ops, Provenance, Fusion & Call Shapes

### 3.1 `config0` (`N = 2048`, session `2026_12_26_22_49_22`)

- **Resolved Trace Path:** `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/harness_check/config0/tensorboard/plugins/profile/2026_12_26_22_49_22`
- **HLO Module:** `jit_wrapped(1487489264434279677)` (19 HLO ops, `read_duration_seconds=12.89s`)
- **Device Time (Measured):** Active `XLA Ops` = **431.768 us/call** on `TPU:0` (`p50=431.740 us`, `min–max=428.995–434.446 us`; `total_device_duration_us=8635.359 us` over 20 calls) and **431.790 us/call** on `TPU:1` (`total_device_duration_us=8635.797 us`). Combined 2-core self time (`get_hlo_stats`) = `17.2715 ms` across `40` core-calls (`431.788 us/call`). `XLA Modules` avg = **432.660 us** (`p50=432.559 us`, `avg_lead_in=0.512 us`) on `TPU:0`, **435.835 us** (`p50=432.614 us`) on `TPU:1`.
- **Roofline Summary (Measured / Cost Model):** `bound_by=HBM`, `bottleneck_operational_intensity=18.9532 FLOP/byte` vs `hbm_ridge_point=171.225 FLOP/byte` (firmly HBM-bound), `roofline_efficiency=77.03%`, `hbm_bw=991.71 GiB/s` (`77.03%` of `1287.45 GiB/s`), `compute_efficiency=8.53%` (cost-model FLOP rate, not MXU), `peak_hbm_gib=0.35 GiB`, `duty_cycle=98.8%`.

#### Category Breakdown (`get_hlo_op_profile`, Measured)

| Category | Total Self Time (2 cores, 20 calls, `ms`) | Share of Total Profile Time | Op Count | Top Op |
|---|---:|---:|---:|---|
| `data formatting` | 7.1654 | 41.15% | 3 | `reshape.9` |
| `loop fusion` | 3.8390 | 22.04% | 5 | `fusion.1` |
| `reduce` | 2.6529 | 15.23% | 2 | `reduce_sum.15` |
| `convolution fusion` | 2.5274 | 14.51% | 2 | `convert_multiply_fusion.2` |
| `broadcast` | 1.0704 | 6.15% | 1 | `broadcast.7` |
| `IDLE` | 0.1430 | 0.82% | 1 | `IDLE` |
| `copy-done` | 0.0150 | 0.09% | 3 | `copy-done.1` |
| `copy-start` | 0.0015 | 0.01% | 3 | `copy-start` |

#### Top 10 Hot Ops by Device Time (Measured; 0 Custom Calls Present)

| Rank | `trace_name` | `hlo_op` | `per_call_us` (`get_kernel_stats`, 40 core-calls) | Share of Profile Time | `source` | `fusion` | `fused_with` | `call_shapes` (`operands -> outputs`) |
|---:|---|---|---:|---:|---|---|---|---|
| 1 | `reshape.9` | `reshape` | 60.5896 | 13.92% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:58` | `null` | `[]` | (`f32[2048,8192]{1,0:T(8,128)}`) -> (`f32[2048,4,2048]{2,1,0:T(4,128)}`) |
| 2 | `reshape.2` | `reshape` | 60.2480 | 13.84% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:38` | `null` | `[]` | (`f32[2048,8192]{1,0:T(8,128)}`) -> (`f32[2048,4,2048]{2,1,0:T(4,128)}`) |
| 3 | `copy.3` | `copy` | 58.2973 | 13.39% | `empty in trace` | `null` | `[]` | (`f32[256,8,4,2048]{3,2,1,0:T(4,128)}`) -> (`f32[256,8,4,2048]{3,1,2,0:T(8,128)}`) |
| 4 | `convert_multiply_fusion.2` | `fusion (kOutput)` | 41.8838 | 9.62% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:53` | `convert_multiply_fusion.2 (fused_computation.9)` | `broadcast.13 (broadcast)`, `slice.5 (slice)`, `broadcast.19 (broadcast)`, `neg.16 (negate)`, `exp.14 (exponential)`, `add.16 (add)`, `div.8 (divide)`, `mul.29 (multiply)`, `convert_element_type.24 (convert)`, `bitcast.3 (bitcast)`, `convolution.12 (convolution)`, `neg.14 (negate)`, `exp.12 (exponential)`, `add.14 (add)`, `div.5 (divide)`, `convert_element_type.21 (convert)`, `convert_element_type.19 (convert)`, `convert_element_type.18 (convert)`, `mul.26 (multiply)` | (`bf16[2048,8192]{1,0:T(8,128)(2,1)S(1)}`, `bf16[8192,256]{1,0:T(8,128)(2,1)S(1)}`, `f32[2048,260]{0,1:T(8,128)}`) -> (`f32[2048,8192]{1,0:T(8,128)}`) |
| 5 | `fusion.1` | `fusion (kLoop)` | 40.9291 | 9.40% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:42` | `fusion.1 (fused_computation.3)` | `convert_element_type.16 (convert)`, `mul.13 (multiply)`, `mul.27 (broadcast)`, `mul.12 (multiply)`, `convert_element_type.6 (convert)` | (`f32[2048,8192]{1,0:T(8,128)}`, `bf16[2048,8192]{1,0:T(8,128)(2,1)}`, `f32[8192]{0:T(1024)S(1)}`) -> (`bf16[2048,8192]{1,0:T(8,128)(2,1)S(1)}`) |
| 6 | `convert_multiply_fusion.1` | `fusion (kLoop)` | 40.5699 | 9.32% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:38` | `convert_multiply_fusion.1 (fused_computation.1)` | `convert_element_type.3 (convert)`, `mul.5 (multiply)` | (`bf16[2048,8192]{1,0:T(8,128)(2,1)}`) -> (`f32[2048,8192]{1,0:T(8,128)}`) |
| 7 | `reduce_sum.15` | `reduce` | 36.5499 | 8.40% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:56` | `null` | `[]` | (`f32[2048,4,2048]{2,1,0:T(4,128)}`, `f32[]{:T(128)}`) -> (`f32[2048,2048]{1,0:T(8,128)}`) |
| 8 | `reduce_sum.14` | `reduce` | 29.7713 | 6.84% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:38` | `null` | `[]` | (`f32[2048,4,2048]{2,1,0:T(4,128)}`, `f32[]{:T(128)}`) -> (`f32[2048,4]{1,0:T(8,128)}`) |
| 9 | `broadcast.7` | `broadcast` | 26.7590 | 6.15% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:39` | `null` | `[]` | (`f32[2048,4]{1,0:T(8,128)S(1)}`) -> (`f32[2048,4,2048]{2,1,0:T(4,128)}`) |
| 10 | `convolution_multiply_fusion` | `fusion (kOutput)` | 21.2989 | 4.89% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:45` | `convolution_multiply_fusion (fused_computation.11)` | `bitcast.2 (bitcast)`, `bitcast.4 (bitcast)`, `convolution.13 (convolution)`, `broadcast.15 (broadcast)`, `multiply.6 (multiply)` | (`bf16[2048,8192]{1,0:T(8,128)(2,1)S(1)}`, `bf16[260,8192]{1,0:T(8,128)(2,1)S(1)}`) -> (`f32[2048,260]{0,1:T(8,128)}`) |

#### Ranked Bottleneck Levers — `config0` (Share Measured; Cause & Next Step Inferred)

| Rank | `kind` | `share_pct` | `pct_of_roofline` | `source_tool` | Summary | Recommended Next Step |
|---:|---|---:|---:|---|---|---|
| 1 | `other` | 41.15% | N/A | `get_hlo_op_profile` | Unfused HBM-bound data-formatting reshapes and layout copies (reshape.9 13.92%, reshape.2 13.84%, copy.3 13.39%; 179.13 us/call combined) caused by (2048,8192) <-> (2048,4,2048) tile changes T(8,128) <-> T(4,128) materializing 64 MiB f32 tensors to HBM. | Fuse grouped RMSNorm, scaling, and 4-branch weighted reduction in a VMEM-resident Pallas/Mosaic kernel to eliminate all three 0-FLOP HBM layout round-trips. |
| 2 | `other` | 22.04% | N/A | `get_hlo_op_profile` | Unfused HBM-bound elementwise loop fusions (fusion.1 9.40%, convert_multiply_fusion.1 9.32%, multiply_convert_fusion 2.65%, add_rsqrt_fusion 0.39%, fusion.11 0.28%) streaming [2048,8192] tensors through HBM across 5 passes. | Keep x_f32, normalized x_norm, and final 0.25*sum->bf16 cast in VMEM so hyper_input is read once from HBM. |
| 3 | `other` | 15.23% | N/A | `get_hlo_op_profile` | Unfused HBM-bound reductions (reduce_sum.15 8.40% / 36.55 us/call, reduce_sum.14 6.84% / 29.77 us/call) reading reshaped f32[2048,4,2048] tensors from HBM. | Fold grouped variance reduction and 4-branch mix reduction into VMEM tiles alongside normalization and up-projection. |
| 4 | `other` | 14.51% | N/A | `get_hlo_op_profile` | Two MXU matmul convolution fusions (convert_multiply_fusion.2 9.62% / 41.88 us/call HBM-bound at 59.76% roofline; convolution_multiply_fusion 4.89% / 21.30 us/call Compute-bound at 86.53% roofline). | Fuse the 4-branch mix reduction directly into the up-projection epilogue in VMEM so f32[2048,8192] is never written to HBM. |
| 5 | `other` | 6.15% | 90.71% | `get_hlo_op_profile, get_roofline_model` | Standalone HBM-bound broadcast.7 (26.76 us/call, 90.71% HBM roofline) materializing f32[2048,4,2048] inverse-RMS values to HBM ahead of copy.3. | Broadcast rsqrt scales in VMEM registers during normalization instead of writing a 64 MiB intermediate. |

### 3.2 `config1` (`N = 64`, session `2026_12_26_22_49_44`)

- **Resolved Trace Path:** `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/harness_check/config1/tensorboard/plugins/profile/2026_12_26_22_49_44`
- **HLO Module:** `jit_wrapped(15673274905604161611)` (21 HLO ops, `read_duration_seconds=11.63s`)
- **Device Time (Measured):** Active `XLA Ops` = **33.580 us/call** on `TPU:0` (`p50=33.795 us`, `min–max=32.522–34.275 us`; `total_device_duration_us=671.591 us` over 20 calls) and **33.566 us/call** on `TPU:1` (`total_device_duration_us=671.314 us`). Combined 2-core self time (`get_hlo_stats`) = `1.3433 ms` across `40` core-calls (`33.582 us/call`). `XLA Modules` avg = **40.411 us** (`p50=34.805 us`, `avg_lead_in=6.596 us`) on `TPU:0`, **39.058 us** (`p50=34.627 us`) on `TPU:1`.
- **Roofline Summary (Measured / Cost Model):** `bound_by=HBM`, `bottleneck_operational_intensity=16.6402 FLOP/byte` vs `hbm_ridge_point=171.225 FLOP/byte` (firmly HBM-bound), `roofline_efficiency=21.51%`, `hbm_bw=276.96 GiB/s` (`21.51%` of `1287.45 GiB/s`), `compute_efficiency=2.09%` (cost-model FLOP rate, not MXU), `peak_hbm_gib=0.03 GiB`, `duty_cycle=61.0%`.

#### Category Breakdown (`get_hlo_op_profile`, Measured)

| Category | Total Self Time (2 cores, 20 calls, `ms`) | Share of Total Profile Time | Op Count | Top Op |
|---|---:|---:|---:|---|
| `IDLE` | 0.8762 | 39.48% | 1 | `IDLE` |
| `data formatting` | 0.4390 | 19.78% | 3 | `reshape.9` |
| `loop fusion` | 0.3125 | 14.08% | 5 | `convert_multiply_fusion.1` |
| `convolution fusion` | 0.2594 | 11.69% | 2 | `convert_multiply_fusion.2` |
| `reduce` | 0.2474 | 11.15% | 2 | `reduce_sum.15` |
| `broadcast` | 0.0707 | 3.19% | 1 | `broadcast.7` |
| `copy-done` | 0.0124 | 0.56% | 4 | `copy-done.2` |
| `copy-start` | 0.0020 | 0.09% | 4 | `copy-start` |

#### Top 10 Hot Ops by Device Time (Measured; 0 Custom Calls Present)

| Rank | `trace_name` | `hlo_op` | `per_call_us` (`get_kernel_stats`, 40 core-calls) | Share of Profile Time | `source` | `fusion` | `fused_with` | `call_shapes` (`operands -> outputs`) |
|---:|---|---|---:|---:|---|---|---|---|
| 1 | `reshape.9` | `reshape` | 4.4375 | 8.00% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:58` | `null` | `[]` | (`f32[64,8192]{1,0:T(8,128)}`) -> (`f32[64,4,2048]{2,1,0:T(4,128)}`) |
| 2 | `convert_multiply_fusion.2` | `fusion (kOutput)` | 3.7073 | 6.68% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:53` | `convert_multiply_fusion.2 (fused_computation.9)` | `broadcast.13 (broadcast)`, `slice.5 (slice)`, `broadcast.19 (broadcast)`, `neg.16 (negate)`, `exp.14 (exponential)`, `add.16 (add)`, `div.8 (divide)`, `mul.29 (multiply)`, `convert_element_type.24 (convert)`, `bitcast.3 (bitcast)`, `convolution.12 (convolution)`, `neg.14 (negate)`, `exp.12 (exponential)`, `add.14 (add)`, `div.5 (divide)`, `convert_element_type.21 (convert)`, `convert_element_type.19 (convert)`, `convert_element_type.18 (convert)`, `mul.26 (multiply)` | (`bf16[64,8192]{1,0:T(8,128)(2,1)S(1)}`, `bf16[8192,256]{1,0:T(8,128)(2,1)S(1)}`, `f32[64,260]{1,0:T(8,128)}`) -> (`f32[64,8192]{1,0:T(8,128)}`) |
| 3 | `reduce_sum.15` | `reduce` | 3.6996 | 6.67% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:56` | `null` | `[]` | (`f32[64,4,2048]{2,1,0:T(4,128)}`, `f32[]{:T(128)}`) -> (`f32[64,2048]{1,0:T(8,128)}`) |
| 4 | `copy.3` | `copy` | 3.6423 | 6.56% | `empty in trace` | `null` | `[]` | (`f32[8,8,4,2048]{3,2,1,0:T(4,128)}`) -> (`f32[8,8,4,2048]{3,1,2,0:T(8,128)}`) |
| 5 | `reshape.2` | `reshape` | 2.8947 | 5.22% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:38` | `null` | `[]` | (`f32[64,8192]{1,0:T(8,128)S(1)}`) -> (`f32[64,4,2048]{2,1,0:T(4,128)}`) |
| 6 | `convolution_multiply_fusion` | `fusion (kOutput)` | 2.7764 | 5.00% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:45` | `convolution_multiply_fusion (fused_computation.11)` | `bitcast.2 (bitcast)`, `bitcast.4 (bitcast)`, `convolution.13 (convolution)`, `broadcast.15 (broadcast)`, `multiply.6 (multiply)` | (`bf16[64,8192]{1,0:T(8,128)(2,1)S(1)}`, `bf16[260,8192]{1,0:T(8,128)(2,1)S(1)}`) -> (`f32[64,260]{1,0:T(8,128)}`) |
| 7 | `reduce_sum.14` | `reduce` | 2.4843 | 4.48% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:38` | `null` | `[]` | (`f32[64,4,2048]{2,1,0:T(4,128)}`, `f32[]{:T(128)}`) -> (`f32[64,4]{1,0:T(8,128)}`) |
| 8 | `convert_multiply_fusion.1` | `fusion (kLoop)` | 2.1363 | 3.85% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:38` | `convert_multiply_fusion.1 (fused_computation.1)` | `convert_element_type.3 (convert)`, `mul.5 (multiply)` | (`bf16[64,8192]{1,0:T(8,128)(2,1)}`) -> (`f32[64,8192]{1,0:T(8,128)S(1)}`) |
| 9 | `fusion.1` | `fusion (kLoop)` | 2.0959 | 3.78% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:42` | `fusion.1 (fused_computation.3)` | `convert_element_type.16 (convert)`, `mul.13 (multiply)`, `mul.27 (broadcast)`, `mul.12 (multiply)`, `convert_element_type.6 (convert)` | (`f32[64,8192]{1,0:T(8,128)}`, `bf16[64,8192]{1,0:T(8,128)(2,1)S(1)}`, `f32[8192]{0:T(1024)S(1)}`) -> (`bf16[64,8192]{1,0:T(8,128)(2,1)S(1)}`) |
| 10 | `broadcast.7` | `broadcast` | 1.7681 | 3.19% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:39` | `null` | `[]` | (`f32[64,4]{1,0:T(8,128)S(1)}`) -> (`f32[64,4,2048]{2,1,0:T(4,128)}`) |

#### Ranked Bottleneck Levers — `config1` (Share Measured; Cause & Next Step Inferred)

| Rank | `kind` | `share_pct` | `pct_of_roofline` | `source_tool` | Summary | Recommended Next Step |
|---:|---|---:|---:|---|---|---|
| 1 | `host-critical-path` | 39.48% | N/A | `get_hlo_op_profile, query_events_db` | Device IDLE (39.48% of profile time; duty cycle 61.0%) from inter-call host dispatch gaps (14.33 us avg on TPU:0) and intra-module lead-in wait (6.60 us avg) surrounding the 33.58 us kernel. | Use active XLA Ops device time (33.58 us/call) rather than host wall-clock time (54.03 us/call) for N=64 harness benchmarks. |
| 2 | `other` | 19.78% | N/A | `get_hlo_op_profile` | Unfused HBM-bound data-formatting reshapes and layout copies (reshape.9 8.00% / 4.44 us, copy.3 6.56% / 3.64 us, reshape.2 5.22% / 2.89 us; 10.97 us/call = 32.7% of active device time) running at 26.2-41.7% HBM roofline. | Fuse grouped RMSNorm, scaling, and branch-mix in VMEM to remove all three layout/reshape dispatches. |
| 3 | `other` | 14.08% | N/A | `get_hlo_op_profile` | Unfused elementwise loop fusions (5 ops: convert_multiply_fusion.1, fusion.1, multiply_convert_fusion, fusion.10, add_rsqrt_fusion; 7.81 us/call = 23.3% of active device time) achieving 0.05-36.19% HBM roofline due to small [64,8192] buffers and per-op launch overhead. | Collapse the 21 separate HLO dispatches into a single fused VMEM kernel to eliminate per-op startup overhead. |
| 4 | `other` | 11.69% | N/A | `get_hlo_op_profile` | Two MXU convolution fusions (convert_multiply_fusion.2 6.68% / 3.71 us at 21.10% HBM roofline; convolution_multiply_fusion 5.00% / 2.78 us at 20.74% Compute roofline; 6.48 us/call = 19.3% of active device time). | Overlap weight DMA prefetching with VMEM norm/activation stages inside a fused N=64 kernel. |
| 5 | `other` | 11.15% | N/A | `get_hlo_op_profile` | Unfused reductions (reduce_sum.15 6.67% / 3.70 us, reduce_sum.14 4.48% / 2.48 us; 6.18 us/call = 18.4% of active device time) running at 25.6-30.6% HBM roofline. | Fuse both reductions in VMEM without materializing f32[64,4,2048] to HBM. |

### 3.3 `config2` (`N = 1`, session `2026_12_26_22_50_04`)

- **Resolved Trace Path:** `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/harness_check/config2/tensorboard/plugins/profile/2026_12_26_22_50_04`
- **HLO Module:** `jit_wrapped(10818765496349125790)` (24 HLO ops, `read_duration_seconds=11.72s`)
- **Device Time (Measured):** Active `XLA Ops` = **17.220 us/call** on `TPU:0` (`p50=17.230 us`, `min–max=16.809–17.514 us`; `total_device_duration_us=344.39 us` over 20 calls) and **17.228 us/call** on `TPU:1` (`total_device_duration_us=344.556 us`). Combined 2-core self time (`get_hlo_stats`) = `0.6894 ms` across `40` core-calls (`17.235 us/call`). `XLA Modules` avg = **36.227 us** (`p50=23.569 us`, `avg_lead_in=18.723 us`) on `TPU:0`, **21.530 us** (`p50=18.028 us`) on `TPU:1`.
- **Roofline Summary (Measured / Cost Model):** `bound_by=HBM`, `bottleneck_operational_intensity=1.4565 FLOP/byte` vs `hbm_ridge_point=171.225 FLOP/byte` (firmly HBM-bound), `roofline_efficiency=5.20%`, `hbm_bw=66.99 GiB/s` (`5.20%` of `1287.45 GiB/s`), `compute_efficiency=0.04%` (cost-model FLOP rate, not MXU), `peak_hbm_gib=0.02 GiB`, `duty_cycle=28.6%`.

#### Category Breakdown (`get_hlo_op_profile`, Measured)

| Category | Total Self Time (2 cores, 20 calls, `ms`) | Share of Total Profile Time | Op Count | Top Op |
|---|---:|---:|---:|---|
| `IDLE` | 1.7541 | 71.79% | 1 | `IDLE` |
| `loop fusion` | 0.4589 | 18.78% | 12 | `multiply_reduce_fusion` |
| `data formatting` | 0.1405 | 5.75% | 6 | `reshape.17` |
| `reduce` | 0.0600 | 2.46% | 1 | `reduce.4` |
| `broadcast` | 0.0228 | 0.93% | 1 | `broadcast.44` |
| `copy-done` | 0.0061 | 0.25% | 2 | `copy-done` |
| `copy-start` | 0.0009 | 0.04% | 2 | `copy-start.1` |

#### Top 10 Hot Ops by Device Time (Measured; 0 Custom Calls Present)

| Rank | `trace_name` | `hlo_op` | `per_call_us` (`get_kernel_stats`, 40 core-calls) | Share of Profile Time | `source` | `fusion` | `fused_with` | `call_shapes` (`operands -> outputs`) |
|---:|---|---|---:|---:|---|---|---|---|
| 1 | `multiply_reduce_fusion` | `fusion (kLoop)` | 3.2249 | 5.28% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:45` | `multiply_reduce_fusion (fused_computation)` | `broadcast.33 (broadcast)`, `convert.13 (convert)`, `multiply.8 (multiply)`, `reduce.11 (reduce)` | (`bf16[260,8192]{1,0:T(8,128)(2,1)}`, `f32[8192]{0:T(1024)S(1)}`) -> (`f32[260]{0:T(512)S(1)}`) |
| 2 | `multiply_reduce_fusion.1` | `fusion (kLoop)` | 1.8669 | 3.06% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:53` | `multiply_reduce_fusion.1 (fused_computation.1)` | `broadcast.34 (broadcast)`, `convert.14 (convert)`, `multiply.9 (multiply)`, `reduce.12 (reduce)` | (`bf16[8192,256]{1,0:T(8,128)(2,1)S(1)}`, `f32[256]{0:T(256)S(1)}`) -> (`f32[8192]{0:T(1024)S(1)}`) |
| 3 | `fusion.10` | `fusion (kLoop)` | 1.5505 | 2.54% | `empty in trace` | `fusion.10 (fused_computation.22)` | `convert_element_type.24.clone.1 (convert)`, `mul.36.clone.1 (multiply)`, `mul.35.clone.1 (multiply)`, `convert_element_type.23.clone.1 (convert)`, `convert.20.clone.1 (convert)`, `reduce.16 (reduce)` | (`f32[]{:T(128)}`, `f32[1,8192]{1,0:T(1,128)}`, `f32[1,8192]{1,0:T(1,128)}`, `bf16[1,8192]{1,0:T(2,128)(2,1)}`) -> (`f32[8192]{0:T(1024)S(1)}`, `f32[1,8192]{1,0:T(1,128)S(1)}`) |
| 4 | `reduce.4` | `reduce` | 1.4998 | 2.46% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:38` | `null` | `[]` | (`f32[4,2048]{1,0:T(4,128)}`, `f32[]{:T(128)}`) -> (`f32[4]{0:T(128)}`) |
| 5 | `fusion.9` | `fusion (kLoop)` | 1.0621 | 1.74% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:65` | `fusion.9 (fused_computation.20)` | `broadcast.42 (broadcast)`, `slice.15 (slice)`, `neg.24 (negate)`, `exp.22 (exponential)`, `add.30 (add)`, `div.23 (divide)`, `broadcast.43 (broadcast)`, `mul.34 (multiply)`, `convert_element_type.22 (convert)` | (`f32[1,260]{1,0:T(1,128)}`) -> (`bf16[1,4]{1,0:T(2,128)(2,1)}`) |
| 6 | `multiply_reduce_fusion.2` | `fusion (kLoop)` | 1.0204 | 1.67% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:38` | `multiply_reduce_fusion.2 (fused_computation.3)` | `convert_element_type.16 (convert)`, `mul.6 (multiply)`, `reduce.13 (reduce)` | (`bf16[1,8192]{1,0:T(2,128)(2,1)}`) -> (`f32[8192]{0:T(1024)S(1)}`) |
| 7 | `multiply_reduce_fusion.3` | `fusion (kLoop)` | 0.8205 | 1.34% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:56` | `multiply_reduce_fusion.3 (fused_computation.7)` | `mul.26 (multiply)`, `reduce.14 (reduce)` | (`f32[1,4,2048]{2,1,0:T(4,128)}`, `f32[1,4,2048]{2,1,0:T(4,128)S(1)}`) -> (`f32[2048]{0:T(1024)S(1)}`) |
| 8 | `add_rsqrt_fusion` | `fusion (kLoop)` | 0.7248 | 1.19% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:39` | `add_rsqrt_fusion (fused_computation.21)` | `broadcast.41 (broadcast)`, `multiply.12 (multiply)`, `broadcast.40 (broadcast)`, `add.31 (add)`, `rsqrt.2 (rsqrt)` | (`f32[4]{0:T(128)}`) -> (`f32[4]{0:T(128)S(1)}`) |
| 9 | `fusion.4` | `fusion (kLoop)` | 0.6524 | 1.07% | `empty in trace` | `fusion.4 (fused_computation.14)` | `slice.4 (slice)`, `broadcast.39 (broadcast)`, `neg.13 (negate)`, `exp.13 (exponential)`, `add.23 (add)`, `div.18 (divide)`, `mul.31 (multiply)`, `convert_element_type.21 (convert)`, `convert.19 (convert)` | (`f32[1,260]{1,0:T(1,128)}`) -> (`f32[1,256]{1,0:T(1,128)S(1)}`) |
| 10 | `reshape.17` | `reshape` | 0.6131 | 1.00% | `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-kernel-development/k03/base.py:38` | `null` | `[]` | (`f32[8192]{0:T(1024)S(1)}`) -> (`f32[4,2048]{1,0:T(4,128)}`) |

#### Ranked Bottleneck Levers — `config2` (Share Measured; Cause & Next Step Inferred)

| Rank | `kind` | `share_pct` | `pct_of_roofline` | `source_tool` | Summary | Recommended Next Step |
|---:|---|---:|---:|---|---|---|
| 1 | `host-critical-path` | 71.79% | N/A | `get_hlo_op_profile, query_events_db` | Device IDLE (71.79% of profile time; duty cycle 28.6%) dominates the N=1 trace because inter-call host dispatch gaps (25.92 us avg) and intra-module lead-in (18.72 us avg on TPU:0) dwarf the 17.22 us active kernel. | Evaluate N=1 kernel candidates on active XLA Ops device time (17.22 us/call), not wall-clock span (60.85 us/call). |
| 2 | `other` | 18.78% | N/A | `get_hlo_op_profile, get_llo_analysis` | Fragmented loop fusions across 12 separate ops (11.47 us/call = 66.6% of active device time), led by VPU matvec lowerings multiply_reduce_fusion (5.28% / 3.22 us, 47.78% HBM roofline) and multiply_reduce_fusion.1 (3.06% / 1.87 us, 5.23% VMEM Read roofline) plus 10 tiny 0.1-1.6 us fusions; XLA emits 0 MXU instructions at N=1. | Fuse all 24 N=1 ops into a single VMEM-resident Pallas kernel so execution time approaches the HBM weight-streaming floor for w_down_inject (4.06 MiB) and w_up (4.00 MiB). |
| 3 | `other` | 5.75% | N/A | `get_hlo_op_profile` | Six tiny unfused data-formatting ops (reshape.17, reshape.40, reshape.37, copy, reshape.27, reshape.20; 0.52-0.61 us each, totaling 3.51 us/call = 20.4% of active device time) running at <2% HBM roofline due to fixed per-op dispatch overhead. | Eliminate all 6 standalone reshape/copy ops by keeping the 16-32 KiB N=1 activations resident in VMEM registers/scratchpad. |
| 4 | `other` | 2.46% | 0.79% | `get_hlo_op_profile, get_roofline_model` | Standalone reduce.4 (1.50 us/call = 8.7% of active device time, 0.79% HBM roofline) incurring Megacore split/allreduce overhead (megacore_allreduce_bytes=4096) for a 4-element output. | Perform the 4x2048 variance reduction locally inside the fused kernel without a separate Megacore reduction op. |

## 4. Cross-Config Comparison & Optimization Diagnosis (Inferred from Measurements)

1. **`config0` (`N=2048`, 431.768 us/call active) is dominated by HBM layout-copy and intermediate-materialization overhead:** Three 0-FLOP `data formatting` ops (`reshape.9`, `reshape.2`, `copy.3`) consume **179.13 us/call** (**41.15%** of profile time / **41.49%** of active device time) moving `64 MiB` `f32` buffers through HBM solely because `(2048, 8192)` (`T(8,128)`) and `(2048, 4, 2048)` (`T(4,128)`) have incompatible TPU tile layouts. Combining those with unfused `loop fusion` (22.04%), `reduce` (15.23%), and `broadcast.7` (6.15%) accounts for **84.57%** of total profile time; the two matmul `convolution fusion` ops (`convert_multiply_fusion.2` and `convolution_multiply_fusion`) take only **63.18 us/call** (**14.51%**).
2. **`config1` (`N=64`, 33.580 us/call active) transitions from pure HBM saturation to small-op fragmentation + host-dispatch idle:** Active device time drops 12.9x (431.77 -> 33.58 us), while HBM roofline efficiency drops from `77.03%` to `21.51%`. Within active device time, the same 3 layout copies (`reshape.9`, `copy.3`, `reshape.2`) still cost **10.97 us/call** (**32.7%** of active time), and 21 separate HLO dispatches average only `1.60 us` each. Meanwhile `IDLE` rises to **39.48%** (`14.33 us` avg inter-call host gap + `6.60 us` lead-in).
3. **`config2` (`N=1`, 17.220 us/call active) is launch/fragmentation-bound on device and host-dispatch-bound across calls:** XLA lowers the two matrix-vector products to VPU `multiply_reduce_fusion` loops (**0 MXU instructions** in `get_llo_analysis`) and emits 24 separate micro-ops averaging `0.72 us` each (`5.20%` overall HBM roofline). `IDLE` reaches **71.79%** (`25.92 us` avg inter-call host gap + `18.72 us` lead-in on `TPU:0`). Because N=1 activations fit entirely in VMEM (`<=32 KiB`), a single fused Pallas kernel eliminates 23 op boundaries and all 6 standalone reshape/copy ops (`3.51 us/call`), leaving only the two weight matrix HBM streams (`w_down_inject` 4.06 MiB + `w_up` 4.00 MiB).

## 5. Saved Raw XProf Tool Outputs

All raw tool JSON/HLO outputs are saved under `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-diagnostics/k03_harness_check/` (`config0/`, `config1/`, `config2/`), plus the validated structured result at `~/.tpu-agent-suite/runs/20261226T215255Z-7134f90819ed/artifacts/tpu-diagnostics/k03_harness_check/profiling_result.json`.

