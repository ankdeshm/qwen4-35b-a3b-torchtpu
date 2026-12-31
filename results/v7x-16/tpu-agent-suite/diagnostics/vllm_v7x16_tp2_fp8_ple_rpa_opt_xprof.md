# TPU v7x 3-Phase XProf Diagnostics Report: Qwen/Qwen4-35B-A3B (`tp2-ep2-fp8-pallas-ple-rpa-opt` vs. `fp8-zerocopy`)

- **Profiler:** `xprof 2.24.4` (`<XPROF_VENV>/bin/python -m xprof.cli.xprof_cli`)
- **Artifact root:** `~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/` *(requested `run_id` `<RUN_ID>` had no run directory; all outputs and this report are stored under active session run namespace `<RUN_ID>`)*
- **Hardware constants (`get_roofline_model` `device_info`):** `TPU v7x`, 2 TensorCores per chip (`device_core_count=2`, `megacore=0.0`), per-core BF16 peak `1,028,750.0 GFLOP/s` (`2,057,500.0 GFLOP/s` FP8), per-core HBM peak `3,433.0 GiB/s` (`3,686.16 GB/s`), HBM ridge point `279.085 FLOP/byte`, HBM capacity `94.74 GiB` per TensorCore (`get_memory_profile` on `rank0`).
- **Workload & ple-rpa-opt patches:** `Qwen/Qwen4-35B-A3B` on 1 TPU v7x chip (`TP=2`, `EP=2`), `max_num_seqs=256`, Online-FP8 W8A8 MoE + zero-copy sub-page Pallas QSA + **`ple_state_lax_gather_slice.patch`** + **`rpa_v3_decode_bkv_cap.patch` (`VLLM_TPU_RPA_DECODE_MAX_BKV=2176`, `bkv_sz=2176`, `bkv_csz=1088`)**.
- **Traces read (`capture_manifest.json`):**
  - `decode_c16`: ISL=512, OSL=192, c=16 (`rank0` 161.7 MB, `rank1` 306.3 MB containing 2,284 compile-time LLO static modules; read duration **399s** incl. LLO static analysis).
  - `decode_c256`: ISL=512, OSL=192, c=256 (`rank0` 92.9 MB, `rank1` 215 KB host-only; read duration **67s**).
  - `prefill_32k`: ISL=32,768, OSL=16, c=8 (`rank0` 105.3 MB, `rank1` 217 KB host-only; read duration **70s**).
- **Baseline compared against:** `fp8-zerocopy` (`vllm_v7x16_tp2_fp8_zerocopy_pallas_xprof.md`, before PLE and RPA patches).

---

## 1. Direct Answers to the Four Evaluation Questions (Measured vs. Inferred)

### (1) Did `ple_state_lax_gather_slice.patch` eliminate the 3.33 ms/step (34.05% of `decode_c16`) full-pool copy and `pad_maximum_fusion`?
- **Measured:** **YES for the full-pool copies and `pad_maximum_fusion`, PARTIAL net reduction on `_read_ple_state_op` (`-68.5%` / `3.17x` faster, not zero), and `_write_ple_state_op` was untouched.**
  - **100% eliminated:** `slice_bitcast_fusion` (`2.31 GB` full-pool `[2074,1088,1,2,256]` copy: `1.879 ms/step` in `decode_c16`, `1.808 ms/step` in `decode_c256`), `gather_fusion.64/.65`/`.44/.45` (`0.555` / `0.581 ms/step`), and the unattributed `pad_maximum_fusion` (`bf16[256,448+640->1088,1,2,256]`, `0.905` / `0.904 ms/step`) all dropped to **0 occurrences** across all three traces. *(The tiny `0.016 ms/step` `pad_maximum_fusion.21` remaining in ple-rpa-opt is `jit(_qsa_op)/concatenate` at `qsa.py:2776:11`, unrelated to PLE.)*
  - **What replaced `_read_ple_state_op` (`ple_state.py:84:23`):** HLO `short_txt` confirms `lax.gather` now slices only `152` of `1,088` slots (`dynamic_slice_sizes={1,152,1,2,256}` = `39.8 MB` for 256 slots instead of copying `2.31 GB`). However, XLA lowered `lax.gather` over `s32[256,1]` into a **sequential 256-iteration `while` loop** (`while.63` in `decode_c16`, `while.232` in `decode_c256`/`prefill_32k`) that executes **all 256 iterations even at `c=16`** (`2,560` occurrences across 10 core-steps):
    - `dynamic-slice_dynamic-update-slice_fusion.2` (`fused_computation.188.clone.1` / `.288.clone.1`): **`0.609 ms/step`** in `decode_c16` (`2.4 us` x 256, `121.8 GB/s` = `3.3%` HBM peak), **`0.628 ms/step`** in `decode_c256` (`2.5 us` x 256, `118.2 GB/s` = `3.2%` HBM peak).
    - `constant_dynamic-slice_fusion.11`/`.31`: **`0.316 ms/step`** (`c16`) / **`0.336 ms/step`** (`c256`) (`1.2–1.3 us` x 256 scalar index lookup).
    - `copy.1690`/`copy.4355` (layout retile `{4,3,2,1,0:T(2,128)(2,1)}` -> `{0,4,3,1,2:T(8,128)(2,1)}`): **`0.102–0.103 ms/step`** (`723–729 GB/s`).
    - `slice.971`/`slice.1585` (`bf16[256,77824]` -> `bf16[256,73728]`): **`0.024–0.026 ms/step`** (`2,733–2,908 GB/s`).
  - **Net measured delta:**
    - **`decode_c16`:** `_read_ple_state_op` fell from **`3.339 ms/step`** -> **`1.053 ms/step`** (**`-2.286 ms/step`**, **`-68.5%`**, **`3.17x` faster**). Total `ple_state.py` (`_read` + `_write` + old `pad_maximum_fusion`) fell from **`3.802 ms/step` (`34.05%`)** -> **`1.491 ms/step` (`18.59%`)** (**`-2.311 ms/step`**, **`-60.8%`**).
    - **`decode_c256`:** `_read_ple_state_op` fell from **`3.294 ms/step`** -> **`1.093 ms/step`** (**`-2.201 ms/step`**, **`-66.8%`**, **`3.01x` faster**). However, `_write_ple_state_op` (`while.231` at `ple_state.py:203:11`, 256 sequential scatter iterations) was untouched by the read patch and measured **`6.095 ms/step`** (`6.084 ms/step` inclusive on `TPU:0`, `+1.13 ms/step` above fp8-zerocopy's `4.954 ms/step` `while.230`), leaving total `ple_state.py` at **`7.187 ms/step` (`23.02%`)** vs fp8-zerocopy's `8.278 ms/step` (`17.52%`) (`-1.091 ms/step` net; or **`8.867 ms/step` / `28.40%`** incl. `ple.py:199` SC gather).
    - **`prefill_32k`:** `ple_state.py` + old `pad_maximum_fusion` fell from `3.834 ms/step` -> `1.190 ms/step` (`-2.644 ms/step`).
- **Inferred:** The patch succeeded in removing the `2.31 GB` pool copy and `pad_maximum_fusion`, saving `~2.2–2.3 ms/step` across all regimes, but XLA's sequential lowering of `lax.gather` leaves `~1.05 ms/step` of launch-latency-bound loop overhead (`3.2%` HBM peak, unbucketed at 256 iters even for `c=16`), and `_write_ple_state_op` (`6.095 ms/step`) is now the #1 bottleneck in `decode_c256`.

### (2) Did `rpa_v3_decode_bkv_cap.patch` (`bkv_sz=2176`, `bkv_csz=1088`) eliminate the 16.98 ms/step (35.93% of `decode_c256`) and 5.68 MB VREG spills in `RPAd`?
- **Measured:** **YES — `RPAd` sped up `7.02x` in `decode_c256` (`-14.558 ms/step`, `-85.75%`) and static VREG spills dropped `92.4%` (`5.68 MB` -> `0.43 MB`, `13.2x` smaller; spill bundles `-95.6%` from `2,400` -> `106`).**
  - **Verified compiled kernel name:** `RPAd-p_1088-bq_1_1-bkv_2176_1088` (replacing fp8-zerocopy's `RPAd-p_1088-bq_1_1-bkv_17408_17408`) across all 10 full-attention layers.
  - **`decode_c256` runtime (`get_hlo_stats`):** **`16.977 ms/step`** (`1,697.7 us/call`, `35.93%`) -> **`2.419 ms/step`** (`241.9 us/call`, **`7.75%`**) — **`-14.558 ms/step` (`-85.75%`, `7.02x` faster)**.
  - **`decode_c16` runtime (`get_hlo_stats`):** **`1.086 ms/step`** (`108.6 us/call`, `9.72%`) -> **`0.169 ms/step`** (`16.9 us/call`, **`2.11%`**) — **`-0.917 ms/step` (`-84.4%`, `6.41x` faster)**.
  - **Static LLO schedule comparison (`get_llo_static_analysis` on `decode_c16/rank1`, static modelled schedule):**
    - Static spill bytes: **`5.68 MB`** -> **`0.43 MB` (`430,120 B` / `420.0 KiB`)** (**`-92.4%`**, `13.2x` reduction; small `430 KB` residual spills remain).
    - Static spill / fill bundles: **`2,400 / 2,408`** -> **`106 / 106`** (**`-95.6%`**, `22.6x` reduction).
    - Total static instructions / VLIW bundles: **`44,620 / 12,885`** -> **`3,269 / 1,729`** (`13.6x` / `7.45x` smaller); Peak VREG **`66` -> `63`**.
  - **Hardware counter corroboration (`decode_c256` `TPU:0`):** `Vector ALUs` dropped from `23.07%` -> `10.24%`, `VPU Utilization` dropped `14.97%` -> `7.20%`, and `MXU matpush` dropped `20.05%` -> `8.61%`, while `HBM Rd+Wr` rose from `19.04%` -> `22.23%`.
- **Inferred:** `rpa_v3_decode_bkv_cap.patch` was an unqualified home run, recovering **`14.56 ms/step`** in `decode_c256` and eliminating the VMEM spill storm.

### (3) New Per-Step Device Time, HBM Bandwidth Utilization, MXU Utilization & Top-20 HLO Ops
- **`decode_c256`:** Active XLA Ops **`47.248 -> 31.220 ms/core-step`** (**`-16.028 ms`, `-33.92%`, `1.513x` faster**); steady-state wall step (forward `30.606` + LM head `0.513` + argmax `0.259` + metadata `0.018`) **`47.44 -> 31.396 ms/step`** (**`1.511x` faster**, implying device-only `256 / 0.031396 = 8,154 tok/s/chip` vs `5,396 tok/s/chip` in fp8-zerocopy, arithmetic on measured step time). HW HBM BW **`19.04% -> 22.23%`**; HW MXU **`3.08% -> 2.66%`** (`BF16 2.41% -> 1.75%`, **`FP8 0.67% -> 0.91%`** = `34.43%` of active MXU cycles).
- **`decode_c16`:** Active XLA Ops **`11.169 -> 8.019 ms/core-step`** (**`-3.150 ms`, `-28.20%`, `1.393x` faster**); steady-state forward **`11.11 -> 7.944 ms`** (full step `8.182 ms`). HW HBM BW **`16.00% -> 10.87%`** with `HBM Write Ratio` plummeting **`29.7% -> 12.33%`** (direct signature of removing the `2.31 GB` pool copy); HW MXU **`0.81% -> 0.77%`** (`KU: 0.75%`; **`FP8 0.28% -> 0.35%`** = `45.24%` of active MXU cycles).
- **`prefill_32k`:** Active XLA Ops **`628.764 -> 625.354 ms/core-step`** (**`-3.410 ms`, `-0.54%`**); chunk 4 (32K KV) **`930.29 -> 917.11 ms`**. HW HBM BW **`12.09% -> 11.85%`**; HW MXU **`9.27% -> 9.23%`** (`KU: 9.19%`).
- See Section 3 for the full fp8-zerocopy vs. ple-rpa-opt KPI table and Section 5 for the complete literal Top-20 HLO ops across all three phases.

### (4) New Top Remaining Bottlenecks After Both Fixes
- **`decode_c256` (primary throughput/TPOT regime — `31.220 ms/core-step`):**
  1. **`_write_ple_state_op` (`while.231`, `19.52%`, `6.095 ms/step`)** — sequential 256-iteration scatter loop (`ple_state.py:185–225`); combined with `ple.py:199` SC gather (`5.38%`, `1.680 ms`) and `_read_ple_state_op` 256-iter `while.232` (`3.50%`, `1.093 ms`), **all PLE totals `28.40%` (`8.867 ms/step`)**!
  2. **`fused_conv1d_gdn_batched_b8_c1` (`18.12%`, `5.658 ms/step` incl. fallback)** — 30 GDN layers with **`2.96 MB` (`3,047` spill / `3,109` fill bundles out of `5,705`)** static VREG spills.
  3. **`routing_gmm` (`13.44%`, `4.195 ms/step`, `104.9 us/call`)** — already HBM-roofline saturated (`~3,590 GiB/s` effective vs `3,433 GiB/s` peak, `0` spill bundles).
  4. **`RPAd-p_1088-bq_1_1-bkv_2176_1088` (`7.75%`, `2.419 ms/step`)**, **`hyperconnection.py` (`7.71%`, `2.408 ms/step`)**, and **QSA decode (`6.96%`, `2.173 ms/step`; `qsa_gather_prior_raw` `6.03%`, `67%` scalar opcodes)**.
  - *Inferred headroom:* Rewriting `_write_ple_state_op` + `_read_ple_state_op` as batched Pallas/SC kernels (`~6.5 ms`) and fixing GDN's `2.96 MB` VREG spills (`~2.5–3.0 ms`) targets **`~9.0–9.5 ms/step` (`~30%` additional speedup on top of ple-rpa-opt, toward `~22 ms/step`)**.
- **`prefill_32k` (long-context TTFT regime — `625.354 ms/core-step` mean, `917.11 ms` chunk 4):**
  1. **`qsa_prefill_fused` (`61.65%` mean / `385.55 ms/step`; `71.86%` / `659.02 ms` at 32K KV)** — unchanged; `57.9%` vector+crosslane vs `8.4%` matrix static opcodes, only `8` static DMA instructions, starving MXU (`9.23%`) and HBM (`11.85%`).
  2. **`hyperconnection.py` (`9.93%`, `62.07 ms/step`)** — unfused `f32` upcasts & `as_strided` layout copies across 80 HC blocks.
  3. **`ple.py:199` `gather_offload_async_done` (`8.18%`, `51.17 ms/step` total `ple.py`, `49.96 ms/step` exposed TensorCore wait)** — 131K-row SparseCore gather stalling TensorCore every 8K chunk.

---

## 2. Trace Coverage & Profiler Caveats

### Coverage (`aggregate_xplane_events`, `events_db_info`, `get_hosts`)

| Trace | Files in Dir | Devices Traced | `/device:TPU:0` Op Occurrences (`XLA Ops`) | `/device:TPU:1` Op Occurrences (`XLA Ops`) | SparseCore Op Occurrences (SC0/SC1 on TPU0 & TPU1) | LLO Static Debug Info |
|---|---|---|---:|---:|---:|---|
| `decode_c16` | `rank0` (161.7 MB), `rank1` (306.3 MB) | `TPU:0`, `TPU:1`, 4 SparseCores, `cpu:0` (r0/r1) | 57,886 (47,045) | 47,080 (47,045) | 1,760 / 15 / 30 / 15 | **Present** (`rank1`: 2,284 static modules; `rank0`: 248) |
| `decode_c256` | `rank0` (92.9 MB), `rank1` (215 KB host-only) | `TPU:0`, `TPU:1`, 4 SparseCores, `cpu:0` (r0/r1) | 100,781 (87,565) | 87,600 (87,565) | 2,085 / 80 / 80 / 80 | `UNAVAILABLE` (`LLO_DATA_ABSENT`) |
| `prefill_32k` | `rank0` (105.3 MB), `rank1` (217 KB host-only) | `TPU:0`, `TPU:1`, 4 SparseCores, `cpu:0` (r0/r1) | 80,830 (64,504) | 64,549 (64,504) | 4,040 / 590 / 755 / 590 | `UNAVAILABLE` (`LLO_DATA_ABSENT`) |

*Coverage notes:*
- **Complete TP=2/EP=2 1-chip coverage:** `rank0_gke-tpu-node.xplane.pb` traces BOTH TensorCores (`/device:TPU:0` and `/device:TPU:1`) and all 4 SparseCores on chip 0, with identical `XLA Ops` counts and balanced self-times (`40.072` vs `40.078 ms`, `156.079` vs `156.076 ms`, `3,124.645` vs `3,124.479 ms`). `94,039` `VF_CHIP_*` hardware counter events on `/device:TPU:0` were excluded from `op_event_counts` per protocol.
- **LLO module placement:** In `decode_c16`, `rank1` holds host `cpu:0` events plus **2,284** compile-time LLO static modules covering every server bucket (`RPAd-p_1088-bq_1_1-bkv_2176_1088.10`, `RPAm`, `GDN`, `routing_gmm`, `QSA`), while `rank0` holds 248 LLO modules. `decode_c256` and `prefill_32k` report `UNAVAILABLE` (`LLO_DATA_ABSENT`).
- **Hardware counters** exist on `/device:TPU:0` only (`NO_DATA` on `device=1`).
- **Capture-start `barrier-cores` skew:** Step 0 on `TPU:0` includes a `24.353 ms` (`decode_c16`), `29.073 ms` (`decode_c256`), or `30.252 ms` (`prefill_32k`) `XLA TraceMe` `barrier-cores` wait while `TPU:1` enters the capture window (`0.001 ms` on `TPU:1`). Steps 1–4 have `0.000–0.001 ms` `barrier-cores` and zero inter-step host bubble. Because ple-rpa-opt's 5-step decode capture is much shorter (`40.1 ms` active in `c16`, `156.1 ms` in `c256`), this fixed ~24–29 ms step-0 startup barrier artificially lowers capture-wide `duty_cycle_percent` (`59.5%` / `83.0%`) compared to fp8-zerocopy (`67.7%` / `88.2%`) — steady-state device duty cycle is >99%.

### What XProf Tools Could Not See
1. **Opaque custom-call cost model blindness:** Pallas/Mosaic `tpu_custom_call` ops represent `22.56%` / `41.96%` / `71.28%` of total roofline time (`32.51%` / `47.56%` / `72.06%` of active XLA ops) and carry `0` FLOPs and `0` bytes in XLA's static cost model (`flops_provenance`: `mixed` / `opaque_custom_call` / `mixed`, `has_opaque_custom_calls: true`). Thus `get_roofline_model` and `get_kpi_metrics` roofline utilization (`8.68%` / `20.77%` / `9.56%`) and compute efficiency (`0.32%` / `1.66%` / `2.28%`) are **strict lower bounds**.
2. **`get_kpi_metrics` step markers & MXU:** vLLM emits no XProf step markers, so `step_time_ms`, `tc_idle_ms_average`, and `tc_infeed_ms_average` report `"0.00"`, and `sc_idle_ms_average` is absent (`null`). `get_kpi_metrics` returns `mxu_utilization_percent: null` (`unavailable`), whereas `get_kernel_utilization` (`0.75%` / `2.66%` / `9.19%`) and `get_utilization_viewer` (`0.77%` / `2.66%` / `9.23%`) recover measured TPU v7x hardware counters on `TPU:0`.
3. **LLO static schedule semantics:** `get_llo_static_analysis` payloads carry `"semantics": "static_modelled_schedule"` — compiler-modelled static schedules, distinct from runtime hardware counters.
4. **Remote container paths (`source_file`):** Trace stack frames point to `/workspace/vllm-torchtpu/src/vllm_torchtpu/...` inside the remote serving container image; because no running server was supplied for `introspect_kernel.py`, `source_file` is omitted from structured JSON rows rather than guessed.

---

## 3. Side-by-Side FP8 Zero-Copy vs. PLE+RPA Opt KPI, Hardware Counter & Roofline Comparison

| Metric | `decode_c16` fp8-zerocopy -> **ple-rpa-opt** (Delta) | `decode_c256` fp8-zerocopy -> **ple-rpa-opt** (Delta) | `prefill_32k` fp8-zerocopy -> **ple-rpa-opt** (Delta) | Source Tool |
|---|---:|---:|---:|---|
| **Active step time (mean/core-step)** | `11.169` -> **`8.019 ms`** (**`-28.20%`, `1.393x`**) | `47.248` -> **`31.220 ms`** (**`-33.92%`, `1.513x`**) | `628.764` -> **`625.354 ms`** (`-0.54%`) | `get_hlo_stats` (`/10`) |
| **Steady-state forward (`TPU:1`)** | `11.11` -> **`7.944 ms`** (**`-28.5%`**) | `46.64` -> **`30.606 ms`** (**`-34.4%`, `1.524x`**) | `419..930` -> **`417..917 ms`** (chunk 4 `-1.4%`) | `query_events_db` (`XLA Modules`) |
| **Full steady-state device step** | `~11.35` -> **`8.182 ms`** | `47.44` -> **`31.396 ms`** (**`-33.8%`, `1.511x`**) | `624.5 + 0.23 ms` | `query_events_db` |
| **`RPAd` time (10 layers)** | `1.086` -> **`0.169 ms`** (**`-84.4%`, `6.41x`**) | `16.977` -> **`2.419 ms`** (**`-85.8%`, `7.02x`**) | `0.388` -> **`0.567 ms`** (`0.09%`) | `get_hlo_stats` |
| **`_read_ple_state_op` (+ old `pad_max`)** | `3.339` -> **`1.053 ms`** (**`-68.5%`, `3.17x`**) | `3.294` -> **`1.093 ms`** (**`-66.8%`, `3.01x`**) | `~3.7` -> **`1.072 ms`** | `get_hlo_stats` |
| **`_write_ple_state_op` (`while`)** | `~0.46` -> **`0.438 ms`** | `4.954` -> **`6.095 ms`** (`+1.14 ms`) | `~0.12` -> **`0.118 ms`** | `get_hlo_stats` / `query_events_db` |
| Device duty cycle (capture-wide*) | `67.7%` -> **`59.5%`** *(step-0 barrier)* | `88.2%` -> **`83.0%`** *(step-0 barrier)* | `99.0%` -> **`98.9%`** | `get_kpi_metrics` |
| Custom-call share (active / roofline) | `30.9% / 23.9%` -> **`32.51% / 22.56%`** | `62.2% / 57.4%` -> **`47.56% / 41.96%`** | `72.3% / 70.9%` -> **`72.06% / 71.28%`** | `get_hlo_stats` / `get_kpi_metrics` |
| **HW Counter: Avg MXU Busy (`UV` / `KU`)** | `0.81%` -> **`0.77%` / `0.75%`** | `3.08%` -> **`2.66%` / `2.66%`** | `9.27%` -> **`9.23%` / `9.19%`** | `get_utilization_viewer` / `get_kernel_utilization` |
| **HW Counter: MXU BF16 (cycle share)** | `0.53% (65.4%)` -> **`0.42% (54.76%)`** | `2.41% (78.2%)` -> **`1.75% (65.57%)`** | `8.45% (91.7%)` -> **`8.42% (91.69%)`** | `get_utilization_viewer` / `get_kernel_utilization` |
| **HW Counter: MXU FP8 (cycle share)** | `0.28% (34.6%)` -> **`0.35% (45.24%)`** | `0.67% (21.8%)` -> **`0.91% (34.43%)`** | `0.81% (8.3%)` -> **`0.81% (8.31%)`** | `get_utilization_viewer` / `get_kernel_utilization` |
| **HW Counter: HBM Rd+Wr Util** | `16.00%` -> **`10.87%`** (`KU: 10.74%`) | `19.04%` -> **`22.23%`** (`+3.19 pp`) | `12.09%` -> **`11.85%`** (`KU: 11.77%`) | `get_utilization_viewer` / `get_kernel_utilization` |
| HW Counter: HBM Read / Write Ratio | `70.3 / 29.7` -> **`87.67 / 12.33`** | `67.6 / 32.4` -> **`70.74 / 29.26`** | `62.2 / 37.8` -> **`62.47 / 37.53`** | `get_utilization_viewer` |
| HW Counter: Vector ALUs / VPU | `12.55% / 4.30%` -> **`1.64% / 0.98%`** | `23.07% / 14.97%` -> **`10.24% / 7.20%`** | `21.83% / 15.70%` -> **`21.50% / 15.61%`** | `get_utilization_viewer` |
| HW Counter: MXU matpush / Scalar / XLU | `6.82 / 2.27 / 0.51` -> **`5.50 / 1.92 / 0.65`** | `20.05 / 4.68 / 2.96` -> **`8.61 / 5.82 / 4.05`** | `7.22 / 4.83 / 6.52` -> **`7.20 / 4.80 / 6.56`** | `get_utilization_viewer` |
| Roofline utilization (lower bound) | `18.69%` -> **`8.68%`** (`mixed`) | `17.50%` -> **`20.77%`** (`opaque_custom_call`) | `9.83%` -> **`9.56%`** (`mixed`) | `get_kpi_metrics` / `get_roofline_model` |
| Roofline compute eff. (lower bound) | `0.25%` -> **`0.32%`** | `1.13%` -> **`1.66%`** | `2.30%` -> **`2.28%`** | `get_roofline_model` |
| Async overlap ratio / TC-SC concurrency | `90.24% / 79.21%` -> **`90.06% / 86.13%`** | `96.40% / 99.03%` -> **`97.44% / 97.25%`** | `90.53% / 99.91%` -> **`89.15% / 99.94%`** | `analyze_async_overlap` |
| Peak HBM usage (of `94.74 GiB`/core) | `83.80` -> **`82.95 GiB`** (`87.56%`) | `84.02` -> **`83.17 GiB`** (`87.79%`) | `83.85` -> **`83.01 GiB`** (`87.62%`) | `get_kpi_metrics` / `get_memory_profile` |
| `tc_idle_ms_average` / `sc_idle_ms_average` / `tc_infeed_ms_average` | `"0.00"` / `null` / `"0.00"` | `"0.00"` / `null` / `"0.00"` | `"0.00"` / `null` / `"0.00"` | `get_overview` (`sc_idle`: `none`) |

---

## 4. Complete 100% Active Device Time Attribution (`get_hlo_stats --limit=0`)

*(All `ms/step` values are 2-core combined totals divided by `10` core-steps = per-core-step active self time; sums reconcile to `0.0000 ms` against `total_self_time_ms_all_records`.)*

| Component | `decode_c16` ms/step (%) | `decode_c256` ms/step (%) | `prefill_32k` ms/step (%) | Primary Source File |
|---|---:|---:|---:|---|
| **QSA prefill kernel (`qsa_prefill_fused`, 20 calls)** | `0.000` (0.00%) | `0.000` (0.00%) | **`385.549` (61.65%)** | `qwen4_exp/kernels/qsa.py:1420` |
| **PLE state write (`_write_ple_state_op`, `while`)** | `0.438` (5.46%) | **`6.095` (19.52%)** | `0.118` (0.02%) | `qwen4_exp/kernels/ple_state.py:185–225` |
| **PLE state read (`_read_ple_state_op`, `lax.gather`)** | **`1.053` (13.13%)** | `1.093` (3.50%) | `1.072` (0.17%) | `qwen4_exp/kernels/ple_state.py:84,93` |
| **PLE SparseCore gather & layers (`ple.py:199,217`)** | `0.178` (2.23%) | `1.680` (5.38%) | **`51.169` (8.18%)** | `qwen4_exp/layers/ple.py:199,546` |
| **PLE/SC data-format offload (other)** | `0.001` (0.01%) | `0.094` (0.30%) | `2.382` (0.38%) | `sparse-core-data-format-call` |
| **GDN linear-attn kernels (`fused_conv1d_gdn`, 30 layers)** | `0.711` (8.86%) | **`5.658` (18.12%)** | `15.138` (2.42%) | `kernels/gdn/v3/wrapper.py:780` |
| **MoE FP8 experts kernel (`routing_gmm`, 40 layers)** | **`1.124` (14.02%)** | **`4.195` (13.44%)** | `13.895` (2.22%) | `qwen4_exp/adapter/moe.py:208` |
| **Full-Attn RPA decode (`RPAd` `bkv=2176`, 10 layers)** | `0.169` (2.11%) | **`2.419` (7.75%)** | `0.567` (0.09%) | `ragged_paged_attention/v3/kernel.py:1925` |
| **Full-Attn RPA prefill/mixed (`RPAm`, 10 layers)** | `0.010` (0.12%) | `0.029` (0.09%) | **`26.697` (4.27%)** | `ragged_paged_attention/v3/kernel.py:1925` |
| **HyperConnection (`hyperconnection.py`, all ops)** | **`1.152` (14.37%)** | `2.408` (7.71%) | **`62.018` (9.92%)** | `qwen4_exp/common/hyperconnection.py` |
| **QSA decode/index/prior + prep (incl. `qsa.py:2776`)** | `0.383` (4.78%) | `2.183` (6.99%) | `9.071` (1.45%) | `qwen4_exp/kernels/qsa.py:197,521,2017` |
| **Non-HC Dense GEMMs (attn/GDN/LM head/shared_expert)** | `0.915` (11.42%) | `1.266` (4.05%) | `15.230` (2.44%) | `utils.py:91`, `unquantized.py:144`, `quantized_matmul/util.py:92` |
| **MoE routing/pack/reduce + XLA glue** | `0.696` (8.67%) | `1.063` (3.41%) | `7.807` (1.25%) | `qwen4_exp/adapter/moe.py`, `router.py` |
| **Collectives (TP/EP/SP comm)** | `0.649` (8.09%) | `0.783` (2.51%) | `8.188` (1.31%) | `moe.py`, `autograd.py`, `helper_cache.py` |
| **Other elementwise / norm / layout** | `0.289` (3.61%) | `1.346` (4.31%) | `17.078` (2.73%) | `layernorm.py`, various |
| **GDN/RPA non-kernel prep + Sampler + Misc** | `0.251` (3.13%) | `0.908` (2.91%) | `9.375` (1.50%) | `gdn/v3/wrapper.py`, `tpu_runner.py:10972`, misc |
| **TOTAL ACTIVE XLA OPS (`100.00%`)** | **`8.019 ms`** | **`31.220 ms`** | **`625.354 ms`** | `get_hlo_stats --limit=0` |

### `prefill_32k` Per-Chunk Scaling (`query_events_db` on `TPU:0`)

| Prefill Step | Step Wall (ms) | `qsa_prefill_fused` (ms / %) | `RPAm` (ms / %) | `gather_offload_async_done` (ms / %) | `fused_conv1d_gdn` (ms) | `routing_gmm` (ms) | All Other Ops (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Step 1 (chunk 0–8K, incl. 30.3 ms startup barrier) | 447.23 | 193.89 (43.35%) | 13.17 (2.95%) | 49.94 (11.17%) | 15.06 | 14.48 | 130.77 |
| Step 2 (chunk 8K–16K) | 616.74 | 380.84 (61.75%) | 26.02 (4.22%) | 49.94 (8.10%) | 15.05 | 14.44 | 130.24 |
| Step 3 (chunk 16K–24K) | 817.70 | 568.92 (69.57%) | 38.86 (4.75%) | 49.95 (6.11%) | 15.05 | 14.47 | 130.25 |
| Step 4 (chunk 24K–32K) | **917.11** | **659.02 (71.86%)** | **46.32 (5.05%)** | 49.99 (5.45%) | 15.53 | 15.79 | 130.75 |
| Step 5 (tail / new prompt chunk) | 353.73 | 133.56 (37.76%) | 9.51 (2.69%) | 49.96 (14.12%) | 15.09 | 14.56 | 131.14 |

---

## 5. Literal Top-20 HLO Operations per Phase (`get_hlo_stats`)

*(Note: `get_hlo_stats` computes its raw `self_time_percent` over total program time including step-0 capture-start `IDLE` (`112.36 ms` / `347.61 ms` / `6,286.92 ms`); `% Active` divides by active `total_self_time_ms_all_records` (`80.19 ms` / `312.20 ms` / `6,253.54 ms`) for direct side-by-side comparison with fp8-zerocopy.)*

### 5.1 `decode_c16` Top-20 HLO Ops
| Rank | Op Name | Category | Self Time (ms/step) | % Active | % Incl. IDLE (`get_hlo_stats`) | Occ (10 core-steps) | Avg (us/call) | HBM BW (GB/s) | Source (`file:line`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `dynamic-slice_dynamic-update-slice_fusion.2` | `loop fusion` | 0.609 | 7.60% | 5.42% | 2,560 | 2.4 | 121.8 | `empty in trace` |
| 2 | `constant_dynamic-slice_fusion.11` | `loop fusion` | 0.316 | 3.94% | 2.81% | 2,560 | 1.2 | 0.0 | `empty in trace` |
| 3 | `fusion` | `convolution fusion` | 0.185 | 2.31% | 1.65% | 10 | 185.0 | 2580.3 | `vllm/model_executor/layers/utils.py:91:0` |
| 4 | `while.61` | `while` | 0.128 | 1.60% | 1.14% | 10 | 127.9 | 21.2 | `models/qwen4_exp/kernels/ple_state.py:203:11` |
| 5 | `copy.1690` | `data formatting` | 0.102 | 1.27% | 0.91% | 10 | 101.9 | 728.7 | `models/qwen4_exp/kernels/ple_state.py:84:23` |
| 6 | `sparse-core-data-format-call.1.cloned.1.call-done` | `async-done` | 0.098 | 1.22% | 0.87% | 10 | 97.9 | 359.2 | `models/qwen4_exp/kernels/ple_state.py:203:11` |
| 7 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.54.rows_hbm` | `custom-call` | 0.036 | 0.45% | 0.32% | 10 | 36.2 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 8 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.69.rows_hbm` | `custom-call` | 0.035 | 0.43% | 0.31% | 10 | 34.8 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 9 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.73.rows_hbm` | `custom-call` | 0.033 | 0.41% | 0.29% | 10 | 33.1 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 10 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.79.rows_hbm` | `custom-call` | 0.032 | 0.40% | 0.29% | 10 | 32.2 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 11 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.76.rows_hbm` | `custom-call` | 0.032 | 0.40% | 0.29% | 10 | 32.0 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 12 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.40.rows_hbm` | `custom-call` | 0.032 | 0.40% | 0.28% | 10 | 32.0 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 13 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.71.rows_hbm` | `custom-call` | 0.032 | 0.40% | 0.28% | 10 | 31.7 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 14 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.48.rows_hbm` | `custom-call` | 0.032 | 0.39% | 0.28% | 10 | 31.6 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 15 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.65.rows_hbm` | `custom-call` | 0.031 | 0.39% | 0.28% | 10 | 31.4 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 16 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.74.rows_hbm` | `custom-call` | 0.031 | 0.39% | 0.28% | 10 | 30.9 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 17 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.66.rows_hbm` | `custom-call` | 0.031 | 0.38% | 0.27% | 10 | 30.6 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 18 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.70.rows_hbm` | `custom-call` | 0.030 | 0.38% | 0.27% | 10 | 30.2 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 19 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.67.rows_hbm` | `custom-call` | 0.030 | 0.37% | 0.27% | 10 | 29.9 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |
| 20 | `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.68.rows_hbm` | `custom-call` | 0.029 | 0.36% | 0.26% | 10 | 29.1 | 0.0 | `models/qwen4_exp/adapter/moe.py:208:15` |

### 5.2 `decode_c256` Top-20 HLO Ops
| Rank | Op Name | Category | Self Time (ms/step) | % Active | % Incl. IDLE (`get_hlo_stats`) | Occ (10 core-steps) | Avg (us/call) | HBM BW (GB/s) | Source (`file:line`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `while.231` | `while` | 2.155 | 6.90% | 6.20% | 10 | 2154.8 | 1.2 | `models/qwen4_exp/kernels/ple_state.py:203:11` |
| 2 | `dynamic-slice_dynamic-update-slice_fusion.2` | `loop fusion` | 0.628 | 2.01% | 1.81% | 2,560 | 2.5 | 118.2 | `empty in trace` |
| 3 | `constant_dynamic-update-slice_fusion.4` | `loop fusion` | 0.426 | 1.36% | 1.22% | 2,560 | 1.7 | 1248.0 | `models/qwen4_exp/kernels/ple_state.py:201:15` |
| 4 | `dynamic_slice.431` | `dynamic-slice` | 0.348 | 1.11% | 1.00% | 2,560 | 1.4 | 0.0 | `models/qwen4_exp/kernels/ple_state.py:186:19` |
| 5 | `dynamic_slice.427` | `dynamic-slice` | 0.344 | 1.10% | 0.99% | 2,560 | 1.3 | 0.0 | `models/qwen4_exp/kernels/ple_state.py:185:14` |
| 6 | `dynamic_slice.429` | `dynamic-slice` | 0.343 | 1.10% | 0.99% | 2,560 | 1.3 | 0.0 | `models/qwen4_exp/kernels/ple_state.py:188:14` |
| 7 | `constant_dynamic-slice_fusion.31` | `loop fusion` | 0.336 | 1.07% | 0.97% | 2,560 | 1.3 | 0.0 | `empty in trace` |
| 8 | `dynamic_slice.428` | `dynamic-slice` | 0.330 | 1.06% | 0.95% | 2,560 | 1.3 | 0.0 | `models/qwen4_exp/kernels/ple_state.py:189:16` |
| 9 | `constant_dynamic-slice_fusion.30` | `loop fusion` | 0.296 | 0.95% | 0.85% | 2,560 | 1.2 | 237.8 | `models/qwen4_exp/kernels/ple_state.py:218:12` |
| 10 | `dynamic-slice_bitcast_fusion.4` | `loop fusion` | 0.267 | 0.86% | 0.77% | 2,560 | 1.0 | 262.9 | `models/qwen4_exp/kernels/ple_state.py:190:40` |
| 11 | `iota_reduce_fusion` | `loop fusion` | 0.258 | 0.83% | 0.74% | 10 | 258.4 | 458.2 | `runner/tpu_runner.py:10972:0` |
| 12 | `RPAd-p_1088-bq_1_1-bkv_2176_1088.14` | `custom-call` | 0.242 | 0.78% | 0.70% | 10 | 242.1 | 0.0 | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 13 | `RPAd-p_1088-bq_1_1-bkv_2176_1088.13` | `custom-call` | 0.242 | 0.78% | 0.70% | 10 | 242.1 | 0.0 | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 14 | `RPAd-p_1088-bq_1_1-bkv_2176_1088.17` | `custom-call` | 0.242 | 0.78% | 0.70% | 10 | 242.0 | 0.0 | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 15 | `RPAd-p_1088-bq_1_1-bkv_2176_1088.15` | `custom-call` | 0.242 | 0.78% | 0.70% | 10 | 242.0 | 0.0 | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 16 | `RPAd-p_1088-bq_1_1-bkv_2176_1088.11` | `custom-call` | 0.242 | 0.78% | 0.70% | 10 | 242.0 | 0.0 | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 17 | `RPAd-p_1088-bq_1_1-bkv_2176_1088.10` | `custom-call` | 0.242 | 0.77% | 0.70% | 10 | 241.9 | 0.0 | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 18 | `RPAd-p_1088-bq_1_1-bkv_2176_1088.12` | `custom-call` | 0.242 | 0.77% | 0.70% | 10 | 241.9 | 0.0 | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 19 | `RPAd-p_1088-bq_1_1-bkv_2176_1088.16` | `custom-call` | 0.242 | 0.77% | 0.70% | 10 | 241.8 | 0.0 | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 20 | `RPAd-p_1088-bq_1_1-bkv_2176_1088.18` | `custom-call` | 0.242 | 0.77% | 0.70% | 10 | 241.8 | 0.0 | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` |

### 5.3 `prefill_32k` Top-20 HLO Ops
| Rank | Op Name | Category | Self Time (ms/step) | % Active | % Incl. IDLE (`get_hlo_stats`) | Occ (10 core-steps) | Avg (us/call) | HBM BW (GB/s) | Source (`file:line`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `qsa_prefill_fused.177` | `custom-call` | 19.437 | 3.11% | 3.09% | 10 | 19437.4 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 2 | `qsa_prefill_fused.173` | `custom-call` | 19.417 | 3.10% | 3.09% | 10 | 19416.7 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 3 | `qsa_prefill_fused.179` | `custom-call` | 19.408 | 3.10% | 3.09% | 10 | 19408.3 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 4 | `qsa_prefill_fused.174` | `custom-call` | 19.405 | 3.10% | 3.09% | 10 | 19404.9 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 5 | `qsa_prefill_fused.175` | `custom-call` | 19.394 | 3.10% | 3.08% | 10 | 19394.1 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 6 | `qsa_prefill_fused.176` | `custom-call` | 19.389 | 3.10% | 3.08% | 10 | 19389.0 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 7 | `qsa_prefill_fused.178` | `custom-call` | 19.372 | 3.10% | 3.08% | 10 | 19372.5 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 8 | `qsa_prefill_fused.172` | `custom-call` | 19.368 | 3.10% | 3.08% | 10 | 19368.4 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 9 | `qsa_prefill_fused.170` | `custom-call` | 19.324 | 3.09% | 3.07% | 10 | 19324.3 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 10 | `qsa_prefill_fused.171` | `custom-call` | 19.304 | 3.09% | 3.07% | 10 | 19303.5 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 11 | `qsa_prefill_fused.168` | `custom-call` | 19.261 | 3.08% | 3.06% | 10 | 19260.8 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 12 | `qsa_prefill_fused.166` | `custom-call` | 19.259 | 3.08% | 3.06% | 10 | 19259.3 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 13 | `qsa_prefill_fused.167` | `custom-call` | 19.250 | 3.08% | 3.06% | 10 | 19250.0 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 14 | `qsa_prefill_fused.169` | `custom-call` | 19.242 | 3.08% | 3.06% | 10 | 19241.5 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 15 | `qsa_prefill_fused.164` | `custom-call` | 19.198 | 3.07% | 3.05% | 10 | 19197.7 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 16 | `qsa_prefill_fused.165` | `custom-call` | 19.196 | 3.07% | 3.05% | 10 | 19195.6 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 17 | `qsa_prefill_fused.160` | `custom-call` | 19.119 | 3.06% | 3.04% | 10 | 19119.3 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 18 | `qsa_prefill_fused.161` | `custom-call` | 19.113 | 3.06% | 3.04% | 10 | 19112.9 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 19 | `qsa_prefill_fused.162` | `custom-call` | 19.046 | 3.05% | 3.03% | 10 | 19046.5 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |
| 20 | `qsa_prefill_fused.163` | `custom-call` | 19.046 | 3.05% | 3.03% | 10 | 19046.0 | 0.0 | `models/qwen4_exp/kernels/qsa.py:1420:16` |

*(Ranks #21–#30 in `prefill_32k` are the 10 `gather_offload_async_done.1..10` ops at `4.79–4.96 ms/step` each; ranks #31–#40 are the 10 `RPAm` layers at `2.67 ms/step` each; rank #41 is `bitcast_reduce_fusion.10` (`hyperconnection.py`) at `0.715 ms/step`; rank #44 is `fused_conv1d_gdn_per_seq_b1_c128.39` at `0.498 ms/step`.)*

---

## 6. Static LLO Schedule Analysis (`get_llo_static_analysis` from `decode_c16/rank1`, Static Modelled Schedule)

*(All byte sizes are exact decimal MB/KB to match fp8-zerocopy, with exact raw byte counts in parentheses; semantics: `static_modelled_schedule`.)*

| Kernel (`hlo_instruction_name`) | Total Insts | Total Bundles | Matrix % | Vector % | Load/Store % | Crosslane % | Scalar % | DMA Insts | Peak VREG | Static Spill Bytes (Exact) | Spill / Fill Bundles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RPAd-p_1088-bq_1_1-bkv_2176_1088.10` (ple-rpa-opt)** | **3,269** | **1,729** | 9.7% | 42.3% | 26.0% | 2.6% | 12.0% | 27 | **63** | **`0.43 MB` (`430,120 B`)** | **`106 / 106`** |
| *`RPAd-p_1088-bq_1_1-bkv_17408_17408.10` (fp8-zerocopy ref)* | *44,620* | *12,885* | *11.0%* | *48.7%* | *30.6%* | *2.8%* | *1.6%* | *55* | *66* | *`5.68 MB`* | *`2,400 / 2,408`* |
| `RPAm-p_1088-bq_256_128-bkv_2176_1088.10` (`prefill`) | 55,099 | 11,911 | 11.2% | 42.1% | 37.5% | 1.1% | 0.8% | 27 | 68 | **`8.16 MB`** (`8,163,412 B`) | **7,219 / 8,782** |
| `fused_conv1d_gdn_batched_b8_c1.30` (`decode_c256`) | 32,599 | 5,705 | 7.9% | 39.3% | 35.2% | 11.0% | 4.5% | 129 | 66 | **`2.96 MB`** (`2,961,544 B`) | **3,047 / 3,109** |
| `fused_conv1d_gdn_batched_b4_c1.30` (`decode_c16`) | 27,240 | 8,055 | 4.7% | 23.4% | 48.0% | 6.6% | 14.8% | 49 | 67 | **`1.90 MB`** (`1,904,728 B`) | **1,490 / 1,514** |
| `fused_conv1d_gdn_per_seq_b1_c128.30` (`prefill`) | 88,331 | 14,677 | 8.0% | 42.4% | 28.8% | 15.6% | 0.4% | 43 | 66 | **`11.12 MB`** (`11,124,816 B`) | **7,908 / 10,966** |
| `routing_gmm-...-m128-tm16` (`decode_c16`) | 4,001 | 2,276 | 25.6% | 8.8% | 30.2% | 1.2% | 27.9% | 79 | 66 | `144 B` | **0 / 0** |
| `routing_gmm-...-m2048-tm32` (`decode_c256`) | 5,605 | 2,812 | 18.8% | 12.5% | 22.2% | 1.1% | 36.5% | 206 | 67 | `164 B` | **0 / 0** |
| `routing_gmm-...-m65536-tm256` (`prefill_32k`) | 38,885 | 12,162 | 12.8% | 18.5% | 19.0% | 1.4% | 38.6% | 1,834 | 67 | **`2.27 MB`** (`2,268,948 B`) | 1,328 / 1,803 |
| `qsa_prefill_fused.160` (`prefill_32k`) | 5,265 | 4,328 | **8.4%** | **39.7%** | 21.1% | **18.2%** | 8.4% | **8** | 64 | `94.2 KB` (`94,208 B`) | 23 / 23 |
| `qsa_gather_prior_raw.10` (`decode`) | 230 | 219 | 0.0% | 1.3% | 3.9% | 0.0% | **67.0%** | 8 | 2 | `0 B` | 0 / 0 |
| `qsa_decode_fused.10` (`prefill` mixed) | 1,578 | 3,917 | 10.5% | 28.7% | 12.9% | 4.4% | 30.9% | 16 | 54 | `52 B` | 0 / 0 |
| `qsa_write_index_pool_prefill.10` (`decode/prefill`) | 820 | 371 | 0.0% | 8.8% | 19.6% | 27.3% | 32.2% | 12 | 27 | `0 B` | 0 / 0 |

*(Note: `bdi_stalls` returned an empty `code_histogram: {}` on all 12 kernels.)*

---

## 7. Provenance, Fusion Context & Verbatim Custom-Call Shapes

*(Full verbatim operand/output `call_shapes` with `{layout}` suffixes are preserved in `profiling_result.json`.)*

### `decode_c16` Hot Ops & Custom Calls
| Trace Name | HLO Op | Source (`file:line`) | Per-Call (us) | Fusion (`fused_with`) | Call Shapes / Notes |
|---|---|---|---:|---|---|
| `dynamic-slice_dynamic-update-slice_fusion.2` | `fusion` | `empty in trace` | 2.4 | `fused_computation.188.clone.1` (`constant`, `dynamic-slice`, `dynamic-update-slice`) |  |
| `constant_dynamic-slice_fusion.11` | `fusion` | `empty in trace` | 1.2 | `fused_computation.189.clone.1` (`constant`, `dynamic-slice`) | 3 layer/graph instances in family totaling 0.318 ms/core-step (2730 occurrences across 10 core-steps). |
| `fusion` | `fusion` | `vllm/model_executor/layers/utils.py:91:0` | 185.0 | `fused_computation.2` (`fusion`, `fusion`, `convolution`) | 444 layer/graph instances in family totaling 1.564 ms/core-step (4440 occurrences across 10 core-steps). |
| `while.61` | `while` | `models/qwen4_exp/kernels/ple_state.py:203:11` | 127.9 | `null` (`[]`) | 3 layer/graph instances in family totaling 0.129 ms/core-step (30 occurrences across 10 core-steps). |
| `copy.1690` | `copy` | `models/qwen4_exp/kernels/ple_state.py:84:23` | 101.9 | `null` (`[]`) | 193 layer/graph instances in family totaling 0.192 ms/core-step (1930 occurrences across 10 core-steps). |
| `sparse-core-data-format-call.1.cloned.1.call-done` | `call-done` | `models/qwen4_exp/kernels/ple_state.py:203:11` | 97.9 | `null` (`[]`) |  |
| `routing_gmm-local-local-g128-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.54.rows_hbm` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 36.2 | `null` (`[]`) | In(10): `s32[256]{0:T(256)}, s32[1]{0:T(128)}, s32[128]{0:T(128)}...`; Out(1): `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}` 40 layer/graph instances in family totaling 1.124 ms/core-step (400 occurrences across 10 core-steps). |
| `constant_dynamic-update-slice_fusion.4` | `fusion` | `models/qwen4_exp/kernels/ple_state.py:201:15` | 1.7 | `fused_computation.205.clone.1` (`constant`, `dynamic-update-slice`) | 3 layer/graph instances in family totaling 0.027 ms/core-step (180 occurrences across 10 core-steps). |
| `broadcast_select_fusion.13` | `fusion` | `models/qwen4_exp/layers/ple.py:546:0` | 24.2 | `fused_computation.232` (`broadcast`, `constant`, `broadcast`, `select`) | 15 layer/graph instances in family totaling 0.043 ms/core-step (300 occurrences across 10 core-steps). |
| `slice.971` | `slice` | `models/qwen4_exp/kernels/ple_state.py:93:17` | 24.2 | `null` (`[]`) | 7 layer/graph instances in family totaling 0.026 ms/core-step (70 occurrences across 10 core-steps). |
| `qsa_gather_prior_raw.19` | `custom-call` | `models/qwen4_exp/kernels/qsa.py:197:11` | 21.2 | `null` (`[]`) | In(4): `s32[256,244]{1,0:T(8,128)S(1)}, s32[257]{0:T(512)S(1)}, s32[16]{0:T(128)S(1)}...`; Out(1): `bf16[256,8,128]{2,1,0:T(8,128)(2,1)S(1)}` 10 layer/graph instances in family totaling 0.203 ms/core-step (100 occurrences across 10 core-steps). |
| `dynamic_slice.129` | `dynamic-slice` | `models/qwen4_exp/kernels/ple_state.py:188:14` | 1.3 | `null` (`[]`) | 6 layer/graph instances in family totaling 0.074 ms/core-step (810 occurrences across 10 core-steps). |
| `fused_conv1d_gdn_batched_b4_c1.51` | `custom-call` | `kernels/gdn/v3/wrapper.py:780:15` | 20.6 | `null` (`[]`) | In(18): `s32[]{:T(128)S(6)}, s32[256]{0:T(256)S(1)}, s32[256]{0:T(256)S(1)}...`; Out(2): `bf16[16,16,128]{2,1,0:T(8,128)(2,1)S(1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 30 layer/graph instances in family totaling 0.593 ms/core-step (300 occurrences across 10 core-steps). |
| `RPAd-p_1088-bq_1_1-bkv_2176_1088.18` | `custom-call` | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` | 17.1 | `null` (`[]`) | In(10): `s32[16]{0:T(128)}, s32[1952]{0:T(1024)}, s32[17]{0:T(128)}...`; Out(2): `bf16[1,16,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 10 layer/graph instances in family totaling 0.169 ms/core-step (100 occurrences across 10 core-steps). |
| `qsa_write_index_pool_small.13` | `custom-call` | `models/qwen4_exp/kernels/qsa.py:574:23` | 13.4 | `null` (`[]`) | In(7): `s32[256,244]{1,0:T(8,128)S(1)}, s32[16]{0:T(128)}, s32[16]{0:T(128)}...`; Out(1): `bf16[2256512,1,2,256]{3,2,1,0:T(2,128)(2,1)}` 10 layer/graph instances in family totaling 0.078 ms/core-step (100 occurrences across 10 core-steps). |
| `fused_conv1d_gdn_per_seq_b1_c16.30` | `custom-call` | `kernels/gdn/v3/wrapper.py:780:15` | 6.4 | `null` (`[]`) | In(20): `s32[]{:T(128)}, s32[16]{0:T(128)S(1)}, s32[16]{0:T(128)S(1)}...`; Out(2): `bf16[16,16,128]{2,1,0:T(8,128)(2,1)S(1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 30 layer/graph instances in family totaling 0.117 ms/core-step (300 occurrences across 10 core-steps). |
| `output_reduce-t_16_k_8-h_2048.79` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 2.7 | `null` (`[]`) | In(2): `s32[768]{0:T(1024)}, bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}`; Out(1): `bf16[16,2048]{1,0:T(8,128)(2,1)}` 40 layer/graph instances in family totaling 0.104 ms/core-step (400 occurrences across 10 core-steps). |
| `_softmax_topk_op.55` | `custom-call` | `models/qwen4_exp/adapter/router.py:39:11` | 1.9 | `null` (`[]`) | In(1): `f32[8,256]{1,0:T(8,128)S(1)}`; Out(2): `f32[8,8]{1,0:T(8,128)S(1)}, s32[8,8]{1,0:T(8,128)S(1)}` 40 layer/graph instances in family totaling 0.074 ms/core-step (400 occurrences across 10 core-steps). |
| `input_pack_b8_d2048_t16.62` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 1.6 | `null` (`[]`) | In(1): `bf16[16,2048]{1,0:T(8,128)(2,1)}`; Out(1): `bf16[8,8,2,128]{3,2,1,0:T(2,128)(2,1)}` 40 layer/graph instances in family totaling 0.061 ms/core-step (400 occurrences across 10 core-steps). |
| `topk_all_gather_b8_k8_n2_recv.50` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 1.3 | `null` (`[]`) | In(7): `s32[1,1,64]{2,1,0:T(1,128)}, bf16[1,1,64]{2,1,0:T(2,128)(2,1)}, s32[2,1,64]{2,1,0:T(1,128)}...`; Out(4): `s32[2,1,64]{2,1,0:T(1,128)}, bf16[2,1,64]{2,1,0:T(2,128)(2,1)}, s32[]{:S(2)}, s32[]{:S(2)}` 40 layer/graph instances in family totaling 0.047 ms/core-step (400 occurrences across 10 core-steps). |
| `RPAm-p_1088-bq_8_8-bkv_2176_1088.10` | `custom-call` | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` | 1.0 | `null` (`[]`) | In(10): `s32[16]{0:T(128)}, s32[1952]{0:T(1024)}, s32[17]{0:T(128)}...`; Out(2): `bf16[1,16,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 10 layer/graph instances in family totaling 0.010 ms/core-step (100 occurrences across 10 core-steps). |
| `topk_all_gather_b8_k8_n2_send.75` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 0.3 | `null` (`[]`) | In(2): `s32[1,1,64]{2,1,0:T(1,128)}, bf16[1,1,64]{2,1,0:T(2,128)(2,1)}`; Out(5): `s32[2,1,64]{2,1,0:T(1,128)}, bf16[2,1,64]{2,1,0:T(2,128)(2,1)}, s32[]{:S(2)}, s32[]{:S(2)}, s32[]{:S(2)}` 40 layer/graph instances in family totaling 0.010 ms/core-step (400 occurrences across 10 core-steps). |

### `decode_c256` Hot Ops & Custom Calls
| Trace Name | HLO Op | Source (`file:line`) | Per-Call (us) | Fusion (`fused_with`) | Call Shapes / Notes |
|---|---|---|---:|---|---|
| `while.231` | `while` | `models/qwen4_exp/kernels/ple_state.py:203:11` | 2154.8 | `null` (`[]`) | 3 layer/graph instances in family totaling 2.156 ms/core-step (30 occurrences across 10 core-steps). |
| `dynamic-slice_dynamic-update-slice_fusion.2` | `fusion` | `empty in trace` | 2.5 | `fused_computation.288.clone.1` (`constant`, `dynamic-slice`, `dynamic-update-slice`) |  |
| `constant_dynamic-update-slice_fusion.4` | `fusion` | `models/qwen4_exp/kernels/ple_state.py:201:15` | 1.7 | `fused_computation.305.clone.1` (`constant`, `dynamic-update-slice`) | 3 layer/graph instances in family totaling 0.426 ms/core-step (2580 occurrences across 10 core-steps). |
| `dynamic_slice.431` | `dynamic-slice` | `models/qwen4_exp/kernels/ple_state.py:186:19` | 1.4 | `null` (`[]`) | 6 layer/graph instances in family totaling 1.553 ms/core-step (12810 occurrences across 10 core-steps). |
| `constant_dynamic-slice_fusion.31` | `fusion` | `empty in trace` | 1.3 | `fused_computation.289.clone.1` (`constant`, `dynamic-slice`) | 3 layer/graph instances in family totaling 0.631 ms/core-step (5130 occurrences across 10 core-steps). |
| `dynamic-slice_bitcast_fusion.4` | `fusion` | `models/qwen4_exp/kernels/ple_state.py:190:40` | 1.0 | `fused_computation.294.clone.1` (`constant`, `dynamic-slice`, `bitcast`) |  |
| `iota_reduce_fusion` | `fusion` | `runner/tpu_runner.py:10972:0` | 258.4 | `fused_computation` (`iota`, `constant`, `broadcast`, `constant`, `reduce`) |  |
| `RPAd-p_1088-bq_1_1-bkv_2176_1088.14` | `custom-call` | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` | 242.2 | `null` (`[]`) | In(10): `s32[256]{0:T(256)}, s32[31232]{0:T(1024)}, s32[257]{0:T(512)}...`; Out(2): `bf16[1,256,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 10 layer/graph instances in family totaling 2.419 ms/core-step (100 occurrences across 10 core-steps). |
| `fusion` | `fusion` | `vllm/model_executor/layers/utils.py:91:0` | 229.7 | `fused_computation.2` (`fusion`, `fusion`, `convolution`) | 443 layer/graph instances in family totaling 1.828 ms/core-step (4430 occurrences across 10 core-steps). |
| `qsa_gather_prior_raw.10` | `custom-call` | `models/qwen4_exp/kernels/qsa.py:197:11` | 205.1 | `null` (`[]`) | In(4): `s32[256,244]{1,0:T(8,128)S(1)}, s32[257]{0:T(512)S(1)}, s32[256]{0:T(256)}...`; Out(1): `bf16[256,8,128]{2,1,0:T(8,128)(2,1)S(1)}` 10 layer/graph instances in family totaling 1.884 ms/core-step (100 occurrences across 10 core-steps). |
| `fusion.5710` | `fusion` | `models/qwen4_exp/kernels/ple_state.py:191:39` | 0.7 | `fused_computation.308.clone.1` (`constant`, `dynamic-slice`, `bitcast`) | 472 layer/graph instances in family totaling 1.226 ms/core-step (15000 occurrences across 10 core-steps). |
| `fused_conv1d_gdn_batched_b8_c1.44` | `custom-call` | `kernels/gdn/v3/wrapper.py:780:15` | 186.8 | `null` (`[]`) | In(18): `s32[]{:T(128)S(6)}, s32[256]{0:T(256)S(1)}, s32[256]{0:T(256)S(1)}...`; Out(2): `bf16[256,16,128]{2,1,0:T(8,128)(2,1)S(1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 30 layer/graph instances in family totaling 5.547 ms/core-step (300 occurrences across 10 core-steps). |
| `gather_fusion.13` | `fusion` | `models/qwen4_exp/kernels/ple_state.py:223:19` | 0.7 | `fused_computation.1.clone.1` (`custom-call`, `slice`, `reshape`, `transpose`, `gather`, `transpose`, `reshape`) | 53 layer/graph instances in family totaling 0.887 ms/core-step (10810 occurrences across 10 core-steps). |
| `routing_gmm-local-local-g128-m2048-k2048-k2512-n2048-tm32-tk2512-tn2048.79.rows_hbm` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 118.5 | `null` (`[]`) | In(9): `s32[256]{0:T(256)}, s32[1]{0:T(128)}, bf16[256,8,2,128]{3,2,1,0:T(2,128)(2,1)}...`; Out(1): `bf16[2048,8,2,128]{3,2,1,0:T(2,128)(2,1)}` 40 layer/graph instances in family totaling 4.195 ms/core-step (400 occurrences across 10 core-steps). |
| `qsa_write_index_pool_prefill.18` | `custom-call` | `models/qwen4_exp/kernels/qsa.py:521:23` | 21.5 | `null` (`[]`) | In(8): `s32[256,244]{1,0:T(8,128)S(1)}, s32[256]{0:T(256)}, s32[256]{0:T(256)}...`; Out(1): `bf16[2256512,1,2,256]{3,2,1,0:T(2,128)(2,1)}` 10 layer/graph instances in family totaling 0.168 ms/core-step (100 occurrences across 10 core-steps). |
| `output_reduce-t_256_k_8-h_2048.79` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 6.9 | `null` (`[]`) | In(2): `s32[5120]{0:T(1024)}, bf16[2048,8,2,128]{3,2,1,0:T(2,128)(2,1)}`; Out(1): `bf16[256,2048]{1,0:T(8,128)(2,1)}` 40 layer/graph instances in family totaling 0.261 ms/core-step (400 occurrences across 10 core-steps). |
| `fused_conv1d_gdn_per_seq_b1_c128.46` | `custom-call` | `kernels/gdn/v3/wrapper.py:780:15` | 3.8 | `null` (`[]`) | In(20): `s32[]{:T(128)}, s32[256]{0:T(256)S(1)}, s32[256]{0:T(256)S(1)}...`; Out(2): `bf16[256,16,128]{2,1,0:T(8,128)(2,1)S(1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 30 layer/graph instances in family totaling 0.110 ms/core-step (300 occurrences across 10 core-steps). |
| `RPAm-p_1088-bq_128_128-bkv_2176_1088.14` | `custom-call` | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` | 2.9 | `null` (`[]`) | In(10): `s32[256]{0:T(256)}, s32[31232]{0:T(1024)}, s32[257]{0:T(512)}...`; Out(2): `bf16[1,256,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 10 layer/graph instances in family totaling 0.029 ms/core-step (100 occurrences across 10 core-steps). |
| `input_pack_b128_d2048_t64.41` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 2.1 | `null` (`[]`) | In(1): `bf16[128,2048]{1,0:T(8,128)(2,1)}`; Out(1): `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}` 40 layer/graph instances in family totaling 0.077 ms/core-step (400 occurrences across 10 core-steps). |
| `_softmax_topk_op.58` | `custom-call` | `models/qwen4_exp/adapter/router.py:39:11` | 2.0 | `null` (`[]`) | In(1): `f32[128,256]{1,0:T(8,128)S(1)}`; Out(2): `f32[128,8]{1,0:T(8,128)S(1)}, s32[128,8]{1,0:T(8,128)S(1)}` 40 layer/graph instances in family totaling 0.078 ms/core-step (400 occurrences across 10 core-steps). |
| `topk_all_gather_b128_k8_n2_send.41` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 1.5 | `null` (`[]`) | In(2): `s32[1,1,1024]{2,1,0:T(1,128)}, bf16[1,1,1024]{2,1,0:T(2,128)(2,1)}`; Out(5): `s32[2,1,1024]{2,1,0:T(1,128)}, bf16[2,1,1024]{2,1,0:T(2,128)(2,1)}, s32[]{:S(2)}, s32[]{:S(2)}, s32[]{:S(2)}` 40 layer/graph instances in family totaling 0.012 ms/core-step (400 occurrences across 10 core-steps). |
| `topk_all_gather_b128_k8_n2_recv.63` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 1.5 | `null` (`[]`) | In(7): `s32[1,1,1024]{2,1,0:T(1,128)}, bf16[1,1,1024]{2,1,0:T(2,128)(2,1)}, s32[2,1,1024]{2,1,0:T(1,128)}...`; Out(4): `s32[2,1,1024]{2,1,0:T(1,128)}, bf16[2,1,1024]{2,1,0:T(2,128)(2,1)}, s32[]{:S(2)}, s32[]{:S(2)}` 40 layer/graph instances in family totaling 0.050 ms/core-step (400 occurrences across 10 core-steps). |

### `prefill_32k` Hot Ops & Custom Calls
| Trace Name | HLO Op | Source (`file:line`) | Per-Call (us) | Fusion (`fused_with`) | Call Shapes / Notes |
|---|---|---|---:|---|---|
| `qsa_prefill_fused.177` | `custom-call` | `models/qwen4_exp/kernels/qsa.py:1420:16` | 19437.5 | `null` (`[]`) | In(12): `s32[244]{0:T(256)S(1)}, s32[64]{0:T(128)S(1)}, f32[2]{0:T(128)S(1)}...`; Out(1): `bf16[64,4,128,256]{3,2,1,0:T(8,128)(2,1)}` 20 layer/graph instances in family totaling 385.549 ms/core-step (200 occurrences across 10 core-steps). |
| `gather_offload_async_done.10` | `call-done` | `models/qwen4_exp/layers/ple.py:199:0` | 4957.3 | `null` (`[]`) | 19 layer/graph instances in family totaling 50.255 ms/core-step (190 occurrences across 10 core-steps). |
| `RPAm-p_1088-bq_256_128-bkv_2176_1088.11` | `custom-call` | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` | 2675.2 | `null` (`[]`) | In(10): `s32[256]{0:T(256)}, s32[31232]{0:T(1024)}, s32[257]{0:T(512)}...`; Out(2): `bf16[1,8192,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 10 layer/graph instances in family totaling 26.697 ms/core-step (100 occurrences across 10 core-steps). |
| `bitcast_reduce_fusion.10` | `fusion` | `vllm/models/qwen4_exp/common/hyperconnection.py:94:0` | 715.0 | `fused_computation.959` (`fusion`, `convert`, `bitcast`, `broadcast`, `constant`, `pad`, `slice`, `select`...) | 2 layer/graph instances in family totaling 0.826 ms/core-step (20 occurrences across 10 core-steps). Fusion fused_computation.959 has 62 ops (unique opcodes listed). |
| `dynamic-slice_dynamic-update-slice_fusion.2` | `fusion` | `empty in trace` | 2.4 | `fused_computation.358.clone.1` (`constant`, `dynamic-slice`, `dynamic-update-slice`) |  |
| `fused_conv1d_gdn_per_seq_b1_c128.39` | `custom-call` | `kernels/gdn/v3/wrapper.py:780:15` | 497.5 | `null` (`[]`) | In(20): `s32[]{:T(128)}, s32[8192]{0:T(1024)S(1)}, s32[8192]{0:T(1024)S(1)}...`; Out(2): `bf16[8192,16,128]{2,1,0:T(8,128)(2,1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 30 layer/graph instances in family totaling 14.832 ms/core-step (300 occurrences across 10 core-steps). |
| `bitcast_reduce_fusion.12` | `fusion` | `layers/adapter/quantization/unquantized.py:144:0` | 466.6 | `fused_computation.964` (`fusion`, `fusion`, `convolution`, `convert`, `multiply`, `bitcast`, `constant`, `reduce`...) |  |
| `routing_gmm-local-local-g128-m65536-k2048-k2512-n2048-tm256-tk2512-tn2048.40.rows_hbm` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 462.1 | `null` (`[]`) | In(9): `s32[256]{0:T(256)}, s32[1]{0:T(128)}, f8e4m3fn[8192,5,4,128]{3,2,1,0:T(4,128)(4,1)}...`; Out(1): `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}` 40 layer/graph instances in family totaling 13.895 ms/core-step (400 occurrences across 10 core-steps). |
| `gather_fusion.74` | `fusion` | `models/qwen4_exp/kernels/qsa.py:2463:12` | 50.4 | `fused_computation.4.clone.clone.1` (`custom-call`, `slice`, `reshape`, `transpose`, `gather`, `transpose`, `reshape`) | 103 layer/graph instances in family totaling 2.647 ms/core-step (1214 occurrences across 10 core-steps). |
| `all-reduce.85.cloned.1.call-done` | `call-done` | `torch/_library/autograd.py:41:0` | 399.5 | `null` (`[]`) |  |
| `constant_dynamic-slice_fusion.31` | `fusion` | `empty in trace` | 1.3 | `fused_computation.359.clone.1` (`constant`, `dynamic-slice`) | 13 layer/graph instances in family totaling 0.382 ms/core-step (2706 occurrences across 10 core-steps). |
| `fusion.804` | `fusion` | `vllm/model_executor/layers/utils.py:91:0` | 273.7 | `fused_computation.3012` (`fusion`, `fusion`, `convolution`) | 245 layer/graph instances in family totaling 16.999 ms/core-step (2450 occurrences across 10 core-steps). |
| `reduce-scatter.493.cloned.1.call-done` | `call-done` | `empty in trace` | 272.4 | `null` (`[]`) |  |
| `multiply_convert_fusion.75` | `fusion` | `vllm/models/qwen4_exp/common/hyperconnection.py:98:0` | 254.8 | `fused_computation.1598` (`fusion`, `constant`, `dynamic-slice`, `bitcast`, `add`, `add`, `add`, `convert`...) | 119 layer/graph instances in family totaling 10.624 ms/core-step (1190 occurrences across 10 core-steps). |
| `qsa_decode_fused.23` | `custom-call` | `models/qwen4_exp/kernels/qsa.py:2017:14` | 222.9 | `null` (`[]`) | In(10): `s32[256,244]{1,0:T(8,128)}, s32[256]{0:T(256)S(1)}, s32[256]{0:T(256)S(1)}...`; Out(1): `bf16[256,8,256]{2,1,0:T(8,128)(2,1)S(1)}` 10 layer/graph instances in family totaling 2.101 ms/core-step (100 occurrences across 10 core-steps). |
| `qsa_write_index_pool_prefill.16` | `custom-call` | `models/qwen4_exp/kernels/qsa.py:521:23` | 113.5 | `null` (`[]`) | In(8): `s32[256,244]{1,0:T(8,128)S(1)}, s32[8192]{0:T(1024)}, s32[8192]{0:T(1024)S(1)}...`; Out(1): `bf16[2256512,1,2,256]{3,2,1,0:T(2,128)(2,1)}` 10 layer/graph instances in family totaling 1.135 ms/core-step (100 occurrences across 10 core-steps). |
| `output_reduce-t_8192_k_8-h_2048.40` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 92.6 | `null` (`[]`) | In(2): `s32[84480]{0:T(1024)}, bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}`; Out(1): `bf16[8192,2048]{1,0:T(8,128)(2,1)}` 40 layer/graph instances in family totaling 3.358 ms/core-step (400 occurrences across 10 core-steps). |
| `RPAd-p_1088-bq_1_1-bkv_2176_1088.18` | `custom-call` | `kernels/ragged_paged_attention/v3/kernel.py:1925:23` | 56.9 | `null` (`[]`) | In(10): `s32[256]{0:T(256)}, s32[31232]{0:T(1024)}, s32[257]{0:T(512)}...`; Out(2): `bf16[1,8192,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 10 layer/graph instances in family totaling 0.567 ms/core-step (100 occurrences across 10 core-steps). |
| `input_pack_b4096_d2048_t512_qfloat8_e4m3fn_bs512.40` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 30.2 | `null` (`[]`) | In(1): `bf16[4096,2048]{1,0:T(8,128)(2,1)}`; Out(1): `f8e4m3fn[4096,5,4,128]{3,2,1,0:T(4,128)(4,1)}` 40 layer/graph instances in family totaling 0.546 ms/core-step (400 occurrences across 10 core-steps). |
| `qsa_extract_pooled_keys_split.86` | `custom-call` | `models/qwen4_exp/kernels/qsa.py:751:26` | 23.5 | `null` (`[]`) | In(3): `s32[244]{0:T(256)S(1)}, s32[1]{0:T(128)}, bf16[2256512,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; Out(2): `bf16[244,128,128]{2,1,0:T(8,128)(2,1)S(1)}, bf16[16,16,8,128]{3,2,1,0:T(8,128)(2,1)S(1)}` 10 layer/graph instances in family totaling 0.234 ms/core-step (100 occurrences across 10 core-steps). |
| `_softmax_topk_op.42` | `custom-call` | `models/qwen4_exp/adapter/router.py:39:11` | 19.7 | `null` (`[]`) | In(1): `f32[4096,256]{1,0:T(8,128)S(1)}`; Out(2): `f32[4096,8]{1,0:T(8,128)S(1)}, s32[4096,8]{1,0:T(8,128)S(1)}` 40 layer/graph instances in family totaling 0.780 ms/core-step (400 occurrences across 10 core-steps). |
| `qsa_gather_prior_raw.12` | `custom-call` | `models/qwen4_exp/kernels/qsa.py:197:11` | 14.2 | `null` (`[]`) | In(4): `s32[256,244]{1,0:T(8,128)S(1)}, s32[257]{0:T(512)S(1)}, s32[8192]{0:T(1024)S(1)}...`; Out(1): `bf16[256,8,128]{2,1,0:T(8,128)(2,1)S(1)}` 10 layer/graph instances in family totaling 0.126 ms/core-step (100 occurrences across 10 core-steps). |
| `fused_conv1d_gdn_batched_b8_c1.41` | `custom-call` | `kernels/gdn/v3/wrapper.py:780:15` | 13.6 | `null` (`[]`) | In(18): `s32[]{:T(128)S(6)}, s32[256]{0:T(256)S(1)}, s32[256]{0:T(256)S(1)}...`; Out(2): `bf16[8192,16,128]{2,1,0:T(8,128)(2,1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 30 layer/graph instances in family totaling 0.306 ms/core-step (300 occurrences across 10 core-steps). |
| `topk_all_gather_b4096_k8_n2_recv.77` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 9.1 | `null` (`[]`) | In(7): `s32[1,1,32768]{2,1,0:T(1,128)}, bf16[1,1,32768]{2,1,0:T(2,128)(2,1)}, s32[2,1,32768]{2,1,0:T(1,128)}...`; Out(4): `s32[2,1,32768]{2,1,0:T(1,128)}, bf16[2,1,32768]{2,1,0:T(2,128)(2,1)}, s32[]{:S(2)}, s32[]{:S(2)}` 40 layer/graph instances in family totaling 0.352 ms/core-step (400 occurrences across 10 core-steps). |
| `_copy_fn.16` | `custom-call` | `kernels/pool_adapters.py:435:11` | 4.8 | `null` (`[]`) | In(3): `s32[8]{0:T(128)S(1)}, s32[8]{0:T(128)S(1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; Out(1): `bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` 31 layer/graph instances in family totaling 0.146 ms/core-step (310 occurrences across 10 core-steps). |
| `topk_all_gather_b4096_k8_n2_send.40` | `custom-call` | `models/qwen4_exp/adapter/moe.py:208:15` | 3.5 | `null` (`[]`) | In(2): `s32[1,1,32768]{2,1,0:T(1,128)}, bf16[1,1,32768]{2,1,0:T(2,128)(2,1)}`; Out(5): `s32[2,1,32768]{2,1,0:T(1,128)}, bf16[2,1,32768]{2,1,0:T(2,128)(2,1)}, s32[]{:S(2)}, s32[]{:S(2)}, s32[]{:S(2)}` 40 layer/graph instances in family totaling 0.013 ms/core-step (400 occurrences across 10 core-steps). |

---

## 8. Ranked Optimization Levers by Phase

### `decode_c256` (Primary Throughput / TPOT Regime — `31.220 ms/core-step`)
| Rank | Kind | Share (%) | Roofline % | Target / Op | Next Step |
|---:|---|---:|---:|---|---|
| 1 | `other` | **19.52%** | N/A | `_write_ple_state_op` (`while.231`, `6.095 ms/step`) | Replace 256-iteration sequential `jax.lax.while_loop` (`ple_state.py:203`) with a batched Pallas or SparseCore scatter kernel (~5.5 ms/step recoverable). |
| 2 | `kernel-block` | **18.12%** | N/A (opaque) | `fused_conv1d_gdn_batched_b8_c1` (`5.658 ms/step`) | Retune GDN batched state/tile VREG footprint to eliminate `2.96 MB` (`3,047` spill / `3,109` fill bundles out of `5,705`) static VREG spills (~2–3 ms/step recoverable). |
| 3 | `kernel-block` | **13.44%** | **~100%** (HBM) | `routing_gmm-...-m2048` (`4.195 ms/step`, `104.9 us/call`) | Already HBM-roofline saturated (`~3,590 GiB/s`, `0` spills); only weight compression (INT4/FP4) can reduce further. |
| 4 | `kernel-block` | **7.75%** | N/A (opaque) | `RPAd-p_1088-bq_1_1-bkv_2176_1088` (`2.419 ms/step`) | Down `7.02x` from fp8-zerocopy (`16.98 ms`); optional `bkv_sz=1088` or FP8 KV cache to eliminate residual `430 KB` (`106` bundles) spills. |
| 5 | `other` | **7.71%** | N/A | `hyperconnection.py` (`2.408 ms/step`) | Fuse HC stream mixing in `bf16` to eliminate `f32` HBM round-trips. |
| 6 | `kernel-block` | **6.57%** | N/A (opaque) | `qsa_gather_prior_raw` + `qsa_write_index_pool_prefill` (`2.052 ms/step`) | Vectorize/pipeline multi-sequence DMA gathers (currently `67.0%` static scalar opcodes). |
| 7 | `other` | **5.38%** | N/A | `ple.py:199` `gather_offload_async_done` (`1.680 ms/step`) | Issue SparseCore embedding gather earlier to overlap `151 us/layer` behind preceding compute. |
| 8 | `other` | **3.50%** | `3.2%` (HBM) | `_read_ple_state_op` (`while.232`, `1.093 ms/step`) | Replace XLA-lowered 256-iter `lax.gather` loop (`118 GB/s`) with a batched Pallas/SC DMA gather alongside `_write_ple_state_op`. |
| 9 | `exposed-collective` | **2.51%** | N/A | TP/EP/SP collectives (`0.783 ms/step`, `97.44%` overlap) | Already well hidden on 1-chip TP=2/EP=2. |

### `prefill_32k` (Long-Context TTFT / Needle Regime — `625.354 ms/core-step` mean, `917.11 ms` chunk 4)
| Rank | Kind | Share (%) | Roofline % | Target / Op | Next Step |
|---:|---|---:|---:|---|---|
| 1 | `kernel-block` | **61.65%** (71.86% at 32K) | `11.85%` (HBM ctr) | `qsa_prefill_fused` (`385.55 ms/step` mean; `659.02 ms` at 32K) | Double-buffer virtual sub-page DMAs in `qsa.py:1420`, widen KV tile to cut VPU/XLU crosslane masking (`57.9%` vs `8.4%` matrix), and fuse 2x 4-head launches into 1x 8-head launch. |
| 2 | `other` | **9.93%** | N/A | `hyperconnection.py` (`62.07 ms/step`) | Eliminate `f32[4096,8192]` materializations and `as_strided` layout copies across 80 HC blocks. |
| 3 | `other` | **8.18%** | N/A | `ple.py:199` `gather_offload_async_done` (`51.17 ms/step`) | Start PLE SparseCore gather earlier across layers to overlap `50 ms/step` behind QSA/attention compute, or deduplicate 131K-row gathers. |
| 4 | `kernel-block` | **4.27%** | N/A (opaque) | `RPAm-p_1088-bq_256_128-bkv_2176_1088` (`26.70 ms/step`) | Retune tiles to remove `8.16 MB` (`7,219` spill bundles) VREG spills after QSA/HC/PLE. |
| 5 | `kernel-block` | **2.42%** | N/A (opaque) | `fused_conv1d_gdn_per_seq_b1_c128` (`15.14 ms/step`) | Reduce `11.12 MB` (`7,908` spill bundles) VREG spills. |
| 6 | `kernel-block` | **2.22%** | `28.8%` (FP8 peak) | `routing_gmm-...-m65536` (`13.90 ms/step`, `~593.5 TFLOP/s`) | Negligible share in `prefill_32k`. |
| 7 | `exposed-collective` | **1.31%** | N/A | TP/EP/SP collectives (`8.19 ms/step`, `89.15%` overlap) | Negligible on 1-chip TP=2/EP=2. |

### `decode_c16` (Low-Concurrency Decode Regime — `8.019 ms/core-step`)
| Rank | Kind | Share (%) | Roofline % | Target / Op | Next Step |
|---:|---|---:|---:|---|---|
| 1 | `other` | **14.37%** | N/A | `hyperconnection.py` (`1.152 ms/step`) | Fuse HC stream mixing in `bf16` and remove layout copies. |
| 2 | `kernel-block` | **14.02%** | N/A (opaque) | `routing_gmm-...-m128` (`1.124 ms/step`, `0` spills) | Already HBM-efficient; prioritize surrounding MoE glue (`8.67%`) or higher concurrency. |
| 3 | `recompilation-padding` | **13.13%** | `3.3%` (HBM) | `_read_ple_state_op` (`while.63`, `1.053 ms/step`) | Fixed 256-iter `lax.gather` runs all 256 slots even at `c=16`; replace with active-seq Pallas/SC batched gather. |
| 4 | `scheduler-batching` | **11.42%** | `70.0%` (HBM) | Non-HC Dense GEMMs (`0.915 ms/step`) | Increase decode concurrency or FP8-quantize remaining BF16 dense projections. |
| 5 | `kernel-block` | **8.86%** | N/A (opaque) | `fused_conv1d_gdn_batched_b4_c1` (`0.711 ms/step`, `1.90 MB` spills) | Cut GDN VREG spills and skip dispatching `per_seq` fallback (`0.117 ms/step`) on decode-only steps. |
| 6 | `other` | **8.67%** | N/A | MoE routing/pack/reduce + XLA glue (`0.696 ms/step`) | Fuse MoE router/pack glue ops. |
| 7 | `exposed-collective` | **8.09%** | N/A | TP/EP/SP collectives (`0.649 ms/step`, `90.06%` overlap) | Overlap remaining small collectives. |
| 8 | `other` | **5.46%** | N/A | `_write_ple_state_op` (`while.61`, `0.438 ms/step`) | Replace with batched Pallas/SC scatter. |
| 9 | `kernel-block` | **2.11%** | N/A (opaque) | `RPAd-p_1088-bq_1_1-bkv_2176_1088` (`0.169 ms/step`) | Already resolved (down `6.41x` from `1.086 ms` / `9.72%`). |

---

## 9. Saved Raw Tool Artifacts

All raw XProf JSON/text outputs are saved under `~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/{decode_c16,decode_c256,prefill_32k}/`, including `get_hosts.json`, `get_overview*.json`, `get_kpi_metrics*.json`, `get_roofline_model.json`, `get_hlo_op_profile_*.json`, `get_top_hlo_ops_100.json`, `get_hlo_stats_*.json`, `get_kernel_stats*.json`, `get_kernel_utilization_rank0.json`, `get_utilization_viewer_r0_d0.json`, `get_memory_profile_rank0.json`, `analyze_async_overlap_rank0.json`, `events_db_info_rank{0,1}.json`, `agg_events_rank{0,1}.json`, `q_modules_ref.json`, `q_ple_while_ref.json`, `q_cc_dist_ref.json`, `q_prefill_per_step_ref.json`, `list_hlo_modules.json`, `graph_short_txt_mod*.json`, `decode_c16/llo/*` (all 12 kernels x 6 modes), and `profiling_result.json`.
