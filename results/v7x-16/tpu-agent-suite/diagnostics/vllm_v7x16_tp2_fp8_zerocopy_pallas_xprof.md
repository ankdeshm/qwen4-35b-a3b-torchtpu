# TPU v7x 3-Phase XProf Diagnostics Report: Qwen/Qwen4-35B-A3B (vLLM-TorchTPU fp8-zerocopy Online-FP8 + Pallas QSA)

- **Profiler:** `xprof 2.24.4` (`<XPROF_VENV>/bin/python -m xprof.cli.xprof_cli`)
- **Artifact root:** `~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/` *(requested `run_id` `<RUN_ID>` had no run directory; stored under active session run namespace `<RUN_ID>`)*
- **Hardware constants (`get_roofline_model` `device_info`):** `TPU v7x`, 2 TensorCores per chip (`device_core_count=2`, `megacore=0.0`), per-core BF16 peak `1,028,750.0 GFLOP/s` (`2,057,500.0 GFLOP/s` FP8), per-core HBM peak `3,433.0 GiB/s` (`3,686.16 GB/s`), HBM ridge point `279.085 FLOP/byte`, HBM capacity `94.74 GiB` per TensorCore (`get_memory_profile`).
- **Workload context (from request & `capture_manifest.json`):** `Qwen/Qwen4-35B-A3B` on 1 TPU v7x chip (`TP=2`, `EP=2`), Online-FP8 W8A8 experts (`QUANTIZE_ON_LOAD_PREFIXES=experts,shared_expert`, `MOE_REQUANTIZE_WEIGHT_DTYPE=float8_e4m3fn`), `--enable-hc-sp`, `--block-size 512`, `--enable-prefix-caching`, `--max-num-seqs 256`, stock v7x SparseCore `ple_state.py`, custom zero-copy virtual 2x sub-page Pallas QSA patch (`tpu_pallas_qsa_subpage_compact.patch`).
  - `decode_c16`: ISL=512, OSL=192, c=16 (`rank0` 379.9 MB, `rank1` 179 KB; read duration 325s incl. LLO static analysis).
  - `decode_c256`: ISL=512, OSL=192, c=256 (`rank0` 92.0 MB, `rank1` 214 KB; read duration 115s).
  - `prefill_32k`: ISL=32,768, OSL=16, c=8 (`rank0` 105.3 MB, `rank1` 217 KB; read duration 118s).

---

## 1. Executive Summary (Measured vs. Inferred)

### Measured Facts
1. **FP8 W8A8 Expert Utilization (`routing_gmm` + `shared_expert`):**
   - Online-FP8 W8A8 is active and verified in HLO instruction operands and `kernel_metadata` across all 40 MoE layers (`f8e4m3fn[128,2048,1024]` gate/up + `f8e4m3fn[128,512,2048]` down per local core) and in `shared_expert` (`quantized_matmul/util.py:92,326` using `f8e4m3fn[128,512]` x `f8e4m3fn[512,2048]`).
   - Activation quantization mode scales by bucket:
     - `decode_c16` (`m=128`, `tile_m=16`): `gate_up` runs W8A8 FP8 (`dynamic_quant` `block_size=512`), while `down` runs W8A16 (`weight_only_scale_after`, `matmul_dtype=bfloat16`); `0` static VREG spills.
     - `decode_c256` (`m=2048`, `tile_m=32`): both `gate_up` and `down` run W8A8 FP8 (`dynamic_quant` `block_size=512`); `0` static VREG spills.
     - `prefill_32k` (`m=65536`, `tile_m=256`): `input_pack_b4096_d2048_t512_qfloat8_e4m3fn_bs512` pre-quantizes activations to `f8e4m3fn` before `all_gather` (cutting EP activation traffic in half), and both `gate_up` (`static_quant`) and `down` (`dynamic_quant`) run W8A8 FP8 (`2.27 MB` static VREG spills).
   - **TPU:0 hardware performance counters (`get_utilization_viewer`, `get_kernel_utilization`):**
     - `decode_c16`: `Avg MXU Busy = 0.81%` (`MXU BF16 = 0.53%`, `MXU E4M3+E5M2 = 0.28%`, FP8 = `34.58%` of active MXU cycles).
     - `decode_c256`: `Avg MXU Busy = 3.08%` (`MXU BF16 = 2.41%`, `MXU E4M3+E5M2 = 0.67%`, FP8 = `21.83%` of active MXU cycles).
     - `prefill_32k`: `Avg MXU Busy = 9.27%` (`MXU BF16 = 8.45%`, `MXU E4M3+E5M2 = 0.81%`, FP8 = `8.28%` of active MXU cycles).
   - **Device time share (`get_hlo_stats` active XLA Ops):** `routing_gmm` across all 40 layers takes **`9.52%`** (`1.063 ms/step`, `26.6 us/call`) in `decode_c16`, **`8.98%`** (`4.241 ms/step`, `106.0 us/call`) in `decode_c256`, and **`2.21%`** (`13.888 ms/step`, `347.2 us/call`) in `prefill_32k`.
   - **Derived roofline efficiency of `routing_gmm` (arithmetic on measured weight shapes + durations):**
     - In `decode_c256`, loading all 128 local experts' FP8 weights (`385.5 MiB = 0.3765 GiB/layer`) in `106.0 us` implies **`3,552 GiB/s`** (effectively **~100% of v7x's `3,433 GiB/s` per-core HBM peak**, reflecting slight expert sparsity across `93.8–119.2 us`).
     - In `prefill_32k`, ~32,768 local token-expert assignments (`206.16 GFLOPs/layer`) in `347.2 us` achieves **`593.8 TFLOP/s`** per core (**`28.9%`** of `2,057.5 TFLOP/s` FP8 peak, **`57.7%`** of `1,028.8 TFLOP/s` BF16 peak).

2. **Pallas QSA `prefill_32k` Share (`qsa_prefill_fused`):**
   - `qsa_prefill_fused` (20 ops = 2 x 4-head calls across 10 QSA layers, consuming the zero-copy virtual 2x sub-page pool view `bf16[2256512,1,2,256]`) accounts for **`61.42%`** of active XLA Ops time (`3,861.73 ms` across 10 core-steps = `386.17 ms/core-step`, `19.31 ms/call` mean).
   - Across the 5 chunked prefill steps on `TPU:0` (`446.90`, `617.61`, `817.47`, `930.29`, `355.82 ms`), `qsa_prefill_fused` scales linearly with prefix length: **`192.95 ms` (43.18%) -> `378.99 ms` (61.36%) -> `566.04 ms` (69.24%) -> `669.35 ms` (71.95% at 32K)**, adding **~187 ms per +8K KV tokens**.
   - At 32K KV (chunk 4), `qsa_prefill_fused` (`669.35 ms`) is **14.5x slower** than full-attention `RPAm` (`46.23 ms`) over the identical 32K KV history.
   - Hardware counters during `prefill_32k` show both MXU (`9.27%`) and HBM (`12.09%`) are severely starved while Vector ALUs (`21.83%`), VPU (`15.70%`), and XLU (`6.52%`) stay busy. Static LLO analysis of `qsa_prefill_fused.160` (`4,380` bundles, `5,320` instructions, only `94 KB` spills) shows only **`8.3%` matrix opcodes** (`444`) vs **`57.3%` vector + crosslane** (`2,092` vector + `959` crosslane, including `346` `VECTOR_COMBINE_LOW` and `323` `VECTOR_MULTI_SUBLANE_ROTATE_TZ`) and only **`9` static DMA instructions** inside a single `4,296`-bundle loop body.

3. **Remaining Bottlenecks Across Phases:**
   - **`decode_c256` (`47.25 ms/core-step` active; steady-state forward `46.64 ms` + LM head `0.51 ms` + argmax sampler `0.26 ms` + metadata `0.03 ms` = `47.44 ms/step`, zero inter-step host bubble):**
     1. **`RPAd-p_1088-bq_1_1-bkv_17408_17408` (`35.93%`, `16.98 ms/step`, `1,697.7 us/call`):** 10 full-attention layers scale 15.6x from `c=16`. Static LLO analysis exposes **`5.68 MB` of VREG spills** (`2,400` static spill + `2,408` fill bundles out of `12,885` bundles) driven by the oversized `bkv=17,408` (16 x 1,088-slot pages) tile.
     2. **PLE state & SparseCore gather (`19.23%`, `9.09 ms/step`, plus `1.91%` `pad_maximum_fusion.10` = `21.14%` / `9.99 ms/step`):** `ple_state.py` `while.230` executes 256 sequential per-sequence `dynamic-slice` / `dynamic-update-slice` iterations (`24.77 ms` inclusive on `TPU:0` = **`4.95 ms/step`**); `slice_bitcast_fusion.30/.31` copy the entire `2.31 GB` (`[2074,1088,1,2,256]`) page pool every step (`1.81 ms/step`); `gather_fusion.44/.45` take `0.58 ms/step`; `pad_maximum_fusion.10` re-concatenates `448+640->1088` at `592 GB/s` (`0.90 ms/step`); and `ple.py:199` `gather_offload_async_done` waits add `1.49 ms/step` (`3.16%`).
     3. **`fused_conv1d_gdn_batched_b8_c1` (`11.97%` incl. per-seq fallback, `5.65 ms/step`, `184.7 us/call`):** 30 GDN layers suffer **`2.96 MB` static VREG spills** across `3,047` spill and `3,109` fill bundles out of only `5,705` bundles (>53% of bundles spilling).
     4. **`routing_gmm` (`8.98%`, `4.24 ms/step`), `hyperconnection.py` (`5.21%`, `2.46 ms/step`), `qsa_gather_prior_raw` + `qsa_write_index_pool_prefill` (`4.28%`, `2.02 ms/step`), Collectives (`1.54%`, `0.73 ms/step`, `96.40%` async overlap).**
   - **`decode_c16` (`11.17 ms/core-step` active; steady-state steps 1–4 = `11.11 ms` forward):**
     1. **Fixed batch-invariant PLE pool copies + unbucketed 256-slot reassembly:** `ple_state.py` (`25.95%`, `2.90 ms/step`) + `pad_maximum_fusion` (`8.10%`, `0.90 ms/step`) = **`34.05%` (`3.80 ms/step`)** — identical millisecond cost as `c=256` because `slice_bitcast_fusion` copies all `2,074` pages and `gather_fusion`/`pad_maximum_fusion` materialize `256`-slot buffers even at `c=16`.
     2. **Dense GEMMs (`14.17%`, `1.58 ms/step`)**, **`RPAd` (`9.72%`, `1.09 ms/step`)**, **`routing_gmm` (`9.52%`, `1.06 ms/step`)**, **GDN (`6.36%`, `0.71 ms/step`)**, **Collectives (`5.41%`, `0.60 ms/step`)**.
   - **`prefill_32k` (`628.76 ms/core-step` active mean; chunk 4 = `930.29 ms`):**
     1. **`qsa_prefill_fused` (`61.42%`, `386.17 ms/core-step` mean, `71.95%` in chunk 4)**.
     2. **`hyperconnection.py` (`9.86%`, `61.98 ms/core-step`):** unfused `f32`-upcast residual mixing (`convert_reduce_fusion`, `multiply_convert_fusion`, `bitcast_reduce_fusion`) and `as_strided` layout copies across 80 HC blocks.
     3. **PLE SparseCore gather waits (`8.74%`, `54.97 ms/core-step`):** `ple.py:199` `gather_offload_async_done` stalls TensorCore for a constant `50.05 ms/step` (`7.70%`) on every 8K chunk (`131,072`-row gather).
     4. **`RPAm` (`4.24%`, `8.16 MB` VREG spills)**, **GDN (`2.42%`, `11.12 MB` VREG spills)**, **`routing_gmm` (`2.21%`)**, **Collectives (`1.34%`, `90.53%` async overlap)**.

### Inferred Bottleneck Diagnosis
- **FP8 MoE experts are already solved for decode:** `routing_gmm` at `c=256` sits right on the TPU v7x HBM bandwidth ceiling (`~100%` of `3,433 GiB/s`, `0` VREG spills) and is only `8.98%` of decode step time (`2.21%` of `prefill_32k`). Low capture-wide FP8 MXU utilization (`0.28–0.81%`) is a denominator effect (small time share of `routing_gmm` + HBM-bound decode), NOT an underperforming FP8 kernel.
- **For decode throughput (`c=256`, currently `4,670.9 tok/s/chip` at `53.50 ms` TPOT on 1K/960):** The top three actionable levers total **`69.0%` (`32.6 ms/step`)** of active decode time: (1) fixing `RPAd` `bkv=17,408` tiling & `5.68 MB` VREG spills (`35.93%`), (2) eliminating `ple_state.py`'s 256-iter `while.230` scatter loop + 2.31 GB full-pool pre-slice copies + `pad_maximum_fusion.10` (`19.23% + 1.91%`), and (3) fixing `fused_conv1d_gdn_batched_b8_c1`'s `2.96 MB` VREG spills (`11.97%`).
- **For long-context TTFT (`prefill_32k` / Needle 32K–120K):** `qsa_prefill_fused` (`61.42%` mean, `71.95%` at 32K) is the overwhelming bottleneck, starved on both MXU and HBM due to unpipelined/fine-grained virtual sub-page DMAs and heavy VPU/XLU cross-lane masking (`57.3%` static opcodes), followed by `hyperconnection.py` `f32` upcasts (`9.86%`) and unhidden `ple.py:199` SparseCore gather waits (`8.74%`).

---

## 2. Trace Coverage & Profiler Caveats

### Coverage (`aggregate_xplane_events`, `events_db_info`, `get_hosts`)

| Trace | Files in Dir | Devices Traced | `/device:TPU:0` Op Occurrences (`XLA Ops`) | `/device:TPU:1` Op Occurrences (`XLA Ops`) | SparseCore Op Occurrences (SC0/SC1 on TPU0 & TPU1) | LLO Static Debug Info |
|---|---|---|---:|---:|---:|---|
| `decode_c16` | `rank0` (380 MB), `rank1` (179 KB host-only) | `TPU:0`, `TPU:1`, 4 SparseCores, `cpu:0` (r0/r1) | 55,621 (44,690) | 44,725 (44,690) | 200 / 20 / 40 / 20 | **Present** (2,158 static modules covering all server buckets) |
| `decode_c256` | `rank0` (92 MB), `rank1` (214 KB host-only) | `TPU:0`, `TPU:1`, 4 SparseCores, `cpu:0` (r0/r1) | 98,176 (84,980) | 85,015 (84,980) | 555 / 75 / 95 / 75 | `UNAVAILABLE` (`LLO_DATA_ABSENT`) |
| `prefill_32k` | `rank0` (105 MB), `rank1` (217 KB host-only) | `TPU:0`, `TPU:1`, 4 SparseCores, `cpu:0` (r0/r1) | 79,740 (62,939) | 62,984 (62,939) | 4,040 / 590 / 755 / 590 | `UNAVAILABLE` (`LLO_DATA_ABSENT`) |

*Notes on coverage:*
- **Complete TP=2 chip coverage:** `rank0_gke-tpu-node.xplane.pb` records BOTH TensorCores (`/device:TPU:0` and `/device:TPU:1`) and all 4 SparseCores on chip 0, with identical `XLA Ops` counts and balanced self-times (`55.825` vs `55.825 ms`, `236.221` vs `236.219 ms`, `3,142.889` vs `3,144.515 ms`). `rank1_gke-tpu-node.xplane.pb` holds only `cpu:0` host threads.
- `94,039` hardware performance-counter events (`VF_CHIP_*`) on `/device:TPU:0` were excluded from `op_event_counts` per protocol. `/device:TPU:0` carries `Async XLA Ops` and `XLA Modules`/`TraceMe` lines in addition to `XLA Ops`, explaining its higher aggregate count than `/device:TPU:1`.
- **Hardware counters (`get_utilization_viewer` / `get_kernel_utilization`)** exist on `/device:TPU:0` only (`NO_DATA` on `device=1`).
- **Capture-start `barrier-cores` skew:** Step 0 on `TPU:0` begins with a `22.41 ms` (`decode_c16`), `28.17 ms` (`decode_c256`), or `28.12 ms` (`prefill_32k`) `XLA TraceMe` `barrier-cores` waiting for `TPU:1` to enter the profile window. Steps 1–4 have `0.00 ms` `barrier-cores` and <0.26 ms inter-step gap; `decode_c16`'s `32.48%` `IDLE` in `get_hlo_op_profile` is largely this capture-start skew, not steady-state host starvation.

### What XProf Tools Could Not See
1. **Opaque custom-call cost model blindness:** Pallas/Mosaic `tpu_custom_call` kernels account for `23.89%` / `57.38%` / `70.91%` of total roofline time (`30.94%` / `62.19%` / `72.26%` of active `TPU:0` kernel time) and carry `0` FLOPs and `0` bytes in XLA's static cost model (`flops_provenance`: `mixed` / `opaque_custom_call` / `mixed`, `has_opaque_custom_calls: true`). Therefore `get_roofline_model` and `get_kpi_metrics` compute efficiency (`0.25%` / `1.13%` / `2.30%`) and roofline utilization (`18.69%` / `17.50%` / `9.83%`) are **strict lower bounds**.
2. **`get_kpi_metrics` vs. v7x periodic counters:** `get_kpi_metrics` reports `step_time_ms: "0.00"` (no step markers emitted by vLLM) and `mxu_utilization_percent: null` (`unavailable`), whereas `get_utilization_viewer` and `get_kernel_utilization` recover actual TPU v7x hardware counters (`Avg MXU Busy`, `MXU BF16`, `MXU E4M3+E5M2`, `HBM Rd+Wr`, `Vector ALUs`, `VPU`, `XLU`). Note those counters are averaged over the free-running TensorCore clock across the whole capture window.
3. **LLO static schedule semantics:** `get_llo_static_analysis` data (extracted from `decode_c16/rank0`'s 2,158 compile-time LLO modules covering all compiled buckets) represents the **static modelled compiler schedule** (opcodes, VREG spills, bundle counts, region trees), distinct from runtime hardware counter measurements.
4. **Remote image source files:** Stack frames point to `/workspace/vllm-torchtpu/src/vllm_torchtpu/...` inside the remote GKE serving container image (not present on this macOS host); because no running server was supplied for `introspect_kernel.py`, `source_file` is omitted from structured rows rather than guessed.

---

## 3. Side-by-Side KPI, Hardware Counter & Roofline Comparison

| Metric | `decode_c16` | `decode_c256` | `prefill_32k` | Source Tool |
|---|---:|---:|---:|---|
| Active step time (mean/core-step) | `11.169 ms` | `47.248 ms` | `628.764 ms` | `get_hlo_stats` (`/10`) |
| Steady-state forward step (`TPU:1`) | `11.11 ms` | `46.64 ms` | `419 / 618 / 817 / 930 / 356 ms` | `query_events_db` (`XLA Modules`) |
| Device duty cycle (capture-wide) | `67.7%` | `88.2%` | `99.0%` | `get_kpi_metrics` |
| Custom-call share (active `TPU:0` / total roofline) | `30.94%` / `23.89%` | `62.19%` / `57.38%` | `72.26%` / `70.91%` | `get_kernel_stats` / `get_kpi_metrics` |
| **HW Counter: Avg MXU Busy** | `0.81%` | `3.08%` | `9.27%` | `get_utilization_viewer` |
| **HW Counter: MXU BF16** | `0.53%` (`65.42%` share) | `2.41%` (`78.17%` share) | `8.45%` (`91.72%` share) | `get_utilization_viewer` / `get_kernel_utilization` |
| **HW Counter: MXU FP8 (E4M3+E5M2)** | `0.28%` (`34.58%` share) | `0.67%` (`21.83%` share) | `0.81%` (`8.28%` share) | `get_utilization_viewer` / `get_kernel_utilization` |
| HW Counter: MXU matpush | `6.82%` | `20.05%` | `7.22%` | `get_utilization_viewer` |
| **HW Counter: HBM Rd+Wr Util** (Rd/Wr split) | `16.00%` (70.3/29.7) | `19.04%` (67.6/32.4) | `12.09%` (62.2/37.8) | `get_utilization_viewer` |
| HW Counter: Vector ALUs / VPU | `12.55%` / `4.30%` | `23.07%` / `14.97%` | `21.83%` / `15.70%` | `get_utilization_viewer` |
| HW Counter: Scalar Unit / Avg XLU Busy | `2.27%` / `0.51%` | `4.68%` / `2.96%` | `4.83%` / `6.52%` | `get_utilization_viewer` |
| HW Counter: SC Vector Issue / Clocks Skipped | `0.89%` / `0.14%` | `0.43%` / `0.45%` | `0.55%` / `2.98%` | `get_utilization_viewer` |
| Roofline utilization (lower bound) | `18.69%` (`mixed`) | `17.50%` (`opaque_custom_call`) | `9.83%` (`mixed`) | `get_kpi_metrics` / `get_roofline_model` |
| Roofline compute eff. (lower bound) | `0.25%` | `1.13%` | `2.30%` | `get_roofline_model` |
| Async overlap ratio / TC-SC concurrency | `90.24%` / `79.21%` | `96.40%` / `99.03%` | `90.53%` / `99.91%` | `analyze_async_overlap` |
| Peak HBM usage (of `94.74 GiB`/core) | `83.80 GiB` (`88.45%`) | `84.02 GiB` (`88.68%`) | `83.85 GiB` (`88.51%`) | `get_memory_profile` |

---

## 4. Complete 100% Active Device Time Attribution (`get_hlo_stats --limit=0`)

*(All `ms` values below are 2-core combined totals over 5 steps = 10 core-steps; divide by `10` for ms/core-step. Sum checks reconcile to `0.000 ms`.)*

| Component | `decode_c16` ms/step (%) | `decode_c256` ms/step (%) | `prefill_32k` ms/step (%) | Primary Source File |
|---|---:|---:|---:|---|
| **QSA prefill kernel (`qsa_prefill_fused`, 20 calls)** | `0.000` (0.00%) | `0.000` (0.00%) | **`386.173` (61.42%)** | `qwen4_exp/kernels/qsa.py:1420` |
| **Full-Attn RPA decode (`RPAd`, 10 layers)** | `1.086` (9.72%) | **`16.977` (35.93%)** | `0.388` (0.06%) | `ragged_paged_attention/v3/kernel.py:1916` |
| **Full-Attn RPA prefill/mixed (`RPAm`, 10 layers)** | `0.010` (0.09%) | `0.030` (0.06%) | `26.655` (4.24%) | `ragged_paged_attention/v3/kernel.py:1916` |
| **PLE state (`ple_state.py`: slice/gather/while/SC)** | **`2.897` (25.94%)** | **`7.374` (15.61%)** | `2.518` (0.40%) | `qwen4_exp/kernels/ple_state.py:74,186` |
| **PLE SparseCore gather offload (`ple.py:199,217`)** | `0.000` (0.00%) | `1.491` (3.16%) | **`49.963` (7.95%)** | `qwen4_exp/layers/ple.py:199,217` |
| **PLE SC data-format offload** | `0.001` (0.01%) | `0.222` (0.47%) | `2.485` (0.40%) | `sparse-core-data-format-call` |
| **`pad_maximum_fusion` (unattributed 256-slot concat)** | `0.905` (8.10%) | `0.904` (1.91%) | `1.316` (0.21%) | `empty in trace` |
| **GDN linear-attn kernels (`fused_conv1d_gdn`, 30 layers)** | `0.711` (6.36%) | **`5.654` (11.97%)** | `15.194` (2.42%) | `kernels/gdn/v3/wrapper.py:780` |
| **MoE FP8 experts kernel (`routing_gmm`, 40 layers)** | `1.063` (9.52%) | `4.241` (8.98%) | `13.888` (2.21%) | `qwen4_exp/adapter/moe.py:208` |
| MoE routing/pack/reduce custom calls + XLA glue | `0.654` (5.86%) | `0.999` (2.11%) | `7.839` (1.24%) | `qwen4_exp/adapter/moe.py`, `router.py` |
| **QSA decode/index/prior custom calls + prep** | `0.377` (3.38%) | `2.172` (4.60%) | `8.475` (1.35%) | `qwen4_exp/kernels/qsa.py` |
| **Dense GEMMs (`convolution fusion`, incl. HC & shared_expert)** | `1.583` (14.17%) | `2.041` (4.32%) | `25.186` (4.01%) | `layers/utils.py`, `hyperconnection.py`, `unquantized.py`, `quantized_matmul/util.py` |
| **Elementwise / HC / data formatting / layout** | `1.091` (9.77%) | `3.898` (8.25%) | **`70.376` (11.19%)** | `hyperconnection.py` (`9.86%` total in prefill_32k!), `layernorm.py` |
| **Collectives (TP/EP/SP comm)** | `0.604` (5.41%) | `0.727` (1.54%) | `8.416` (1.34%) | `moe.py`, `model.py`, `helper_cache.py` |
| GDN/RPA non-kernel, async copies, misc | `0.187` (1.67%) | `0.518` (1.10%) | `10.891` (1.73%) | various |
| **TOTAL ACTIVE XLA OPS (`100.00%`)** | **`11.169 ms`** | **`47.248 ms`** | **`628.764 ms`** | `get_hlo_stats --limit=0` |

### `prefill_32k` Per-Chunk Scaling (`query_events_db` on `TPU:0`)

| Prefill Step | Step Wall (ms) | `qsa_prefill_fused` (ms / %) | `RPAm` (ms / %) | `gather_offload_async_done` (ms / %) | `fused_conv1d_gdn` (ms) | `routing_gmm` (ms) | All Other Ops (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Step 1 (chunk 0–8K, incl. 28.1ms startup barrier) | 446.90 | 192.95 (43.18%) | 13.15 (2.94%) | 50.05 (11.20%) | 15.06 | 14.60 | 132.79 |
| Step 2 (chunk 8K–16K) | 617.61 | 378.99 (61.36%) | 25.96 (4.20%) | 50.05 (8.10%) | 15.06 | 14.54 | 133.06 |
| Step 3 (chunk 16K–24K) | 817.47 | 566.04 (69.24%) | 38.78 (4.74%) | 50.06 (6.12%) | 15.06 | 14.51 | 132.84 |
| Step 4 (chunk 24K–32K) | **930.29** | **669.35 (71.95%)** | **46.23 (4.97%)** | 50.07 (5.38%) | 15.78 | 15.70 | 133.46 |
| Step 5 (tail / new prompt chunk) | 355.82 | 132.58 (37.26%) | 9.49 (2.67%) | 50.04 (14.06%) | 15.10 | 14.47 | 134.99 |

---

## 5. Static LLO Schedule Analysis (`get_llo_static_analysis` from `decode_c16/rank0`, Modelled Static Schedule)

| Kernel (`hlo_instruction_name`) | Total Insts | Total Bundles | Matrix % | Vector % | Load/Store % | Crosslane % | Scalar % | DMA Insts | Peak VREG | Static Spill Bytes | Spill / Fill Bundles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `routing_gmm-...-m128-tm16` (`decode_c16`) | 4,001 | 2,276 | 25.6% | 8.8% | 30.2% | 1.2% | 27.9% | 79 | 66 | `144 B` | **0 / 0** |
| `routing_gmm-...-m2048-tm32` (`decode_c256`) | 5,605 | 2,812 | 18.8% | 12.5% | 22.2% | 1.1% | 36.5% | 206 | 67 | `164 B` | **0 / 0** |
| `routing_gmm-...-m65536-tm256` (`prefill_32k`) | 38,885 | 12,162 | 12.8% | 18.5% | 19.0% | 1.4% | 38.6% | 1,834 | 67 | **`2.27 MB`** | 1,328 / 1,803 |
| `qsa_prefill_fused.160` (`prefill_32k`) | 5,320 | 4,380 | **8.3%** | **39.3%** | 21.2% | **18.0%** | 8.9% | **9** | 64 | `94 KB` | 23 / 23 |
| `RPAd-p_1088-bq_1_1-bkv_17408_17408.10` (`decode`) | 44,620 | 12,885 | 11.0% | 48.7% | 30.6% | 2.8% | 1.6% | 55 | 66 | **`5.68 MB`** | **2,400 / 2,408** |
| `RPAm-p_1088-bq_256_128-bkv_2176_1088.10` (`prefill`) | 55,099 | 11,911 | 11.2% | 42.1% | 37.5% | 1.1% | 0.8% | 27 | 68 | **`8.16 MB`** | **7,219 / 8,782** |
| `fused_conv1d_gdn_batched_b8_c1.30` (`decode_c256`) | 32,599 | 5,705 | 7.9% | 39.3% | 35.2% | 11.0% | 4.5% | 129 | 66 | **`2.96 MB`** | **3,047 / 3,109** |
| `fused_conv1d_gdn_per_seq_b1_c128.30` (`prefill`) | 88,331 | 14,677 | 8.0% | 42.4% | 28.8% | 15.6% | 0.4% | 43 | 66 | **`11.12 MB`** | **7,908 / 10,966** |
| `qsa_gather_prior_raw.10` (`decode`) | 230 | 219 | 0.0% | 1.3% | 3.9% | 0.0% | **67.0%** | 8 | 2 | `0 B` | 0 / 0 |
| `qsa_decode_fused.10` (`prefill` mixed) | 1,578 | 3,917 | 10.5% | 28.7% | 12.9% | 4.4% | 30.9% | 16 | 54 | `52 B` | 0 / 0 |

---

## 6. Top Ops, Custom Calls, Provenance, Fusion & Call Shapes

*(Full verbatim operand/output `call_shapes` with `{layout}` for every custom call family are preserved in `profiling_result.json` and the `q_all_cc_ref.json` artifacts; key highlights below.)*

### `decode_c16` Hot Ops & Custom Calls
| Trace Name | HLO Op / Category | Source (`file:line`) | Per-Call (us) | Fusion (`fused_with`) | Key Shapes / Notes |
|---|---|---|---:|---|---|
| `slice_bitcast_fusion` | loop fusion | `qwen4_exp/kernels/ple_state.py:74:11` | 1,061.4 | `fused_computation.232` (`slice`, `bitcast`) | Slices `bf16[2074,1088,1,2,256]` -> `bf16[2074,640,2,256]` (`2,385 GB/s` HBM) |
| `pad_maximum_fusion` | loop fusion | `empty in trace` | 897.1 | `fused_computation.234` (`constant`, `pad`, `pad`, `maximum`) | Reassembles `bf16[256,448+640->1088,1,2,256]` (`592 GB/s`) |
| `slice_bitcast_fusion.1` | loop fusion | `qwen4_exp/kernels/ple_state.py:74:11` | 817.6 | `fused_computation.233` (`slice`, `bitcast`) | Slices `bf16[2074,1088,1,2,256]` -> `bf16[2074,448,2,256]` (`2,168 GB/s`) |
| `gather_fusion.64` / `.65` | custom fusion | `qwen4_exp/kernels/ple_state.py:74:11` | 326.4 / 229.0 | `fused_computation.64/.65` (`custom-call`, `slice`, `reshape`, `transpose`, `gather`, `transpose`, `reshape`) | Gathers 256 slots (`957 GB/s`) |
| `fusion` | convolution fusion | `vllm/model_executor/layers/utils.py:91:0` | 184.0 | `fused_computation.2` (separate LM-head export module) | LM head `bf16[16,2048] x [124160,2048]` (`2,594 GB/s`) |
| `while.60` | while | `qwen4_exp/kernels/ple_state.py:186` | 133.0 (self) | `null` (`[]`) | `326.3 us/step` inclusive on `TPU:0` |
| `RPAd-p_1088-bq_1_1-bkv_17408_17408.13` (x10) | custom-call | `ragged_paged_attention/v3/kernel.py:1916` | 108.6 | `null` (`[]`) | Out: `(bf16[1,16,4,2,256]{4,3,2,1,0:T(2,128)(2,1)}, bf16[2074,1088,1,2,256]{4,3,2,1,0:T(2,128)(2,1)})` |
| `routing_gmm-...-m128-...71.rows_hbm` (x40) | custom-call | `qwen4_exp/adapter/moe.py:208` | 26.4 | `null` (`[]`) | In: `bf16[16,8,2,128]`, `f8e4m3fn[128,2048,1024]`, `f8e4m3fn[128,512,2048]`; Out: `bf16[128,8,2,128]` |
| `fused_conv1d_gdn_batched_b4_c1.51` (x30) | custom-call | `kernels/gdn/v3/wrapper.py:780` | 19.8 | `null` (`[]`) | Out: `(bf16[16,16,128], bf16[2074,1088,1,2,256])` |
| `qsa_gather_prior_raw.19` (x10) | custom-call | `qwen4_exp/kernels/qsa.py:197` | 20.4 | `null` (`[]`) | In: `bf16[2256512,1,2,256]`; Out: `bf16[256,8,128]` |

### `decode_c256` Hot Ops & Custom Calls
| Trace Name | HLO Op / Category | Source (`file:line`) | Per-Call (us) | Fusion (`fused_with`) | Key Shapes / Notes |
|---|---|---|---:|---|---|
| `RPAd-p_1088-bq_1_1-bkv_17408_17408.14` (x10) | custom-call | `ragged_paged_attention/v3/kernel.py:1916` | **1,697.9** | `null` (`[]`) | `16.98 ms/step` (`35.93%`); Out: `(bf16[1,256,4,2,256], bf16[2074,1088,1,2,256])` |
| `while.230` | while | `qwen4_exp/kernels/ple_state.py:186` | 2,171.9 (self) | `null` (`[]`) | **`4,953.7 us/step` inclusive on `TPU:0`** (`10.48%` of TPU:0); 256 per-seq iterations |
| `slice_bitcast_fusion.30` / `.31` | loop fusion | `qwen4_exp/kernels/ple_state.py:74:11` | 1,061.5 / 746.9 | `fused_computation.692/.693` (`slice`, `bitcast`) | Full `2.31 GB` pool slice (`2,385` / `2,373 GB/s`) |
| `pad_maximum_fusion.10` | loop fusion | `empty in trace` | 897.1 | `fused_computation.694` (`constant`, `pad`, `pad`, `maximum`) | `bf16[256,448+640->1088,1,2,256]` (`592 GB/s`) |
| `constant_dynamic-update-slice_fusion.4` | loop fusion | `qwen4_exp/kernels/ple_state.py:184` | 1.7 (x256/step) | `fused_computation.305.clone.1` (`constant`, `dynamic-update-slice`) | Inside `while.230` body (`1,243 GB/s`) |
| `gather_fusion.44` / `.45` | custom fusion | `qwen4_exp/kernels/ple_state.py:74:11` | 349.8 / 231.4 | `fused_computation.54/.55` (`custom-call`, `slice`, `reshape`, `transpose`, `gather`, `transpose`, `reshape`) | `893` / `945 GB/s` |
| `fused_conv1d_gdn_batched_b8_c1.47` (x30) | custom-call | `kernels/gdn/v3/wrapper.py:780` | 184.6 | `null` (`[]`) | `5.54 ms/step` (`11.73%`); `2.96 MB` VREG spills; Out: `(bf16[256,16,128], bf16[2074,1088,1,2,256])` |
| `routing_gmm-...-m2048-...79.rows_hbm` (x40) | custom-call | `qwen4_exp/adapter/moe.py:208` | 104.9 | `null` (`[]`) | `4.24 ms/step` (`8.98%`); W8A8 FP8, `0` spills; In: `bf16[256,8,2,128]`, `f8e4m3fn[128,2048,1024]`, `f8e4m3fn[128,512,2048]` |
| `qsa_gather_prior_raw.10` (x10) | custom-call | `qwen4_exp/kernels/qsa.py:197` | 186.8 | `null` (`[]`) | `1.87 ms/step` (`3.95%`); In: `bf16[2256512,1,2,256]`; Out: `bf16[256,8,128]` |
| `gather_offload_async_done.9` (x10) | async-done | `qwen4_exp/layers/ple.py:199:0` | 156.5 | `null` (`[]`) | SparseCore gather `bf16[4504320,128]` -> `bf16[4096,128]` (`1.49 ms/step` total) |
| `all-gather.2.cloned.1.call-done` | async-done | `compilation/helper_cache.py` | 172.6 | `null` (`[]`) | Largest single collective wait |

### `prefill_32k` Hot Ops & Custom Calls
| Trace Name | HLO Op / Category | Source (`file:line`) | Per-Call (us) | Fusion (`fused_with`) | Key Shapes / Notes |
|---|---|---|---:|---|---|
| `qsa_prefill_fused.176` (x20) | custom-call | `qwen4_exp/kernels/qsa.py:1420` | **19,399.0** | `null` (`[]`) | **`386.17 ms/core-step` (`61.42%`; `71.95%` in chunk 4)**; In: `bf16[2256512,1,2,256]`, `bf16[244,128,128]`, `bf16[64,4,128,128/256]`; Out: `bf16[64,4,128,256]` |
| `gather_offload_async_done.10` (x10+) | async-done | `qwen4_exp/layers/ple.py:199:0` | **4,951.0** | `null` (`[]`) | **`48.42 ms/core-step` (`7.70%`)**; SparseCore gather `bf16[4504320,128]` -> `bf16[131072,128]` |
| `RPAm-p_1088-bq_256_128-bkv_2176_1088.10` (x10) | custom-call | `ragged_paged_attention/v3/kernel.py:1916` | 2,672.2 | `null` (`[]`) | `26.66 ms/core-step` (`4.24%`); Out: `(bf16[1,8192,4,2,256], bf16[2074,1088,1,2,256])` |
| `bitcast_reduce_fusion.10` | convolution fusion | `qwen4_exp/common/hyperconnection.py:94` | 721.8 | `fused_computation.962` (60-op HC mixing + exp/div/reduce) | Part of `61.98 ms/core-step` (`9.86%`) `hyperconnection.py` total |
| `multiply_convert_fusion.75` / `convert_reduce_fusion.90` | loop fusion | `qwen4_exp/common/hyperconnection.py:98,232` | 255.0 / 246.8 | `fused_computation.1601` / `.1608` (`broadcast`, `multiply`, `add`, `convert`, `reduce`) | `f32[4096,8192]` / `f32[4096,2048]` upcast round-trips across 80 HC blocks |
| `fused_conv1d_gdn_per_seq_b1_c128.30` (x30) | custom-call | `kernels/gdn/v3/wrapper.py:780` | 496.2 | `null` (`[]`) | `14.87 ms/core-step` (`2.36%`); `11.12 MB` VREG spills |
| `routing_gmm-...-m65536-...41.rows_hbm` (x40) | custom-call | `qwen4_exp/adapter/moe.py:208` | 369.1 | `null` (`[]`) | `13.89 ms/core-step` (`2.21%`); pre-quant `f8e4m3fn[8192,5,4,128]` x `f8e4m3fn` weights; `~594 TFLOP/s` |
| `output_reduce-t_8192_k_8-h_2048.40` (x40) | custom-call | `qwen4_exp/adapter/moe.py:208` | 86.7 | `null` (`[]`) | `3.44 ms/core-step` (`0.55%`) |
| `qsa_decode_fused.23` (x10) | custom-call | `qwen4_exp/kernels/qsa.py:2017` | 208.4 | `null` (`[]`) | `2.08 ms/core-step` (`0.33%`) |
| `qsa_write_index_pool_prefill.10` (x10) | custom-call | `qwen4_exp/kernels/qsa.py:521` | 113.4 | `null` (`[]`) | `1.13 ms/core-step` (`0.18%`) |
| `input_pack_b4096_d2048_t512_qfloat8_e4m3fn_bs512.40` (x40) | custom-call | `qwen4_exp/adapter/moe.py:208` | 13.4 | `null` (`[]`) | Pre-quantizes `bf16[4096,2048]` -> `f8e4m3fn[4096,5,4,128]` |

---

## 7. Ranked Optimization Levers by Phase

### `decode_c256` (Primary Throughput / TPOT Regime)
| Rank | Kind | Share (%) | Roofline % | Target / Op | Next Step |
|---:|---|---:|---:|---|---|
| 1 | `kernel-block` | **35.93%** | N/A (opaque) | `RPAd-p_1088-bq_1_1-bkv_17408_17408` (`16.98 ms/step`) | Reduce `bkv` tile from `17,408` (16 pages) to `1,088–4,352` to eliminate `5.68 MB` VREG spills (2,400 spill / 2,408 fill bundles); evaluate FP8 KV cache. |
| 2 | `other` | **19.23%** | N/A | `ple_state.py` (`while.230` 4.95 ms + full-pool slice 1.81 ms + gather 0.58 ms) + `ple.py:199` SC gather (`1.49 ms`) | Replace 256-iteration `while.230` scatter loop with a batched Pallas/SC scatter and remove full 2.31 GB pool pre-slices (+ `0.90 ms` `pad_maximum_fusion.10`). |
| 3 | `kernel-block` | **11.97%** | N/A (opaque) | `fused_conv1d_gdn_batched_b8_c1` (`5.65 ms/step`) | Retune GDN batched tile/VREG footprint to eliminate `2.96 MB` VREG spills (>53% of bundles). |
| 4 | `kernel-block` | **8.98%** | **~100%** (HBM) | `routing_gmm-...-m2048` (`4.24 ms/step`) | Already HBM-roofline saturated (`~3,552 GiB/s`, `0` spills); no FP8 kernel work needed. |
| 5 | `other` | **5.21%** | N/A | `hyperconnection.py` (`2.46 ms/step`) | Fuse HC stream mixing in `bf16` to eliminate `f32` HBM round-trips. |
| 6 | `kernel-block` | **4.28%** | N/A (opaque) | `qsa_gather_prior_raw` + `qsa_write_index_pool_prefill` (`2.02 ms/step`) | Vectorize/pipeline multi-sequence DMA gathers (currently 67% scalar opcodes). |
| 7 | `recompilation-padding` | **1.91%** | `16.1%` (HBM) | `pad_maximum_fusion.10` (`0.90 ms/step`) | Remove alongside `ple_state.py` 448/640 split rewrite. |
| 8 | `exposed-collective` | **1.54%** | N/A | TP/EP/SP collectives (`0.73 ms/step`, `96.4%` overlap) | Already well hidden on 1-chip TP=2/EP=2. |

### `prefill_32k` (Long-Context TTFT / Needle Regime)
| Rank | Kind | Share (%) | Roofline % | Target / Op | Next Step |
|---:|---|---:|---:|---|---|
| 1 | `kernel-block` | **61.42%** (71.95% at 32K) | `12.1%` (HBM ctr) | `qsa_prefill_fused` (`386.17 ms/step` mean; `669.35 ms` at 32K) | Double-buffer/pipeline virtual sub-page DMAs in `qsa.py:1420`, widen KV tile to slash VPU/XLU cross-lane masking (`57.3%` static opcodes vs `8.3%` MXU), and fuse 2x 4-head launches into 1x 8-head launch. |
| 2 | `other` | **9.86%** | N/A | `hyperconnection.py` (`61.98 ms/step`) | Eliminate `f32[4096,8192]` materializations and `as_strided` layout copies across 80 HC blocks. |
| 3 | `other` | **8.74%** | N/A | `ple.py:199` `gather_offload_async_done` (`54.97 ms/step` total PLE) | Start PLE SparseCore gather earlier to overlap across preceding layers, or deduplicate/compress the 131K-row gather. |
| 4 | `kernel-block` | **4.24%** | N/A (opaque) | `RPAm-p_1088-bq_256_128-bkv_2176_1088` (`26.66 ms/step`) | Secondary to QSA; retune tiles to remove `8.16 MB` VREG spills. |
| 5 | `kernel-block` | **2.42%** | N/A (opaque) | `fused_conv1d_gdn_per_seq_b1_c128` (`15.19 ms/step`) | Reduce `11.12 MB` VREG spills after QSA/HC/PLE. |
| 6 | `kernel-block` | **2.21%** | `28.9%` (FP8 peak) | `routing_gmm-...-m65536` (`13.89 ms/step`) | Already negligible (`2.21%`) in `prefill_32k`. |
| 7 | `exposed-collective` | **1.34%** | N/A | TP/EP/SP collectives (`8.42 ms/step`, `90.5%` overlap) | Negligible on 1-chip TP=2/EP=2. |

### `decode_c16` (Low-Concurrency Decode Regime)
| Rank | Kind | Share (%) | Roofline % | Target / Op | Next Step |
|---:|---|---:|---:|---|---|
| 1 | `other` | **25.95%** | `64.7%` (HBM) | `ple_state.py` (`2.90 ms/step`) | Gather only active sequence pages directly without copying all 2,074 pages (`2.31 GB`) every step. |
| 2 | `scheduler-batching` | **14.17%** | `70.4%` (HBM) | Dense GEMMs `convolution fusion` (`1.58 ms/step`) | Increase decode concurrency or FP8-quantize remaining dense BF16 projections. |
| 3 | `kernel-block` | **9.72%** | N/A (opaque) | `RPAd-p_1088-bq_1_1-bkv_17408_17408` (`1.09 ms/step`) | Reduce `bkv=17,408` tile size to eliminate `5.68 MB` VREG spills. |
| 4 | `kernel-block` | **9.52%** | N/A (opaque) | `routing_gmm-...-m128` (`1.06 ms/step`) | Already HBM-efficient with `0` VREG spills; target `5.86%` surrounding MoE glue if optimizing low-batch latency. |
| 5 | `recompilation-padding` | **8.10%** | `16.1%` (HBM) | `pad_maximum_fusion` (`0.90 ms/step`) | Bucket or remove fixed `256`-slot `448+640->1088` reassembly. |
| 6 | `kernel-block` | **6.36%** | N/A (opaque) | `fused_conv1d_gdn_batched_b4_c1` (`0.71 ms/step`) | Optimize GDN VREG footprint and skip unused per-seq kernel dispatch. |
| 7 | `exposed-collective` | **5.41%** | N/A | TP/EP/SP collectives (`0.60 ms/step`, `90.2%` overlap) | Overlap remaining small collectives with adjacent elementwise ops. |

---

## 8. Saved Raw Tool Artifacts

All raw XProf JSON/text outputs are saved under `~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/{decode_c16,decode_c256,prefill_32k}/`, including `get_overview*.json`, `get_kpi_metrics*.json`, `get_roofline_model.json`, `get_hlo_op_profile_category.json`, `get_top_hlo_ops_100.json`, `get_hlo_stats_all.json`, `get_hlo_stats_nested.json`, `get_hlo_stats_custom_call.json`, `get_kernel_stats*.json`, `get_kernel_utilization_rank0.json`, `get_utilization_viewer_d0.json`, `get_memory_profile_rank0.json`, `analyze_async_overlap_rank0.json`, `events_db_info_rank{0,1}.json`, `q_modules_ref.json`, `q_all_cc_ref.json`, `q_prefill_per_step_ref.json`, `graph_short_txt_ref.json`, `decode_c16/llo/*`, and `profiling_result.json`.
