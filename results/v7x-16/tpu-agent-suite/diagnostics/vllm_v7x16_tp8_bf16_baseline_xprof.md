# TPU XProf Diagnostics Report: `Qwen/Qwen4-35B-A3B` Baseline (`tp8-bf16-baseline-cold`) on Cloud TPU v7x (`2x2x1`)

**Profiler version:** `xprof 2.24.4` (`<XPROF_VENV>/bin/python -m xprof.cli.xprof_cli`)  
**Run ID:** `<RUN_ID>` *(Note: request `run_id` `<RUN_ID>` had no run directory, and requested `report_path` escaped the run's artifacts root and was rejected; all artifacts and this report are stored under `~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/`.)*  
**Workload:** `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, 40 layers = 30 GDN + 10 QSA, 256 routed experts top-8, 4-stream Hyper-Connections, Layer-2 PLE N-gram table), BF16 weights, BF16 KV cache, `TP=8`, `EP=0` (`ep=1`), no prefix caching, no Pallas QSA/PLE patches, on a single 4-chip Cloud TPU v7x host (`2x2x1` = 4 chips / 8 TensorCores).

---

## 1. Executive Summary (Measured vs. Inferred)

### Measured Headline Findings
1. **Steady-state step times (measured from `XLA Modules` on `rank0` `TPU:0` via Events DB, excluding Step-1 profiler-start `barrier-cores` skew):**
   - **`decode_c16`** (executed **16 reqs, 16 toks/step**, avg `kv_len=535`): **7.34 ms/step** wall (`7.18 ms` main 40-layer module + `0.13 ms` LM-head/sampler/metadata; `7.22 ms/step` active HLO self-time). Inter-step host gap is **~0.03 ms (<0.5% of step)** — not host-bound in steady state.
   - **`decode_c256`** (sent `c=256`, but executed **64 reqs, 64 toks/step**, avg `kv_len=516` — batch capped at 64 seqs): **14.23 ms/step** wall (`13.83 ms` main module + `0.37 ms` LM-head/sampler/metadata; `14.07 ms/step` active HLO self-time). Inter-step host gap is **~0.03 ms (<0.25% of step)** — not host-bound in steady state.
   - **`prefill_32k`** (chunked prefill **8,192 toks/step**, `2–3` reqs, `kv_len` avg `16,384–28,672`, max `32,870`): **1,701 ms** (Step 1 ex-barrier) to **2,138 ms** (Step 2) per 8,192-token chunk (Step 3 truncated at `467 ms` by `Trace Buffers Dropped` after `1.10M` XLA ops/core). Inter-step host gap is **~0.03 ms**.
2. **Dominant measured device bottlenecks by phase (% of active device self-time on Chip 0):**
   - **`prefill_32k`:** **Stock XLA QSA sparse prefill (`qsa.py`) consumes 90.68%** (`~1,740–1,890 ms/step`) across the 10 QSA layers via 128-iteration `while.639` loops emitting **53,885 fully exposed SparseCore `gather_offload_async_done` stalls (61.65% of TensorCore active time, `2,227 ms` exposed)**, `10×` XLA `sort` `top_k` over `f32[64,4096]` (7.38%), and 54k K/V split `kLoop` fusions (14.1%). The entire remaining 40-layer model (HC + all-reduce + MoE + PLE + GDN) totals only **9.32% (~180 ms/step)**.
   - **`decode_c256` (64 live seqs):** **Stock QSA decode (`RPAd-p_272-bq_1_1-bkv_16592_16592`) is #1 at 30.69% (`4.32 ms/step`, 32.76% full QSA block)** — scaling **3.9×** linearly from `c16` (`110.8 us/call` → `431.9 us/call`), ~48× above the `0.09 ms` SoL floor. **MoE FFN (`TP=8, EP=0`) is #2 at 19.25% (`2.71 ms/step`; `routing_gmm` = `2.10 ms/step`)**, suffering **2× HBM/compute zero-padding** because `F_expert/TP = 512/8 = 64` is padded to `128` (`bf16[256,2048,256]` + `bf16[256,128,2048]`, wasting `7.50 GiB` HBM/core). **TP=8 collectives are #3 at 10.48% (`1.47 ms/step`)**. **Layer-2 PLE state read/write (`ple_state.py`) explodes 3.3× to 9.79% (`1.38 ms/step`; 11.13% full PLE block)** via a sequential **64-iteration XLA `while.607` loop (`1.248 ms/step` inclusive)** doing per-sequence `dynamic-slice` / `dynamic-update-slice` on `[12312, 272, 1, 2, 256]`. **4-Stream HC is 9.69% (`1.36 ms/step`)**, **GDN is 6.58% (`0.93 ms/step`)**.
   - **`decode_c16` (16 live seqs):** **MoE FFN is #1 at 21.68% (`1.57 ms/step`)**, **QSA is #2 at 18.05% (`1.30 ms/step`, `RPAd` = `1.11 ms/step`)**, **4-Stream HC is #3 at 17.42% (`1.26 ms/step`)**, **TP=8 collectives are #4 at 13.18% (`0.95 ms/step`)**, **Layer-2 PLE is #5 at 7.00% (`0.51 ms/step`, `ple_state.py` = `0.42 ms/step`)**, **GDN is #6 at 6.00% (`0.43 ms/step`)**.
3. **HBM pressure (measured via `get_memory_profile` and `get_peak_allocations`):** Peak HBM is **87.60–87.66 GiB / 94.74 GiB (92.5% utilized, 7.1 GiB free)** across all three traces: `63.87 GiB` in 20 unified `[12312, 272, 1, 2, 256]` KV/state pools (`3,270.38 MiB` each), `15.00 GiB` in 2× zero-padded BF16 MoE weights (`7.50 GiB` pure padding), `4.77 GiB` in BF16 PLE N-gram table shard, and `0.63 GiB` in replicated 4-stream HC weights.
4. **Deterministic SoL gap (`sol_analyzer --e2e_gaps`):** Predicted steady-state throughput for `TP8xDP1·EP1` (`isl=512, osl=192, c=64`) is **1,175.3 tok/s** = **8.2% of current-config SoL (14,259 tok/s)** and **4.7% of target SoL (25,100 tok/s, `TP2xDP4·EP8`)**.

### Inferred Optimization Guidance (for `v7x-16` & `pallas-qsa_pallas` Comparison)
- **What `pallas-qsa_pallas` (Pallas QSA + Pallas PLE state) directly targets:**
  - In **`prefill_32k`**: **90.68%** of step time (`~1,740–1,890 ms/step`) — replacing `qsa.py` `while.639` + 54k SparseCore gathers + XLA `sort` can yield a **~5–10× prefill speedup** (bringing 8K chunk time from ~1.9–2.1s down toward ~200 ms before HC/MoE/TP changes).
  - In **`decode_c256` (64 seqs)**: **40.5%** of step time combined (**30.7% `RPAd` = `4.32 ms/step`** + **9.8% `ple_state.py` `while.607` = `1.38 ms/step`** = **`5.70 ms/step`** out of `14.07 ms/step`).
  - In **`decode_c16` (16 seqs)**: **21.1%** of step time combined (**15.3% `RPAd` = `1.11 ms/step`** + **5.8% `ple_state.py` = `0.42 ms/step`** = **`1.53 ms/step`** out of `7.22 ms/step`).
- **What remains immediately after `pallas-qsa_pallas` (next wave for `v7x-16`):**
  1. **Switch from `TP=8, EP=0` to `EP=8` (e.g., `TP2xDP4·EP8` or `TP4xDP2·EP8` on v7x-8 / `TP2xDP8·EP16` on v7x-16) + FP8 experts & KV cache:** eliminates the **2× `64→128` MoE weight zero-padding** (`-7.5 GiB` HBM/core, `2×` less weight traffic), eliminates **4× QSA KV head replication** (`H_kv=2` at `TP<=2`), shrinks 81 TP all-reduces (**10.5–13.2% decode**, **~18% non-QSA prefill**), and frees HBM to raise `max_num_seqs` beyond 64.
  2. **Enable `--enable-hc-sp` (sequence-parallel 4-stream Hyper-Connections):** cuts HC compute/bandwidth (currently **17.4% `c16`**, **9.7% `c256`**, **~28% non-QSA prefill**).
  3. **Tune GDN decode kernel (`fused_conv1d_gdn_batched_b4_c1`):** currently **5.7% (`0.81 ms/step`)** in `decode_c256`, #3 modeled SoL gap (`0.56 ms/step`).

---

## 2. Trace Coverage, Load Balance & Hygiene

All three traces were captured on a single 4-chip Cloud TPU v7x host (`gke-tpu-node`, 8 TensorCores). Even ranks (`rank0`, `rank2`, `rank4`, `rank6`) each record one dual-core TPU chip (`/device:TPU:0`, `/device:TPU:1`, and SparseCores); odd ranks (`rank1`, `rank3`, `rank5`, `rank7`) record `/host:CPU` only.

| Trace | Files | Devices with XLA Ops | XLA Op Occurrences per Core (excl. `VF_CHIP_*`/`*COUNTER*`) | Active `XLA Ops` Span per Core | Multi-Chip Balance & Trace Caveats |
|---|---|---|---:|---:|---|
| **`decode_c16`** | 8 (`rank0..7`) | 8/8 TensorCores (across `rank0,2,4,6`) | `36,942 – 36,975` per core | `36.91 – 36.94 ms` | **Balanced (<0.1% variance).** Step-1 `barrier-cores` profiler-start skew: `rank0` 210.4 ms, `rank2` 107.3 ms, `rank4` 103.3 ms, `rank6` 0.03 ms. Steady-state steps 2–5 show `<0.03 ms` gaps and identical timing. |
| **`decode_c256`** | 8 (`rank0..7`) | 8/8 TensorCores (across `rank0,2,4,6`) | `45,057 – 45,090` per core | `73.88 – 73.92 ms` | **Balanced (<0.1% variance).** Step-1 `barrier-cores` skew: `rank0` 50.2 ms vs `rank2/4/6` `<0.6 ms`. Host `ModelForward` proves **64 reqs / 64 toks** ran per step despite `c=256` load. |
| **`prefill_32k`** | **9** (`rank0..7` + **unprefixed `gke-tpu-node`**) | 8/8 TensorCores (plus 2 duplicate cores in unprefixed file) | `1,102,805 – 1,102,981` per core | `24,151.6 – 24,173.9 ms` (incl. nested) | **Duplicate trace file warning:** `gke-tpu-node.xplane.pb` shares thread IDs (`main/1238`, `4793`, `4485`) with `rank6`, causing combined-dir `get_kpi_metrics` to report `device_core_count: "10"`. Single-chip `rank0` is used for clean per-step & HLO analysis. **Buffer overflow:** `Trace Buffers Dropped` (`6,234 ms`) after 2.2 prefill steps due to 1.1M XLA ops/core from stock QSA loop. |

---

## 3. Requested KPI Fields (Exact Verbatim Tool Values)

| Requested Field | `decode_c16` (Combined 8-rank / `rank0` 2c) | `decode_c256` (Combined 8-rank / `rank0` 2c) | `prefill_32k` (`rank0` 2c clean / Combined 9-file*) | Source Tool | Caveat / Provenance |
|---|---|---|---|---|---|
| `duty_cycle_percent` | **`24.9%`** / `14.2%` | **`82.8%`** / `57.5%` | **`98.8%`** / `99.5%`* | `get_kpi_metrics` | Decode `dir`/`r0` duty cycle is depressed by Step-1 profiler-start `barrier-cores` wait (`210 ms` / `50 ms`); steady-state decode duty cycle is **>99%**. |
| `mxu_utilization_percent` | **`null`** (`unavailable`) | **`null`** (`unavailable`) | **`null`** (`unavailable`) | `get_kpi_metrics` | Hardware counters not reduced in overview (`opaque_custom_call`). Trace-wide `get_kernel_utilization` counter aggregate on `TPU:0` reads `0.21%` (`c16`, incl. 210ms barrier), `1.5%` (`c256`), `1.1%` (`prefill_32k`). |
| `roofline_utilization` | **`1.86%`** / `0.95%` | **`3.24%`** / `2.61%` | **`504.74%`** / `436.40%`* | `get_kpi_metrics` | **Opaque custom-call lower bound** in decode (`custom_call_share_pct` = `38.3%` active in `c16`, `54.4%` active in `c256`). In `prefill_32k`, `504.74%` (`17,328 GiB/s` vs `3,433 GiB/s` HBM peak) is an **XLA static-byte-model overcount** from 54k SparseCore `gather_offload_async_done` calls inside `while.639`. |
| `peak_hbm_gib` | **`87.6`** GiB | **`87.64`** GiB | **`87.66`** GiB | `get_kpi_metrics` / `get_memory_profile` | Out of `94.74 GiB` capacity (**92.5% utilized**, `7.08–7.14 GiB` free). |
| `tc_idle_ms_average` | **`"0.00"`** ms | **`"0.00"`** ms | **`"0.00"`** ms | `get_overview` | Serving traces emit no training step markers (`get_step_trace` returns `NO_DATA`). Measured steady-state inter-step host gap from Events DB is **~0.03 ms/step**. |
| `sc_idle_ms_average` | **`null`** | **`null`** | **`null`** | `none` | No XProf tool reports `sc_idle_ms_average`. Measured SparseCore `Sparse Core Ops` busy time on `rank0` is `0.57 ms` (`c16`), `0.60 ms` (`c256`), and **`2,212.9 ms` (`prefill_32k`, 107,801 ops)**. |
| `tc_infeed_ms_average` | **`"0.00"`** ms | **`"0.00"`** ms | **`"0.00"`** ms | `get_overview` | No step markers; vLLM uses H2D memcpy (`TpuMallocAndMemcpyHtoD` = `52–55 us`/call), not TPU infeed queues. |

*\*`prefill_32k` combined directory includes duplicate unprefixed `gke-tpu-node.xplane.pb` (10 reported cores); clean `rank0` values are primary.*

### What the Cost Model Cannot See (Opaque Custom Calls & LLO Availability)
- **TPU v7x Hardware Roofline Constants (from `get_roofline_model` `device_info`):** `peak_flop_rate = 1,028,750 GFLOP/s`, `peak_hbm_bw_gibs = 3,433.0 GiB/s` (`3,686.16 GB/s`), `hbm_ridge_point = 279.085 FLOP/byte`, `peak_vmem_read_bw_gibs = 27,180.0 GiB/s`, `peak_vmem_write_bw_gibs = 19,932.0 GiB/s`.
- **Opaque custom calls (`flops_provenance = "opaque_custom_call"`, `derived_flops_fraction = 0.0`):** `RPAd`, `RPAm`, `routing_gmm`, `fused_conv1d_gdn_*`, `output_reduce`, `_softmax_topk_op`, and `input_pack` carry 0 FLOPs and 0 bytes in XLA's static roofline model. In `decode_c16` they account for **38.25% of active device time**; in `decode_c256` they account for **54.36% of active device time**; in `prefill_32k` they account for **2.10% of active device time** (dwarfed by stock XLA `qsa.py`).
- **LLO debug info (`get_llo_analysis`):**
  - **`decode_c256` and `prefill_32k`:** `status: "UNAVAILABLE"`, `reason: "LLO_DATA_ABSENT"` (required flag: `--xla_xprof_register_llo_debug_info=true`). All Pallas custom calls read as opaque timing blocks.
  - **`decode_c16`:** `get_llo_analysis` returned `success: True` (`52` modules, `185,641` instructions), **only** for auxiliary/warmup/post-model modules (`tt_jit_export_..._as_strided`, `tt_jit_any`, `tt_jit_max`, `tt_jit_uniform_`), **not** for the main 40-layer model module (`RPAd`, `routing_gmm`, `fused_conv1d_gdn` are absent from `get_llo_static_analysis --mode=list_ops`).

---

## 4. Cross-Phase Architectural Block Attribution (100% of Active Device Self-Time)

Measured by summing `total_self_time_us` across 100% of top-level TensorCore HLO ops on Chip 0 (`rank0`, 2 cores) from `get_hlo_stats --limit=0`:
- `decode_c16`: `72.206 ms` total across 5 steps × 2 cores → **`7.22 ms/step`** active (`7.34 ms/step` wall).
- `decode_c256`: `140.721 ms` total across 5 steps × 2 cores → **`14.07 ms/step`** active (`14.23 ms/step` wall).
- `prefill_32k`: `9,544.638 ms` total across ~2.2 captured 8,192-token steps × 2 cores (Step 1 `1,701 ms`, Step 2 `2,138 ms`, Step 3 partial `467 ms` before buffer drop → normalized per 8K step ≈ `total / 4.46` = **`~2,140 ms`** for full late-context 32K chunk).

| Architectural Block | `decode_c16` (16 seqs) ms/step (% active) | `decode_c256` (64 seqs) ms/step (% active) | `prefill_32k` (8K tok chunk) 2c-sum ms (% active) | Non-QSA Share in `prefill_32k` | Key Measured Driver |
|---|---:|---:|---:|---:|---|
| **QSA Attention + Indexer (10L)** | 1.303 ms (18.05%) | **4.611 ms (32.76%)** | **8,655.38 ms (90.68%)** | *(excluded)* | Decode: `RPAd-p_272-bq_1_1-bkv_16592_16592` (`111 us` → `432 us/call`). Prefill: `qsa.py` `while.639` + 54k exposed SparseCore gathers (`61.65%`) + XLA `sort` (`7.38%`) + K/V split fusions (`14.1%`). |
| **MoE FFN (40L routed+shared+router)** | **1.565 ms (21.68%)** | **2.709 ms (19.25%)** | 150.34 ms (1.58%) | **16.9%** | `routing_gmm` (`g256`, 2× `64→128` padded weights: `15.0 GiB/core`), `output_reduce`, `_softmax_topk_op`, `input_pack`. |
| **4-Stream Hyper-Connections (81×)** | 1.258 ms (17.42%) | 1.364 ms (9.69%) | 240.31 ms (2.52%) | **27.0%** | Replicated `[T, 8192]` without `--enable-hc-sp`; `648 MiB/core` weights; HBM-bound `convolution fusion` + `loop fusion` + `data formatting`. |
| **TP=8 Collectives (81 AR + 1 AG)** | 0.951 ms (13.18%) | 1.475 ms (10.48%) | 151.75 ms (1.59%) | **17.1%** | 81 synchronous `all-reduce`s (median `11.2 us` c16, `16.2 us` c256, `411.7 us` prefill) + LM-head `all-gather` (`38.1 us` c16, `135.4 us` c256). |
| **Layer-2 PLE (table + state + conv)** | 0.505 ms (7.00%) | **1.566 ms (11.13%)** | 103.23 ms (1.08%) | **11.6%** | Decode: `ple_state.py` **`while.607` sequential loop** (`0.42 ms` c16 → **`1.38 ms` c256**, 64 iters/step!). Prefill: `layers/ple.py` N-gram table SparseCore gather (`87.9 ms`). |
| **GDN Linear Attention (30L)** | 0.433 ms (6.00%) | 0.926 ms (6.58%) | 40.90 ms (0.43%) | **4.6%** | Decode: `fused_conv1d_gdn_batched_b4_c1` (`8.0 us` c16 → `26.9 us` c256 × 30L). Prefill: `fused_conv1d_gdn_per_seq_b1_c64` (`269.4 us` × 30L = `8.08 ms/step`). |
| **Linear projections, norms, LM head, misc** | 1.205 ms (16.69%) | 1.422 ms (10.11%) | 202.73 ms (2.12%) | **22.8%** | `unquantized.py` (`0.22–0.25 ms` dec), `utils.py` (`0.35–0.28 ms` dec), `layernorm.py` (`0.12 ms` dec), `iota_reduce_fusion` argmax (`64 us` c256), unnamed fusions. |
| **Total Active Device Time** | **7.221 ms (100%)** | **14.072 ms (100%)** | **9,544.64 ms (100%)** | **100% (`889.3 ms` 2c)** | Reconciles to `<1%` with `XLA Modules` wall-clock step time. |

---

## 5. Deep-Dive on the Six Target Subsystems

### 5.1 Stock QSA Attention (Biggest Overall Bottleneck — Prefill & High-Batch Decode)
- **Prefill (`prefill_32k`, 90.68% of step):** When sequence length exceeds the dense threshold (`S > 2051`), `qsa.py:91` branches into `conditional.150..159` → `while.639`, looping sequentially over `128` chunks of `64` query tokens per QSA layer (`10` layers). Inside each iteration:
  1. `top_k.135` (`qsa.py:258`) runs an XLA `sort` on `f32[64, 4096]` (`108.9 us/call`, **7.38%** of active time).
  2. `gather_offload_async_done` (`qsa.py:471`, `s32[16408]` page-table gather, `80.8 us/call` × `~5,600` calls/layer on late chunks) and `qsa.py:477` (`bf16[8, 2051, 1, 2, 256]` sparse KV gather, `19.5 us/call`) stall the TensorCore synchronously on SparseCore (**53,885/54,357 calls 100% exposed**, **61.65%** of TensorCore active time, `2,213 ms` SparseCore TEC 0 busy time).
  3. `fusion.6066`..`5967` (`34.4 us/call` × `~5,600` calls/layer, **14.1%** of active time) splits the gathered `bf16[8, 2051, 1, 2, 256]` into separate K and V tensors via dual `slice` ops.
  - Meanwhile, dense `RPAm-p_272-bq_1024_512-bkv_2176_544` only takes `571–694 us/call × 10 = ~5.7 ms/step` (0.26%).
- **Decode (`decode_c16` 15.34%, `decode_c256` 30.69%):** At `isl=512, osl=192` (`kv_len ~ 516–535 < 2051`), QSA dispatches to `RPAd-p_272-bq_1_1-bkv_16592_16592` (`ragged_paged_attention/v3/kernel.py:1916`). Time scales **3.9×** linearly from 16 to 64 seqs (`110.8 us` → `431.9 us/call`, `4.32 ms/step` across 10 layers). For 64 seqs × 516 tokens × 1 local KV head × 2 × 256 × 2B = `16.9 MB/core/layer`, physical HBM SoL is ~`0.005–0.009 ms/layer` (`~0.09 ms/step` per `sol_analyzer`), putting `RPAd` at **~2.1% of HBM roofline** — severely penalized by `p_272` page size, `bkv_16592` KV block size, `bq_1_1`, and 4× KV head replication at `TP=8` (`H_kv=2`).

### 5.2 Layer-2 PLE State Read/Write (`ple_state.py`) & N-Gram Table (`ple.py`)
- **Decode catastrophe (`ple_state.py`):** Jumps **3.3×** from `0.415 ms/step` (5.75% at `c16`) to **`1.378 ms/step` (9.79% at `c256`/64 seqs)** — making `while.607` (`ple_state.py:186`) the **#1 single HLO op by self-time** in both decode traces!
  - Exact HLO inspection reveals `while.607` (`1.248 ms/step` inclusive in `decode_c256`: `550.3 us` loop overhead + `64` sequential iterations/step) executes per-sequence `constant_dynamic-slice_fusion.65` (`bf16[64,8192]` → `[9,8192]`, `1.14 us × 64`), `dynamic-slice_bitcast_fusion.2` (`bf16[64,9,8192]` → `[9,8192]`, `1.04 us × 64`), and `constant_dynamic-update-slice_fusion.22` (`bf16[1,272,1,2,256]` into the `3.27 GiB` `[12312,272,1,2,256]` pool, `0.94 us × 64`), plus `gather_fusion.23` (`ple_state.py:74`, `49–52 us/step`).
  - Replacing `while.607` + `gather_fusion.23` with a single vectorized Pallas PLE state read/write kernel directly reclaims **~1.3 ms/step at `c64`** (and would prevent PLE state from exploding to **~5.5 ms/step** if batch rises to `c256`!).
- **Prefill (`layers/ple.py`):** `ple_state.py` is negligible (`0.01%`), while the N-gram table SparseCore gather (`gather_offload_async_done.91/.92/.93`) takes `~23 ms/step` (`1.08%` of current prefill, `11.6%` of non-QSA prefill).

### 5.3 MoE FFN (`TP=8, EP=0` vs. `EP=8`) & HBM Capacity
- **Measured 2× weight zero-padding in `routing_gmm`:** Exact HLO operand shapes prove `w = bf16[256, 2048, 256]` (`256 MiB`/layer × 40 = `10.00 GiB`) and `w2 = bf16[256, 128, 2048]` (`128 MiB`/layer × 40 = `5.00 GiB`). Because `F_expert = 512` split across `TP=8` yields `64` (half an MXU lane width of 128), `routing_gmm` zero-pads `64 → 128` (`out_size=256` fused gate+up, `in_size=128` down), wasting **7.50 GiB HBM/core** (`60 GiB` across the host) and **2× expert weight bandwidth** on every decode step!
- **Decode scaling & padding:** At `c16` (`m=128` assignments across `256` experts = `0.5` tok/expert, padded to `tm=16`), 40 `routing_gmm` calls take `1.074 ms/step` (`26.9 us/call`, `14.88%`). At `c64` (`m=512` = `2.0` tok/expert, padded to `tm=16`), 40 calls take `2.104 ms/step` (`52.6 us/call`, `14.95%`). Under `EP=8` (`32` experts/rank at full `F_expert=512`), zero-padding disappears (`-7.5 GiB/core`), expert count drops 8×, and `sol_analyzer` projects `TP2xDP4·EP8` as the optimal BF16 layout (`25,100 tok/s` target SoL vs `14,259 tok/s` for `TP8·EP1`).
- **Batch cap at 64 seqs:** Peak HBM is `87.64 / 94.74 GiB` (`63.87 GiB` in 20 unified `[12312, 272, 1, 2, 256]` pools + `15.0 GiB` padded MoE + `4.77 GiB` PLE table). `decode_c256` executed only **64 reqs/step**, leaving `4×` concurrency queued.

### 5.4 4-Stream Hyper-Connections (`hyperconnection.py`)
- Measured at **`1.258 ms/step` (17.42% in `decode_c16`)**, **`1.364 ms/step` (9.69% in `decode_c256`)**, and **`240.3 ms` 2c-sum (`~54 ms/step`, 2.52% total / 27.0% non-QSA in `prefill_32k`)**.
- `get_peak_allocations` confirms `162 × 4 MiB = 648 MiB/core` of **replicated** HC weights across all 8 TP ranks (`[8192, 256]` + `[256, 8192]` × 81 boundaries), running HBM-bound `convolution fusion` (~1,250–1,835 GB/s) + `loop fusion` + `data formatting` on full `[T, 8192]` tokens. Enabling `--enable-hc-sp` shards `T` by `TP` and cuts HC compute and activation traffic proportionally.

### 5.5 GDN Linear Attention (`kernels/gdn/v3/wrapper.py`, 30 Layers)
- Well-contained relative to QSA/MoE/PLE:
  - `decode_c16`: `0.433 ms/step` (6.00%) — `fused_conv1d_gdn_batched_b4_c1` (`8.0 us × 30 = 0.241 ms`), `fused_conv1d_gdn_per_seq_b1_c16` (`2.1 us × 30 = 0.064 ms`), `data formatting` (`0.110 ms`).
  - `decode_c256`: `0.926 ms/step` (6.58%) — `fused_conv1d_gdn_batched_b4_c1` (`26.9 us × 30 = 0.806 ms`), `fused_conv1d_gdn_per_seq_b1_c64` (`1.8 us × 30 = 0.054 ms`), `data formatting` (`0.047 ms`). `sol_analyzer` ranks `gdn_recurrence` #3 modeled gap (`0.56 ms/step` headroom vs `0.30 ms` SoL).
  - `prefill_32k`: `40.9 ms` 2c-sum (`~9.2 ms/step`, 0.43%) — `fused_conv1d_gdn_per_seq_b1_c64` (`269.4 us × 30 = 8.08 ms/step`).

### 5.6 Host Gaps & Collectives
- **Host gaps are NOT a bottleneck in steady state:** Events DB `XLA Modules` timelines prove inter-module / inter-step gaps are **`0.003–0.010 ms`** (total **~0.03 ms/step**, `<0.5%` of step time) in all three phases (`decode_c16`, `decode_c256`, `prefill_32k`). The low overview duty cycle (`24.9%` in `c16`, `82.8%` in `c256`) is strictly caused by Step-1 `barrier-cores` profiler-start skew (`210.4 ms` on `rank0` in `c16`, `50.2 ms` on `rank0` in `c256`). Host `ModelForward` dispatch takes `1.0–1.5 ms` asynchronously overlapped with device execution.
- **Collectives:** 81 synchronous TP=8 `all-reduce`s (`0.913 ms/step` c16 at `11.2 us` median, `1.340 ms/step` c256 at `16.2 us` median, `~34 ms/step` prefill at `411.7 us` median on `bf16[8192,2048]`) + 1 LM-head `all-gather` (`38.1 us` c16, `135.4 us` c256).

---

## 6. Deterministic Roofline-Gap Attribution (`sol_analyzer --e2e_gaps`)

Executed against `docs/qwen4-35b-a3b-config.json` (`tpu7x=2x2x1`, `TP=8, DP=1, EP=1`, BF16/BF16/BF16, `isl=512, osl=192, c=64, chunk_budget=8192`) using `prefill_32k/rank0` and `decode_c256/rank0`:

- **Artifact:** `~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/sol_e2e_gaps.json`
- **Step Mix:** `T_mix = 1,924.49 ms` (SoL `50.29 ms`), `T_dec = 14.06 ms` (SoL `3.48 ms`), `T_avg = 54.17 ms` (SoL `4.46 ms`, analytical `f_mix = 0.021`).
- **Ceilings:** Predicted E2E = **`1,175.3 tok/s`** = **`8.2%`** of current-config SoL (`14,259.2 tok/s`) / **`4.7%`** of target SoL (`25,099.6 tok/s`).
- **Stopping Signal:** `continue_recommended: true`, `top_actionable_gap_key: "attn_core"` (`7.81%` E2E, `recommended_route: "kernel"`), `low_coverage_guard: true` (`coverage_pct: 16.45%`, `unmodeled_upper_bound_pct: 83.55%` — driven directly by unmodeled stock QSA `conditional.150..159` at `173–174 ms/layer` in prefill and `while.607 @ple_state.py:186` at `1.25 ms/step` in decode).

| Rank | Gap Key | Prefill Gap (ms) | Decode Gap (ms) | E2E Delta (ms) | E2E Delta (%) | Lever Hint | Route |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | `attn_core` | 0.000 | 4.233 | 4.233 | 7.81% | `pallas_kernel_or_k_eq_v_or_fp8kv` | `kernel` |
| 2 | `moe_gate_up` | 21.138 | 0.780 | 1.207 | 2.23% | `gmm_v2_tuning_or_ep` | `kernel` |
| 3 | `gdn_recurrence` | 0.000 | 0.562 | 0.562 | 1.04% | `pallas_kernel` | `kernel` |
| 4 | `gdn_prefill` | 7.861 | 0.000 | 0.165 | 0.30% | `pallas_kernel` | `kernel` |
| 5 | `emb` | 0.000 | 0.143 | 0.140 | 0.26% | `gemm_or_kernel` | `null` |
| 6 | `attn_prefill` | 4.571 | 0.000 | 0.096 | 0.18% | `pallas_kernel` | `kernel` |
| 7 | `shared_gate_up` | 0.393 | 0.072 | 0.078 | 0.14% | `gemm_or_kernel` | `null` |
| 8 | `shared_down` | 0.645 | 0.051 | 0.064 | 0.12% | `gemm_or_kernel` | `null` |
| 9 | `sample_argmax` | 0.008 | 0.056 | 0.055 | 0.10% | `gemm_or_kernel` | `null` |
| 10 | `gdn_in_proj` | 0.971 | 0.030 | 0.051 | 0.09% | `gemm_or_kernel` | `null` |

---

## 7. Ranked Bottleneck Levers per Trace

### 7.1 `decode_c16` (Ranked by Decode Step Share, Active Step = 7.22 ms)
| Rank | Kind | Share (%) | Source Tool | Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `sharding-overhead` | **21.7%** | `get_hlo_stats, get_kernel_stats` | MoE FFN under TP=8/EP=0 (`1.57 ms/step`): 2× `64→128` weight padding (`15.0 GiB/core`), 256 experts/rank at 0.5 tok/expert padded to `tm=16`. | Switch to `EP=8` (`TP2xDP4·EP8`) + FP8 expert weights. |
| 2 | `sharding-overhead` | **17.4%** | `get_hlo_stats` | 4-Stream Hyper-Connections replicated across TP=8 (`1.26 ms/step`, 81 boundaries, 648 MiB weights/core). | Enable `--enable-hc-sp` and fuse HC mix/combine. |
| 3 | `kernel-block` | **15.3%** | `get_hlo_stats` | `RPAd-p_272-bq_1_1-bkv_16592_16592` (`1.11 ms/step`, 10 calls × `110.8 us`, `18.1%` total QSA block); `source_file` omitted (remote container image path). | Replace with tuned Pallas QSA decode kernel (`pallas-qsa_pallas`) + `TP<=2` (removes 4× KV replication). |
| 4 | `exposed-collective` | **13.2%** | `get_hlo_stats` | 81 synchronous TP=8 `all-reduce`s (`0.91 ms/step`, median `11.2 us`) + LM-head `all-gather` (`0.04 ms/step`). | Reduce TP degree (`TP=2, DP=4, EP=8`) to cut ICI sync latency. |
| 5 | `kernel-block` | **5.8%** | `get_hlo_stats, get_kernel_stats` | Layer-2 PLE state `while.607` (`0.42 ms/step` in `ple_state.py`, `288.7 us` inclusive loop over 16 seqs; `7.0%` total PLE); `source_file` omitted (remote container path). | Replace sequential XLA `while.607` with vectorized Pallas PLE state kernel (`pallas-qsa_pallas`). |
| 6 | `kernel-block` | **4.2%** | `get_hlo_stats` | GDN custom calls `fused_conv1d_gdn_batched_b4_c1` (`0.24 ms/step`) + `per_seq` (`0.064 ms/step`); `6.0%` total GDN; `source_file` omitted (remote container path). | Remove surrounding `0.11 ms/step` data formatting copies. |

### 7.2 `decode_c256` (Ranked by Decode Step Share, Active Step = 14.07 ms, 64 Live Seqs)
| Rank | Kind | Share (%) | % Roofline | Source Tool | Summary | Next Step |
|---:|---|---:|---:|---|---|---|
| 1 | `kernel-block` | **30.7%** | ~2.1% | `get_hlo_stats, sol_analyzer_e2e_gaps` | `RPAd-p_272-bq_1_1-bkv_16592_16592` (`4.32 ms/step`, 10 calls × `431.9 us`, 3.9× jump from c16; `32.8%` full QSA block); `source_file` omitted (remote container path). | Deploy Pallas QSA decode kernel (`pallas-qsa_pallas`) + FP8 KV + `TP<=2`. |
| 2 | `sharding-overhead` | **19.2%** | — | `get_hlo_stats, get_kernel_stats` | MoE FFN under TP=8/EP=0 (`2.71 ms/step`; `routing_gmm` = `2.10 ms/step`), 2× `64→128` weight padding (`7.5 GiB/core` wasted), 256 experts/rank (`tm=16`). | Switch to `EP=8` (`TP2xDP4·EP8`) + FP8 expert weights. |
| 3 | `exposed-collective` | **10.5%** | — | `get_hlo_stats` | 81 TP=8 `all-reduce`s (`1.34 ms/step`, median `16.2 us`) + LM-head `all-gather` (`0.135 ms/step`). | Reduce TP degree (`TP=2, DP=4, EP=8`). |
| 4 | `kernel-block` | **9.8%** | — | `get_hlo_stats, get_kernel_stats` | Layer-2 PLE state `while.607` (`1.38 ms/step` in `ple_state.py`, `1.248 ms/step` inclusive 64-iter loop, 3.3× jump from c16; `11.1%` full PLE); `source_file` omitted (remote container path). | Deploy vectorized Pallas PLE state kernel (`pallas-qsa_pallas`). |
| 5 | `sharding-overhead` | **9.7%** | — | `get_hlo_stats` | 4-Stream Hyper-Connections replicated across TP=8 (`1.36 ms/step`, 81 boundaries). | Enable `--enable-hc-sp` and fuse HC mix/combine. |
| 6 | `kernel-block` | **5.7%** | ~35% | `get_hlo_stats, sol_analyzer_e2e_gaps` | GDN decode `fused_conv1d_gdn_batched_b4_c1` (`0.81 ms/step`, 30 calls × `26.9 us`; `6.6%` full GDN); `source_file` omitted (remote container path). | Tune GDN VMEM tiling/state layout (`0.56 ms/step` SoL gap). |
| 7 | `memory-capacity` | **0.0%** | — | `get_memory_profile, get_peak_allocations, query_events_db` | Peak HBM `87.64 / 94.74 GiB` (92.5% used); `c=256` capped at **64 live seqs/step** while `63.87 GiB` sits in 20 unified pools and `7.5 GiB` in MoE padding. | Eliminate MoE padding via `EP=8`, quantize weights/KV/PLE to FP8 (or CPU-pin PLE), raise `max_num_seqs`. |

### 7.3 `prefill_32k` (Ranked by Prefill Step Share, 8,192-Token Chunk = 1,701–2,138 ms)
| Rank | Kind | Share (%) | Source Tool | Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `kernel-block` | **90.7%** | `get_hlo_stats, analyze_async_overlap, get_kernel_stats` | Stock XLA QSA sparse prefill (`conditional.150..159` / `while.639` / `gather_offload_async_done`, `~1,740–1,890 ms/step`, 53,885 exposed SparseCore gathers = `61.65%`, XLA `sort` = `7.38%`, K/V slice fusions = `14.1%`); `source_file` omitted (remote container path). | Replace stock XLA `qsa.py` loop with fused Pallas QSA prefill kernel (`pallas-qsa_pallas`). |
| 2 | `sharding-overhead` | **2.5%** | `get_hlo_stats` | 4-Stream Hyper-Connections replicated across TP=8 (`~54 ms/step`, **27.0% of non-QSA prefill**). | Enable `--enable-hc-sp` to shard 8,192 tokens across TP. |
| 3 | `exposed-collective` | **1.6%** | `get_hlo_stats` | 80 TP=8 `all-reduce`s (`~34 ms/step`, median `411.7 us/call` on `bf16[8192,2048]`, **17.1% of non-QSA prefill**). | Reduce TP degree (`TP=2, DP=4, EP=8`). |
| 4 | `sharding-overhead` | **1.6%** | `get_hlo_stats, get_kernel_stats` | MoE FFN under TP=8/EP=0 (`~34 ms/step`, `routing_gmm` = `25.9 ms/step` with 2× `64→128` padding, **16.9% of non-QSA prefill**). | Switch to `EP=8` + FP8 experts. |
| 5 | `kernel-block` | **1.1%** | `get_hlo_stats` | Layer-2 PLE N-gram table SparseCore gather (`gather_offload_async_done.91..93`, `~23 ms/step`, **11.6% of non-QSA prefill**); `source_file` omitted (remote container path). | Quantize/shard PLE table or optimize batched hash gather after QSA. |
| 6 | `kernel-block` | **0.4%** | `get_hlo_stats` | GDN chunked prefill `fused_conv1d_gdn_per_seq_b1_c64` (`8.08 ms/step`, `269.4 us × 30`; `0.43%` total); `source_file` omitted (remote container path). | Lower priority until QSA, HC, collectives, and MoE are closed. |

---

## 8. Top 25 Ops, Provenance, Fusion Context & Custom-Call Shapes

### 8.1 `decode_c16` (`rank0`, Chip 0 = 2 cores, 5 steps, total active = 72.206 ms)
| Rank | Trace Name | HLO Op | Self ms (Chip0 2c) | % Active | Occ | Per-Call (us) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `while.607` | `while` | 1.334 | 1.85% | 10 | 133.41 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:186:11` | `null` | `[]` |
| 2 | `RPAd-p_272-bq_1_1-bkv_16592_16592.11` | `custom-call` | 1.126 | 1.56% | 10 | 112.61 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 3 | `RPAd-p_272-bq_1_1-bkv_16592_16592.19` | `custom-call` | 1.108 | 1.53% | 10 | 110.83 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 4 | `RPAd-p_272-bq_1_1-bkv_16592_16592.17` | `custom-call` | 1.108 | 1.53% | 10 | 110.77 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 5 | `RPAd-p_272-bq_1_1-bkv_16592_16592.13` | `custom-call` | 1.108 | 1.53% | 10 | 110.76 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 6 | `RPAd-p_272-bq_1_1-bkv_16592_16592.18` | `custom-call` | 1.107 | 1.53% | 10 | 110.73 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 7 | `RPAd-p_272-bq_1_1-bkv_16592_16592.12` | `custom-call` | 1.107 | 1.53% | 10 | 110.72 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 8 | `RPAd-p_272-bq_1_1-bkv_16592_16592.15` | `custom-call` | 1.107 | 1.53% | 10 | 110.72 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 9 | `RPAd-p_272-bq_1_1-bkv_16592_16592.16` | `custom-call` | 1.107 | 1.53% | 10 | 110.72 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 10 | `RPAd-p_272-bq_1_1-bkv_16592_16592.14` | `custom-call` | 1.107 | 1.53% | 10 | 110.71 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 11 | `RPAd-p_272-bq_1_1-bkv_16592_16592.10` | `custom-call` | 1.091 | 1.51% | 10 | 109.07 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 12 | `gather_fusion.23` | `custom fusion` | 0.519 | 0.72% | 10 | 51.93 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:74:11` | `gather_fusion.23 (fused_computation.113)` | `custom-call(AssumeGatherIndicesInBound), slice, reshape, transpose, gather, transpose, reshape` |
| 13 | `fusion` | `convolution fusion` | 0.478 | 0.66% | 10 | 47.81 | `vllm/model_executor/layers/utils.py:91:0` | `fusion (fused_computation.2)` | `bitcast_fusion, bitcast_fusion.1, convolution` |
| 14 | `copy.3021` | `data formatting` | 0.423 | 0.59% | 10 | 42.26 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:74:11` | `null` | `[]` |
| 15 | `distributed_all_gather_into_tensor.2` | `all-gather` | 0.381 | 0.53% | 10 | 38.12 | `vllm_torchtpu/compilation/helper_cache.py:126:0` | `null` | `[]` |
| 16 | `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.73.rows_hbm` | `custom-call` | 0.356 | 0.49% | 10 | 35.57 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 17 | `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.54.rows_hbm` | `custom-call` | 0.354 | 0.49% | 10 | 35.4 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 18 | `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.69.rows_hbm` | `custom-call` | 0.344 | 0.48% | 10 | 34.4 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 19 | `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.74.rows_hbm` | `custom-call` | 0.343 | 0.48% | 10 | 34.31 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 20 | `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.67.rows_hbm` | `custom-call` | 0.341 | 0.47% | 10 | 34.11 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 21 | `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.48.rows_hbm` | `custom-call` | 0.325 | 0.45% | 10 | 32.54 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 22 | `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.71.rows_hbm` | `custom-call` | 0.324 | 0.45% | 10 | 32.39 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 23 | `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.40.rows_hbm` | `custom-call` | 0.319 | 0.44% | 10 | 31.92 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 24 | `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.70.rows_hbm` | `custom-call` | 0.316 | 0.44% | 10 | 31.61 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 25 | `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.79.rows_hbm` | `custom-call` | 0.305 | 0.42% | 10 | 30.52 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#157) | `fused_conv1d_gdn_batched_b4_c1.52` | `custom-call` | 0.081 | 0.11% | 10 | 8.13 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#432) | `output_reduce-t_16_k_8-h_2048.41` | `custom-call` | 0.027 | 0.04% | 10 | 2.71 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#584) | `fused_conv1d_gdn_per_seq_b1_c16.38` | `custom-call` | 0.023 | 0.03% | 10 | 2.31 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#647) | `_softmax_topk_op.76` | `custom-call` | 0.019 | 0.03% | 10 | 1.92 | `vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11` | `null` | `[]` |
| CC (#806) | `input_pack_b16_d2048_t16.43.in_hbm_ref_x` | `custom-call` | 0.016 | 0.02% | 10 | 1.59 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#975) | `RPAm-p_272-bq_8_8-bkv_2176_544.18` | `custom-call` | 0.014 | 0.02% | 10 | 1.37 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |

#### Exact Custom-Call Shapes (`decode_c16`, verbatim from `get_kernel_stats` HLO text)
- **`RPAd-p_272-bq_1_1-bkv_16592_16592.11`** (112.61 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[16]{0:T(128)}`, `s32[7808]{0:T(1024)}`, `s32[17]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,16,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,16,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.73.rows_hbm`** (35.57 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (8): `s32[256]{0:T(256)}`, `s32[1]{0:T(128)}`, `s32[128]{0:T(128)}`, `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)S(1)}`, `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`, `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`, `s32[128]{0:T(128)}`, `s32[128]{0:T(128)}`
  - Outputs (1): `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
- **`fused_conv1d_gdn_batched_b4_c1.52`** (8.13 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (18): `s32[]{:T(128)S(6)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64,1]{1,0:T(8,128)S(1)}`, `f32[16,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[16,1,128]{2,1,0:T(1,128)S(1)}`, `f32[16,1,128]{2,1,0:T(1,128)S(1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[16,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[16,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`output_reduce-t_16_k_8-h_2048.41`** (2.71 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (2): `s32[768]{0:T(1024)}`, `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[16,2048]{1,0:T(16,128)(2,1)}`
- **`fused_conv1d_gdn_per_seq_b1_c16.38`** (2.31 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (18): `s32[]{:T(128)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64,1]{1,0:T(8,128)S(1)}`, `f32[16,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[16,1,128]{2,1,0:T(1,128)S(1)}`, `f32[16,1,128]{2,1,0:T(1,128)S(1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[16,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[16,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`_softmax_topk_op.76`** (1.92 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11`)
  - Operands (1): `f32[16,256]{1,0:T(8,128)S(1)}`
  - Outputs (2): `f32[16,8]{1,0:T(8,128)S(1)}`, `s32[16,8]{1,0:T(8,128)S(1)}`
- **`input_pack_b16_d2048_t16.43.in_hbm_ref_x`** (1.59 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (1): `bf16[16,2048]{1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
- **`RPAm-p_272-bq_8_8-bkv_2176_544.18`** (1.37 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[16]{0:T(128)}`, `s32[7808]{0:T(1024)}`, `s32[17]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,16,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,16,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`

### 8.2 `decode_c256` (`rank0`, Chip 0 = 2 cores, 5 steps, total active = 140.721 ms)
| Rank | Trace Name | HLO Op | Self ms (Chip0 2c) | % Active | Occ | Per-Call (us) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `while.607` | `while` | 5.503 | 3.91% | 10 | 550.26 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:186:11` | `null` | `[]` |
| 2 | `RPAd-p_272-bq_1_1-bkv_16592_16592.13` | `custom-call` | 4.326 | 3.07% | 10 | 432.6 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 3 | `RPAd-p_272-bq_1_1-bkv_16592_16592.17` | `custom-call` | 4.326 | 3.07% | 10 | 432.58 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 4 | `RPAd-p_272-bq_1_1-bkv_16592_16592.12` | `custom-call` | 4.326 | 3.07% | 10 | 432.57 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 5 | `RPAd-p_272-bq_1_1-bkv_16592_16592.19` | `custom-call` | 4.325 | 3.07% | 10 | 432.54 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 6 | `RPAd-p_272-bq_1_1-bkv_16592_16592.14` | `custom-call` | 4.325 | 3.07% | 10 | 432.53 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 7 | `RPAd-p_272-bq_1_1-bkv_16592_16592.15` | `custom-call` | 4.325 | 3.07% | 10 | 432.53 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 8 | `RPAd-p_272-bq_1_1-bkv_16592_16592.18` | `custom-call` | 4.325 | 3.07% | 10 | 432.52 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 9 | `RPAd-p_272-bq_1_1-bkv_16592_16592.16` | `custom-call` | 4.325 | 3.07% | 10 | 432.46 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 10 | `RPAd-p_272-bq_1_1-bkv_16592_16592.11` | `custom-call` | 4.308 | 3.06% | 10 | 430.84 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 11 | `RPAd-p_272-bq_1_1-bkv_16592_16592.10` | `custom-call` | 4.277 | 3.04% | 10 | 427.72 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 12 | `distributed_all_gather_into_tensor.2` | `all-gather` | 1.354 | 0.96% | 10 | 135.45 | `vllm_torchtpu/compilation/helper_cache.py:126:0` | `null` | `[]` |
| 13 | `constant_dynamic-slice_fusion.65` | `loop fusion` | 0.726 | 0.52% | 640 | 1.13 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:201:12` | `constant_dynamic-slice_fusion.65 (fused_computation.201.clone.1)` | `constant, dynamic-slice` |
| 14 | `dynamic-slice_bitcast_fusion.2` | `loop fusion` | 0.666 | 0.47% | 640 | 1.04 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:173:40` | `dynamic-slice_bitcast_fusion.2 (fused_computation.188.clone.1)` | `constant, dynamic-slice, bitcast` |
| 15 | `routing_gmm-local-local-g256-m512-k2048-k2128-n2048-tm16-tk2128-tn2048.54.rows_hbm` | `custom-call` | 0.650 | 0.46% | 10 | 65.02 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 16 | `iota_reduce_fusion` | `loop fusion` | 0.640 | 0.45% | 10 | 63.99 | `vllm_torchtpu/compilation/helper_cache.py:126:0` | `iota_reduce_fusion (fused_computation)` | `iota, broadcast, constant, reduce(argmax)` |
| 17 | `routing_gmm-local-local-g256-m512-k2048-k2128-n2048-tm16-tk2128-tn2048.48.rows_hbm` | `custom-call` | 0.618 | 0.44% | 10 | 61.76 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 18 | `routing_gmm-local-local-g256-m512-k2048-k2128-n2048-tm16-tk2128-tn2048.69.rows_hbm` | `custom-call` | 0.616 | 0.44% | 10 | 61.57 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 19 | `constant_dynamic-update-slice_fusion.22` | `loop fusion` | 0.601 | 0.43% | 640 | 0.94 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:184:15` | `constant_dynamic-update-slice_fusion.22 (fused_computation.199.clone.1)` | `constant, dynamic-update-slice` |
| 20 | `routing_gmm-local-local-g256-m512-k2048-k2128-n2048-tm16-tk2128-tn2048.71.rows_hbm` | `custom-call` | 0.583 | 0.41% | 10 | 58.29 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 21 | `routing_gmm-local-local-g256-m512-k2048-k2128-n2048-tm16-tk2128-tn2048.42.rows_hbm` | `custom-call` | 0.581 | 0.41% | 10 | 58.13 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 22 | `routing_gmm-local-local-g256-m512-k2048-k2128-n2048-tm16-tk2128-tn2048.44.rows_hbm` | `custom-call` | 0.575 | 0.41% | 10 | 57.54 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 23 | `routing_gmm-local-local-g256-m512-k2048-k2128-n2048-tm16-tk2128-tn2048.65.rows_hbm` | `custom-call` | 0.575 | 0.41% | 10 | 57.51 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 24 | `routing_gmm-local-local-g256-m512-k2048-k2128-n2048-tm16-tk2128-tn2048.40.rows_hbm` | `custom-call` | 0.573 | 0.41% | 10 | 57.31 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| 25 | `routing_gmm-local-local-g256-m512-k2048-k2128-n2048-tm16-tk2128-tn2048.46.rows_hbm` | `custom-call` | 0.573 | 0.41% | 10 | 57.28 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#76) | `fused_conv1d_gdn_batched_b4_c1.59` | `custom-call` | 0.275 | 0.20% | 10 | 27.46 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#343) | `output_reduce-t_64_k_8-h_2048.70` | `custom-call` | 0.041 | 0.03% | 10 | 4.05 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#462) | `RPAm-p_272-bq_32_32-bkv_2176_544.11` | `custom-call` | 0.029 | 0.02% | 10 | 2.91 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| CC (#620) | `_softmax_topk_op.75` | `custom-call` | 0.019 | 0.01% | 10 | 1.95 | `vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11` | `null` | `[]` |
| CC (#704) | `fused_conv1d_gdn_per_seq_b1_c64.34` | `custom-call` | 0.019 | 0.01% | 10 | 1.87 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#771) | `input_pack_b64_d2048_t32.59.in_hbm_ref_x` | `custom-call` | 0.018 | 0.01% | 10 | 1.78 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |

#### Exact Custom-Call Shapes (`decode_c256`, verbatim from `get_kernel_stats` HLO text)
- **`RPAd-p_272-bq_1_1-bkv_16592_16592.13`** (432.6 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[64]{0:T(128)}`, `s32[31232]{0:T(1024)}`, `s32[65]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[64,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`routing_gmm-local-local-g256-m512-k2048-k2128-n2048-tm16-tk2128-tn2048.54.rows_hbm`** (65.02 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (7): `s32[256]{0:T(256)}`, `s32[1]{0:T(128)}`, `bf16[64,8,2,128]{3,2,1,0:T(2,128)(2,1)}`, `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`, `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`, `s32[512]{0:T(512)}`, `s32[512]{0:T(512)}`
  - Outputs (1): `bf16[512,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
- **`fused_conv1d_gdn_batched_b4_c1.59`** (27.46 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (18): `s32[]{:T(128)S(6)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64,1]{1,0:T(8,128)S(1)}`, `f32[64,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[64,1,128]{2,1,0:T(1,128)S(1)}`, `f32[64,1,128]{2,1,0:T(1,128)S(1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[64,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[64,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`output_reduce-t_64_k_8-h_2048.70`** (4.05 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (2): `s32[1920]{0:T(1024)}`, `bf16[512,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[64,2048]{1,0:T(16,128)(2,1)}`
- **`RPAm-p_272-bq_32_32-bkv_2176_544.11`** (2.91 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[64]{0:T(128)}`, `s32[31232]{0:T(1024)}`, `s32[65]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[64,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,64,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`_softmax_topk_op.75`** (1.95 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11`)
  - Operands (1): `f32[64,256]{1,0:T(8,128)S(1)}`
  - Outputs (2): `f32[64,8]{1,0:T(8,128)S(1)}`, `s32[64,8]{1,0:T(8,128)S(1)}`
- **`fused_conv1d_gdn_per_seq_b1_c64.34`** (1.87 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (18): `s32[]{:T(128)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64,1]{1,0:T(8,128)S(1)}`, `f32[64,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[64,1,128]{2,1,0:T(1,128)S(1)}`, `f32[64,1,128]{2,1,0:T(1,128)S(1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[64,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[64,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`input_pack_b64_d2048_t32.59.in_hbm_ref_x`** (1.78 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (1): `bf16[64,2048]{1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[64,8,2,128]{3,2,1,0:T(2,128)(2,1)}`

### 8.3 `prefill_32k` (`rank0`, Chip 0 = 2 cores, ~2.2 steps, total active = 9,544.638 ms)
| Rank | Trace Name | HLO Op | Self ms (Chip0 2c) | % Active | Occ | Per-Call (us) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `gather_offload_async_done.56` | `async-done` | 452.612 | 4.74% | 5600 | 80.82 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` | `null` | `[]` |
| 2 | `gather_offload_async_done.52` | `async-done` | 433.203 | 4.54% | 5360 | 80.82 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` | `null` | `[]` |
| 3 | `gather_offload_async_done.20` | `async-done` | 288.593 | 3.02% | 3568 | 80.88 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` | `null` | `[]` |
| 4 | `gather_offload_async_done.32` | `async-done` | 288.505 | 3.02% | 3568 | 80.86 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` | `null` | `[]` |
| 5 | `gather_offload_async_done.48` | `async-done` | 288.376 | 3.02% | 3568 | 80.82 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` | `null` | `[]` |
| 6 | `gather_offload_async_done.40` | `async-done` | 288.361 | 3.02% | 3568 | 80.82 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` | `null` | `[]` |
| 7 | `gather_offload_async_done.44` | `async-done` | 288.353 | 3.02% | 3568 | 80.82 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` | `null` | `[]` |
| 8 | `gather_offload_async_done.24` | `async-done` | 288.297 | 3.02% | 3568 | 80.8 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` | `null` | `[]` |
| 9 | `gather_offload_async_done.36` | `async-done` | 288.199 | 3.02% | 3568 | 80.77 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` | `null` | `[]` |
| 10 | `gather_offload_async_done.28` | `async-done` | 287.980 | 3.02% | 3568 | 80.71 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` | `null` | `[]` |
| 11 | `fusion.6066` | `loop fusion` | 192.608 | 2.02% | 5600 | 34.39 | `empty in trace` | `fusion.6066 (fused_computation.9688.clone.1 pattern)` | `slice(K), slice(V), tuple` |
| 12 | `fusion.6055` | `loop fusion` | 182.914 | 1.92% | 5360 | 34.13 | `empty in trace` | `fusion.6055 (fused_computation.9688.clone.1 pattern)` | `slice(K), slice(V), tuple` |
| 13 | `conditional.252` | `conditional` | 147.159 | 1.54% | 738 | 199.4 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:425:21` | `null` | `[]` |
| 14 | `fusion.6000` | `loop fusion` | 122.898 | 1.29% | 3568 | 34.44 | `empty in trace` | `fusion.6000 (fused_computation.9688.clone.1 pattern)` | `slice(K), slice(V), tuple` |
| 15 | `fusion.5989` | `loop fusion` | 122.046 | 1.28% | 3568 | 34.21 | `empty in trace` | `fusion.5989 (fused_computation.9688.clone.1 pattern)` | `slice(K), slice(V), tuple` |
| 16 | `fusion.6011` | `loop fusion` | 122.029 | 1.28% | 3568 | 34.2 | `empty in trace` | `fusion.6011 (fused_computation.9688.clone.1 pattern)` | `slice(K), slice(V), tuple` |
| 17 | `fusion.5978` | `loop fusion` | 121.970 | 1.28% | 3568 | 34.18 | `empty in trace` | `fusion.5978 (fused_computation.9688.clone.1 pattern)` | `slice(K), slice(V), tuple` |
| 18 | `fusion.5967` | `loop fusion` | 121.915 | 1.28% | 3568 | 34.17 | `empty in trace` | `fusion.5967 (fused_computation.9688.clone.1 pattern)` | `slice(K), slice(V), tuple` |
| 19 | `fusion.6033` | `loop fusion` | 121.772 | 1.28% | 3568 | 34.13 | `empty in trace` | `fusion.6033 (fused_computation.9688.clone.1 pattern)` | `slice(K), slice(V), tuple` |
| 20 | `fusion.6022` | `loop fusion` | 121.766 | 1.28% | 3568 | 34.13 | `empty in trace` | `fusion.6022 (fused_computation.9688.clone.1 pattern)` | `slice(K), slice(V), tuple` |
| 21 | `fusion.6044` | `loop fusion` | 121.764 | 1.28% | 3568 | 34.13 | `empty in trace` | `fusion.6044 (fused_computation.9688.clone.1 pattern)` | `slice(K), slice(V), tuple` |
| 22 | `gather_offload_async_done.57` | `async-done` | 108.863 | 1.14% | 5600 | 19.44 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` | `null` | `[]` |
| 23 | `gather_offload_async_done.53` | `async-done` | 104.770 | 1.10% | 5360 | 19.55 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` | `null` | `[]` |
| 24 | `top_k.135` | `sort` | 104.323 | 1.09% | 958 | 108.9 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` | `null` | `[]` |
| 25 | `top_k.177` | `sort` | 97.818 | 1.02% | 900 | 108.69 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` | `null` | `[]` |
| CC (#157) | `RPAm-p_272-bq_1024_512-bkv_2176_544.10` | `custom-call` | 4.138 | 0.04% | 6 | 689.62 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| CC (#160) | `routing_gmm-local-local-g256-m65536-k2048-k2128-n2048-tm256-tk2128-tn2048.46.rows_hbm` | `custom-call` | 4.092 | 0.04% | 6 | 681.98 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#449) | `fused_conv1d_gdn_per_seq_b1_c64.32` | `custom-call` | 1.617 | 0.02% | 6 | 269.56 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#793) | `output_reduce-t_8192_k_8-h_2048.42` | `custom-call` | 0.571 | 0.01% | 6 | 95.18 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#1799) | `_softmax_topk_op.46` | `custom-call` | 0.183 | 0.00% | 6 | 30.54 | `vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11` | `null` | `[]` |
| CC (#1895) | `input_pack_b8192_d2048_t512.42.in_hbm_ref_x` | `custom-call` | 0.152 | 0.00% | 6 | 25.35 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#2228) | `RPAd-p_272-bq_1_1-bkv_16592_16592.10` | `custom-call` | 0.099 | 0.00% | 6 | 16.43 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| CC (#3282) | `fused_conv1d_gdn_batched_b4_c1.34` | `custom-call` | 0.016 | 0.00% | 6 | 2.63 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |

#### Exact Custom-Call Shapes (`prefill_32k`, verbatim from `get_kernel_stats` HLO text)
- **`RPAm-p_272-bq_1024_512-bkv_2176_544.10`** (689.62 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[64]{0:T(128)}`, `s32[31232]{0:T(1024)}`, `s32[65]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,8192,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,8192,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`routing_gmm-local-local-g256-m65536-k2048-k2128-n2048-tm256-tk2128-tn2048.46.rows_hbm`** (681.98 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (7): `s32[256]{0:T(256)}`, `s32[1]{0:T(128)}`, `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}`, `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`, `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`, `s32[65792]{0:T(1024)}`, `s32[65792]{0:T(1024)}`
  - Outputs (1): `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
- **`fused_conv1d_gdn_per_seq_b1_c64.32`** (269.56 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (18): `s32[]{:T(128)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64,1]{1,0:T(8,128)S(1)}`, `f32[8192,1,1024]{2,1,0:T(1,128)}`, `f32[8192,1,128]{2,1,0:T(1,128)}`, `f32[8192,1,128]{2,1,0:T(1,128)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[8192,4,128]{2,1,0:T(4,128)(2,1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[8192,4,128]{2,1,0:T(4,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`output_reduce-t_8192_k_8-h_2048.42`** (95.18 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (2): `s32[84480]{0:T(1024)}`, `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[8192,2048]{1,0:T(16,128)(2,1)}`
- **`_softmax_topk_op.46`** (30.54 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11`)
  - Operands (1): `f32[8192,256]{1,0:T(8,128)S(1)}`
  - Outputs (2): `f32[8192,8]{1,0:T(8,128)S(1)}`, `s32[8192,8]{1,0:T(8,128)S(1)}`
- **`input_pack_b8192_d2048_t512.42.in_hbm_ref_x`** (25.35 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (1): `bf16[8192,2048]{1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
- **`RPAd-p_272-bq_1_1-bkv_16592_16592.10`** (16.43 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[64]{0:T(128)}`, `s32[31232]{0:T(1024)}`, `s32[65]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,8192,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,8192,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`fused_conv1d_gdn_batched_b4_c1.34`** (2.63 us/call, dispatcher `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (18): `s32[]{:T(128)S(6)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64,1]{1,0:T(8,128)S(1)}`, `f32[8192,1,1024]{2,1,0:T(1,128)}`, `f32[8192,1,128]{2,1,0:T(1,128)}`, `f32[8192,1,128]{2,1,0:T(1,128)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[8192,4,128]{2,1,0:T(4,128)(2,1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[8192,4,128]{2,1,0:T(4,128)(2,1)}`, `bf16[12312,272,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`

---

## 9. Saved Raw Tool Outputs
All raw XProf JSON/text outputs and `sol_e2e_gaps.json` are preserved under:
`~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/`
- `decode_c16/`: `hosts.json`, `plane_lines_*.json`, `dir_get_kpi_metrics.json`, `dir_get_overview.json`, `dir_get_roofline_model.json`, `dir_get_top_hlo_ops.json`, `dir_get_hlo_stats.json`, `dir_get_hlo_op_profile_cat.json`, `dir_get_step_trace.json`, `dir_get_kernel_stats.json`, `dir_check_host_boundness.json`, `r0_get_kpi_metrics.json`, `r0_get_overview.json`, `r0_get_roofline_model.json`, `r0_get_hlo_stats_all.json`, `r0_kernel_stats_all.json`, `r0_get_memory_profile.json`, `r0_get_peak_allocations.json`, `r0_get_kernel_utilization.json`, `r0_get_llo_analysis.json`, `r0_analyze_async_overlap.json`, `r0_edb_modules_ptr.json`, `r0_edb_host_ptr.json`.
- `decode_c256/`: matching full suite + `r0_gv_ds65.txt`, `r0_hlo_sampler.txt`.
- `prefill_32k/`: matching full suite + `r0_get_hlo_stats_all_nested.json`, `r0_analyze_async_overlap_edb.json`, `r0_edb_sc_ptr.json`, `r0_nb_main_gather56.json`, `r0_nb_main_fusion6066.json`, `r0_nb_main_topk135.json`, `r0_gv_fusion6066.txt`.
- `sol_e2e_gaps.json` (and refreshed `../e2e_gap_closure.json` / `../e2e_gap_closure.md`).

