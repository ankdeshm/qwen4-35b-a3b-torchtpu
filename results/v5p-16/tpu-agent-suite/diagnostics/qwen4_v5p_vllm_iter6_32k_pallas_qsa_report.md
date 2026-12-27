# TPU v5p XProf Diagnostic Report: vLLM-TorchTPU Iter 6 (Pallas QSA + `ple_state` `dynamic_slice`) vs Iter 5B & Iter 1B — 32K Prefill & Decode

**Profiler:** `xprof 2.24.4` (`~/.tpu-agent-suite/venvs/py312-478f73f1d84a/bin/python -m xprof.cli.xprof_cli`)  
**Workload:** `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, 40 layers = 30 GDN + 10 QSA, BF16 weights/KV, `TP=4`, `EP=1`, prefix caching ON, 4 TPU v5p chips `2x2x1` = 8 TensorCores + 4 SparseCores, `max_model_len=131072`, `max_num_batched_tokens=8192`, `max_num_seqs=64`, `gpu_memory_utilization=0.90`; patches `patches/tpu_pallas_qsa.patch` + `patches/ple_state_dynamic_slice.patch`; cold `32768/64 c=1` request; live unprofiled `32K/256 c=1` achieved `1,721.4 ms` TTFT and `8.67 ms` TPOT).  
**Traces Analyzed:**
1. `vllm_iter6_pallas_qsa_ple prefill_only`: `scratch_traces/vllm_iter6_32k/prefill_only/plugins/profile/2026_12_26_22_32_04` (4 ranks, 927.2 MB total; `rank0` 385.9 MB with full LLO debug info across 1,932 compiled ops; read duration **306 s** across Wave 1 + LLO spill audit + HLO graph viewer + Events DB).
2. `vllm_iter6_pallas_qsa_ple decode_only`: `scratch_traces/vllm_iter6_32k/decode_only/plugins/profile/2026_12_26_22_32_27` (`rank0`, 70.8 MB; plus companion split-timestamp rank sessions `2026_12_26_22_32_21` [`rank1`, `rank2`, 72.0 MB each] and `2026_12_26_22_32_23` [`rank3`, 71.8 MB]; read duration **56 s**).

**Baseline References:** Iter 1B baseline (`~10,238 ms` 4-chunk prefill / `14.30 ms` steady decode) and Iter 5B code-arm + `ple_state` (`4,347.17 ms` 4-chunk prefill / `10.308 ms` steady decode) from `results/v5p-16/tpu-agent-suite/diagnostics/qwen4_v5p_vllm_iter5b_32k_vs_iter1b.md`.  
**Provenance Rule:** Every latency, share, occurrence, HBM bandwidth, memory footprint, and HLO tensor shape/layout below is **measured** from `xprof 2.24.4`. LLO register/spill/bundle analyses (`get_llo_static_analysis`) describe the compiler's **static, modelled schedule** (`semantics: "static_modelled_schedule"`). Roofline SoL ceilings (`35.98 ms` 10L QSA SoL, `384.65 ms` TP=4 EP=1 32K prefill SoL, `252.78 ms` EP=4+HCSP SoL, `1.047 ms` c=1 32K decode SoL) and `sol_analyzer --e2e_gaps` floors are **modelled** reference anchors. Bottleneck classifications and next-step recommendations are **inferred** from the measured data.

---

## 1. Executive Summary & Direct Progression (`Iter 1B` → `Iter 5B` → `Iter 6 Pallas QSA`)

The production Pallas QSA kernel suite (`qsa_prefill_fused`, `qsa_decode_fused`, `qsa_write_index_pool_prefill`, `qsa_write_index_pool_small`, `qsa_extract_pooled_keys_split`, `qsa_gather_prior_raw`) + `ple_state` `fori_loop` `dynamic_slice` patch landed cleanly in vLLM-TorchTPU serving with **ZERO SparseCore offloads inside `kernels/qsa.py`** and **ZERO VMEM spills (`0 B`, `0` spill/fill bundles, `0` spill/fill instructions)** across all 32 LLO-audited QSA kernel instances. It cut 4-chunk 32K prefill **2.72× vs Iter 5B** (**6.41× vs Iter 1B**) and cut steady-state 32K decode **1.22× vs Iter 5B** (**1.70× vs Iter 1B**), knocking QSA from **`#1` (`30.6%` / `29.8%`) down to `#4` (`14.74%`)** in 32K decode:

| Regime & Metric | Iter 1B Baseline (Measured) | Iter 5B Code-Arm + `ple_state` (Measured) | **Iter 6 Pallas QSA + `ple_state` (Measured)** | Speedup vs Iter 5B | Speedup vs Iter 1B | Roofline SoL (Modelled) | Remaining Gap vs SoL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **32K Prefill — Chunk 0 (`0..8,160`)** | `2,036.55 ms` | `847.24 ms` | **`298.66 ms`** active (`298.91 ms` r3 wall; `323.80 ms` r0 wall incl. `25.09 ms` attach sync) | **2.84×** (`2.62×` raw r0) | **6.82×** (`6.29×` raw r0) | `95.3 ms` | `3.13×` |
| **32K Prefill — Chunk 1 (`8,160..16,320`)** | `2,579.69 ms` | `1,047.97 ms` | **`364.56 ms`** wall (`364.43 ms` self) | **2.87×** | **7.08×** | `96.0 ms` | `3.80×` |
| **32K Prefill — Chunk 2 (`16,320..24,480`)** | `2,801.93 ms` | `1,216.63 ms` | **`432.62 ms`** wall (`432.54 ms` self) | **2.81×** | **6.48×** | `96.4 ms` | `4.49×` |
| **32K Prefill — Chunk 3 (`24,480..32,640`)** | *est. ~2,820 ms* *(Iter 3B: `2,530.29`)* | `1,235.33 ms` | **`500.40 ms`** wall (`500.34 ms` self) | **2.47×** | **~5.64×** *(5.06× vs 3B)* | `97.0 ms` | `5.16×` |
| **32K Prefill — 4-Chunk Total** | *est. ~10,238 ms* *(Iter 3B: `9,152.25`)* | `4,347.17 ms` | **`1,596.47 ms`** unskewed (`1,595.97 ms` self; `1,621.39 ms` r0 raw wall) | **2.72×** (`2.68×` raw r0) | **~6.41×** *(5.73× vs 3B)* | **`384.65 ms`** *(EP4+HCSP: `252.78 ms`)* | **`4.15×`** *(6.32× vs EP4+HCSP)* |
| **32K Prefill — Tail 133-Tok (`256`-Bucket)** | N/A | `48.70 ms` | **`27.53 ms`** wall (`27.41 ms` self) | **1.77×** | — | — | — |
| **32K Prefill — Full 32,773-Tok Device Total** | *~10,300+ ms* | `4,395.87 ms` | **`1,624.00 ms`** unskewed (`1,648.92 ms` r0 raw wall; live TTFT `1,721.4 ms`) | **2.71×** | **~6.3×** | `~385 ms` | `4.22×` |
| **32K Prefill — `qsa.py` Chunk 2 / 4-Chunk** | `2,572.64 ms` (91.8%) / *~9,380 ms* | `893.91 ms` (73.5%) / `3,110.84 ms` (71.6%) | **`131.55 ms` (30.4%) / `427.21 ms` (26.77%)** (`qsa_prefill_fused`: `415.75 ms`) | **6.80× C2 / 7.28× 4C** | **19.56× C2 / ~22.0× 4C** | **`35.98 ms`** (10L QSA) | `11.87×` *(down from 86.5× & ~250×!)* |
| **32K Decode — Steady Forward (`XLA Modules`)** | `14.30 ms/step` *(self: `14.189`)* | `10.308 ms/step` *(self: `10.196`)* | **`8.432 ms/step`** *(min `8.422`, max `8.439`; self: `8.309 ms`; +`0.190 ms` runner = `8.62 ms` vs live `8.67 ms` TPOT)* | **1.22×** (`-1.876 ms/step`) | **1.70×** (`-5.868 ms/step`) | **`1.047 ms/step`** | **`8.05×`** *(down from 9.85× & 13.7×)* |
| **32K Decode — `qsa.py` Sparse Decode** | `4.338 ms/step` (30.57%) | `3.042 ms/step` (29.83%) | **`1.224 ms/step` (14.74%)** (`qsa_decode_fused`: `0.867 ms/step`) | **2.48×** (`-1.817 ms/step`) | **3.54×** (`-3.113 ms/step`) | `~0.012 ms` delta | Dropped from **`#1` → `#4`**! |
| **32K Decode — Layer-2 `ple_state.py`** | `2.870 ms/step` (20.23%) | `0.339 ms/step` (3.33%) | **`0.325 ms/step` (3.92%)** (`fori_loop` `dynamic_slice`) | **1.04×** *(preserved)* | **8.82×** (`-2.545 ms/step`) | `~0.02 ms` | `mini-gather-slice` **100% GONE** |
| **SparseCore Ops inside `kernels/qsa.py`** | `~4,142 ms` PF / `6.77 ms` DC | `~825 ms` PF / `~0.35 ms/step` DC | **`0` events (`0.000 ms`) in PF & DC!** | **100% ELIMINATED** | **100% ELIMINATED** | `0 ms` | **DONE** |

### Five Headline Diagnostic Verdicts in Iter 6

1. **All 6 Pallas QSA Custom Calls Verified Active & Fast (`qsa.py` Collapsed 22× vs Iter 1B in Prefill, 3.54× in Decode):**
   - **Prefill (4 chunks × 10 layers = 40 calls):** `qsa_prefill_fused` **`415.75 ms`** (`30.33 / 79.44 / 128.59 / 177.50 ms` across Chunks 0–3; `10.40 ms/layer` avg; `6.36 ms` on Tail 256), `qsa_write_index_pool_prefill` **`1.70 ms`** (`42.5 µs/call`), `qsa_extract_pooled_keys_split` **`0.66 ms`** (`16.4 µs/call`, `+0.23 ms` on Tail 256), `qsa_gather_prior_raw` **`0.41 ms`** (`10.2 µs/call`), plus `8.88 ms` JAX wrapper/padding = **`427.21 ms` (`26.77%`)** — down from `3,110.84 ms` (`71.6%`) in Iter 5B!
   - **Decode (steady 16-tok bucket, 10 layers/step):** `qsa_decode_fused` **`0.8666 ms/step`** (`80.8–91.8 µs/layer`, avg **`86.7 µs/layer`**), `qsa_gather_prior_raw` **`0.0999 ms/step`** (`10.0 µs/layer`), `qsa_write_index_pool_small` **`0.0373 ms/step`** (`3.7 µs/layer`), plus `0.2206 ms/step` JAX wrapper = **`1.2244 ms/step` (`14.74%`)** — down from `3.042 ms/step` (`29.8%`) in Iter 5B!
2. **ZERO SparseCore Offloads Inside `kernels/qsa.py` Verified Across Both Phases:**
   - **Decode (`decode_only`):** Total `Sparse Core Ops` across the entire 5-step `rank0` capture is only **`30` events = `0.030 ms` (`6.0 µs/step`)**, coming strictly from `gdn/v3/metadata.py:173` (`0.022 ms`) and `copy.2844` (`0.007 ms`). **`0` events (`0.000 ms`) from QSA.**
   - **Prefill (`prefill_only`):** Total `Sparse Core Ops` dropped from `51,774` events (`928.6 ms` in Iter 5B; `4,141.6 ms` in Iter 1B) down to **`112` events (`103.57 ms`)** — **98.1% (`101.64 ms`) is Layer-2 `ple.py:199`**, `0.465 ms` is `vocab_parallel_embedding.py:92`, `0.034 ms` is `rotary_embedding.py:201`, `0.024 ms` is `gdn/v3/metadata.py:173`, `0.010 ms` is `copy.5974/5576`, and `0.065 ms` (`16 µs/chunk`) is `layers/attention/qsa.py:189/191` (`cos_sin_cache[positions]` RoPE lookup *outside* `qsa_attention`). **`0` events (`0.000 ms`) inside `kernels/qsa.py`!**
3. **ZERO VMEM Spills Verified Across ALL 32 Compiled QSA LLO Kernel Instances (`prefill_only/rank0` LLO Static Analysis):**
   - `prefill_only/rank0` captured full compile-time LLO debug info (`1,932` LLO modules, including all 6 QSA kernel families — both `qsa_prefill_fused` and `qsa_decode_fused`!). Across all 32 QSA LLO instances: **`0` VMEM (`space=2`) spill allocations (`0 B`)**, **`static_spill_bundles = 0`**, **`static_fill_bundles = 0`**, and **`num_spill_fill_instructions = 0`**! (Only `0–104 B` of 4-byte SMEM `space=3` scalar slots with zero static spill/fill bundles.)
4. **Why `qsa_prefill_fused` Still Ranks `#1` in 32K Prefill (`415.75 ms` = `26.06%`) — Linear `+49.1 ms/chunk` Indexer Slope:**
   - Per-chunk `qsa_prefill_fused` grows strictly linearly with visible KV history: **`30.33 ms` (C0, `0..8K`) → `79.44 ms` (C1, `8..16K`, `+49.11 ms`) → `128.59 ms` (C2, `16..24K`, `+49.15 ms`) → `177.50 ms` (C3, `24..32K`, `+48.91 ms`)**. While fixed top-512 sparse KV attend costs ~30–35 ms/chunk, the in-kernel tiled indexer scoring + top-512 selection adds **`+4.91 ms/layer` per +8,160 KV tokens** (>80% of Chunk 3's `177.5 ms`, and 4× larger at 128K!).
5. **The Bottleneck Landscape Just Shifted Dramatically — Hyper-Connections Is Now `#1` in Decode (`23.43%`) & Nearly Tied `#2` in Prefill (`23.57%`), and Wasted Dense `rpa_v3` Is Now `9.93%` of Prefill!**
   - **32K Decode (`8.309 ms` self / `8.432 ms` wall):** `#1` **Hyper-Connections `1.947 ms/step` (`23.43%`, `15.7×` above `0.124 ms` SoL)**; `#2` **MoE + Router `1.691 ms/step` (`20.35%`: `routing_gmm` only `0.362 ms`, non-GMM router+dispatch glue `1.329 ms` = `78.6%`!)**; `#3` **Pallas QSA `1.224 ms/step` (`14.74%`)**; `#4` **Unattributed HBM/VMEM copies `0.881 ms/step` (`10.61%`, led by `#1` individual op `copy.1845` `0.180 ms` copying the full 134 MB PLE table every step)**; `#5` **81 TP `all-reduce` `0.551 ms/step` (`6.63%`)**; `#6` **GDN `0.364 ms/step` (`4.38%`)**; `#7` **`ple_state.py` `0.325 ms/step` (`3.92%`)**; `#8` **Wasted dense `rpa_v3` `0.309 ms/step` (`3.72%`)**.
   - **32K Prefill (`1,595.7 ms` 4-chunk self):** `#1` **Pallas QSA `427.2 ms` (`26.77%`)**; `#2` **Hyper-Connections `376.2 ms` (`23.57%`, `94.0 ms/chunk`)**; `#3` **MoE `179.6 ms` (`11.26%`, EP=1)**; `#4` **Wasted dense `rpa_v3` `158.4 ms` (`9.93%`, `0.00 ms` SoL — 41.2% of full-model SoL, immediate code-arm win!)**; `#5` **Collectives `126.5 ms` (`7.93%`)**; `#6` **Layer-2 PLE `ple.py:199` `103.2 ms` (`6.47%`, 5× SC gather @ `3.2 GB/s` vs `0.79 ms` SoL)**; `#7` **GDN `82.3 ms` (`5.16%`, at `79.9 ms` SoL)**.

---

## 2. Trace Coverage, Cross-Rank Audit & Profiler-Attach Sync Forensic

### 2.1 `prefill_only` Coverage (`2026_12_26_22_32_04`, All 4 Ranks, `events_db`)

All 4 TP ranks (`rank0`..`rank3`, 8 TensorCores + 4 SparseCores) ran all 4 8,160-token (`8192`-bucket) chunks + 1 133-token (`256`-bucket) tail chunk (`32,773` prompt tokens total) with identical non-counter op counts (`47,582` XLA ops per TC, `112` SparseCore ops per chip). Chunk 0 exhibited profiler-attach barrier sync (`lead_idle_ms` at module entry before first op execution), while **active Chunk 0 compute (`ops_self_ms`) was identical to 0.04 ms across all 4 ranks**:

| Rank | `TPU:0` / `TPU:1` XLA Ops | `SC 0` Ops (`ms`) | **Chunk 0 `lead_idle`** | **Chunk 0 Active (`ops_self`)** | **Chunk 0 Wall** | **Chunk 1 Wall** | **Chunk 2 Wall** | **Chunk 3 Wall** | **4-Chunk Wall Sum** | **Tail 256 Wall** | LLO Ops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rank0`** | `47,582` / `47,582` | `112` (`103.6 ms`) | `25.091 ms` | **`298.663 ms`** | `323.804 ms` | `364.562 ms` | `432.623 ms` | `500.404 ms` | `1,621.393 ms` | `27.530 ms` | **`1,932`** |
| **`rank1`** | `47,582` / `47,582` | `112` (`103.3 ms`) | `64.644 ms` | **`298.664 ms`** | `363.355 ms` | `364.563 ms` | `432.667 ms` | `500.405 ms` | `1,660.990 ms` | `27.528 ms` | `62` |
| **`rank2`** | `47,582` / `47,582` | `112` (`103.9 ms`) | `2.213 ms` | **`298.624 ms`** | `300.923 ms` | `364.562 ms` | `432.613 ms` | `500.402 ms` | `1,598.500 ms` | `27.525 ms` | `197` |
| **`rank3`** | `47,582` / `47,582` | `112` (`106.2 ms`) | **`0.197 ms`** | **`298.663 ms`** | **`298.907 ms`** | `364.565 ms` | `432.594 ms` | `500.403 ms` | **`1,596.470 ms`** | `27.524 ms` | `220` |

- **Exact Unskewed 32K Prefill Device Time:** Because `rank3` arrived last at the Chunk 0 global entry sync (`0.197 ms` lead idle), **`298.91 ms`** (`298.66 ms` active compute on all 4 ranks) is the true unskewed Chunk 0 latency, giving **`1,596.47 ms`** for the 4 full 8K chunks (`1,595.97 ms` active compute) and **`1,624.00 ms`** including the 256-token tail (`27.53 ms`), vs `1,648.92 ms` raw `rank0` wall clock and `1,721.4 ms` live unprofiled TTFT (`~97 ms` host/HTTP/tokenization/runner overhead).

### 2.2 `decode_only` Coverage (Split Across 3 Timestamps: `22_32_21`, `22_32_23`, `22_32_27`)

Because `rank0` flushed a 385.9 MB LLO-annotated `prefill_only` trace while `rank1..3` flushed 162–210 MB, the phased profiler opened `decode_only` across 3 timestamps (`batch_id 7..12`, `min_kv_len = 32,774..32,779`, 1 active token padded to 16-token bucket):

| Rank | Session Timestamp | `TPU:0` / `TPU:1` XLA Ops | `SC 0` Ops (`ms`) | Steps Captured | Per-Step Forward Durations (`XLA Modules`, ms) | **Steady Median (ms)** |
|---|---|---:|---:|---:|---|---:|
| **`rank0`** | `2026_12_26_22_32_27` | `41,090` / `41,090` | `30` (`0.030 ms`) | `5` | `8.4852`, `8.4216`, `8.4240`, `8.4323`, `8.4373` | **`8.4323 ms`** |
| **`rank1`** | `2026_12_26_22_32_21` | `49,243` / `49,243` | `36` (`0.036 ms`) | `6` | `8.5722`, *`17.9936` (sync)*, `8.4215`, `8.4243`, `8.4320`, `8.4376` | **`8.4348 ms`** |
| **`rank2`** | `2026_12_26_22_32_21` | `49,243` / `49,243` | `36` (`0.036 ms`) | `6` | `8.5722`, *`17.9925` (sync)*, `8.4222`, `8.4242`, `8.4323`, `8.4359` | **`8.4341 ms`** |
| **`rank3`** | `2026_12_26_22_32_23` | `49,243` / `49,243` | `36` (`0.036 ms`) | `6` | `8.5719`, *`17.9932` (sync)*, `8.4221`, `8.4241`, `8.4326`, `8.4390` | **`8.4358 ms`** |

- **Zero Steady-State Rank Skew:** Once `rank0` joined after flushing `prefill_only` (explaining the single `17.99 ms` barrier stall on step 2 of ranks 1–3, matching `XLA TraceMe: 9.53 ms`), all 4 ranks ran in lockstep at **`8.422–8.439 ms/step`** (`8.432 ms` forward + `0.190 ms` runner/strided/argmax/ckpt-gather/placeholder-scatter = **`8.62 ms`** step-to-step, matching live unprofiled **`8.67 ms` TPOT** within `0.05 ms`!). Both `TPU:0` and `TPU:1` Megacore halves execute symmetric custom-call timelines (`qsa_decode_fused`: `86.65 µs` on `TPU:0`, `86.67 µs` on `TPU:1`).

---

## 3. KPI Metrics, Roofline Placement & What XProf Cannot See

All KPI values copied verbatim from `xprof 2.24.4` (`get_kpi_metrics`, `get_overview`, `get_roofline_model`, `get_memory_profile`). Eliminating QSA SparseCore `gather_offload_async_start.update` ops also **eliminated the `312%–564%` bogus roofline-utilization artifact** from Iter 1B/5B!

| Metric | Iter 1B Prefill / Decode | Iter 5B Unified | **Iter 6 `prefill_only` (`rank0` / 4-rank)** | **Iter 6 `decode_only` (`rank0`)** | Source Tool | Notes / Provenance |
|---|---|---|---|---|---|---|
| `duty_cycle_percent` | `98.3%` / `91.2%` | `99.3%` | **`"98.3%"`** (`"98.2%"` all) | **`"93.3%"`** (`83.4%` r1–3 w/ sync) | `get_kpi_metrics` | `device_idle_time_percent`: `1.8%` prefill, `7.3%` decode (runner/host gaps). |
| `mxu_utilization_percent` | `null` / `null` | `null` | **`null`** *(unavailable)* | **`null`** *(unavailable)* | `get_kpi_metrics`, `get_kernel_utilization` | Hardware perf counters not captured (`devices: []`). Unknown, **not 0%**. |
| `compute_efficiency_percent` | `1.34%` / N/A | `2.86%` | **`"7.45%"`** | **`"0.62%"`** | `get_kpi_metrics` | **Strict lower bound** (`flops_provenance: "mixed"`, `has_opaque_custom_calls: true`); custom calls carry 0 FLOPs (`48.03%` PF / `20.96%` DC device time). Still **5.6× higher** than Iter 1B (`1.34%`) and **2.6× higher** than Iter 5B (`2.86%`)! |
| `roofline_utilization` | `563.55%` / `312.86%` *(bogus)* | `475.51%` *(bogus)* | **`"20.54%"`** (`"20.53%"` all) | **`"11.03%"`** | `get_kpi_metrics`, `get_roofline_model` | **Lower bound** (`flops_provenance: "mixed"`, excludes custom-call bytes/FLOPs). Bogus >100% artifact vanished once QSA `async-update` SC gathers were eliminated! |
| `bound_by` & OI vs Ridge | HBM *(skewed)* | HBM *(skewed)* | **`HBM`** (`bottleneck_OI = 62.10` vs ridge `171.225` FLOP/B; `hbm_bw = 264.41` / `1,287.45 GiB/s`) | **`HBM`** (`bottleneck_OI = 9.59` vs ridge `171.225` FLOP/B; `hbm_bw = 142.0` / `1,287.45 GiB/s`) | `get_roofline_model` | Device constants (`TPU v5` per TC): peak `236,700 GFLOP/s`, peak HBM `1,287.45 GiB/s` (`= 1,382.39 GB/s`), ridge `236,700 / 1,382.39 = 171.225 FLOP/B`. Lower bound due to opaque custom calls. |
| `custom_call_share_pct` | `~4%` | `8.66%` | **`48.03%`** (`48.02%` all) | **`20.96%`** | `get_kpi_metrics` | Jumps from `8.66%` → `48.03%` in prefill because Pallas QSA moved 71.6% of pure-JAX HLO into fused Pallas custom calls! |
| `peak_hbm_gib` | `90.02` / `89.96` GiB | `88.07` GiB | **`87.75`** GiB (`86.63` heap + `1.12` stack; `91.7%` of `95.73` GiB; `7.98` GiB free) | **`87.69`** GiB (`86.57` heap + `1.12` stack; `91.6%`; `8.04` GiB free) | `get_kpi_metrics`, `get_memory_profile` | **`-2.27 GiB` lower peak HBM** vs Iter 1B (`stack_reservation` `3.05 → 1.12 GiB`). |
| `tc_idle_ms_average` / `tc_infeed_ms_average` | `"0.00"` / `"0.00"` | `"0.00"` / `"0.00"` | **`"0.00"`** / **`"0.00"`** | **`"0.00"`** / **`"0.00"`** | `get_overview` | Serving traces emit no step markers (`steptime_ms_average = "0.00"`). |
| LLO Debug Info (`get_llo_analysis`) | `LLO_DATA_ABSENT` | `LLO_DATA_ABSENT` | **`OK` on `rank0` (`1,932` LLO ops, 77.2 MB payload, ALL 6 QSA kernels present!)** | **`UNAVAILABLE` (`LLO_DATA_ABSENT`)** | `get_llo_analysis`, `get_llo_static_analysis` | `prefill_only/rank0` registered compile-time LLO metadata for **both** prefill and decode QSA kernels (`qsa_prefill_fused.*` and `qsa_decode_fused.*`), enabling full static spill verification! |

---

## 4. Pallas QSA Verification: Custom Calls, Zero SparseCore Offloads & Zero VMEM Spills

### 4.1 All 6 Pallas QSA Custom Calls Verified in Production Serving

| Pallas Kernel (`vllm_torchtpu/models/qwen4_exp/kernels/qsa.py`) | Phase & Bucket | Calls / Unit | Per-Call (µs) | Total Self Time (ms) | Per-Chunk / Per-Step Breakdown |
|---|---|---:|---:|---:|---|
| **`qsa_prefill_fused`** | 32K Prefill (`8192`) | `40` (4C × 10L) | `10,393.8 µs` avg | **`415.75 ms`** (`26.06%`) | **C0: `30.33` (`3.03/L`) → C1: `79.44` (`7.94/L`) → C2: `128.59` (`12.86/L`) → C3: `177.50 ms` (`17.75/L`)** |
| **`qsa_prefill_fused`** | Tail Prefill (`256`) | `10` (10L) | `636.0 µs` | **`6.36 ms`** (`23.2%` of tail) | 133 tokens @ `kv_len = 32,640` |
| **`qsa_write_index_pool_prefill`** | 32K Prefill (`8192`) | `40` (4C × 10L) | `42.5 µs` | **`1.70 ms`** (`0.11%`) | Constant `0.43 ms/chunk` (`+0.08 ms` on Tail 256) |
| **`qsa_extract_pooled_keys_split`** | 32K Prefill (`8192`) | `40` (4C × 10L) | `16.4 µs` | **`0.66 ms`** (`0.04%`) | `0.10 / 0.12 / 0.21 / 0.23 ms` (`+0.23 ms` on Tail 256) |
| **`qsa_gather_prior_raw`** | 32K Prefill (`8192`) | `40` (4C × 10L) | `10.2 µs` | **`0.41 ms`** (`0.03%`) | Constant `0.10 ms/chunk` (`+0.10 ms` on Tail 256) |
| **`qsa_decode_fused`** | 32K Decode (`16`) | `10` / step | **`86.66 µs`** (`80.8–91.8`) | **`0.8666 ms/step`** (`10.43%`) | Balanced across `TPU:0` (`86.65 µs`) & `TPU:1` (`86.67 µs`) |
| **`qsa_gather_prior_raw`** | 32K Decode (`16`) | `10` / step | `9.99 µs` | **`0.0999 ms/step`** (`1.20%`) | 28 KiB VMEM 8-sublane gather |
| **`qsa_write_index_pool_small`** | 32K Decode (`16`) | `10` / step | `3.73 µs` | **`0.0373 ms/step`** (`0.45%`) | 128–160 KiB VMEM index-pool write |

- **Residual non-Pallas JAX wrapper inside `qsa.py`:** Only **`8.69 ms`** (`get_hlo_stats`; `8.88 ms` Events DB) across 4 chunks (`2.2 ms/chunk` = `0.55%` of prefill; lines `:459`, `:2059`, `:2235`, `:465`, `:1473`, `:450`, `:449`) and **`0.2206 ms/step`** in decode (`2.65%` of decode; lines `:482`, `:479`, `:2059`, `:1982–1986`, `:2645–2658`).

### 4.2 Complete SparseCore Offload Audit (Zero QSA Kernel Offloads!)

| Phase (`rank0`, `Events` DB + `get_hlo_stats --include_nested=True`) | Source File | SparseCore Op(s) | Occurrences | SparseCore Self Time | Verdict |
|---|---|---|---:|---:|---|
| **`prefill_only`** (4 chunks + tail) | `models/qwen4_exp/layers/ple.py:199` | 5× `gather_offload_custom_fusion` (8K + 256) | `25` | **`101.636 ms`** (98.1%) | Layer-2 PLE N-gram (non-QSA) |
| **`prefill_only`** | `vllm/.../vocab_parallel_embedding.py:92` | `gather_offload_custom_fusion.28` | `4` | `0.465 ms` (0.45%) | Token embedding |
| **`prefill_only`** | `layers/attention/qsa.py:189`, `:191` | `gather_offload_custom_fusion.42/.44` | `8` | `0.065 ms` (0.06%) | `cos_sin_cache[positions]` RoPE lookup *outside* `qsa_attention` (`16 µs/chunk`) |
| **`prefill_only`** | `layers/adapter/rotary_embedding.py:201` | `gather_offload_custom_fusion.40` | `4` | `0.034 ms` (0.03%) | RoPE lookup |
| **`prefill_only`** | `kernels/gdn/v3/metadata.py:173` + `copy.5974/5576` | `scatter_offload_custom_fusion.7/.9` + copy | `15` | `0.034 ms` (0.03%) | GDN metadata scatter |
| **`prefill_only`** | **`kernels/qsa.py`** | **NONE** | **`0`** | **`0.000 ms`** | **ZERO SparseCore offloads (down from `51,774` ops / `~825 ms` in Iter 5B!)** |
| **`decode_only`** (5 steps on `rank0`) | `kernels/gdn/v3/metadata.py:173` + `copy.2844` | `scatter_offload_custom_fusion.7/.9` + copy | `15` | `0.030 ms` (`6.0 µs/step`) | GDN metadata scatter |
| **`decode_only`** | **`kernels/qsa.py`** & **`layers/attention/qsa.py`** | **NONE** | **`0`** | **`0.000 ms`** | **ZERO SparseCore offloads (down from `6.77 ms` in Iter 1B!)** |

### 4.3 LLO Static Schedule & Zero-VMEM-Spill Verification (All 32 QSA LLO Ops in `prefill_only/rank0`)

All metrics below are **static, modelled schedule** properties from `xprof get_llo_static_analysis` (`semantics: "static_modelled_schedule"`):

| QSA Kernel Family | LLO Instances Checked | VMEM Footprint (`space=2`) | **VMEM Spills (`space=2`)** | SMEM Footprint (`space=3`) | SMEM Scalar Slots (`is_spill`, `space=3`) | **`static_spill_bundles` / `fill_bundles` / `sf_instrs`** | Peak Regs (`VREG / SREG / PREG / VMREG`) | Static Instrs (VLIW Bundles) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`qsa_prefill_fused`** | `7` (`.10`–`.19`) | `19.78–20.53 MiB` | **`0 B (0 allocs)`** | `2.5–2.6 KiB` | `28–104 B` (7–26 × 4 B) | **`0 / 0 / 0`** | `64 / 21–27 / 7–8 / 14` | `5,322–5,509` (`4,379` bundles; `5.97%` mean util) |
| **`qsa_decode_fused`** | `8` (`.10`–`.19`) | `1.96 MiB` | **`0 B (0 allocs)`** | `195–240 KiB` | `76–80 B` (19–20 × 4 B) | **`0 / 0 / 0`** | `55 / 22 / 8 / 7` | `1,753–1,773` (`3,260` bundles; `6.20%` mean util) |
| **`qsa_write_index_pool_prefill`** | `2` (`.10`, `.12`) | `384 KiB` | **`0 B (0 allocs)`** | `76.5–160.5 KiB` | `0–8 B` (0–2 × 4 B) | **`0 / 0 / 0`** | `45 / 23 / 6 / 9` | `861` |
| **`qsa_write_index_pool_small`** | `2` (`.10`, `.12`) | `128–160 KiB` | **`0 B (0 allocs)`** | `65.5 KiB` | **`0 B`** | **`0 / 0 / 0`** | `37 / 14 / 6 / 9` | `432` |
| **`qsa_extract_pooled_keys_split`** | `6` (`.10`–`.19`) | `1.16 MiB` | **`0 B (0 allocs)`** | `1.5 KiB` | **`0 B`** | **`0 / 0 / 0`** | `9 / 19 / 7 / 0` | `311` |
| **`qsa_gather_prior_raw`** | `7` (`.10`–`.19`) | `28 KiB` | **`0 B (0 allocs)`** | `68.5–96.5 KiB` | `20 B` (5 × 4 B) | **`0 / 0 / 0`** | `2 / 18 / 7 / 0` | `308` |

- **Verdict:** **ZERO VMEM spills (`0 B` in `space=2`, `0` static spill bundles, `0` static fill bundles, `0` spill/fill instructions)** across all 32 compiled QSA LLO modules! Peak VREG usage stays cleanly at or below the 64-VREG hardware file (`VREG=64` in `qsa_prefill_fused`, `VREG=55` in `qsa_decode_fused`).

---

## 5. Complete Subsystem Breakdown: 32K Prefill & 32K Decode (`Iter 1B` → `Iter 5B` → `Iter 6`)

### 5.1 32K Prefill Per-Chunk Breakdown (`rank0` `TPU:0`, Reconciled 99.98% to `get_hlo_stats`)

| Prefill Subsystem | Iter 6 Chunk 0 (`0..8K`) | Iter 6 Chunk 1 (`8K..16K`) | **Iter 6 Chunk 2 (`16K..24K`)** | Iter 5B Chunk 2 | Iter 1B Chunk 2 | Iter 6 Chunk 3 (`24K..32K`) | **Iter 6 4-Chunk Sum (% 4C)** | Iter 5B 4-Chunk Sum | Iter 6 Tail 256 | Roofline SoL (32K EP=1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Pallas QSA (`qsa.py` all kernels + wrapper)** | `33.19 ms` | `82.26 ms` | **`131.55 ms`** | `893.91 ms` | `2,572.64 ms` | `180.51 ms` | **`427.21 ms` (26.77%)** *(Events: `427.51`)* | `3,110.84 ms` (71.6%) | `7.24 ms` | **`35.98 ms`** |
| — *of which `qsa_prefill_fused`* | *`30.33 ms`* | *`79.44 ms`* | *`128.59 ms`* | — | — | *`177.50 ms`* | *`415.75 ms` (26.06%)* | — | *`6.36 ms`* | — |
| — *of which `write_index` + `extract_pk` + `gather_prior` + wrapper* | *`2.86 ms`* | *`2.82 ms`* | *`2.96 ms`* | — | — | *`3.01 ms`* | *`11.46 ms` (0.72%)* | — | *`0.88 ms`* | — |
| **2. Hyper-Connections (`hyperconnection.py`, unsharded)** | `94.09 ms` | `94.00 ms` | **`94.06 ms`** | `93.60 ms` | `93.52 ms` | `94.01 ms` | **`376.16 ms` (23.57%)** | `374.35 ms` (8.6%) | `6.28 ms` | `86.0 ms` *(HCSP: `21.5`)* |
| **3. MoE + Router (`moe.py` + `router.py`, EP=1)** | `46.74 ms` | `44.37 ms` | **`44.27 ms`** | `41.83 ms` | `43.98 ms` | `44.25 ms` | **`179.64 ms` (11.26%)** | `169.40 ms` (3.9%) | `4.16 ms` | `135.2 ms` *(EP4: `68`)* |
| **4. Wasted Dense `rpa_v3` (`RPAm`, `layers/attention/qsa.py:174`)** | `11.21 ms` | `30.13 ms` | **`49.05 ms`** | `48.87 ms` | `48.47 ms` | `67.98 ms` | **`158.38 ms` (9.93%)** | `157.64 ms` (3.6%) | `2.86 ms` | **`0.00 ms`** *(discarded!)* |
| **5. Other (dense proj `92.2`, copies `20.0`, norms, misc)** | `35.16 ms` | `35.14 ms` | **`35.10 ms`** | `56.09 ms` | `~55 ms` | `35.10 ms` | **`140.50 ms` (8.80%)** | `214.35 ms` (4.9%) | `3.35 ms` | — |
| **6. Collectives (81 TP `all-reduce`/chunk = 324 AR)** | `31.58 ms` | `31.65 ms` | **`31.65 ms`** | `33.68 ms` | `32.37 ms` | `31.62 ms` | **`126.51 ms` (7.93%)** | `133.75 ms` (3.1%) | `1.58 ms` | `91.9 ms` *(ICI floor)* |
| **7. Layer-2 PLE N-Gram (`ple.py:199` 5× SC + `:217`)** | `25.76 ms` | `25.83 ms` | **`25.81 ms`** | `25.67 ms` | `25.68 ms` | `25.83 ms` | **`103.23 ms` (6.47%)** | `102.61 ms` (2.4%) | `0.75 ms` | **`0.79 ms`** |
| **8. GDN Linear Attention (30 layers)** | `20.49 ms` | `20.60 ms` | **`20.60 ms`** | `20.57 ms` | `20.59 ms` | `20.60 ms` | **`82.29 ms` (5.16%)** | `82.19 ms` (1.9%) | `0.79 ms` | **`79.9 ms`** *(97% SoL!)* |
| **9. Layer-2 `ple_state.py` (`fori_loop` `dynamic_slice`)** | `0.44 ms` | `0.44 ms` | **`0.44 ms`** | `0.44 ms` | `3.00 ms` | `0.44 ms` | **`1.77 ms` (0.11%)** | `1.77 ms` (0.04%) | `0.39 ms` | `~0.1 ms` |
| **Active Device Self-Time Total (`Events` / `get_hlo_stats`)** | **`298.66 ms`** | **`364.43 ms`** | **`432.54 ms`** | `1,214.67 ms` | — | **`500.34 ms`** | **`1,595.68 ms`** *(Events: `1,595.97`)* | `4,338.61 ms` | **`27.41 ms`** | **`384.65 ms`** |
| **Wall Clock (`XLA Modules` `rank3` unskewed / `rank0` raw)** | **`298.91 / 323.80`** | **`364.56`** | **`432.62`** | `1,216.63` | `2,801.93` | **`500.40`** | **`1,596.47 / 1,621.39 ms`** | `4,347.17 ms` | **`27.53 ms`** | **`384.65 ms`** |

- **Inside Prefill Hyper-Connections (`376.16 ms` = `23.57%`):** `hyperconnection.py:227` (`136.64 ms`, `convolution fusion`), `:98` (`63.40 ms`, `loop fusion`), `:94` (`53.03 ms`, `loop fusion`), `:224` (`30.27 ms`), `:252` (`28.12 ms`), `:232` (`27.02 ms` loop fusion + `19.12 ms` data formatting), `:249` (`17.54 ms`). Completely invariant across all 4 chunks (`94.0 ms/chunk`) because it runs full unsharded `[8192, 8192]` 4-stream projections on every TP rank!
- **Inside Prefill MoE (`179.64 ms` = `11.26%`):** `routing_gmm` `118.06 ms`, `output_reduce` `33.75 ms`, `moe.py:208` glue `12.71 ms`, `router.py` `10.34 ms`, `input_pack` `4.76 ms`.

### 5.2 32K Decode Per-Step Breakdown (`rank0` `pid=8020479677293003590`, 5-Step Average per TC)

| Decode Subsystem | Iter 1B Decode (`ms/step`, %) | Iter 5B Decode (`ms/step`, %) | **Iter 6 Decode (`ms/step`, % of `8.309 ms`)** | Delta (`6 − 5B`) | Speedup vs 1B / 5B | Roofline SoL (`c=1, 32K`) |
|---|---:|---:|---:|---:|---:|---:|
| **1. `hyperconnection.py` (unsharded 4-stream)** | `1.890 ms` (13.3%) | `2.006 ms` (19.7%) | **`1.9466 ms` (23.43%)** | `-0.060 ms` | `0.97× / 1.03×` | **`0.124 ms`** (`15.7×` gap!) |
| **2. Other (copies `0.881`, dense proj `0.455`, norms, misc)** | `2.047 ms` (14.4%) | `1.867 ms` (18.3%) | **`1.7518 ms` (21.08%)** | `-0.115 ms` | `1.17× / 1.07×` | — |
| — *of which `empty in trace` HBM copies (`copy.1845` `0.180` + misc)* | — | *`1.152 ms`* | *`0.6713 ms` copies + `0.2100 ms` async DMA = `0.8813 ms` (10.61%)* | — | — | `~0.00 ms` |
| **3. MoE + Router (`moe.py` + `router.py`)** | `1.691 ms` (11.9%) | `1.615 ms` (15.8%) | **`1.6911 ms` (20.35%)** (`gmm` `0.362` + glue `1.329`) | `+0.076 ms` | `1.00× / 0.96×` | **`~0.24 ms`** (`7.0×` gap!) |
| **4. Pallas QSA (`qsa.py` all kernels + wrapper)** | `4.338 ms` (30.6%) | `3.042 ms` (29.8%) | **`1.2244 ms` (14.74%)** (`qsa_decode_fused` `0.867`) | **`-1.817 ms`** | **`3.54× / 2.48×`** | `~0.012 ms` delta |
| **5. Collectives (81 TP `all-reduce`, `bf16[16,2048]`)** | `0.574 ms` (4.0%) | `0.564 ms` (5.5%) | **`0.5513 ms` (6.63%)** (`6.81 µs/AR`) | `-0.013 ms` | `1.04× / 1.02×` | `0.331 ms` |
| **6. GDN Linear Attention (30 layers)** | `0.351 ms` (2.5%) | `0.337 ms` (3.3%) | **`0.3640 ms` (4.38%)** | `+0.027 ms` | `0.96× / 0.93×` | `0.316 ms` *(near SoL)* |
| **7. Layer-2 `ple_state.py` (`while.56` `fori_loop`)** | **`2.870 ms` (20.2%)** | `0.339 ms` (3.3%) | **`0.3254 ms` (3.92%)** | `-0.014 ms` | **`8.82× / 1.04×`** | `~0.02 ms` |
| **8. Wasted Dense `rpa_v3` (`RPAd` `0.263` + `RPAm` `0.011` + wrap)** | `0.269 ms` (1.9%) | `0.257 ms` (2.5%) | **`0.3089 ms` (3.72%)** | `+0.052 ms` | `0.87× / 0.83×` | **`0.000 ms`** *(discarded!)* |
| **9. Layer-2 PLE N-Gram (`ple.py:199`)** | `0.160 ms` (1.1%) | `0.147 ms` (1.4%) | **`0.1458 ms` (1.75%)** | `-0.001 ms` | `1.10× / 1.00×` | — |
| **Total Self Time (`get_hlo_stats` / TC-step)** | `14.189 ms` | `10.196 ms` | **`8.3093 ms`** | **`-1.887 ms`** | **`1.71× / 1.23×`** | — |
| **Measured Forward Wall (`XLA Modules` `TPU:0`)** | **`14.30 ms`** | **`10.308 ms`** | **`8.4323 ms`** *(+`0.190 ms` runner = `8.62 ms`)* | **`-1.876 ms`** | **`1.70× / 1.22×`** | **`1.047 ms`** |

- **Exact Accounting of the `-1.887 ms/step` Decode Win (`Iter 5B` → `Iter 6`):** Pallas QSA saved **`-1.817 ms/step`** (`3.042 → 1.224 ms/step`, **96.3% of the entire step reduction**!), while Hyper-Connections + copies saved `-0.175 ms` and minor MoE/RPA/GDN variance added `+0.105 ms`.
- **Inside Decode Hyper-Connections (`1.9466 ms/step` = `23.43%`, NEW `#1` Decode Bottleneck):** Fragmented across ~1,100 tiny unsharded ops over `[16, 8192]` per step — `:232` data formatting `0.271 ms` + reduce `0.155 ms`, `:227` conv fusion `0.217 ms`, `:224` conv fusion `0.195 ms`, `:94` reduce `0.181 ms` + copy `0.158 ms` + loop `0.109 ms`, `:98` loop `0.167 ms`, `:248` copy `0.133 ms`, `:252` loop `0.114 ms`, `:96` broadcast `0.100 ms`, `:249` conv `0.068 ms`.
- **Inside Decode MoE (`1.6911 ms/step` = `20.35%`, `#2` Decode Bottleneck):** `routing_gmm` is only **`0.3624 ms`** (21.4% of MoE!), while **78.6% (`1.3287 ms/step`) is pure glue**: `router.py:39` (`0.5329 ms`) + `moe.py:208` dispatch/padding glue (`0.5197 ms`) + `output_reduce` (`0.0858 ms`) + `router.py:38` (`0.0766 ms`) + `input_pack` (`0.0543 ms`) + `router.py:77` (`0.0372 ms`) + `qwen2_moe.py:123` (`0.0221 ms`)!
- **`copy.1845` Remains `#1` Individual Decode Op (`0.1800 ms/step` = `2.17%`):** Identical to Iter 5B's `copy.2875`, `copy.1845 = bf16[1048576,64]{1,0:T(8,128)(2,1)} copy(param.186)` copies the entire **134.2 MB PLE N-gram table** (`{0,1} → {1,0}`) @ `694.4 GB/s` every decode step just to gather 16 rows!

---

## 6. Deterministic Roofline-Gap Attribution (`sol_analyzer --e2e_gaps`)

Saved to [`iter6_32k/sol/sol_e2e_gaps.json`](file://~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/tpu-diagnostics/iter6_32k/sol/sol_e2e_gaps.json) (`v5p=2x2x1`, `TP4xDP1·EP1xETP4`, BF16, `isl=32768`, `osl=64`, `chunk_budget=8192`, auto-aligned `c=16` for 16-tok decode bucket):

- **Modelled Coverage & Ceilings:** `coverage_pct = 25.2%` (**up 6.6×** from `3.84%` in Iter 1B!), `predicted_e2e_tps = 42.9 tok/s` (up from `25.4 tok/s`), `current_config_sol_tps = 179.0 tok/s` (`achieved_pct_current_sol = 23.9%`, up from `4.2%`), `target_sol_tps = 449.0 tok/s` (`achieved_pct_target_sol = 9.5%`, up from `1.8%`).
- **`stopping_signal`:** `continue_recommended = true`, `low_coverage_guard = true` (because `sol_analyzer` does not analytically model Hyper-Connections, Pallas QSA `conditional.47`, or Layer-2 PLE — `unmodeled_upper_bound_pct = 74.8%`, led by `ovh_unmodeled` `47.93%` = Hyper-Connections + QSA, `ovh_runtime` `18.16%` = PLE SC gather + HC `to_copy` + MoE glue, and `ovh_impl_coll` `8.64%` = TP `all-reduce`), `top_actionable_gap_key = "moe_gate_up"` (`5.69%`, `route: "kernel"`).
- **Top Modeled `e2e_biggest_gaps`:** `#1` `moe_gate_up` (`19.65 ms` / `5.69%`, `kernel`), `#2` `attn_prefill` (`RPAm`, `15.97 ms` / `4.62%`, `kernel`), `#3` `gdn_prefill` (`13.76 ms` / `3.98%`, `kernel`), `#4` `gdn_in_proj` (`3.55 ms` / `1.03%`), `#5` `attn_o_proj` (`2.41 ms` / `0.70%`).

---

## 7. Ranked Next Bottleneck Levers (Prefill & Decode)

### 7.1 32K Prefill Ranked Levers (`prefill_only`, 4-Chunk Self = `1,595.68 ms`)

| Rank | Kind | Target / Trace Name | Share % (4C) | Measured Cost (4C) | Roofline / % Peak | Next Actionable Step |
|---:|---|---|---:|---|---|---|
| **1** | `kernel-block` | **`qsa_prefill_fused`** (`qsa.py`, `415.75 ms` + `11.46 ms` helpers/wrap; linear `+49.1 ms/chunk` indexer slope: `30.3 / 79.4 / 128.6 / 177.5 ms`) | **26.77%** | `427.21 ms` | `35.98 ms` 10L QSA SoL (`11.9×` gap) | Optimize Phase-1 in-kernel indexer inside `qsa_prefill_fused` (bigger query tile / coarser block scoring / FP8 or hierarchical two-stage block index) to flatten the `+4.91 ms/layer` per +8K KV slope. |
| **2** | `sharding-overhead` | **Unsharded 4-stream Hyper-Connections** (`hyperconnection.py`, `[8192, 8192]` replicated on all 4 TP ranks) | **23.57%** | `376.16 ms` (`94.0 ms/chunk`) | `86.0 ms` EP1 / `21.5 ms` HCSP SoL (`17.5×` gap) | **#1 Cross-Phase Target:** Fuse 4-stream HC mix/norm/combine in a Pallas VMEM kernel AND/OR enable `--enable-hc-sp` (sequence-parallel HC without redundant `all-gather`s) — cuts BOTH prefill (`-280..350 ms`) and decode (`-1.5+ ms/step`)! |
| **3** | `kernel-block` | **MoE + Router (`EP=1`)** (`routing_gmm` `118.1` + `output_reduce` `33.7` + glue `23.1` + `input_pack` `4.8 ms`) | **11.26%** | `179.64 ms` (`44.9 ms/chunk`) | `135.2 ms` EP1 / `68 ms` EP4 SoL | Enable `EP=4` (once HCSP + QSA bring prefill low enough for EP=4 weight/FLOP win) and trim `moe.py` / `router.py` dispatch glue. |
| **4** | `kernel-block` | **Wasted Dense `rpa_v3`** (`RPAm-p_544-bq_256_128-bkv_1088_544.10`, `layers/attention/qsa.py:174`, **100% discarded** on sparse tokens!) | **9.93%** | `158.38 ms` (`11.2+30.1+49.1+68.0 ms`) | **`0.00 ms` SoL** (**41.2% of full-model SoL!**) | **Highest-ROI Immediate Code-Arm Fix:** Replace unconditional `dense_attn` on sparse chunks with a lightweight paged KV-cache write + gate `rpa_v3` on `jnp.any(~sparse)` — reclaims `~150 ms` (~9.5% of 32K prefill, `>2.5 s` at 128K!) AND `~0.28 ms/step` decode immediately! |
| **5** | `exposed-collective` | **324 Synchronous TP `all-reduce`** (`bf16[8192,2048]`, `81/chunk`) | **7.93%** | `126.51 ms` (`31.6 ms/chunk`, `390.5 µs/AR`) | `91.9 ms` ICI floor (`72.6%` of floor) | Overlap TP `all-reduce` with adjacent projections/HC where graph allows; keep TP=4 for low-latency decode. |
| **6** | `kernel-block` | **Layer-2 PLE N-Gram 5× SparseCore Gather** (`gather_offload_async_done.5`, `ple.py:199` @ `3.2–4.4 GB/s`) | **6.47%** | `103.23 ms` (`25.8 ms/chunk`) | `0.79 ms` SoL (`0.25%` peak HBM BW!) | Coalesce/deduplicate N-gram IDs or pack/shard PLE tables (and fix `copy.1845` layout) to lift gather BW above `3.2 GB/s` — reclaims up to `~100 ms` (6.3% of 32K prefill!). |
| **7** | `kernel-block` | **GDN Linear Attention (30 layers)** (`fused_conv1d_gdn_per_seq_b1_c64.30`) | **5.16%** | `82.29 ms` (`20.6 ms/chunk`) | `79.9 ms` SoL (**97% of SoL**) | Already at hardware roofline; no action needed. |

### 7.2 32K Decode Ranked Levers (`decode_only`, Steady Self = `8.3093 ms/step`)

| Rank | Kind | Target / Trace Name | Share % | Measured Cost (`/step`) | Roofline / % Peak | Next Actionable Step |
|---:|---|---|---:|---|---|---|
| **1** | `sharding-overhead` | **Unsharded 4-stream Hyper-Connections** (`hyperconnection.py`, ~1,100 unfused ops on `[16, 8192]`) | **23.43%** | **`1.9466 ms`** | `0.124 ms` SoL (`15.7×` gap!) | **#1 Decode Target:** Fuse 4-stream HC mix/RMSNorm/combine into a single Pallas VMEM kernel (reclaims `~1.5–1.7 ms/step` in decode AND `~280+ ms` in prefill!). |
| **2** | `other` | **MoE Router & Dispatch Glue** (`router.py` `0.647 ms` + `moe.py:208` glue `0.520 ms` + `output_reduce` `0.086` + `input_pack` `0.054` vs `routing_gmm` `0.362 ms`) | **20.35%** | **`1.6911 ms`** (`78.6%` non-GMM glue!) | `~0.24 ms` SoL (`7.0×` gap!) | Fuse router `softmax_topk` + MoE token-permutation/dispatch glue into Pallas/compact XLA and avoid unnecessary 16-token bucket work for `c=1` (`~1.0+ ms/step` headroom). |
| **3** | `kernel-block` | **Pallas QSA Decode** (`qsa_decode_fused.13` `0.867 ms` + `qsa_gather_prior_raw` `0.100 ms` + `qsa_write_index_pool_small` `0.037 ms` + wrapper `0.221 ms`) | **14.74%** | **`1.2244 ms`** *(down 2.48× vs 5B!)* | `~0.012 ms` 1K→32K delta | Trim `0.221 ms` JAX wrapper + `qsa_gather_prior_raw`/`qsa_write_index_pool_small` (`0.137 ms`) by fusing into `qsa_decode_fused` or skipping when `c=1` (`~0.35 ms/step` headroom); lower priority than HC & MoE glue! |
| **4** | `other` | **Unattributed HBM Layout Copies (`0.671 ms`) + Async VMEM Copies (`0.210 ms`)** — led by **`#1` single decode op `copy.1845` (`0.180 ms`, 134 MB PLE table `{0,1}→{1,0}` @ `694 GB/s`)** | **10.61%** | **`0.8813 ms`** (`copy.1845`: `0.180 ms`) | `copy.1845`: `50.2%` HBM peak (`0.00 ms` SoL) | Pre-pack `Arg_102.1` (`bf16[1048576,64]`) in `{1,0:T(8,128)(2,1)}` at load time (`-0.180 ms/step` free win!) and audit 222 small `copy.*` ops (`0.49 ms`). |
| **5** | `exposed-collective` | **81 Synchronous TP `all-reduce`** (`bf16[16,2048]`, `6.81 µs/AR`) | **6.63%** | **`0.5513 ms`** | `0.331 ms` ICI floor | Keep TP=4 for low-latency decode; collective cost is near latency floor. |
| **6** | `kernel-block` | **GDN Linear Attention (30L)** (`fused_conv1d_gdn_batched_b4_c1.30` + `per_seq`) | **4.38%** | **`0.3640 ms`** | `0.316 ms` SoL (`87%` SoL) | Near roofline; low priority. |
| **7** | `kernel-block` | **Residual Layer-2 `ple_state.py`** (`while.56`, 16-iter 4×-unrolled `fori_loop` over 64 seq slots × 152 tok) | **3.92%** | **`0.3254 ms`** *(down 8.82× vs 1B!)* | `~0.02 ms` | Optional minor follow-up: slice only 48 tokens (instead of 152) and cap loop to active seqs (`~0.25 ms/step` headroom). |
| **8** | `kernel-block` | **Wasted Dense `rpa_v3`** (`RPAd-p_544-bq_1_1-bkv_16864_16864.10`, 100% discarded!) | **3.72%** | **`0.3089 ms`** | **`0.000 ms` SoL** | Same code-arm fix as Prefill Lever #4: replace dense `rpa_v3` on sparse tokens with lightweight KV write (`-0.28 ms/step` decode + `-150 ms` prefill!). |
| **9** | `kernel-block` | **Layer-2 PLE N-Gram (`ple.py:199`)** | **1.75%** | **`0.1458 ms`** | — | Addressed alongside PLE prefill layout/packing work. |

*(Note on `source_file` tracing: Pallas QSA custom calls are traced directly to `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py` via `patches/tpu_pallas_qsa.patch` + HLO stack frames, and `ple_state.py` via `patches/ple_state_dynamic_slice.patch`. Non-QSA container-image custom calls — `RPAm`, `RPAd`, `routing_gmm`, `output_reduce`, `input_pack`, `fused_conv1d_gdn_*` — omit `source_file` in `profiling-result.json` because no live server was supplied for `introspect_kernel.py` container extraction.)*

---

## 8. Top-30 HLO Operations & Verbatim Custom-Call Shapes

### 8.1 32K Prefill Top-30 HLO Ops (`pid=11486404134617117142`, All 4 Chunks per TC)

| # | Trace Name | HLO Op | Category | Self % | Self ms (4C) | Occ/Unit | Per-Call (µs) | HBM BW (GB/s) | Fusion | Fused With | Source (`file:line`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `qsa_prefill_fused.13` | `custom-call` | custom-call | 2.61% | 41.6035 | 4.0 | 10400.88 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` |
| 2 | `qsa_prefill_fused.12` | `custom-call` | custom-call | 2.61% | 41.5909 | 4.0 | 10397.73 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` |
| 3 | `qsa_prefill_fused.15` | `custom-call` | custom-call | 2.61% | 41.5854 | 4.0 | 10396.36 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` |
| 4 | `qsa_prefill_fused.11` | `custom-call` | custom-call | 2.61% | 41.5780 | 4.0 | 10394.49 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` |
| 5 | `qsa_prefill_fused.16` | `custom-call` | custom-call | 2.61% | 41.5768 | 4.0 | 10394.20 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` |
| 6 | `qsa_prefill_fused.19` | `custom-call` | custom-call | 2.61% | 41.5751 | 4.0 | 10393.76 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` |
| 7 | `qsa_prefill_fused.10` | `custom-call` | custom-call | 2.60% | 41.5673 | 4.0 | 10391.81 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` |
| 8 | `qsa_prefill_fused.17` | `custom-call` | custom-call | 2.60% | 41.5660 | 4.0 | 10391.50 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` |
| 9 | `qsa_prefill_fused.14` | `custom-call` | custom-call | 2.60% | 41.5566 | 4.0 | 10389.15 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` |
| 10 | `qsa_prefill_fused.18` | `custom-call` | custom-call | 2.60% | 41.5512 | 4.0 | 10387.81 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` |
| 11 | `gather_offload_async_done.5` | `call-done` | async-done | 1.24% | 19.7967 | 4.0 | 4949.17 | 3.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:199:0` |
| 12 | `gather_offload_async_done.2` | `call-done` | async-done | 1.21% | 19.3737 | 4.0 | 4843.43 | 3.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:199:0` |
| 13 | `gather_offload_async_done.3` | `call-done` | async-done | 1.21% | 19.3098 | 4.0 | 4827.45 | 3.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:199:0` |
| 14 | `gather_offload_async_done.1` | `call-done` | async-done | 1.20% | 19.1771 | 4.0 | 4794.28 | 3.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:199:0` |
| 15 | `RPAm-p_544-bq_256_128-bkv_1088_544.17` | `custom-call` | custom-call | 0.98% | 15.6014 | 4.0 | 3900.34 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 16 | `RPAm-p_544-bq_256_128-bkv_1088_544.16` | `custom-call` | custom-call | 0.98% | 15.6014 | 4.0 | 3900.34 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 17 | `RPAm-p_544-bq_256_128-bkv_1088_544.10` | `custom-call` | custom-call | 0.98% | 15.6013 | 4.0 | 3900.32 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 18 | `RPAm-p_544-bq_256_128-bkv_1088_544.12` | `custom-call` | custom-call | 0.98% | 15.6011 | 4.0 | 3900.28 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 19 | `RPAm-p_544-bq_256_128-bkv_1088_544.18` | `custom-call` | custom-call | 0.98% | 15.6010 | 4.0 | 3900.25 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 20 | `RPAm-p_544-bq_256_128-bkv_1088_544.13` | `custom-call` | custom-call | 0.98% | 15.6009 | 4.0 | 3900.22 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 21 | `RPAm-p_544-bq_256_128-bkv_1088_544.19` | `custom-call` | custom-call | 0.98% | 15.6009 | 4.0 | 3900.21 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 22 | `RPAm-p_544-bq_256_128-bkv_1088_544.11` | `custom-call` | custom-call | 0.98% | 15.6008 | 4.0 | 3900.21 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 23 | `RPAm-p_544-bq_256_128-bkv_1088_544.14` | `custom-call` | custom-call | 0.98% | 15.6008 | 4.0 | 3900.21 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 24 | `RPAm-p_544-bq_256_128-bkv_1088_544.15` | `custom-call` | custom-call | 0.98% | 15.6004 | 4.0 | 3900.10 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 25 | `gather_offload_async_done.4` | `call-done` | async-done | 0.90% | 14.3157 | 4.0 | 3578.93 | 4.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:199:0` |
| 26 | `routing_gmm-local-local-g256-m65536-k2048-k2128-n2048-tm256-tk2128-tn2048.40.rows_hbm` | `custom-call` | custom-call | 0.32% | 5.1294 | 4.0 | 1282.36 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` |
| 27 | `all-reduce.82` | `all-reduce` | all-reduce | 0.26% | 4.1600 | 4.0 | 1039.99 | 60.1 | `null` | — | `vllm_torchtpu/compilation/tpu_compiler.py:902:0` |
| 28 | `distributed_all_reduce.429` | `all-reduce` | all-reduce | 0.23% | 3.6381 | 4.0 | 909.53 | 34.4 | `null` | — | `vllm_torchtpu/compilation/tpu_compiler.py:902:0` |
| 29 | `routing_gmm-local-local-g256-m65536-k2048-k2128-n2048-tm256-tk2128-tn2048.47.rows_hbm` | `custom-call` | custom-call | 0.21% | 3.3167 | 4.0 | 829.17 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` |
| 30 | `routing_gmm-local-local-g256-m65536-k2048-k2128-n2048-tm256-tk2128-tn2048.48.rows_hbm` | `custom-call` | custom-call | 0.21% | 3.3069 | 4.0 | 826.71 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` |

#### Distinct Custom-Call Shapes & Layouts — 8,192-Token Prefill (`pid=11486404134617117142`)

| Custom Call Trace Name | Per-Call (µs) | Source Dispatcher | Operands (verbatim `dtype[dims]{layout}`) | Outputs (verbatim `dtype[dims]{layout}`) |
|---|---:|---|---|---|
| `qsa_prefill_fused.10` | 10391.81 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `s32[244]{0:T(256)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[2]{0:T(128)S(1)}`; `s32[64,4,32,128]{3,2,1,0:T(8,128)}`; `s32[64,4,32,128]{3,2,1,0:T(8,128)S(1)}`; `bf16[64,4,128,128]{3,2,1,0:T(8,128)(2,1)}`; `bf16[64,4,128,256]{3,2,1,0:T(8,128)(2,1)S(1)}`; `bf16[4,128,128]{2,1,0:T(8,128)(2,1)S(1)}`; `bf16[16,128,128]{2,1,0:T(8,128)(2,1)S(1)}`; `bf16[244,128,128]{2,1,0:T(8,128)(2,1)}`; `bf16[16,128,128]{2,1,0:T(8,128)(2,1)S(1)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[64,4,128,256]{3,2,1,0:T(8,128)(2,1)}` |
| `qsa_write_index_pool_prefill.10` | 42.53 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:517:23` | `s32[64,244]{1,0:T(8,128)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[64]{0:T(128)S(1)}`; `bf16[8192,128]{1,0:T(8,128)(2,1)S(1)}`; `bf16[8192,128]{1,0:T(8,128)(2,1)S(1)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` |
| `qsa_extract_pooled_keys_split.10` | 16.70 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:747:26` | `s32[244]{0:T(256)}`; `s32[1]{0:T(128)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[244,128,128]{2,1,0:T(8,128)(2,1)}`; `bf16[16,16,8,128]{3,2,1,0:T(8,128)(2,1)}` |
| `qsa_gather_prior_raw.10` | 10.26 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `s32[64,244]{1,0:T(8,128)}`; `s32[65]{0:T(128)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[64,8,128]{2,1,0:T(8,128)(2,1)}` |
| `RPAm-p_544-bq_256_128-bkv_1088_544.10` | 3900.32 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `RPAd-p_544-bq_1_1-bkv_16864_16864.10` | 1.81 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `routing_gmm-local-local-g256-m65536-k2048-k2128-n2048-tm256-tk2128-tn2048.40.rows_hbm` | 1282.36 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[256]{0:T(256)}`; `s32[1]{0:T(128)}`; `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}`; `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`; `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`; `s32[65792]{0:T(1024)}`; `s32[65792]{0:T(1024)}` | `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `output_reduce-t_8192_k_8-h_2048.40` | 584.00 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[84480]{0:T(1024)}`; `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}` | `bf16[8192,2048]{1,0:T(8,128)(2,1)}` |
| `input_pack_b8192_d2048_t512.40.in_hbm_ref_x` | 29.77 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `bf16[8192,2048]{1,0:T(8,128)(2,1)}` | `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c64.30` | 512.77 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[8192,1,2048]{2,1,0:T(1,128)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.30` | 1.51 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)S(6)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `f32[8192,1,2048]{2,1,0:T(1,128)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

#### Distinct Custom-Call Shapes & Layouts — 256-Token Tail Prefill (`pid=6805928876480544518`)

| Custom Call Trace Name | Per-Call (µs) | Source Dispatcher | Operands (verbatim `dtype[dims]{layout}`) | Outputs (verbatim `dtype[dims]{layout}`) |
|---|---:|---|---|---|
| `qsa_prefill_fused.10` | 636.46 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `s32[244]{0:T(256)}`; `s32[2]{0:T(128)S(1)}`; `f32[2]{0:T(128)}`; `s32[2,4,32,128]{3,2,1,0:T(8,128)}`; `s32[2,4,32,128]{3,2,1,0:T(8,128)}`; `bf16[2,4,128,128]{3,2,1,0:T(8,128)(2,1)}`; `bf16[2,4,128,256]{3,2,1,0:T(8,128)(2,1)}`; `bf16[4,128,128]{2,1,0:T(8,128)(2,1)S(1)}`; `bf16[16,128,128]{2,1,0:T(8,128)(2,1)S(1)}`; `bf16[244,128,128]{2,1,0:T(8,128)(2,1)}`; `bf16[16,128,128]{2,1,0:T(8,128)(2,1)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[2,4,128,256]{3,2,1,0:T(8,128)(2,1)}` |
| `qsa_write_index_pool_prefill.10` | 7.34 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:517:23` | `s32[64,244]{1,0:T(8,128)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[2]{0:T(128)S(1)}`; `bf16[256,128]{1,0:T(8,128)(2,1)S(1)}`; `bf16[256,128]{1,0:T(8,128)(2,1)S(1)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` |
| `qsa_extract_pooled_keys_split.10` | 23.40 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:747:26` | `s32[244]{0:T(256)}`; `s32[1]{0:T(128)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[244,128,128]{2,1,0:T(8,128)(2,1)}`; `bf16[16,16,8,128]{3,2,1,0:T(8,128)(2,1)}` |
| `qsa_gather_prior_raw.19` | 9.91 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `s32[64,244]{1,0:T(8,128)}`; `s32[65]{0:T(128)S(1)}`; `s32[256]{0:T(256)S(1)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[64,8,128]{2,1,0:T(8,128)(2,1)}` |
| `RPAm-p_544-bq_128_128-bkv_1088_544.10` | 278.10 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,256,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[256,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,256,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `RPAd-p_544-bq_1_1-bkv_16864_16864.10` | 1.82 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,256,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[256,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,256,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `routing_gmm-local-local-g256-m2048-k2048-k2128-n2048-tm32-tk2128-tn2048.40.rows_hbm` | 70.40 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[256]{0:T(256)}`; `s32[1]{0:T(128)}`; `bf16[256,8,2,128]{3,2,1,0:T(2,128)(2,1)}`; `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`; `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`; `s32[2048]{0:T(1024)}`; `s32[2048]{0:T(1024)}` | `bf16[2048,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `output_reduce-t_256_k_8-h_2048.40` | 9.86 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[5120]{0:T(1024)}`; `bf16[2048,8,2,128]{3,2,1,0:T(2,128)(2,1)}` | `bf16[256,2048]{1,0:T(8,128)(2,1)}` |
| `input_pack_b256_d2048_t128.40.in_hbm_ref_x` | 2.19 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `bf16[256,2048]{1,0:T(8,128)(2,1)}` | `bf16[256,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c64.30` | 16.12 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)}`; `s32[256]{0:T(256)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[256]{0:T(256)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[256,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[256,1,128]{2,1,0:T(1,128)S(1)}`; `f32[256,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[256,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[256,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.30` | 2.24 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)S(6)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `f32[256,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[256,1,128]{2,1,0:T(1,128)S(1)}`; `f32[256,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[256,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[256,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

---

### 8.2 32K Decode Top-30 HLO Ops (`pid=8020479677293003590`, 5-Step Average per TC)

| # | Trace Name | HLO Op | Category | Self % | Self ms/Step | Occ/Unit | Per-Call (µs) | HBM BW (GB/s) | Fusion | Fused With | Source (`file:line`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `copy.1845` | `copy` | data formatting | 2.17% | 0.1800 | 1.0 | 180.02 | 694.4 | `null` | — | `empty in trace` |
| 2 | `while.56` | `while` | while | 1.44% | 0.1194 | 1.0 | 119.35 | 2.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:100:15` |
| 3 | `qsa_decode_fused.13` | `custom-call` | custom-call | 1.10% | 0.0918 | 1.0 | 91.77 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` |
| 4 | `qsa_decode_fused.11` | `custom-call` | custom-call | 1.10% | 0.0917 | 1.0 | 91.72 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` |
| 5 | `qsa_decode_fused.14` | `custom-call` | custom-call | 1.07% | 0.0890 | 1.0 | 88.98 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` |
| 6 | `qsa_decode_fused.15` | `custom-call` | custom-call | 1.06% | 0.0885 | 1.0 | 88.48 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` |
| 7 | `qsa_decode_fused.10` | `custom-call` | custom-call | 1.06% | 0.0881 | 1.0 | 88.10 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` |
| 8 | `qsa_decode_fused.12` | `custom-call` | custom-call | 1.06% | 0.0880 | 1.0 | 88.00 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` |
| 9 | `qsa_decode_fused.17` | `custom-call` | custom-call | 1.02% | 0.0847 | 1.0 | 84.72 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` |
| 10 | `qsa_decode_fused.16` | `custom-call` | custom-call | 1.00% | 0.0830 | 1.0 | 83.03 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` |
| 11 | `qsa_decode_fused.18` | `custom-call` | custom-call | 0.97% | 0.0810 | 1.0 | 81.01 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` |
| 12 | `qsa_decode_fused.19` | `custom-call` | custom-call | 0.97% | 0.0808 | 1.0 | 80.82 | 0.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` |
| 13 | `RPAd-p_544-bq_1_1-bkv_16864_16864.13` | `custom-call` | custom-call | 0.33% | 0.0275 | 1.0 | 27.51 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 14 | `RPAd-p_544-bq_1_1-bkv_16864_16864.12` | `custom-call` | custom-call | 0.33% | 0.0274 | 1.0 | 27.39 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 15 | `RPAd-p_544-bq_1_1-bkv_16864_16864.11` | `custom-call` | custom-call | 0.33% | 0.0274 | 1.0 | 27.37 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 16 | `RPAd-p_544-bq_1_1-bkv_16864_16864.17` | `custom-call` | custom-call | 0.31% | 0.0259 | 1.0 | 25.94 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 17 | `RPAd-p_544-bq_1_1-bkv_16864_16864.14` | `custom-call` | custom-call | 0.31% | 0.0259 | 1.0 | 25.88 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 18 | `RPAd-p_544-bq_1_1-bkv_16864_16864.16` | `custom-call` | custom-call | 0.31% | 0.0258 | 1.0 | 25.82 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 19 | `RPAd-p_544-bq_1_1-bkv_16864_16864.19` | `custom-call` | custom-call | 0.31% | 0.0258 | 1.0 | 25.80 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 20 | `RPAd-p_544-bq_1_1-bkv_16864_16864.18` | `custom-call` | custom-call | 0.31% | 0.0256 | 1.0 | 25.62 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 21 | `RPAd-p_544-bq_1_1-bkv_16864_16864.15` | `custom-call` | custom-call | 0.31% | 0.0256 | 1.0 | 25.61 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 22 | `RPAd-p_544-bq_1_1-bkv_16864_16864.10` | `custom-call` | custom-call | 0.31% | 0.0255 | 1.0 | 25.52 | 0.0 | `null` | — | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` |
| 23 | `dynamic-slice_dynamic-update-slice_fusion.8` | `fusion` | loop fusion | 0.30% | 0.0247 | 16.0 | 1.54 | 94.0 | `dynamic-slice_dynamic-update-slice_fusion.8` | dynamic-slice, dynamic-update-slice | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:98:19` |
| 24 | `dynamic-slice_dynamic-update-slice_fusion.11` | `fusion` | loop fusion | 0.29% | 0.0242 | 16.0 | 1.51 | 95.8 | `dynamic-slice_dynamic-update-slice_fusion.11` | dynamic-slice, dynamic-update-slice | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:98:19` |
| 25 | `dynamic-slice_dynamic-update-slice_fusion.10` | `fusion` | loop fusion | 0.29% | 0.0240 | 16.0 | 1.50 | 96.8 | `dynamic-slice_dynamic-update-slice_fusion.10` | dynamic-slice, dynamic-update-slice | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:98:19` |
| 26 | `dynamic-slice_dynamic-update-slice_fusion.9` | `fusion` | loop fusion | 0.29% | 0.0239 | 16.0 | 1.49 | 97.1 | `dynamic-slice_dynamic-update-slice_fusion.9` | dynamic-slice, dynamic-update-slice | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:98:19` |
| 27 | `copy.1810` | `copy` | data formatting | 0.23% | 0.0193 | 1.0 | 19.31 | 480.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:100:15` |
| 28 | `slice.928` | `slice` | slice | 0.20% | 0.0166 | 1.0 | 16.58 | 530.1 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:110:17` |
| 29 | `convert_multiply_fusion.161` | `fusion` | convolution fusion | 0.19% | 0.0156 | 1.0 | 15.64 | 1024.2 | `convert_multiply_fusion.161` | convert, convolution, fusion, multiply | `vllm_torchtpu/layers/adapter/quantization/unquantized.py:144:0` |
| 30 | `copy.1817` | `copy` | data formatting | 0.16% | 0.0132 | 1.0 | 13.25 | 663.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:110:17` |

#### Distinct Custom-Call Shapes & Layouts — 16-Token Decode Bucket (`pid=8020479677293003590`)

| Custom Call Trace Name | Per-Call (µs) | Source Dispatcher | Operands (verbatim `dtype[dims]{layout}`) | Outputs (verbatim `dtype[dims]{layout}`) |
|---|---:|---|---|---|
| `qsa_decode_fused.10` | 88.10 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `s32[64,244]{1,0:T(8,128)}`; `s32[16]{0:T(128)}`; `s32[16]{0:T(128)}`; `s32[16]{0:T(128)}`; `f32[2]{0:T(128)}`; `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[16,8,256]{2,1,0:T(8,128)(2,1)}`; `bf16[256,128]{1,0:T(8,128)(2,1)S(1)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[16,8,256]{2,1,0:T(8,128)(2,1)}` |
| `qsa_gather_prior_raw.19` | 9.99 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `s32[64,244]{1,0:T(8,128)}`; `s32[65]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[64,8,128]{2,1,0:T(8,128)(2,1)}` |
| `qsa_write_index_pool_small.10` | 3.69 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:570:23` | `s32[64,244]{1,0:T(8,128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[1]{0:T(128)}`; `bf16[16,128]{1,0:T(8,128)(2,1)S(1)}`; `bf16[16,128]{1,0:T(8,128)(2,1)S(1)}`; `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` | `bf16[3117120,1,2,256]{3,2,1,0:T(2,128)(2,1)}` |
| `RPAd-p_544-bq_1_1-bkv_16864_16864.10` | 25.52 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[16]{0:T(128)}`; `s32[3904]{0:T(1024)}`; `s32[17]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `RPAm-p_544-bq_8_8-bkv_1088_544.10` | 0.97 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[16]{0:T(128)}`; `s32[3904]{0:T(1024)}`; `s32[17]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.40.rows_hbm` | 8.92 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[256]{0:T(256)S(1)}`; `s32[1]{0:T(128)}`; `s32[128]{0:T(128)}`; `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)S(1)}`; `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`; `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`; `s32[128]{0:T(128)S(1)}`; `s32[128]{0:T(128)}` | `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `output_reduce-t_16_k_8-h_2048.40` | 2.10 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[768]{0:T(1024)}`; `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}` | `bf16[16,2048]{1,0:T(8,128)(2,1)}` |
| `input_pack_b16_d2048_t8.40.in_hbm_ref_x` | 1.32 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `bf16[16,2048]{1,0:T(8,128)(2,1)}` | `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.30` | 4.19 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)S(6)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `f32[16,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c16.30` | 1.80 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[16,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |

---

## 9. Saved Raw Tool Artifacts (`iter6_32k/`)

All raw XProf 2.24.4 outputs, 32 LLO spill/register/opcode/bundle-util JSONs, HLO graph viewer dumps, Events DB queries across all 4 ranks of both phases, and `sol_analyzer --e2e_gaps` output are saved under `~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/tpu-diagnostics/iter6_32k/`.
