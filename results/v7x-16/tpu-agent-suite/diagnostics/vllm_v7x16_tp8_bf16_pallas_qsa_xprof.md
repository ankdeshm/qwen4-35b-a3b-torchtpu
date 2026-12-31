# TPU XProf Diagnostics Report: `Qwen/Qwen4-35B-A3B` Post-Optimization (`tp8-ep8-bf16-pallas-qsa`) vs. Baseline on Cloud TPU v7x (`2x2x1`)

**Profiler version:** `xprof 2.24.4` (`<XPROF_VENV>/bin/python -m xprof.cli.xprof_cli`)  
**Run ID:** `<RUN_ID>` *(Note: request `run_id` `<RUN_ID>` had no run directory, and requested `report_path` escaped the run's artifacts root and was rejected per execution contract; all saved tool outputs and this report live under `~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/`.)*  
**Workload:** `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, 40 layers = 30 GDN + 10 QSA, 256 routed experts top-8, 4-stream Hyper-Connections, Layer-2 PLE N-gram table), BF16 weights + BF16 KV cache, **`TP=8, EP=8, --enable-hc-sp, --block-size 512, max_num_seqs=128`**, generalized Pallas QSA prefill + decode + mixed-batch + Layer-2 `ple_state` dynamic-slice, on a single 4-chip Cloud TPU v7x host (`2x2x1` = 4 chips / 8 TensorCores).

---

## 1. Executive Summary (Measured vs. Inferred)

### Measured Headline Findings (Before `baseline` vs. After `pallas-qsa_pallas_qsa_b512`)

1. **Steady-state step times and throughput (measured from `XLA Modules` on `rank0` `TPU:0` via Events DB, excluding Step-1 profiler-start `barrier-cores` skew):**
   - **`prefill_32k`** (`PREFILL_HEAVY`, 8,192 padded toks/step = 7,680–7,879 prefill + 3–4 decode toks, `4–5` reqs, `max_kv_len=32,961`): dropped **5.3×–6.8×** from **`1,701–2,138 ms/step`** (and trace buffer overflow after 2.2 steps) in `baseline` down to **`218.6–460.7 ms/step`** (**`321.5 ms/step`** mean across all 5 complete steps; `311.8 ms/step` active HLO self-time; **zero buffer drops**; XLA ops/core down **19.3×** from `1.10M` to `57.2K`). Inter-step host gap remains **~0.03 ms**.
   - **`decode_c256`** (`DECODE_ONLY`, sent `c=256`): **live batch doubled 2× from 64 → 128 seqs/step** (`avg_kv_len=593–597`) thanks to `EP=8` freeing `7.50 GiB/core` of MoE padding. Steady-state wall step time is **`23.16 ms/step`** (`22.32 ms` main 40-layer module + `0.84 ms` LM-head/sampler/metadata; `22.98 ms/step` active HLO self-time) vs. `14.23 ms/step` at 64 seqs in `baseline` → steady-state decode throughput rose **+22.9%** (`4,498 → 5,527 tok/s`), and `sol_analyzer --e2e_gaps` predicts **2.96× higher E2E throughput** (`1,175.3 → 3,482.2 tok/s`, **16.0%** of current-config SoL `21,809 tok/s` / **9.6%** of target SoL `36,171 tok/s`).
   - **`decode_c16`** (`DECODE_ONLY`, **16 reqs, 16 toks/step**, `avg_kv_len=538–542`): steady-state wall step time **regressed +17.7% (+1.30 ms/step)** from **`7.34 ms/step`** (`7.18 ms` main) in `baseline` to **`8.64 ms/step`** (`8.50 ms` main; `8.50 ms/step` active HLO self-time) because:
     1. **`EP=8` + `--enable-hc-sp` on `TP=8`** added **81 `all-gather`s (`+1.02 ms/step`) + 80 `topk_all_gather` custom calls (`+0.19 ms/step`)** while keeping **81 synchronous `all-reduce`s (`0.98 ms/step`)** at `B=16` (`2` tokens/rank) — pushing total collectives from `0.95 ms (13.2%)` to **`2.22 ms/step (26.2%)`** (`+1.27 ms/step`).
     2. **Layer-2 `ple_state.py` dynamic-slice** replaced `baseline`'s `52 us` `gather_fusion.23` with a **fixed-128-iteration `while.59` loop (`515 us/step`!)** even at `c=16`, doubling `ple_state.py` from `0.42 ms` → **`0.92 ms/step`** (`+0.51 ms/step`).
     3. These `+1.78 ms` regressions outweighed the `-0.41 ms` MoE compute win (`1.57 → 1.16 ms`) and `-0.40 ms` HC compute win (`1.26 → 0.86 ms`).

2. **Exact Before/After Scorecard on the Five `baseline` Baseline Bottlenecks (100% Measured):**

| # | `baseline` Baseline Bottleneck | `baseline` Measured Cost | `pallas-qsa_pallas_qsa_b512` Measured Cost | Verdict & Root Cause (Measured) |
|---|---|---:|---:|---|
| 1 | **Stock QSA prefill (`qsa.py` `while.639` + 53,885 SC gathers + XLA `sort`)** | **`90.68%`** (`~1,740–1,890 ms/step`; SC busy `2,213 ms`) | **`69.99%` total QSA (`218.3 ms/step` avg)** (`qsa_prefill_fused`: `165.6 ms` [53.1%]; `qsa_decode_fused`: `39.2 ms` [12.6%]; SC busy `135 ms`) | **MASSIVELY REDUCED (~8.5× faster QSA, 5.3×–6.8× E2E prefill), NOT YET CLOSED.** 53,885 QSA SparseCore gathers are 100% gone. Remaining cost: `qsa_prefill_fused` scales linearly `+8.15 ms/layer` per `+7.7K` KV (`64.6 → 310.8 ms` at 32K), and `qsa_decode_fused` wastes `~36 ms/step` scanning all `8,192` tokens for only `3–4` decode tokens! |
| 2 | **Decode QSA (`RPAd` in `decode_c256` / `decode_c16`)** | **`30.69%`** `c256` (`4.32 ms` @64s, `6.75 us/seq/L`); `15.34%` `c16` (`1.11 ms`) | **`35.81%`** `c256` (`8.23 ms` @128s, `6.43 us/seq/L`); `12.72%` `c16` (`1.08 ms`) + new **`qsa_gather_prior_raw` (`0.95 ms` / `4.1%` in `c256`)** | **NOT ELIMINATED FOR `kv_len < 2051` (REMAINS #1 DECODE BOTTLENECK).** Because `isl=512, osl=192` (`kv_len ~ 538–597 < 2051`), decode still dispatches to dense `RPAd-p_512-bq_1_1-bkv_16384_16384` (~2.4% of HBM SoL, `5.11 MiB` static LLO VREG spills), while `qsa_gather_prior_raw` adds `0.95 ms/step` unconditionally. Total QSA decode = **`41.2%` (`9.46 ms/step`)** in `c256`. |
| 3 | **`TP=8` MoE 2× weight zero-padding (`64→128`, `15.0 GiB/core`)** | **`19.25%`** `c256` (`2.71 ms` @64s; `routing_gmm` `2.10 ms`); `21.68%` `c16` (`1.57 ms`; `routing_gmm` `1.07 ms`); `15.0 GiB/core` | **`10.98%` compute** `c256` (`2.52 ms` @128s; `routing_gmm` **`1.75 ms`**); **`13.60%`** `c16` (`1.16 ms`; `routing_gmm` **`0.49 ms`**); **`7.5 GiB/core`** (+EP comm `1.57 ms` `c256` / `0.71 ms` `c16`) | **PADDING 100% ELIMINATED (`-7.5 GiB/core` = `-60 GiB/host`, enabling `2×` live batch `64→128`).** `routing_gmm` sped up **2.17×** (`c16`), **2.41×/tok** (`c256`), **6.58×** (`prefill_32k`). Tradeoff: `EP=8` on `TP=8` added `40` `all_gather`s + `80` `topk_all_gather`s (`+0.71 ms` `c16`, `+1.57 ms` `c256`). |
| 4 | **Layer-2 PLE `ple_state.py` `while.607` loop** | **`9.79%`** `c256` (`1.38 ms` @64s; `while.607` `1.25 ms`); `5.75%` `c16` (`0.42 ms`; `gather_fusion` `0.052 ms`) | **`13.56%`** `c256` (**`3.12 ms`** @128s: `while.218` `2.49 ms` + `while.219` `0.51 ms`); **`10.85%`** `c16` (**`0.92 ms`**: `while.59` `0.52 ms` + `while.58` `0.30 ms`) | **REGRESSED (WORSE THAN `baseline`).** The `ple_state` dynamic-slice patch replaced the `52 us` read `gather_fusion` with a **fixed-128-slot sequential `while` loop** (`jit(_read_ple_state_op)`, `ple_state.py:100`, `515 us/step` regardless of live batch size!) while leaving the `O(B)` write `while` loop (`jit(_write_ple_state_op)`, `ple_state.py:220`, `2.49 ms` at `B=128`) intact! |
| 5 | **Replicated 4-stream Hyper-Connections (`hyperconnection.py`)** | **`9.69%`** `c256` (`1.36 ms` @64s); **`17.42%`** `c16` (`1.26 ms`); `~53.9 ms/step` prefill (`27.0%` non-QSA) | **`5.73%`** `c256` (`1.32 ms` @128s); **`10.08%`** `c16` (`0.86 ms`); **`17.66 ms/step`** prefill (`5.66%` total, `18.9%` non-QSA) | **PARTIALLY ELIMINATED (HUGE PER-TOKEN WIN).** `--enable-hc-sp` cut HC compute **-32.1%** (`c16`), **-51.8%/tok** (`c256`), and **3.07×** (`prefill_32k`). Tradeoff: replaced `all-reduce` with `reduce-scatter` + `all-gather` (`40` HC-SP `all-gather`s = `0.49 ms` `c16`, `0.54 ms` `c256`, `5.88 ms` prefill). |

### Inferred Optimization Guidance (Highest-Impact Next Wave)
1. **Replace dense decode `RPAd-p_512-bq_1_1` + bypass unconditional `qsa_gather_prior_raw` (`40.0%` of `decode_c256`, `9.18 ms/step`, `22.0%` E2E SoL gap):** `RPAd` runs at ~2.4% of HBM roofline with `5.11 MiB` of static LLO VREG spills (`2,247` spill bundles). Deploying a spill-free Pallas decode attention kernel (or FP8 KV + `TP<=2` to remove 4× KV head replication) and gating `qsa_gather_prior_raw` (`0.95 ms/step`) on sparse sequences is the single largest decode and E2E lever.
2. **Vectorize Layer-2 `ple_state.py` (`13.6%` of `decode_c256` = `3.12 ms/step`, `10.9%` of `decode_c16` = `0.92 ms/step`):** Immediately eliminate both sequential XLA `while` loops (`ple_state.py:220` write `2.49 ms` + `ple_state.py:100` read `0.51 ms`) with vectorized Pallas paged-state kernels (or at minimum revert the regressed read loop back to `52 us` `gather_fusion` while vectorizing write).
3. **Shift sharding from `TP=8, DP=1, EP=8` to `TP=2, DP=4, EP=8` (+ FP8 weights/KV):** Cuts `TP=8`/HC-SP collectives (**`13.6%` / `3.14 ms`** in `c256`, **`26.2%` / `2.22 ms`** in `c16`, **`8.5%` / `26.5 ms`** in prefill), removes 4× QSA KV head replication (`H_kv=2`), cuts LM-head `all-gather` (`0.52 ms` in `c256`), and moves target SoL from `21,809` → **`36,171 tok/s`** (`+66%` ceiling).
4. **Fix `qsa_decode_fused` mixed-batch compaction & optimize `qsa_prefill_fused` (`65.7%` of `prefill_32k`, `204.8 ms/step`):**
   - Compacting sparse decode queries before `qsa_decode_fused` (instead of scanning all `8,192` mixed-batch tokens for `3–4` decode tokens) reclaims **`~36 ms/step` (`11.5%` of prefill)** with minimal code change.
   - Optimizing `qsa_prefill_fused`'s linear `+1.06 ms / 1K KV / layer` slope (20.5% crosslane rotate/combine ops in LLO) attacks the remaining `53.1%` (`165.6 ms/step` avg, `310.8 ms` at 32K) prefill bottleneck.

---

## 2. Trace Coverage, Load Balance & Hygiene

All three traces were captured cleanly on a single 4-chip Cloud TPU v7x host (`gke-tpu-node`, 8 TensorCores), with **8 `.xplane.pb` files (`rank0..rank7`)** each — **no duplicate unprefixed files** and **zero `Trace Buffers Dropped` warnings** (fixing both hygiene defects present in `baseline`'s `prefill_32k`). Even ranks (`rank0, rank2, rank4, rank6`) each record one dual-core chip (`/device:TPU:0`, `/device:TPU:1`, and 4 SparseCore planes); odd ranks (`rank1, rank3, rank5, rank7`) record `/host:CPU` (plus `/host:metadata` compiled LLO/HLO metadata on `decode_c16` `rank1` and `rank5`, explaining their `82 MB` and `177 MB` file sizes).

| Trace | Files | Devices with XLA Ops | XLA Op Occurrences per Core (excl. `VF_CHIP_*`/`*COUNTER*`) | Active `XLA Ops` Self-Time per Core (5 steps) | Multi-Chip Balance & Trace Caveats |
|---|---|---|---:|---:|---|
| **`decode_c16`** | 8 (`rank0..7`) | **8/8 TensorCores** (`rank0,2,4,6`) | `45,814 – 45,855` per core | `42.43 – 42.47 ms` | **Balanced (<0.1% variance).** Step-1 `barrier-cores` profiler-start skew: `rank0` ~201 ms, `rank2` ~110 ms, `rank4` ~107 ms, `rank6` ~3.5 ms. Steady-state steps 2–5: `8.50 ms` main / `8.64 ms` wall with `<0.01 ms` inter-module gaps. `rank0` `/host:metadata` carries **617 compiled LLO modules** (`get_llo_analysis` succeeded!). |
| **`decode_c256`** | 8 (`rank0..7`) | **8/8 TensorCores** (`rank0,2,4,6`) | `63,334 – 63,375` per core | `114.83 – 114.87 ms` | **Balanced (<0.1% variance).** Step-1 skew: `rank0` ~51 ms vs `rank2/4/6` `<3 ms`. Host `ModelForward` confirms **128 live reqs / 128 decode toks per step** (`avg_kv_len=593–597`, **2×** `baseline`'s 64 seqs!). Steady-state steps 2–5: `22.32 ms` main / `23.16 ms` wall. |
| **`prefill_32k`** | 8 (`rank0..7`) | **8/8 TensorCores** (`rank0,2,4,6`) | `57,173 – 57,250` per core (**19.3×** fewer than `baseline`) | `1,560.7 – 1,580.4 ms` | **Balanced (<1.3% variance) & 100% clean (0 buffer drops, 0 duplicate files).** Captured 5 complete `PREFILL_HEAVY` steps (`7,680–7,879` prefill + `3–4` decode toks, padded to `8,192`): `258.0, 292.8, 377.6, 460.7, 218.6 ms` main module durations. |

---

## 3. Requested KPI Fields (Exact Verbatim Tool Values)

| Requested Field | `decode_c16` (Combined 8-rank / `rank0` 2c) | `decode_c256` (Combined 8-rank / `rank0` 2c) | `prefill_32k` (Combined 8-rank / `rank0` 2c) | Source Tool | Caveat / Provenance |
|---|---|---|---|---|---|
| `duty_cycle_percent` | **`28.4%`** / `16.8%` | **`84.3%`** / `64.7%` | **`97.2%`** / `94.7%` | `get_kpi_metrics` | Decode duty cycle depressed by Step-1 profiler-start barrier (`~201 ms` `c16`, `~51 ms` `c256` on `rank0`); steady-state duty cycle is **>99%** in all 3 phases. |
| `mxu_utilization_percent` | **`null`** (`unavailable`) | **`null`** (`unavailable`) | **`null`** (`unavailable`) | `get_kpi_metrics` | Overview counters not reduced (`opaque_custom_call` / `mixed`). Trace-wide `get_kernel_utilization` `TPU:0` aggregate reads **`0.15%`** (`c16`), **`1.55%`** (`c256`), **`6.43%`** (`prefill_32k`, up **5.8×** from `1.1%` in `baseline`!). |
| `roofline_utilization` | **`2.10%`** / `1.12%` | **`7.87%`** / `6.96%` | **`5.10%`** / `5.43%` | `get_kpi_metrics` | **Strict lower bound** — opaque custom calls hold **`31.0%`** (`c16`), **`55.7%`** (`c256`), and **`73.2%`** (`prefill_32k`) of active device time (`flops_provenance = opaque_custom_call` in decode, `mixed` with `derived_flops_fraction=0.0154` in prefill). Note `baseline`'s bogus `504.74%` prefill overcount is gone! |
| `peak_hbm_gib` | **`87.45`** GiB | **`87.56`** GiB | **`87.51`** GiB | `get_kpi_metrics` / `get_memory_profile` | Out of `94.74 GiB` (`92.3–92.4%` utilized, `7.18–7.29 GiB` free). MoE weights dropped `15.0 → 7.5 GiB/core`, expanding 20 unified KV/state pools `63.87 → 71.13 GiB` (`+11.4%` token capacity). |
| `tc_idle_ms_average` | **`"0.00"`** ms | **`"0.00"`** ms | **`"0.00"`** ms | `get_overview` | No training step markers (`get_step_trace` = `NO_DATA`). Measured steady-state inter-step host gap via Events DB is **~0.03 ms/step**. |
| `sc_idle_ms_average` | **`null`** | **`null`** | **`null`** | `none` | No XProf tool reports `sc_idle_ms_average`. Measured `TPU:0 SparseCore 0` busy time (`analyze_async_overlap`): **`0.592 ms`** (`c16`), **`2.035 ms`** (`c256`), **`135.187 ms`** (`prefill_32k`, down **16.4×** from `2,213 ms` in `baseline`!). |
| `tc_infeed_ms_average` | **`"0.00"`** ms | **`"0.00"`** ms | **`"0.00"`** ms | `get_overview` | No step markers; vLLM uses H2D memcpy, not TPU infeed queues. |

### What the Cost Model Cannot See & LLO Static Analysis (`static_modelled_schedule`)
- **Opaque custom calls:** Carry 0 FLOPs/bytes in XLA's static cost model (`31.0%` of active device time in `decode_c16`, `55.7%` in `decode_c256`, **`73.2%` in `prefill_32k`**). Never interpret `2.10–7.87%` roofline utilization as hardware efficiency — hardware counter `get_kernel_utilization` on `prefill_32k` `TPU:0` measures **`6.43%` MXU, `7.45%` HBM BW, `11.81%` VPU, `16.43%` Vector ALUs, `5.94%` Scalar Unit, `2.52%` ICI R/W**.
- **LLO debug info availability (`get_llo_analysis`):**
  - `decode_c256` and `prefill_32k`: `status: "UNAVAILABLE"`, `reason: "LLO_DATA_ABSENT"` (`required_flags: ["--xla_xprof_register_llo_debug_info=true"]`).
  - **`decode_c16` (`rank0`):** **`success: True` (`617` modules, `1,883,021` instructions)**! Because the server compiled the main kernels into `/host:metadata` during the first capture, `get_llo_static_analysis` (`semantics: "static_modelled_schedule"` — compiler static schedule, **not** measured runtime counters) yields direct insight into the 4 hottest custom kernels:

| Kernel (`get_llo_static_analysis`, `static_modelled_schedule`) | Total Insts | Peak Regs (`VREG/SREG/VMREG/PREG`) | Static Spill Bytes | Spill / Fill Bundles | Dominant Static Opcode Mix |
|---|---:|---|---:|---:|---|
| **`RPAd-p_512-bq_1_1-bkv_16384_16384.10`** | 42,503 | `69 / 22 / 12 / 5` | **5,353,516 B (5.11 MiB)** | **2,247 / 2,255** | `vector` 48.1%, `load_store` 30.3% (`10,484` VLD), `matrix` 10.9% |
| **`fused_conv1d_gdn_batched_b16_c1.30`** | 50,982 | `66 / 31 / 17 / 12` | **1,822,968 B (1.74 MiB)** | **1,437 / 1,442** | `load_store` 54.2% (`13,256` VLD / `13,085` VST), `scalar` 22.7%, `vector` 13.5%, `matrix` 2.5% |
| **`qsa_prefill_fused.89`** | 3,529 | `59 / 27 / 14 / 7` | 36,912 B (36 KiB) | 9 / 10 | `vector` 37.5%, `load_store` 21.9%, **`crosslane` 20.5%** (`272` COMBINE_LOW, `259` ROTATE_TZ), `scalar` 9.3%, `matrix` 6.3% |
| **`qsa_decode_fused.12`** | 1,546 | `54 / 21 / 7 / 7` | 52 B | 0 / 0 | **`scalar` 31.4%** (`134` SCALAR_COMPARE), `vector` 28.2%, `load_store` 13.0%, `matrix` 10.6%, `control` 5.4% |

---

## 4. Cross-Phase Architectural Block Attribution (100% of Active Device Self-Time)

Measured by summing `total_self_time_us` across 100% of top-level TensorCore HLO ops on Chip 0 (`rank0`, 2 cores × 5 steps = 10 step-core executions) from `get_hlo_stats --limit=0`:
- `decode_c16`: `84.964 ms` (2c-5step) → **`8.496 ms/step`** active (`8.64 ms/step` wall; vs. `7.22 ms` active / `7.34 ms` wall in `baseline`).
- `decode_c256`: `229.771 ms` (2c-5step) → **`22.977 ms/step`** active (`23.16 ms/step` wall at **128 seqs**; vs. `14.07 ms` active / `14.23 ms` wall at 64 seqs in `baseline`).
- `prefill_32k`: `3,118.340 ms` (2c-5step) → **`311.834 ms/step`** active avg (`321.5 ms/step` wall mean across all 5 steps; vs. `~1,920–2,140 ms/step` in `baseline`).

| Architectural Block | `decode_c16` (16s) ms/step (% active) | `baseline` `c16` Delta | `decode_c256` (128s) ms/step (% active) | `baseline` `c256` (64s) Per-Tok Delta | `prefill_32k` (8K) ms/step (% active) | Non-QSA Share in `prefill_32k` |
|---|---:|---:|---:|---:|---:|---:|
| **QSA Attention + Indexer (10L)** | 1.418 ms (16.69%) | +0.115 ms (+8.8%) | **9.458 ms (41.16%)** | +2.6%/tok (`72.0→73.9 us/tok`) | **218.265 ms (69.99%)** | *(excluded)* |
| **Layer-2 PLE State (`ple_state.py`)** | **0.922 ms (10.85%)** | **+0.507 ms (+122%)** | **3.115 ms (13.56%)** | **+13.0%/tok (`21.5→24.3 us/tok`)** | 0.745 ms (0.24%) | 0.8% |
| **TP / HC-SP / LM-Head Collectives** | **1.516 ms (17.85%)** | **+0.565 ms (+59%)** | 1.563 ms (6.80%) | -47.0%/tok (`23.0→12.2 us/tok`) | 13.114 ms (4.21%) | **14.0%** |
| **MoE EP Collectives (`moe.py`)** | **0.707 ms (8.32%)** | **+0.707 ms (new)** | 1.573 ms (6.84%) | +12.3 us/tok (new EP comm) | 13.391 ms (4.29%) | **14.3%** |
| **MoE FFN Compute (40L, EP=8)** | 1.155 ms (13.60%) | **-0.410 ms (-26%)** | 2.523 ms (10.98%) | **-53.4%/tok (`42.3→19.7 us/tok`)** | 10.058 ms (3.23%) | 10.8% |
| **4-Stream HC (`--enable-hc-sp`)** | 0.856 ms (10.08%) | **-0.402 ms (-32%)** | 1.317 ms (5.73%) | **-51.8%/tok (`21.3→10.3 us/tok`)** | 17.657 ms (5.66%) | **18.9%** |
| **GDN Linear Attention (30L)** | 0.551 ms (6.48%) | +0.118 ms (+27%) | 1.359 ms (5.92%) | -26.6%/tok (`14.5→10.6 us/tok`) | 8.377 ms (2.69%) | 9.0% |
| **Layer-2 PLE Table/Conv (`ple.py`)** | 0.075 ms (0.88%) | -0.015 ms | 0.325 ms (1.41%) | -13.5%/tok | **17.394 ms (5.58%)** | **18.6%** |
| **Linear Proj, Norms, LM Head, Misc** | 1.297 ms (15.26%) | +0.092 ms | 1.745 ms (7.59%) | -38.6%/tok | 12.833 ms (4.12%) | 13.7% |
| **Total Active Device Time** | **8.496 ms (100%)** | **+1.275 ms (+17.7%)** | **22.977 ms (100%)** | **-18.4%/tok (`219.9→179.5 us/tok`)** | **311.834 ms (100%)** | **100% (`93.6 ms/step`)** |

---

## 5. Deep-Dive on Each Optimization & Remaining Bottleneck

### 5.1 Generalized Pallas QSA in `prefill_32k` — 5.3×–6.8× E2E Speedup, Yet Two Clear Kernel Bugs/Bottlenecks Left (69.99%)
Measured per-step breakdown from `prefill_32k/rank0` Events DB (`TPU:0`):

| Step | Live Batch (`ModelForward`) | Total Main Module (ms) | `qsa_prefill_fused` (ms, 10L) | `qsa_decode_fused` (ms, 10L) | PLE SC Gather (ms) | `RPAm` (ms) | GDN (ms) | `routing_gmm` (ms) | Other (HC+Coll+Lin, ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 reqs: `7,680` pf (`kv=1,536→9,216`) + `4` dec (`kv≈32.9K`) | 257.97* | **64.63** (`6.46/L`) | **39.59** (`3.96/L`) | 14.69 | 2.27 | 6.88 | 3.80 | 72.39 |
| 2 | 5 reqs: `7,680` pf (`kv=9,216→16,896`) + `4` dec (`kv≈32.9K`) | **292.85** | **147.94** (`14.79/L`) | **39.60** (`3.96/L`) | 14.69 | 5.02 | 6.88 | 3.85 | 72.37 |
| 3 | 5 reqs: `7,680` pf (`kv=16,896→24,576`) + `4` dec (`kv≈32.9K`) | **377.59** | **229.64** (`22.96/L`) | **39.62** (`3.96/L`) | 14.69 | 7.77 | 6.88 | 3.84 | 76.53 |
| 4 | 4 reqs: `7,680` pf (`kv=24,576→32,256`) + `3` dec (`kv≈32.9K`) | **460.72** | **310.80** (`31.08/L`) | **38.70** (`3.87/L`) | 14.69 | 10.53 | 6.88 | 3.85 | 76.55 |
| 5 | 5 reqs: `512` pf (`32.2→32.8K`) + `7,367` pf (`0→7.4K`) + `3` dec | **218.58** | **74.65** (`20` calls) | **38.70** (`3.87/L`) | 14.68 | 2.86 | 7.08 | 4.19 | 73.54 |

*\*Step 1 includes ~50 ms initial profiler-start sync; active ops sum to 207 ms.*

Two major, quantified kernel findings jump directly from this table and the verbatim HLO shapes:
1. **`qsa_prefill_fused` (`53.09%`, `165.6 ms/step` avg, up to `310.8 ms` [67.5%] at 32K):** Every `+7,680` prior KV tokens adds an **exact `+8.15 ms/layer` (`+81.5 ms/step`, `+1.06 ms / 1K KV / layer`)**. Static LLO analysis (`qsa_prefill_fused.89`) reveals **20.5% crosslane ops** (`272` `OPCODE_VECTOR_COMBINE_LOW`, `259` `OPCODE_VECTOR_MULTI_SUBLANE_ROTATE_TZ`) vs only `6.3%` matrix ops.
2. **`qsa_decode_fused` (`12.58%`, `39.24 ms/step`):** Its verbatim HLO signature is `bf16[8192,8,256] custom-call(..., s32[8192] req_smem, s32[8192] pos_smem, s32[8192] sparse_smem, ...)`. It launches over **all `8,192` mixed-batch tokens** even though only **3–4 tokens** are sparse decode tokens! Comparing Steps 1–3 (`4` decode tokens → `3.96 ms/layer`) vs Steps 4–5 (`3` decode tokens → `3.87 ms/layer`) isolates the real cost per 32K decode token to **`~90 us/token/layer`** and proves **`~3.60 ms/layer` (`~36.0 ms/step`, `11.5%` of total prefill!) is pure empty-slot overhead** (confirmed by LLO static analysis: `31.4%` scalar ops, `134` `OPCODE_SCALAR_COMPARE` checking `sparse_smem`). Compacting sparse decode queries before calling `qsa_decode_fused` reclaims ~36 ms/step immediately.

### 5.2 Decode QSA (`decode_c256` 41.16% / `decode_c16` 16.69%) — Still Dense `RPAd` + New Unconditional `qsa_gather_prior_raw`
- At `isl=512, osl=192` (`avg_kv_len=538–597 < 2051`), decode never enters sparse `qsa_decode_fused`; it still calls **`RPAd-p_512-bq_1_1-bkv_16384_16384`** (`108.1 us/call` in `c16`, **`822.8 us/call` × 10 = `8.23 ms/step` [35.81%] in `c256`**). Changing `--block-size` from `272 → 512` reduced per-sequence cost by only **-4.7%** (`6.75 → 6.43 us/seq/layer`), leaving `RPAd` at **~2.4% of HBM roofline** (`0.20 ms` SoL floor in `sol_analyzer`) with **5.11 MiB of static LLO VREG spills (`2,247` spill / `2,255` fill bundles, `VREG=69`)**.
- In addition, **`qsa_gather_prior_raw`** (`qsa.py:197`, output `bf16[128,8,128]`) runs unconditionally on every decode step, adding **`0.160 ms/step` (1.88%)** in `c16` and **`0.947 ms/step` (4.12%)** in `c256` even though no sequence is sparse.

### 5.3 Layer-2 PLE State (`ple_state.py`) — Dual Sequential `while` Loop Regression (`10.85%` `c16` / `13.56%` `c256`)
Exact HLO inspection (`get_graph_viewer`) proves why `ple_state.py` **regressed 2.22× in `c16` (`0.42 → 0.92 ms/step`) and ballooned to `3.12 ms/step` (`13.56%`) in `c256`**:
1. **`while.59` (`c16`) / `while.219` (`c256`) = `jit(_read_ple_state_op)` (`ple_state.py:100`):** Replaced `baseline`'s `51.9 us` `gather_fusion.23` with a 4×-unrolled `dynamic-slice` / `dynamic-update-slice` loop (`fused_computation.179..182.clone.1`) over **all `128` padded `max_num_seqs` slots** (`bf16[128,152,1,2,256]`) — costing a **fixed `515 us/step` inclusive (`10×` slower than `gather_fusion.23`) even when only `16` sequences are live!**
2. **`while.58` (`c16`) / `while.218` (`c256`) = `jit(_write_ple_state_op)` (`ple_state.py:220`):** Remains an `O(B)` sequential `while` loop (`295 us/step` at `B=16`, **`2,491 us/step` inclusive at `B=128`**) executing `128` sequential `dynamic-slice` + `dynamic-update-slice` fusions into the `3,642 MiB` `[7284,512,1,2,256]` pool.

### 5.4 MoE (`EP=8`), 4-Stream HC (`--enable-hc-sp`), and `TP=8` Collectives Tradeoff
- **MoE 2× zero-padding is 100% gone:** Verbatim HLO operands confirm `w = bf16[32,2048,1024]` (`128 MiB × 40 = 5.00 GiB`) and `w2 = bf16[32,512,2048]` (`64 MiB × 40 = 2.50 GiB`) = **`7.50 GiB/core`** (down from `15.00 GiB/core` in `baseline`). `routing_gmm` dropped **2.17×** (`c16`: `1.07 → 0.49 ms`), **2.41×/tok** (`c256`: `2.10 ms@64 → 1.75 ms@128`), and **6.58×** (`prefill_32k`: `25.9 → 3.94 ms`).
- **4-Stream HC (`--enable-hc-sp`) delivered major compute savings:** `-32.1%` in `c16` (`1.26 → 0.86 ms`), `-51.8%/tok` in `c256` (`1.36 ms@64 → 1.32 ms@128`), and **`3.07×`** in `prefill_32k` (`~53.9 → 17.66 ms`).
- **Collective overhead of `EP=8` + `--enable-hc-sp` on `TP=8`:**
  - `decode_c16`: **`2.223 ms/step` (26.17%)** — `81` synchronous `all-reduce`s (`0.984 ms`, median `10.7 us`) + `41` HC-SP `all-gather`s (`0.494 ms`, median `12.1 us`) + `40` MoE EP `all-gather`s (`0.521 ms`, `13.0 us`) + `80` `topk_all_gather` custom calls (`0.185 ms`) + LM-head `all-gather` (`0.038 ms`). At `B=16` (`2` toks/rank), `all-reduce` was NOT lowered to async `reduce-scatter`, adding `+1.27 ms/step` vs `baseline`!
  - `decode_c256`: **`3.136 ms/step` (13.64%)** — `80` SparseCore-offloaded async `reduce-scatter`s (`1.319 ms`, median `17.9 us`) + `81` HC-SP/MoE `all-gather`s (`1.056 ms`, median `12.9 us`) + LM-head `all-gather` (`0.520 ms` over `bf16[128,31040]→[1024,31040]`) + `80` `topk_all_gather`s (`0.188 ms`) + `1` `all-reduce` (`0.031 ms`).
  - `prefill_32k`: **`26.505 ms/step` (8.50% total / 28.3% non-QSA)** — `80` async `reduce-scatter`s (`13.52 ms`, median `156.6 us`) + `80` `all-gather`s (`11.59 ms`, median `144.0 us`) + `1` async `all-reduce` (`1.00 ms`) + `80` `topk_all_gather`s (`0.37 ms`).

---

## 6. Deterministic Roofline-Gap Attribution (`sol_analyzer --e2e_gaps`)

Executed against `docs/qwen4-35b-a3b-config.json` (`tpu7x=2x2x1`, `TP=8, DP=1, EP=8`, BF16/BF16/BF16, `isl=512, osl=192, c=128, max_num_seqs=128, chunk_budget=8192`) using `prefill_32k/rank0` and `decode_c256/rank0`:

- **Artifact:** `~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/sol_e2e_gaps.json` (and refreshed `../e2e_gap_closure.json` / `../e2e_gap_closure.md`)
- **Step Mix:** `T_mix = 344.03 ms` (SoL `37.32 ms`, down **5.59×** from `1,924.49 ms` in `baseline`), `T_dec = 22.98 ms` (SoL `4.45 ms`, at **128 seqs**), `T_avg = 36.57 ms` (SoL `5.84 ms`, analytical `f_mix = 0.0423`).
- **Ceilings:** Predicted E2E = **`3,482.2 tok/s`** (**2.96×** `baseline`'s `1,175.3 tok/s`) = **`16.0%`** of current-config SoL (`21,808.7 tok/s`) / **`9.6%`** of target SoL (`36,171.2 tok/s`).
- **Stopping Signal:** `continue_recommended: true`, `top_actionable_gap_key: "attn_core"` (**`21.97%`** E2E, `8.034 ms`, `recommended_route: "kernel"`), `low_coverage_guard: true` (`coverage_pct: 36.18%`, `unmodeled_upper_bound_pct: 63.82%`, driven by unmodeled `qsa.py:2321` `conditional.43..59` at `~23.0 ms/layer` in prefill + `ple_state.py:220` `while.218` at `2.49 ms` and `ple_state.py:100` `while.219` at `0.51 ms` in decode). *Caveat: `sol_violation_count: 40` reflects `--enable-hc-sp` replacing the 80 `[T,2048]` `all-reduce`s with `reduce-scatter` + `all-gather`, which `sol_analyzer` attributes to `ovh_impl_coll` / `ovh_runtime` rather than `*_out_comm`.*

| Rank | Gap Key | E2E Delta (ms) | E2E Delta (%) | Lever Hint | Route |
|---:|---|---:|---:|---|---|
| 1 | `attn_core` | 8.034 | **21.97%** | `pallas_kernel_or_k_eq_v_or_fp8kv` | `kernel` |
| 2 | `gdn_recurrence` | 0.659 | 1.80% | `pallas_kernel` | `kernel` |
| 3 | `moe_gate_up` | 0.331 | 0.91% | `gmm_v2_tuning_or_ep` | `kernel` |
| 4 | `gdn_prefill` | 0.274 | 0.75% | `pallas_kernel` | `kernel` |
| 5 | `logits_comm` | 0.249 | 0.68% | `gemm_or_kernel` | `null` |
| 6 | `attn_prefill` | 0.240 | 0.66% | `pallas_kernel` | `kernel` |
| 7 | `attn_o_proj` | 0.156 | 0.43% | `gemm_or_kernel` | `null` |
| 8 | `attn_qkv_proj` | 0.128 | 0.35% | `gemm_or_kernel` | `null` |
| 9 | `sample_argmax` | 0.108 | 0.30% | `gemm_or_kernel` | `null` |
| 10 | `gdn_in_proj` | 0.071 | 0.19% | `gemm_or_kernel` | `null` |

---

## 7. Ranked Remaining Bottleneck Levers per Trace

### 7.1 `decode_c16` (Ranked by Decode Step Share, Active Step = 8.50 ms, 16 Live Seqs)
| Rank | Kind | Share (%) | Source Tool | Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `exposed-collective` | **26.2%** | `get_hlo_stats` | TP=8 + EP=8 + HC-SP collectives (`2.22 ms/step`: 81 sync AR `0.98 ms` + 81 AG `1.02 ms` + 80 `topk_all_gather` `0.19 ms` + LM-head AG `0.04 ms`). | Move to `TP=2 x DP=4 x EP=8` to collapse TP/HC-SP collectives. |
| 2 | `sharding-overhead` | **13.6%** | `get_hlo_stats, get_kernel_stats` | MoE FFN compute under EP=8 (`1.16 ms/step`; `routing_gmm` `0.49 ms/step`, 2× padding gone). | Quantize expert weights to FP8; fuse sort/pad/pack. |
| 3 | `kernel-block` | **12.7%** | `get_hlo_stats, get_llo_static_analysis` | `RPAd-p_512-bq_1_1-bkv_16384_16384` (`1.08 ms/step`, `5.11 MiB` static LLO spills; `16.7%` full QSA block); `source_file` omitted (remote image). | Replace dense `RPAd` with spill-free Pallas decode kernel + `TP<=2`. |
| 4 | `kernel-block` | **10.9%** | `get_hlo_stats, get_kernel_stats, get_graph_viewer` | `ple_state.py` dual `while` loops (`0.92 ms/step`, regressed 2.22×: fixed-128-iter `while.59` `515 us` + `while.58` `295 us`); `source_file` omitted (remote image). | Replace both `while` loops with vectorized Pallas paged-state kernels. |
| 5 | `sharding-overhead` | **10.1%** | `get_hlo_stats` | 4-Stream HC (`--enable-hc-sp`, `0.86 ms/step`, down 32% from `baseline`). | Fuse HC mix/combine into adjacent projections. |
| 6 | `kernel-block` | **4.4%** | `get_hlo_stats, get_llo_static_analysis` | GDN custom calls (`0.37 ms/step`, `6.5%` full GDN, `1.74 MiB` static LLO spills); `source_file` omitted (remote image). | Cut register spills (`VREG=66`) and surrounding copies. |

### 7.2 `decode_c256` (Ranked by Decode Step Share, Active Step = 22.98 ms, 128 Live Seqs)
| Rank | Kind | Share (%) | % Roofline | Source Tool | Summary | Next Step |
|---:|---|---:|---:|---|---|---|
| 1 | `kernel-block` | **35.8%** | ~2.4% | `get_hlo_stats, sol_analyzer_e2e_gaps, get_llo_static_analysis` | `RPAd-p_512-bq_1_1-bkv_16384_16384` (`8.23 ms/step`, `822.8 us × 10`, `22.0%` E2E SoL gap, `5.11 MiB` static LLO spills; `41.2%` full QSA block); `source_file` omitted (remote image). | Replace with spill-free Pallas decode attention kernel + FP8 KV + `TP<=2`. |
| 2 | `exposed-collective` | **13.6%** | — | `get_hlo_stats` | TP=8 + EP=8 + HC-SP collectives (`3.14 ms/step`: 80 async RS `1.32 ms`, 81 AG `1.06 ms`, LM-head AG `0.52 ms`, 80 `topk_all_gather` `0.19 ms`). | Switch to `TP=2 x DP=4 x EP=8` (`36,171 tok/s` target SoL). |
| 3 | `kernel-block` | **13.6%** | — | `get_hlo_stats, get_kernel_stats, get_graph_viewer` | `ple_state.py` dual `while` loops (`3.12 ms/step`: 128-iter write `while.218` `2.49 ms` + 128-iter read `while.219` `0.51 ms`); `source_file` omitted (remote image). | Vectorize both `ple_state.py` loops with Pallas kernels (`~2.9 ms/step` savings). |
| 4 | `sharding-overhead` | **11.0%** | — | `get_hlo_stats, get_kernel_stats` | MoE FFN compute under EP=8 (`2.52 ms/step` @128s; `routing_gmm` `1.75 ms`, 2.41× faster/tok than `baseline`). | Quantize expert weights to FP8. |
| 5 | `sharding-overhead` | **5.7%** | — | `get_hlo_stats` | 4-Stream HC (`--enable-hc-sp`, `1.32 ms/step` @128s, -51.8%/tok vs `baseline`). | Fuse HC mix/combine into adjacent projections. |
| 6 | `kernel-block` | **5.5%** | ~47.4% | `get_hlo_stats, sol_analyzer_e2e_gaps, get_llo_static_analysis` | `fused_conv1d_gdn_batched_b16_c1` (`1.17 ms/step` + `0.08 ms` `per_seq`, `0.66 ms` SoL gap, `1.74 MiB` static LLO spills); `source_file` omitted (remote image). | Eliminate 1,437 static LLO spill bundles via VMEM tiling/register tuning. |
| 7 | `kernel-block` | **4.1%** | — | `get_hlo_stats, get_kernel_stats` | `qsa_gather_prior_raw` (`0.95 ms/step`, `94.7 us × 10`) running unconditionally when all sequences are dense (`kv_len ~ 595 < 2051`); `source_file` omitted (remote image). | Gate/skip `qsa_gather_prior_raw` on dense-only steps (`-0.95 ms/step`). |

### 7.3 `prefill_32k` (Ranked by Prefill Step Share, 8,192-Token Chunk = 218.6–460.7 ms, Avg Active = 311.8 ms)
| Rank | Kind | Share (%) | Source Tool | Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `kernel-block` | **53.1%** | `get_hlo_stats, query_events_db, get_llo_static_analysis` | `qsa_prefill_fused` (`165.6 ms/step` avg; scales linearly `+8.15 ms/L` per `+7.7K` KV to `310.8 ms` [67.5%] at 32K; `20.5%` crosslane ops in LLO); `source_file` omitted (remote image). | Optimize indexer/scoring over `L_kv`, cut crosslane overhead, tile/quantize index keys. |
| 2 | `kernel-block` | **12.6%** | `get_hlo_stats, get_kernel_stats, query_events_db` | `qsa_decode_fused` (`39.2 ms/step`, `3.92 ms/L`) scanning all `8,192` mixed-batch tokens for only `3–4` decode tokens (`~36 ms/step` empty-slot overhead); `source_file` omitted (remote image). | Compact active sparse decode queries before calling `qsa_decode_fused` (`~36 ms/step` immediate win). |
| 3 | `exposed-collective` | **8.5%** | `get_hlo_stats, analyze_async_overlap` | TP=8 + EP=8 + HC-SP collectives (`26.5 ms/step`, `28.3%` non-QSA: 80 async RS `13.5 ms` + 80 AG `11.6 ms` + 1 AR `1.0 ms`). | Reduce TP degree (`TP=2 x DP=4 x EP=8`) and overlap comms with GEMMs. |
| 4 | `sharding-overhead` | **5.7%** | `get_hlo_stats` | 4-Stream HC (`--enable-hc-sp`, `17.7 ms/step`, down 3.07× from `baseline`; `18.9%` non-QSA). | Fuse HC mix/combine and remove f32 upcasts in `bitcast_reduce_fusion.10`. |
| 5 | `kernel-block` | **4.7%** | `get_hlo_stats, query_events_db` | Layer-2 PLE N-gram table SparseCore gather (`gather_offload_async_done.1..3`, `14.6 ms/step`, `5.6%` full PLE table; `18.6%` non-QSA); `source_file` omitted (remote image). | Quantize PLE table to FP8/INT8 or overlap gather with Layer 0–1 compute. |
| 6 | `sharding-overhead` | **3.2%** | `get_hlo_stats, get_kernel_stats` | MoE FFN compute under EP=8 (`10.1 ms/step`; `routing_gmm` down 6.58× to `3.94 ms/step`). | Switch expert weights to FP8. |
| 7 | `kernel-block` | **2.2%** | `get_hlo_stats, sol_analyzer_e2e_gaps` | GDN chunked prefill `fused_conv1d_gdn_per_seq_b1_c128` (`6.75 ms/step`, `224.8 us × 30`); `source_file` omitted (remote image). | Lower priority until QSA, collectives, HC, and PLE gather are closed. |

---

## 8. Top 25 Ops, Provenance, Fusion Context & Custom-Call Shapes

### 8.1 `decode_c16` (`rank0`, Chip 0 = 2 cores, 5 steps, total active = 84.964 ms)
| Rank | Trace Name | HLO Op | Self ms (Chip0 2c) | % Active | Occ | Per-Call (us) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `while.59` | `while` | 2.550 | 3.00% | 10 | 254.99 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:100:15` | `null` | `[]` |
| 2 | `while.58` | `while` | 1.342 | 1.58% | 10 | 134.16 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:220:11` | `null` | `[]` |
| 3 | `RPAd-p_512-bq_1_1-bkv_16384_16384.18` | `custom-call` | 1.092 | 1.29% | 10 | 109.21 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 4 | `RPAd-p_512-bq_1_1-bkv_16384_16384.14` | `custom-call` | 1.091 | 1.28% | 10 | 109.12 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 5 | `RPAd-p_512-bq_1_1-bkv_16384_16384.15` | `custom-call` | 1.087 | 1.28% | 10 | 108.66 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 6 | `RPAd-p_512-bq_1_1-bkv_16384_16384.16` | `custom-call` | 1.087 | 1.28% | 10 | 108.65 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 7 | `RPAd-p_512-bq_1_1-bkv_16384_16384.11` | `custom-call` | 1.086 | 1.28% | 10 | 108.63 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 8 | `RPAd-p_512-bq_1_1-bkv_16384_16384.17` | `custom-call` | 1.086 | 1.28% | 10 | 108.61 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 9 | `RPAd-p_512-bq_1_1-bkv_16384_16384.12` | `custom-call` | 1.086 | 1.28% | 10 | 108.57 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 10 | `RPAd-p_512-bq_1_1-bkv_16384_16384.13` | `custom-call` | 1.085 | 1.28% | 10 | 108.54 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 11 | `RPAd-p_512-bq_1_1-bkv_16384_16384.19` | `custom-call` | 1.058 | 1.24% | 10 | 105.77 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 12 | `RPAd-p_512-bq_1_1-bkv_16384_16384.10` | `custom-call` | 1.051 | 1.24% | 10 | 105.08 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 13 | `dynamic-slice_dynamic-update-slice_fusion.11` | `loop fusion` | 0.599 | 0.70% | 320 | 1.87 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:98:19` | `dynamic-slice_dynamic-update-slice_fusion.11 (fused_computation.179.clone.1)` | constant, dynamic-slice, dynamic-update-slice |
| 14 | `dynamic-slice_dynamic-update-slice_fusion.9` | `loop fusion` | 0.596 | 0.70% | 320 | 1.86 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:98:19` | `dynamic-slice_dynamic-update-slice_fusion.9 (fused_computation.181.clone.1)` | constant, dynamic-slice, dynamic-update-slice |
| 15 | `dynamic-slice_dynamic-update-slice_fusion.10` | `loop fusion` | 0.596 | 0.70% | 320 | 1.86 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:98:19` | `dynamic-slice_dynamic-update-slice_fusion.10 (fused_computation.180.clone.1)` | constant, dynamic-slice, dynamic-update-slice |
| 16 | `dynamic-slice_dynamic-update-slice_fusion.8` | `loop fusion` | 0.595 | 0.70% | 320 | 1.86 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:98:19` | `dynamic-slice_dynamic-update-slice_fusion.8 (fused_computation.182.clone.1)` | constant, dynamic-slice, dynamic-update-slice |
| 17 | `fusion` | `convolution fusion` | 0.479 | 0.56% | 10 | 47.92 | `vllm/model_executor/layers/utils.py:91:0` | `fusion (fused_computation.2)` | bitcast_fusion, bitcast_fusion.1, convolution |
| 18 | `copy.2058` | `data formatting` | 0.466 | 0.55% | 10 | 46.61 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:100:15` | `null` | `[]` |
| 19 | `distributed_all_gather_into_tensor.2` | `all-gather` | 0.381 | 0.45% | 10 | 38.07 | `vllm_torchtpu/compilation/helper_cache.py:126:0` | `null` | `[]` |
| 20 | `copy.2082` | `data formatting` | 0.273 | 0.32% | 10 | 27.26 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:220:11` | `null` | `[]` |
| 21 | `copy.2064` | `data formatting` | 0.247 | 0.29% | 10 | 24.71 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:110:17` | `null` | `[]` |
| 22 | `all-reduce.15` | `all-reduce` | 0.225 | 0.27% | 10 | 22.53 | `empty in trace` | `null` | `[]` |
| 23 | `fusion.5545` | `loop fusion` | 0.216 | 0.25% | 320 | 0.67 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:96:23` | `fusion.5545 (fused_computation.8589.clone.1)` | dynamic-slice, dynamic-slice, dynamic-slice, dynamic-slice |
| 24 | `all-reduce.47` | `all-reduce` | 0.196 | 0.23% | 10 | 19.6 | `empty in trace` | `null` | `[]` |
| 25 | `constant_dynamic-update-slice_fusion.2` | `loop fusion` | 0.192 | 0.23% | 160 | 1.2 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:218:15` | `constant_dynamic-update-slice_fusion.2 (fused_computation.198.clone.1)` | constant, dynamic-update-slice |
| CC (#30) | `routing_gmm-local-local-g32-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.69.rows_hbm` | `custom-call` | 0.178 | 0.21% | 10 | 17.8 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#40) | `qsa_gather_prior_raw.10` | `custom-call` | 0.166 | 0.20% | 10 | 16.65 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `null` | `[]` |
| CC (#77) | `fused_conv1d_gdn_batched_b8_c1.40` | `custom-call` | 0.135 | 0.16% | 10 | 13.52 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#311) | `_softmax_topk_op.48` | `custom-call` | 0.080 | 0.09% | 10 | 7.97 | `vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11` | `null` | `[]` |
| CC (#335) | `qsa_write_index_pool_small.10` | `custom-call` | 0.058 | 0.07% | 10 | 5.77 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:570:23` | `null` | `[]` |
| CC (#487) | `fused_conv1d_gdn_per_seq_b1_c16.40` | `custom-call` | 0.041 | 0.05% | 10 | 4.07 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#526) | `topk_all_gather_b2_k8_n8_recv.42` | `custom-call` | 0.034 | 0.04% | 10 | 3.43 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#581) | `topk_all_gather_b2_k8_n8_send.41` | `custom-call` | 0.028 | 0.03% | 10 | 2.82 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#633) | `output_reduce-t_16_k_8-h_2048.69` | `custom-call` | 0.026 | 0.03% | 10 | 2.58 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#882) | `input_pack_b2_d2048_t16.70` | `custom-call` | 0.015 | 0.02% | 10 | 1.55 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#1116) | `RPAm-p_512-bq_8_8-bkv_2048_512.15` | `custom-call` | 0.011 | 0.01% | 10 | 1.11 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |

#### Exact Custom-Call Shapes (`decode_c16`, verbatim from `get_kernel_stats` HLO text)
- **`RPAd-p_512-bq_1_1-bkv_16384_16384.18`** (109.21 us/call, dispatcher `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[16]{0:T(128)}`, `s32[4096]{0:T(1024)}`, `s32[17]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,16,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,16,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`routing_gmm-local-local-g32-m128-k2048-k2512-n2048-tm16-tk2512-tn2048.69.rows_hbm`** (17.8 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (8): `s32[256]{0:T(256)}`, `s32[1]{0:T(128)}`, `s32[128]{0:T(128)}`, `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)S(1)}`, `bf16[32,2048,1024]{2,1,0:T(8,128)(2,1)}`, `bf16[32,512,2048]{2,1,0:T(8,128)(2,1)}`, `s32[128]{0:T(128)}`, `s32[128]{0:T(128)}`
  - Outputs (1): `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
- **`qsa_gather_prior_raw.10`** (16.65 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11`)
  - Operands (4): `s32[128,256]{1,0:T(8,128)S(1)}`, `s32[129]{0:T(256)S(1)}`, `s32[16]{0:T(128)S(1)}`, `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[128,8,128]{2,1,0:T(8,128)(2,1)S(1)}`
- **`fused_conv1d_gdn_batched_b8_c1.40`** (13.52 us/call, dispatcher `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (18): `s32[]{:T(128)S(6)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128,1]{1,0:T(8,128)S(1)}`, `f32[16,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[16,1,128]{2,1,0:T(1,128)S(1)}`, `f32[16,1,128]{2,1,0:T(1,128)S(1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[16,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[16,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`_softmax_topk_op.48`** (7.97 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11`)
  - Operands (1): `f32[2,256]{1,0:T(2,128)S(1)}`
  - Outputs (2): `f32[2,8]{1,0:T(2,128)S(1)}`, `s32[2,8]{1,0:T(2,128)S(1)}`
- **`qsa_write_index_pool_small.10`** (5.77 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:570:23`)
  - Operands (7): `s32[128,256]{1,0:T(8,128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[16,128]{1,0:T(8,128)(2,1)S(1)}`, `bf16[16,128]{1,0:T(8,128)(2,1)S(1)}`, `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
- **`fused_conv1d_gdn_per_seq_b1_c16.40`** (4.07 us/call, dispatcher `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (20): `s32[]{:T(128)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128,1]{1,0:T(8,128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `f32[16,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[16,1,128]{2,1,0:T(1,128)S(1)}`, `f32[16,1,128]{2,1,0:T(1,128)S(1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[16,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[16,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`topk_all_gather_b2_k8_n8_recv.42`** (3.43 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (7): `s32[1,1,16]{2,1,0:T(1,128)}`, `bf16[1,1,16]{2,1,0:T(2,128)(2,1)}`, `s32[8,1,16]{2,1,0:T(1,128)}`, `bf16[8,1,16]{2,1,0:T(2,128)(2,1)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`
  - Outputs (4): `s32[8,1,16]{2,1,0:T(1,128)}`, `bf16[8,1,16]{2,1,0:T(2,128)(2,1)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`
- **`topk_all_gather_b2_k8_n8_send.41`** (2.82 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (2): `s32[1,1,16]{2,1,0:T(1,128)}`, `bf16[1,1,16]{2,1,0:T(2,128)(2,1)}`
  - Outputs (5): `s32[8,1,16]{2,1,0:T(1,128)}`, `bf16[8,1,16]{2,1,0:T(2,128)(2,1)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`
- **`output_reduce-t_16_k_8-h_2048.69`** (2.58 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (2): `s32[768]{0:T(1024)}`, `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[16,2048]{1,0:T(8,128)(2,1)}`
- **`input_pack_b2_d2048_t16.70`** (1.55 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (1): `bf16[16,2048]{1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[2,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
- **`RPAm-p_512-bq_8_8-bkv_2048_512.15`** (1.11 us/call, dispatcher `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[16]{0:T(128)}`, `s32[4096]{0:T(1024)}`, `s32[17]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,16,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,16,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`

### 8.2 `decode_c256` (`rank0`, Chip 0 = 2 cores, 5 steps, total active = 229.771 ms)
| Rank | Trace Name | HLO Op | Self ms (Chip0 2c) | % Active | Occ | Per-Call (us) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `while.218` | `while` | 10.778 | 4.69% | 10 | 1077.75 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:220:11` | `null` | `[]` |
| 2 | `RPAd-p_512-bq_1_1-bkv_16384_16384.11` | `custom-call` | 8.229 | 3.58% | 10 | 822.89 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 3 | `RPAd-p_512-bq_1_1-bkv_16384_16384.12` | `custom-call` | 8.229 | 3.58% | 10 | 822.88 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 4 | `RPAd-p_512-bq_1_1-bkv_16384_16384.10` | `custom-call` | 8.229 | 3.58% | 10 | 822.87 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 5 | `RPAd-p_512-bq_1_1-bkv_16384_16384.15` | `custom-call` | 8.229 | 3.58% | 10 | 822.85 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 6 | `RPAd-p_512-bq_1_1-bkv_16384_16384.19` | `custom-call` | 8.228 | 3.58% | 10 | 822.84 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 7 | `RPAd-p_512-bq_1_1-bkv_16384_16384.16` | `custom-call` | 8.228 | 3.58% | 10 | 822.84 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 8 | `RPAd-p_512-bq_1_1-bkv_16384_16384.13` | `custom-call` | 8.228 | 3.58% | 10 | 822.82 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 9 | `RPAd-p_512-bq_1_1-bkv_16384_16384.14` | `custom-call` | 8.228 | 3.58% | 10 | 822.79 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 10 | `RPAd-p_512-bq_1_1-bkv_16384_16384.18` | `custom-call` | 8.228 | 3.58% | 10 | 822.78 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 11 | `RPAd-p_512-bq_1_1-bkv_16384_16384.17` | `custom-call` | 8.228 | 3.58% | 10 | 822.77 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| 12 | `distributed_all_gather_into_tensor.2` | `all-gather` | 5.204 | 2.26% | 10 | 520.43 | `vllm_torchtpu/compilation/helper_cache.py:126:0` | `null` | `[]` |
| 13 | `while.219` | `while` | 2.446 | 1.06% | 10 | 244.59 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:100:15` | `null` | `[]` |
| 14 | `constant_dynamic-update-slice_fusion.2` | `loop fusion` | 1.540 | 0.67% | 1280 | 1.2 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:218:15` | `constant_dynamic-update-slice_fusion.2 (fused_computation.298.clone.1)` | constant, dynamic-update-slice |
| 15 | `constant_dynamic-slice_fusion.28` | `loop fusion` | 1.462 | 0.64% | 1280 | 1.14 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:235:12` | `constant_dynamic-slice_fusion.28 (fused_computation.300.clone.1)` | constant, dynamic-slice |
| 16 | `dynamic-slice_bitcast_fusion.4` | `loop fusion` | 1.333 | 0.58% | 1280 | 1.04 | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:207:40` | `dynamic-slice_bitcast_fusion.4 (fused_computation.287.clone.1)` | constant, dynamic-slice, bitcast |
| 17 | `iota_reduce_fusion` | `loop fusion` | 1.295 | 0.56% | 10 | 129.52 | `vllm_torchtpu/runner/tpu_runner.py:10972:0` | `iota_reduce_fusion (fused_computation)` | iota, constant, broadcast, reduce(argmax) |
| 18 | `qsa_gather_prior_raw.10` | `custom-call` | 1.046 | 0.46% | 10 | 104.56 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `null` | `[]` |
| 19 | `qsa_gather_prior_raw.11` | `custom-call` | 0.948 | 0.41% | 10 | 94.78 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `null` | `[]` |
| 20 | `qsa_gather_prior_raw.16` | `custom-call` | 0.939 | 0.41% | 10 | 93.85 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `null` | `[]` |
| 21 | `qsa_gather_prior_raw.13` | `custom-call` | 0.938 | 0.41% | 10 | 93.82 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `null` | `[]` |
| 22 | `qsa_gather_prior_raw.18` | `custom-call` | 0.936 | 0.41% | 10 | 93.56 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `null` | `[]` |
| 23 | `qsa_gather_prior_raw.17` | `custom-call` | 0.935 | 0.41% | 10 | 93.46 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `null` | `[]` |
| 24 | `qsa_gather_prior_raw.12` | `custom-call` | 0.934 | 0.41% | 10 | 93.42 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `null` | `[]` |
| 25 | `qsa_gather_prior_raw.15` | `custom-call` | 0.934 | 0.41% | 10 | 93.38 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `null` | `[]` |
| CC (#47) | `routing_gmm-local-local-g32-m1024-k2048-k2512-n2048-tm32-tk2512-tn2048.45.rows_hbm` | `custom-call` | 0.520 | 0.23% | 10 | 52.03 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#85) | `fused_conv1d_gdn_batched_b16_c1.37` | `custom-call` | 0.396 | 0.17% | 10 | 39.59 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#278) | `output_reduce-t_128_k_8-h_2048.46` | `custom-call` | 0.099 | 0.04% | 10 | 9.92 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#279) | `RPAm-p_512-bq_64_64-bkv_2048_512.16` | `custom-call` | 0.090 | 0.04% | 10 | 9.0 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| CC (#286) | `qsa_write_index_pool_prefill.10` | `custom-call` | 0.077 | 0.03% | 10 | 7.7 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:517:23` | `null` | `[]` |
| CC (#554) | `topk_all_gather_b16_k8_n8_recv.79` | `custom-call` | 0.035 | 0.02% | 10 | 3.55 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#622) | `fused_conv1d_gdn_per_seq_b1_c128.50` | `custom-call` | 0.032 | 0.01% | 10 | 3.2 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#931) | `_softmax_topk_op.51` | `custom-call` | 0.019 | 0.01% | 10 | 1.92 | `vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11` | `null` | `[]` |
| CC (#1102) | `topk_all_gather_b16_k8_n8_send.71` | `custom-call` | 0.017 | 0.01% | 10 | 1.69 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#1199) | `input_pack_b16_d2048_t16.44` | `custom-call` | 0.016 | 0.01% | 10 | 1.57 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |

#### Exact Custom-Call Shapes (`decode_c256`, verbatim from `get_kernel_stats` HLO text)
- **`RPAd-p_512-bq_1_1-bkv_16384_16384.11`** (822.89 us/call, dispatcher `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[128]{0:T(128)}`, `s32[32768]{0:T(1024)}`, `s32[129]{0:T(256)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,128,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[128,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,128,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`qsa_gather_prior_raw.10`** (104.56 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11`)
  - Operands (4): `s32[128,256]{1,0:T(8,128)S(1)}`, `s32[129]{0:T(256)S(1)}`, `s32[128]{0:T(128)S(1)}`, `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[128,8,128]{2,1,0:T(8,128)(2,1)S(1)}`
- **`routing_gmm-local-local-g32-m1024-k2048-k2512-n2048-tm32-tk2512-tn2048.45.rows_hbm`** (52.03 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (7): `s32[256]{0:T(256)}`, `s32[1]{0:T(128)}`, `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}`, `bf16[32,2048,1024]{2,1,0:T(8,128)(2,1)}`, `bf16[32,512,2048]{2,1,0:T(8,128)(2,1)}`, `s32[1024]{0:T(1024)}`, `s32[1024]{0:T(1024)}`
  - Outputs (1): `bf16[1024,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
- **`fused_conv1d_gdn_batched_b16_c1.37`** (39.59 us/call, dispatcher `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (18): `s32[]{:T(128)S(6)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128,1]{1,0:T(8,128)S(1)}`, `f32[128,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[128,1,128]{2,1,0:T(1,128)S(1)}`, `f32[128,1,128]{2,1,0:T(1,128)S(1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[128,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[128,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`output_reduce-t_128_k_8-h_2048.46`** (9.92 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (2): `s32[3840]{0:T(1024)}`, `bf16[1024,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[128,2048]{1,0:T(8,128)(2,1)}`
- **`RPAm-p_512-bq_64_64-bkv_2048_512.16`** (9.0 us/call, dispatcher `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[128]{0:T(128)}`, `s32[32768]{0:T(1024)}`, `s32[129]{0:T(256)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,128,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[128,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,128,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`qsa_write_index_pool_prefill.10`** (7.7 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:517:23`)
  - Operands (8): `s32[128,256]{1,0:T(8,128)}`, `s32[128]{0:T(128)}`, `s32[128]{0:T(128)}`, `s32[128]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[128,128]{1,0:T(8,128)(2,1)S(1)}`, `bf16[128,128]{1,0:T(8,128)(2,1)S(1)}`, `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
- **`topk_all_gather_b16_k8_n8_recv.79`** (3.55 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (7): `s32[1,1,128]{2,1,0:T(1,128)}`, `bf16[1,1,128]{2,1,0:T(2,128)(2,1)}`, `s32[8,1,128]{2,1,0:T(1,128)}`, `bf16[8,1,128]{2,1,0:T(2,128)(2,1)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`
  - Outputs (4): `s32[8,1,128]{2,1,0:T(1,128)}`, `bf16[8,1,128]{2,1,0:T(2,128)(2,1)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`
- **`fused_conv1d_gdn_per_seq_b1_c128.50`** (3.2 us/call, dispatcher `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (20): `s32[]{:T(128)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128,1]{1,0:T(8,128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `f32[128,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[128,1,128]{2,1,0:T(1,128)S(1)}`, `f32[128,1,128]{2,1,0:T(1,128)S(1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[128,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[128,4,128]{2,1,0:T(4,128)(2,1)S(1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`_softmax_topk_op.51`** (1.92 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11`)
  - Operands (1): `f32[16,256]{1,0:T(8,128)S(1)}`
  - Outputs (2): `f32[16,8]{1,0:T(8,128)S(1)}`, `s32[16,8]{1,0:T(8,128)S(1)}`
- **`topk_all_gather_b16_k8_n8_send.71`** (1.69 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (2): `s32[1,1,128]{2,1,0:T(1,128)}`, `bf16[1,1,128]{2,1,0:T(2,128)(2,1)}`
  - Outputs (5): `s32[8,1,128]{2,1,0:T(1,128)}`, `bf16[8,1,128]{2,1,0:T(2,128)(2,1)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`
- **`input_pack_b16_d2048_t16.44`** (1.57 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (1): `bf16[16,2048]{1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)}`

### 8.3 `prefill_32k` (`rank0`, Chip 0 = 2 cores, 5 steps, total active = 3118.340 ms)
| Rank | Trace Name | HLO Op | Self ms (Chip0 2c) | % Active | Occ | Per-Call (us) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1 | `qsa_prefill_fused.87` | `custom-call` | 165.746 | 5.32% | 12 | 13812.14 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `null` | `[]` |
| 2 | `qsa_prefill_fused.88` | `custom-call` | 165.668 | 5.31% | 12 | 13805.67 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `null` | `[]` |
| 3 | `qsa_prefill_fused.86` | `custom-call` | 165.601 | 5.31% | 12 | 13800.05 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `null` | `[]` |
| 4 | `qsa_prefill_fused.83` | `custom-call` | 165.594 | 5.31% | 12 | 13799.53 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `null` | `[]` |
| 5 | `qsa_prefill_fused.85` | `custom-call` | 165.582 | 5.31% | 12 | 13798.51 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `null` | `[]` |
| 6 | `qsa_prefill_fused.84` | `custom-call` | 165.568 | 5.31% | 12 | 13797.35 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `null` | `[]` |
| 7 | `qsa_prefill_fused.89` | `custom-call` | 165.562 | 5.31% | 12 | 13796.83 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `null` | `[]` |
| 8 | `qsa_prefill_fused.82` | `custom-call` | 165.534 | 5.31% | 12 | 13794.54 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `null` | `[]` |
| 9 | `qsa_prefill_fused.80` | `custom-call` | 165.381 | 5.30% | 12 | 13781.71 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `null` | `[]` |
| 10 | `qsa_prefill_fused.81` | `custom-call` | 165.368 | 5.30% | 12 | 13780.63 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16` | `null` | `[]` |
| 11 | `gather_offload_async_done.3` | `async-done` | 49.890 | 1.60% | 10 | 4989.01 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:199:0` | `null` | `[]` |
| 12 | `gather_offload_async_done.2` | `async-done` | 48.357 | 1.55% | 10 | 4835.72 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:199:0` | `null` | `[]` |
| 13 | `gather_offload_async_done.1` | `async-done` | 48.196 | 1.55% | 10 | 4819.56 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:199:0` | `null` | `[]` |
| 14 | `qsa_decode_fused.11` | `custom-call` | 39.418 | 1.26% | 10 | 3941.78 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `null` | `[]` |
| 15 | `qsa_decode_fused.10` | `custom-call` | 39.368 | 1.26% | 10 | 3936.77 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `null` | `[]` |
| 16 | `qsa_decode_fused.13` | `custom-call` | 39.350 | 1.26% | 10 | 3935.02 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `null` | `[]` |
| 17 | `qsa_decode_fused.12` | `custom-call` | 39.328 | 1.26% | 10 | 3932.79 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `null` | `[]` |
| 18 | `qsa_decode_fused.15` | `custom-call` | 39.289 | 1.26% | 10 | 3928.86 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `null` | `[]` |
| 19 | `qsa_decode_fused.14` | `custom-call` | 39.280 | 1.26% | 10 | 3928.02 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `null` | `[]` |
| 20 | `qsa_decode_fused.16` | `custom-call` | 39.130 | 1.25% | 10 | 3913.04 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `null` | `[]` |
| 21 | `qsa_decode_fused.19` | `custom-call` | 39.120 | 1.25% | 10 | 3911.98 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `null` | `[]` |
| 22 | `qsa_decode_fused.17` | `custom-call` | 39.104 | 1.25% | 10 | 3910.37 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `null` | `[]` |
| 23 | `qsa_decode_fused.18` | `custom-call` | 39.027 | 1.25% | 10 | 3902.69 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14` | `null` | `[]` |
| 24 | `all-reduce.5.cloned.1.call-done` | `async-done` | 10.016 | 0.32% | 10 | 1001.56 | `vllm_torchtpu/compilation/tpu_compiler.py:902:0` | `null` | `[]` |
| 25 | `bitcast_reduce_fusion.10` | `loop fusion` | 7.202 | 0.23% | 10 | 720.24 | `vllm/models/qwen4_exp/common/hyperconnection.py:94:0` | `bitcast_reduce_fusion.10 (fused_computation.667)` | copy_fusion, convert, bitcast, broadcast, pad, slice, select, multiply, add, negate, exponential, divide, reduce-precision, reduce, copy |
| CC (#26) | `RPAm-p_512-bq_1024_512-bkv_2048_512.13` | `custom-call` | 5.722 | 0.18% | 10 | 572.23 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| CC (#55) | `fused_conv1d_gdn_per_seq_b1_c128.47` | `custom-call` | 2.278 | 0.07% | 10 | 227.8 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#108) | `routing_gmm-local-local-g32-m65536-k2048-k2512-n2048-tm256-tk2512-tn2048.79.rows_hbm` | `custom-call` | 1.713 | 0.05% | 10 | 171.28 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#244) | `qsa_write_index_pool_prefill.16` | `custom-call` | 1.019 | 0.03% | 10 | 101.89 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:517:23` | `null` | `[]` |
| CC (#285) | `output_reduce-t_8192_k_8-h_2048.45` | `custom-call` | 0.806 | 0.03% | 10 | 80.6 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#327) | `RPAd-p_512-bq_1_1-bkv_16384_16384.17` | `custom-call` | 0.780 | 0.03% | 10 | 78.04 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23` | `null` | `[]` |
| CC (#343) | `qsa_extract_pooled_keys_split.88` | `custom-call` | 0.616 | 0.02% | 12 | 51.35 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:747:26` | `null` | `[]` |
| CC (#1529) | `fused_conv1d_gdn_batched_b16_c1.47` | `custom-call` | 0.112 | 0.00% | 10 | 11.25 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `null` | `[]` |
| CC (#1707) | `qsa_gather_prior_raw.10` | `custom-call` | 0.090 | 0.00% | 10 | 8.97 | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11` | `null` | `[]` |
| CC (#1753) | `topk_all_gather_b1024_k8_n8_recv.44` | `custom-call` | 0.079 | 0.00% | 10 | 7.94 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#2122) | `_softmax_topk_op.41` | `custom-call` | 0.050 | 0.00% | 10 | 4.96 | `vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11` | `null` | `[]` |
| CC (#2209) | `input_pack_b1024_d2048_t512.48` | `custom-call` | 0.048 | 0.00% | 10 | 4.78 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |
| CC (#2454) | `_copy_fn.23` | `custom-call` | 0.038 | 0.00% | 10 | 3.82 | `vllm_torchtpu/kernels/pool_adapters.py:435:11` | `null` | `[]` |
| CC (#2990) | `topk_all_gather_b1024_k8_n8_send.45` | `custom-call` | 0.018 | 0.00% | 10 | 1.84 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `null` | `[]` |

#### Exact Custom-Call Shapes (`prefill_32k`, verbatim from `get_kernel_stats` HLO text)
- **`qsa_prefill_fused.87`** (13812.14 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:1416:16`)
  - Operands (12): `s32[256]{0:T(256)S(1)}`, `s32[64]{0:T(128)S(1)}`, `f32[2]{0:T(128)S(1)}`, `s32[64,4,32,128]{3,2,1,0:T(8,128)S(1)}`, `s32[64,4,32,128]{3,2,1,0:T(8,128)S(1)}`, `bf16[64,4,128,128]{3,2,1,0:T(8,128)(2,1)S(1)}`, `bf16[64,4,128,256]{3,2,1,0:T(8,128)(2,1)}`, `bf16[4,128,128]{2,1,0:T(8,128)(2,1)S(1)}`, `bf16[1,128,128]{2,1,0:T(8,128)(2,1)S(1)}`, `bf16[256,128,128]{2,1,0:T(8,128)(2,1)}`, `bf16[1,8,128]{2,1,0:T(8,128)(2,1)S(1)}`, `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[64,4,128,256]{3,2,1,0:T(8,128)(2,1)}`
- **`qsa_decode_fused.11`** (3941.78 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:2013:14`)
  - Operands (10): `s32[128,256]{1,0:T(8,128)}`, `s32[8192]{0:T(1024)}`, `s32[8192]{0:T(1024)}`, `s32[8192]{0:T(1024)S(1)}`, `f32[2]{0:T(128)S(1)}`, `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)S(1)}`, `bf16[8192,8,256]{2,1,0:T(8,128)(2,1)}`, `bf16[256,128]{1,0:T(8,128)(2,1)S(1)}`, `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[8192,8,256]{2,1,0:T(8,128)(2,1)}`
- **`RPAm-p_512-bq_1024_512-bkv_2048_512.13`** (572.23 us/call, dispatcher `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[128]{0:T(128)}`, `s32[32768]{0:T(1024)}`, `s32[129]{0:T(256)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,8192,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,8192,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`fused_conv1d_gdn_per_seq_b1_c128.47`** (227.8 us/call, dispatcher `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (20): `s32[]{:T(128)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128,1]{1,0:T(8,128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `f32[8192,1,1024]{2,1,0:T(1,128)}`, `f32[8192,1,128]{2,1,0:T(1,128)}`, `f32[8192,1,128]{2,1,0:T(1,128)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[8192,4,128]{2,1,0:T(4,128)(2,1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[8192,4,128]{2,1,0:T(4,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`routing_gmm-local-local-g32-m65536-k2048-k2512-n2048-tm256-tk2512-tn2048.79.rows_hbm`** (171.28 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (7): `s32[256]{0:T(256)}`, `s32[1]{0:T(128)}`, `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}`, `bf16[32,2048,1024]{2,1,0:T(8,128)(2,1)}`, `bf16[32,512,2048]{2,1,0:T(8,128)(2,1)}`, `s32[65792]{0:T(1024)}`, `s32[65792]{0:T(1024)}`
  - Outputs (1): `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
- **`qsa_write_index_pool_prefill.16`** (101.89 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:517:23`)
  - Operands (8): `s32[128,256]{1,0:T(8,128)}`, `s32[8192]{0:T(1024)}`, `s32[8192]{0:T(1024)}`, `s32[8192]{0:T(1024)S(1)}`, `s32[64]{0:T(128)S(1)}`, `bf16[8192,128]{1,0:T(8,128)(2,1)S(1)}`, `bf16[8192,128]{1,0:T(8,128)(2,1)S(1)}`, `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
- **`output_reduce-t_8192_k_8-h_2048.45`** (80.6 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (2): `s32[84480]{0:T(1024)}`, `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[8192,2048]{1,0:T(8,128)(2,1)}`
- **`RPAd-p_512-bq_1_1-bkv_16384_16384.17`** (78.04 us/call, dispatcher `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1916:23`)
  - Operands (10): `s32[128]{0:T(128)}`, `s32[32768]{0:T(1024)}`, `s32[129]{0:T(256)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,8192,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[1,8192,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`qsa_extract_pooled_keys_split.88`** (51.35 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:747:26`)
  - Operands (3): `s32[256]{0:T(256)S(1)}`, `s32[1]{0:T(128)}`, `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (2): `bf16[256,128,128]{2,1,0:T(8,128)(2,1)S(1)}`, `bf16[1,1,8,128]{3,2,1,0:T(8,128)(2,1)S(1)}`
- **`fused_conv1d_gdn_batched_b16_c1.47`** (11.25 us/call, dispatcher `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15`)
  - Operands (18): `s32[]{:T(128)S(6)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[128,1]{1,0:T(8,128)S(1)}`, `f32[8192,1,1024]{2,1,0:T(1,128)}`, `f32[8192,1,128]{2,1,0:T(1,128)}`, `f32[8192,1,128]{2,1,0:T(1,128)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`, `bf16[8192,4,128]{2,1,0:T(4,128)(2,1)}`, `f32[4,1,1024]{2,1,0:T(1,128)S(1)}`, `f32[4]{0:T(128)S(1)}`, `bf16[4]{0:T(256)(128)(2,1)S(1)}`
  - Outputs (2): `bf16[8192,4,128]{2,1,0:T(4,128)(2,1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`qsa_gather_prior_raw.10`** (8.97 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:197:11`)
  - Operands (4): `s32[128,256]{1,0:T(8,128)}`, `s32[129]{0:T(256)S(1)}`, `s32[8192]{0:T(1024)}`, `bf16[3729408,1,2,256]{3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[128,8,128]{2,1,0:T(8,128)(2,1)S(1)}`
- **`topk_all_gather_b1024_k8_n8_recv.44`** (7.94 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (7): `s32[1,1,8192]{2,1,0:T(1,128)}`, `bf16[1,1,8192]{2,1,0:T(2,128)(2,1)}`, `s32[8,1,8192]{2,1,0:T(1,128)}`, `bf16[8,1,8192]{2,1,0:T(2,128)(2,1)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`
  - Outputs (4): `s32[8,1,8192]{2,1,0:T(1,128)}`, `bf16[8,1,8192]{2,1,0:T(2,128)(2,1)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`
- **`_softmax_topk_op.41`** (4.96 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/router.py:39:11`)
  - Operands (1): `f32[1024,256]{1,0:T(8,128)S(1)}`
  - Outputs (2): `f32[1024,8]{1,0:T(8,128)S(1)}`, `s32[1024,8]{1,0:T(8,128)S(1)}`
- **`input_pack_b1024_d2048_t512.48`** (4.78 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (1): `bf16[1024,2048]{1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[1024,8,2,128]{3,2,1,0:T(2,128)(2,1)}`
- **`_copy_fn.23`** (3.82 us/call, dispatcher `vllm_torchtpu/kernels/pool_adapters.py:435:11`)
  - Operands (3): `s32[8]{0:T(128)S(1)}`, `s32[8]{0:T(128)S(1)}`, `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
  - Outputs (1): `bf16[7284,512,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`
- **`topk_all_gather_b1024_k8_n8_send.45`** (1.84 us/call, dispatcher `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15`)
  - Operands (2): `s32[1,1,8192]{2,1,0:T(1,128)}`, `bf16[1,1,8192]{2,1,0:T(2,128)(2,1)}`
  - Outputs (5): `s32[8,1,8192]{2,1,0:T(1,128)}`, `bf16[8,1,8192]{2,1,0:T(2,128)(2,1)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`, `s32[]{:S(2)}`

---

## 9. Saved Raw Tool Outputs
All raw XProf outputs, Events DB query pointers, LLO static analyses, HLO neighborhoods, and `sol_e2e_gaps.json` are preserved under:
`~/.tpu-agent-suite/runs/<RUN_ID>/artifacts/tpu-diagnostics/`
- `decode_c16/`: `hosts.json`, `inspect_rank*.json`, `edb_info_rank*.json`, `dir_get_kpi_metrics.json`, `dir_get_overview.json`, `dir_get_roofline_model.json`, `dir_get_top_hlo_ops.json`, `dir_get_hlo_stats.json`, `dir_get_hlo_op_profile_cat.json`, `dir_get_step_trace.json`, `dir_get_kernel_stats.json`, `dir_check_host_boundness.json`, `r0_get_kpi_metrics.json`, `r0_get_overview.json`, `r0_get_roofline_model.json`, `r0_get_hlo_stats_all_full_payload.json`, `r0_get_top_hlo_ops_all_full_payload.json`, `r0_get_kernel_stats_full.json`, `r0_get_memory_profile.json`, `r0_get_peak_allocations.json`, `r0_get_kernel_utilization.json`, `r0_get_llo_analysis_full_payload.json`, `r0_llo_list_ops.json`, `r0_llo_*_{spills,register_pressure,opcodes}.json`, `r0_analyze_async_overlap.json`, `r0_edb_modules_ptr.json`, `r0_edb_host_ptr.json`, `rank*_edb_balance_ptr.json`, `r0_gv_lmhead.txt`, `r0_gv_main_short.txt`.
- `decode_c256/`: matching full suite + `r0_nb_main_*.json`, `r0_gv_sampler.txt`, `r0_gv_main_short.txt`.
- `prefill_32k/`: matching full suite + `r0_edb_per_step_qsa_ptr.json`, `r0_nb_main_*.json`, `r0_gv_main_short.txt`.
- `sol_e2e_gaps.json` (and refreshed `../e2e_gap_closure.json` / `../e2e_gap_closure.md`).
- `profiling_result.json` (schema-validated `profiling-result` JSON).
