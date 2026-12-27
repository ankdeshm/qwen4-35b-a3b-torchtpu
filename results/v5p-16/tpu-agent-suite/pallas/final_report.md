# Final Report — TPU Pallas/Mosaic QSA Kernel (`qsa-attention-hyp2`)

**Verdict:** **`win`** (`status: patched`, `applies_to.exit_code: 0`, zero regressions across all 5 phases, 17/17 accuracy cells PASS, 5/5 open-tail fault control PASS, `0 B` VMEM VREG spills across all shipped kernels).

---

## 1. Target Block, Operating Points, Hardware & Denominator

- **Block:** `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:qsa_attention` (base commit `2560c81b28eb726714a90f463c00a9d11266ebb2`, verbatim incumbent md5 `85e854ff858748fbc964b01893e44252`).
- **Model & Served Cell:** `Qwen/Qwen4-35B-A3B`, `isl=32768`, `osl=256`, `concurrency=1`, `TP=4, DP=1, EP=1` (`2x2x1`), `--max-model-len 131072 --max-num-batched-tokens 8192 --max-num-seqs 64 --gpu-memory-utilization 0.90 --kv-cache-dtype auto --enable-prefix-caching`.
- **Per-Device Geometry (`TP=4`):** `H_q=4`, `H_kv=1`, `D=256`, `H_idx=4`, `D_idx=128`, `rotary_dim=64`, `compress_ratio=4`, `topk_blocks=512`, `page_tokens=544` (`136` blocks/page), `max_pages=244`, `num_pages=5730` (`557.056 KB` / `544 KiB` per 5D page).
- **Precisions:** `q`, `k_cache` (`main_pool`), `v_cache` (`main_pool`), `index_q`, `index_pool`, `out`: `bf16` storage/movement with `fp32` accumulation; `block_tables`/`positions`/`query_start_loc`/`seq_lens`: `int32`; `kv_scales`: `fp32`.
- **Target Hardware & Stack:** Single Cloud TPU v5p chip (`v5p|2x2x4|16|-`, compute profile `v5p16-qwen4`, pod `qwen4-vllm-v5p16-0`): Megacore `2` TensorCores (`4` MXUs/TC, `64` VREGs/TC, `64 MiB` physical VMEM/TC [`63.94 MiB` usable], `1 MiB` SMEM/TC, `1,382.4 GB/s` HBM/TC = `2,764.8 GB/s` chip datasheet [`2,460 GB/s` `tpu_info`], `229.5 TFLOP/s` BF16/TC = `459 TFLOP/s` chip) + `4` SparseCores (`16` subcores × `8` lanes). Software: `jax 0.12.0`, `jaxlib 0.12.0`, `libtpu 0.0.50` `[measured: job-20261226073305-5ebfcc]`.
- **Denominator (`T_block / T_step`) & Overlap Bound:**
  - **Prefill (32K, 10 QSA layers):** `91.8%` of Chunk 2 on base stack (`2,572.6 / 2,801.9 ms`) `[measured: qwen4_v5p_32k_report.md]`; `71.6%` (`3,110.8 / 4,347.2 ms`) after pure-JAX code-arm `hyp/1-qsa-code` `[measured: iter5b_32k_vs_iter1b_diagnosis.md]`. Overlap with non-QSA layers: `0%` (`max = sum`).
  - **Decode (32K, c=1, 10 QSA layers):** `30.6%` (`4.338 / 14.189 ms/step`) on base stack `[measured: qwen4_v5p_32k_report.md]`; `29.8%` (`3.042 / 10.196 ms/step`) after code-arm `[measured: iter5b_32k_vs_iter1b_diagnosis.md]`. Overlap: `0%`.

---

## 2. Headline Results (Interleaved Zero-CSE `bench_v2`, Replicated Across Independent TPU Jobs)

All headline numbers are `[measured]` M-sweep least-squares slopes (`M in {1, 2}` for prefill, `M in {1, 4, 8}` for decode; `3` interleaved rounds per job, `9` prefill / `24` decode reps per round) using zero-CSE `instruments/bench_v2.py` (md5 `4dca8fa8a4d4af4ac11218b1a6aee7de`) against verbatim Arm 0 incumbent (`qsa.py` md5 `85e854ff858748fbc964b01893e44252`) in the identical job. The shipped kernel (`final/kernel_patch.diff`, commit `061c63e550ca6d5254f8958e5b38de66634a06c9`, `qsa.py` md5 `63a0dc6d71d89179c61094fa6743623e`) combines the exact zero-spill fused prefill kernel (`n=3` independent TPU jobs: Probes 05, 06b, 07) with the exact zero-spill unified register-unpack decode kernel (`n=2` independent TPU jobs: Probes 06b, 07).

| Phase Cell (`spec_v2.py`) | Incumbent Arm 0 (Probe 07, `job-20261226212425-e22ba5`) | **Patched Final** (Probe 07, `job-20261226212425-e22ba5`) | **Speedup (Delta %)** | Independent-Job Replicates of Shipped Kernel (`slope_us`) | `bench_v2` `spread_pct_mhi` / `hoist` / `R²` | XProf Active Time (`stageB_v2` / `stageB_r2` LLO) |
|---|---:|---:|---:|---|---|---:|
| **`prefill`** (`T=8192, 1 req, kv=24576`, 46 pg, corr.) | `219,373.25 us` | **`13,415.18 us`** | **`16.35×` (`-93.88%`)** | **`n=3`**: `13,435.03` (P05), `13,430.89` (P06b), `13,415.18` (P07) — range `0.15%` | `0.12%` / `1.99×` / `1.000000` | `13,237.48 us` (`0 B` spills) |
| **`prefill_uniform`** (`T=8192, 1 req, kv=24576`, i.i.d.) | `219,301.65 us` | **`13,403.97 us`** | **`16.36×` (`-93.89%`)** | **`n=3`**: `13,400.53` (P05), `13,435.52` (P06b), `13,403.97` (P07) — range `0.26%` | `0.12%` / `1.99×` / `1.000000` | — |
| **`decode_first`** (`B=16, 1 live, kv=32768`, 61 pg) | `404.38 us` | **`158.43 us`** | **`2.55×` (`-60.82%`)** | **`n=2`**: `155.80` (P06b), `158.43` (P07) — range `1.69%` | `2.15%` / `3.83×` / `0.999606` | `135.46 us` (`0 B` spills) |
| **`decode_last`** (`B=16, 1 live, kv=33024`, 61 pg) | `481.99 us` (`+19.2%` cliff) | **`155.73 us`** (`-1.7%` vs first; **zero cliff**) | **`3.09×` (`-67.69%`)** | **`n=2`**: `156.49` (P06b), `155.73` (P07) — range `0.49%` | `1.99%` / `3.94×` / `0.999857` | — |
| **`ragged_decode`** (`B=16, 8 live, kv=32768..33024`, 488 pg) | `2,617.77 us` | **`448.22 us`** (`56.03 us/req`) | **`5.84×` (`-82.88%`)** | **`n=2`**: `449.68` (P06b), `448.22` (P07) — range `0.33%` | `2.20%` / `5.62×` / `0.999978` | `432.42 us` (`0 B` spills) |

**Compilation & HLO Cleanliness (Probe 07, `job-20261226212425-e22ba5`):**
- `prefill`: `M=1` compile `2.46s` (vs `4.26s` incumbent), `tpu_custom_call: 5 -> 10` (`scales=True`), `fusion: 60 -> 122` (vs `110 -> 224`), `while=0`, `sort=0` (vs `4 -> 8`), `0` SparseCore ops.
- `decode_first` / `decode_last` / `ragged_decode`: `M=1` compile `0.47–0.48s` (vs `3.54–3.74s` incumbent, **~8× faster compile**), `tpu_custom_call: 3 -> 24` (`scales=True`), `fusion: 30 -> 255` (vs `109 -> 894`), `while=0`, `sort=0` (vs `4 -> 32`), `0` SparseCore ops.

---

## 3. Roofline Floors, F2 Legality & Residual Bottleneck Accounting

All floors `[modelled]` from `roofline/qsa_attention_roofline.md` and `WHITEBOARD.v3.md`:

| Phase | F1 Sparse Floor `[modelled]` | F2 Fused Floor `[modelled]` | F2 Legality | Fixed-5D-Layout / Dense-Stream Physical Ceiling `[modelled]` | Shipped Measured (`P07`) | Gap to Fixed-5D Ceiling | What Binds Shipped Kernel `[measured/LLO]` |
|---|---:|---:|---|---:|---:|---:|---|
| `prefill` / `prefill_uniform` | `435 us` (`MXU+VPU`) | `366 us` (`243 us` ovlp) | Stage 1 pre-kernel required for Megacore TC0↔TC1 barrier; Stage 2+3 fused in VMEM (`legal`) | `~1,930 us` tile-causal dense page-stream (`1.52 ms` MXU + `0.41 ms` VPU; HBM DMA `0.49 ms`) | `13,415 us` (`13,237 us` XProf active) | `6.95×` | `qsa_prefill_fused.1` (`12,867 us`, `97.2%`): dense all-page Phase 3 FlashAttention (`~24,440` sub-tiles/core), 5D `T(2,128)(2,1)` KV unpack (`~890` instr/chunk), and 17-step 4-way BS4 VALU (`~7.6M` instr/core). Random 4-tok union DMA measured only `409.9 GB/s` (`3.93 ms` DMA alone), ruling out union gathering. |
| `decode_first` / `decode_last` | `1.56 us` (compact) | `1.54 us` (compact) | **LEGAL** (`2.0 MiB` VMEM, 1 kernel for Stage 2+3) | `13.05 us` 2-core / `26.1 us` 1-core whole-page 5D `index_pool` DMA (`34.0 MB` index + `2.1 MB` KV) | `158.4 / 155.7 us` (`135.5 us` XProf active) | `5.2×` vs 1-core 5D DMA | `qsa_decode_fused` (`96.8 us`, `71.4%`: 93.75% wasted `index_pool` HBM bytes + 512 tiny `4 KiB` KV DMAs + scalar bit-scan) + `32.4 us` (`23.9%`) surrounding XLA prep/RoPE + `6.3 us` pool update. |
| `ragged_decode` (`8` reqs) | `~12.5 us` (compact) | `~12.3 us` (compact) | **LEGAL** (`2.0 MiB` VMEM, 2-core strided) | `104.39 us` 2-core 5D whole-page DMA (`488` pages = `288.62 MB`) | `448.2 us` (`432.4 us` XProf active) | `4.14×` vs 2-core 5D DMA | `qsa_decode_fused` (`389.5 us`, `90.1%`: `271.8 MB` whole-page `index_pool` HBM read [93.75% wasted bytes, `~100–115 us`] + `4,096 × 4 KiB` random KV DMAs at `~410 GB/s` [`~41+ us`] + `2,048`/core scalar bit-scan) + `33.9 us` XLA prep. |

---

## 4. Stage Progression, Forward Ladder & M8/M9 Attribution Table

### 4.1 Complete Forward Ladder (Interleaved Zero-CSE `bench_v2`, Jobs `ef7b6e`, `28fd1e`, `e22ba5`)

| Rung | Description | `prefill` (us) | `prefill_uniform` (us) | `decode_first` (us) | `decode_last` (us) | `ragged_decode` (us) | Source Job |
|---|---|---:|---:|---:|---:|---:|---|
| **0. Incumbent** | Verbatim pure-JAX `qsa.py` (SC offloads, `51.6 GB` KV gather, XLA `sort`, `16`-iter decode scan) | `219,216.2` | `219,167.9` | `402.8` | `480.4` | `2,619.6` | `job-20261226204515-28fd1e` |
| **1. Stage A (`v1_stageA_r2`)** | Unfused Pallas TC kernels (`0` SC ops, SMEM `block_tables`, VMEM BS top-k, TC async DMAs; still had `264 KiB` spills, `S32->F32` sum, `searchsorted`, Core-1 idle on ragged) | `36,089.4` (`6.07×`) | `36,198.9` (`6.05×`) | `220.3` (`1.83×`) | `219.8` (`2.19×`) | `1,153.5` (`2.27×`) | `job-20261226204515-28fd1e` |
| **2. Stage B v2 (`v2_stageB`)** | F2 single-call fusion (`sel_bits`/`packed` HBM deleted), 0-spill VMEM (`264 -> 0 KiB`), split-aligned 128+8 pooled keys, 4-way BS4, vectorized `_token_requests`, strided 2-core Megacore, 2-core 1-req split | `13,430.9` (`16.32×`) | `13,435.5` (`16.31×`) | `163.5` (`2.46×`) | `164.7` (`2.92×`) | `476.2` (`5.50×`) | `job-20261226204515-28fd1e` |
| **3. Shipped Final (`patched_final`)** | Keeps `v2_stageB` zero-spill prefill + upgrades decode to `v3_stageB_r2_no1req` (8-sublane register-only KV unpack `21.2×` fewer `VST`, pipelined `VMEM->SMEM` DMAs, 2-probe Smart BS2, unified single-call decode removing 1-req XLA glue) | **`13,415.2`** (`16.35×`) | **`13,404.0`** (`16.36×`) | **`158.4`** (`2.55×`; P06b `155.8`) | **`155.7`** (`3.09×`; P06b `156.5`) | **`448.2`** (`5.84×`; P06b `449.7`) | `job-20261226212425-e22ba5` |

### 4.2 Direct M8/M9 Lever & Leave-One-Out Attribution Table (All `[measured]`)

| Lever | Mechanism | Backing Arm (Job) | `prefill` Delta | `decode_first` / `decode_last` Delta | `ragged_decode` Delta | Status |
|---|---|---|---:|---:|---:|---|
| **Stage A TC Pallas replacement** | Eliminates SC offloads (`59.7%` prefill / `21.6%` decode), `51.6 GB` materialized KV gather, `copy.101/5245`, XLA `sort`, and 16-iter decode scan | `v1_stageA_r2` vs `incumbent` (`job-20261226204515-28fd1e`) | **`-183,126.8 us`** (`-83.54%`) | **`-182.5` / `-260.7 us`** (`-45.3%` / `-54.3%`) | **`-1,466.1 us`** (`-55.97%`) | `[measured]` |
| **Stage B F2 fusion + 0-spill + split-aligned keys + BS4 + strided + vec `_token_requests`** | Deletes `124 MiB` `sel_bits` & `1.94 MiB` `packed` HBM handoffs, cuts VMEM spills `264 -> 0 KiB`, eliminates `136->256` padding & `S32->F32` inner sums | `v2_stageB` vs `v1_stageA_r2` (`job-20261226204515-28fd1e`) | **`-22,658.5 us`** (`-62.78%`) | **`-56.8` / `-55.1 us`** (`-25.8%` / `-25.1%`) | **`-677.3 us`** (`-58.72%`) | `[measured]` |
| **↳ Leave-one-out: Strided 2-core Megacore `grid=(2, N//2)`** | Balances left-packed active slots `0..7` in `B=16` across TC0/TC1 (eliminating Core-1 idle) and balances causal triangular prefill tiles | `ablate_unstrided` vs `patched_final` (`job-20261226212425-e22ba5`) | **`-1,184.9 us`** (`-8.12%`; uniform `-1,195.7 us`) | `-0.43` / `-0.43 us` (expected null, 1 req) | **`-351.1 us`** (`-43.93%`, **`1.78×`**) | `[measured]` |
| **↳ Leave-one-out: Vectorized `_token_requests`** | Replaces `jnp.searchsorted` XLA `while`-loop with single vectorized compare-sum for `num_reqs <= 128` | `ablate_searchsorted` vs `patched_final` (`job-20261226212425-e22ba5`) | **`-551.6 us`** (`-3.95%`; uniform `-575.0 us`) | **`-17.8` / `-18.9 us`** (`-10.1%` / `-10.8%`) | **`-21.8 us`** (`-4.63%`) | `[measured]` |
| **Stage B r2 decode upgrade (8-sublane register KV unpack + pipelined VMEM->SMEM + Smart BS2 + no 1-req split)** | Cuts decode static `LOAD_STORE` `4.77×` (`VST` `21.2×`, `0` KV unpack `VST`), pipelines `32` `VMEM->SMEM` DMAs, drops `1-req` XLA glue `-13.05 us` | `v3_stageB_r2_no1req` vs `v2_stageB` (`job-20261226204515-28fd1e`) | `0.0 us` (prefill unchanged) | **`-7.7` / `-8.2 us`** (`-4.7%` / `-5.0%`) | **`-26.5 us`** (`-5.56%`) | `[measured]` |
| **Ladder Composition Residual (M9)** | Top of Probe 06b ladder (`v2_stageB` prefill `13,430.9 us` + `v3_stageB_r2_no1req` decode `155.8 / 156.5 / 449.7 us`) vs independent Probe 07 `patched_final` (`13,415.2 / 158.4 / 155.7 / 448.2 us`) | P06b vs P07 (`28fd1e` vs `e22ba5`) | `-0.12%` (`< 3%`) | `+1.69%` / `-0.49%` (`< 3%`) | `-0.32%` (`< 3%`) | `[measured; PASS <3%]` |

### 4.3 Rejected Levers & Measured Nulls (With Exact Axis & Mechanism)

| Rejected Lever | Axis / Config Tested | Measured Result | Exact Mechanism (`stageB_r2_report.md` & Micro-Fact) |
|---|---|---|---|
| **2-core 1-req decode split (`_run_1req_2core`)** | `decode_first`, `decode_last`, `ragged_decode` (`v3_stageB_r2` vs `v3_stageB_r2_no1req`, `job-20261226204515-28fd1e`) | **Null / slight loss:** `156.04` vs `155.80 us` (`decode_first`), `157.12` vs `156.49 us` (`decode_last`), `453.23` vs `449.68 us` (`ragged_decode`); `+40%` compile time, `+2` custom calls | Added `14` extra XLA ops (`+13.05 us`: `argmax`, `dynamic_slice`, 2-core FlashDecoding merge), HBM `scores_split_hbm` round-trip, and 100%-duplicated Phase 2/3 across both cores. Deleted cleanly (~450 LOC removed). |
| **Prefill `@pl.when(chunk_active)` / `@pl.when(sub_active)` sparse skip + 64-row BS2 + hoisted `pos_all`/`tail_lo_all`** | `prefill` & `prefill_uniform` (`v3_stageB_r2` vs `v2_stageB`, `job-20261226204515-28fd1e`) | **Regression:** `+922.4 us` (`+6.87%`) on `prefill` (`14,353` vs `13,431 us`), `+1,499.1 us` (`+11.16%`) on `prefill_uniform` (`14,935` vs `13,436 us`) | Although 8-sublane unpack cut `_unpack_128_chunk` `6.60×` (`495 -> 75` bundles), `@pl.when(sum(mask)>0.5)` emitted `VPU->Scalar` stalls (`403` bundles/chunk + `198` bundles/sub-tile, inflating active pages `+28.3%` to `18,158` vs `14,154` bundles) and 64-row BS2 + hoisted 32-VREG `pos_all`/`tail_lo_all` overflowed VREG `75/64`, adding `52.00 KiB` VMEM spills. Reverted prefill to zero-spill `v2_stageB`. |
| **Prefill union-block random `4 KiB` HBM gather** | `128` query tiles × `3,072` random 4-tok (`4 KiB`) blocks = `1.61 GB` (`job-20261226204515-28fd1e` micro-fact) | **Rejected (`409.9 GB/s`):** `3,928.82 us` DMA alone (`m1=4,167.89`, `m2=8,096.70 us`) | Small `4 KiB` non-contiguous TC DMAs hit a `6.75×` bandwidth cliff vs peak `2,765 GB/s`, costing `8×` more DMA time (`3.93 ms`) than sequential 544-token page streaming (`0.49 ms`). |

---

## 5. Correctness, Float64 Oracle & Fault-Control Catch Rates (M7)

Verified on the **exact patched installed `vllm_torchtpu.models.qwen4_exp.kernels.qsa`** in Probe 07 (`job-20261226212425-e22ba5`, `confirm_m8m9_result.json`) against both verbatim backed-up incumbent (`incumbent_qsa.py`, md5 `85e854ff858748fbc964b01893e44252`) and the independent `float64` NumPy oracle (`test_accuracy_v2.py`, md5 `eae4134dbcd7713a6ef90ce68d410366`):

- **12/12 `test_accuracy_v2` cells PASS:**
  - All 5 phase cells (`prefill`, `prefill_uniform`, `decode_first`, `decode_last`, `ragged_decode`): `max_abs_ref <= 2.4414e-4` (1 BF16 ULP), `idx_max_abs_ref = 0.0000e+00` (bit-exact `index_pool`!), `oracle_max_abs` matches incumbent (`1.05e-4` to `4.34e-3`).
  - All 7 edge cells (`edge_kv1_single_tok`, `edge_dense_boundary`, `edge_page_straddle_mixed_sparse`, `edge_fp8_nan_nonpow2_scales`, `edge_nondiv_page_ratio`, `edge_decode_open_tail`, `edge_max_batch_64`): `max_abs_ref <= 1.2207e-4`, `idx_max_abs_ref = 0.0000e+00`, exact fallback verified for FP8 and non-standard shapes.
- **5/5 Production Pallas Stress Tests PASS (all `tpu_custom_call > 0`, `nan_mask_match = True`):**
  - `prod_dense_only_kv100`: `max_ref=0.0`, `idx_ref=0.0`, `cc=3`.
  - `prod_sparse_straddle_kv2060`: `max_ref=2.4414e-4`, `idx_ref=0.0`, `cc=5`.
  - `prod_pallas_nan_nonpow2_prefill` (unwritten pool slots filled with `NaN`, `kv_scales=(0.73, 1.37)`): `max_ref=4.8828e-4`, `idx_ref=0.0`, `nan_ok=True`, `cc=5`.
  - `prod_pallas_nan_nonpow2_decode` (open tail `kv=33023` with token 3 `NaN`, `kv_scales=(0.73, 1.37)`): `max_ref=2.4414e-4`, `idx_ref=0.0`, `nan_ok=True`, `cc=3`.
  - `prod_pallas_multireq_t128` (`T=128`, 2 active requests, `NaN` unwritten slots): `max_ref=2.4414e-4`, `idx_ref=0.0`, `nan_ok=True`, `cc=5`.
- **M7 Positive Fault-Control Catch Rates:**
  - `prefill`: **5/5** caught (`blind=[]`).
  - `ragged_decode`: **5/5** caught (`blind=[]`).
  - `edge_page_straddle_mixed_sparse`: **5/5** caught (`blind=[]`).
  - `edge_decode_open_tail`: **5/5** caught (`blind=[]`).
  - `decode_first` (`kv=32768`) & `decode_last` (`kv=33024`): **4/5** caught (`blind=['F4_dropped_tail']` — structurally N/A because `kv_len % 4 == 0` has `0` open tail tokens; `F4` is actively discriminated on `ragged_decode` and `edge_decode_open_tail` where `kv_len % 4 != 0`).

---

## 6. Cost-Class Coverage, Affordances Audit, Unit-Trading Verdicts & Re-Freezes

### 6.1 Cost-Class Coverage (Including Unexamined Rows)
1. **Structural elimination:** `examined` — deleted `51.6 GB` KV gather, `copy.101`/`5245` retile, SC `block_tables` lookup, `3*T` prior gather, XLA `sort`, `124 MiB` `sel_bits`, `1.94 MiB` `packed_hbm`, and 1-req glue (`[measured]`).
2. **Bulk memory traffic:** `examined` — prefill HBM traffic `53.35 GB -> 1.36 GB` (`0.49 ms` HBM floor); decode fixed at `34.0 MB` (`decode_first`) / `271.8 MB` (`ragged_decode`) whole-page `index_pool` reads due to fixed 5D contract (`[measured/modelled]`).
3. **Per-element ALU in innermost body:** `examined` — eliminated `S32->F32` inner sums, replaced decode `BS4` with 2-probe Smart `BS2`, and eliminated decode 1-sublane KV unpack storm (`4.77×` less `LOAD_STORE`, `21.2×` fewer `VST`) (`[measured/LLO]`).
4. **Cross-lane serializing ops:** `examined` — zero `cumsum` on common path, zero XLU `jnp.repeat`, zero `S32` inner reductions; verified V2S reduction-branch penalty (`@pl.when(sum>0.5)`) and kept it out of shipped prefill (`[measured/LLO]`).
5. **Bank / port conflicts:** **`UNEXAMINED`** (no SparseCore bank-strided tables in TC kernel; `prefill` vs `prefill_uniform` showed `<0.1%` distribution delta [`13,415.2` vs `13,404.0 us`], consistent with zero conflict sensitivity in page-streaming, but dedicated TC VMEM bank-conflict microbenchmarks were not run).
6. **Launch / fixed overhead:** `examined` — fused Stage 2+3 into 1 kernel (`5` prefill / `3` decode `tpu_custom_call`s), replaced `jnp.searchsorted` (`-552 us` prefill / `-18..-22 us` decode), and deleted 1-req split glue (`-13.05 us` XLA ops) (`[measured]`).
7. **Boundary & layout handoff:** `examined` — native `{4,3,2,1,0:T(2,128)(2,1)}` preserved end-to-end; 8-sublane `pl.ds(d, N, 2)` register unpack eliminates intermediate `k_vmem`/`v_vmem` in decode (`[measured/LLO]`).
8. **Inter-unit concurrency:** `examined` — double-buffered HBM↔VMEM DMAs overlapped with MXU/VPU, pipelined `VMEM->SMEM` DMAs in decode (`_pack_start` + `_drain_v2s`), and strided 2-core Megacore (`-351.1 us` ragged / `-1,185 us` prefill) (`[measured/LLO]`).

### 6.2 Implementation Affordances Audit (Including Absent Rows)
- **Present & verified in LLO (`8/10`):** double-buffered HBM→VMEM DMAs (`page_bufs`, `kv_bufs`, `pk_bufs`); async late-waited VMEM→HBM writes (`out_specs` + double-buffered `qsa_write_index_pool_prefill`); narrower tail body (single `4 KiB` decode tail DMA, `n_kv_pages`-bounded prefill loop); zero-trip fast paths (`@pl.when(sparse_smem[t] != 0)`, `@pl.when(has_excess)`); per-call setup hoisted (`M1`); epilogue overlapped with `out_specs`; accumulators resident in VMEM (`o_acc`/`m_acc`/`l_acc`, `0` HBM partial-sum round trips); strided `parallel` Megacore grid; scalar-prefetched SMEM metadata.
- **Absent (`2/10`):**
  1. **`no host-computable work inside the jit` — `ABSENT (partial)`:** `32.4–33.9 us` of tiny surrounding XLA prep/RoPE/pad ops remain outside Pallas in decode (`23.9%` of `decode_first`, `7.8%` of `ragged_decode`), and `296.6 us` (`2.2%`) in prefill; fusing RoPE/RMSNorm/padding into Pallas was deferred as secondary to the core attention kernels.
  2. **`8-sublane KV unpack inside prefill` — `ABSENT (deferred follow-up)`:** `v3_stageB_r2` proved 8-sublane unpack cuts prefill `_unpack_128_chunk` `6.60×` (`495 -> 75` bundles), but it was paired with V2S sparse-skip branches and 64-row spills in Probe 06b; grafting 8-sublane unpack cleanly onto zero-spill `v2_stageB` prefill without V2S branches is a clean follow-up lever (`~1.5–2.5 ms` additional prefill headroom) that remained outside our 7-job budget to preserve `n>=2` replication + mandatory apply check.

### 6.3 Unit-Trading Verdicts
- `Bool mask -> 16-bit bitmask` via MXU `pow2_mat[256,128]`: **ADOPTED** in shipped decode (`0` XLU, exact `FP32` accum).
- `Block mask 4× expand` via MXU `expand_main[4,128,128]` / `expand_tail`: **ADOPTED** in shipped prefill (avoids illegal XLU `jnp.repeat`).
- `K/V 5D bitcast unpack` via VPU `uint32` shifts + `pl.ds(d, N, 2)`: **ADOPTED** (register-only in decode, `0` KV `VST`).
- `block_tables` gather via SMEM `PrefetchScalarGridSpec`: **ADOPTED** (eliminates SC offload).
- `RoPE` (`rot=64`): **REJECTED for MXU** (linear part too small to pay MXU padding; `<6 us`).
- `Online softmax`: **REJECTED for MXU** (inherently non-linear; stays in VPU).

### 6.4 Re-Freezes & Critical Reviews
- **Re-Freeze 1 (`WHITEBOARD.v2.md`, md5 `0f7b8f8c1d3c79937528e2458df21bbc`):** Triggered after Stage A (`job-20261226183940-33a8db`) landed at `35.5 ms` prefill / `181 us` decode vs `2.5–8.0 ms` / `50–130 us` modelled due to `264 KiB` VMEM spills, `S32->F32` inner reductions, `136->256` padding, and `124 MiB` `sel_bits_hbm`.
- **Stage A Critical Review (`20261226T173433Z-c2ddffed1050/artifacts/review/qsa-stageA-r2-critical.md`):** Verdict `PLAUSIBLE-UNCONFIRMED` with 8 fixes (CSE hoisting in `bench.py`, `0.0 * NaN` guard + prod NaN stress tests, exact decode floors, `gke_pod` zombie provenance, Core-1 idle on `ragged_decode`, dense-stream prefill ceiling, v5p `64`-VREG spec, `spec_v2.py` consistency). **All 8 resolved** in `WHITEBOARD.v3.md` (md5 `27f76161fc17432f38b0501e6ccab3a8`), `bench_v2.py`, `v2_stageB.py`, and Probes 05–07.

---

## 7. Commit, Patch, Apply Check & Provenance Notes

- **Campaign Repo:** `~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/qwen4-stack/plugin`
- **Branch / Base / Commit:** `hyp/2-qsa-pallas` · base `2560c81b28eb726714a90f463c00a9d11266ebb2` · commit **`061c63e550ca6d5254f8958e5b38de66634a06c9`** (`tpu-code-stack` `commit`, `caller: writer`).
- **Patch Path:** `~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/tpu-pallas/qsa-attention-hyp2/final/kernel_patch.diff` (identical copy of `.../qwen4-stack/patches/hyp-2-qsa-pallas-061c63e.patch`, `2,671` lines, modifies `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py` only).
- **Standalone Clean Apply Check (`job-20261226213136-61d4c2`, Job 7 of 7):**
  - Target image: `docker.io/vllm/vllm-torchtpu@sha256:49919dc6469a29679c2892e4f9d0a2909e2c75de5db0ff801964e94e5ea57436` (`pre_patch_md5=85e854ff858748fbc964b01893e44252`)
  - Result: **`apply-exit 0`** (`vllm patch applied: kernel_patch.diff (/workspace/vllm-torchtpu/src)`, `post_patch_md5=63a0dc6d71d89179c61094fa6743623e`, `import_ok=True sig_params=21`, cleanly restored to `85e854ff858748fbc964b01893e44252` before exit).
  - Log: `~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/tpu-pallas/qsa-attention-hyp2/final/apply_check_job-20261226213136-61d4c2.txt`.
- **Job Ledger (7/7 Budget Used) & Harness Provenance Notes:**
  1. `job-20261226182119-366825` (Probe 03): `COMPILER_REJECT` (`i1->i8` `arith.extsi` + Python unroll bloat) -> fixed in `v1_stageA_r2`.
  2. `job-20261226183940-33a8db` (Probe 04): Stage A accuracy, fault control, `bench.py`, XProf trace (`stageA_r2_report.md`), Stage B DMA facts.
  3. `job-20261226194830-ef7b6e` (Probe 05): Stage B `v2_stageB` 17/17 accuracy, 3-arm `bench_v2`, XProf trace (`stageB_v2_report.md`); optional Step 4 threw `NameError: lax` after Steps 0–3 completed (full console log & traces preserved).
  4. `job-20261226204249-d760ca` (Probe 06): `VOID` (0s `ImportError: EDGE_CELLS` typo before JAX init).
  5. `job-20261226204515-28fd1e` (Probe 06b): Stage B r2 20/20 accuracy, 4-arm prefill + 5-arm decode `bench_v2`, XProf trace (`stageB_r2_report.md`), union 4-tok DMA micro-fact (`409.9 GB/s`). *Note:* In `stageB_r2_result.json`, `{**bench_prefill, **bench_decode}` overwrote the `"cells"` key with the 3 decode cells; prefill 4-arm slopes are recorded verbatim in `probes/06b-stageB-r2/job-20261226204515-28fd1e.txt`.
  6. `job-20261226212425-e22ba5` (Probe 07): Patched installed `qsa.py` confirmation (`n=3` prefill, `n=2` decode), 17/17 accuracy, 5/5 open-tail fault control, and M8/M9 leave-one-out arms (`ablate_searchsorted`, `ablate_unstrided`); all 5 cells intact in `confirm_m8m9_result.json`.
  7. `job-20261226213136-61d4c2` (Apply Check): Standalone clean apply check (`apply-exit 0`, `import_ok=True`).
  - *`gke_pod` PID-1 zombie note:* Pod `qwen4-vllm-v5p16-0` runs `sleep infinity` as PID 1 and does not reap zombie children, so `compute submit` reports `RUNNING` after script exit. Every job logged `PROBE_DONE_EXIT_0` / `APPLY_CHECK_DONE_EXIT_0` after completing all work and flushing outputs, had its logs and artifacts pulled via `compute job logs`/`artifacts`, and was then cancelled cleanly before releasing its slot.

---

## 8. Promoted Wiki Entries (`<campaign>/wiki/`)

Verbatim raw sources copied first to `wiki/raw/2026-12-qsa-v5p-STRATEGY.md` and `wiki/raw/2026-12-qsa-v5p-final_report.md`, with 7 invariant-led strategy entries under `wiki/strategies/` and indexed in `wiki/INDEX.md`:
- `STRAT-QSA-01` — Minor-axis lane alignment (`128` vs `256`) eliminates 1-sublane-per-VREG bitcast KV unpack storms on TPU v5p.
- `STRAT-QSA-02` — Measured regression: `@pl.when` on vector reductions inside dense loops incurs 198–403 bundle VPU-to-Scalar stalls.
- `STRAT-QSA-03` — Strided `grid=(num_cores, N // num_cores)` restores Megacore dual-core balance on left-packed buckets (`1.78×`) and causal prefill (`+8.8%`).
- `STRAT-QSA-04` — Measured null: random 4 KiB TensorCore HBM DMAs sustain only `409.9 GB/s` on v5p (`6.75×` below peak), defeating union-block gathering vs sequential page streaming.
- `STRAT-QSA-05` — Measured null: splitting single-request low-latency decode across 2 cores via 2 `pallas_call`s + XLA merge glue adds `+13.05 us` overhead for zero net gain.
- `STRAT-QSA-06` — TPU v5p Mosaic Pallas lacks native `S32` cross-lane sum (`S32->F32->S32` emulation) and rejects `i1->i8` `arith.extsi` bool casts.
- `STRAT-QSA-07` — Chained M-sweep loop-carry barrier must reach metadata and RoPE operands (`query_start_loc`, `cos_sin`, `kv_scales`) to prevent XLA CSE hoisting of preprocessing `while` loops.

---

## 9. Carried Items

1. `end-to-end mmlu_pro on the stacked image -> caller (tpu-serving-bench eval)` (mandatory end-to-end model accuracy verification on the combined serving stack).
2. `end-to-end 32K prefill + decode serving throughput/TTFT/TPOT A/B on TP=4 v5p stacked image -> caller (tpu-serving-bench / hill-climb stack evaluation)` (confirming 16.35× QSA prefill and 2.55×–5.84× QSA decode microbenchmark gains translate into end-to-end serving latency).
3. `follow-up kernel optimization (optional): graft 8-sublane pl.ds(d, 128, 2) KV unpack (without V2S skip branches or 64-row BS2 spills) onto zero-spill prefill (~1.5–2.5 ms additional prefill savings), and explore compact/strided pooled-key layout if index_pool contract may be changed to break the 93.75% HBM waste in decode Phase 1 -> caller / future tpu-pallas iteration`.
