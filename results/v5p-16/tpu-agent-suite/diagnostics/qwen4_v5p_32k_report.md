# TPU v5p XProf Diagnostic Report: Qwen/Qwen4-35B-A3B (32K Prefill & Decode)

**Profiler:** `xprof 2.24.4` (`~/.tpu-agent-suite/venvs/py312-478f73f1d84a/bin/python -m xprof.cli.xprof_cli`)  
**Workload:** `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, 40 layers = 30 GDN + 10 QSA, BF16 weights/KV, `TP=4` on 4 TPU v5p chips `2x2x1` = 8 TensorCores + SparseCores, `max_num_batched_tokens=8192`, `max_num_seqs=64`, `max_model_len=131072`, `vllm-torchtpu v0.34.0`)  
**Provenance rule:** Every latency, percentage, occurrence count, HBM bandwidth, memory footprint, and HLO tensor shape below is **measured** from the 4 supplied XProf sessions (`get_kpi_metrics`, `get_overview`, `get_roofline_model`, `get_hlo_stats`, `get_top_hlo_ops`, `get_kernel_stats`, `get_memory_profile`, `analyze_async_overlap`, `events_db_info`, `query_events_db`, `get_graph_viewer`, `get_llo_analysis`, `get_llo_static_analysis`, plus `sol_analyzer --e2e_gaps`). Static LLO schedule metrics carry `semantics: static_modelled_schedule` (compiler schedule model, not hardware counters). Roofline floors (`35.98 ms` 10-layer QSA SoL, `384.65 ms` TP=4 EP=1 32K prefill SoL, `252.78 ms` TP=4 EP=4+HCSP SoL, `1.047 ms` c=1 32K decode SoL) are **modelled** reference anchors from `artifacts/roofline/qwen4_35b_a3b_v5p_roofline.md`. Bottleneck classifications and optimization levers are **inferred** from the measured data.

---

## 1. Executive Summary & Headline Findings

| Trace Label | Session ID | Read Wall Time | Full 8192-Tok Chunk / Step Wall Time (`TPU:0` `XLA Modules`) | Primary Bottleneck (Measured Share) | Gap vs `tpu-roofline` SoL |
|---|---|---:|---|---|---|
| **`iter1b_bf16_tp4 prefill`** (TP=4 EP=1) | `2026_12_25_23_54_12` | 241.2 s | Chunk 0: **2,036.6 ms**, Chunk 1: **2,579.7 ms**, Chunk 2: **2,801.9 ms**, Chunk 3: *truncated at 1,192.3 ms* (~10.2 s 4-chunk est.) | **QSA pure-JAX (`qsa.py`) = 86.5%** (+ wasted dense `rpa_v3` **1.4%**): `#1` `_PagedRows.slots` (`block_tables` 61 KiB lookup!) **33.1%**, `#2` `_PagedRows.read` KV gather **21.9%**, `#3` QSA control/copies **16.9%**, `#4` sparse attn **7.2%**, `#5` `top_k` sort **6.6%** | **~250×** above 35.98 ms 10L QSA SoL; **~26.5×** above 384.65 ms full-model SoL |
| **`iter1b_bf16_tp4 decode`** (TP=4 EP=1) | `2026_12_25_23_56_00` | 50.5 s | Steady step: **14.30 ms** (5 steps: 14.54, 14.30, 14.30, 14.30, 14.29 ms; 1 outlier 22.72 ms; `sol_analyzer` `T_dec = 14.38 ms`) | **`#1` QSA sparse decode (`qsa.py`) = 30.7%** (~4.3–4.6 ms/step, explaining 100% of `+4.30 ms` 1K→32K TPOT jump); **`#2` `ple_state.py:74` full-pool 3.19 GB copy = 20.0%** (**2.87 ms/step** on Layer 2 alone!); **`#3` Hyper-Connections = 13.2%** (1.89 ms/step) | **13.7×** above 1.047 ms c=1 SoL (`+4.30 ms` vs `+0.012 ms` 1K→32K delta) |
| **`iter3a_ep4_hcsp prefill`** (TP=4 EP=4 + `--enable-hc-sp`) | `2026_12_26_02_11_04` | 243.6 s | Chunk 0: **2,042.3 ms**, Chunk 1: **2,569.3 ms**, Chunk 2: **2,785.4 ms** (**-16.5 ms** vs `iter1b`), Chunk 3: *truncated at 1,150.3 ms* | **QSA unchanged at 88.0%** (masks HCSP gain!). `--enable-hc-sp` cut Hyper-Connections **2.59×** (**93.5 → 36.1 ms/chunk**, `-57.4 ms`), but HCSP+EP4 increased collectives **+49.4 ms/chunk** (`32.4 → 81.7 ms`, adding 153 `all-gather` + 80 `all-reduce-scatter`) and EP dispatch `+4.4 ms` | **~26.3×** above 384.65 ms (`~39×` above 252.78 ms EP=4+HCSP SoL) |
| **`iter3b_qsa64_rs prefill`** (EP=4 + HCSP + `remote_scatter=true` + QSA 64/128) | `2026_12_26_02_48_54` | 168.8 s | All 4 chunks complete: **1,827.3 + 2,282.1 + 2,512.6 + 2,530.3 = 9,152.3 ms** (**-289.4 ms / -10.3%** on Chunk 2 vs `iter1b`) + 75.4 ms tail chunk | **Mixed QSA batching effect:** `_SPARSE_ATTN_BATCH=64` cut real KV gather (`qsa.py:477`) **1.63×** (`599.9 → 367.0 ms/chunk`, BW doubled `211 → 413–480 GB/s`) and sparse attn **1.52×**, **BUT pushed `block_tables` lookup (`qsa.py:471`) off SparseCore into a TensorCore scalar-loop `gather_fusion` (+146.6 ms regression: `910.2 → 1,056.8 ms/chunk`, 42.7% of trace, 767.4 µs/call @ 1.3 GB/s!)**. `remote_scatter` saved `-24.7 ms` RS and `-5.9 ms` `output_reduce`, but `routing_gmm-local-remote` regressed `+24.5 ms/chunk` (`24.7 → 49.1 ms`, 10.9× more LLO spills) | **23.8×** above 384.65 ms SoL (**36.2×** above 252.78 ms EP=4+HCSP SoL) |

### Three Non-Obvious Smoking Guns Proven Directly from XLA HLO IR

1. **Prefill `#1` Bottleneck (`33.1%` in `iter1b`/`iter3a`, `42.7%` in `iter3b` = `3.35–3.90 s` wall time!) is NOT the KV cache gather — it is indexing a 61 KiB `s32[64, 244]` `block_tables` array (`qsa.py:471` -> `_PagedRows.slots`)!**
   - In `iter1b`/`iter3a` (`_SPARSE_ATTN_BATCH=8`), XLA offloaded the 2-D `slice_sizes={1,1}` gather `s32[64,244] -> s32[16408]` (64 KiB output) to SparseCore (`gather_offload_async_done.86`, `79.7 µs/call`, **0.38 GB/s = 0.03% of HBM peak**, 100% exposed!).
   - Raising `_SPARSE_ATTN_BATCH` to `64` in `iter3b` pushed `s32[131264]` **off SparseCore** onto a TensorCore `kCustom` fusion (`gather_fusion.14..23`) whose VMEM-resident `param_0 = s32[64,244]{1,0:T(8,128)S(1)}` is indexed by a **71% scalar-instruction loop** (`1,701` scalar ops out of `2,395` static LLO instructions), taking **`767.4 µs/call` (`1.3 GB/s` = 0.07% HBM peak)** — regressing Chunk 2 by **`+146.6 ms`** (`910.2 → 1,056.8 ms`) and masking half of `iter3b`'s `233 ms` speedup on the real KV gather (`qsa.py:477`)!
   - **Code-arm fix (zero Pallas required):** In `single_req()`, all tokens share `c_req[0]` (`req_table = block_tables[c_req[0]]`, only **976 bytes**!), AND `page_tokens = 544` is divisible by `compress_ratio = 4` (`136` blocks/page), so looking up pages per selected block (`512` IDs instead of `2,048` token positions) cuts indices 4× and eliminates the 2-D gather completely.
2. **Decode `#1` Single Op (`19.97%` = `2.87 ms/step` on Layer 2 alone!) is XLA's `mini-gather-slice` copying the ENTIRE 3.19 GB KV pool inside `ple_state.py:74`!**
   - Despite the source comment `# Gather axis 0 directly before reshaping so XLA does not relayout the full pool`, `pool` has shape `bf16[5730, 544, 1, 2, 256]` (3.19 GB). XLA lowered `pool[page_ids]` by first slicing the entire 5,730-page pool into `slice_bitcast_fusion` (`bf16[5730, 384, 2, 256]`, 2.25 GB, **`1,867.6 µs/call` @ 1,123.6 GB/s = 87.3% HBM BW**) and `slice_bitcast_fusion.1` (`bf16[5730, 160, 2, 256]`, 0.94 GB, **`792.7 µs/call` @ 1,103.0 GB/s = 85.7% HBM BW**) before gathering 64 pages (`89.0 µs`).
   - PLE state only uses `24,592` bf16 elements (**48 tokens** out of 544!). Slicing `pool[:, :48, ...]` or using per-request `lax.dynamic_slice` eliminates **~2.7 ms/step (~19% of 32K decode TPOT)** with a ~3-line pure-JAX fix!
3. **Unconditional Dense `rpa_v3` (`layers/attention/qsa.py:156`) wastes `156.05 ms` across 32K prefill (`40.6%` of full-model SoL / `4.34×` QSA SoL!) and `0.25 ms/step` in decode.**
   - `RPAm-p_544-bq_256_128-bkv_1088_544` runs full causal dense attention on all 10 QSA layers across all 4 chunks (`10.63 + 29.55 + 48.47 + 67.40 = 156.05 ms`), scaling quadratically with context, solely to write K/V into `main_pool` — and then `qsa.py` overwrites 100% of Chunks 1–3 (and 75% of Chunk 0) with sparse outputs!

---

## 2. Trace Coverage & Multi-Rank Audit

All 4 sessions hold 4 per-rank `.xplane.pb` files (`rank0`..`rank3`) covering **all 4 TPU v5p chips (8 TensorCores + SparseCores)** in the `2x2x1` TP=4 mesh. Counts below are exact non-counter `XLA Ops` and `Sparse Core Ops` occurrences per device (`events_db` `COUNT(*)` excluding `VF_CHIP_*` / `*COUNTER*`).

| Trace | Ranks Traced | Devices per Rank (with XLA Ops) | `XLA Ops` per TC (`TPU:0` / `TPU:1`) | `Sparse Core Ops` (`TPU:0 SC 0`) | Capture Window / Rank Balance Note |
|---|---|---|---|---|---|
| **`iter1b_prefill`** | `rank0..rank3` (4/4 TP chips) | `TPU:0`, `TPU:1`, `TPU:0 SC 0` | `1,919,597` / `1,919,597` (identical all 4 ranks) | `174,918` (all 4 ranks) | Perfectly balanced across all 4 TP chips (Chunk 2 `max_ms = 2,801.93 ms` on all 4 ranks). Capture window ended ~42% into Chunk 3 (`Run 3 = 1,192.3 ms`), so QSA layers 0–4 executed 4× and layers 5–9 executed 3× (3.5 chunks average). |
| **`iter1b_decode`** | `rank0..rank3` (4/4 TP chips) | `TPU:0`, `TPU:1`, `TPU:0 SC 0` | `63,409` (`rank0,1,3`); `52,895` (`rank2`) | `996` (`rank0,1,3`); `830` (`rank2`) | `rank0,1,3` captured 6 decode steps (`14.54, 22.72, 14.30, 14.30, 14.30, 14.29 ms`); `rank2` stopped 1 step earlier (5 steps, `23` rank-steps × 2 TCs = `46` occ). Decode compiled for 16-token padded bucket (`bf16[1,16,2,2,256]`). |
| **`iter3a_ep4_hcsp_prefill`** | `rank0..rank3` (4/4 TP/EP chips) | `TPU:0`, `TPU:1`, `TPU:0 SC 0` | `1,917,670` / `1,917,669` (all 4 ranks) | `174,178` (all 4 ranks) | Balanced across all 4 EP/TP ranks (Chunk 2 `max_ms = 2,785.41 ms` on all 4 ranks). Capture ended ~41% into Chunk 3 (`Run 3 = 1,150.3 ms`). |
| **`iter3b_qsa64_rs_prefill`** | `rank0..rank3` (4/4 TP/EP chips) | `TPU:0`, `TPU:1`, `TPU:0 SC 0` | `1,084,142` / `1,084,142` (all 4 ranks) | `70,608` (all 4 ranks) | Balanced across all 4 EP/TP ranks (Chunk 3 `max_ms = 2,530.29 ms` on all 4 ranks). Captured **all 4 complete 8,192-token chunks** (`9,152.3 ms` total) **plus** 1 smaller 256-token tail chunk (`75.42 ms`, `m2048` MoE bucket). **Must compare per-chunk, never raw trace sums!** |

---

## 3. Requested KPI Metrics & What XProf Cannot See

All values copied verbatim from `xprof 2.24.4` (`get_kpi_metrics` and `get_overview` on the full 4-rank session; single-rank `rank0` values agree within 0.3% and are saved in `<work>/<slug>/rank0_get_kpi_metrics.json`).

| Requested Field | `iter1b_prefill` | `iter1b_decode` | `iter3a_ep4_hcsp_prefill` | `iter3b_qsa64_rs_prefill` | Source Tool | Caveat / Provenance |
|---|---|---|---|---|---|---|
| `duty_cycle_percent` | `"98.3%"` | `"91.2%"` | `"98.5%"` | `"99.2%"` | `get_kpi_metrics` | High device utilization (`device_idle_time_percent`: `0.7%`, `9.4%`, `0.6%`, `0.6%`); bottleneck is device work inefficiency, not host starvation. |
| `mxu_utilization_percent` | `null` *(unavailable)* | `null` *(unavailable)* | `null` *(unavailable)* | `null` *(unavailable)* | `get_kpi_metrics` | Hardware performance counters were not captured (`get_kernel_utilization` returned `devices: []` on all 4 traces). Unknown, **not 0%**. Cost-model `compute_efficiency_percent` reads `1.34% / 0.36% / 1.23% / 1.31%` (strict lower bound due to opaque custom calls). |
| `roofline_utilization` | `"563.55%"` | `"312.86%"` | `"564.05%"` | `"245.35%"` | `get_kpi_metrics` | `provenance: "opaque_custom_call"`. **>100% is a static-cost-model artifact:** `gather_offload_async_start.*.update` (`async-update`) charges the full 3.19 GB KV pool on every call-update (`972.8 TB` = **94.9%** of counted bytes in `iter1b_prefill`, `5.47 TB` = **82.7%** in `iter1b_decode`, `434.3 TB` = **86.9%** in `iter3b`), inflating program `hbm_bw_gibs` to `7,255 / 4,028 / 7,262 / 3,159 GiB/s` vs TPU v5p's `1,287.45 GiB/s` per-TC peak! |
| `peak_hbm_gib` | `90.02` GiB | `89.96` GiB | `90.08` GiB | `90.04` GiB | `get_kpi_metrics` | `get_memory_profile` on `rank0`: `95.73 GiB` capacity, `~87.0 GiB` heap + `3.05 GiB` stack (`94.0%` used, `5.65–5.77 GiB` free, `0.8–1.5%` frag). |
| `tc_idle_ms_average` | `"0.00"` ms | `"0.00"` ms | `"0.00"` ms | `"0.00"` ms | `get_overview` | Serving traces emit no step markers (`steptime_ms_average = "0.00"`). |
| `sc_idle_ms_average` | `null` | `null` | `null` | `null` | `none` | Not emitted by `xprof 2.24.4`. Measured SparseCore busy time (`analyze_async_overlap`, `rank0` `TPU:0 SC 0`): `4,141.6 ms` (`iter1b_prefill`), `6.77 ms` (`iter1b_decode`), `4,131.0 ms` (`iter3a`), `1,143.8 ms` (`iter3b`) — **100% exposed** (`0` hidden). |
| `tc_infeed_ms_average` | `"0.00"` ms | `"0.00"` ms | `"0.00"` ms | `"0.00"` ms | `get_overview` | Serving traces emit no step markers. |

### What the Cost Model Cannot See & LLO Debug Info Status
- **Opaque custom calls (`flops_provenance = "opaque_custom_call"`, `derived_flops_fraction = 0.0`):** `RPAm`, `RPAd`, `routing_gmm`, `fused_conv1d_gdn_per_seq`, `fused_conv1d_gdn_batched`, `output_reduce`, `input_pack`, and `topk_all_gather` carry 0 FLOPs and 0 bytes in XLA's static cost model (`3.67% / 6.65% / 3.39% / 4.71%` of total self-time).
- **LLO Debug Info (`get_llo_analysis` / `get_llo_static_analysis`, `rank0`):**
  - `iter1b_decode`: **`UNAVAILABLE` (`LLO_DATA_ABSENT`)** — Pallas custom calls read as opaque blocks.
  - `iter1b_prefill`: `success=True` for 170 small/fusion ops (major Pallas kernels absent).
  - `iter3a_ep4_hcsp_prefill` (2,313 ops) & `iter3b_qsa64_rs_prefill` (2,557 ops): **`success=True` with full LLO static schedules** (`semantics: static_modelled_schedule`, compiler model, not hardware counters):
    - `iter3b` `gather_fusion.14` (`qsa.py:471`): `2,395` static instructions — **`1,701` scalar (71.0%)**, `277` load/store, `192` crosslane, `131` vector, `4` DMA; `0` spill bundles (`VREG=24`, `SREG=21`). Confirms a **scalar-bound element-by-element gather** on TensorCore!
    - `iter3a` `routing_gmm-local-local-g64-m65536`: `69,263` instructions (`20,062` vector, `16,896` matrix, `14,904` scalar, `13,468` load_store), `2.13 MB` static spill bytes (`1,005` spill / `3,575` fill bundles, `VREG=65`).
    - `iter3b` `routing_gmm-local-remote-g64-m65536`: `90,587` instructions (`28,586` load_store = **2.12×**, `21,107` scalar = **1.42×**, `20,051` vector, `16,896` matrix), **`23.17 MB` static spill bytes (10.9× higher!)** (`6,261` spill / `8,795` fill bundles, `VREG=66`). Directly explains why `routing_gmm-local-remote` jumped 2.0× in runtime (`24.66 → 49.13 ms/chunk`)!
    - `RPAm-p_544-bq_256_128-bkv_1088_544.10`: `35,097` instructions (`20,388` vector, `8,097` load_store, `4,112` matrix), `3.51 MB` static spill bytes (`2,693` spill / `3,145` fill bundles, `VREG=69`).

---

## 4. matched 32K Prefill Comparison (`iter1b` vs `iter3a` vs `iter3b`) vs `tpu-roofline` SoL

Because `iter1b` and `iter3a` stopped ~42% into Chunk 3 while `iter3b` captured all 4 chunks + 1 tail chunk, we compare **Chunk 2 (`16K..24K`, full 8,192 tokens, 2 indexer tiles)** matched on `rank0` `TPU:0`, alongside the complete 4-chunk 32K totals and `tpu-roofline` SoL floors.

### 4.1 Per-Chunk Wall-Clock Progression (`rank0` `TPU:0` `XLA Modules`)

| Chunk (8,192 toks) | Context `S_max` | Indexer Tiles | `iter1b` (EP=1) | `iter3a` (EP=4+HCSP) | `iter3b` (EP=4+HCSP+RS+QSA64/128) | `iter3b` vs `iter1b` | Roofline SoL (EP=1 / EP=4+HCSP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Chunk 0** (`0..8191`) | 8,192 | 1 | `2,036.55 ms` | `2,042.33 ms` | **`1,827.28 ms`** | **-209.3 ms (-10.3%)** | `95.3 ms` / `~62.5 ms` |
| **Chunk 1** (`8192..16383`) | 16,384 | 1 | `2,579.69 ms` | `2,569.34 ms` | **`2,282.10 ms`** | **-297.6 ms (-11.5%)** | `96.0 ms` / `~63.1 ms` |
| **Chunk 2** (`16384..24575`) | 24,576 | 2 | `2,801.93 ms` | `2,785.41 ms` | **`2,512.58 ms`** | **-289.4 ms (-10.3%)** | `96.4 ms` / `~63.4 ms` |
| **Chunk 3** (`24576..32767`) | 32,768 | 2 | *trunc. 1,192.33 ms* | *trunc. 1,150.28 ms* | **`2,530.29 ms`** | *(est. ~-290 ms)* | `97.0 ms` / `~63.8 ms` |
| **Full 32K (4 Chunks)** | 32,768 | 6 | *~10,238 ms (est.)* | *~10,200 ms (est.)* | **`9,152.25 ms`** *(measured)* | **~-1,086 ms (~-10.6%)** | **`384.65 ms`** / **`252.78 ms`** |

*(Note: `iter3b` Run 4 was a 256-token tail chunk taking `75.42 ms`. Note also why Chunk 1→2 jumps `+222 ms` in `iter1b` and `+230 ms` in `iter3b`: `SPARSE_BLOCK_TILE = 4096` blocks = `16,384` tokens, so Chunks 2 and 3 execute `score_tile` + `top_k` TWICE, doubling `qsa_topk_sort` from `123 → 244 ms` in `iter1b` and `130 → 258 ms` in `iter3b`!)*

### 4.2 Chunk 2 (`16K..24K`, 8,192 Tokens) Subsystem Attribution (`rank0` `TPU:0`)

| Subsystem / Source Line | `iter1b` (ms / %) | `iter3a` (ms / %) | `iter3b` (ms / %) | `iter3b − iter1b` | Measured HBM BW (`iter1b` → `iter3b`) | Roofline SoL (per chunk, EP=1) |
|---|---:|---:|---:|---:|---|---|
| **1. QSA `_PagedRows.slots` (`qsa.py:471` `block_tables` lookup!)** | **910.20** (32.5%) | **911.32** (32.7%) | **1,056.84** (42.1%) | **+146.64 ms (REGR)** | **0.38 GB/s** (SC) → **1.3 GB/s** (TC `gather_fusion`) | `0.00 ms` *(976 B LUT in VMEM)* |
| **2. QSA `_PagedRows.read` (`qsa.py:477` KV + index gather)** | **599.92** (21.4%) | **602.81** (21.6%) | **366.96** (14.6%) | **-232.96 ms (1.63×)** | **211.2 GB/s** → **413–480 GB/s** (SC) | `0.00 ms` *(paged FlashAttn)* |
| **3. QSA Other (index update, control, masks)** | **402.23** (14.4%) | **400.51** (14.4%) | **268.68** (10.7%) *(C3: 205.7)* | **-133.55 ms** | mixed loop/control | `~0.6 ms` |
| **4. QSA Indexer `top_k` / `sort` (`qsa.py:258/261/262`)** | **244.28** (8.7%) | **232.87** (8.4%) | **257.78** (10.3%) | **+13.50 ms** | **31.6 GB/s** (`[64,4096]` → `[128,4096]` sort) | `0.18 ms` *(VPU SoL)* |
| **5. QSA Sparse Attn QK/Softmax/AV (`qsa.py:299-315`)** | **193.41** (6.9%) | **193.30** (6.9%) | **127.07** (5.1%) | **-66.34 ms (1.52×)** | unfused HBM-spilled einsums | `1.59 ms` *(MXU+VPU Flash)* |
| **6. QSA `copy.*.remat_compressed` (`data formatting`)** | **172.11** (6.1%) | **172.17** (6.2%) | **159.65** (6.4%) | **-12.46 ms** | **554.5 GB/s** → **593.6 GB/s** | `0.00 ms` *(eliminated w/ Flash)* |
| **7. QSA Indexer QK Score & Scan (`qsa.py:249/270`)** | **50.49** (1.8%) | **48.62** (1.7%) | **54.91** (2.2%) | **+4.42 ms** | `dots = einsum("mhd,bd->mhb")` | `1.12 ms` *(MXU)* |
| **Subtotal: Pure-JAX `qsa.py` (Items 1–7)** | **2,572.64** (**91.8%**) | **2,561.60** (**92.0%**) | **2,291.89** (**91.2%**) | **-280.75 ms (-10.9%)** | **~8,300–9,500 ms across 32K!** | **`~3.2 ms`/chunk (`12.7 ms` 32K core; `35.98 ms` w/ proj+AR)** |
| **8. Wasted Dense `rpa_v3` (`RPAm`, `layers/attention/qsa.py:156`)** | **48.47** (1.7%) | **48.47** (1.7%) | **48.48** (1.9%) *(C3: 67.40)* | **0.00 ms** | opaque custom call (`156.05 ms` across 4 chunks!) | **`0.00 ms`** *(100% discarded on Chunks 1–3!)* |
| **9. Hyper-Connections (`hyperconnection.py`)** | **93.52** (3.3%) | **36.13** (1.3%) | **36.08** (1.4%) | **-57.44 ms (2.59×)** | 4-stream `[8192, 8192]` → `[2048, 8192]` | `21.5 ms` (no HCSP) / `5.4 ms` (HCSP) |
| **10. MoE `routing_moe` + Router (`adapter/moe.py`)** | **43.98** (1.6%) | **48.33** (1.7%) | **66.12** (2.6%) | **+22.14 ms** | `gmm` `29.0 → 24.7 → 49.1`; `out_red` `8.4 → 8.0 → 2.2` | `33.8 ms` (EP=1) / `17.0 ms` (EP=4) |
| **11. Collectives (`AR` / `RS` / `AG` / `CP`)** | **32.37** (1.2%) | **81.74** (2.9%) | **56.13** (2.2%) | **+23.76 ms** | `iter1b`: 81 AR (`32.4`); `iter3a`: 80 RS (`36.2`) + 153 AG (`43.7`); `iter3b`: 34 RS (`11.4`) + 153 AG (`43.4`) | `23.0 ms`/chunk (`91.9 ms` 32K ICI) |
| **12. Layer 2 PLE (`ple.py:199` N-gram gather + `ple_state.py`)** | **28.68** (1.0%) | **29.92** (1.1%) | **30.27** (1.2%) | **+1.59 ms** | 5× `gather_offload` @ **3.2–4.3 GB/s** (`23.0 ms/chunk`) | **`0.20 ms`/chunk (`0.79 ms` 32K!)** |
| **13. GDN Linear Attention (30 layers, `gdn/v3`)** | **20.59** (0.7%) | **20.52** (0.7%) | **20.46** (0.8%) | **-0.13 ms** | `fused_conv1d_gdn` = `15.2–15.5 ms/chunk` | `20.0 ms`/chunk (`79.9 ms` 32K — **near SoL!**) |

### 4.3 Explicit Attribution of `iter3a` (`EP=4 + HCSP`) and `iter3b` (`remote_scatter + QSA64/128`) Deltas
- **`iter1b → iter3a` (`EP=4 + --enable-hc-sp`):**
  - **What worked:** Hyper-Connections dropped **-57.4 ms/chunk** (`93.5 → 36.1 ms`, `-229.6 ms` across 32K); `routing_gmm` dropped **-4.4 ms/chunk** (`29.0 → 24.7 ms`).
  - **What regressed:** Collectives jumped **+49.4 ms/chunk** (`32.4 → 81.7 ms`): HCSP replaced 80 `all-reduce` (`32.4 ms`) with 80 `all-reduce-scatter` (`36.2 ms`) + 113 `distributed_all_gather_into_tensor` (`~32 ms`) + 40 MoE `all_gather.82.remat` (`~11 ms`), plus `+11.2 ms` extra EP dispatch ops in `adapter/moe.py`! Net non-QSA improvement on Chunk 2 was only **`-3.7 ms/chunk`**, completely invisible beneath 2,562 ms of QSA.
- **`iter3a → iter3b` (`tpu_moe_remote_scatter=true` + `_SPARSE_ATTN_BATCH=64, SPARSE_TOKEN_BATCH=128`):**
  - **`remote_scatter=true` net effect (`-7.9 ms/chunk`):** Eliminated 40 MoE `all-reduce-scatter` (**-24.7 ms/chunk**) and shrank `output_reduce` 3.7× (**-5.9 ms/chunk**, `8.04 → 2.16 ms`), **but** `routing_gmm-local-remote` jumped **+24.5 ms/chunk** (`24.66 → 49.13 ms`) due to a **10.9× VMEM/register spill explosion** (`2.13 MB → 23.17 MB` static spill bytes, `load_store` instructions doubled `13,468 → 28,586`).
  - **QSA `64/128` net effect (`-269.7 ms/chunk`):** Real KV gather (`qsa.py:477`) sped up **1.63×** (**-233.0 ms**, BW `211 → 413–480 GB/s`), sparse attn einsums sped up **1.52×** (**-66.3 ms**), and QSA control/other dropped **-133.6 ms** — **but** `block_tables` lookup (`qsa.py:471`) fell off SparseCore into a 71%-scalar TensorCore `gather_fusion` (**+146.6 ms regression!**) and `top_k` sort regressed **+24.9 ms** vs `iter3a` (`232.9 → 257.8 ms`).

---

## 5. 32K Decode Deep-Dive (`iter1b_decode`, Steady `14.30 ms/step` vs `1.047 ms` SoL)

In `iter1b_decode`, the model runs in a compiled **16-token decode bucket** (`bf16[1,16,2,2,256]`) at `c=1, ctx=32K`. Steady-state step duration is **`14.30 ms`** (`sol_analyzer` `T_dec = 14.38 ms` across 38 windows), **13.7× above the 1.047 ms c=1 SoL**.

| Rank | Subsystem / Op | Measured Share (`get_hlo_stats_all`) | Steady Step Time (`TPU:0` Run 2) | Root Cause & Exact HLO Evidence |
|---:|---|---:|---:|---|
| **1** | **QSA Sparse Decode (`qsa.py` all lines)** | **30.72%** | **~4.3–4.6 ms/step** | Explains **100%** of the `+4.30 ms` 1K→32K TPOT jump (`10.19 → 14.49 ms` vs `+0.012 ms` SoL!). Breakdown: `qsa_other` / serial `per_token` `jax.lax.scan` over 16 padded tokens (`qsa.py:417`, `branch_0_fun`, **1.34–1.76 ms**); `top_k` sort `f32[1,4096]` × 3 tiles × 10L (**0.96 ms**, `19.1 µs/call` @ 1.6 GB/s); `block_tables` lookup `qsa.py:471` `s32[4096]` (**0.83 ms**, `21.7 µs/call` @ 0.35 GB/s); indexer QK score (**0.52 ms**); KV gather `qsa.py:477` `bf16[4096,2,256]` (**0.45 ms**, `9.0 µs/call` @ 217.5 GB/s); sparse attn einsum (**0.23 ms**). |
| **2** | **Layer 2 PLE State Read (`ple_state.py:74`)** | **19.97%** | **2.87 ms/step** | **`slice_bitcast_fusion` (`1,867.6 µs`, `bf16[5730,384,2,256]`, 2.25 GB @ 1,123.6 GB/s = 87.3% HBM BW)** + **`slice_bitcast_fusion.1` (`792.7 µs`, `bf16[5730,160,2,256]`, 0.94 GB @ 1,103.0 GB/s = 85.7% HBM BW)** + `gather_fusion.61` (`89.0 µs`). XLA `mini-gather-slice` copies the ENTIRE 3.19 GB KV pool every decode step to read 48 tokens of state! |
| **3** | **Hyper-Connections (`hyperconnection.py`)** | **13.15%** | **1.89 ms/step** | 4-stream mix/combine/RMSNorm replicated across all 4 TP ranks (`[16, 8192]`) vs `0.124 ms` c=1 SoL (`15.2×` gap). |
| **4** | **MoE (`routing_moe` 7.28% + `router` 4.48%)** | **11.76%** | **1.69 ms/step** | `routing_gmm` (`0.35 ms`), `router` (`0.62 ms`), `other_adapter` (`0.55 ms`), `output_reduce` (`0.08 ms`), `input_pack` (`0.07 ms`). Confirms MoE is sparse (`0.35 ms` vs `5.8 ms` dense all-256 read), dominated by non-GEMM router/dispatch glue (`1.34 ms`!). |
| **5** | **Non-QSA Data Formatting (`copy.2618`, etc.)** | **5.68%** | **0.82 ms/step** | Layout/padding copies (`copy.2618` = `179.1 µs` @ 697.8 GB/s, plus loop/reshape copies). |
| **6** | **Collectives (`all-reduce`, 81 ops)** | **3.99%** | **0.57 ms/step** | `bf16[16, 2048]` TP all-reduce (`~7.1 µs/AR` avg vs `0.331 ms` SoL). |
| **7** | **GDN Linear Attention (30 layers)** | **2.44%** | **0.35 ms/step** | `fused_conv1d_gdn_batched_b4_c1` = `0.19 ms` (`6.6 µs/layer`) + projections `0.16 ms` — near `0.316 ms` SoL! |
| **8** | **Wasted Dense `rpa_v3` (`RPAd` + `RPAm`)** | **1.87%** | **0.25 ms/step** | `RPAd-p_544-bq_1_1-bkv_16864_16864` (`23.3 µs × 10L = 0.233 ms`) + `RPAm` (`8.9 µs × 10L`), overwritten by QSA at 32K. |

---

## 6. Deterministic Roofline-Gap Attribution (`sol_analyzer --e2e_gaps`)

Executed on `iter1b_prefill` + `iter1b_decode` (`TP4xDP1·EP1xETP4`, `isl=32768, osl=256, mnbt=8192`, `--allow_hlo_mismatch` because decode compiled for 16-token bucket and `logits_allgather` differed). Artifact saved to `<work>/sol/sol_e2e_gaps.json` (and refreshed `artifacts/e2e_gap_closure.{json,md}`).

- **Ceilings & Step Mix:** `T_mix = 2,462.11 ms` (SoL `87.55 ms`), `T_dec = 14.38 ms` (SoL `5.64 ms`), `T_avg = 618.05 ms` (SoL `25.84 ms`); predicted `25.4 tok/s` = **`4.2%` of current-config SoL (`607.2 tok/s`)** / **`1.8%` of target SoL (`1,437.9 tok/s`)**.
- **Stopping Signal:** `continue_recommended = true`, `low_coverage_guard = true` (**`coverage_pct = 3.84%`**, **`unmodeled_upper_bound_pct = 96.16%`**), `top_actionable_gap_key = "moe_gate_up"` (`0.83%` E2E, `recommended_route = "kernel"`), `sol_violation_count = 44`.
- **Why `low_coverage_guard = true`:** `sol_analyzer` does not model QSA's pure-JAX `conditional @qsa.py:91` (`232.4 ms/chunk × 10 layers` in prefill, `0.425 ms × 10 layers` in decode) or `ple_state.py:74` (`2.66 ms/step` in decode), filing them under `U1 ovh_unmodeled` (`2,271.8 ms/chunk` prefill, `10.74 ms/step` decode = **91.96% E2E**), `U2 ovh_runtime` (`66.0 ms/chunk` = 2.85% E2E, including `ple.py:199` `23.0 ms` and HC `to_copy` `15.8 ms`), and `U3 ovh_impl_coll` (`32.0 ms/chunk` = 1.35% E2E). Among modeled ops, top gaps are `#1 moe_gate_up` (`5.16 ms` E2E / `0.83%`), `#2 attn_prefill` (`RPAm`, `4.17 ms` / `0.68%`), `#3 gdn_prefill` (`3.61 ms` / `0.58%`).

---

## 7. Ranked Bottleneck Levers & Code-Arm vs Pallas Kernel Roadmap

### 7.1 Priority Order — Code-Arm vs Pallas Kernel Levers

| Priority | Track | Target File & Exact Mechanism | Regime & Measured Cost | Expected Recoverable Headroom (Inferred) |
|---:|---|---|---|---|
| **P0 (Immediate Code-Arm)** | **Code-Arm** (`qsa.py:471` / `_PagedRows.slots`) | Hoist `req_table = block_tables[c_req[0]]` (`s32[244]`, **976 B**) in `single_req()` and look up pages per 4-token block (`top // (page_tokens // ratio)` = `512` IDs instead of `2,048` positions), using a VMEM 1-D LUT instead of 2-D `s32[64,244]` gather. | **32K Prefill:** `3,350–3,904 ms` (**33.1–42.7%**); **32K Decode:** `0.83 ms/step` (**5.8%**) | Eliminates **~3.3–3.9 s** of 32K prefill (**~35–42% TTFT cut**) with ~15 lines of pure JAX! |
| **P1 (Immediate Code-Arm)** | **Code-Arm** (`ple_state.py:74` / `read_states`) | Slice `pool[:, :48, ...]` (only 48 tokens needed for `state_elems=24,592`) or replace `pool[page_ids]` with per-request `lax.dynamic_slice` so XLA never emits `mini-gather-slice` (`slice_bitcast_fusion` + `.1` copying 3.19 GB!). | **32K Decode:** `2.87 ms/step` (**20.0%**); **32K Prefill:** `12 ms` | Eliminates **~2.7 ms/step (~19% decode TPOT cut)** with a 3-line pure-JAX fix! |
| **P2 (Immediate Code-Arm)** | **Code-Arm** (`layers/attention/qsa.py:156` + `qsa.py:406`) | (a) Replace unconditional `dense_attn(q2d, k2d, v2d)` with lightweight KV-cache scatter + run `rpa_v3` ONLY when `jnp.any(~sparse)` (Chunk 0 first 2K tokens only). (b) In `qsa.py` decode, guard `single_req()` / mask padding tokens (`~valid`) so `c=1` decode does not fall into serial 16-token `per_token` `lax.scan` (`qsa.py:417`). | **32K Prefill:** `156.05 ms` wasted `RPAm` (**40.6% of SoL**); **32K Decode:** `0.25 ms` `RPAd` + `~1.3 ms` `qsa.py:417` serial scan | Saves **~150 ms** 32K prefill (and >2.5 s at 128K!) and **~1.5 ms/step** decode! |
| **P3 (Pallas Kernel — Unlocks SoL!)** | **Pallas/Mosaic Kernel** (Block-Sparse Paged QSA + Tiled Indexer) | Replace materialized `bf16[B, 2051, 2, 256]` HBM gather (`qsa.py:477`) + `copy.*.remat_compressed` + unfused einsums (`qsa.py:299-315`) + full `sort` (`qsa.py:258`) with a **Pallas/Mosaic block-sparse paged FlashAttention kernel** (coalescing unique 4-token blocks across a query tile in VMEM!) + fused query-tiled top-512 indexer kernel. | **32K Prefill:** Remaining `~3,800–4,800 ms` of QSA (`qsa.py:477` + `remat_compressed` + `einsum` + `top_k` + `other`); **32K Decode:** `~2.2 ms/step` | Breaks the **723 ms** physical materialized-gather HBM wall and collapses QSA from `~4,800 ms` toward the **`35.98 ms` SoL** (**>100×** QSA speedup)! |
| **P4 (Config / Code-Arm — Post-QSA)** | **Config / Code-Arm** (MoE + HCSP + PLE) | (a) **Disable `tpu_moe_remote_scatter=true`** until `routing_gmm-local-remote`'s 10.9× LLO spill regression (`23.17 MB` spills) is fixed. (b) Audit why `iter3a` HCSP emits 153 `all-gather` ops (`43.7 ms/chunk`) — eliminating redundant AGs unlocks HCSP's `-57.4 ms/chunk` HC win cleanly! (c) Optimize Layer 2 PLE 5× N-gram `gather_offload` (`23.0 ms/chunk` @ 3.2 GB/s → `0.79 ms` SoL) via SparseCore/fused gather or deduplicated token lookup. | **32K Prefill (post-QSA):** Collectives `56–82 ms/chunk`, MoE `44–66 ms/chunk`, PLE `27 ms/chunk` (`~109 ms` 32K) | Saves **~250–350 ms** across 32K prefill once QSA is fixed, closing the gap toward `252.8 ms` SoL! |

---

## 8. Top-30 HLO Operations (Provenance, Fusion & Custom-Call Shapes)

### 8.1 `iter1b_bf16_tp4 prefill` (`2026_12_25_23_54_12`)

| # | Trace Name | HLO Op | Category | Self % | Total Self (ms, 8 cores) | Occ | Per-Call (µs) | HBM BW (GB/s) | Fusion | Fused With | Source (`file:line`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `gather_offload_async_done.86` | `call-done` | async-done | 3.51% | 2427.11 | 30,464 | 79.67 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 2 | `gather_offload_async_done.78` | `call-done` | async-done | 3.51% | 2426.94 | 30,464 | 79.67 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 3 | `gather_offload_async_done.82` | `call-done` | async-done | 3.51% | 2425.95 | 30,464 | 79.63 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 4 | `gather_offload_async_done.74` | `call-done` | async-done | 3.51% | 2425.71 | 30,464 | 79.63 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 5 | `gather_offload_async_done.70` | `call-done` | async-done | 2.86% | 1976.31 | 24,816 | 79.64 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 6 | `gather_offload_async_done.50` | `call-done` | async-done | 2.60% | 1797.27 | 22,336 | 80.46 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 7 | `gather_offload_async_done.62` | `call-done` | async-done | 2.57% | 1779.12 | 22,336 | 79.65 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 8 | `gather_offload_async_done.66` | `call-done` | async-done | 2.57% | 1779.03 | 22,336 | 79.65 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 9 | `gather_offload_async_done.54` | `call-done` | async-done | 2.57% | 1778.82 | 22,336 | 79.64 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 10 | `gather_offload_async_done.58` | `call-done` | async-done | 2.57% | 1778.56 | 22,336 | 79.63 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 11 | `gather_offload_async_done.75` | `call-done` | async-done | 1.63% | 1128.75 | 30,464 | 37.05 | 211.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 12 | `gather_offload_async_done.87` | `call-done` | async-done | 1.63% | 1127.74 | 30,464 | 37.02 | 211.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 13 | `gather_offload_async_done.79` | `call-done` | async-done | 1.63% | 1126.97 | 30,464 | 36.99 | 211.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 14 | `gather_offload_async_done.83` | `call-done` | async-done | 1.63% | 1126.80 | 30,464 | 36.99 | 211.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 15 | `gather_offload_async_done.71` | `call-done` | async-done | 1.33% | 919.62 | 24,816 | 37.06 | 211.1 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 16 | `copy.6299.remat_compressed` | `copy` | data formatting | 1.24% | 859.53 | 30,464 | 28.21 | 554.6 | `null` | — | `empty in trace` |
| 17 | `gather_offload_async_done.51` | `call-done` | async-done | 1.20% | 828.59 | 22,336 | 37.1 | 210.9 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 18 | `gather_offload_async_done.67` | `call-done` | async-done | 1.20% | 827.90 | 22,336 | 37.07 | 211.1 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 19 | `gather_offload_async_done.63` | `call-done` | async-done | 1.20% | 827.63 | 22,336 | 37.05 | 211.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 20 | `gather_offload_async_done.59` | `call-done` | async-done | 1.20% | 827.39 | 22,336 | 37.04 | 211.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 21 | `gather_offload_async_done.55` | `call-done` | async-done | 1.20% | 827.36 | 22,336 | 37.04 | 211.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 22 | `copy.6296.remat_compressed` | `copy` | data formatting | 1.01% | 700.37 | 24,816 | 28.22 | 554.4 | `null` | — | `empty in trace` |
| 23 | `copy.6293.remat_compressed` | `copy` | data formatting | 0.91% | 630.41 | 22,336 | 28.22 | 554.4 | `null` | — | `empty in trace` |
| 24 | `copy.6284.remat_compressed` | `copy` | data formatting | 0.91% | 630.40 | 22,336 | 28.22 | 554.4 | `null` | — | `empty in trace` |
| 25 | `copy.6287.remat_compressed` | `copy` | data formatting | 0.91% | 630.37 | 22,336 | 28.22 | 554.5 | `null` | — | `empty in trace` |
| 26 | `copy.6290.remat_compressed` | `copy` | data formatting | 0.91% | 630.25 | 22,336 | 28.22 | 554.6 | `null` | — | `empty in trace` |
| 27 | `copy.6308` | `copy` | data formatting | 0.62% | 430.32 | 30,464 | 14.13 | 1107.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 28 | `copy.6305` | `copy` | data formatting | 0.62% | 429.82 | 30,464 | 14.11 | 1109.1 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 29 | `copy.6302` | `copy` | data formatting | 0.62% | 428.00 | 30,464 | 14.05 | 1113.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 30 | `copy.6299` | `copy` | data formatting | 0.62% | 425.80 | 30,464 | 13.98 | 1119.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |

#### Distinct Custom-Call Shapes & Layouts (`iter1b_prefill`)

| Custom Call Trace Name | Per-Call (µs) | Source Dispatcher | Operands (verbatim dtype[dims]{layout}) | Outputs (verbatim dtype[dims]{layout}) |
|---|---:|---|---|---|
| `RPAm-p_544-bq_256_128-bkv_1088_544.10` | 3899.11 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `routing_gmm-local-local-g256-m65536-k2048-k2128-n2048-tm256-tk2128-tn2048.40.rows_hbm` | 1292.44 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[256]{0:T(256)}`; `s32[1]{0:T(128)}`; `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}`; `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`; `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`; `s32[65792]{0:T(1024)}`; `s32[65792]{0:T(1024)}` | `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `output_reduce-t_8192_k_8-h_2048.40` | 586.74 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[84480]{0:T(1024)}`; `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}` | `bf16[8192,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c64.30` | 513.9 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[8192,1,2048]{2,1,0:T(1,128)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `input_pack_b8192_d2048_t512.44.in_hbm_ref_x` | 29.84 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `bf16[8192,2048]{1,0:T(8,128)(2,1)}` | `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `custom-call.352` | 0.07 | `empty in trace` |  | `bf16[8,8,4,256]{3,2,1,0:T(4,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.51` | 2.61 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)S(6)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `f32[8192,1,2048]{2,1,0:T(1,128)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `RPAd-p_544-bq_1_1-bkv_16864_16864.13` | 1.94 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `lt.2202` | 1.03 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:178:0` | `s64[]{:T(128)}` | `u32[]{:T(128)}` |
| `sub.1666` | 1.02 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:179:0` | `s64[]{:T(128)}` | `u32[]{:T(128)}` |

---

### 8.2 `iter1b_bf16_tp4 decode` (`2026_12_25_23_56_00`)

| # | Trace Name | HLO Op | Category | Self % | Total Self (ms, 8 cores) | Occ | Per-Call (µs) | HBM BW (GB/s) | Fusion | Fused With | Source (`file:line`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `slice_bitcast_fusion` | `fusion` | loop fusion | 11.78% | 85.91 | 46 | 1867.61 | 1123.6 | `slice_bitcast_fusion` | slice, bitcast | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:74:11` |
| 2 | `slice_bitcast_fusion.1` | `fusion` | loop fusion | 5.00% | 36.46 | 46 | 792.68 | 1103.0 | `slice_bitcast_fusion.1` | slice, bitcast | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:74:11` |
| 3 | `copy.2618` | `copy` | data formatting | 1.13% | 8.24 | 46 | 179.13 | 697.8 | `null` | — | `empty in trace` |
| 4 | `pad_maximum_fusion.20` | `fusion` | loop fusion | 0.79% | 5.78 | 46 | 125.6 | 264.4 | `pad_maximum_fusion.20` | pad, convert, maximum | `empty in trace` |
| 5 | `fusion` | `convolution fusion` | convolution fusion | 0.64% | 4.64 | 46 | 100.98 | 1177.4 | `null` | — | `vllm/model_executor/layers/utils.py:91:0` |
| 6 | `gather_fusion.61` | `fusion` | custom fusion | 0.56% | 4.09 | 46 | 89.01 | 263.3 | `gather_fusion.61` | custom-call, slice, reshape, transpose, gather | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:74:11` |
| 7 | `gather_offload_async_done.4` | `call-done` | async-done | 0.41% | 3.00 | 138 | 21.77 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 8 | `gather_offload_async_done.8` | `call-done` | async-done | 0.41% | 3.00 | 138 | 21.73 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 9 | `gather_offload_async_done.10` | `call-done` | async-done | 0.41% | 3.00 | 138 | 21.73 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 10 | `gather_offload_async_done.6` | `call-done` | async-done | 0.41% | 3.00 | 138 | 21.72 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 11 | `gather_offload_async_done.14` | `call-done` | async-done | 0.41% | 3.00 | 138 | 21.72 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 12 | `gather_offload_async_done` | `call-done` | async-done | 0.41% | 2.99 | 138 | 21.7 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 13 | `gather_offload_async_done.16` | `call-done` | async-done | 0.41% | 2.99 | 138 | 21.69 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 14 | `gather_offload_async_done.2` | `call-done` | async-done | 0.41% | 2.99 | 138 | 21.67 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 15 | `gather_offload_async_done.12` | `call-done` | async-done | 0.41% | 2.99 | 138 | 21.67 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 16 | `gather_offload_async_done.18` | `call-done` | async-done | 0.41% | 2.96 | 138 | 21.45 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 17 | `top_k.377` | `sort` | sort | 0.36% | 2.63 | 138 | 19.09 | 1.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` |
| 18 | `top_k.121` | `sort` | sort | 0.36% | 2.63 | 138 | 19.08 | 1.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` |
| 19 | `top_k.253` | `sort` | sort | 0.32% | 2.35 | 138 | 17.02 | 1.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` |
| 20 | `top_k.161` | `sort` | sort | 0.32% | 2.35 | 138 | 17.01 | 1.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` |
| 21 | `top_k.345` | `sort` | sort | 0.32% | 2.34 | 138 | 16.98 | 1.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` |
| 22 | `top_k.413` | `sort` | sort | 0.32% | 2.34 | 138 | 16.96 | 1.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` |
| 23 | `top_k.321` | `sort` | sort | 0.32% | 2.34 | 138 | 16.93 | 1.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` |
| 24 | `top_k.289` | `sort` | sort | 0.32% | 2.33 | 138 | 16.88 | 1.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` |
| 25 | `top_k.449` | `sort` | sort | 0.32% | 2.33 | 138 | 16.88 | 1.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` |
| 26 | `top_k.209` | `sort` | sort | 0.32% | 2.33 | 138 | 16.86 | 1.8 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:258:32` |
| 27 | `copy.2583` | `copy` | data formatting | 0.31% | 2.25 | 46 | 48.85 | 679.7 | `null` | — | `empty in trace` |
| 28 | `gather_fusion.62` | `fusion` | custom fusion | 0.24% | 1.77 | 46 | 38.4 | 254.3 | `gather_fusion.62` | custom-call, slice, reshape, transpose, gather | `vllm_torchtpu/models/qwen4_exp/kernels/ple_state.py:74:11` |
| 29 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 0.22% | 1.62 | 46 | 35.13 | 65.8 | `null` | — | `vllm_torchtpu/compilation/helper_cache.py:126:0` |
| 30 | `broadcast_select_fusion.2` | `fusion` | loop fusion | 0.19% | 1.42 | 138 | 10.3 | 95.0 | `broadcast_select_fusion.2` | broadcast, slice, select | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:249:19` |

#### Distinct Custom-Call Shapes & Layouts (`iter1b_decode`)

| Custom Call Trace Name | Per-Call (µs) | Source Dispatcher | Operands (verbatim dtype[dims]{layout}) | Outputs (verbatim dtype[dims]{layout}) |
|---|---:|---|---|---|
| `RPAd-p_544-bq_1_1-bkv_16864_16864.16` | 23.62 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[16]{0:T(128)}`; `s32[3904]{0:T(1024)}`; `s32[17]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `RPAm-p_544-bq_8_8-bkv_1088_544.18` | 8.88 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[16]{0:T(128)}`; `s32[3904]{0:T(1024)}`; `s32[17]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,16,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `routing_gmm-local-local-g256-m128-k2048-k2128-n2048-tm16-tk2128-tn2048.41.rows_hbm` | 8.75 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[256]{0:T(256)S(1)}`; `s32[1]{0:T(128)}`; `s32[128]{0:T(128)}`; `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)S(1)}`; `bf16[256,2048,256]{2,1,0:T(8,128)(2,1)}`; `bf16[256,128,2048]{2,1,0:T(8,128)(2,1)}`; `s32[128]{0:T(128)S(1)}`; `s32[128]{0:T(128)}` | `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.39` | 6.59 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)S(6)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `f32[16,1,2048]{2,1,0:T(1,128)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `input_pack_b16_d2048_t8.56.in_hbm_ref_x` | 2.41 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `bf16[16,2048]{1,0:T(8,128)(2,1)}` | `bf16[16,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `output_reduce-t_16_k_8-h_2048.58` | 2.22 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[768]{0:T(1024)}`; `bf16[128,8,2,128]{3,2,1,0:T(2,128)(2,1)}` | `bf16[16,2048]{1,0:T(8,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c16.43` | 1.82 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[16]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[16,1,2048]{2,1,0:T(1,128)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `f32[16,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[16,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5730,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `lt.2182` | 1.31 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:178:0` | `s64[]{:T(128)}` | `u32[]{:T(128)}` |
| `custom-call.40` | 1.1 | `empty in trace` | `s64[16]{0:T(128)}` | `u32[16]{0:T(128)}` |
| `sub.1662` | 1.03 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:179:0` | `s64[]{:T(128)}` | `u32[]{:T(128)}` |

---

### 8.3 `iter3a_ep4_hcsp prefill` (`2026_12_26_02_11_04`)

| # | Trace Name | HLO Op | Category | Self % | Total Self (ms, 8 cores) | Occ | Per-Call (µs) | HBM BW (GB/s) | Fusion | Fused With | Source (`file:line`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `gather_offload_async_done.78` | `call-done` | async-done | 3.55% | 2425.88 | 30,464 | 79.63 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 2 | `gather_offload_async_done.86` | `call-done` | async-done | 3.55% | 2425.68 | 30,464 | 79.62 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 3 | `gather_offload_async_done.82` | `call-done` | async-done | 3.55% | 2425.58 | 30,464 | 79.62 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 4 | `gather_offload_async_done.74` | `call-done` | async-done | 3.55% | 2425.43 | 30,464 | 79.62 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 5 | `gather_offload_async_done.70` | `call-done` | async-done | 2.76% | 1890.43 | 23,744 | 79.62 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 6 | `gather_offload_async_done.50` | `call-done` | async-done | 2.68% | 1831.50 | 22,336 | 82.0 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 7 | `gather_offload_async_done.58` | `call-done` | async-done | 2.60% | 1778.79 | 22,336 | 79.64 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 8 | `gather_offload_async_done.54` | `call-done` | async-done | 2.60% | 1778.62 | 22,336 | 79.63 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 9 | `gather_offload_async_done.66` | `call-done` | async-done | 2.60% | 1778.45 | 22,336 | 79.62 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 10 | `gather_offload_async_done.62` | `call-done` | async-done | 2.60% | 1778.35 | 22,336 | 79.62 | 0.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 11 | `gather_offload_async_done.75` | `call-done` | async-done | 1.65% | 1128.23 | 30,464 | 37.03 | 211.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 12 | `gather_offload_async_done.79` | `call-done` | async-done | 1.65% | 1127.50 | 30,464 | 37.01 | 211.4 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 13 | `gather_offload_async_done.83` | `call-done` | async-done | 1.65% | 1126.79 | 30,464 | 36.99 | 211.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 14 | `gather_offload_async_done.87` | `call-done` | async-done | 1.65% | 1126.16 | 30,464 | 36.97 | 211.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 15 | `gather_offload_async_done.71` | `call-done` | async-done | 1.29% | 879.49 | 23,744 | 37.04 | 211.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 16 | `copy.7138.remat_compressed` | `copy` | data formatting | 1.26% | 860.28 | 30,464 | 28.24 | 554.1 | `null` | — | `empty in trace` |
| 17 | `gather_offload_async_done.55` | `call-done` | async-done | 1.21% | 827.66 | 22,336 | 37.05 | 211.1 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 18 | `gather_offload_async_done.63` | `call-done` | async-done | 1.21% | 827.50 | 22,336 | 37.05 | 211.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 19 | `gather_offload_async_done.67` | `call-done` | async-done | 1.21% | 827.25 | 22,336 | 37.04 | 211.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 20 | `gather_offload_async_done.59` | `call-done` | async-done | 1.21% | 827.05 | 22,336 | 37.03 | 211.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 21 | `gather_offload_async_done.51` | `call-done` | async-done | 1.21% | 826.33 | 22,336 | 37.0 | 211.5 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 22 | `copy.7135.remat_compressed` | `copy` | data formatting | 0.98% | 670.52 | 23,744 | 28.24 | 554.1 | `null` | — | `empty in trace` |
| 23 | `copy.7123.remat_compressed` | `copy` | data formatting | 0.92% | 630.76 | 22,336 | 28.24 | 554.1 | `null` | — | `empty in trace` |
| 24 | `copy.7129.remat_compressed` | `copy` | data formatting | 0.92% | 630.76 | 22,336 | 28.24 | 554.1 | `null` | — | `empty in trace` |
| 25 | `copy.7126.remat_compressed` | `copy` | data formatting | 0.92% | 630.72 | 22,336 | 28.24 | 554.1 | `null` | — | `empty in trace` |
| 26 | `copy.7132.remat_compressed` | `copy` | data formatting | 0.92% | 630.69 | 22,336 | 28.24 | 554.2 | `null` | — | `empty in trace` |
| 27 | `copy.7144` | `copy` | data formatting | 0.64% | 439.46 | 30,464 | 14.43 | 1084.7 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 28 | `copy.7138` | `copy` | data formatting | 0.64% | 438.05 | 30,464 | 14.38 | 1088.2 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 29 | `copy.7141` | `copy` | data formatting | 0.64% | 436.08 | 30,464 | 14.31 | 1093.1 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 30 | `copy.7138.remat_uncompressed` | `copy` | data formatting | 0.63% | 433.24 | 30,464 | 14.22 | 1100.3 | `null` | — | `empty in trace` |

#### Distinct Custom-Call Shapes & Layouts (`iter3a_ep4_hcsp_prefill`)

| Custom Call Trace Name | Per-Call (µs) | Source Dispatcher | Operands (verbatim dtype[dims]{layout}) | Outputs (verbatim dtype[dims]{layout}) |
|---|---:|---|---|---|
| `RPAm-p_544-bq_256_128-bkv_1088_544.13` | 3899.37 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `routing_gmm-local-local-g64-m65536-k2048-k2512-n2048-tm256-tk2512-tn2048.48.rows_hbm` | 652.71 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[256]{0:T(256)}`; `s32[1]{0:T(128)}`; `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}`; `bf16[64,2048,1024]{2,1,0:T(8,128)(2,1)}`; `bf16[64,512,2048]{2,1,0:T(8,128)(2,1)}`; `s32[65792]{0:T(1024)}`; `s32[65792]{0:T(1024)}` | `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c64.31` | 512.98 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[8192,1,2048]{2,1,0:T(1,128)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `output_reduce-t_8192_k_8-h_2048.54` | 200.97 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[84480]{0:T(1024)}`; `bf16[65536,8,2,128]{3,2,1,0:T(2,128)(2,1)}` | `bf16[8192,2048]{1,0:T(8,128)(2,1)}` |
| `custom-call.348` | 0.07 | `empty in trace` |  | `bf16[8,8,4,256]{3,2,1,0:T(4,128)(2,1)}` |
| `input_pack_b2048_d2048_t512.41` | 8.27 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `bf16[2048,2048]{1,0:T(8,128)(2,1)}` | `bf16[2048,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `topk_all_gather_b2048_k8_n4_recv.48` | 4.15 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[1,1,16384]{2,1,0:T(1,128)}`; `bf16[1,1,16384]{2,1,0:T(2,128)(2,1)}`; `s32[4,1,16384]{2,1,0:T(1,128)}`; `bf16[4,1,16384]{2,1,0:T(2,128)(2,1)}`; `s32[]{:S(2)}`; `s32[]{:S(2)}`; `s32[]{:S(2)}` | `s32[4,1,16384]{2,1,0:T(1,128)}`; `bf16[4,1,16384]{2,1,0:T(2,128)(2,1)}`; `s32[]{:S(2)}`; `s32[]{:S(2)}` |
| `topk_all_gather_b2048_k8_n4_send.48` | 3.95 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[1,1,16384]{2,1,0:T(1,128)}`; `bf16[1,1,16384]{2,1,0:T(2,128)(2,1)}` | `s32[4,1,16384]{2,1,0:T(1,128)}`; `bf16[4,1,16384]{2,1,0:T(2,128)(2,1)}`; `s32[]{:S(2)}`; `s32[]{:S(2)}`; `s32[]{:S(2)}` |
| `RPAd-p_544-bq_1_1-bkv_16864_16864.10` | 2.28 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.31` | 1.76 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)S(6)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `f32[8192,1,2048]{2,1,0:T(1,128)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `lt.2522` | 1.09 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:178:0` | `s64[]{:T(128)}` | `u32[]{:T(128)}` |
| `sub.1666` | 1.02 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:179:0` | `s64[]{:T(128)}` | `u32[]{:T(128)}` |

---

### 8.4 `iter3b_qsa64_rs prefill` (`2026_12_26_02_48_54`)

| # | Trace Name | HLO Op | Category | Self % | Total Self (ms, 8 cores) | Occ | Per-Call (µs) | HBM BW (GB/s) | Fusion | Fused With | Source (`file:line`) |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `gather_fusion.14` | `fusion` | custom fusion | 0.00% | 0.41 | 96 | 768.05 | 0.7 | `gather_fusion.14` | broadcast, reshape, transpose, and, shift-right-logical, concatenate... | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 2 | `gather_fusion.18` | `fusion` | custom fusion | 0.02% | 15.87 | 16 | 767.44 | 1.0 | `gather_fusion.18` | broadcast, reshape, transpose, and, shift-right-logical, concatenate... | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 3 | `gather_fusion.17` | `fusion` | custom fusion | 0.02% | 15.88 | 16 | 767.43 | 1.0 | `gather_fusion.17` | broadcast, reshape, transpose, and, shift-right-logical, concatenate... | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 4 | `gather_fusion.16` | `fusion` | custom fusion | 0.02% | 15.87 | 16 | 767.43 | 1.0 | `gather_fusion.16` | broadcast, reshape, transpose, and, shift-right-logical, concatenate... | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 5 | `gather_fusion.15` | `fusion` | custom fusion | 0.02% | 15.88 | 16 | 767.43 | 1.0 | `gather_fusion.15` | broadcast, reshape, transpose, and, shift-right-logical, concatenate... | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 6 | `gather_fusion.21` | `fusion` | custom fusion | 0.02% | 15.89 | 16 | 767.42 | 1.0 | `gather_fusion.21` | broadcast, reshape, transpose, and, shift-right-logical, concatenate... | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 7 | `gather_fusion.19` | `fusion` | custom fusion | 0.02% | 15.91 | 16 | 767.42 | 1.0 | `gather_fusion.19` | broadcast, reshape, transpose, and, shift-right-logical, concatenate... | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 8 | `gather_fusion.20` | `fusion` | custom fusion | 0.02% | 15.90 | 16 | 767.42 | 1.0 | `gather_fusion.20` | broadcast, reshape, transpose, and, shift-right-logical, concatenate... | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 9 | `gather_fusion.22` | `fusion` | custom fusion | 0.02% | 15.90 | 16 | 767.42 | 1.0 | `gather_fusion.22` | broadcast, reshape, transpose, and, shift-right-logical, concatenate... | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 10 | `gather_fusion.23` | `fusion` | custom fusion | 0.02% | 15.90 | 16 | 767.42 | 1.0 | `gather_fusion.23` | broadcast, reshape, transpose, and, shift-right-logical, concatenate... | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:471:15` |
| 11 | `copy.6472.remat_compressed` | `copy` | data formatting | 1.08% | 796.37 | 3,776 | 210.9 | 593.6 | `null` | — | `empty in trace` |
| 12 | `copy.6475.remat_compressed` | `copy` | data formatting | 1.08% | 796.37 | 3,776 | 210.9 | 593.6 | `null` | — | `empty in trace` |
| 13 | `copy.6478.remat_compressed` | `copy` | data formatting | 1.08% | 796.37 | 3,776 | 210.9 | 593.6 | `null` | — | `empty in trace` |
| 14 | `copy.6469.remat_compressed` | `copy` | data formatting | 1.08% | 796.36 | 3,776 | 210.9 | 593.6 | `null` | — | `empty in trace` |
| 15 | `copy.6466.remat_compressed` | `copy` | data formatting | 1.08% | 796.36 | 3,776 | 210.9 | 593.6 | `null` | — | `empty in trace` |
| 16 | `copy.6463.remat_compressed` | `copy` | data formatting | 1.08% | 796.34 | 3,776 | 210.89 | 593.6 | `null` | — | `empty in trace` |
| 17 | `gather_offload_async_done.53` | `call-done` | async-done | 0.00% | 2.34 | 16 | 151.39 | 427.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 18 | `gather_offload_async_done.56` | `call-done` | async-done | 0.00% | 2.26 | 16 | 146.4 | 443.9 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 19 | `gather_offload_async_done.50` | `call-done` | async-done | 0.00% | 2.19 | 16 | 139.91 | 458.3 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 20 | `gather_offload_async_done.59` | `call-done` | async-done | 0.00% | 2.17 | 16 | 138.97 | 460.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 21 | `gather_offload_async_done.62` | `call-done` | async-done | 0.00% | 2.09 | 16 | 135.93 | 480.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 22 | `gather_offload_async_done.65` | `call-done` | async-done | 0.00% | 2.14 | 16 | 135.6 | 467.7 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 23 | `gather_offload_async_done.77` | `call-done` | async-done | 0.00% | 2.09 | 16 | 134.22 | 478.1 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 24 | `gather_offload_async_done.71` | `call-done` | async-done | 0.00% | 2.11 | 16 | 133.85 | 473.6 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 25 | `gather_offload_async_done.74` | `call-done` | async-done | 0.00% | 2.08 | 16 | 132.44 | 482.0 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 26 | `gather_offload_async_done.68` | `call-done` | async-done | 0.00% | 2.07 | 16 | 132.06 | 484.9 | `null` | — | `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py:477:15` |
| 27 | `copy.6463.remat_uncompressed` | `copy` | data formatting | 0.57% | 423.20 | 3,776 | 112.08 | 1116.9 | `null` | — | `empty in trace` |
| 28 | `copy.6466.remat_uncompressed` | `copy` | data formatting | 0.57% | 423.20 | 3,776 | 112.08 | 1117.0 | `null` | — | `empty in trace` |
| 29 | `copy.6472.remat_uncompressed` | `copy` | data formatting | 0.57% | 423.17 | 3,776 | 112.07 | 1117.0 | `null` | — | `empty in trace` |
| 30 | `copy.6475.remat_uncompressed` | `copy` | data formatting | 0.57% | 423.16 | 3,776 | 112.07 | 1117.0 | `null` | — | `empty in trace` |

#### Distinct Custom-Call Shapes & Layouts (`iter3b_qsa64_rs_prefill`)

| Custom Call Trace Name | Per-Call (µs) | Source Dispatcher | Operands (verbatim dtype[dims]{layout}) | Outputs (verbatim dtype[dims]{layout}) |
|---|---:|---|---|---|
| `RPAm-p_544-bq_256_128-bkv_1088_544.19` | 3899.49 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `routing_gmm-local-remote-g64-m65536-k2048-k2512-n2048-tm256-tk2512-tn2048.61.rows_hbm` | 1719.74 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[256]{0:T(256)}`; `s32[1]{0:T(128)S(6)}`; `bf16[8192,8,2,128]{3,2,1,0:T(2,128)(2,1)}`; `bf16[64,2048,1024]{2,1,0:T(8,128)(2,1)}`; `bf16[64,512,2048]{2,1,0:T(8,128)(2,1)}`; `s32[65792]{0:T(1024)}`; `s32[65792]{0:T(1024)}` | `bf16[16384,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_per_seq_b1_c64.31` | 512.92 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[8192]{0:T(1024)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `f32[8192,1,2048]{2,1,0:T(1,128)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `output_reduce-t_2048_k_8-h_2048.79` | 54.0 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[23040]{0:T(1024)}`; `bf16[16384,8,2,128]{3,2,1,0:T(2,128)(2,1)}` | `bf16[2048,2048]{1,0:T(8,128)(2,1)}` |
| `input_pack_b2048_d2048_t512.79` | 8.28 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `bf16[2048,2048]{1,0:T(8,128)(2,1)}` | `bf16[2048,8,2,128]{3,2,1,0:T(2,128)(2,1)}` |
| `custom-call.354` | 0.08 | `empty in trace` |  | `bf16[2,64,4,256]{3,2,1,0:T(4,128)(2,1)}` |
| `topk_all_gather_b2048_k8_n4_send.40` | 3.64 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[1,1,16384]{2,1,0:T(1,128)}` | `s32[4,1,16384]{2,1,0:T(1,128)}`; `s32[]{:S(2)}`; `s32[]{:S(2)}`; `s32[]{:S(2)}` |
| `topk_all_gather_b2048_k8_n4_recv.40` | 3.34 | `vllm_torchtpu/models/qwen4_exp/adapter/moe.py:208:15` | `s32[1,1,16384]{2,1,0:T(1,128)}`; `s32[4,1,16384]{2,1,0:T(1,128)}`; `s32[]{:S(2)}`; `s32[]{:S(2)}`; `s32[]{:S(2)}` | `s32[4,1,16384]{2,1,0:T(1,128)}`; `s32[]{:S(2)}`; `s32[]{:S(2)}` |
| `RPAd-p_544-bq_1_1-bkv_16864_16864.11` | 2.26 | `vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925:23` | `s32[64]{0:T(128)}`; `s32[15616]{0:T(1024)}`; `s32[65]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[3]{0:T(128)}`; `s32[4]{0:T(128)}`; `s32[6]{0:T(128)}`; `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,1,2,256]{3,2,1,0:T(2,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` | `bf16[1,8192,2,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `fused_conv1d_gdn_batched_b4_c1.35` | 5.92 | `vllm_torchtpu/kernels/gdn/v3/wrapper.py:780:15` | `s32[]{:T(128)S(6)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64]{0:T(128)S(1)}`; `s32[64,1]{1,0:T(8,128)S(1)}`; `f32[8192,1,2048]{2,1,0:T(1,128)}`; `f32[8192,1,128]{2,1,0:T(1,128)S(1)}`; `f32[8192,1,128]{2,1,0:T(1,128)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}`; `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `f32[4,1,2048]{2,1,0:T(1,128)S(1)}`; `f32[8]{0:T(128)S(1)}`; `bf16[8]{0:T(256)(128)(2,1)S(1)}` | `bf16[8192,8,128]{2,1,0:T(8,128)(2,1)}`; `bf16[5713,544,1,2,256]{4,3,2,1,0:T(2,128)(2,1)}` |
| `lt.2320` | 1.07 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:178:0` | `s64[]{:T(128)}` | `u32[]{:T(128)}` |
| `sub.1666` | 1.01 | `vllm_torchtpu/models/qwen4_exp/layers/ple.py:179:0` | `s64[]{:T(128)}` | `u32[]{:T(128)}` |

---

## 9. Saved Raw Artifacts (`<work>`)

All raw XProf JSON outputs, HLO graphs (`graph_viewer_main.txt`), per-rank `events_db_info` and `rank0_per_chunk_breakdown.json`, LLO static analyses, and `sol_e2e_gaps.json` are saved under:
`~/.tpu-agent-suite/runs/20261226T014831Z-c3671126c4cb/artifacts/tpu-diagnostics/`
