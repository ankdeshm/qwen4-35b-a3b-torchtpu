# Qwen4-35B-A3B on Cloud TPU — Appendix & Complete Optimization Log

This appendix records the full chronological engineering log across both **PyTorch/TPU (`torch_tpu`)** serving engines (`vllm-torchtpu` and `sglang-torchtpu`), including every configuration and code change tested, negative ablations, XProf HLO root-cause breakdowns, custom Pallas kernel campaigns, end-to-end accuracy verification, and upstream issues encountered. All headline summaries live in [README.md](README.md) and side-by-side comparisons live in [comparisons/](comparisons/).

---

## 1. Model License, Architecture & Hardware Baseline

- **Model:** `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`), **Apache-2.0** license (permissive commercial use, modification, and redistribution; no territorial, revenue, or user-count restrictions).
- **Architecture:** 40 decoder layers (30 Gated DeltaNet linear-attention layers + 10 full Query-Sparse Attention layers selecting top-512 4-token blocks = 2,048 keys per query), 256 routed MoE experts (top-8 active) + 1 shared expert, 4-stream Hyper-Connections (`hc_count=4`, `hc_lowrank=256`, `hidden_size=2048`), Layer-2 Per-Layer Embedding (PLE, `ple_embed_dim=2048`, `ple_conv_kernel_size=4`), BF16 weights/activations/KV cache, `1,048,576` native `max_position_embeddings` (served at `--max-model-len 131072` on `vllm-torchtpu`).
- **Measured Hardware (TPU v5p):** Two identical 16-chip Cloud TPU v5p Spot slices (`2x2x4`, 4× `ct5p-hightpu-4t` hosts per slice, 4 chips/host, 95.73 GiB HBM/chip = 1,532 GiB HBM/slice, 2,764.8 GB/s peak HBM bandwidth per chip across 2 TensorCores in Megacore/SPMD).
- **Software stacks (strictly PyTorch/TPU, pinned OCI digests):**
  - `vllm-torchtpu`: `docker.io/vllm/vllm-torchtpu:nightly-20261217-3931756-v0.34.0@sha256:49919dc6469a29679c2892e4f9d0a2909e2c75de5db0ff801964e94e5ea57436`
  - `sglang-torchtpu`: `docker.io/lmsysorg/sglang:nightly-dev-tpu-20261225-b502d91@sha256:c43f076ca11f8b89389c02a5a760a3b14253a525fede0c3d86d70747bf18fecd`

---

## 2. Analytic TPU v5p Roofline Floors (`tpu-roofline`)

Modelled hardware Speed-of-Light (SoL) floors for `Qwen/Qwen4-35B-A3B` BF16 on TPU v5p (`TP=4`, 4 chips = 11.06 TB/s aggregate HBM bandwidth, 1,836.0 TFLOP/s aggregate BF16 MXU at 4 × 459 TFLOP/s):

| Regime (`TP=4`, BF16) | Modelled SoL Floor | Key Notes |
|---|---:|---|
| Decode `b=1`, `1K` context | **`1.035 ms/step`** | Memory-bandwidth bound (active weights + GDN/QSA state) |
| Decode `b=1`, `32K` context | **`1.047 ms/step`** | `+0.012 ms` delta vs. `1K` (10L QSA attends only 2,048 sparse keys; 30L GDN is constant-state) |
| Decode `b=64`, `1K` context | **`7.606 ms/step`** (`EP=4: 7.470 ms`) | Uniform-routing MoE HBM floor `5.52 ms` |
| Prefill `1K` tokens | **`17.215 ms`** | Compute + HBM mixed |
| Prefill `32K` tokens (`4 × 8192` chunks) | **`384.65 ms`** (`EP=4: 317.34 ms`, `EP=4+HC-SP: 252.78 ms`) | 10-layer QSA + indexer SoL = **`35.98 ms`** (`~0.90 ms/layer/chunk`) |

Full analytic report and JSON: [results/v5p-16/tpu-agent-suite/roofline/](results/v5p-16/tpu-agent-suite/roofline/).

---

## 3. `vllm-torchtpu` Chronological Iteration Log (What Worked & What Did Not)

| Iteration | Configuration / Code Change | Key Measured Outcome (`TP=4` unless noted) | Verdict |
|---|---|---|---|
| **Iter 1A** | Baseline BF16, `TP=4` & `4 × TP=4`, Prefix Caching OFF (`max_model_len=131072`, `max_num_seqs=64`, `max_num_batched_tokens=8192`) | `512/256 c=1`: `96.25 tok/s` (`61.6 ms` / `10.19 ms`); `1K/960 c=64`: `2,552.14 tok/s`; `32K/256 c=1`: `18.42 tok/s` (`10,202 ms` / `14.49 ms`); `32K/256 c=8`: `21.82 tok/s` (`23,443 ms`); `64K c=1`: `9.57 tok/s` (`22,637 ms`); `128K c=1`: `4.74 tok/s` (`49,180 ms`); 16-chip `1K/960 c=256`: `10,140.08 tok/s` (`99.3%` scaling); 16-chip `32K/256 c=32`: `87.21 tok/s`. | **Baseline** |
| **Iter 1B** | Enable Automatic Prefix Caching (`--enable-prefix-caching`) + 32K XProf capture | `32K/256 c=8` (`30.4K` prefix): `78.50 tok/s` (`3.69×` vs. Iter 1B cold `21.28`), TTFT `23,636 → 8,876 ms` (`-62.4%`); `64K/256 c=4` (`51.2K` prefix): `20.54 tok/s`, TTFT `19,804 ms` (`59.8%` hit). *(Note: Iter 1B `4xtp4_fleet_prefix` `32K/256 c=32` was excluded as seed-reuse cross-run cache contamination — it recorded `95.54%` hit on an `80%` prefix — and `tp4_prefix/pc_isl8k_p0_hr0_c8.json` had a `13.27%` cold-run leak; clean uncontaminated 16-chip `25.6K` PC baseline is Iter 3A `111.17 tok/s`, `14,251 ms` TTFT, `71.0%` hit.)* | **Worked (Keep)** |
| **Iter 2** | `--kv-cache-dtype fp8`, `max_num_seqs=128`, PC ON + XProf | **Severe regression:** Decode regressed `3.33×–6.93×`; live `32K/256 c=1` TTFT regressed `+60.4%` (`10,202 → 16,363 ms`; truncated XProf `prefill_only` sum `+34.8%`). XProf proved `ple_state.py:74` `slice_bitcast_fusion.1` exploded `12.2×` under FP8 KV pools. | **Did Not Work (Rejected)** |
| **Iter 3A** | `--enable-expert-parallel` (`EP=4`) + `--enable-hc-sp` + PC ON + XProf | Short-context TTFT improved `-20% to -27%` (`512/256 c=1`: `49.2 ms`, `1K/256 c=64`: `799.7 ms`); `1K/960 c=64`: `2,599.8 tok/s`; 16-chip `1.5K PC c=64`: `4,083.1 tok/s`. `32K` cold prefill unchanged (`10,326 ms`). | **Partial Win (Short TTFT)** |
| **Iter 3B** | `EP=4 + HC-SP` + `tpu_moe_remote_scatter=true` + `qsa.py` `_SPARSE_ATTN_BATCH=64` + XProf | `32K/256 c=1` TTFT `-8.9%` vs. baseline (`9,298.8 ms`). XProf revealed `remote_scatter=true` increased `routing_gmm` LLO register spills `10.9×` (`2.13 → 23.17 MB`) and `_SPARSE_ATTN_BATCH=64` regressed `_PagedRows.slots` to `1,056.8 ms/chunk` via 71%-scalar TC `gather_fusion`. | **Superseded by Iter 5–6** |
| **Iter 4** | Multi-host Ray `TP=8` (`EP=8 + HC-SP + RS`) & `TP=16` test | `TP=8` `512/256 c=1`: `115.9 tok/s` (`40.4 ms` / `8.50 ms`), `1K/960 c=128`: `4,119.9 tok/s`, `32K/256 c=1` TPOT `12.78 ms`. **`TP=16` failed** with upstream PLE state block limit (`PLE state needs 73744 elements > 69632`). | **Latency Baseline (`TP=8` max)** |
| **Iter 5A** | `tpu-code-arm` QSA patch ([patches/tpu_code_arm_qsa.patch](patches/tpu_code_arm_qsa.patch)) on clean `TP=4` BF16 + PC | Standalone QSA prefill `220.97 → 93.79 ms` (`2.36×`, archived in `tpu-agent-suite/code-arm/`; note its standalone review returned `PLAUSIBLE-UNCONFIRMED`, superseded by Pallas QSA in Iter 6). Serving: `32K/256 c=1` `18.42 → 32.4 tok/s`, TTFT `10,202 → 4,525 ms`; `64K c=1` TTFT `22,637 → 10,659 ms`; `128K c=1` TTFT `49,180 → 26,205 ms`. | **Major Win (Superseded by Iter 6C)** |
| **Iter 5B** | Stack Iter 5A QSA + `ple_state` `fori_loop(dynamic_slice, unroll=4)` ([patches/ple_state_dynamic_slice.patch](patches/ple_state_dynamic_slice.patch)) + 32K XProf | Replaced full-pool gather with `fori_loop(dynamic_slice, unroll=4)` (note: `jax.vmap(dynamic_slice)` failed to eliminate the gather). Serving cut a uniform `-2.73 ms/tok` across all decode contexts (`512/256 c=1`: `129.25 tok/s`, `7.54 ms` TPOT; `32K/256 c=1`: `35.63 tok/s`, `10.51 ms` TPOT; XProf verified `ple_state.py` `2.870 → 0.325 ms/step`, `8.82×` faster). | **Major Win (Keep `ple_state` patch)** |
| **Iter 5C** | Stack Iter 5B + `EP=4 + --enable-hc-sp` | Lowest short-context TTFT on `TP=4` (`512/256 c=1`: `46.2 ms`, `1K/256 c=64`: `792.4 ms`, `2,220.5 tok/s`), trading `+0.65 ms/tok` decode latency (`7.54 → 8.19 ms`) from EP/SP collectives. | **Short-TTFT Variant** |
| **Iter 6A / 6B** | `tpu-pallas` QSA kernel ([patches/tpu_pallas_qsa.patch](patches/tpu_pallas_qsa.patch)) + `ple_state` (6A: `EP=1`; 6B: `EP=4+HC-SP`) + 32K XProf + `MMLU-Pro` & `120K` Needle eval | **Single-request breakthrough + multi-request regression caught:** `32K/256 c=1` jumped to `65.14 tok/s` (`1,721 ms` TTFT, `8.67 ms` TPOT), `64K c=1` `4,525 ms` TTFT, `128K c=1` `12,766 ms` TTFT; passed `4/4` Needle up to `120K` and `0.445 ± 0.035` `MMLU-Pro` (`n=200`). **However, `32K c=8` regressed to `25.54 tok/s` (`37,681 ms` TTFT) and `64K c=4` to `10.71 tok/s`** because `single_req = query_start_loc[1] == query_start_loc[num_reqs]` routed mixed chunked-prefill+decode batches (`T=8192`) into `_pallas_decode_qsa`. | **Partial (Fixed in Iter 6C)** |
| **Iter 6C** | Stack Iter 6A + mixed-batch chunked-prefill routing fix ([patches/tpu_pallas_qsa_mixed_batch.patch](patches/tpu_pallas_qsa_mixed_batch.patch)) + full `TP=4` (25 pts), 16-chip `4 × TP=4` fleet (16 pts), `n=3` replicates & full accuracy evals | **Resolved the mixed-batch regression (`4.76×` recovery on `32K c=8`, `4.57×` on `64K c=4`).** `TP=4`: `32K/256 c=1` **`65.22 tok/s`** (`1,716 ms` TTFT, `8.66 ms` TPOT); `32K/256 c=8` **`121.67 tok/s`** (`5.58×` vs. baseline) / **`336.26 tok/s`** with `30.4K` PC (`4.28×` vs. 1B PC, `15.4×` vs. cold); `64K/256 c=4` **`48.99 tok/s`** / **`89.22 tok/s`** with `51.2K` PC (`4.34×` vs. 1B PC `20.54`); `128K/256 c=1` **`16.59 tok/s`** (`12,765 ms` TTFT). 16-chip `4 × TP=4`: `32K/256 c=32` **`486.39 tok/s`** cold (`99.9%` scaling) / **`761.97 tok/s`** with `30.4K` PC (`56.7%` of `4×TP=4` PC); `1K/960 c=256` **`11,217.59 tok/s`** (`+10.6%`, TTFT `828.7 → 967.3 ms`, `+16.7%`). **Short-context trade-offs vs. Iter 5B:** `512/256 c=64` `-2.95%` (`2,548.98 → 2,473.89 tok/s`, TTFT `730.7 → 791.2 ms`), `1.5K PC c=16` `-3.52%` (`1,407.43 → 1,357.93`), `1K/256 c=32` `-1.44%` (`1,756.79 → 1,731.45`), `1K/960 c=64` `-0.98%` (`2,871.34 → 2,843.19`). | **Champion `vllm-torchtpu` (Keep)** |

### `vllm-torchtpu` XProf Before vs. After (`tpu-diagnostics`, 32K Unified 4-Rank Trace)

![XProf HLO Attribution Across Iterations](assets/05_xprof_before_after_breakdowns.png)

- **32K Prefill (`4 × 8192`-tok chunks, Iter 5B → Iter 6 Pallas QSA):**
  - Chunk 2 (`16K..24K`, measured across all 3 runs) dropped from **`2,801.93 ms`** (Iter 1B) → `1,216.63 ms` (Iter 5B) → **`432.62 ms`** (Iter 6, **`6.48×` faster vs. Iter 1B**, **`2.81×` vs. Iter 5B**); full 4-chunk 32K device time dropped from `4,347.17 ms` (Iter 5B) to **`1,596.47 ms`** unskewed (`2.72×` faster).
  - `kernels/qsa.py` Chunk 2 dropped **`19.56×`** vs. Iter 1B (`2,572.64 → 893.91 → 131.55 ms`), and 4-chunk `qsa.py` dropped **`7.28×`** vs. Iter 5B (`3,110.84 → 427.21 ms` = `26.77%` of 4-chunk prefill).
  - **Zero SparseCore offloads inside `kernels/qsa.py`** (`0` events, `0.000 ms`, down from `51,774` ops / `~825 ms` in Iter 5B and `4,142 ms` in Iter 1B) and **zero VMEM spills (`0 B`, `0` spill/fill bundles)** verified across all 32 compiled QSA LLO kernel instances in `prefill_only/rank0`.
  - Remaining prefill levers after Iter 6: `qsa_prefill_fused` linear `+49.1 ms/chunk` Phase-1 indexer slope (`26.77%` / `427.2 ms`), unsharded 4-stream Hyper-Connections (`23.57%` / `376.2 ms`), MoE `EP=1` (`11.26%` / `179.6 ms`), unconditional discarded dense `rpa_v3` at `layers/attention/qsa.py:174` (`9.93%` / `158.4 ms`), collectives (`7.93%` / `126.5 ms`), and Layer-2 PLE N-gram gather (`6.47%` / `103.2 ms`).
- **32K Decode (`c=1`, steady 16-token bucket):**
  - Forward wall dropped from **`14.30 ms/step`** (Iter 1B) → `10.308 ms/step` (Iter 5B) → **`8.432 ms/step`** (Iter 6, `+0.190 ms` runner = `8.62 ms` vs. `8.66 ms` live TPOT; **`1.70×` faster vs. Iter 1B**).
  - `qsa.py` dropped **`3.54×`** vs. Iter 1B (`4.338 → 3.042 → 1.224 ms/step`, `14.74%`, falling from `#1` to `#4`); `ple_state.py` stayed `8.82×` faster (`2.870 → 0.325 ms/step`).
  - Remaining top decode levers: Hyper-Connections (`#1`, `1.947 ms/step` = `23.43%`), MoE + Router (`#2`, `1.691 ms/step` = `20.35%`, of which `1.329 ms` = `78.6%` is non-GMM router/dispatch glue), Pallas QSA (`1.224 ms/step`), unattributed HBM copies (`0.881 ms/step`, led by `copy.1845` copying the 134.2 MB PLE table every step), and discarded dense `rpa_v3` (`0.309 ms/step`).

Full vLLM diagnostics reports: [qwen4_v5p_32k_report.md](results/v5p-16/tpu-agent-suite/diagnostics/qwen4_v5p_32k_report.md), [qwen4_v5p_vllm_iter5b_32k_vs_iter1b.md](results/v5p-16/tpu-agent-suite/diagnostics/qwen4_v5p_vllm_iter5b_32k_vs_iter1b.md), and [qwen4_v5p_vllm_iter6_32k_pallas_qsa_report.md](results/v5p-16/tpu-agent-suite/diagnostics/qwen4_v5p_vllm_iter6_32k_pallas_qsa_report.md).

---

## 4. `sglang-torchtpu` Chronological Iteration Log (What Worked & What Did Not)

| Iteration | Configuration / Code Change | Key Measured Outcome (`TP=4` unless noted) | Verdict |
|---|---|---|---|
| **Iter 1A** | Eager mode (`--disable-radix-cache`, no `--enable-torch-compile`) | `3.75 tok/s`, TPOT `265.1 ms`. | **Eager Baseline** |
| **Iter 2A** | `--enable-torch-compile`, `pallas_tpu_rpa_v3`, `bs=64`, Radix OFF (`context_length=2048`, `tokens=512 1024 2048`, `SGLANG_TPU_VIT_PRECOMPILE_SIZES=""`) | `512/256 c=1`: `108.7 tok/s` (`8.92 ms` TPOT); `1K/960 c=64`: `3,270.3 tok/s`; 16-chip `1K/960 c=256`: `12,554.84 tok/s` (`784.7/chip`). Note: `tokens=4096` crashes XLA compile at `gather_emitter.cc:5140`. | **Major Win (`29×` vs. eager)** |
| **Iter 2B** | Enable RadixAttention (Radix ON) | `1.5K/256 c=16` (`1280` prefix): `1,195.6 tok/s` (`+31.7%`, `363.9 ms` TTFT); 16-chip: `3,696.7 tok/s`. | **Worked (Keep)** |
| **Iter 3** | `--moe-runner-backend pallas_tpu_fused_decode` + `--attention-backend pallas_tpu_rpa_batched` + `bs=128` + Radix ON + 24 XProf traces | `1K/960 c=128`: `4,025.60 tok/s` (`1,006.4/chip`); 16-chip `1K/960 c=512`: `15,795.62 tok/s` (`987.2/chip`, `98.1%` scaling). | **Major Win (High Batch)** |
| **Iter 4A** | Switch attention backend to `pallas_tpu_rpa_v3` + `pallas_tpu_fused_decode` + `bs=128` + Radix ON (clean `/flush_cache` + unique seeds) | `1K/960 c=128`: `4,136.2 tok/s` (`+2.7%`, TTFT `-14.6%`); `1K/256 c=128`: `2,308.3 tok/s` (`+10.0%`). *(Initial un-flushed run had unintended Radix cross-run hits; caught via `sglang:cache_hit_rate` audit, discarded, and re-run cleanly.)* | **Worked (Keep)** |
| **Iter 4B** | `--ep-size 4` (tested with both `pallas_tpu_fused_decode` and `auto`) | **Crashed at `tokens=1024`** with upstream TPU v5p SparseCore bug: `AssertionError: num_row_partitions=16 must be <= num_simd_lanes=8` at `sglang_tpu/moe/pallas/sparse_core/ragged_gather_reduce_v2.py:675`. | **Upstream Bug (Blocked)** |
| **Iter 5** | Stack Iter 4A + packed `O(T*C)` Layer-2 PLE causal dilated 1D conv + `ragged_gather_v2` `indices.size <= 64` bypass ([patches/sglang_iter5_ragged_gather_and_packed_ple.patch](patches/sglang_iter5_ragged_gather_and_packed_ple.patch)) + phased XProf + 16-chip fleet (`--chunked-prefill-size 2048`) | Verified on-pod numerical parity against dense conv reference. `TP=4`: `1K/960 c=128` = `4,350.99 tok/s` (`+8.1%` vs. Iter 3), TTFT `-27.2%` (`5,107 → 3,718 ms`). 16-chip `1K/960 c=512` = `17,275.51 tok/s` (`99.3%` scaling). | **Major Win (Keep)** |
| **Iter 6** | Stack Iter 5 + custom Pallas Hyper-Connections kernels from `tpu-kernel-development` ([patches/sglang_iter6_pallas_hc.patch](patches/sglang_iter6_pallas_hc.patch), [patches/sglang_iter6_hc_kernel.py](patches/sglang_iter6_hc_kernel.py), [patches/sglang_iter6_hc_op.py](patches/sglang_iter6_hc_op.py)) + clean 4-rank phased XProf + full `TP=4` (17 pts), 16-chip `4 × TP=4` fleet (12 pts), `n=4` replicates & `gsm8k` eval | Compiled cleanly into 1 partition with `0` graph breaks (verified `0.900 ± 0.021` on 5-shot `gsm8k`, identical to vLLM Iter 6C). `TP=4`: **`1K/960 c=128` = `5,108.87 tok/s` (`1,277.2/chip`, `+17.4%` vs. Iter 5, `+26.9%` vs. Iter 3)**, TTFT `2,616 ms` (`-29.6%` vs. Iter 5, `-48.8%` vs. Iter 3); `1K/256 c=64` = **`2,655.66 tok/s` (`+27.2%` vs. Iter 5)**; `512/256 c=64` = **`3,107.86 tok/s` (`+20.1%`)**. **16-chip `4 × TP=4` `1K/960 c=512` = `20,388.06 tok/s` (`1,274.25/chip`, `99.8%` linear scaling, `+18.0%` vs. Iter 5, `+29.1%` vs. Iter 3).** *(Small-batch trade-off: 16-chip `1K/256 c=4` slipped `-1.8%` vs. Iter 5 from `422.14 → 414.62 tok/s`, within `1.2%–2.7%` replicate spread.)* | **Champion Throughput (Keep)** |

### `sglang-torchtpu` XProf Progression (`tpu-diagnostics`, Iter 3 → Iter 5 → Iter 6)

- **2K Extend (`c64_extend`, `12` pure 2K-padded steps):**
  - Step-to-step dropped **`125.34 ms`** (Iter 3) → `105.25 ms` (Iter 5, `-16.0%`) → **`74.50 ms`** (Iter 6, **`-29.2%` vs. Iter 5 / `1.68×` vs. Iter 3**; active ops `101.43 → 70.29 ms`, `-30.7%`), matching the live `-29.6%` TTFT reduction.
  - Iter 5 eliminated the `4.295 GB` `bf16[128, 2048, 8192]` Layer-2 PLE zero-broadcast/scatter/transpose/conv completely (`21.00 → 2.87 ms`, `7.3×` faster).
  - Iter 6 fired both Pallas Hyper-Connections kernels across all 80 transformer boundaries (`_mix_gate` `7.998 ms` @ `99.97 µs/call`, `_combine` `2.733 ms` @ `34.17 µs/call`), eliminated **158 of 163** `T(4,128) → T(8,128)` retile copies (`6.272 → 0.269 ms`, `-95.7%`), and slashed total Hyper-Connections **`3.69×`** (`42.05 ms` / `40.0%` → **`11.38 ms` / `15.3%`**).
  - Remaining top 2K extend levers: MoE non-GEMM combine/permute/routing (`15.69 ms` / `21.1%`), `gmm_v2` (`13.87 ms` / `18.6%`), post-Pallas HC (`11.38 ms` / `15.3%`), TP all-reduce (`8.63 ms` / `11.6%`).
- **`c=64` Pure Decode (`c64_decode_v2`, `12` pure `DECODE bs=64` steps, `0` extend steps, `0` stalls):**
  - Steady step-to-step runs **`13.938 ms`** (`12.961 ms` steady active, **`99.48%` steady TPU duty cycle**, `0.072 ms` idle gap).
  - Hyper-Connections dropped **`2.81×`** (`-64.4%`, `-1.989 ms`) from `3.089 ms` (Iter 5) → **`1.100 ms/step`** (`7.9%` of step; `_mix_gate` Stage 1 `0.425 ms` + Stage 2 `0.405 ms` + `_combine` `0.227 ms`), eliminating **158 of 162** retile copies (`-98.0%`). *(Cross-arm XProf caveats: Iter 6 allocated larger static HBM `87.0 GiB` vs. Iter 5 `64.8 GiB`, expanding `ple_state_pool` from `160.9 → 259.6 MB` and adding `+0.232 ms/step` to decode; additionally, `gmm_v2` measured `4.171 ms/step` under mid-generation steady expert routing diversity vs. `2.784 ms` in Iter 5's early-decode capture where `gmm_v2` was still ramping `2.24 → 3.18 ms`. Non-`gmm_v2` work dropped `-1.658 ms` from `10.455 → 8.797 ms`.)*
  - `sol_analyzer --e2e_gaps` (pairing Iter 6 `c64_extend` + `c64_decode_v2`): predicted E2E throughput rose **`+19.4%`** (`2,478.7 → 2,959.7 tok/s`), coverage rose `56.2% → 63.1%`, achieving **`47.0%` of current-config TPU v5p SoL** (`6,291.0 tok/s`).
  - Host CPU margin: `c=64` decode remains TPU-bound (`~4.4 ms` unprofiled margin above the `~9.2–9.8 ms` TorchDynamo host loop), though further `>3 ms` TPU cuts (e.g., FP8 MoE) will collide with that host wall unless `TorchDynamo Cache Lookup` (`3.86 ms`) is removed.
- **`c=1` Decode (`c1_decode`, `11` pure decode steps):**
  - Iter 5 eliminated `sc_ragged_gather_v2` (`2.110 → 0.023 ms`, zero SparseCore events), cutting TPU active compute `8.082 → 5.833 ms`. Iter 6 cut active TPU compute further to **`5.370 ms/step`** (`-7.9%`, HC `-26.4%` from `1.382 → 1.018 ms`).
  - However, `cpu:0` timelines confirm an invariant `~9.2 ms` unprofiled (`~10.4 ms` traced) host Python loop (`TorchDynamo Cache Lookup` `3.47–3.71 ms` + `aten::_to_copy` prep `~2.1 ms` + `Torch-Compiled Region` `1.26–1.41 ms` + 31 PJRT launches), leaving `4.23 ms/step` (`43.2%`) of exposed TPU idle wait and capping `c=1` TPOT at `9.10 ms`.
- **Follow-up kernel opportunity found in Iter 6 decode traces:** On TPU v5p in 2-core SPMD (`num_cores=1` per XLA device), `_mix_gate` still dispatches its 2-stage Megacore split (`nc=1`, writing `80 MiB/step` `x_norm` to HBM at `c=64`); collapsing Stage 1 + Stage 2 into 1 kernel when `nc == 1` can save an additional `~0.35–0.43 ms/step`, and aligning `ple_state_pool` (`259.6 MB`, `0.606 ms`) + pre-transposing the `134.2 MB` `mRoPE` table (`0.177 ms`) can save `0.783 ms/step` without kernel changes.
- **Note on `fp4_kv_exact.py`:** Confirmed intentional Qwen4-35B-A3B architecture math (K/V FP4 fake-quantization round-trip), preserved intact.

Full SGLang diagnostics reports: [qwen4_v5p_sglang_iter3_report.md](results/v5p-16/tpu-agent-suite/diagnostics/qwen4_v5p_sglang_iter3_report.md), [qwen4_v5p_sglang_iter5_report.md](results/v5p-16/tpu-agent-suite/diagnostics/qwen4_v5p_sglang_iter5_report.md), and [qwen4_v5p_sglang_iter6_report.md](results/v5p-16/tpu-agent-suite/diagnostics/qwen4_v5p_sglang_iter6_report.md).

---

## 5. Custom Pallas Kernel Campaigns & End-to-End Quality Verification

### 5.1 `tpu-pallas` QSA Kernel (`vllm-torchtpu`, Verdict: `win`, `tpu-critical-review: ESTABLISHED`)

Designed, proved, and tuned in a 2-stage Mosaic/Pallas campaign against `tpu-roofline` floors (`patches/tpu_pallas_qsa.patch`), verified with interleaved zero-CSE M-sweep microbenchmarks across independent TPU jobs (`n=3` prefill, `n=2` decode), a float64 NumPy oracle, and 5/5 positive fault-injection controls:

| Microbenchmark Phase Cell | Incumbent Pure-JAX (`qsa.py`) | Shipped Pallas QSA | Speedup | VMEM Spills (LLO) |
|---|---:|---:|---:|---:|
| `prefill` (`T=8192, kv=24576`, correlated) | `219,373.3 µs` | **`13,415.2 µs`** | **`16.35×` (`-93.9%`)** | **`0 B`** |
| `prefill_uniform` (`T=8192, kv=24576`, i.i.d.) | `219,301.7 µs` | **`13,404.0 µs`** | **`16.36×` (`-93.9%`)** | **`0 B`** |
| `decode_first` (`B=16, 1 live, kv=32768`) | `404.4 µs` | **`158.4 µs`** | **`2.55×` (`-60.8%`)** | **`0 B`** |
| `decode_last` (`B=16, 1 live, kv=33024`) | `482.0 µs` | **`155.7 µs`** (zero tile cliff) | **`3.09×` (`-67.7%`)** | **`0 B`** |
| `ragged_decode` (`B=16, 8 live, kv=32768..33024`) | `2,617.8 µs` | **`448.2 µs`** | **`5.84×` (`-82.9%`)** | **`0 B`** |

- **Correctness & Serving Mixed-Batch Extension:** Passed `17/17` numerical accuracy cells (`<= 1` BF16 ULP, `0.0` bit-exact `index_pool`) and `5/5` fault controls in the archived `tpu-pallas` campaign. In live multi-request serving (Iter 6A), mixed chunked-prefill+decode batches (`T=8192`, `num_reqs > 1`) fell through to `_pallas_decode_qsa`; [patches/tpu_pallas_qsa_mixed_batch.patch](patches/tpu_pallas_qsa_mixed_batch.patch) added an empty-tile sentinel (`tile_max_pos = -1`) and a `lax.while_loop` routing every request with `>= 64` sparse tokens (via `jax.ops.segment_sum`) through `_pallas_prefill_fused` while keeping remaining decode tokens in `_pallas_decode_qsa`.
- **Live End-to-End Model Quality (Paired Baseline vs. Both Final Champion Builds, identical `lm_eval` `local-completions` harness):**

| Serving Build | `gsm8k` 5-shot (`n=200`, strict / flex) | `leaderboard_mmlu_pro` 5-shot (`n=200`) | Needle-in-a-Haystack (`32K`–`120K`) | Raw Archive |
|---|---:|---:|---:|---|
| Unpatched `vllm-torchtpu` Iter 1A Baseline (BF16) | `0.905 ± 0.0208` / `0.885 ± 0.0226` | **`0.450 ± 0.0353`** | — | `vllm-torchtpu/iter1a_tp4_bf16_nopc/eval/` |
| **Optimized `vllm-torchtpu` Iter 6C (Pallas QSA + Mixed-Batch + `ple_state`)** | **`0.900 ± 0.0213`** / `0.875 ± 0.0234` (`Δ = −0.005`, `0.17 SE`) | **`0.450 ± 0.0353`** (`Δ = 0.000`; `0`-shot: `0.420 ± 0.0350`) | **`4/4` (`100%`)** (`32K@0.25/0.75`, `64K@0.50`, `120K@0.50`) | `vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/eval/` |
| **Optimized `sglang-torchtpu` Iter 6 (Packed PLE + `ragged_gather_v2` + Pallas HC)** | **`0.900 ± 0.0213`** / `0.880 ± 0.0230` (`Δ = −0.005`, `0.17 SE`) | N/A *(compiled SGLang TPU rejects `echo=True` prompt logprobs)* | N/A (`context_length <= 2048`) | `sglang-torchtpu/iter6_pallas_hc/eval/` |

*(Pre-fix `vllm-torchtpu` Iter 6A also passed `4/4` Needle and scored `0.445 ± 0.0352` on 5-shot `leaderboard_mmlu_pro`, archived in `vllm-torchtpu/iter6a_pallas_qsa_ple/eval/`.)*

Full Pallas report: [results/v5p-16/tpu-agent-suite/pallas/final_report.md](results/v5p-16/tpu-agent-suite/pallas/final_report.md).

### 5.2 `tpu-kernel-development` Hyper-Connections Kernel (`sglang-torchtpu`, 3 Iterations)

Targeted SGLang's `#1` device bottleneck (`40.0%` of 2K extend, `21.7%` of `c=64` decode) by pre-packing load-time `norm_scale: f32[8192]` and merged `w_down_inject: bf16[260, 8192]` (eliminating a second HBM GEMM and all byte-size buffer aliasing) and fusing grouped RMSNorm + low-rank gated mix + injection gate in Pallas (tanh algebraic rewrite, packed MXU, async weight overlap), paired with a custom Megacore Pallas `hc_combine_pallas` eliminating `158` `T(4,128) → T(8,128)` retile copies. *(Register-allocation note from `iter2/profile_summary.md`: unlike the zero-spill vLLM QSA kernel, the shipped `iter2` HC kernel incurs `1,274` VREG spills / `4.977 MiB` at `N=2048` and `228` VREG spills / `912 KiB` at `N=128` due to accumulating across the `H=8192` reduction tile, while still delivering `7.41×` / `3.46×` standalone speedups and `3.69×` / `2.81×` end-to-end XProf HC reductions.)*

| Standalone XProf Config (`iter2/optimized.py`) | Plain-JAX Baseline Active (`µs`) | Pallas Optimized Active (`µs`) | Speedup | Notes |
|---|---:|---:|---:|---|
| `N=2048` (2K extend) | `431.77 µs` | **`58.25 µs`** | **`7.41×`** | `1.30×` of external MXU F2 floor (`44.7 µs`); `1,274` VREG spills (`4.977 MiB`) |
| `N=128` (decode) | — | **`12.55 µs`** | — | `0` `slice_bitcast_fusion` ops remaining; `228` VREG spills (`912 KiB`) |
| `N=64` (decode) | `33.58 µs` | **`9.71 µs`** | **`3.46×`** | `1.54×` of HBM F2 floor (`6.3 µs`) |
| `N=1` (decode) | `17.22 µs` | **`7.82 µs`** | **`2.20×`** | `1.37×` of HBM F2 floor (`5.7 µs`) |

Full kernel-development trace artifacts & profiles: [results/v5p-16/tpu-agent-suite/kernel-dev-sglang-hc/](results/v5p-16/tpu-agent-suite/kernel-dev-sglang-hc/).

### 5.3 Multi-Host Independent Replicates & Measurement Noise Floor

To quantify run-to-run and host-to-host variance beyond single-server sweeps, key headline workloads were replicated independently across separate TPU v5p hosts (`n=3` hosts for `vllm-torchtpu` Iter 6C with `num_requests=8` on `c=1`; `n=4` hosts for `sglang-torchtpu` Iter 6):

| Engine & Workload (`TP=4`, cold) | Replicates (`n`) | Per-Host Output (`tok/s`) | Mean (`tok/s`) | Max–Min Spread | CV | Raw Archive |
|---|---:|---|---:|---:|---:|---|
| `vllm` Iter 6C `32K/256 c=1` (`n=8` reqs/host) | `3` | `65.25`, `65.25`, `65.21` | `65.24` | **`0.06%`** | `0.04%` | `iter6c_pallas_qsa_mixed_ple/replicates/` |
| `vllm` Iter 6C `32K/256 c=8` | `3` | `121.74`, `121.67`, `121.62` | `121.68` | **`0.10%`** | `0.05%` | `iter6c_pallas_qsa_mixed_ple/replicates/` |
| `vllm` Iter 6C `1K/960 c=64` | `3` | `2,835.01`, `2,859.24`, `2,815.29` | `2,836.51` | **`1.55%`** | `0.78%` | `iter6c_pallas_qsa_mixed_ple/replicates/` |
| `sglang` Iter 6 `1K/960 c=128` | `4` | `5,108.87`, `5,064.60`, `5,049.22`, `5,062.10` | `5,071.20` | **`1.18%`** | `0.51%` | `iter6_pallas_hc/{tp4,replicates}/` |
| `sglang` Iter 6 `1K/256 c=64` | `4` | `2,655.66`, `2,634.57`, `2,660.14`, `2,590.06` | `2,635.11` | **`2.66%`** | `1.22%` | `iter6_pallas_hc/{tp4,replicates}/` |

All headline gains (`3.50×–5.58×` on vLLM long-context; `+17.4%–29.1%` on SGLang high-batch) exceed the measured `0.06%–2.66%` replicate spread by more than an order of magnitude, while the `+1.6%` throughput difference between vLLM and SGLang at `1.5K/256 p1280 c=16` falls within run-to-run noise and is reported as a throughput tie.

---

## 6. Operational Caveats & Upstream Issues Logged

1. **Single-host TPU isolation inside multi-host LWS pods:** When running single-host `TP=4` engines on nodes of a 4-host `2x2x4` TPU slice, `TORCH_TPU_TOPOLOGY`, `TORCH_TPU_SLICEBUILDER_ADDRESSES`, `MEGASCALE_*`, and slice-wide `TPU_WORKER_HOSTNAMES` must be unset and overridden to `TPU_HOST_BOUNDS=1,1,1`, `TPU_CHIPS_PER_HOST_BOUNDS=2,2,1`, `TPU_WORKER_HOSTNAMES=localhost`, `TPU_WORKER_ID=0` (implemented in `scripts/launch_vllm_single_host.sh` and `scripts/launch_sglang_single_host.sh`).
2. **SGLang `--chunked-prefill-size` vs. `--tpu-compile-tokens`:** Always pass `--chunked-prefill-size 2048` whenever `--tpu-compile-tokens` caps at `2048` (the default `4096` triggers `ValueError: Requested size > 2048 for TokenBucketer` under high concurrency).
3. **SGLang `SGLANG_TPU_VIT_PRECOMPILE_SIZES=""` & `SGLANG_TPU_VL_TEXT_ONLY_EXTEND`:** Leave `SGLANG_TPU_VL_TEXT_ONLY_EXTEND` unset and set `SGLANG_TPU_VIT_PRECOMPILE_SIZES=""` for text-only serving of Qwen4-35B-A3B.
4. **SGLang `/flush_cache` and `/start_profile` auth & drain:** Require `--admin-api-key <key>`, `Authorization: Bearer <key>`, and a JSON `{}` POST body after in-flight requests drain; prefix every cold benchmark run on Radix-enabled servers with `/flush_cache` + a unique `--seed` and audit `sglang:cache_hit_rate == 0.0` on every cold run. Note that `sglang:cache_hit_rate` is a Prometheus gauge (reflecting the most recent batch rather than a cumulative run-average token ratio).
5. **Preemption resilience on Spot TPU slices:** Both 16-chip TPU v5p Spot slices experienced a Spot preemption mid-campaign and recovered automatically within ~3 minutes via GKE node auto-provisioning; all benchmark JSONs and XProf traces were copied off-pod immediately upon completion.
6. **JSON label metadata note:** Raw JSON files archived under `results/v5p-16/vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/tp4/` retain `"label": "iter6a_pallas_qsa_ple_tp4:..."` from the benchmark CLI argument while originating from the Iter 6C server build with `patches/tpu_pallas_qsa_mixed_batch.patch` applied (verified by `32K c=8` jumping from `25.54` to `121.67 tok/s`).
