# vLLM-TorchTPU vs. SGLang-TorchTPU on TPU v5p (16 Chips)

Side-by-side serving comparison of **`Qwen/Qwen4-35B-A3B`** (`BF16` weights, activations, and KV cache) running on two identical 16-chip Cloud TPU v5p slices (`2x2x4`, `4` hosts × `4` chips × `95.73 GiB` HBM each) using strictly PyTorch/TPU (`torch_tpu`) serving engines.

## Summary of Trade-Offs

| Dimension | `vllm-torchtpu` Optimized (Iter 6C) | `sglang-torchtpu` Optimized (Iter 6) |
|---|---|---|
| **Maximum verified context length** | **`131,072` tokens** (custom Pallas QSA sparse attention + mixed-batch fix; tested at `32K` / `64K` / `128K`) | **`2,048` tokens** (dense QSA fallback; `>=4096` triggers XLA `gather_emitter.cc:5140` compile failure) |
| **Single-stream decode latency (`512/256 c=1`, `TP=4`)** | **`7.58 ms` TPOT (`128.56 tok/s`, `57.4 ms` TTFT)** after `ple_state` `fori_loop` fix | `9.10 ms` TPOT (`108.21 tok/s`, `61.5 ms` TTFT; capped by a `~9 ms` host `TorchDynamo` dispatch wall) |
| **Short-context high-batch (`1K/256 c=64`, `TP=4`)** | `2,184.73 tok/s` (**`1,067.5 ms`** TTFT, `25.11 ms` TPOT) | **`2,655.66 tok/s`** (`1,389.8 ms` TTFT, **`18.73 ms`** TPOT) — **`+21.6%`** tok/s |
| **Decode-heavy peak (`1K/960`, `TP=4`)** | `2,843.19 tok/s` (`710.8/chip`, `c=64`, `max_num_seqs=64`) | **`5,108.87 tok/s` (`1,277.2/chip`, `c=128`, `max_running_requests=128`)** — **`1.80×`** higher peak `TP=4` throughput |
| **16-chip fleet peak (`4 × TP=4`, `1K/960`)** | `11,217.59 tok/s` (`701.1/chip`, `c=256`, `98.6%` scaling) | **`20,388.06 tok/s` (`1,274.3/chip`, `c=512`, `99.8%` scaling)** — **`1.82×`** higher aggregate throughput |
| **16-chip long-context (`4 × TP=4`, `32K/256 c=32`)** | **`486.39 tok/s`** cold (`62.3K in/s`, `99.9%` scaling); **`761.97 tok/s`** with `30.4K` PC (`97.6K in/s`) | Not supported (`context_length <= 2048`) |
| **Matched prefix caching (`1.5K/256`, `1280` pfx, `c=16`, `TP=4`)** | `1,357.93 tok/s` (`284.7 ms` TTFT, **`10.82 ms`** TPOT) | `1,336.77 tok/s` (**`250.3 ms`** TTFT, `11.01 ms` TPOT) — throughput tie within noise (`+1.6%` vs. `1.2%–2.7%` replicate spread); SGLang `-12.1%` TTFT |
| **Multi-host TP scaling** | Supported up to **`TP=8`** (`115.9 tok/s`, `40.4 ms` TTFT, `8.50 ms` TPOT at `512/256 c=1`); `TP=16` blocked by upstream PLE block size limit | Single-host `TP=4` replicated as `4 × TP=4` (`ep_size=4` hits upstream TPU v5p SparseCore assertion `num_row_partitions=16 > 8`) |

![vLLM-TorchTPU vs. SGLang-TorchTPU Matched TP=4 Comparison](../assets/02_vllm_vs_sglang_matched_tp4.png)

## Matched Short-Context Results (`<= 2048` Context, `TP=4`, 4 TPU v5p Chips)

All runs use `BF16` weights/KV cache, `0` failed requests, unique per-point prompt seeds, and explicit cache flushes between cold points on prefix-cache-enabled servers (`vllm` `server_prefix_cache_hit_rate = 0.0` verified on every cold point; on SGLang, `/flush_cache` + unique seeds are audited via `sglang:cache_hit_rate` gauge delta `== 0.0`, noting that the SGLang metric is a Prometheus gauge rather than a cumulative hit counter). Key serving-config differences between engines: `vllm-torchtpu` serves with `max_model_len=131072`, `max_num_seqs=64`, and `max_num_batched_tokens=8192`, whereas `sglang-torchtpu` serves with `context_length=2048`, `max_running_requests=128`, and `chunked_prefill_size=2048`. Multi-host independent replicate noise floor (`n=3` hosts on vLLM Iter 6C, `n=4` hosts on SGLang Iter 6) is `0.06%–1.55%` on vLLM and `1.18%–2.66%` on SGLang.

| Workload (`ISL/OSL`, conc.) | `vllm` Baseline (Iter 1A/1B) | `vllm` Optimized (Iter 6C) | `sglang` Iter 5 (Packed PLE) | `sglang` Optimized (Iter 6: Pallas HC) | Best Engine & Delta |
|---|---:|---:|---:|---:|---|
| `512/256 c=1` | `96.25` (`61.6 ms` / `10.19 ms`) | **`128.56` (`57.4 ms` / `7.58 ms`)** | `105.03` (`81.6 ms` / `9.22 ms`) | `108.21` (`61.5 ms` / `9.10 ms`) | **vLLM Iter 6C** (`+18.8%` tok/s, `-16.7%` TPOT vs. SGLang Iter 6) |
| `1K/256 c=1` | `94.92` (`98.6 ms` / `10.19 ms`) | **`126.26` (`93.1 ms` / `7.59 ms`)** | `104.42` (`122.0 ms` / `9.05 ms`) | `107.44` (**`90.0 ms`** / `8.98 ms`) | **vLLM Iter 6C** (`+17.5%` tok/s, `-15.5%` TPOT vs. SGLang Iter 6) |
| `512/256 c=64` | `2,224.75` (`767.2 ms` / `25.79 ms`) | `2,473.89` (**`791.2 ms`** / `22.88 ms`) | `2,587.49` (`1,109.2 ms` / `20.52 ms`) | **`3,107.86`** (`799.9 ms` / **`17.51 ms`**) | **SGLang Iter 6** (`+25.6%` tok/s, `-23.5%` TPOT vs. vLLM Iter 6C) |
| `1K/256 c=64` | `2,036.49` (`1,093.5 ms` / `27.33 ms`) | `2,184.73` (**`1,067.5 ms`** / `25.11 ms`) | `2,088.22` (`1,945.9 ms` / `23.03 ms`) | **`2,655.66`** (`1,389.8 ms` / **`18.73 ms`**) | **SGLang Iter 6** (`+21.6%` tok/s, `-25.4%` TPOT; vLLM `-23.2%` TTFT) |
| `1K/960 c=64` | `2,552.14` (`1,092.8 ms` / `24.25 ms`) | `2,843.19` (**`1,066.2 ms`** / `21.26 ms`) | `3,257.78` (`1,930.4 ms` / `17.64 ms`) | **`3,782.84`** (`1,389.4 ms` / **`15.48 ms`**) | **SGLang Iter 6** (`+33.0%` tok/s, `-27.2%` TPOT vs. vLLM Iter 6C) |
| `1K/960 c=128` | N/A (`max_num_seqs=64`) | N/A (`max_num_seqs=64`) | `4,350.99` (`3,717.7 ms` / `25.52 ms`) | **`5,108.87` (`2,616.2 ms` / `22.28 ms`)** | **SGLang Iter 6** (`1,277.2 tok/s/chip`, `+79.7%` over vLLM `c=64` peak) |
| `1.5K/256 p1280 hr100 c=16` | `1,098.41` (`444.2 ms` / `12.77 ms`) | `1,357.93` (`284.7 ms` / **`10.82 ms`**) | `1,187.47` (`352.0 ms` / `12.13 ms`) | `1,336.77` (**`250.3 ms`** / `11.01 ms`) | **Tie in tok/s** within noise (`+1.6%` vs. `1.2%–2.7%` spread); **SGLang `-12.1%` TTFT** |

*(Cells format: `output tok/s` (`TTFT p50` / `TPOT p50`). Raw files: `results/v5p-16/vllm-torchtpu/` and `results/v5p-16/sglang-torchtpu/`.)*

## 16-Chip Multi-Replica Fleet Scaling (`4 × TP=4`)

Both 16-chip TPU v5p slices scale nearly linearly when serving four independent `TP=4` replicas behind a lightweight HTTP router (`round_robin` / `least_inflight` for cold workloads, `prefix_hash` for shared-prefix workloads).

![16-Chip Fleet Scaling](../assets/03_fleet_16chip_scaling.png)

| Engine & Iteration | Workload (`ISL/OSL`, conc.) | Aggregate Output (`tok/s`) | Per-Chip (`tok/s/chip`) | Scaling Efficiency vs. `TP=4` | TTFT p50 | TPOT p50 |
|---|---|---:|---:|---:|---:|---:|
| `vllm` Baseline (Iter 1A) | `1K/256 c=256` (cold) | `7,923.11` | `495.19` | `97.3%` | `829.5 ms` | `28.67 ms` |
| `vllm` Baseline (Iter 1A) | `1K/960 c=256` (cold) | `10,140.08` | `633.76` | `99.3%` | `828.7 ms` | `24.06 ms` |
| `vllm` Iter 6C (Pallas QSA + PLE) | `1K/256 c=256` (cold) | `8,527.88` | `532.99` | `97.6%` | **`804.2 ms`** | `26.23 ms` |
| `vllm` Iter 6C (Pallas QSA + PLE) | `1K/960 c=256` (cold) | `11,217.59` | `701.10` | `98.6%` | `967.3 ms` | `21.59 ms` |
| `vllm` Iter 6C (Pallas QSA + PLE) | `1.5K/256 p1280 hr100 g16 c=64` | **`4,721.89`** | **`295.12`** | — | **`177.2 ms`** | **`11.62 ms`** |
| `vllm` Iter 6C (Pallas QSA + PLE) | `32K/256 c=32` (cold) | **`486.39`** (`62.3K in/s`) | `30.40` | **`99.9%`** | `6,300 ms` | `42.47 ms` |
| `vllm` Iter 6C (Pallas QSA + PLE) | `32K/256 p30.4K hr100 g16 c=32` | **`761.97`** (`97.6K in/s`) | `47.62` | `56.7%` *(vs. `4×TP=4` PC)* | `2,075 ms` | `21.20 ms` |
| `sglang` Iter 2A (compiled) | `1K/960 c=256` (cold) | `12,554.84` | `784.68` | `96.0%` | `2,059.8 ms` | `17.52 ms` |
| `sglang` Iter 3 (`rpa_batched`) | `1K/960 c=512` (cold) | `15,795.62` | `987.23` | `98.1%` | `5,156.4 ms` | `26.51 ms` |
| `sglang` Iter 5 (packed PLE) | `1K/960 c=512` (cold) | `17,275.51` | `1,079.72` | `99.3%` | `3,720.8 ms` | `25.61 ms` |
| `sglang` Iter 6 (Pallas HC) | `1K/256 c=256` (cold) | `10,342.48` | `646.40` | `97.4%` | `967.0 ms` | `20.20 ms` |
| `sglang` Iter 6 (Pallas HC) | `1K/256 c=512` (cold) | `12,515.01` | `782.19` | `97.8%` | `2,706.7 ms` | `29.74 ms` |
| `sglang` Iter 6 (Pallas HC) | `512/256 c=512` (cold) | `15,962.57` | `997.66` | `100.9%` | `1,376.2 ms` | `26.23 ms` |
| `sglang` Iter 6 (Pallas HC) | `1K/960 c=256` (cold) | `14,494.36` | `905.90` | `95.8%` | `713.1 ms` | `15.94 ms` |
| **`sglang` Iter 6 (Pallas HC)** | **`1K/960 c=512` (cold)** | **`20,388.06`** | **`1,274.25`** | **`99.8%`** | `2,636.3 ms` | `22.07 ms` |
| `sglang` Iter 6 (Pallas HC) | `1.5K/256 p1280 hr100 g16 c=64` | `4,306.03` | `269.13` | — | `187.9 ms` | `12.56 ms` |

## Why Each Engine Wins Where It Does (XProf Evidence)

1. **Why SGLang Iter 6 leads high-batch short-context throughput (`20,388.1 tok/s` at `c=512`, `5,108.9 tok/s` on `TP=4`):**
   - **Fused Pallas Hyper-Connections:** XProf verifies our `tpu-kernel-development` fused Pallas kernel (`_mix_gate` + `_combine`) fired across all 80 transformer boundaries, cutting 2K extend step time **`1.41×`** (`105.25 → 74.50 ms`, `-29.2%`, matching live `-29.6%` TTFT), slashing extend Hyper-Connections **`3.69×`** (`42.05 → 11.38 ms`, eliminating 158 of 163 `T(4,128) → T(8,128)` retile copies), and cutting `c=64` decode Hyper-Connections **`2.81×`** (`3.09 → 1.10 ms/step`, `99.5%` steady TPU duty cycle, `47.0%` of current-config TPU v5p SoL).
   - **High concurrency (`bs=128`) & custom two-shot TP=4 all-reduce:** `gmm_v2` MoE amortizes expert weight reads across 128 active sequences, while `twoshot_all_reduce_tp4` completes 80 decode collectives in `0.81 ms/step` (`10.2 µs/call` at `c=64`).
2. **Why vLLM Iter 6C leads single-stream latency (`7.58 ms` TPOT) and all long-context workloads (`32K`–`128K`):**
   - **No host `TorchDynamo` wall at `c=1`:** Once `ple_state` `fori_loop` removed the `2.87 ms` full-pool copy, `vllm-torchtpu` realized `7.58 ms` short-context TPOT (`128.6 tok/s`) and `8.66 ms` `32K` TPOT. In contrast, SGLang Iter 6 cuts `c=1` TPU active compute to `5.37 ms/step`, but an invariant `~9.2 ms` unprofiled (`~10.4 ms` traced) host Python `TorchDynamo` dispatch loop exposes `4.2 ms/step` of TPU idle time (`43.2%`) and caps `c=1` TPOT at `9.10 ms`.
   - **Native Pallas QSA sparse attention up to `131,072` tokens:** `vllm-torchtpu` Iter 6C runs our zero-spill Pallas QSA kernel (`16.35×` faster prefill microbenchmark, `6.48×` faster measured 32K Chunk-2 prefill in XProf, `0` SparseCore offloads inside `kernels/qsa.py`), delivering `1.72 s` cold `32K` TTFT and `12.77 s` cold `128K` TTFT.
