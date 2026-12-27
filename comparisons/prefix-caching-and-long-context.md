# Prefix Caching & Long-Context Scaling (`32K`–`128K`)

Detailed evaluation of long-context (`>= 32K`) serving and prefix caching (`vllm-torchtpu` Automatic Prefix Caching and `sglang-torchtpu` RadixAttention) for **`Qwen/Qwen4-35B-A3B`** (`BF16`) on Cloud TPU v5p (`TP=4` and `4 × TP=4`).

![vLLM Long-Context Optimization Impact](../assets/01_vllm_long_context_scaling.png)

## 1. Long-Context Cold Scaling (`32K` / `64K` / `128K`, `vllm-torchtpu`, `TP=4`)

Progression from the unpatched BF16 baseline (Iter 1A) through pure-JAX QSA + `ple_state` (Iter 5B), Pallas QSA single-request kernel (Iter 6A), and Pallas QSA with mixed-batch chunked-prefill routing (Iter 6C). Iter 6A delivered `5.9×` lower single-request `32K` TTFT (`10,202 → 1,721 ms`) but regressed multi-request `32K c=8` (`25.54 tok/s`) because mixed chunked-prefill+decode batches fell through to `_pallas_decode_qsa`; Iter 6C's mixed-batch fix ([patches/tpu_pallas_qsa_mixed_batch.patch](../patches/tpu_pallas_qsa_mixed_batch.patch)) resolved the regression completely (`4.76×` recovery on `32K c=8` and `4.57×` on `64K c=4`).

| Workload (`ISL/OSL`, conc.) | Baseline (Iter 1A) | Code-Arm + PLE (Iter 5B) | Pallas QSA Pre-Fix (Iter 6A) | **Pallas QSA + Mixed-Batch (Iter 6C)** | Speedup (Iter 6C vs. Baseline) |
|---|---:|---:|---:|---:|---|
| `32K/256 c=1` (cold) | `18.42 tok/s` (`10,202 ms` / `14.49 ms`) | `35.63` (`4,506 ms` / `10.51 ms`) | `65.14` (`1,721 ms` / `8.67 ms`) | **`65.22` (`1,716 ms` / `8.66 ms`)** | **`3.54×` tok/s**, **`5.95×` lower TTFT**, **`-40.2%` TPOT** |
| `32K/256 c=8` (cold) | `21.82 tok/s` (`23,443 ms` / `276.4 ms`) | `44.48` (`11,958 ms` / `133.7 ms`) | `25.54` (`37,681 ms` / `182.7 ms`) | **`121.67` (`6,319 ms` / `40.92 ms`)** | **`5.58×` tok/s**, **`3.71×` lower TTFT**, **`6.75×` lower TPOT** |
| `64K/256 c=1` (cold) | `9.57 tok/s` (`22,637 ms` / `16.17 ms`) | `18.76` (`10,629 ms` / `11.82 ms`) | `37.13` (`4,525 ms` / `9.29 ms`) | **`37.16` (`4,522 ms` / `9.28 ms`)** | **`3.88×` tok/s**, **`5.01×` lower TTFT**, **`-42.6%` TPOT** |
| `64K/256 c=4` (cold) | `10.03 tok/s` (`48,771 ms` / `208.6 ms`) | `19.67` (`26,421 ms` / `102.2 ms`) | `10.71` (`49,650 ms` / `179.9 ms`) | **`48.99` (`11,425 ms` / `36.87 ms`)** | **`4.88×` tok/s**, **`4.27×` lower TTFT**, **`5.66×` lower TPOT** |
| `128K/256 c=1` (cold) | `4.74 tok/s` (`49,180 ms` / `18.81 ms`) | `8.63` (`26,152 ms` / `13.82 ms`) | `16.59` (`12,766 ms` / `10.46 ms`) | **`16.59` (`12,765 ms` / `10.45 ms`)** | **`3.50×` tok/s**, **`3.85×` lower TTFT**, **`-44.4%` TPOT** |

*(Cells format: `output tok/s` (`TTFT p50` / `TPOT p50`). Unpatched multi-host `TP=8` Iter 4 measured `12.78 ms` TPOT at `32K/256 c=1`; single-host `TP=4` Iter 6C achieves `8.66 ms` using half the chips.)*

## 2. Long-Context Prefix Caching Sweep (`32K` & `64K`, `vllm-torchtpu`, `TP=4`)

Combining Automatic Prefix Caching (APC) with Iter 6C yields **`2.76×` higher throughput than Iter 6C cold** and **`15.4×` higher throughput than Iter 1A cold** at `32K` context (`c=8`, `30.4K` prefix).

![Prefix Caching Sweeps](../assets/04_prefix_caching_sweeps.png)

### Varying Hit Rate (`0%` / `50%` / `80%` / `100%`) and Prefix Length (`16K` / `25.6K` / `30.4K`) on `32K/256 c=8`

| Scenario (`32K/256 c=8`, `TP=4`) | Iter 1B Baseline + APC (`tok/s` \| `TTFT` \| `TPOT`) | Iter 5B Code-Arm + APC (`tok/s` \| `TTFT` \| `TPOT`) | **Iter 6C Pallas QSA + APC (`tok/s` \| `TTFT` \| `TPOT`)** | Server Token Hit Rate | Speedup (6C vs. Iter 1A Cold `21.82`) |
|---|---|---|---|---:|---:|
| Cold (`0%` prefix, `0%` hit) | `21.28` \| `23,636 ms` \| `284.8 ms` | `44.48` \| `11,958 ms` \| `133.7 ms` | **`121.67` \| `6,319 ms` \| `40.92 ms`** | `0.0%` | `5.58×` |
| `16K` prefix (`50%` len), `100%` hit | `33.83` \| `23,548 ms` \| `136.4 ms` | `65.68` \| `12,377 ms` \| `70.29 ms` | **`175.24` \| `5,173 ms` \| `25.39 ms`** | `46.7%` | `8.03×` |
| `25.6K` prefix (`80%` len), `50%` hit | `28.85` \| `18,555 ms` \| `160.7 ms` | `61.18` \| `15,467 ms` \| `72.34 ms` | **`163.28` \| `2,961 ms` \| `30.52 ms`** | `30.3%` *(1B)* / `34.9%` *(5B, 6C)* | `7.48×` |
| `25.6K` prefix (`80%` len), `80%` hit | `40.36` \| `14,343 ms` \| `102.0 ms` | `76.96` \| `9,469 ms` \| `63.28 ms` | **`204.02` \| `3,999 ms` \| `21.22 ms`** | `54.8%` | `9.35×` |
| `25.6K` prefix (`80%` len), `100%` hit | `53.49` \| `12,381 ms` \| `79.75 ms` | `96.58` \| `6,073 ms` \| `47.56 ms` | **`247.87` \| `3,637 ms` \| `18.07 ms`** | `69.7%` | `11.36×` |
| **`30.4K` prefix (`95%` len), `100%` hit** | `78.50` \| `8,876 ms` \| `46.83 ms` | `133.88` \| `4,262 ms` \| `34.63 ms` | **`336.26` \| `1,640 ms` \| `14.53 ms`** | **`82.8%`** | **`15.41×`** (`4.28×` vs. Iter 1B PC) |

### `64K/256 c=4` Long-Context Prefix Caching (`TP=4`)

| Scenario (`64K/256 c=4`, `TP=4`) | Output (`tok/s`) | TTFT p50 | TPOT p50 | Server Token Hit Rate | Speedup vs. Iter 1A Cold (`10.03`) / Iter 1B PC (`20.54`) |
|---|---:|---:|---:|---:|---|
| Iter 1A Cold (`0%` prefix) | `10.03` | `48,771 ms` | `208.60 ms` | `0.0%` | `1.00×` (cold baseline) |
| Iter 1B `51.2K` prefix (`80%` len), `100%` hit | `20.54` | `19,804 ms` | `70.67 ms` | `59.8%` | `2.05×` vs. cold (`1.00×` PC baseline) |
| Iter 5B Cold (`0%` prefix) | `19.67` | `26,421 ms` | `102.17 ms` | `0.0%` | `1.96×` vs. cold |
| Iter 5B `51.2K` prefix (`80%` len), `100%` hit | `38.40` | `10,977 ms` | `38.69 ms` | `59.8%` | `3.83×` vs. cold (`1.87×` vs. 1B PC) |
| Iter 6C Cold (`0%` prefix) | `48.99` | `11,425 ms` | `36.87 ms` | `0.0%` | `4.88×` vs. cold |
| **Iter 6C `51.2K` prefix (`80%` len), `100%` hit** | **`89.22`** | **`5,025 ms`** | **`17.98 ms`** | **`59.8%`** | **`8.90×` vs. cold / `4.34×` vs. 1B PC** (`3.94×` lower TTFT vs. 1B PC) |

## 3. Matched Short-Context Prefix Caching (`1.5K/256 c=16`, `TP=4`): vLLM APC vs. SGLang RadixAttention

| Scenario (`1.5K/256 c=16`, `TP=4`) | `vllm` Baseline (Iter 1B) | `vllm` Optimized (Iter 6C) | `sglang` Iter 5 (Radix) | `sglang` Optimized (Iter 6) |
|---|---:|---:|---:|---:|
| Cold (`0%` prefix, `0%` hit) | `968.79` (`557.4 ms` / `14.25 ms`) | **`1,172.15` (`539.9 ms` / `11.39 ms`)** | `923.23` (`816.2 ms` / `14.19 ms`) | `1,050.22` (`579.6 ms` / `13.01 ms`) |
| `768` prefix (`50%` len), `100%` hit | `1,039.79` (`405.7 ms` / `13.65 ms`) | `1,218.30` (`395.9 ms` / `11.28 ms`) | — | **`1,273.38`** (`396.3 ms` / **`11.17 ms`**) |
| `1280` prefix (`83.3%` len), `50%` hit | `1,036.66` (`617.6 ms` / `13.13 ms`) | **`1,242.87` (`349.0 ms` / `11.50 ms`)** | `1,050.16` (`555.5 ms` / `13.25 ms`) | `1,147.93` (`400.4 ms` / `12.22 ms`) |
| `1280` prefix (`83.3%` len), `80%` hit | `1,077.14` (`372.3 ms` / `13.50 ms`) | `1,280.87` (`430.3 ms` / **`10.90 ms`**) | — | **`1,281.41`** (**`359.6 ms`** / `11.20 ms`) |
| **`1280` prefix (`83.3%` len), `100%` hit** | `1,098.41` (`444.2 ms` / `12.77 ms`) | `1,357.93` (`284.7 ms` / **`10.82 ms`**) | `1,187.47` (`352.0 ms` / `12.13 ms`) | `1,336.77` (**`250.3 ms`** / `11.01 ms`) |

**Key takeaway:** After SGLang Iter 6 fused Hyper-Connections into Pallas, SGLang RadixAttention (`1,336.77 tok/s`, `250.3 ms` TTFT) and vLLM APC (`1,357.93 tok/s`, `284.7 ms` TTFT) are a **tie in throughput within run-to-run noise** (`+1.6%` vs. `1.2%–2.7%` replicate spread) at `1.5K/256 c=16`, with SGLang achieving `-12.1%` lower TTFT.

## 4. Prefix-Consistent Multi-Replica Routing (`4 × TP=4`, 16 TPU v5p Chips)

Using `scripts/prefix_router.py --mode prefix_hash` routes identical shared prefixes to the same `TP=4` replica while distributing distinct prefix groups across all 4 replicas:

| Engine & Iteration | Workload (`ISL/OSL`, conc., groups) | Output (`tok/s`) | Input (`tok/s`) | TTFT p50 | TPOT p50 | Cache Hit Rate |
|---|---|---:|---:|---:|---:|---:|
| `vllm` Iter 6C (cold ref) | `32K/256 c=32` (cold, `round_robin`) | `486.39` | `62,268` | `6,300 ms` | `42.47 ms` | `0.0%` |
| `vllm` Iter 6C (`prefix_hash`) | `32K/256 c=32`, `25.6K` pfx, `50%` hit, `g=16` | `481.19` | `61,604` | `3,849 ms` | `33.12 ms` | `18.7%` |
| `vllm` Iter 6C (`prefix_hash`) | `32K/256 c=32`, `25.6K` pfx, `80%` hit, `g=16` | `562.46` | `72,009` | `3,609 ms` | `27.56 ms` | `41.1%` |
| `vllm` Iter 6C (`prefix_hash`) | `32K/256 c=32`, `25.6K` pfx, `100%` hit, `g=16` | `544.92` | `69,764` | `3,577 ms` | `29.42 ms` | `51.0%` |
| **`vllm` Iter 6C (`prefix_hash`)** | **`32K/256 c=32`, `30.4K` pfx, `100%` hit, `g=16`** | **`761.97`** | **`97,552`** | **`2,075 ms`** | **`21.20 ms`** | `66.5%` |
| `vllm` Iter 6C (`prefix_hash`) | `32K/256 c=32`, `30.4K` pfx, `100%` hit, `g=4` | `692.60` | `88,671` | `2,207 ms` | `30.96 ms` | `87.2%` |
| `vllm` Iter 6C (`prefix_hash`) | `64K/256 c=16`, `51.2K` pfx, `100%` hit, `g=16` | **`235.77`** | **`60,364`** | **`5,765 ms`** | **`27.94 ms`** | `39.8%` |
| `vllm` Iter 6C (`prefix_hash`) | `1.5K/256 c=64`, `1280` pfx, `100%` hit, `g=16` | **`4,721.89`** | `28,460` | **`177.2 ms`** | **`11.62 ms`** | `70.5%` |
| `sglang` Iter 6 (`prefix_hash`) | `1.5K/256 c=64`, `1280` pfx, `100%` hit, `g=16` | `4,306.03` | `25,955` | `187.9 ms` | `12.56 ms` | `62.2%` *(gauge)* |

**Hash-collision load-balancing & multi-replica scaling trade-off:** On `32K/256 c=32` (`30.4K` prefix), `g=16` prefix groups (`761.97 tok/s`, `21.20 ms` TPOT, `66.5%` hit) outperforms `g=4` groups (`692.60 tok/s`, `30.96 ms` TPOT, `87.2%` hit) by `+10.0%` throughput and `-31.5%` TPOT because `hash(prefix) % 4` with only 4 keys suffers hash collisions that concentrate multiple groups onto a single replica while leaving another underutilized. Relative to `4×` single-replica `TP=4` PC throughput (`4 × 336.26 = 1,345.04 tok/s`), 16-chip `prefix_hash` scales at **`56.7%`** (`g=16`) and **`51.5%`** (`g=4`) due to cold-miss dilution across 16 groups and replica load skew, compared to `99.9%` linear scaling on cold `32K/256 c=32`.
