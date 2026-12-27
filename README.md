# Qwen4-35B-A3B on Cloud TPU (PyTorch/TPU)

End-to-end **PyTorch/TPU (`torch_tpu`)** serving benchmarks, XProf diagnostics, and custom Pallas kernel optimizations for **`Qwen/Qwen4-35B-A3B`** (`BF16`) using **`vllm-torchtpu`** and **`sglang-torchtpu`**.

- **`vllm-torchtpu` (up to `128K` context, TPU v5p `TP=4` & `4 × TP=4`):** Combining our custom Pallas Query-Sparse Attention (QSA) kernel, mixed-batch chunked-prefill routing fix, and Layer-2 `ple_state` `fori_loop` patch improves `32K/256 c=1` cold throughput **`3.54×`** (`18.42 → 65.22 tok/s`), cuts `32K` cold TTFT **`5.95×`** (`10,202 → 1,716 ms`), cuts `32K` decode TPOT **`-40.2%`** (`14.49 → 8.66 ms`), and improves `32K/256 c=8` cold throughput **`5.58×`** (`21.82 → 121.67 tok/s`; **`336.26 tok/s`** with `30.4K` prefix caching, **`4.28×`** vs. PC baseline and **`15.4×`** vs. cold baseline). On 16 chips (`4 × TP=4`), `32K/256 c=32` reaches **`486.39 tok/s`** cold (`99.9%` linear scaling; **`761.97 tok/s`** with `30.4K` prefix caching, `56.7%` of `4×TP=4` PC) and `1K/960 c=256` reaches **`11,217.59 tok/s`** (`+10.6%` tok/s vs. baseline, trading `+16.7%` TTFT). End-to-end quality on the final Iter 6C build passes **`4/4` (`100%`)** Needle-in-a-Haystack passkey retrieval up to `120K` tokens and matches the unpatched BF16 Iter 1A baseline identically on 5-shot `leaderboard_mmlu_pro` (`n=200`: **`0.450 ± 0.035`** vs. **`0.450 ± 0.035`**) and within `0.17 SE` on 5-shot `gsm8k` (`n=200`: **`0.900 ± 0.021`** vs. **`0.905 ± 0.021`**).
- **`sglang-torchtpu` (`<= 2K` context, TPU v5p `TP=4` & `4 × TP=4`):** Stacking `pallas_tpu_rpa_v3` + `pallas_tpu_fused_decode` (`bs=128`), a packed `O(T*C)` Layer-2 PLE causal dilated conv, a `ragged_gather_v2` small-batch bypass, and a custom Pallas Hyper-Connections kernel (`hc_gated_residual` + Megacore `hc_combine_pallas`) raises `TP=4` peak throughput (`1K/960 c=128`) to **`5,108.87 tok/s`** (`1,277.22 tok/s/chip`, **`+26.9%`** vs. Iter 3 and **`+17.4%`** vs. Iter 5) while cutting `c=128` TTFT by **`-48.8%`** (`5,107 → 2,616 ms`). On 16 chips (`4 × TP=4`), `1K/960 c=512` reaches **`20,388.06 tok/s`** (`1,274.25 tok/s/chip`, **`99.8%` linear scaling**, **`+29.1%`** vs. Iter 3 and **`+18.0%`** vs. Iter 5). End-to-end quality on the final Iter 6 build matches vLLM Iter 6C identically and unpatched BF16 baseline within `0.17 SE` on 5-shot `gsm8k` (`n=200`: **`0.900 ± 0.021`** vs. **`0.905 ± 0.021`** strict-match).

---

## Model, Framework & Hardware

| Component | Details |
|---|---|
| **Model & License** | `Qwen/Qwen4-35B-A3B` — **Apache-2.0** (permissive commercial use, modification, and redistribution; no territorial, revenue, or user-count restrictions) |
| **Architecture & Precision** | 35B total / ~3B active MoE (`40` layers: `30` Gated DeltaNet linear-attention + `10` Query-Sparse Attention selecting top-512 4-token blocks = `2,048` keys/query; `256` routed experts top-8 + `1` shared expert; `4`-stream Hyper-Connections; Layer-2 Per-Layer Embedding); **BF16** weights, activations, and KV cache |
| **Engines (PyTorch/TPU only)** | `vllm-torchtpu` (`nightly-20261217-3931756-v0.34.0@sha256:49919dc6469a29679c2892e4f9d0a2909e2c75de5db0ff801964e94e5ea57436`) and `sglang-torchtpu` (`nightly-dev-tpu-20261225-b502d91@sha256:c43f076ca11f8b89389c02a5a760a3b14253a525fede0c3d86d70747bf18fecd`) |
| **Measured Hardware Topology** | Cloud TPU **v5p** (`2x2x4`, `16` chips across `4` hosts × `4` chips/host, `95.73 GiB` HBM/chip = `1,532 GiB`/slice, `2,764.8 GB/s` HBM bandwidth/chip); benchmarked in `TP=4`, `TP=8`, and `4 × TP=4` |

---

## Main Results (TPU v5p, 16-Chip Slice)

### 1. `vllm-torchtpu` — Short & Long Context (`512` through `128K`, `TP=4` & `4 × TP=4`)

All comparisons are measured in BF16 against the initial `vllm-torchtpu` baseline (Iter 1A cold / Iter 1B prefix caching, `0` failed requests; raw JSONs in [results/v5p-16/vllm-torchtpu/](results/v5p-16/vllm-torchtpu/)). Independent-host replicate noise floor (`n=3` hosts on Iter 6C): `0.06%` spread on `32K/256 c=1` (`n=8`), `0.10%` on `32K/256 c=8`, and `1.55%` on `1K/960 c=64`. Note that `output tok/s` is algebraically coupled to `TTFT` and `TPOT` (`~concurrency × OSL / (TTFT + (OSL − 1) × TPOT)`).

| Topology & Workload (`ISL/OSL`, conc.) | Baseline (Iter 1A/1B) | Optimized (Iter 6C: Pallas QSA + Mixed-Batch + `ple_state`) | Improvement vs. Baseline |
|---|---:|---:|---|
| `TP=4` `512/256 c=1` (cold) | `96.25 tok/s` \| `61.6 ms` \| `10.19 ms` | **`128.56 tok/s`** \| `57.4 ms` \| **`7.58 ms`** | **`+33.6%` tok/s**, **`-25.6%` TPOT** |
| `TP=4` `1K/960 c=64` (cold) | `2,552.14 tok/s` \| `1,092.8 ms` \| `24.25 ms` | **`2,843.19 tok/s`** (`710.8/ch`) \| `1,066.2 ms` \| **`21.26 ms`** | **`+11.4%` tok/s** (`-1.0%` vs. Iter 5B; short-context trade-offs in Appendix) |
| `TP=4` `32K/256 c=1` (cold) | `18.42 tok/s` \| `10,202 ms` \| `14.49 ms` | **`65.22 tok/s`** \| **`1,716 ms`** \| **`8.66 ms`** | **`3.54×` tok/s**, **`5.95×` lower TTFT**, **`-40.2%` TPOT** |
| `TP=4` `32K/256 c=8` (cold) | `21.82 tok/s` \| `23,443 ms` \| `276.4 ms` | **`121.67 tok/s`** \| **`6,319 ms`** \| **`40.92 ms`** | **`5.58×` tok/s**, **`3.71×` lower TTFT**, **`6.75×` lower TPOT** |
| `TP=4` `32K/256 c=8` (`30.4K` pfx, `95%` len, `82.8%` hit) | `78.50 tok/s` \| `8,876 ms` \| `46.83 ms` | **`336.26 tok/s`** \| **`1,640 ms`** \| **`14.53 ms`** | **`4.28×` vs. PC baseline** (**`15.4×`** vs. cold baseline) |
| `TP=4` `64K/256 c=1` (cold) | `9.57 tok/s` \| `22,637 ms` \| `16.17 ms` | **`37.16 tok/s`** \| **`4,522 ms`** \| **`9.28 ms`** | **`3.88×` tok/s**, **`5.01×` lower TTFT**, **`-42.6%` TPOT** |
| `TP=4` `64K/256 c=4` (`51.2K` pfx, `80%` len, `59.8%` hit) | `20.54 tok/s` (1B PC) \| `19,804 ms` \| `70.67 ms` | **`89.22 tok/s`** \| **`5,025 ms`** \| **`17.98 ms`** | **`4.34×` vs. PC baseline**, **`3.94×` lower TTFT** (`8.90×` vs. `10.03` cold) |
| `TP=4` `128K/256 c=1` (cold) | `4.74 tok/s` \| `49,180 ms` \| `18.81 ms` | **`16.59 tok/s`** \| **`12,765 ms`** \| **`10.45 ms`** | **`3.50×` tok/s**, **`3.85×` lower TTFT**, **`-44.4%` TPOT** |
| `4 × TP=4` `32K/256 c=32` (cold, 16 chips) | `87.21 tok/s` \| `23,463 ms` \| `276.5 ms` | **`486.39 tok/s`** (`62.3K in/s`) \| **`6,300 ms`** \| **`42.47 ms`** | **`5.58×` tok/s** (`99.9%` linear scaling) |
| `4 × TP=4` `32K/256 c=32` (`30.4K` pfx `g=16`, 16 chips) | `87.21 tok/s` (cold) \| `23,463 ms` \| `276.5 ms` | **`761.97 tok/s`** (`97.6K in/s`) \| **`2,075 ms`** \| **`21.20 ms`** | **`8.74×` vs. cold baseline** (`56.7%` scaling vs. `4×TP=4` PC) |
| `4 × TP=4` `1K/960 c=256` (cold, 16 chips) | `10,140.08 tok/s` \| `828.7 ms` \| `24.06 ms` | **`11,217.59 tok/s`** (`701.1/ch`) \| `967.3 ms` \| **`21.59 ms`** | **`+10.6%` tok/s** (`98.6%` scaling; TTFT `+16.7%`) |

*(Cell format: `output tok/s` \| `TTFT p50` \| `TPOT p50`.)*

![vLLM Long-Context Scaling](assets/01_vllm_long_context_scaling.png)

### 2. `vllm-torchtpu` vs. `sglang-torchtpu` (`<= 2048` Context, `TP=4` and 16-Chip `4 × TP=4`)

SGLang-TorchTPU's current Qwen4-35B-A3B port caps context at `2,048` tokens (dense QSA fallback), while supporting `max_running_requests=128` per `TP=4` replica (vLLM serves `max_model_len=131072`, `max_num_seqs=64`). Every cold SGLang run flushes the Radix cache via `/flush_cache` with unique prompt seeds and audits `sglang:cache_hit_rate` gauge delta `== 0.0` (raw JSONs in [results/v5p-16/sglang-torchtpu/](results/v5p-16/sglang-torchtpu/)). Independent-host replicate spread on SGLang Iter 6 (`n=4` hosts): `1.18%` (`1K/960 c=128`) and `2.66%` (`1K/256 c=64`).

| Topology & Workload | `vllm-torchtpu` Optimized (Iter 6C) | `sglang-torchtpu` Optimized (Iter 6) | Comparison |
|---|---:|---:|---|
| `TP=4` `512/256 c=1` (cold) | **`128.56 tok/s`** (`57.4 ms` / **`7.58 ms`**) | `108.21 tok/s` (`61.5 ms` / `9.10 ms`) | **vLLM `+18.8%`**, `-16.7%` TPOT |
| `TP=4` `512/256 c=64` (cold) | `2,473.89 tok/s` (`791.2 ms` / `22.88 ms`) | **`3,107.86 tok/s`** (`799.9 ms` / **`17.51 ms`**) | **SGLang `+25.6%`**, `-23.5%` TPOT |
| `TP=4` `1K/256 c=64` (cold) | `2,184.73 tok/s` (**`1,067.5 ms`** / `25.11 ms`) | **`2,655.66 tok/s`** (`1,389.8 ms` / **`18.73 ms`**) | **SGLang `+21.6%`**, `-25.4%` TPOT; vLLM `-23.2%` TTFT |
| `TP=4` `1K/960 c=64` (cold) | `2,843.19 tok/s` (`710.8/ch`) | **`3,782.84 tok/s` (`945.7/ch`)** | **SGLang `+33.0%`** |
| `TP=4` `1K/960 c=128` (cold) | N/A (`max_num_seqs=64`) | **`5,108.87 tok/s` (`1,277.2/ch`)** | **SGLang `+79.7%`** vs. vLLM `c=64` peak |
| `TP=4` `1.5K/256` `1280` PC `c=16` | `1,357.93 tok/s` (`284.7 ms` / **`10.82 ms`**) | `1,336.77 tok/s` (**`250.3 ms`** / `11.01 ms`) | **Tie in tok/s** within noise (`+1.6%`); **SGLang `-12.1%`** TTFT |
| `4 × TP=4` `1K/256 c=256` (16 chips) | `8,527.88 tok/s` (**`804.2 ms`** / `26.23 ms`) | **`10,342.48 tok/s`** (`967.0 ms` / **`20.20 ms`**) | **SGLang `+21.3%`** |
| `4 × TP=4` `1K/960` Peak (16 chips) | `11,217.59 tok/s` (`701.1/ch`, `c=256`) | **`20,388.06 tok/s` (`1,274.3/ch`, `c=512`)** | **SGLang `+81.8%`** (`99.8%` linear scaling) |

![vLLM vs SGLang Matched TP=4 Comparison](assets/02_vllm_vs_sglang_matched_tp4.png)

![16-Chip Fleet Scaling](assets/03_fleet_16chip_scaling.png)

---

## How to Reproduce

### 1. Apply Patches & Launch `vllm-torchtpu` (Iter 6C, `TP=4` on 4 TPU v5p Chips)

```bash
cd /workspace/vllm-torchtpu/src
patch -p1 < patches/tpu_pallas_qsa.patch
patch -p1 < patches/tpu_pallas_qsa_mixed_batch.patch
patch -p1 < patches/ple_state_dynamic_slice.patch

# Launch single-host TP=4 server (isolates single-host TPU topology inside a 2x2x4 LWS pod)
PREFIX_CACHING=1 MAX_MODEL_LEN=131072 MAX_NUM_SEQS=64 \
  ./scripts/launch_vllm_single_host.sh
```

### 2. Apply Patches & Launch `sglang-torchtpu` (Iter 6, `TP=4` on 4 TPU v5p Chips)

```bash
cd /sgl-workspace/sglang
patch -p1 < patches/sglang_iter5_ragged_gather_and_packed_ple.patch
patch -p1 < patches/sglang_iter6_pallas_hc.patch
cp patches/sglang_iter6_hc_kernel.py /sgl-workspace/sglang/sglang_tpu/kernels/hc_gated_residual.py
cp patches/sglang_iter6_hc_op.py /sgl-workspace/sglang/sglang_tpu/hc_gated_residual.py

MAX_MODEL_LEN=2048 MAX_RUNNING_REQS=128 MEM_FRACTION_STATIC=0.65 PREFIX_CACHING=1 \
  EXTRA_ARGS="--chunked-prefill-size 2048 --enable-torch-compile --tpu-compile-tokens 512 1024 2048 --tpu-compile-bs 1 2 4 8 16 32 64 128 --attention-backend pallas_tpu_rpa_v3 --moe-runner-backend pallas_tpu_fused_decode --admin-api-key sglang-bench-admin" \
  ./scripts/launch_sglang_single_host.sh
```

### 3. Run Benchmarks & Regenerate Charts

```bash
# Single-host TP=4 suite (short_compare, short_prefix, core, or prefix)
python3 scripts/run_suite.py \
  --suite core --base-url http://127.0.0.1:8000 \
  --engine vllm-torchtpu --label iter6c_tp4 \
  --model Qwen/Qwen4-35B-A3B --tokenizer /models/models/Qwen/Qwen4-35B-A3B \
  --num-chips 4 --out-dir results/v5p-16/vllm-torchtpu/iter6c_pallas_qsa_mixed_ple/tp4

# Regenerate all PNG charts directly from raw results JSONs
uv run --with matplotlib --with numpy python3 scripts/generate_charts.py
```

---

## Detailed Comparisons, Optimization Appendix & Raw Artifacts

- **Side-by-side engine analysis (`<=2K`, `TP=4` & 16-chip fleet):** [comparisons/v5p-16-vllm-vs-sglang.md](comparisons/v5p-16-vllm-vs-sglang.md)
- **Long-context (`32K`–`128K`) & prefix-caching sweeps:** [comparisons/prefix-caching-and-long-context.md](comparisons/prefix-caching-and-long-context.md)
- **Complete iteration log (what worked, what didn't, XProf breakdowns, custom Pallas kernel campaigns, accuracy evals, upstream issues):** [APPENDIX.md](APPENDIX.md)
- **Raw benchmark JSONs & `tpu-agent-suite` artifacts:** [results/v5p-16/](results/v5p-16/)
- **Patches:** [patches/](patches/) | **Sanitized GKE manifests:** [manifests/](manifests/)
