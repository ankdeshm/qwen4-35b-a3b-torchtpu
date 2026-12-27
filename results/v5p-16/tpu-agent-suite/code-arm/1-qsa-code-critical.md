# Critical Review: Pure-JAX `qsa.py` Optimization (`hyp/1-qsa-code`, commit `4495d936`)

- **Request kind:** `claim` (A/B standalone microbenchmark + correctness claim)
- **Target code:** `hyp/1-qsa-code` commit `4495d936e21217ed14bc9dc49351766e15836717` (`vllm_torchtpu/models/qwen4_exp/kernels/qsa.py`, diff verified via `tpu-code-stack` `show` and `ref` against `base` SHA `2560c81b28eb726714a90f463c00a9d11266ebb2`)
- **Primary jobs audited (compute logs + raw compute-fetched `result.json` & `outputs.pt`):**
  - Incumbent: `job-20261226051827-d2fcae` (`01-incumbent`)
  - Final candidate: `job-20261226063912-d958a3` (`06-candidate`)
  - Intermediate progression jobs: `job-20261226053230-1e3b60` (`02`), `job-20261226054404-ed5e8b` (`03` traced), `job-20261226061234-7fc3bb` (`04`), `job-20261226061544-d2488a` (`05` traced)

---

## 1. Verdict

**`PLAUSIBLE-UNCONFIRMED`** (`pass: false`) — The standalone `prefill_chunk2` speedup (`220.9690 -> 93.7872 ms`, `-57.56%`, `2.36x`) and bitwise identity on all 9 raw `outputs.pt` tensors reproduce cleanly and are mechanistically backed by intermediate XProf traces, so the prefill win is highly plausible, **but the claim cannot be accepted as stated** because the A/B rests on `n = 1` job per arm with no measured inter-job spread, `decode_32k` (`-17.45%` raw, `-17.46%` stated) is confounded by >51% host-sync/PJRT launch overhead (`~303 us`) with 4.5% within-job spread and no XProf device-time trace on either incumbent or final commit `4495d93`, the claimed image digest is absent from all raw artifacts, the FP8 `kv_scales` test used powers of 2 that mask non-bitwise-equivalence under general FP8 scales, and the stated element total (`12,732,416` vs actual `12,731,904`) and decode percentage (`-17.46%` vs raw `-17.45%`) contain arithmetic errors.

What does **not** survive as stated:
1. Reporting either arm pair as an established A/B (`n = 1` job/arm; `1.5%` is a caller threshold, not a measured run-to-run noise floor).
2. Reporting `decode_32k` `-17.46%` (`1.21x`) as an established `qsa_attention` op-latency reduction (wall-clock time is ~51% host/PJRT sync gap; device-only decode time is unmeasured on both `base` and `4495d93`; raw wall delta is `-17.45%`).
3. Claiming `0/12,732,416` mismatched elements (actual sum is `12,731,904`, `+512` error) or implying unqualified bitwise equivalence under arbitrary FP8 `kv_scales`.
4. Asserting `stack_head` image digest `docker.io/vllm/vllm-torchtpu@sha256:49919dc6469a29679c2892e4f9d0a2909e2c75de5db0ff801964e94e5ea57436` (unverifiable from raw job logs, artifacts, `plugin.json`, or `compute inspect`).

---

## 2. Reproduction

Every number below was independently recomputed from the raw `times_ms` arrays and binary tensor storage pulled directly via `runtime.py compute job artifacts` into `review/qsa-code-verify/{incumbent,candidate}/`, cross-checked against `compute job logs` and `tpu-code-stack` `show`/`ref`.

| Quantity | Stated Value | Recomputed Value | Match? | Recomputed From |
|---|---:|---:|---|---|
| Commit SHA on `hyp/1-qsa-code` | `4495d936e21217ed14bc9dc49351766e15836717` | `4495d936e21217ed14bc9dc49351766e15836717` (3 commits over `base` `2560c81b...`) | Yes | `tpu-code-stack` `ref` & `show` |
| Incumbent `qsa.py` SHA-256 | base `qsa.py` | `a8407b29115c978c357ac2e73194e51ce5ee38d0453acfcb39ff3e0aa1879a44` (matches `plugin/src/.../qsa.py` & `d2fcae` log/JSON) | Yes | `compute job logs` + `compute job artifacts` + campaign repo |
| Candidate `qsa.py` SHA-256 | commit `4495d936` | `571aa759a61a1b961565a3cb1fc7890dcb50fba2faeaf7829a5cc131472685ff` (matches `hyp-1-qsa-code/src/.../qsa.py` & `d958a3` log/JSON) | Yes | `compute job logs` + `compute job artifacts` + worktree |
| `06-candidate/plugin.patch` vs `hyp-1-qsa-code-4495d93.patch` | same patch | Identical SHA-256; matches `tpu-code-stack` `show` diff (differs only by `a/src/` prefix stripped for `apply_vllm_patch.sh`) | Yes | Raw patch files & `show-hyp-1-qsa-code.diff` |
| Raw compute `result.json` & `outputs.pt` vs `runs/` copies | same artifacts | Exact SHA-256 match on all 4 files (`c6344126...`, `3f06f2f8...`, `c5394873...`) | Yes | `compute job artifacts` vs `runs/20261226T014831Z-...` |
| `stack_head` image digest | `docker.io/vllm/vllm-torchtpu@sha256:49919dc6...` | Not recorded in any raw log, `result.json`, `plugin.json`, or `compute inspect` | **Unverifiable** | `compute inspect`, `job-20261226042107-eb8a18/plugin.json`, all 6 job logs |
| `prefill_chunk2` incumbent median (n=50 iters, 1 job) | `220.9690 ms` | `220.968967 ms` (mean `220.9764`, std `0.0498`) | Yes | Raw `times_ms` in compute-fetched `d2fcae/result.json` |
| `prefill_chunk2` incumbent p10 / p90 / spread | `220.9233` / `221.0371` / `0.051%` | `220.923310` / `221.037064` / `0.05148%` (min-max `0.105%`) | Yes | Raw `times_ms` (`d2fcae/result.json`) |
| `prefill_chunk2` candidate median (n=50 iters, 1 job) | `93.7872 ms` | `93.787172 ms` (mean `93.7993`, std `0.0472`) | Yes | Raw `times_ms` in compute-fetched `d958a3/result.json` |
| `prefill_chunk2` candidate p10 / p90 / spread | `93.7508` / `93.8802` / `0.138%` | `93.750835` / `93.880178` / `0.13791%` (min-max `0.203%`) | Yes | Raw `times_ms` (`d958a3/result.json`) |
| `prefill_chunk2` delta (ms / % / speedup) | `-127.1818 ms` / `-57.56%` / `2.36x` | `-127.181795 ms` / `-57.5564%` / `2.3561x` (mean delta `-57.5523%`) | Yes | Recomputed from raw medians |
| `prefill_chunk2` drop from `479d1c6` (`7fc3bb`) to `4495d93` (`d958a3`) | (implied by `05-candidate-trace` lever) | `158.0934 -> 93.7872 ms` (`-64.3062 ms`, `-40.68%`; within `05-candidate-trace` predicted `55–78 ms`) | Consistent | `7fc3bb/result.json`, `d958a3/result.json`, `05-candidate-trace` report |
| `decode_32k` incumbent median (n=100 iters, 1 job) | `0.7218 ms` | `0.721759 ms` (mean `0.7274`, p10 `0.7116`, p90 `0.7445`, min `0.6958`, max `0.9176`) | Yes | Raw `times_ms` (`d2fcae/result.json`) |
| `decode_32k` incumbent spread | `4.556%` | `4.5559%` (`(p90-p10)/med`; min-max `30.72%`, excl. iter0 `4.403%`) | Yes | Raw `times_ms` (`d2fcae/result.json`) |
| `decode_32k` candidate median (n=100 iters, 1 job) | `0.5958 ms` | `0.595784 ms` (mean `0.6000`, p10 `0.5877`, p90 `0.6144`, min `0.5756`, max `0.7677`) | Yes | Raw `times_ms` (`d958a3/result.json`) |
| `decode_32k` candidate spread | `4.488%` | `4.4876%` (`(p90-p10)/med`; min-max `32.24%`, excl. iter0 `4.401%`) | Yes | Raw `times_ms` (`d958a3/result.json`) |
| `decode_32k` delta (ms / % / speedup) | `-17.46%` / `1.21x` | `-0.125976 ms` / **`-17.4539%` (`-17.45%`)** / `1.2114x` (`-17.46%` only from 4-dec rounded `0.5958/0.7218`) | **No (`-17.45%` raw vs `-17.46%` stated)** | Recomputed from raw medians |
| `decode_32k` drop from `479d1c6` (`7fc3bb`/`d2488a`) to `4495d93` | (not stated) | `0.6103 -> 0.5958 ms` (`-14.5 us`, `-2.37%`) / `0.6026 -> 0.5958 ms` (`-6.8 us`, `-1.13%`) | Inside 4.5% spread | `7fc3bb/result.json`, `d2488a` log, `d958a3/result.json` |
| `decode_32k` host-sync/PJRT idle share (`05-candidate-trace`) | (omitted from claim) | `302.8 us` idle (`51.4%` overview / `52.38%` op profile) vs `0.3228 ms` `TPU:0` / `0.2979 ms` `TPU:1` module (`287.2 us` active ops) | **Omitted confound** | `05-candidate-trace/tpu_profiling_report.md` |
| Intermediate inter-job drift (`1e3b60` vs `ed5e8b`; `7fc3bb` vs `d2488a`) | (not stated) | Prefill: `+0.0124%`, `+0.0342%`; Decode: `+0.5769%`, `-1.2617%` | Observed | Compute logs for all 4 intermediate jobs |
| Total checked elements across 9 tensors (`outputs.pt`) | `0/12,732,416` | **`0/12,731,904`** (`25,463,808` bytes of `bfloat16`; **off by `+512`**) | **No (`12,731,904` vs `12,732,416`)** | Independent ZIP/storage parse of compute-fetched `outputs.pt` & `d958a3/result.json` |
| Independent `outputs.pt` binary equality (9 tensors) | `100% bitwise-equal` | Full ZIP SHA-256 identical (`c5394873b2dc5666...`); all 9 buffers `data/0..data/8` exact byte-equal, 0 NaN/Inf, non-trivial sparse outputs | Yes (for tested inputs) | Independent Python `zipfile` + `struct` comparison of incumbent vs candidate `outputs.pt` |
| BF16 byte LUT exactness (`_table_lut_bytes` / `_lookup_table`) | exact | `0/256` errors on `0..255`, `0/65536` errors on 2-byte `0..65535` (first non-exact int in bf16 is `257`) | Yes | Independent Python exhaustive IEEE-754 bf16 simulation |
| Non-power-of-2 FP8 `kv_scales` equivalence (`0.3`, `0.0137`, `1.37`) | implied bitwise-equal | `0.1736%`–`0.3650%` relative diff (~1 bf16 ULP) vs incumbent; `0.0000%` only for power-of-2 scales (`0.5`, `0.25`) | **No (not bitwise-equal for general scales)** | Independent Python IEEE-754 bf16 simulation of incumbent vs candidate formulas |

### A/B Design Checklist Audit Summary
1. **Unit of replication:** Effective **`n = 1` job per arm** (`d2fcae` vs `d958a3`, 81 minutes apart on chip 0 of `qwen4-vllm-v5p16-0`). The 50/100 calls are repeated measures inside one process/compilation/chip, not independent trials.
2. **Collinear axes:** `-57.56%`, `-127.1818 ms`, and `2.36x` are algebraic transforms of one prefill ratio; `-17.46%` (raw `-17.45%`) and `1.21x` are transforms of one decode ratio. Not misused as independent corroboration; prefill and decode are separate shapes.
3. **Noise floor:** `1.5%` is a **caller-configured threshold**, not a measured inter-job spread. Within-job prefill spreads are tiny (`0.051%` / `0.138%`), and intermediate pairs show `0.012%–0.034%` inter-job drift; within-job decode spreads (`4.556%` / `4.488%`, min-max `30.7%–32.2%`) are **3× the stated 1.5% noise floor**.
4. **Harness & environment drift:** `01-incumbent/probe.py` vs `06-candidate/probe.py` diff is strictly adding `import sys`, `flush=True`, and `os._exit(0)` after `result.json` is written (zero impact on timing/outputs). Both jobs share `jax=0.12.0`, `TPU_0`, identical `LIBTPU_INIT_ARGS`, and pod `qwen4-vllm-v5p16-0`. However, image digest `@sha256:49919dc6...` is not logged in any raw artifact; all 7 pod jobs show `CANCELLED` in `job list` and `RUNNING` in `job status` (confirming `gke_pod` zombie behavior, while `01-incumbent` also lacked `os._exit(0)` against the `torch_tpu` atexit hang).
5. **Same shape read-back:** Standalone scripts (`run.sh`, `probe.py`, no `recipe.yaml`). Confirmed identical shapes, seeds, warmup/timed iters (`5+50` prefill, `10+100` decode), `donate_argnums=(9,)`, and `max_diff_vs_dense_out` (`1.483642578125` prefill; `1.45025634765625` / `0.0` decode). Scope caveat: bypasses `@pallas.jax_op` (`adapter/qsa.py`), `Qwen4ExpQSA.forward`, and 4-chip `TP=4` multi-layer execution.
6. **Clean pass on profiled runs:** Both headline jobs (`d2fcae`, `d958a3`) ran unprofiled (`--trace-dir` unset). Traced intermediate jobs (`03`, `05`) started XProf strictly after timed loops. However, **final commit `4495d93` has no XProf trace**.
7. **Correctness:** Verified 100% byte-for-byte identity across all 9 tensors (`12,731,904` elements) in raw compute-fetched `outputs.pt`. Gaps: `edge_fp8_kv_scales_nan_tail` used power-of-2 scales (`[0.5, 0.25]`), upstream `test_qwen4_exp_qsa.py` and `@pallas.jax_op` execution were not run, and several new branches (`num_pages > 65536`, `req_table > 512`, `single_tok` with `idx > 0`/`req0 > 0`) were never exercised.
8. **Effect shape:** Mechanistically coherent on `prefill_chunk2` (`220.97 -> 304.45 -> 158.09 -> 93.79 ms`, with the `-64.31 ms` step from `479d1c6` to `4495d93` landing right inside `05-candidate-trace`'s predicted `55–78 ms` removal of `copy_convert_fusion + reshape.612 + fusion.41`, and remaining `93.79 ms` sitting plausibly above the `~79.6 ms` non-chain floor). Unresolved on `decode_32k` (`0.6103 -> 0.5958 ms`, `-14.5 us`, below the `30–35 us` predicted by `05-candidate-trace` and obscured by `~303 us` host idle).
9. **Missing supporting numbers:** Omitted `decode_32k` p10/p90/min/max and >51% host-sync share; no XProf trace/HBM peak for `4495d93`; no image digest read-back; no multi-request or non-Chunk-2 timing.

---

## 3. Findings

### 1. [HIGH] Single-job (`n = 1`) A/B with unmeasured inter-job noise floor (traced to: `artifact`)
- **Claimed:** Standalone `qsa_attention` latency reductions on `prefill_chunk2` (`-57.56%`, "well above the 1.5% noise floor") and `decode_32k` (`-17.46%`).
- **Actual:** Both incumbent (`job-20261226051827-d2fcae`) and final candidate (`job-20261226063912-d958a3`) ran as a single job (`n = 1` per arm, sequential 81 minutes apart on chip 0 of persistent pod `qwen4-vllm-v5p16-0`, no A/B/A interleaving). The `1.5%` figure is a caller threshold (`caller noise_floor_pct=1.5%`), not a measured inter-job spread.
- **Evidence:** `compute job list` and all 6 compute logs show only one job with incumbent SHA-256 `a8407b29...` and one job with final candidate SHA-256 `571aa759...`.
- **Consequence:** Under A/B review standards, `n = 1` without replicate jobs cannot be upgraded to `ESTABLISHED` (`accepted`); while `prefill_chunk2`'s `-57.56%` margin makes a false positive extremely unlikely (especially given `0.012%–0.034%` drift on intermediate pairs), pod/host state drift over 81 minutes is unmeasured on `decode_32k` and untested on `4495d93`.

### 2. [HIGH] `decode_32k` speedup (`-17.46%` stated / `-17.45%` raw) is confounded by >51% host-sync/PJRT launch overhead and lacks device-time tracing (traced to: `artifact`)
- **Claimed:** Commit `4495d93` reduces `32K decode (T=16 padded c=1 bucket, 100 synced calls)` latency from `0.7218 ms` (spread `4.556%`) to `0.5958 ms` (spread `4.488%`, `-17.46%`, `1.21x`).
- **Actual:** `05-candidate-trace/tpu_profiling_report.md` directly measured that **`302.8 us/step` (`51.4%` overview / `52.38%` op profile)** of the `~0.60–0.63 ms` standalone `decode_32k` wall time is **inter-step host round-trip (`ReadSyncFlag` + `CompleteCallbacks` + wakeup) and `PjitFunction`/`PJRT_LoadedExecutable_Execute` launch overhead**, while actual TPU device module time is `0.3228 ms` (`TPU:0`) / `0.2979 ms` (`TPU:1`) (`287.2 us` active ops). Neither incumbent (`01`) nor final candidate (`06`, `4495d93`) was traced, within-job spread (`4.56%` / `4.49%`, min-max `30.7%–32.2%`) is 3× the `1.5%` threshold, and `4495d93` (`0.5958 ms`) sits within `1.1%–2.4%` (`6.8–14.5 us`) of `479d1c6` (`0.6026–0.6103 ms`), inside decode noise.
- **Evidence:** `05-candidate-trace/tpu_profiling_report.md` (§Executive Summary, §4.2, §6.2); raw `times_ms` in `d2fcae/result.json`, `7fc3bb/result.json`, `d958a3/result.json`, and `d2488a` log.
- **Consequence:** Reporting `-17.46%` (`1.21x`) as an op-latency reduction misstates the true device-only decode effect (which could be either substantially larger than `17%` if host overhead was constant at ~`303 us`, or inflated/distorted by host-CPU jitter between single jobs run 81 minutes apart).

### 3. [MEDIUM] Claimed `stack_head` image digest is unverifiable from raw artifacts (traced to: `artifact`)
- **Claimed:** Probes ran against `stack_head image docker.io/vllm/vllm-torchtpu@sha256:49919dc6469a29679c2892e4f9d0a2909e2c75de5db0ff801964e94e5ea57436`.
- **Actual:** That digest does not appear anywhere in `compute inspect --json`, `job-20261226042107-eb8a18/plugin.json` (`synthesized: true`, `sha: 2560c81b28eb726714a90f463c00a9d11266ebb2`), any of the 6 job logs, `result.json`, or `tpu-code-stack` `ref`/`show` outputs.
- **Evidence:** All raw compute read-backs and `qwen4-stack/jobs/job-20261226042107-eb8a18/plugin.json`.
- **Consequence:** Provenance tying the persistent pod `qwen4-vllm-v5p16-0` to the claimed immutable image digest cannot be audited; only the live `qsa.py` file SHA-256 (`a8407b29...`) and `jax=0.12.0` are verified.

### 4. [MEDIUM] Power-of-2 FP8 `kv_scales` (`[0.5, 0.25]`) mask non-bitwise-equivalence under realistic FP8 scales (traced to: `arithmetic`)
- **Claimed:** Candidate achieves "100% bitwise-equal outputs" including `edge_fp8_kv_scales_nan_tail` after folding scalar `kv_scales` into QK^T logits and PV output.
- **Actual:** Incumbent computes `(k.astype(f32) * kv_scales[0]).astype(bf16)` before `einsum`, whereas candidate casts `k.astype(bf16)` and multiplies the `f32` dot product by `scale * kv_scales[0]` (and `out` by `kv_scales[1]`). Those are bitwise-equal **only** when `kv_scales` are exact powers of 2 (exponent-only shift) — and `probe.py` line 442 chose `kv_scales = [0.5, 0.25]` with `scale = 0.0625 = 2^-4`. For realistic calibrated FP8 scales (`0.3`, `0.0137`, `1.37`), independent IEEE-754 bf16 arithmetic shows `0.17%–0.37%` relative difference (~1 bf16 ULP) between incumbent and candidate.
- **Evidence:** `hyp-1-qsa-code-4495d93.patch` lines 66–81 (`qsa.py:325–340`), `probe.py:442`, and independent Python bf16 rounding check.
- **Consequence:** Avoiding intermediate bf16 quantization is actually *closer* to exact FP32 math than incumbent, so it is not a correctness bug — but claiming unqualified bitwise equivalence for FP8 KV caches is inaccurate, and `edge_fp8_kv_scales_nan_tail` failed as a negative control for rounding behavior under non-power-of-2 scales.

### 5. [MEDIUM] Final commit `4495d93` lacks XProf verification, upstream pytest execution, and `@pallas.jax_op` / `TP=4` integration coverage (traced to: `artifact`)
- **Claimed:** Commit `4495d93` removes the `2051->2056` reshape and `f32` HBM round-trip while setting `_SPARSE_ATTN_BATCH=32` and adding `single_tok`/`single_req` dispatch.
- **Actual:** No XProf trace exists for commit `4495d93` (only `a881a9f` and `479d1c6` were traced), so final HBM peak (with `_SPARSE_ATTN_BATCH=32`), 4-SC offload balance, and actual HLO elimination of `reshape.612`/`copy_convert_fusion` are inferred rather than observed. In addition, the repository's own unit suite (`tests/models/qwen4_exp/test_qwen4_exp_qsa.py` — float32 HF reference math, `block_tile=3`, `FakeTensorMode` / `_qsa_op` registration) was never run, and newly added branches (`num_pages > 65536` 3-byte LUT, `req_table.shape[0] > 512` fallback, `single_tok` with `idx > 0` or `req0 > 0`, and `pad_s == 0`) were never executed in `probe.py`.
- **Evidence:** `probe.py`, `compute job list` (only 6 probe jobs; `06-candidate/run.sh` has no `--trace-dir`), and `plugin/tests/models/qwen4_exp/test_qwen4_exp_qsa.py`.
- **Consequence:** Dead/untested branches and `@pallas.jax_op` / 10-layer `TP=4` serving interactions (especially `_SPARSE_ATTN_BATCH=32` HBM/VMEM footprint inside the full compiled model) remain unverified before promotion.

### 6. [LOW] Arithmetic error in reported element count: `12,732,416` stated vs `12,731,904` actual (traced to: `arithmetic`)
- **Claimed:** `0/12,732,416` mismatched elements across all 9 output tensors.
- **Actual:** `8,388,608 + 4,194,304 + 16,384 + 512 + 32,768 + 15,360 + 16,384 + 65,536 + 2,048 = 12,731,904` (`25,463,808` bytes of `bfloat16`), off by `+512` (likely double-counting `decode_index_written = 512`).
- **Evidence:** `d958a3/result.json` `comparison` table and raw `outputs.pt` ZIP storage sizes (`data/0..data/8`).
- **Consequence:** Minor reporting inaccuracy in the claim summary; actual mismatch count is still `0`.

### 7. [LOW] Decode percentage delta computed from rounded medians (`-17.46%` vs raw `-17.45%`) (traced to: `arithmetic`)
- **Claimed:** `-17.46%` decode speedup.
- **Actual:** Recomputing from raw medians (`(0.5957840003247838 - 0.7217595011752564) / 0.7217595011752564`) yields **`-17.4539%`** (rounds to **`-17.45%`**). `-17.46%` arises only from dividing 4-decimal rounded display values `(0.5958 - 0.7218) / 0.7218 = -17.4564%`.
- **Evidence:** Raw `times_ms` and `median_ms` in `d2fcae/result.json` and `d958a3/result.json`.
- **Consequence:** Minor `0.01` percentage-point rounding error.

---

## 4. Strongest Cases

### Strongest case against the work
This is an `n = 1` standalone single-chip `jax.jit` microbenchmark on a mutable persistent pod whose container image digest is never verified, comparing two runs separated by 81 minutes with no interleaved replicates, no XProf trace on either the incumbent or the final commit, no execution of the repo's own `test_qwen4_exp_qsa.py` unit suite or `@pallas.jax_op` adapter, and no multi-chip `TP=4` serving validation. On `decode_32k`, over half (`51.4%`, `303 us`) of the measured latency is standalone Python/PJRT host-sync overhead with `4.5%` p90–p10 (`31–32%` min–max) jitter, rendering the claimed `-17.46%` (`-17.45%` raw) decode speedup uninterpretable as device-op performance; meanwhile, the "100% bitwise-equal" headline mis-sums its own tensor element count by `+512`, relies on exact power-of-2 FP8 `kv_scales` (`[0.5, 0.25]`) that hide bf16 rounding divergence under real FP8 calibration scales, and leaves multiple new control-flow and 3-byte LUT branches completely untested while quadrupling `_SPARSE_ATTN_BATCH` (`8 -> 32`) without measuring HBM/VMEM impact inside a 10-layer compiled model.

### Strongest case against this review
This review risks applying end-to-end serving-benchmark gates (`n >= 3`, full serving accuracy, image-digest pinning) too rigidly to a `tpu-code-arm` standalone op probe whose purpose is fast candidate screening before `tpu-forward-bench` and `tpu-serving-bench`. On the primary bottleneck (`prefill_chunk2`, which dominates the 32K gap at `257 ms/layer`), a `-57.56%` (`2.36x`, `-127.18 ms`) speedup with `0.051%–0.138%` within-job spread and `0.012%–0.034%` inter-job drift across intermediate pairs is more than three orders of magnitude above measurement noise, and its exact `-64.31 ms` drop from commit `479d1c6` to `4495d93` matches the `55–78 ms` predicted by `05-candidate-trace` to the millisecond; furthermore, every single byte of all 9 output tensors (`12,731,904` elements, verified directly from raw compute `outputs.pt`) matches incumbent bit-for-bit, the non-power-of-2 FP8 `kv_scales` difference actually improves numerical accuracy over incumbent, and the two arithmetic discrepancies (`+512` elements and `-17.46%` vs `-17.45%`) are cosmetic.

---

## 5. What Survives

- **[observed]** Commit `4495d936e21217ed14bc9dc49351766e15836717` on `hyp/1-qsa-code` modifies only `vllm_torchtpu/models/qwen4_exp/kernels/qsa.py` (base SHA-256 `a8407b29...` -> candidate SHA-256 `571aa759...`), implementing the hoisted 1-D `req_table` BF16 byte LUT (`_MAX_LUT_PAGES=512`), 4-token block page lookup into a 3-D flat `read_kv` gather with `moveaxis`, `2051 -> 2056` multiple-of-8 padding with pre-gather masked-slot redirection to `slots[0]`, folded scalar `kv_scales`, `_SPARSE_ATTN_BATCH=32`, and `single_tok`/`single_req` chunk dispatch.
- **[observed]** In single-job (`n = 1` per arm) standalone `jax.jit(qsa_attention)` probes on chip 0 of pod `qwen4-vllm-v5p16-0` (`jax=0.12.0`, identical `LIBTPU_INIT_ARGS`, identical seeds and shapes):
  - `prefill_chunk2` (`T=8192`, BF16, TP=4 per-device shapes, 50 synced calls) dropped from **`220.9690 ms`** (`p10=220.9233`, `p90=221.0371`, within-job spread `0.051%`) in `job-20261226051827-d2fcae` to **`93.7872 ms`** (`p10=93.7508`, `p90=93.8802`, within-job spread `0.138%`) in `job-20261226063912-d958a3` — **`-127.1818 ms`** (`-57.56%`, `2.36x`) **[derived]**.
  - `decode_32k` (`T=16`, `c=1` padded bucket, 100 synced calls, wall-clock including host/PJRT sync) moved from **`0.7218 ms`** (`p10=0.7116`, `p90=0.7445`, spread `4.556%`, min-max `30.72%`) to **`0.5958 ms`** (`p10=0.5877`, `p90=0.6144`, spread `4.488%`, min-max `32.24%`) — **`-0.1260 ms`** (`-17.45%`, `1.21x`) **[derived]**, with device-only decode time unseparated from `~0.303 ms` host/PJRT overhead.
- **[observed]** Across all 9 saved `bfloat16` output tensors in raw compute-fetched `outputs.pt` (`prefill_out`, `prefill_index_written`, `decode_out`, `decode_index_written`, and 5 edge cases), candidate and incumbent are **100% byte-for-byte identical (`0/12,731,904` mismatched elements, 0 NaN/Inf, identical archive SHA-256 `c5394873...`)** under the tested BF16 and power-of-2 FP8 scale (`[0.5, 0.25]`) inputs.
- **[derived]** The BF16 8-bit byte LUT (`_table_lut_bytes` / `_lookup_table`) is mathematically exact for all non-negative page IDs `< 2^24` (exhaustively verified `0` errors across `0..255` and `0..65535`).
- **[inferred]** The `-64.31 ms` drop from `479d1c6` (`158.09 ms`, traced in `05-candidate-trace`) to `4495d93` (`93.79 ms`) is consistent with eliminating the `78.06 ms/step` `copy_convert_fusion + reshape.612 + fusion.41` chain identified in `05-candidate-trace` (predicted `55–78 ms`), leaving ~`14 ms` of residual re-tile/padding cost above the `~79.6 ms` non-chain subtotal.

---

## 6. What You Could Not Check

1. **Container image digest of pod `qwen4-vllm-v5p16-0`:** `compute inspect`, `plugin.json`, and all job logs omit the container image digest, and direct `kubectl` inspection is prohibited by suite compute rules.
2. **Actual post-probe restoration state of pod `qwen4-vllm-v5p16-0`:** Only `06-candidate`'s stdout line `restored persistent pod to base qsa.py` attests that the live pod was restored; no independent post-job SHA-256 check ran after `job-20261226063912-d958a3` (and launching TPU jobs is outside reviewer scope).
3. **Device-only `decode_32k` latency, HLO op breakdown, 4-SC offload balance, and `peak_hbm_gib` of commit `4495d93`:** No XProf trace was captured for `01-incumbent` or `06-candidate` (`4495d93`).
4. **End-to-end `TP=4` 10-layer serving performance, memory headroom under `_SPARSE_ATTN_BATCH=32`, and model accuracy:** Only standalone single-chip `jax.jit(qsa_attention)` was benchmarked; `@pallas.jax_op` (`adapter/qsa.py`), `Qwen4ExpQSA.forward`, `tests/models/qwen4_exp/test_qwen4_exp_qsa.py`, and full vLLM serving / accuracy gates were not run.
5. **Untested code branches and shapes:** `num_pages > 65536` (3-byte LUT), `req_table.shape[0] > 512` (`table_bytes is None` fallback), `single_tok` with `idx > 0` or `req0 > 0`, `pad_s == 0`, multi-request `per_token` latency, `c > 1` decode, prefill Chunks 0/1/3, and non-power-of-2 FP8 `kv_scales` on hardware.

---

## 7. Disposition

- **Verdict maps to `provisional` (`pass: false`), never `accepted`.** Do **not** report the claim as stated until the arithmetic errors (`12,731,904` elements, `-17.45%` raw decode delta) and unverified image-digest reference are corrected, and the minimum sufficient confirmation experiment below is run.
- **Minimum sufficient experiment to confirm the standalone op claim (4–6 short probe jobs, ~15 min total):**
  1. Run an **interleaved `A/B/A/B/A/B` (`n = 3` independent jobs per arm)** comparing `base` vs `4495d93` on `prefill_chunk2` and **device-isolated `decode_32k`** (batching `M = 20` calls inside a single `jax.jit` `lax.scan` or capturing XProf `XLA Modules` duration on both `base` and `4495d93`, which simultaneously verifies `4495d93`'s HLO, 4-SC balance, and `peak_hbm_gib`).
  2. Run `pytest tests/models/qwen4_exp/test_qwen4_exp_qsa.py` plus edge cases covering non-power-of-2 FP8 `kv_scales` (e.g., `[0.3, 1.37]` vs FP32 reference), `num_pages > 65536`, `req_table > 512`, and `single_tok` at `idx > 0, req0 > 0`.
  3. Record the verified container image digest (or run on a digest-pinned `gke_job`) if the claim cites an image digest.
- **Promotion gate (for the caller's hill-climb stack):** Because `prefill_chunk2`'s standalone win (`-127.18 ms/layer`, ~`1.27 s` across 10 QSA layers) is large and mechanistically corroborated, `hyp/1-qsa-code` (`4495d93`) is a strong candidate to advance directly to `tpu-forward-bench` / `TP=4` multi-layer serving A/B (`n >= 3` replicates per arm) + accuracy gate rather than stopping here; those full-model tests will settle both E2E prefill/decode impact (free of single-call PJRT host overhead) and `_SPARSE_ATTN_BATCH=32` memory safety.
