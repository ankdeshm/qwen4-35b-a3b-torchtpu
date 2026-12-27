#!/usr/bin/env python3
"""Suite orchestrator for TorchTPU LLM serving benchmarks (vLLM & SGLang).

Runs a standardized matrix of ISL/OSL, long-context (>=32K), and prefix-caching
hit-rate / prefix-length sweeps and writes individual + combined JSON artifacts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


SUITES: dict[str, list[dict]] = {
    # Matched <=2048 context suite for side-by-side vLLM-TorchTPU vs SGLang-TorchTPU comparison
    # (SGLang-TPU caps Qwen4-35B-A3B at context_length=2048 due to dense QSA fallback)
    "short_compare": [
        {"name": "isl512_osl256_c1",   "isl": 512,  "osl": 256, "c": 1,  "n": 4,   "pr": 0.0, "hr": 0.0},
        {"name": "isl512_osl256_c16",  "isl": 512,  "osl": 256, "c": 16, "n": 32,  "pr": 0.0, "hr": 0.0},
        {"name": "isl512_osl256_c64",  "isl": 512,  "osl": 256, "c": 64, "n": 128, "pr": 0.0, "hr": 0.0},
        {"name": "isl1k_osl256_c1",    "isl": 1024, "osl": 256, "c": 1,  "n": 4,   "pr": 0.0, "hr": 0.0},
        {"name": "isl1k_osl256_c8",    "isl": 1024, "osl": 256, "c": 8,  "n": 16,  "pr": 0.0, "hr": 0.0},
        {"name": "isl1k_osl256_c32",   "isl": 1024, "osl": 256, "c": 32, "n": 64,  "pr": 0.0, "hr": 0.0},
        {"name": "isl1k_osl256_c64",   "isl": 1024, "osl": 256, "c": 64, "n": 128, "pr": 0.0, "hr": 0.0},
        {"name": "isl1k_osl960_c16",   "isl": 1024, "osl": 960, "c": 16, "n": 32,  "pr": 0.0, "hr": 0.0},
        {"name": "isl1k_osl960_c64",   "isl": 1024, "osl": 960, "c": 64, "n": 128, "pr": 0.0, "hr": 0.0},
    ],
    # Matched <=2048 prefix-caching sweep (vLLM APC vs SGLang RadixAttention)
    "short_prefix": [
        {"name": "pc_isl1536_p0_hr0_c16",      "isl": 1536, "osl": 256, "c": 16, "n": 32, "pr": 0.00, "hr": 0.0},
        {"name": "pc_isl1536_p768_hr100_c16",  "isl": 1536, "osl": 256, "c": 16, "n": 32, "pr": 0.50, "hr": 1.0},
        {"name": "pc_isl1536_p1280_hr50_c16",  "isl": 1536, "osl": 256, "c": 16, "n": 32, "pr": 0.8333, "hr": 0.5},
        {"name": "pc_isl1536_p1280_hr80_c16",  "isl": 1536, "osl": 256, "c": 16, "n": 32, "pr": 0.8333, "hr": 0.8},
        {"name": "pc_isl1536_p1280_hr100_c16", "isl": 1536, "osl": 256, "c": 16, "n": 32, "pr": 0.8333, "hr": 1.0},
    ],
    # Matched <=2048 16-chip fleet suite (4x TP=4 replicated on both slices)
    "short_fleet": [
        {"name": "isl1k_osl256_c4",   "isl": 1024, "osl": 256, "c": 4,   "n": 16,  "pr": 0.0, "hr": 0.0, "groups": 4},
        {"name": "isl1k_osl256_c32",  "isl": 1024, "osl": 256, "c": 32,  "n": 64,  "pr": 0.0, "hr": 0.0, "groups": 4},
        {"name": "isl1k_osl256_c128", "isl": 1024, "osl": 256, "c": 128, "n": 256, "pr": 0.0, "hr": 0.0, "groups": 4},
        {"name": "isl1k_osl256_c256", "isl": 1024, "osl": 256, "c": 256, "n": 512, "pr": 0.0, "hr": 0.0, "groups": 4},
        {"name": "isl1k_osl960_c64",  "isl": 1024, "osl": 960, "c": 64,  "n": 128, "pr": 0.0, "hr": 0.0, "groups": 4},
        {"name": "isl1k_osl960_c256", "isl": 1024, "osl": 960, "c": 256, "n": 512, "pr": 0.0, "hr": 0.0, "groups": 4},
        {"name": "pc_isl1536_p1280_hr50_c64",  "isl": 1536, "osl": 256, "c": 64, "n": 128, "pr": 0.8333, "hr": 0.5, "groups": 4},
        {"name": "pc_isl1536_p1280_hr100_c64", "isl": 1536, "osl": 256, "c": 64, "n": 128, "pr": 0.8333, "hr": 1.0, "groups": 4},
    ],
    # Core cold-prompt ISL/OSL + long-context (>=32K) matrix
    "core": [
        {"name": "isl1k_osl256_c1",   "isl": 1024,  "osl": 256,  "c": 1,  "n": 4,   "pr": 0.0, "hr": 0.0},
        {"name": "isl1k_osl256_c8",   "isl": 1024,  "osl": 256,  "c": 8,  "n": 16,  "pr": 0.0, "hr": 0.0},
        {"name": "isl1k_osl256_c32",  "isl": 1024,  "osl": 256,  "c": 32, "n": 64,  "pr": 0.0, "hr": 0.0},
        {"name": "isl1k_osl256_c64",  "isl": 1024,  "osl": 256,  "c": 64, "n": 128, "pr": 0.0, "hr": 0.0},
        {"name": "isl1k_osl1k_c16",   "isl": 1024,  "osl": 1024, "c": 16, "n": 32,  "pr": 0.0, "hr": 0.0},
        {"name": "isl8k_osl512_c8",   "isl": 8192,  "osl": 512,  "c": 8,  "n": 16,  "pr": 0.0, "hr": 0.0},
        {"name": "isl32k_osl256_c1",  "isl": 32768, "osl": 256,  "c": 1,  "n": 3,   "pr": 0.0, "hr": 0.0},
        {"name": "isl32k_osl256_c8",  "isl": 32768, "osl": 256,  "c": 8,  "n": 16,  "pr": 0.0, "hr": 0.0},
        {"name": "isl32k_osl1k_c4",   "isl": 32768, "osl": 1024, "c": 4,  "n": 8,   "pr": 0.0, "hr": 0.0},
        {"name": "isl64k_osl256_c1",  "isl": 65536, "osl": 256,  "c": 1,  "n": 2,   "pr": 0.0, "hr": 0.0},
        {"name": "isl64k_osl256_c4",  "isl": 65536, "osl": 256,  "c": 4,  "n": 8,   "pr": 0.0, "hr": 0.0},
        {"name": "isl128k_osl256_c1", "isl": 126976,"osl": 256,  "c": 1,  "n": 2,   "pr": 0.0, "hr": 0.0},
    ],
    # Prefix-caching sweep: varying shared prefix length & cache hit rate
    "prefix": [
        # Vary shared prefix ratio on 8K/256 @ c=8
        {"name": "pc_isl8k_p0_hr0_c8",     "isl": 8192,  "osl": 256, "c": 8, "n": 16, "pr": 0.00, "hr": 0.0},
        {"name": "pc_isl8k_p4k_hr100_c8",  "isl": 8192,  "osl": 256, "c": 8, "n": 16, "pr": 0.50, "hr": 1.0},
        {"name": "pc_isl8k_p6k4_hr100_c8", "isl": 8192,  "osl": 256, "c": 8, "n": 16, "pr": 0.80, "hr": 1.0},
        # Vary hit-rate (0%, 50%, 80%, 100%) on long-context 32K/256 with 25.6K (80%) shared prefix @ c=8
        {"name": "pc_isl32k_p25k6_hr0_c8",   "isl": 32768, "osl": 256, "c": 8, "n": 16, "pr": 0.00, "hr": 0.0},
        {"name": "pc_isl32k_p25k6_hr50_c8",  "isl": 32768, "osl": 256, "c": 8, "n": 16, "pr": 0.80, "hr": 0.5},
        {"name": "pc_isl32k_p25k6_hr80_c8",  "isl": 32768, "osl": 256, "c": 8, "n": 16, "pr": 0.80, "hr": 0.8},
        {"name": "pc_isl32k_p25k6_hr100_c8", "isl": 32768, "osl": 256, "c": 8, "n": 16, "pr": 0.80, "hr": 1.0},
        # Vary prefix length on long-context 32K/256 (50% = 16K, 80% = 25.6K, 95% = 30.4K) & 64K/256 (80% = 51.2K)
        {"name": "pc_isl32k_p16k_hr100_c8",  "isl": 32768, "osl": 256, "c": 8, "n": 16, "pr": 0.50, "hr": 1.0},
        {"name": "pc_isl32k_p30k4_hr100_c8", "isl": 32768, "osl": 256, "c": 8, "n": 16, "pr": 0.95, "hr": 1.0},
        {"name": "pc_isl64k_p51k2_hr100_c4", "isl": 65536, "osl": 256, "c": 4, "n": 8,  "pr": 0.80, "hr": 1.0},
    ],
    # Fast ablation probe (used during intermediate optimization rounds)
    "fast": [
        {"name": "isl1k_osl256_c1",          "isl": 1024,  "osl": 256, "c": 1,  "n": 4,   "pr": 0.00, "hr": 0.0},
        {"name": "isl1k_osl256_c32",         "isl": 1024,  "osl": 256, "c": 32, "n": 64,  "pr": 0.00, "hr": 0.0},
        {"name": "isl1k_osl256_c64",         "isl": 1024,  "osl": 256, "c": 64, "n": 128, "pr": 0.00, "hr": 0.0},
        {"name": "isl32k_osl256_c1",         "isl": 32768, "osl": 256, "c": 1,  "n": 3,   "pr": 0.00, "hr": 0.0},
        {"name": "isl32k_osl256_c8",         "isl": 32768, "osl": 256, "c": 8,  "n": 16,  "pr": 0.00, "hr": 0.0},
        {"name": "pc_isl32k_p25k6_hr100_c8", "isl": 32768, "osl": 256, "c": 8,  "n": 16,  "pr": 0.80, "hr": 1.0},
    ],
    # High-concurrency fleet sweep (for 4x TP=4 16-chip replicated fleet)
    "fleet": [
        {"name": "isl1k_osl256_c4",          "isl": 1024,  "osl": 256,  "c": 4,   "n": 16,  "pr": 0.00, "hr": 0.0, "groups": 4},
        {"name": "isl1k_osl256_c32",         "isl": 1024,  "osl": 256,  "c": 32,  "n": 64,  "pr": 0.00, "hr": 0.0, "groups": 4},
        {"name": "isl1k_osl256_c128",        "isl": 1024,  "osl": 256,  "c": 128, "n": 256, "pr": 0.00, "hr": 0.0, "groups": 4},
        {"name": "isl1k_osl256_c256",        "isl": 1024,  "osl": 256,  "c": 256, "n": 512, "pr": 0.00, "hr": 0.0, "groups": 4},
        {"name": "isl1k_osl1k_c64",          "isl": 1024,  "osl": 1024, "c": 64,  "n": 128, "pr": 0.00, "hr": 0.0, "groups": 4},
        {"name": "isl8k_osl512_c32",         "isl": 8192,  "osl": 512,  "c": 32,  "n": 64,  "pr": 0.00, "hr": 0.0, "groups": 4},
        {"name": "isl32k_osl256_c4",         "isl": 32768, "osl": 256,  "c": 4,   "n": 8,   "pr": 0.00, "hr": 0.0, "groups": 4},
        {"name": "isl32k_osl256_c32",        "isl": 32768, "osl": 256,  "c": 32,  "n": 64,  "pr": 0.00, "hr": 0.0, "groups": 4},
        {"name": "isl64k_osl256_c16",        "isl": 65536, "osl": 256,  "c": 16,  "n": 32,  "pr": 0.00, "hr": 0.0, "groups": 4},
        {"name": "pc_isl32k_p25k6_hr50_c32", "isl": 32768, "osl": 256,  "c": 32,  "n": 64,  "pr": 0.80, "hr": 0.5, "groups": 4},
        {"name": "pc_isl32k_p25k6_hr80_c32", "isl": 32768, "osl": 256,  "c": 32,  "n": 64,  "pr": 0.80, "hr": 0.8, "groups": 4},
        {"name": "pc_isl32k_p25k6_hr100_c32","isl": 32768, "osl": 256,  "c": 32,  "n": 64,  "pr": 0.80, "hr": 1.0, "groups": 4},
    ],
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=list(SUITES.keys()), required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--engine", default="vllm-torchtpu")
    p.add_argument("--label", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--num-chips", type=int, default=16)
    p.add_argument("--bench-script", default="/dev/shm/scripts/benchmark_serving.py")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--concurrency-scale", type=float, default=1.0)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases = SUITES[args.suite]
    summary_rows = []
    t_all = time.time()

    for idx, case in enumerate(cases, 1):
        out_file = args.out_dir / f"{case['name']}.json"
        c = max(1, int(round(case["c"] * args.concurrency_scale)))
        n = max(c, int(round(case["n"] * args.concurrency_scale)))
        groups = case.get("groups", 1)
        warmup = groups if case["pr"] > 0 else 1
        cmd = [
            sys.executable,
            args.bench_script,
            "--base-url", args.base_url,
            "--engine", args.engine,
            "--label", f"{args.label}:{case['name']}",
            "--model", args.model,
            "--tokenizer", args.tokenizer,
            "--num-chips", str(args.num_chips),
            "--input-tokens", str(case["isl"]),
            "--output-tokens", str(case["osl"]),
            "--prefix-ratio", str(case["pr"]),
            "--hit-request-rate", str(case["hr"]),
            "--num-prefix-groups", str(groups),
            "--concurrency", str(c),
            "--num-requests", str(n),
            "--warmup-requests", str(warmup),
            "--fast-warmup",
            "--seed", str(100 + idx * 17),
            "--output", str(out_file),
        ]
        print(f"\n=== [{idx}/{len(cases)}] {case['name']} (isl={case['isl']} osl={case['osl']} pr={case['pr']} hr={case['hr']} c={c} n={n}) ===", flush=True)
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            print(f"ERROR: case {case['name']} failed rc={proc.returncode}", flush=True)
            summary_rows.append({"case": case["name"], "status": "failed", "rc": proc.returncode})
            continue
        data = json.loads(out_file.read_text())
        data["case"] = case["name"]
        summary_rows.append(data)
        print(
            f"  -> out={data['output_tok_s']} tok/s ({data['output_tok_s_per_chip']}/chip) | "
            f"in={data['input_tok_s']} tok/s | TTFT p50={data['ttft_ms']['p50']}ms | "
            f"TPOT p50={data['tpot_ms']['p50']}ms | pc_hit={data['server_prefix_cache_hit_rate']}",
            flush=True,
        )

    combined = {
        "label": args.label,
        "suite": args.suite,
        "engine": args.engine,
        "model": args.model,
        "num_chips": args.num_chips,
        "elapsed_s": round(time.time() - t_all, 2),
        "cases": summary_rows,
    }
    (args.out_dir / "suite_summary.json").write_text(json.dumps(combined, indent=2) + "\n")
    print(f"\n=== SUITE DONE ({args.label}/{args.suite}) in {combined['elapsed_s']}s -> {args.out_dir}/suite_summary.json ===", flush=True)


if __name__ == "__main__":
    main()
