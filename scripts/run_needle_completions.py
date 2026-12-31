#!/usr/bin/env python3
"""Long-context Needle-in-a-Haystack evaluation (32K-120K) via /v1/completions."""

import argparse
import json
import time
import urllib.request


def run_case(
    base_url: str,
    model: str,
    target_tokens: int,
    passkey: str,
    depth: float = 0.5,
    timeout_s: int = 600,
) -> dict:
    sentence = (
        "The telemetry archive records periodic atmospheric pressure and wind "
        "velocity measurements across coastal observation stations. "
    )
    est_tokens_per_sent = 18.0
    total_sents = max(10, int((target_tokens - 256) / est_tokens_per_sent))
    insert_at = int(total_sents * depth)
    needle = (
        f"\nIMPORTANT RECORD: The secret verification passkey for this document "
        f"is {passkey}. Remember this exact code.\n"
    )
    prompt = (
        "Read the archive below and answer with ONLY the exact verification passkey.\n\n"
        f"{sentence * insert_at}{needle}{sentence * (total_sents - insert_at)}\n\n"
        "Question: What is the exact secret verification passkey stated in the archive above?\n"
        "Answer (exact passkey only):"
    )
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": 64,
    }
    url = base_url.rstrip("/") + "/v1/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0
    text = (data["choices"][0].get("text") or "").strip()
    usage = data.get("usage", {})
    passed = passkey in text
    return {
        "target_tokens": target_tokens,
        "actual_prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "depth": depth,
        "passkey": passkey,
        "response": text,
        "passed": passed,
        "latency_s": round(elapsed_s, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lengths", default="32768,65536,98304,122880")
    ap.add_argument("--timeout-s", type=int, default=600)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    passkeys = [
        "ALPHA-7492-DELTA",
        "ORBIT-3816-QUARTZ",
        "COBALT-9204-PRISM",
        "ZENITH-5631-VECTOR",
    ]
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    results = []
    for i, target in enumerate(lengths):
        r = run_case(args.base_url, args.model, target, passkeys[i % len(passkeys)], timeout_s=args.timeout_s)
        print(
            f"[needle target={target}] prompt_toks={r['actual_prompt_tokens']} "
            f"passed={r['passed']} lat={r['latency_s']}s resp={r['response']!r}",
            flush=True,
        )
        results.append(r)

    passed_n = sum(1 for r in results if r["passed"])
    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "passed": passed_n,
        "total": len(results),
        "pass_rate": round(passed_n / max(1, len(results)), 4),
        "cases": results,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"NEEDLE SUMMARY: {passed_n}/{len(results)} ({summary['pass_rate']:.2%})", flush=True)


if __name__ == "__main__":
    main()
