#!/usr/bin/env python3
"""Unified TorchTPU serving benchmark client for vLLM-TorchTPU and SGLang-TorchTPU.

Measures TTFT, TPOT, ITL, E2E latency, and input/output/total throughput over
OpenAI-compatible streaming endpoints with controlled ISL, OSL, concurrency,
shared prefix length / cache hit rate, and optional Prometheus /metrics deltas.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

import aiohttp

VOCAB_WORDS = [
    "system", "architecture", "tensor", "matrix", "kernel", "memory", "bandwidth",
    "latency", "throughput", "pipeline", "scheduler", "compiler", "graph", "cache",
    "attention", "sparse", "linear", "expert", "routing", "dispatch", "combine",
    "sharding", "topology", "network", "compute", "vector", "scalar", "register",
    "buffer", "stream", "block", "chunk", "token", "sequence", "context", "window",
    "prefix", "suffix", "decode", "prefill", "batch", "queue", "worker", "cluster",
    "device", "host", "slice", "fabric", "collective", "reduce", "gather", "scatter",
    "quantize", "precision", "float", "exponent", "mantissa", "scale", "norm", "gate",
    "residual", "projection", "embedding", "layer", "module", "engine", "runtime",
    "profile", "trace", "metric", "sample", "median", "tail", "variance", "baseline",
    "signal", "channel", "packet", "frame", "index", "table", "lookup", "hash",
    "tree", "radix", "bucket", "partition", "offset", "stride", "alignment", "padding",
    "fusion", "tiling", "loop", "unroll", "prefetch", "overlap", "barrier", "sync",
    "clock", "cycle", "throughput", "capacity", "headroom", "utilization", "efficiency",
    "gradient", "weight", "activation", "state", "recurrence", "convolution", "delta",
    "softmax", "sigmoid", "silu", "rotary", "position", "query", "key", "value",
    "score", "mask", "causal", "hybrid", "draft", "verify", "accept", "reject",
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def generate_token_text(target_tokens: int, seed: int, tokenizer: Any | None = None) -> str:
    rng = random.Random(seed)
    if tokenizer is not None:
        # Generate a deterministic stream of words and trim/pad to exact token count.
        words = [rng.choice(VOCAB_WORDS) for _ in range(max(16, int(target_tokens * 1.15) + 32))]
        text = " ".join(words)
        ids = tokenizer.encode(text, add_special_tokens=False)
        while len(ids) < target_tokens:
            extra = " ".join(rng.choice(VOCAB_WORDS) for _ in range(max(16, target_tokens - len(ids) + 16)))
            ids.extend(tokenizer.encode(" " + extra, add_special_tokens=False))
        ids = ids[:target_tokens]
        return tokenizer.decode(ids, skip_special_tokens=True)
    # Fallback without tokenizer (~1.05 tokens per space-separated common word).
    n_words = max(1, int(target_tokens / 1.05))
    return " ".join(rng.choice(VOCAB_WORDS) for _ in range(n_words))


def scrape_metrics(base_url: str) -> dict[str, float]:
    url = f"{base_url.rstrip('/')}/metrics"
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return out
    patterns = (
        "prefix_cache_hits",
        "prefix_cache_queries",
        "external_prefix_cache_hits",
        "external_prefix_cache_queries",
        "spec_decode_num_draft_tokens",
        "spec_decode_num_accepted_tokens",
        "spec_decode_num_drafts",
        "num_preemptions",
        "kv_cache_usage_perc",
        "cache_hit_rate",
        "prompt_tokens_total",
        "generation_tokens_total",
    )
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        if not any(pat in line for pat in patterns):
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+(?:\{[^}]*\})?)\s+([0-9eE.+-]+)$", line.strip())
        if m:
            key = m.group(1).split("{")[0]
            try:
                val = float(m.group(2))
            except ValueError:
                continue
            out[key] = out.get(key, 0.0) + val
    return out


async def send_one_request(
    session: aiohttp.ClientSession,
    endpoint_url: str,
    api_mode: str,
    model: str,
    prompt: str,
    output_tokens: int,
    ignore_eos: bool,
    timeout_s: float,
    req_idx: int,
) -> dict[str, Any]:
    if api_mode == "completions":
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": output_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if ignore_eos:
            payload["ignore_eos"] = True
    else:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": output_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if ignore_eos:
            payload["ignore_eos"] = True

    t0 = time.perf_counter()
    ttft_s: float | None = None
    last_tok_t: float | None = None
    itls_ms: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    text_chunks: list[str] = []
    chunk_events = 0
    error: str | None = None

    try:
        async with session.post(
            endpoint_url,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {
                    "req_idx": req_idx,
                    "ok": False,
                    "error": f"HTTP {resp.status}: {body[:300]}",
                }
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                usage = ev.get("usage")
                if usage:
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                choices = ev.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if api_mode == "completions":
                        piece = c0.get("text") or ""
                    else:
                        delta = c0.get("delta") or {}
                        piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        now = time.perf_counter()
                        if ttft_s is None:
                            ttft_s = now - t0
                        elif last_tok_t is not None:
                            itls_ms.append((now - last_tok_t) * 1000.0)
                        last_tok_t = now
                        chunk_events += 1
                        if len("".join(text_chunks)) < 240:
                            text_chunks.append(piece)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    total_s = time.perf_counter() - t0
    if error:
        return {"req_idx": req_idx, "ok": False, "error": error}

    if ttft_s is None:
        ttft_s = total_s
    comp_toks = max(completion_tokens, chunk_events, 1)
    decode_s = max(total_s - ttft_s, 1e-6)
    tpot_ms = (decode_s * 1000.0) / max(comp_toks - 1, 1)

    return {
        "req_idx": req_idx,
        "ok": True,
        "ttft_ms": ttft_s * 1000.0,
        "tpot_ms": tpot_ms,
        "e2e_ms": total_s * 1000.0,
        "itls_ms": itls_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_toks,
        "sample_text": "".join(text_chunks)[:200],
    }


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    endpoint_url = (
        f"{args.base_url.rstrip('/')}/v1/completions"
        if args.api_mode == "completions"
        else f"{args.base_url.rstrip('/')}/v1/chat/completions"
    )

    # Determine prefix length (in tokens)
    if args.prefix_tokens is not None:
        prefix_tokens = min(args.prefix_tokens, max(0, args.input_tokens - 16))
    else:
        prefix_tokens = int(round(args.input_tokens * args.prefix_ratio))
        if args.prefix_ratio > 0:
            prefix_tokens = min(prefix_tokens, max(0, args.input_tokens - 16))
    suffix_tokens = max(16, args.input_tokens - prefix_tokens)

    # Build deterministic prompt bank:
    # - Warmup prompts populate the shared prefix group(s) when prefix_tokens > 0.
    # - In the timed run, `hit_request_rate` fraction of requests use a shared prefix + unique suffix,
    #   and the remaining `1 - hit_request_rate` requests are completely unique cold prompts.
    prefix_pool = [
        generate_token_text(prefix_tokens, seed=args.seed + 1000 + g, tokenizer=tokenizer)
        for g in range(max(1, args.num_prefix_groups))
    ] if prefix_tokens > 0 else []

    timed_prompts: list[str] = []
    num_hit_reqs = int(round(args.num_requests * args.hit_request_rate)) if prefix_tokens > 0 else 0
    for i in range(args.num_requests):
        if i < num_hit_reqs and prefix_pool:
            shared = prefix_pool[i % len(prefix_pool)]
            uniq = generate_token_text(suffix_tokens, seed=args.seed + 50000 + i, tokenizer=tokenizer)
            timed_prompts.append(f"{shared}\n[Query #{i}] {uniq}")
        else:
            timed_prompts.append(
                f"[Cold #{i}] " + generate_token_text(args.input_tokens, seed=args.seed + 90000 + i, tokenizer=tokenizer)
            )

    # Shuffle order deterministically so hits & misses are interleaved realistically.
    rng = random.Random(args.seed + 7)
    rng.shuffle(timed_prompts)

    connector = aiohttp.TCPConnector(limit=max(args.concurrency * 2, 64))
    async with aiohttp.ClientSession(connector=connector) as session:
        # Warmup: compile shapes and (if prefix_tokens > 0) populate shared prefix cache
        warmup_prompts: list[str] = []
        if prefix_pool and args.warmup_requests > 0:
            for g, shared in enumerate(prefix_pool):
                uniq = generate_token_text(suffix_tokens, seed=args.seed + 20000 + g, tokenizer=tokenizer)
                warmup_prompts.append(f"{shared}\n[Warmup #{g}] {uniq}")
        while len(warmup_prompts) < args.warmup_requests:
            idx = len(warmup_prompts)
            warmup_prompts.append(
                f"[WarmupCold #{idx}] "
                + generate_token_text(args.input_tokens, seed=args.seed + 30000 + idx, tokenizer=tokenizer)
            )

        if warmup_prompts:
            for idx, wp in enumerate(warmup_prompts):
                wres = await send_one_request(
                    session,
                    endpoint_url,
                    args.api_mode,
                    args.model,
                    wp,
                    min(args.output_tokens, 32) if args.fast_warmup else args.output_tokens,
                    args.ignore_eos,
                    args.timeout_s,
                    req_idx=-1 - idx,
                )
                if not wres["ok"]:
                    raise RuntimeError(f"Warmup request {idx} failed: {wres['error']}")

        metrics_before = scrape_metrics(args.base_url)

        sem = asyncio.Semaphore(args.concurrency)

        async def bounded_send(idx: int, prompt: str) -> dict[str, Any]:
            async with sem:
                return await send_one_request(
                    session,
                    endpoint_url,
                    args.api_mode,
                    args.model,
                    prompt,
                    args.output_tokens,
                    args.ignore_eos,
                    args.timeout_s,
                    req_idx=idx,
                )

        wall0 = time.perf_counter()
        results = await asyncio.gather(*(bounded_send(i, p) for i, p in enumerate(timed_prompts)))
        wall_s = time.perf_counter() - wall0

        metrics_after = scrape_metrics(args.base_url)

    ok_res = [r for r in results if r["ok"]]
    err_res = [r for r in results if not r["ok"]]

    ttfts = [r["ttft_ms"] for r in ok_res]
    tpots = [r["tpot_ms"] for r in ok_res]
    e2es = [r["e2e_ms"] for r in ok_res]
    all_itls = [x for r in ok_res for x in r["itls_ms"]]
    total_in = sum(r["prompt_tokens"] for r in ok_res)
    total_out = sum(r["completion_tokens"] for r in ok_res)

    metrics_delta: dict[str, float] = {}
    for k, v_after in metrics_after.items():
        if k in metrics_before:
            metrics_delta[k] = round(v_after - metrics_before[k], 4)
        else:
            metrics_delta[k] = round(v_after, 4)

    # Derived server-side prefix cache hit ratio from Prometheus counters if present
    pc_hit_rate_measured = None
    for hits_k, queries_k in (
        ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
        ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries"),
    ):
        if hits_k in metrics_delta and queries_k in metrics_delta and metrics_delta[queries_k] > 0:
            pc_hit_rate_measured = round(metrics_delta[hits_k] / metrics_delta[queries_k], 4)
            break

    spec_accept_rate = None
    if (
        metrics_delta.get("vllm:spec_decode_num_draft_tokens_total", 0) > 0
        and "vllm:spec_decode_num_accepted_tokens_total" in metrics_delta
    ):
        spec_accept_rate = round(
            metrics_delta["vllm:spec_decode_num_accepted_tokens_total"]
            / metrics_delta["vllm:spec_decode_num_draft_tokens_total"],
            4,
        )

    tpot_p50 = percentile(tpots, 50)
    summary: dict[str, Any] = {
        "label": args.label,
        "engine": args.engine,
        "model": args.model,
        "num_chips": args.num_chips,
        "api_mode": args.api_mode,
        "input_tokens_target": args.input_tokens,
        "input_tokens_actual_mean": round(statistics.mean([r["prompt_tokens"] for r in ok_res]), 1) if ok_res else 0.0,
        "output_tokens_target": args.output_tokens,
        "output_tokens_actual_mean": round(statistics.mean([r["completion_tokens"] for r in ok_res]), 1) if ok_res else 0.0,
        "prefix_tokens": prefix_tokens,
        "prefix_ratio": round(prefix_tokens / max(args.input_tokens, 1), 4),
        "hit_request_rate": args.hit_request_rate if prefix_tokens > 0 else 0.0,
        "num_prefix_groups": args.num_prefix_groups if prefix_tokens > 0 else 0,
        "ignore_eos": args.ignore_eos,
        "concurrency": args.concurrency,
        "num_requests": args.num_requests,
        "completed_requests": len(ok_res),
        "failed_requests": len(err_res),
        "wall_time_s": round(wall_s, 3),
        "req_per_s": round(len(ok_res) / max(wall_s, 1e-6), 3),
        "input_tok_s": round(total_in / max(wall_s, 1e-6), 2),
        "output_tok_s": round(total_out / max(wall_s, 1e-6), 2),
        "total_tok_s": round((total_in + total_out) / max(wall_s, 1e-6), 2),
        "output_tok_s_per_chip": round((total_out / max(wall_s, 1e-6)) / max(args.num_chips, 1), 2),
        "output_tok_s_per_user": round(1000.0 / tpot_p50, 2) if tpot_p50 > 0 else 0.0,
        "ttft_ms": {
            "p50": round(percentile(ttfts, 50), 2),
            "p90": round(percentile(ttfts, 90), 2),
            "p99": round(percentile(ttfts, 99), 2),
            "mean": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
            "min": round(min(ttfts), 2) if ttfts else 0.0,
            "max": round(max(ttfts), 2) if ttfts else 0.0,
        },
        "tpot_ms": {
            "p50": round(tpot_p50, 2),
            "p90": round(percentile(tpots, 90), 2),
            "p99": round(percentile(tpots, 99), 2),
            "mean": round(statistics.mean(tpots), 2) if tpots else 0.0,
        },
        "itl_ms": {
            "p50": round(percentile(all_itls, 50), 2),
            "p90": round(percentile(all_itls, 90), 2),
            "p99": round(percentile(all_itls, 99), 2),
            "mean": round(statistics.mean(all_itls), 2) if all_itls else 0.0,
        },
        "e2e_ms": {
            "p50": round(percentile(e2es, 50), 2),
            "p90": round(percentile(e2es, 90), 2),
            "p99": round(percentile(e2es, 99), 2),
            "mean": round(statistics.mean(e2es), 2) if e2es else 0.0,
        },
        "server_prefix_cache_hit_rate": pc_hit_rate_measured,
        "server_spec_accept_rate": spec_accept_rate,
        "server_metrics_delta": metrics_delta,
        "sample_outputs": [r["sample_text"] for r in ok_res[:2]],
        "errors": [r["error"] for r in err_res[:5]],
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark vLLM-TorchTPU / SGLang-TorchTPU serving.")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--engine", default="vllm-torchtpu")
    p.add_argument("--label", default="baseline")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default=None, help="Path or HF ID for exact token-length prompt generation")
    p.add_argument("--num-chips", type=int, default=16)
    p.add_argument("--api-mode", choices=["completions", "chat"], default="completions")
    p.add_argument("--input-tokens", type=int, default=1024)
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--prefix-tokens", type=int, default=None, help="Explicit shared prefix length in tokens")
    p.add_argument("--prefix-ratio", type=float, default=0.0, help="Fraction of input_tokens shared across requests")
    p.add_argument("--hit-request-rate", type=float, default=1.0, help="Fraction of requests using a shared prefix")
    p.add_argument("--num-prefix-groups", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--num-requests", type=int, default=32)
    p.add_argument("--warmup-requests", type=int, default=2)
    p.add_argument("--fast-warmup", action="store_true")
    p.add_argument("--ignore-eos", action="store_true", default=True)
    p.add_argument("--respect-eos", dest="ignore_eos", action="store_false")
    p.add_argument("--timeout-s", type=float, default=600.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    res = asyncio.run(run_benchmark(args))
    print(json.dumps(res, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
