#!/usr/bin/env python3
"""Lightweight async prefix-consistent HTTP router for multi-replica serving.

Routes OpenAI /v1/completions and /v1/chat/completions requests across N
independent single-host TorchTPU vLLM/SGLang replicas using consistent hashing
on the leading prompt prefix so shared prefixes always hit the same replica's
KV/GDN/Radix prefix cache while cold requests load-balance across replicas.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from typing import Any

import aiohttp
from aiohttp import web


class PrefixRouter:
    def __init__(self, backends: list[str], prefix_chars: int = 512, mode: str = "prefix_hash") -> None:
        self.backends = [b.rstrip("/") for b in backends]
        self.prefix_chars = prefix_chars
        self.mode = mode
        self._rr = 0
        self._inflight = [0 for _ in self.backends]
        self.session: aiohttp.ClientSession | None = None

    async def start(self) -> None:
        conn = aiohttp.TCPConnector(limit=0)
        self.session = aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=900))

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()

    def _pick_backend(self, body: bytes) -> int:
        if len(self.backends) == 1:
            return 0
        if self.mode == "least_inflight":
            return min(range(len(self.backends)), key=lambda i: self._inflight[i])
        if self.mode == "round_robin":
            idx = self._rr % len(self.backends)
            self._rr += 1
            return idx
        # prefix_hash: hash leading prefix characters when prompt is long enough;
        # fall back to least_inflight if prompt is empty/unparseable.
        try:
            obj = json.loads(body)
            text = ""
            if isinstance(obj.get("prompt"), str):
                text = obj["prompt"]
            elif isinstance(obj.get("messages"), list) and obj["messages"]:
                c = obj["messages"][0].get("content", "")
                text = c if isinstance(c, str) else json.dumps(c)
            if len(text) >= 64:
                key = text[: self.prefix_chars].encode("utf-8", errors="ignore")
                h = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
                return h % len(self.backends)
        except Exception:
            pass
        return min(range(len(self.backends)), key=lambda i: self._inflight[i])

    async def handle_proxy(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        body = await request.read()
        idx = self._pick_backend(body)
        target = f"{self.backends[idx]}{request.path_qs}"
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
        self._inflight[idx] += 1
        try:
            async with self.session.request(request.method, target, data=body, headers=headers) as upstream:
                resp = web.StreamResponse(status=upstream.status)
                ct = upstream.headers.get("Content-Type")
                if ct:
                    resp.headers["Content-Type"] = ct
                resp.headers["X-Router-Backend"] = str(idx)
                await resp.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
        finally:
            self._inflight[idx] -= 1

    async def handle_broadcast(self, request: web.Request) -> web.Response:
        assert self.session is not None
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
        statuses = []
        for b in self.backends:
            try:
                async with self.session.request(request.method, f"{b}{request.path_qs}", data=body, headers=headers) as r:
                    await r.read()
                    statuses.append(r.status)
            except Exception:
                statuses.append(0)
        ok = all(200 <= s < 300 for s in statuses)
        return web.json_response({"statuses": statuses}, status=200 if ok else 502)

    async def handle_health(self, request: web.Request) -> web.Response:
        assert self.session is not None
        ok = 0
        for b in self.backends:
            try:
                async with self.session.get(f"{b}/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
                    if r.status == 200:
                        ok += 1
            except Exception:
                pass
        if ok == len(self.backends):
            return web.json_response({"status": "ok", "healthy_backends": ok, "total": len(self.backends)})
        return web.json_response({"status": "degraded", "healthy_backends": ok, "total": len(self.backends)}, status=503)

    async def handle_metrics(self, request: web.Request) -> web.Response:
        """Aggregate numeric Prometheus counters/gauges across all backends."""
        assert self.session is not None
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        for b in self.backends:
            try:
                async with self.session.get(f"{b}/metrics", timeout=aiohttp.ClientTimeout(total=5)) as r:
                    if r.status != 200:
                        continue
                    text = await r.text()
            except Exception:
                continue
            for line in text.splitlines():
                if not line or line.startswith("#"):
                    continue
                m = re.match(r"^([a-zA-Z0-9_:]+(?:\{[^}]*\})?)\s+([0-9eE.+-]+)$", line.strip())
                if not m:
                    continue
                key = m.group(1).split("{")[0]
                try:
                    val = float(m.group(2))
                except ValueError:
                    continue
                sums[key] = sums.get(key, 0.0) + val
                counts[key] = counts.get(key, 0) + 1
        lines = []
        for k, v in sorted(sums.items()):
            if "perc" in k or "rate" in k:
                v = v / max(counts[k], 1)
            lines.append(f"{k} {v}")
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--backends", required=True, help="Comma-separated backend base URLs")
    p.add_argument("--mode", choices=["prefix_hash", "least_inflight", "round_robin"], default="prefix_hash")
    p.add_argument("--prefix-chars", type=int, default=512)
    args = p.parse_args()

    router = PrefixRouter(args.backends.split(","), prefix_chars=args.prefix_chars, mode=args.mode)
    app = web.Application()
    app.on_startup.append(lambda _: router.start())
    app.on_cleanup.append(lambda _: router.close())
    app.router.add_get("/health", router.handle_health)
    app.router.add_get("/metrics", router.handle_metrics)
    app.router.add_post("/flush_cache", router.handle_broadcast)
    app.router.add_post("/reset_prefix_cache", router.handle_broadcast)
    app.router.add_route("*", "/{path:.*}", router.handle_proxy)
    web.run_app(app, host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
