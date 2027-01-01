"""Standalone numerical parity & timing harness for Qwen4 Pallas HC kernels.

Verifies `hc_grouped_rmsnorm` and `hc_gated_up_mix` (forward + backward across
all inputs and weights) against float32 reference PyTorch implementations on
TPU v7x with exact Qwen4-35B-A3B shapes (T=16384, S=4, D=2048, C=8192, R=256).
"""

from __future__ import annotations

import json
import time
import torch
import torch.nn.functional as F

from torchtitan.experiments.tpu.kernels.hc_pallas import (
    _native_hc_gated_up_mix,
    _native_hc_grouped_rmsnorm,
    hc_gated_up_mix,
    hc_grouped_rmsnorm,
)


def _check(name: str, a: torch.Tensor, b: torch.Tensor) -> dict:
  af = a.detach().cpu().to(torch.float64)
  bf = b.detach().cpu().to(torch.float64)
  diff = (af - bf).abs()
  max_abs = float(diff.max().item())
  mean_abs = float(diff.mean().item())
  rel = float(diff.norm().item() / (bf.norm().item() + 1e-12))
  cos = float(F.cosine_similarity(af.reshape(-1), bf.reshape(-1), dim=0).item())
  return {
      "name": name,
      "max_abs": max_abs,
      "mean_abs": mean_abs,
      "rel_l2": rel,
      "cosine": cos,
  }


def main():
  dev = torch.device("tpu")
  torch.manual_seed(42)
  T, S, D, R = 16384, 4, 2048, 256
  C = S * D
  eps = 1e-6

  results = {"device": str(dev), "shape": {"T": T, "S": S, "D": D, "R": R}}

  # 1. Test hc_grouped_rmsnorm (bf16 on TPU vs fp32 reference on CPU)
  x_cpu = torch.randn(T, C, dtype=torch.bfloat16) * 0.5
  w_cpu = torch.randn(C, dtype=torch.float32) * 0.05
  dy_cpu = torch.randn(T, C, dtype=torch.bfloat16) * 0.5

  x_ref = x_cpu.clone().detach().requires_grad_(True)
  w_ref = w_cpu.clone().detach().requires_grad_(True)
  y_ref = _native_hc_grouped_rmsnorm(x_ref, w_ref, S, eps)
  y_ref.backward(dy_cpu)

  x_tpu = x_cpu.to(dev).detach().requires_grad_(True)
  w_tpu = w_cpu.to(dev).detach().requires_grad_(True)
  y_tpu = hc_grouped_rmsnorm(x_tpu, w_tpu, S, eps)
  y_tpu.backward(dy_cpu.to(dev))
  torch.accelerator.synchronize()

  results["hc_grouped_rmsnorm"] = [
      _check("y", y_tpu, y_ref),
      _check("dx", x_tpu.grad, x_ref.grad),
      _check("dw", w_tpu.grad, w_ref.grad),
  ]

  # 2. Test hc_gated_up_mix (bf16 on TPU vs reference on CPU)
  xn_cpu = torch.randn(T, C, dtype=torch.bfloat16) * 0.5
  mix_cpu = torch.randn(T, R, dtype=torch.bfloat16) * 0.5
  wup_cpu = torch.randn(C, R, dtype=torch.bfloat16) * 0.02
  dy2_cpu = torch.randn(T, D, dtype=torch.bfloat16) * 0.5

  xn_ref = xn_cpu.float().clone().detach().requires_grad_(True)
  mix_ref = mix_cpu.float().clone().detach().requires_grad_(True)
  wup_ref = wup_cpu.float().clone().detach().requires_grad_(True)
  y2_ref = _native_hc_gated_up_mix(xn_ref, mix_ref, wup_ref, S)
  y2_ref.backward(dy2_cpu.float())

  xn_tpu = xn_cpu.to(dev).detach().requires_grad_(True)
  mix_tpu = mix_cpu.to(dev).detach().requires_grad_(True)
  wup_tpu = wup_cpu.to(dev).detach().requires_grad_(True)
  y2_tpu = hc_gated_up_mix(xn_tpu, mix_tpu, wup_tpu, S)
  y2_tpu.backward(dy2_cpu.to(dev))
  torch.accelerator.synchronize()

  results["hc_gated_up_mix"] = [
      _check("y", y2_tpu, y2_ref),
      _check("dx_norm", xn_tpu.grad, xn_ref.grad),
      _check("dmix", mix_tpu.grad, mix_ref.grad),
      _check("dw_up", wup_tpu.grad, wup_ref.grad),
  ]

  # 3. Standalone TPU v7x timing microbenchmark (fwd+bwd, 20 iters after 5 warmup)
  dy_tpu = dy_cpu.to(dev)
  dy2_tpu = dy2_cpu.to(dev)

  def bench(fn, iters=20):
    for _ in range(5):
      fn()
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
      fn()
    torch.accelerator.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters

  def run_native():
    x_tpu.grad = None; w_tpu.grad = None; mix_tpu.grad = None; wup_tpu.grad = None
    xn = _native_hc_grouped_rmsnorm(x_tpu, w_tpu, S, eps)
    out = _native_hc_gated_up_mix(xn, mix_tpu, wup_tpu, S)
    out.backward(dy2_tpu)

  def run_pallas():
    x_tpu.grad = None; w_tpu.grad = None; mix_tpu.grad = None; wup_tpu.grad = None
    xn = hc_grouped_rmsnorm(x_tpu, w_tpu, S, eps)
    out = hc_gated_up_mix(xn, mix_tpu, wup_tpu, S)
    out.backward(dy2_tpu)

  t_native = bench(run_native)
  t_pallas = bench(run_pallas)
  results["microbenchmark_ms_per_call_fwd_bwd"] = {
      "native_pytorch_eager_ms": round(t_native, 3),
      "pallas_vmem_ms": round(t_pallas, 3),
      "speedup": round(t_native / t_pallas, 3),
      "projected_81_calls_saved_ms": round((t_native - t_pallas) * 81, 2),
  }

  print(json.dumps(results, indent=2))
  for k in ("hc_grouped_rmsnorm", "hc_gated_up_mix"):
    for item in results[k]:
      assert 0.999 < item["cosine"] <= 1.0 + 1e-6, f"Cosine parity failed on {k}.{item['name']}: {item}"
      assert item["rel_l2"] < 0.005, f"Rel-L2 parity failed on {k}.{item['name']}: {item}"
  print("HC_PALLAS_PARITY_OK")


if __name__ == "__main__":
  main()
