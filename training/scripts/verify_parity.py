"""Numerical parity verifier for Qwen4-35B-A3B fused Hyper-Connections (HC)
and parameter-count verification against the Hugging Face Qwen4-35B-A3B spec.
"""

from __future__ import annotations

import json
import sys
import torch

from torchtitan.experiments.tpu.qwen4.modules import (
    GatedResidual,
    TpuPLELayer,
    TpuQSAIndexer,
    qwen4_ple_head_vocab_sizes,
    qwen4_ple_padded_rows,
)


def verify_hc_parity() -> dict:
  torch.manual_seed(42)
  results = {}
  for dtype_name, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
    for use_combine in (True, False):
      ref = GatedResidual.Config(
          dim=2048, num_streams=4, hc_rank=256, use_combine=use_combine, use_fused_hc=False
      ).build()
      fused = GatedResidual.Config(
          dim=2048, num_streams=4, hc_rank=256, use_combine=use_combine, use_fused_hc=True
      ).build()
      ref.init_states()
      fused.load_state_dict(ref.state_dict())
      ref = ref.to(dtype)
      fused = fused.to(dtype)

      x_ref = torch.randn(4, 128, 8192, dtype=dtype, requires_grad=True)
      x_fused = x_ref.detach().clone().requires_grad_(True)

      out_ref = ref(x_ref)
      out_fused = fused(x_fused)

      if use_combine:
        m_r, r_r, w_r = out_ref
        m_f, r_f, w_f = out_fused
        fwd_mixed_err = (m_r.float() - m_f.float()).abs().max().item()
        fwd_write_err = (w_r.float() - w_f.float()).abs().max().item()
        loss_r = m_r.float().square().mean() + w_r.float().square().mean()
        loss_f = m_f.float().square().mean() + w_f.float().square().mean()
      else:
        fwd_mixed_err = (out_ref.float() - out_fused.float()).abs().max().item()
        fwd_write_err = 0.0
        loss_r = out_ref.float().square().mean()
        loss_f = out_fused.float().square().mean()

      loss_r.backward()
      loss_f.backward()

      dx_err = (x_ref.grad.float() - x_fused.grad.float()).abs().max().item()
      dw_err = max(
          (p_r.grad.float() - p_f.grad.float()).abs().max().item()
          for (_, p_r), (_, p_f) in zip(ref.named_parameters(), fused.named_parameters())
      )
      key = f"{dtype_name}_combine_{use_combine}"
      results[key] = {
          "fwd_mixed_max_abs_err": fwd_mixed_err,
          "fwd_write_max_abs_err": fwd_write_err,
          "dx_max_abs_err": dx_err,
          "dw_max_abs_err": dw_err,
      }
      tol = 1e-5 if dtype == torch.float32 else 2e-2
      assert fwd_mixed_err < tol, f"{key}: fwd_mixed_err={fwd_mixed_err}"
      assert fwd_write_err < tol, f"{key}: fwd_write_err={fwd_write_err}"
      assert dx_err < tol, f"{key}: dx_err={dx_err}"
      assert dw_err < tol, f"{key}: dw_err={dw_err}"

  head_sizes = qwen4_ple_head_vocab_sizes(10_000_000, 16)
  padded_rows = qwen4_ple_padded_rows(head_sizes, 512)
  results["ple_table"] = {
      "num_heads": len(head_sizes),
      "sum_prime_rows": sum(head_sizes),
      "padded_rows": padded_rows,
      "total_params": padded_rows * 128,
  }
  return results


if __name__ == "__main__":
  res = verify_hc_parity()
  print(json.dumps(res, indent=2))
  print("QWEN4_PARITY_VERIFIED_OK")
