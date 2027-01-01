#!/usr/bin/env python3
"""Verifies Qwen4-35B-A3B checkpoint schema and real Layer-0 Hyper-Connection
submodule parity (eager PyTorch vs. custom VMEM Pallas kernels) on a single TPU chip.

Usage (on a TPU host with the Hugging Face checkpoint mounted):
  TPU_WORKER_HOSTNAMES=localhost TPU_HOST_BOUNDS=1,1,1 TPU_VISIBLE_CHIPS=0 \
    python3 training/scripts/test_hf_checkpoint_parity.py \
      --hf-dir /models/models/Qwen/Qwen4-35B-A3B \
      --output results/v7x-8/training/parity/hf_checkpoint_parity.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch

from torchtitan.experiments.tpu.qwen4.modules import GatedResidual


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
  af = a.detach().cpu().to(torch.float64)
  bf = b.detach().cpu().to(torch.float64)
  return float((af - bf).norm().item() / (bf.norm().item() + 1e-12))


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--hf-dir", required=True)
  ap.add_argument("--output", required=True)
  args = ap.parse_args()

  hf_dir = Path(args.hf_dir)
  cfg = json.loads((hf_dir / "config.json").read_text())
  text_cfg = cfg.get("text_config", cfg)
  idx = json.loads((hf_dir / "model.safetensors.index.json").read_text())
  wmap = idx["weight_map"]
  hc_keys = sorted(k for k in wmap if "hyper_connection" in k)

  prefix = "model.language_model.layers.0.attn_hyper_connection."
  needed = {
      "w_norm": prefix + "hc_norm.weight",
      "w_down": prefix + "input_mix_weight_down.weight",
      "w_up": prefix + "input_mix_weight_up.weight",
      "w_inject": prefix + "block_inject_weight.weight",
  }
  loaded = {}
  for name, key in needed.items():
    with safe_open(hf_dir / wmap[key], framework="pt", device="cpu") as f:
      loaded[name] = f.get_tensor(key)

  dev = torch.device("tpu")
  torch.manual_seed(0)
  B, T, S, D, R = 1, 2048, 4, 2048, 256
  x_cpu = torch.randn(B, T, S * D, dtype=torch.bfloat16) * 0.5

  def _build(use_pallas: bool) -> GatedResidual:
    m = GatedResidual.Config(
        dim=D, num_streams=S, hc_rank=R, use_combine=True, use_pallas_hc=use_pallas
    ).build()
    m = m.to(device=dev, dtype=torch.bfloat16)
    m.hc_norm = m.hc_norm.to(dtype=torch.float32)
    with torch.no_grad():
      m.hc_norm.weight.copy_(loaded["w_norm"].float().to(dev))
      m.input_mix_weight_down.weight.copy_(loaded["w_down"].to(torch.bfloat16).to(dev))
      m.input_mix_weight_up.weight.copy_(loaded["w_up"].to(torch.bfloat16).to(dev))
      m.block_inject_weight.weight.copy_(loaded["w_inject"].to(torch.bfloat16).to(dev))
    return m

  m_eager = _build(False)
  m_pallas = _build(True)

  x_e = x_cpu.to(dev).detach().requires_grad_(True)
  mixed_e, _, write_e = m_eager(x_e)
  loss_e = (mixed_e.float().pow(2).mean() + write_e.float().pow(2).mean())
  loss_e.backward()

  x_p = x_cpu.to(dev).detach().requires_grad_(True)
  mixed_p, _, write_p = m_pallas(x_p)
  loss_p = (mixed_p.float().pow(2).mean() + write_p.float().pow(2).mean())
  loss_p.backward()
  torch.accelerator.synchronize()

  out = {
      "arch_check": {
          "hf_model_dir": str(hf_dir),
          "hf_hidden_size": text_cfg["hidden_size"],
          "tt_dim": D,
          "hf_num_hidden_layers": text_cfg["num_hidden_layers"],
          "tt_n_layers": 40,
          "hf_vocab_size": text_cfg["vocab_size"],
          "tt_vocab_size": 248320,
          "hf_num_experts": text_cfg["num_experts"],
          "hf_num_experts_per_tok": text_cfg["num_experts_per_tok"],
          "hf_num_streams": text_cfg.get("hyper_connection_num_streams", 4),
          "hf_hc_keys_sample": hc_keys[:10],
          "total_hf_tensors": len(wmap),
      },
      "real_hf_weight_hc_parity": {
          "hc_prefix_found": prefix,
          "shapes": {k: list(loaded[k].shape) for k in ("w_norm", "w_down", "w_up", "w_inject")},
          "use_combine": True,
          "fwd_mixed_rel_l2": _rel_l2(mixed_p, mixed_e),
          "dx_rel_l2": _rel_l2(x_p.grad, x_e.grad),
          "dw_up_rel_l2": _rel_l2(m_pallas.input_mix_weight_up.weight.grad, m_eager.input_mix_weight_up.weight.grad),
          "dw_down_rel_l2": _rel_l2(m_pallas.input_mix_weight_down.weight.grad, m_eager.input_mix_weight_down.weight.grad),
          "dw_norm_rel_l2": _rel_l2(m_pallas.hc_norm.weight.grad, m_eager.hc_norm.weight.grad),
          "loss_eager": float(loss_e.item()),
          "loss_pallas": float(loss_p.item()),
      },
  }
  Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
  print(json.dumps(out, indent=2))


if __name__ == "__main__":
  main()
