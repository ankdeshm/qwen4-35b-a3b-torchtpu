"""TPU GraphTrainer integration for Qwen4-35B-A3B."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch.nn as nn
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.activation_checkpoint import ActivationCheckpointingConfig
from torchtitan.experiments.graph_trainer.common_utils import (
    annotate_module_fqns,
    annotate_moe_ep_regions,
)
from torchtitan.experiments.graph_trainer.compile import apply_compile
from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
from torchtitan.experiments.tpu import qwen4 as tpu_qwen4
from torchtitan.experiments.tpu.graph_trainer.qwen3_5 import (
    annotate_expert_unshard_fqns,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    configure_simple_fsdp_shard_dims,
)
from torchtitan.experiments.tpu.qwen3_5.infra.parallelize import (
    apply_qwen3_5_simple_fsdp,
)
from torchtitan.experiments.tpu.qwen4.modules import TpuQwen4Model
from torchtitan.models.common.moe import configure_moe_aux_loss_reduction


class TpuGraphTrainerQwen4Model(TpuQwen4Model):
  """TpuQwen4Model wired for TPU GraphTrainer (SimpleFSDP + EP + graph_split)."""

  @dataclass(kw_only=True, slots=True)
  class Config(TpuQwen4Model.Config):
    pass

  def parallelize(
      self,
      *,
      parallelism_context: ParallelismContext,
      training: TrainingConfig,
      parallelism: ParallelismConfig,
      compile_config: GraphTrainerCompileConfig,
      ac_config: ActivationCheckpointingConfig | None = None,
      dump_folder: str,
      skip_dp: bool = False,
  ) -> nn.Module:
    if skip_dp:
      raise ValueError("GraphTrainer models do not support skip_dp=True.")
    assert parallelism_context is not None
    return parallelize_qwen4(
        self,
        parallelism_context=parallelism_context,
        training=training,
        parallelism=parallelism,
        compile_config=compile_config,
        ac_config=ac_config,  # type: ignore[arg-type]
        dump_folder=dump_folder,
    )

  def pipeline(self, **kwargs):
    raise NotImplementedError("TPU GraphTrainer Qwen4 does not support TP/PP.")


def parallelize_qwen4(
    model: TpuQwen4Model,
    *,
    parallelism_context: ParallelismContext,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: GraphTrainerCompileConfig,
    ac_config: ActivationCheckpointingConfig,
    dump_folder: str,
) -> nn.Module:
  del ac_config
  assert parallelism_context is not None
  if parallelism_context.tp_enabled or parallelism_context.pp_enabled:
    raise NotImplementedError("TPU GraphTrainer Qwen4 does not support TP/PP.")

  # Bind the row-sharded 20.48B PLE table to the DP shard group BEFORE
  # SimpleFSDP wraps backbone layers (ple_table lives outside model.layers so
  # SimpleFSDP never all-gathers it).
  if model.ple_table is not None:
    dp_mesh = parallelism_context.get_mesh("dp_shard")
    if dp_mesh is not None and dp_mesh.size() == model.ple_table.num_shards:
      model.ple_table.set_row_group(dp_mesh.get_group())

  if any(layer.moe is not None for layer in model.config.layers):
    annotate_moe_ep_regions()
  annotate_module_fqns(model)
  annotate_expert_unshard_fqns(model)

  model._parallelize(parallelism_context)

  configure_moe_aux_loss_reduction(model, parallelism_context)
  configure_simple_fsdp_shard_dims(model, parallelism_context)
  saved_ple_table = None
  if getattr(model, "exclude_ple_from_fsdp", False) and model.ple_table is not None:
    saved_ple_table = model.ple_table
    model.ple_table = None
  model = apply_qwen3_5_simple_fsdp(
      model, parallelism_context=parallelism_context, training=training
  )  # pyrefly: ignore[bad-assignment]
  if saved_ple_table is not None:
    model.ple_table = saved_ple_table

  model = apply_compile(
      model,
      compile_config=compile_config,
      parallelism=parallelism,
      parallelism_context=parallelism_context,
      dump_folder=dump_folder,
  )
  return model


def model_registry(flavor: str = "35B-A3B") -> TpuGraphTrainerQwen4Model.Config:
  base = tpu_qwen4.model_registry(flavor)
  return TpuGraphTrainerQwen4Model.Config(
      **{f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
  )


model_registry._model_config_cls = TpuGraphTrainerQwen4Model.Config  # type: ignore[attr-defined]
