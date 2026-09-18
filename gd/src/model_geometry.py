import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.distributed
from torch.cuda.amp import autocast

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from src.model import (
        CODI,
        DataArguments,
        ModelArguments,
        TrainingArguments,
        dedup_trailing_pads,
    )
except ImportError:
    from gd.src.model import (
        CODI,
        DataArguments,
        ModelArguments,
        TrainingArguments,
        dedup_trailing_pads,
    )

from reasoning_geometry import GeometryConfig, SegmentPooler

try:
    from src.geometry_core import (
        build_teacher_segment_states,
        compute_codi_geometry_auxiliary,
    )
    from src.distill_chain import (
        aggregate_layerwise_losses,
        compute_chain_difference_loss,
        parse_normalized_layer_weights,
    )
except ImportError:
    from gd.src.geometry_core import (
        build_teacher_segment_states,
        compute_codi_geometry_auxiliary,
    )
    from gd.src.distill_chain import (
        aggregate_layerwise_losses,
        compute_chain_difference_loss,
        parse_normalized_layer_weights,
    )


@dataclass
class GeometryTrainingArguments(TrainingArguments):
    geometry_enable: bool = field(default=False)
    geometry_object: str = field(default="gram")
    geometry_metric: str = field(default="frobenius")
    geometry_loss_factor: float = field(default=0.0)
    geometry_loss_warmup_ratio: float = field(
        default=0.0,
        metadata={
            "help": "Linearly warm geometry loss from 0 to geometry_loss_factor over the first "
            "fraction of training steps. Disabled when set to 0.0."
        },
    )
    curriculum_mode: str = field(
        default="disabled",
        metadata={
            "help": "Geometry training curriculum mode: disabled or chain_length."
        },
    )
    curriculum_shuffle_ties: bool = field(
        default=True,
        metadata={
            "help": "Whether to shuffle only equal-difficulty samples within a curriculum stage."
        },
    )
    kd_chain_diff_enable: bool = field(default=False)
    kd_chain_diff_factor: float = field(default=1.0)
    kd_chain_diff2_factor: float = field(default=0.0)
    kd_chain_diff_max_order: int = field(default=1)
    kd_chain_diff_scheme: str = field(default="forward")
    kd_chain_include_endpoint: bool = field(default=True)
    kd_chain_diff_layer_mode: str = field(default="last")
    kd_chain_diff_layer_weights: Optional[str] = field(default=None)
    kd_chain_diff_eps: float = field(default=1e-6)
    geometry_window_size: int = field(default=3)
    geometry_pooling: str = field(default="mean")
    geometry_normalization: str = field(default="none")
    geometry_difference_scheme: str = field(default="central")
    geometry_procrustes_group: str = field(default="so")
    svd_mode: str = field(default="compact")
    svd_trunc_rank: Optional[int] = field(default=None)
    alignment_mode: str = field(default="pointwise")
    geometry_target_space: str = field(default="backbone")
    latent_count_mode: str = field(default="fixed")
    sentence_bucket_loader: bool = field(
        default=False,
        metadata={
            "help": "When True, sentence-mode train_cov keeps the legacy bucketed dataloader routing. "
            "When False, sentence-mode train_cov uses the same default dataloader path as fixed mode."
        },
    )
    sentence_latent_cap: Optional[int] = field(default=None)
    geometry_log_interval: int = field(default=100)
    geometry_artifact_interval: int = field(default=1000)
    geometry_probe_samples: int = field(default=8)
    geometry_artifact_feature_limit: int = field(default=64)
    geometry_tensorboard: bool = field(default=True)
    dynamic_latent_mode: str = field(default="disabled")
    halt_head_enable: bool = field(default=False)
    sinkhorn_mode: str = field(default="disabled")


class CODIGeometry(CODI):
    def __init__(self, model_args, training_args, lora_config):
        super().__init__(model_args, training_args, lora_config)
        self.kd_chain_diff_enable = bool(
            getattr(training_args, "kd_chain_diff_enable", False)
        )
        self.kd_chain_diff_factor = float(
            getattr(training_args, "kd_chain_diff_factor", 1.0)
        )
        self.kd_chain_diff2_factor = float(
            getattr(training_args, "kd_chain_diff2_factor", 0.0)
        )
        self.kd_chain_diff_max_order = int(
            getattr(training_args, "kd_chain_diff_max_order", 1)
        )
        self.kd_chain_diff_scheme = str(
            getattr(training_args, "kd_chain_diff_scheme", "forward")
        ).lower()
        self.kd_chain_include_endpoint = bool(
            getattr(training_args, "kd_chain_include_endpoint", True)
        )
        self.kd_chain_diff_layer_mode = str(
            getattr(training_args, "kd_chain_diff_layer_mode", "last")
        ).lower()
        self.kd_chain_diff_eps = float(
            getattr(training_args, "kd_chain_diff_eps", 1e-6)
        )
        geometry_enable = bool(getattr(training_args, "geometry_enable", False))
        if geometry_enable and self.kd_chain_diff_enable:
            raise ValueError(
                "geometry_enable and kd_chain_diff_enable are mutually exclusive."
            )
        self.kd_chain_hidden_state_count = None
        self.kd_chain_diff_layer_weights = None
        if self.kd_chain_diff_enable:
            if self.kd_chain_diff_factor < 0.0 or self.kd_chain_diff2_factor < 0.0:
                raise ValueError("KD chain difference factors must be non-negative.")
            if self.kd_chain_diff_max_order not in {1, 2}:
                raise ValueError("kd_chain_diff_max_order must be 1 or 2.")
            if self.kd_chain_diff_scheme not in {"forward", "central"}:
                raise ValueError(
                    "kd_chain_diff_scheme must be one of: forward, central."
                )
            if self.kd_chain_diff_layer_mode not in {"last", "all", "weighted"}:
                raise ValueError(
                    "kd_chain_diff_layer_mode must be one of: last, all, weighted."
                )
            self.kd_chain_hidden_state_count = self._resolve_hidden_state_layer_count()
            raw_layer_weights = getattr(training_args, "kd_chain_diff_layer_weights", None)
            if self.kd_chain_diff_layer_mode == "weighted":
                self.kd_chain_diff_layer_weights = parse_normalized_layer_weights(
                    raw_layer_weights,
                    self.kd_chain_hidden_state_count,
                )
                if self.kd_chain_diff_layer_weights is None:
                    raise ValueError(
                        "kd_chain_diff_layer_weights are required when "
                        "kd_chain_diff_layer_mode='weighted'."
                    )
            else:
                if raw_layer_weights not in {None, ""}:
                    raise ValueError(
                        "kd_chain_diff_layer_weights may only be set when "
                        "kd_chain_diff_layer_mode='weighted'."
                    )
            if self.kd_chain_diff_eps <= 0.0:
                raise ValueError("kd_chain_diff_eps must be positive.")
        self.geometry_loss_warmup_ratio = float(
            getattr(training_args, "geometry_loss_warmup_ratio", 0.0)
        )
        if not 0.0 <= self.geometry_loss_warmup_ratio <= 1.0:
            raise ValueError(
                "geometry_loss_warmup_ratio must be between 0.0 and 1.0."
            )
        self.geometry_warmup_anchor_step = None
        self.geometry_config = GeometryConfig(
            geometry_enable=geometry_enable,
            geometry_object=getattr(training_args, "geometry_object", "gram"),
            geometry_metric=getattr(training_args, "geometry_metric", "frobenius"),
            geometry_loss_factor=getattr(training_args, "geometry_loss_factor", 0.0),
            geometry_window_size=getattr(training_args, "geometry_window_size", 3),
            geometry_pooling=getattr(training_args, "geometry_pooling", "mean"),
            geometry_normalization=getattr(training_args, "geometry_normalization", "none"),
            geometry_difference_scheme=getattr(
                training_args,
                "geometry_difference_scheme",
                "central",
            ),
            geometry_procrustes_group=getattr(training_args, "geometry_procrustes_group", "so"),
            svd_mode=getattr(training_args, "svd_mode", "compact"),
            svd_trunc_rank=getattr(training_args, "svd_trunc_rank", None),
            alignment_mode=getattr(training_args, "alignment_mode", "pointwise"),
            geometry_target_space=getattr(training_args, "geometry_target_space", "backbone"),
            latent_count_mode=getattr(training_args, "latent_count_mode", "fixed"),
            sentence_latent_cap=getattr(training_args, "sentence_latent_cap", None),
            geometry_log_interval=getattr(training_args, "geometry_log_interval", 100),
            geometry_artifact_interval=getattr(training_args, "geometry_artifact_interval", 1000),
            geometry_probe_samples=getattr(training_args, "geometry_probe_samples", 8),
            dynamic_latent_mode=getattr(training_args, "dynamic_latent_mode", "disabled"),
            halt_head_enable=getattr(training_args, "halt_head_enable", False),
            sinkhorn_mode=getattr(training_args, "sinkhorn_mode", "disabled"),
        )
        self.geometry_pooler = SegmentPooler(
            hidden_size=self.dim,
            mode=self.geometry_config.geometry_pooling,
        )
        self.geometry_artifact_feature_limit = getattr(training_args, "geometry_artifact_feature_limit", 64)
        self.last_geometry_stats = {}
        self.last_geometry_artifacts = {}

    def _resolve_hidden_state_layer_count(self) -> int:
        hidden_layers = getattr(self.codi.config, "num_hidden_layers", None)
        if hidden_layers is None:
            hidden_layers = getattr(self.codi.config, "n_layer", None)
        if hidden_layers is None:
            raise ValueError(
                "Unable to resolve the hidden-state layer count for KD chain distillation."
            )
        return int(hidden_layers) + 1

    def _gather_answer_hidden_state(
        self,
        hidden_state: torch.Tensor,
        answer_position: torch.LongTensor,
    ) -> torch.Tensor:
        gathered = hidden_state.gather(
            1,
            answer_position.unsqueeze(-1).unsqueeze(-1).expand(
                -1,
                -1,
                hidden_state.size(-1),
            ),
        )
        return gathered.squeeze(1)

    def _build_chain_valid_mask(
        self,
        *,
        teacher_valid_mask: torch.Tensor,
        student_chain_len: int,
        geometry_effective_latent_count: Optional[torch.LongTensor],
        device: torch.device,
    ) -> torch.Tensor:
        compare_len = min(teacher_valid_mask.size(1), student_chain_len)
        valid_mask = teacher_valid_mask[:, :compare_len].to(dtype=torch.bool)
        if geometry_effective_latent_count is None:
            return valid_mask
        latent_range = torch.arange(compare_len, device=device).unsqueeze(0)
        student_valid_mask = latent_range < geometry_effective_latent_count.unsqueeze(1)
        return valid_mask & student_valid_mask

    def _chain_auxiliary_enabled(self) -> bool:
        return bool(self.geometry_config.geometry_enable)

    def _chain_auxiliary_collect_all_layers(self) -> bool:
        return False

    def _compute_chain_auxiliary(
        self,
        *,
        student_chain: torch.Tensor,
        teacher_chain: torch.Tensor,
        teacher_valid_mask: torch.Tensor,
        geometry_effective_latent_count: Optional[torch.LongTensor],
        step: Optional[int],
        total_steps: Optional[int],
    ) -> dict:
        del step, total_steps
        if geometry_effective_latent_count is not None and student_chain.numel() > 0:
            latent_range = torch.arange(
                student_chain.size(1),
                device=student_chain.device,
            ).unsqueeze(0)
            student_valid_mask = (
                latent_range < geometry_effective_latent_count.unsqueeze(1)
            )
            teacher_valid_mask = (
                teacher_valid_mask[:, : student_chain.size(1)]
                & student_valid_mask[:, : teacher_valid_mask.size(1)]
            )
        return compute_codi_geometry_auxiliary(
            student_chain,
            teacher_chain,
            geometry_segment_mask=teacher_valid_mask,
            geometry_config=self.geometry_config,
            artifact_feature_limit=self.geometry_artifact_feature_limit,
        )

    def _compute_layerwise_chain_auxiliary(
        self,
        *,
        ref_hidden_states,
        student_layer_steps,
        teacher_step_mask: torch.Tensor,
        ref_question_length: torch.LongTensor,
        geometry_segment_lengths: torch.LongTensor,
        geometry_effective_latent_count: Optional[torch.LongTensor],
        step: Optional[int],
        total_steps: Optional[int],
    ) -> dict:
        del (
            ref_hidden_states,
            student_layer_steps,
            teacher_step_mask,
            ref_question_length,
            geometry_segment_lengths,
            geometry_effective_latent_count,
            step,
            total_steps,
        )
        raise NotImplementedError(
            "Layerwise chain auxiliary is not implemented for this model."
        )

    def _handle_missing_chain_auxiliary_inputs(
        self,
        *,
        missing_inputs: list[str],
    ) -> None:
        del missing_inputs

    def _compute_kd_chain_difference_terms(
        self,
        *,
        ref_hidden_states,
        student_last_chain: torch.Tensor,
        student_layer_steps,
        teacher_step_mask: torch.Tensor,
        ref_question_length: torch.LongTensor,
        geometry_segment_lengths: torch.LongTensor,
        geometry_effective_latent_count: Optional[torch.LongTensor],
        student_answer_hidden_states,
        teacher_answer_hidden_states,
    ) -> dict[str, torch.Tensor]:
        zero = student_last_chain.new_zeros(())
        stats = {
            "kd_chain_diff_loss_raw": zero,
            "kd_chain_diff2_loss_raw": zero,
            "kd_chain_geometry_loss_raw": zero,
            "kd_chain_geometry_loss_weighted": zero,
            "kd_chain_diff_order1_count": zero,
            "kd_chain_diff_order2_count": zero,
        }
        if (
            self.kd_chain_include_endpoint
            and geometry_effective_latent_count is not None
            and geometry_effective_latent_count.numel() > 0
        ):
            executed_latent_count = int(student_last_chain.size(1))
            if not torch.all(
                geometry_effective_latent_count == executed_latent_count
            ).item():
                raise ValueError(
                    "KD chain endpoint augmentation requires each sample's effective "
                    "latent count to match the executed latent rollout length. Use "
                    "bucketed batching or disable "
                    "kd_chain_include_endpoint."
                )
        if student_last_chain.numel() == 0:
            return stats

        if self.kd_chain_diff_layer_mode == "last":
            teacher_chain, teacher_valid_mask = build_teacher_segment_states(
                ref_hidden_states[-1].detach(),
                ref_question_length,
                geometry_segment_lengths,
                teacher_step_mask,
                self.geometry_pooler,
            )
            valid_mask = self._build_chain_valid_mask(
                teacher_valid_mask=teacher_valid_mask,
                student_chain_len=student_last_chain.size(1),
                geometry_effective_latent_count=geometry_effective_latent_count,
                device=student_last_chain.device,
            )
            teacher_chain = teacher_chain[:, : valid_mask.size(1)].detach()
            student_chain = student_last_chain[:, : valid_mask.size(1)]
            diff1_loss, diff1_count = compute_chain_difference_loss(
                student_chain,
                teacher_chain,
                valid_mask=valid_mask,
                loss_fct=self.distill_loss_fct,
                order=1,
                scheme=self.kd_chain_diff_scheme,
                eps=self.kd_chain_diff_eps,
                student_endpoint=student_answer_hidden_states[-1],
                teacher_endpoint=teacher_answer_hidden_states[-1],
                include_endpoint=self.kd_chain_include_endpoint,
            )
            stats["kd_chain_diff_loss_raw"] = diff1_loss
            stats["kd_chain_diff_order1_count"] = diff1_loss.new_tensor(float(diff1_count))
            if self.kd_chain_diff_max_order >= 2:
                diff2_loss, diff2_count = compute_chain_difference_loss(
                    student_chain,
                    teacher_chain,
                    valid_mask=valid_mask,
                    loss_fct=self.distill_loss_fct,
                    order=2,
                    scheme=self.kd_chain_diff_scheme,
                    eps=self.kd_chain_diff_eps,
                    student_endpoint=student_answer_hidden_states[-1],
                    teacher_endpoint=teacher_answer_hidden_states[-1],
                    include_endpoint=self.kd_chain_include_endpoint,
                )
                stats["kd_chain_diff2_loss_raw"] = diff2_loss
                stats["kd_chain_diff_order2_count"] = diff2_loss.new_tensor(
                    float(diff2_count)
                )
            return stats

        layer_diff1_losses = []
        layer_diff2_losses = []
        order1_count = 0
        order2_count = 0
        for layer_idx, ref_hidden_state in enumerate(ref_hidden_states):
            teacher_chain, teacher_valid_mask = build_teacher_segment_states(
                ref_hidden_state.detach(),
                ref_question_length,
                geometry_segment_lengths,
                teacher_step_mask,
                self.geometry_pooler,
            )
            student_chain = torch.stack(student_layer_steps[layer_idx], dim=1)
            valid_mask = self._build_chain_valid_mask(
                teacher_valid_mask=teacher_valid_mask,
                student_chain_len=student_chain.size(1),
                geometry_effective_latent_count=geometry_effective_latent_count,
                device=student_chain.device,
            )
            teacher_chain = teacher_chain[:, : valid_mask.size(1)].detach()
            student_chain = student_chain[:, : valid_mask.size(1)]
            diff1_loss, diff1_count = compute_chain_difference_loss(
                student_chain,
                teacher_chain,
                valid_mask=valid_mask,
                loss_fct=self.distill_loss_fct,
                order=1,
                scheme=self.kd_chain_diff_scheme,
                eps=self.kd_chain_diff_eps,
                student_endpoint=student_answer_hidden_states[layer_idx],
                teacher_endpoint=teacher_answer_hidden_states[layer_idx],
                include_endpoint=self.kd_chain_include_endpoint,
            )
            layer_diff1_losses.append(diff1_loss)
            order1_count += diff1_count
            if self.kd_chain_diff_max_order >= 2:
                diff2_loss, diff2_count = compute_chain_difference_loss(
                    student_chain,
                    teacher_chain,
                    valid_mask=valid_mask,
                    loss_fct=self.distill_loss_fct,
                    order=2,
                    scheme=self.kd_chain_diff_scheme,
                    eps=self.kd_chain_diff_eps,
                    student_endpoint=student_answer_hidden_states[layer_idx],
                    teacher_endpoint=teacher_answer_hidden_states[layer_idx],
                    include_endpoint=self.kd_chain_include_endpoint,
                )
                layer_diff2_losses.append(diff2_loss)
                order2_count += diff2_count

        stats["kd_chain_diff_loss_raw"] = aggregate_layerwise_losses(
            layer_diff1_losses,
            mode=self.kd_chain_diff_layer_mode,
            layer_weights=self.kd_chain_diff_layer_weights,
        )
        stats["kd_chain_diff_order1_count"] = stats["kd_chain_diff_loss_raw"].new_tensor(
            float(order1_count)
        )
        if self.kd_chain_diff_max_order >= 2:
            stats["kd_chain_diff2_loss_raw"] = aggregate_layerwise_losses(
                layer_diff2_losses,
                mode=self.kd_chain_diff_layer_mode,
                layer_weights=self.kd_chain_diff_layer_weights,
            )
            stats["kd_chain_diff_order2_count"] = stats[
                "kd_chain_diff2_loss_raw"
            ].new_tensor(float(order2_count))
        return stats

    def _resolve_geometry_loss_warmup_scale(
        self,
        *,
        step: Optional[int],
        total_steps: Optional[int],
        has_geometry_signal: bool,
        device: torch.device,
    ) -> float:
        if self.geometry_loss_warmup_ratio <= 0.0:
            return 1.0
        geometry_signal = torch.tensor(
            1 if has_geometry_signal else 0,
            device=device,
            dtype=torch.int32,
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                geometry_signal,
                op=torch.distributed.ReduceOp.MAX,
            )
        if self.geometry_warmup_anchor_step is None:
            if geometry_signal.item() <= 0:
                return 0.0
            self.geometry_warmup_anchor_step = 0 if step is None else int(step)
        if step is None or total_steps is None or total_steps <= 0:
            return 1.0
        warmup_span = max(float(total_steps) * self.geometry_loss_warmup_ratio, 1.0)
        progress = max(
            0.0,
            float(int(step) - self.geometry_warmup_anchor_step),
        )
        return min(progress / warmup_span, 1.0)

    def _resolve_effective_geometry_loss_factor(
        self,
        *,
        step: Optional[int],
        total_steps: Optional[int],
        has_geometry_signal: bool,
        device: torch.device,
    ) -> float:
        return (
            self.geometry_config.geometry_loss_factor
            * self._resolve_geometry_loss_warmup_scale(
                step=step,
                total_steps=total_steps,
                has_geometry_signal=has_geometry_signal,
                device=device,
            )
        )

    def _resolve_batch_num_latent(self, geometry_effective_latent_count):
        if (
            self.geometry_config.latent_count_mode == "sentence"
            and geometry_effective_latent_count is not None
            and geometry_effective_latent_count.numel() > 0
        ):
            return int(geometry_effective_latent_count.max().item())
        return self.num_latent

    def _module_order_debug_enabled(self, step: Optional[int]) -> bool:
        if not bool(getattr(self.model_args, "use_decoder", False)):
            return False
        raw_flag = str(os.getenv("SIMCOT_DEBUG_MODULE_ORDER", "")).strip().lower()
        if raw_flag not in {"1", "true", "yes", "on"}:
            return False
        max_step_raw = str(os.getenv("SIMCOT_DEBUG_MODULE_ORDER_MAX_STEP", "80")).strip()
        try:
            max_step = int(max_step_raw)
        except ValueError:
            max_step = 80
        if max_step < 0 or step is None:
            return True
        return int(step) <= max_step

    def _init_module_order_debug_state(self) -> dict[str, int]:
        return {
            "latent_rollout_calls": 0,
            "prj_pre_calls": 0,
            "prj_loop_calls": 0,
            "explain_loss_calls": 0,
            "decoder_forward_calls": 0,
            "pad_only_explain_steps": 0,
            "pj_in_calls": 0,
            "pj_out_calls": 0,
            "answer_decode_calls": 0,
        }

    def _emit_module_order_debug(
        self,
        *,
        step: Optional[int],
        num_latent: int,
        explain_step_ids: Optional[torch.LongTensor],
        geometry_effective_latent_count: Optional[torch.LongTensor],
        effective_steps_cnt: int,
    ) -> None:
        debug_state = getattr(self, "_module_order_debug_state", None)
        if debug_state is None:
            return
        rank = 0
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        explain_slots = (
            int(explain_step_ids.size(1))
            if explain_step_ids is not None and explain_step_ids.dim() >= 2
            else -1
        )
        effective_counts = (
            geometry_effective_latent_count.detach().cpu().tolist()
            if geometry_effective_latent_count is not None
            else []
        )
        print(
            "[module-order-debug] "
            f"rank={rank} step={step} "
            f"use_prj={int(bool(self.use_prj))} "
            f"decoder_path={int(bool(self.model_args.decoder_path))} "
            f"num_latent={num_latent} "
            f"explain_slots={explain_slots} "
            f"effective_counts={effective_counts} "
            f"latent_rollout_calls={debug_state['latent_rollout_calls']} "
            f"prj_pre_calls={debug_state['prj_pre_calls']} "
            f"prj_loop_calls={debug_state['prj_loop_calls']} "
            f"explain_loss_calls={debug_state['explain_loss_calls']} "
            f"decoder_forward_calls={debug_state['decoder_forward_calls']} "
            f"pad_only_explain_steps={debug_state['pad_only_explain_steps']} "
            f"pj_in_calls={debug_state['pj_in_calls']} "
            f"pj_out_calls={debug_state['pj_out_calls']} "
            f"answer_decode_calls={debug_state['answer_decode_calls']} "
            f"effective_steps_cnt={effective_steps_cnt}",
            flush=True,
        )

    def _select_explain_indices(
        self,
        explain_step_ids: torch.LongTensor,
        explain_step_mask: Optional[torch.Tensor],
        forward_idx: int,
    ) -> torch.LongTensor:
        if explain_step_ids is None:
            raise ValueError(
                "CODI geometry decoder supervision requires explain_step_ids from data_geometry.py."
            )
        if forward_idx >= explain_step_ids.size(1):
            raise ValueError(
                f"Explain step index {forward_idx} exceeds prepared step count {explain_step_ids.size(1)}."
            )
        indices = explain_step_ids[:, forward_idx, :].clone()
        if explain_step_mask is not None:
            invalid_rows = ~explain_step_mask[:, forward_idx]
            if invalid_rows.any():
                indices[invalid_rows] = self.tokenizer.pad_token_id
        explain_rows = dedup_trailing_pads(
            indices.detach().cpu().tolist(),
            pad_id=self.tokenizer.pad_token_id,
        )
        return torch.tensor(explain_rows, dtype=torch.long, device=self.codi.device)

    def _compute_explain_step_loss(
        self,
        latent_embd: torch.Tensor,
        explain_step_ids: torch.LongTensor,
        explain_step_mask: Optional[torch.Tensor],
        forward_idx: int,
    ):
        debug_state = getattr(self, "_module_order_debug_state", None)
        if debug_state is not None:
            debug_state["explain_loss_calls"] += 1
        indices = self._select_explain_indices(explain_step_ids, explain_step_mask, forward_idx)
        if debug_state is not None and self.model_args.decoder_path:
            debug_state["pj_in_calls"] += 1
        explain_embds = self._build_explain_decoder_inputs(latent_embd, indices)
        prefix = torch.full((indices.size(0), 1), -570, dtype=indices.dtype, device=indices.device)
        indices_with_prefix = torch.cat([prefix, indices], dim=1)
        explain_attention_mask = indices_with_prefix != self.tokenizer.pad_token_id
        explain_labels = indices_with_prefix.clone().masked_fill(
            (indices_with_prefix == -570)
            | (indices_with_prefix == self.tokenizer.pad_token_id),
            -100,
        )
        with autocast(dtype=torch.bfloat16):
            explain_outputs = self.decoder(
                inputs_embeds=explain_embds,
                attention_mask=explain_attention_mask,
                output_hidden_states=True,
            )
        if debug_state is not None:
            debug_state["decoder_forward_calls"] += 1
        explain_logits = explain_outputs.logits
        if self.model_args.decoder_path:
            if debug_state is not None:
                debug_state["pj_out_calls"] += 1
            explain_logits = self.pj_out(explain_logits)
        shift_explain_logits = explain_logits[..., :-1, :].contiguous().view(
            -1,
            explain_logits.size(-1),
        )
        shift_explain_labels = explain_labels[..., 1:].contiguous().view(-1)
        if (shift_explain_labels != -100).sum() == 0:
            if debug_state is not None:
                debug_state["pad_only_explain_steps"] += 1
            return shift_explain_logits.sum() * 0.0, 0
        explain_loss = self.loss_fct(shift_explain_logits, shift_explain_labels)
        return explain_loss, 1

    def _forward_decoder_only_fastpath(
        self,
        *,
        encoder_attention_mask: Optional[torch.LongTensor],
        geometry_effective_latent_count: Optional[torch.LongTensor],
        explain_step_ids: Optional[torch.LongTensor],
        explain_step_mask: Optional[torch.Tensor],
        latent_embd: torch.Tensor,
        num_latent: int,
        past_key_values,
        step: Optional[int],
        module_order_debug_enabled: bool,
    ) -> dict:
        if explain_step_ids is None:
            raise ValueError(
                "CODI geometry decoder supervision requires explain_step_ids from data_geometry.py."
            )

        explain_loss_total = torch.zeros((), device=latent_embd.device)
        effective_steps_cnt = 0
        forward_idx = 0

        if self.use_prj:
            if module_order_debug_enabled:
                self._module_order_debug_state["prj_pre_calls"] += 1
            with autocast(dtype=torch.bfloat16, enabled=True):
                latent_embd = self.prj(latent_embd)

        explain_loss, effective_step = self._compute_explain_step_loss(
            latent_embd,
            explain_step_ids,
            explain_step_mask,
            forward_idx,
        )
        explain_loss_total += explain_loss
        effective_steps_cnt += effective_step
        forward_idx += 1

        for _ in range(num_latent):
            if module_order_debug_enabled:
                self._module_order_debug_state["latent_rollout_calls"] += 1
            with autocast(dtype=torch.bfloat16):
                outputs = self.codi(
                    inputs_embeds=latent_embd,
                    use_cache=True,
                    output_hidden_states=True,
                    past_key_values=past_key_values,
                )
            past_key_values = outputs.past_key_values
            latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
            if self.use_prj:
                if module_order_debug_enabled:
                    self._module_order_debug_state["prj_loop_calls"] += 1
                with autocast(dtype=torch.bfloat16, enabled=True):
                    latent_embd = self.prj(latent_embd)

            explain_loss, effective_step = self._compute_explain_step_loss(
                latent_embd,
                explain_step_ids,
                explain_step_mask,
                forward_idx,
            )
            explain_loss_total += explain_loss
            effective_steps_cnt += effective_step
            forward_idx += 1

        explain_loss_total *= self.explain_loss_factor
        explain_loss_total /= max(1.0, effective_steps_cnt)

        self.last_geometry_stats = {}
        self.last_geometry_artifacts = {}
        zero = explain_loss_total.new_zeros(())
        outputs_dict = self._build_decoder_only_outputs(
            explain_loss_total,
            extra_outputs={
                "geometry_loss_raw": zero.detach(),
                "geometry_loss_weighted": zero.detach(),
                "geometry_valid_window_count": zero.detach(),
            },
        )
        if module_order_debug_enabled:
            self._emit_module_order_debug(
                step=step,
                num_latent=num_latent,
                explain_step_ids=explain_step_ids,
                geometry_effective_latent_count=geometry_effective_latent_count,
                effective_steps_cnt=effective_steps_cnt,
            )
            del self._module_order_debug_state
        return outputs_dict

    def forward(
        self,
        encoder_input_ids: torch.LongTensor = None,
        decoder_input_ids: torch.LongTensor = None,
        ref_input_ids: torch.LongTensor = None,
        labels: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.LongTensor] = None,
        ref_answer_position: Optional[torch.LongTensor] = None,
        model_answer_position: Optional[torch.LongTensor] = None,
        ref_attention_mask: Optional[torch.LongTensor] = None,
        ref_labels: torch.LongTensor = None,
        step: int = None,
        step_ratio: float = None,
        total_steps: Optional[int] = None,
        ref_question_length: Optional[torch.LongTensor] = None,
        geometry_segment_lengths: Optional[torch.LongTensor] = None,
        geometry_segment_mask: Optional[torch.Tensor] = None,
        geometry_effective_latent_count: Optional[torch.LongTensor] = None,
        geometry_total_segment_count: Optional[torch.LongTensor] = None,
        explain_step_ids: Optional[torch.LongTensor] = None,
        explain_step_mask: Optional[torch.Tensor] = None,
    ):
        del geometry_total_segment_count
        if not self.fix_attn_mask:
            ref_attention_mask = None

        past_key_values = None
        outputs = self.codi(
            input_ids=encoder_input_ids,
            use_cache=True,
            output_hidden_states=True,
            past_key_values=past_key_values,
            attention_mask=encoder_attention_mask,
        )
        past_key_values = outputs.past_key_values
        latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
        num_latent = self._resolve_batch_num_latent(geometry_effective_latent_count)
        module_order_debug_enabled = self._module_order_debug_enabled(step)
        if module_order_debug_enabled:
            self._module_order_debug_state = self._init_module_order_debug_state()
        if self._decoder_only_fastpath_enabled():
            return self._forward_decoder_only_fastpath(
                encoder_attention_mask=encoder_attention_mask,
                geometry_effective_latent_count=geometry_effective_latent_count,
                explain_step_ids=explain_step_ids,
                explain_step_mask=explain_step_mask,
                latent_embd=latent_embd,
                num_latent=num_latent,
                past_key_values=past_key_values,
                step=step,
                module_order_debug_enabled=module_order_debug_enabled,
            )
        geometry_student_states = []
        kd_collect_all_layers = (
            self.kd_chain_diff_enable
            and self.kd_chain_diff_layer_mode in {"all", "weighted"}
        )
        chain_aux_collect_all_layers = self._chain_auxiliary_enabled() and (
            self._chain_auxiliary_collect_all_layers()
        )
        collect_all_layers = kd_collect_all_layers or chain_aux_collect_all_layers
        hidden_state_count = None
        if collect_all_layers:
            hidden_state_count = self.kd_chain_hidden_state_count
            if hidden_state_count is None:
                hidden_state_count = self._resolve_hidden_state_layer_count()
        student_layer_steps = (
            [[] for _ in range(hidden_state_count)]
            if collect_all_layers
            else None
        )
        kd_chain_stats = {
            "kd_chain_diff_loss_raw": latent_embd.new_zeros(()),
            "kd_chain_diff2_loss_raw": latent_embd.new_zeros(()),
            "kd_chain_geometry_loss_raw": latent_embd.new_zeros(()),
            "kd_chain_geometry_loss_weighted": latent_embd.new_zeros(()),
            "kd_chain_diff_order1_count": latent_embd.new_zeros(()),
            "kd_chain_diff_order2_count": latent_embd.new_zeros(()),
        }

        if self.kd_chain_diff_enable and (
            geometry_segment_lengths is None
            or geometry_segment_mask is None
            or ref_question_length is None
        ):
            raise ValueError(
                "KD chain difference distillation requires geometry sentence-chain metadata."
            )

        if self.model_args.use_decoder:
            if explain_step_ids is None:
                raise ValueError(
                    "CODI geometry decoder supervision requires explain_step_ids from data_geometry.py."
                )
            forward_idx = 0
            explain_loss_total = torch.zeros((), device=latent_embd.device)
            effective_steps_cnt = 0

        if self.use_prj:
            if module_order_debug_enabled:
                self._module_order_debug_state["prj_pre_calls"] += 1
            with autocast(dtype=torch.bfloat16, enabled=True):
                latent_embd = self.prj(latent_embd)

        if self.model_args.use_decoder:
            explain_loss, effective_step = self._compute_explain_step_loss(
                latent_embd,
                explain_step_ids,
                explain_step_mask,
                forward_idx,
            )
            explain_loss_total += explain_loss
            effective_steps_cnt += effective_step
            forward_idx += 1

        dynamic_mask = None
        if self.fix_attn_mask:
            dynamic_mask = torch.ones(
                (encoder_attention_mask.size(0), num_latent),
                device=ref_labels.device,
            )

        distill_loss_total = torch.zeros((), device=latent_embd.device)
        ce_loss_total = torch.zeros((), device=latent_embd.device)
        distill_loss = torch.zeros((), device=latent_embd.device)
        ce_loss = torch.zeros((), device=latent_embd.device)

        with torch.no_grad():
            ref_outputs = self.codi(
                input_ids=ref_input_ids,
                output_hidden_states=True,
                attention_mask=ref_attention_mask,
            )
        ref_outputs_with_grad = self.codi(
            input_ids=ref_input_ids,
            attention_mask=ref_attention_mask,
        )

        if "llama" in self.model_name.lower() or "qwen" in self.model_name.lower():
            model_answer_position = model_answer_position + 1
            ref_answer_position = ref_answer_position + 1

        model_answer_position = model_answer_position - 1
        ref_answer_position = ref_answer_position - 1

        if num_latent != 0:
            for i in range(num_latent):
                if module_order_debug_enabled:
                    self._module_order_debug_state["latent_rollout_calls"] += 1
                with autocast(dtype=torch.bfloat16):
                    outputs = self.codi(
                        inputs_embeds=latent_embd,
                        use_cache=True,
                        output_hidden_states=True,
                        past_key_values=past_key_values,
                    )
                past_key_values = outputs.past_key_values
                latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
                geometry_student_states.append(latent_embd.squeeze(1))
                if collect_all_layers:
                    for layer_idx, hidden_state in enumerate(outputs.hidden_states):
                        student_layer_steps[layer_idx].append(hidden_state[:, -1, :])
                if self.use_prj:
                    if module_order_debug_enabled:
                        self._module_order_debug_state["prj_loop_calls"] += 1
                    with autocast(dtype=torch.bfloat16, enabled=True):
                        latent_embd = self.prj(latent_embd)

                if self.model_args.use_decoder:
                    explain_loss, effective_step = self._compute_explain_step_loss(
                        latent_embd,
                        explain_step_ids,
                        explain_step_mask,
                        forward_idx,
                    )
                    explain_loss_total += explain_loss
                    effective_steps_cnt += effective_step
                    forward_idx += 1

                if i == num_latent - 1:
                    if module_order_debug_enabled:
                        self._module_order_debug_state["answer_decode_calls"] += 1
                    embds = self.get_embd(self.codi, self.model_name)(decoder_input_ids)
                    if dynamic_mask is not None:
                        decoder_mask = torch.ones(
                            (embds.size(0), embds.size(1)),
                            dtype=torch.bool,
                            device=dynamic_mask.device,
                        )
                        dynamic_mask = torch.cat(
                            (encoder_attention_mask, dynamic_mask, decoder_mask),
                            dim=1,
                        ).bool()
                    with autocast(dtype=torch.bfloat16):
                        outputs = self.codi(
                            inputs_embeds=embds,
                            use_cache=True,
                            output_hidden_states=True,
                            past_key_values=past_key_values,
                            attention_mask=dynamic_mask,
                        )
                    ref_selected_outputs = ref_outputs
                    for out, ref_out in zip(outputs.hidden_states, ref_selected_outputs.hidden_states):
                        ref_selected = ref_out.gather(
                            1,
                            ref_answer_position.unsqueeze(-1).unsqueeze(-1).expand(
                                -1,
                                -1,
                                ref_out.size(-1),
                            ),
                        )
                        out_selected = out.gather(
                            1,
                            model_answer_position.unsqueeze(-1).unsqueeze(-1).expand(
                                -1,
                                -1,
                                out.size(-1),
                            ),
                        )
                        distill_loss_tmp = self.distill_loss_fct(
                            out_selected,
                            ref_selected.detach(),
                        )
                        if self.distill_loss_div_std:
                            distill_loss_tmp /= ref_selected.std()
                        distill_loss += distill_loss_tmp

                    distill_loss /= len(outputs.hidden_states)
                    if self.kd_chain_diff_enable:
                        teacher_answer_hidden_states = [
                            self._gather_answer_hidden_state(
                                ref_hidden_state.detach(),
                                ref_answer_position,
                            )
                            for ref_hidden_state in ref_outputs.hidden_states
                        ]
                        student_answer_hidden_states = [
                            self._gather_answer_hidden_state(
                                hidden_state,
                                model_answer_position,
                            )
                            for hidden_state in outputs.hidden_states
                        ]
                        kd_chain_stats = self._compute_kd_chain_difference_terms(
                            ref_hidden_states=ref_outputs.hidden_states,
                            student_last_chain=(
                                torch.stack(geometry_student_states, dim=1)
                                if geometry_student_states
                                else ref_ce_loss.new_empty(
                                    ref_input_ids.size(0),
                                    0,
                                    self.dim,
                                )
                            ),
                            student_layer_steps=student_layer_steps,
                            teacher_step_mask=geometry_segment_mask,
                            ref_question_length=ref_question_length,
                            geometry_segment_lengths=geometry_segment_lengths,
                            geometry_effective_latent_count=geometry_effective_latent_count,
                            student_answer_hidden_states=student_answer_hidden_states,
                            teacher_answer_hidden_states=teacher_answer_hidden_states,
                        )
                        kd_chain_geometry_loss_raw = (
                            self.kd_chain_diff_factor
                            * kd_chain_stats["kd_chain_diff_loss_raw"]
                        )
                        if self.kd_chain_diff_max_order >= 2:
                            kd_chain_geometry_loss_raw = kd_chain_geometry_loss_raw + (
                                self.kd_chain_diff2_factor
                                * kd_chain_stats["kd_chain_diff2_loss_raw"]
                            )
                        kd_chain_stats["kd_chain_geometry_loss_raw"] = (
                            kd_chain_geometry_loss_raw
                        )
                        distill_loss += kd_chain_geometry_loss_raw
                    distill_loss_total += distill_loss
                    logits = outputs.logits
                    effective_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
                    target_ids = labels[:, 1:].reshape(-1)
                    ce_loss = self.loss_fct(effective_logits, target_ids)
                    ce_loss_total += ce_loss
        else:
            logits = ref_outputs_with_grad.logits

        ref_logits = ref_outputs_with_grad.logits
        effective_ref_logits = ref_logits[:, :-1, :].reshape(-1, ref_logits.size(-1))
        ref_target_ids = ref_labels[:, 1:].reshape(-1)
        ref_ce_loss = self.loss_fct(effective_ref_logits, ref_target_ids)
        ref_ce_loss *= self.ref_loss_factor

        distill_loss = distill_loss * self.distill_loss_factor
        distill_loss_total = distill_loss_total * self.distill_loss_factor
        if self.kd_chain_diff_enable:
            kd_chain_stats["kd_chain_geometry_loss_weighted"] = (
                kd_chain_stats["kd_chain_geometry_loss_raw"]
                * self.distill_loss_factor
            )
        if self.model_args.use_decoder:
            explain_loss_total *= self.explain_loss_factor
            explain_loss_total /= max(1.0, effective_steps_cnt)

        geometry_stats = {
            "geometry_loss_raw": torch.zeros((), device=ref_ce_loss.device),
            "geometry_loss_weighted": torch.zeros((), device=ref_ce_loss.device),
            "geometry_loss_warmup_scale": torch.zeros((), device=ref_ce_loss.device),
            "geometry_loss_factor_effective": torch.zeros((), device=ref_ce_loss.device),
            "geometry_valid_window_count": torch.zeros((), device=ref_ce_loss.device),
        }
        chain_aux_enabled = self._chain_auxiliary_enabled()
        missing_chain_inputs = [
            name
            for name, value in (
                ("geometry_segment_lengths", geometry_segment_lengths),
                ("geometry_segment_mask", geometry_segment_mask),
                ("ref_question_length", ref_question_length),
            )
            if value is None
        ]
        if chain_aux_enabled and missing_chain_inputs:
            self._handle_missing_chain_auxiliary_inputs(
                missing_inputs=missing_chain_inputs,
            )
        if chain_aux_enabled and not missing_chain_inputs:
            if chain_aux_collect_all_layers:
                geometry_stats = self._compute_layerwise_chain_auxiliary(
                    ref_hidden_states=ref_outputs.hidden_states,
                    student_layer_steps=student_layer_steps,
                    teacher_step_mask=geometry_segment_mask,
                    ref_question_length=ref_question_length,
                    geometry_segment_lengths=geometry_segment_lengths,
                    geometry_effective_latent_count=geometry_effective_latent_count,
                    step=step,
                    total_steps=total_steps,
                )
            else:
                if geometry_student_states:
                    student_chain = torch.stack(geometry_student_states, dim=1)
                else:
                    student_chain = ref_ce_loss.new_empty(
                        ref_input_ids.size(0),
                        0,
                        self.dim,
                    )
                teacher_chain, teacher_valid_mask = build_teacher_segment_states(
                    ref_outputs.hidden_states[-1].detach(),
                    ref_question_length,
                    geometry_segment_lengths,
                    geometry_segment_mask,
                    self.geometry_pooler,
                )
                geometry_stats = self._compute_chain_auxiliary(
                    student_chain=student_chain,
                    teacher_chain=teacher_chain,
                    teacher_valid_mask=teacher_valid_mask,
                    geometry_effective_latent_count=geometry_effective_latent_count,
                    step=step,
                    total_steps=total_steps,
                )
        geometry_artifacts = geometry_stats.pop("geometry_artifacts", {})
        cov_runtime_diagnostics = geometry_stats.pop("cov_runtime_diagnostics", None)
        if cov_runtime_diagnostics is not None:
            geometry_artifacts["cov_runtime_diagnostics"] = cov_runtime_diagnostics
        effective_geometry_factor = geometry_stats["geometry_loss_raw"].new_tensor(
            self._resolve_effective_geometry_loss_factor(
                step=step,
                total_steps=total_steps,
                has_geometry_signal=bool(
                    geometry_stats["geometry_valid_window_count"].item() > 0
                ),
                device=geometry_stats["geometry_loss_raw"].device,
            )
        )
        geometry_stats["geometry_loss_factor_effective"] = effective_geometry_factor
        if self.geometry_loss_warmup_ratio > 0.0:
            geometry_stats["geometry_loss_warmup_scale"] = (
                effective_geometry_factor.new_tensor(0.0)
                if self.geometry_config.geometry_loss_factor <= 0.0
                else effective_geometry_factor / self.geometry_config.geometry_loss_factor
            )
        else:
            geometry_stats["geometry_loss_warmup_scale"] = (
                effective_geometry_factor.new_tensor(0.0)
                if self.geometry_config.geometry_loss_factor <= 0.0
                else effective_geometry_factor.new_tensor(1.0)
            )
        geometry_stats["geometry_warmup_anchor_step"] = effective_geometry_factor.new_tensor(
            -1.0 if self.geometry_warmup_anchor_step is None else float(self.geometry_warmup_anchor_step)
        )
        geometry_stats["geometry_loss_weighted"] = (
            geometry_stats["geometry_loss_raw"] * effective_geometry_factor
        )
        extra_aux_loss = geometry_stats["geometry_loss_raw"].new_zeros(())
        if "cov_aux_contribution" in geometry_stats:
            extra_aux_loss = extra_aux_loss + geometry_stats["cov_aux_contribution"]
        if "logdet_contribution" in geometry_stats:
            extra_aux_loss = extra_aux_loss + geometry_stats["logdet_contribution"]
        if "tangent_contribution" in geometry_stats:
            extra_aux_loss = extra_aux_loss + geometry_stats["tangent_contribution"]

        loss = (
            ce_loss_total
            + distill_loss_total
            + ref_ce_loss
            + geometry_stats["geometry_loss_weighted"]
            + extra_aux_loss
        )
        if self.model_args.use_decoder:
            explain_loss_total = torch.as_tensor(
                explain_loss_total,
                device=loss.device,
                dtype=loss.dtype,
            )
            loss += explain_loss_total
        step_diagnostic_grad_terms = {
            "ce_loss": ce_loss_total,
            "distill_loss": distill_loss_total,
            "ref_ce_loss": ref_ce_loss,
            "geometry_loss_weighted": geometry_stats["geometry_loss_weighted"],
        }
        if "cov_aux_contribution" in geometry_stats:
            step_diagnostic_grad_terms["cov_aux_contribution"] = geometry_stats[
                "cov_aux_contribution"
            ]
        if "logdet_contribution" in geometry_stats:
            step_diagnostic_grad_terms["logdet_contribution"] = geometry_stats[
                "logdet_contribution"
            ]
        if "tangent_contribution" in geometry_stats:
            step_diagnostic_grad_terms["tangent_contribution"] = geometry_stats[
                "tangent_contribution"
            ]
        if self.kd_chain_diff_enable:
            step_diagnostic_grad_terms["kd_chain_geometry_loss_weighted"] = (
                kd_chain_stats["kd_chain_geometry_loss_weighted"]
            )
            step_diagnostic_grad_terms["kd_chain_diff_loss_effective"] = (
                kd_chain_stats["kd_chain_diff_loss_raw"]
                * self.kd_chain_diff_factor
                * self.distill_loss_factor
            )
            step_diagnostic_grad_terms["kd_chain_diff2_loss_effective"] = (
                kd_chain_stats["kd_chain_diff2_loss_raw"]
                * self.kd_chain_diff2_factor
                * self.distill_loss_factor
            )
        if self.model_args.use_decoder:
            step_diagnostic_grad_terms["explain_loss"] = explain_loss_total

        ce_loss_total = ce_loss_total.detach()
        distill_loss_total = distill_loss_total.detach()
        ref_ce_loss = ref_ce_loss.detach()
        if self.model_args.use_decoder:
            explain_loss_total = explain_loss_total.detach()

        monitor_stats = {
            **geometry_stats,
            **kd_chain_stats,
        }
        self.last_geometry_stats = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in monitor_stats.items()
        }
        self.last_geometry_artifacts = geometry_artifacts
        outputs_dict = {
            "loss": loss,
            "logits": logits,
            "ce_loss": ce_loss_total,
            "distill_loss": distill_loss_total,
            "ref_ce_loss": ref_ce_loss,
            "geometry_loss_raw": geometry_stats["geometry_loss_raw"].detach(),
            "geometry_loss_weighted": geometry_stats["geometry_loss_weighted"].detach(),
            "geometry_valid_window_count": geometry_stats["geometry_valid_window_count"].detach(),
        }
        for key, value in geometry_stats.items():
            if (
                key.startswith("cov_")
                or key.startswith("logdet_")
                or key.startswith("tangent_")
            ) and torch.is_tensor(value):
                outputs_dict[key] = value.detach()
        if self.kd_chain_diff_enable:
            outputs_dict["kd_chain_geometry_loss_raw"] = kd_chain_stats[
                "kd_chain_geometry_loss_raw"
            ].detach()
            outputs_dict["kd_chain_geometry_loss_weighted"] = kd_chain_stats[
                "kd_chain_geometry_loss_weighted"
            ].detach()
            outputs_dict["kd_chain_diff_loss"] = kd_chain_stats[
                "kd_chain_diff_loss_raw"
            ].detach()
            outputs_dict["kd_chain_diff2_loss"] = kd_chain_stats[
                "kd_chain_diff2_loss_raw"
            ].detach()
            outputs_dict["kd_chain_diff_order1_count"] = kd_chain_stats[
                "kd_chain_diff_order1_count"
            ].detach()
            outputs_dict["kd_chain_diff_order2_count"] = kd_chain_stats[
                "kd_chain_diff_order2_count"
            ].detach()
        if self.model_args.use_decoder:
            outputs_dict["explain_loss"] = explain_loss_total
        if module_order_debug_enabled:
            self._emit_module_order_debug(
                step=step,
                num_latent=num_latent,
                explain_step_ids=explain_step_ids,
                geometry_effective_latent_count=geometry_effective_latent_count,
                effective_steps_cnt=effective_steps_cnt,
            )
            del self._module_order_debug_state
        outputs_dict["_step_diagnostic_grad_terms"] = step_diagnostic_grad_terms
        return outputs_dict
