from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch

try:
    from src.cov_core import (
        SUPPORTED_COV_BW_NORMALIZATIONS,
        SUPPORTED_COV_AUX_MODES,
        SUPPORTED_COV_METRICS,
        compute_covariance_auxiliary,
    )
    from src.distill_chain import (
        aggregate_layerwise_losses,
        parse_normalized_layer_weights,
    )
    from src.geometry_core import build_teacher_segment_states
    from src.model_geometry import (
        CODIGeometry,
        DataArguments,
        GeometryTrainingArguments,
        ModelArguments,
    )
except ImportError:
    from gd.src.cov_core import (
        SUPPORTED_COV_BW_NORMALIZATIONS,
        SUPPORTED_COV_AUX_MODES,
        SUPPORTED_COV_METRICS,
        compute_covariance_auxiliary,
    )
    from gd.src.distill_chain import (
        aggregate_layerwise_losses,
        parse_normalized_layer_weights,
    )
    from gd.src.geometry_core import build_teacher_segment_states
    from gd.src.model_geometry import (
        CODIGeometry,
        DataArguments,
        GeometryTrainingArguments,
        ModelArguments,
    )


DEFAULT_COV_AUX_FACTORS = {
    ("sentence", "plain_cov"): 3.0,
    ("sentence", "trace_norm_cov"): 3.0,
    ("sentence", "diag_shrink_cov"): 3.0,
    ("sentence", "bw"): 0.01,
    ("sentence", "bw_tau"): 0.01,
    ("fixed", "plain_cov"): 0.3,
    ("fixed", "trace_norm_cov"): 0.3,
    ("fixed", "diag_shrink_cov"): 0.3,
    ("fixed", "bw"): 0.001,
    ("fixed", "bw_tau"): 0.001,
}


def resolve_cov_aux_factor(
    mode: str,
    explicit_factor: Optional[float],
    *,
    latent_count_mode: str = "fixed",
) -> float:
    if explicit_factor is not None:
        return float(explicit_factor)
    return DEFAULT_COV_AUX_FACTORS.get(
        (str(latent_count_mode).lower(), str(mode).lower()),
        0.0,
    )


@dataclass
class CovTrainingArguments(GeometryTrainingArguments):
    latent_count_mode: str = field(
        default="fixed",
        metadata={
            "help": "Teacher-chain construction mode for covariance training: "
            "'sentence' pools one point per sentence/clause segment, while "
            "'fixed' uses one point per ground-truth CoT token."
        },
    )
    sentence_latent_cap: Optional[int] = field(
        default=None,
        metadata={
            "help": "Optional cap applied only when latent_count_mode='sentence' "
            "for covariance training."
        },
    )
    cov_aux_enable: bool = field(default=False)
    cov_aux_mode: str = field(
        default="plain_cov",
        metadata={
            "help": "Whole-chain covariance auxiliary mode: plain_cov, "
            "trace_norm_cov, diag_shrink_cov, bw, or bw_tau."
        },
    )
    cov_metric: str = field(
        default="mse",
        metadata={"help": "Matrix fitting metric for covariance modes: mse or smooth_l1."},
    )
    cov_aux_factor: Optional[float] = field(
        default=None,
        metadata={
            "help": "Covariance auxiliary factor. If omitted, train_cov.py uses a "
            "default calibrated by covariance mode and teacher-chain mode "
            "(sentence or fixed) to keep the weighted auxiliary contribution "
            "roughly in the 0.01-0.05 range in local smoke tests. Pass 0.0 "
            "explicitly to log the covariance loss without optimizing it."
        },
    )
    cov_aux_warmup_start_ratio: float = field(
        default=0.0,
        metadata={
            "help": "Fraction of total training steps to keep covariance weight at "
            "zero before starting warmup."
        },
    )
    cov_aux_warmup_ratio: float = field(default=0.0)
    cov_shrinkage_rho: float = field(default=0.1)
    cov_bw_tau: float = field(default=1e-4)
    cov_trace_norm_eps: float = field(
        default=1e-8,
        metadata={
            "help": "Trace floor used by trace_norm_cov before dividing each "
            "covariance matrix by its trace."
        },
    )
    cov_bw_normalization: str = field(
        default="feature_dim",
        metadata={
            "help": "Normalization applied to BW / BW-tau scalar losses: "
            "'feature_dim' divides by covariance feature dimension, while "
            "'none' preserves the raw BW value."
        },
    )
    cov_aux_layer_mode: str = field(
        default="last",
        metadata={
            "help": "Hidden-state layer aggregation for covariance auxiliary: "
            "'last' matches the existing behavior, 'all' averages losses across "
            "all hidden-state layers, and 'weighted' uses explicit normalized "
            "layer weights."
        },
    )
    cov_aux_layer_weights: Optional[str] = field(
        default=None,
        metadata={
            "help": "Comma-separated layer weights used only when "
            "cov_aux_layer_mode='weighted'."
        },
    )
    cov_min_chain_length: int = field(default=2)
    cov_linalg_eps: float = field(default=1e-7)
    cov_analysis_enable: bool = field(default=False)
    cov_analysis_save_matrices: bool = field(default=False)
    cov_analysis_save_eigvals: bool = field(default=False)
    cov_analysis_save_grad_stats: bool = field(default=False)
    cov_analysis_max_tasks: int = field(default=4)


class CODICov(CODIGeometry):
    def __init__(self, model_args, training_args, lora_config):
        super().__init__(model_args, training_args, lora_config)
        self.cov_aux_enable = bool(getattr(training_args, "cov_aux_enable", False))
        self.cov_aux_mode = str(
            getattr(training_args, "cov_aux_mode", "plain_cov")
        ).lower()
        self.cov_metric = str(getattr(training_args, "cov_metric", "mse")).lower()
        self.cov_aux_factor = resolve_cov_aux_factor(
            self.cov_aux_mode,
            getattr(training_args, "cov_aux_factor", None),
            latent_count_mode=getattr(training_args, "latent_count_mode", "fixed"),
        )
        self.cov_aux_warmup_start_ratio = float(
            getattr(training_args, "cov_aux_warmup_start_ratio", 0.0)
        )
        self.cov_aux_warmup_ratio = float(
            getattr(training_args, "cov_aux_warmup_ratio", 0.0)
        )
        self.cov_shrinkage_rho = float(
            getattr(training_args, "cov_shrinkage_rho", 0.1)
        )
        self.cov_bw_tau = float(getattr(training_args, "cov_bw_tau", 1e-4))
        self.cov_trace_norm_eps = float(
            getattr(training_args, "cov_trace_norm_eps", 1e-8)
        )
        self.cov_bw_normalization = str(
            getattr(training_args, "cov_bw_normalization", "feature_dim")
        ).lower()
        self.cov_aux_layer_mode = str(
            getattr(training_args, "cov_aux_layer_mode", "last")
        ).lower()
        self.cov_aux_hidden_state_count = None
        self.cov_aux_layer_weights = None
        raw_layer_weights = getattr(training_args, "cov_aux_layer_weights", None)
        if self.cov_aux_enable and self.cov_aux_layer_mode in {"all", "weighted"}:
            self.cov_aux_hidden_state_count = self._resolve_hidden_state_layer_count()
            if self.cov_aux_layer_mode == "weighted":
                self.cov_aux_layer_weights = parse_normalized_layer_weights(
                    raw_layer_weights,
                    self.cov_aux_hidden_state_count,
                )
                if self.cov_aux_layer_weights is None:
                    raise ValueError(
                        "cov_aux_layer_weights are required when "
                        "cov_aux_layer_mode='weighted'."
                    )
            elif raw_layer_weights not in {None, ""}:
                raise ValueError(
                    "cov_aux_layer_weights may only be set when "
                    "cov_aux_layer_mode='weighted'."
                )
        elif self.cov_aux_enable and raw_layer_weights not in {None, ""}:
            raise ValueError(
                "cov_aux_layer_weights may only be set when "
                "cov_aux_layer_mode='weighted'."
            )
        self.cov_min_chain_length = int(
            getattr(training_args, "cov_min_chain_length", 2)
        )
        self.cov_linalg_eps = float(getattr(training_args, "cov_linalg_eps", 1e-7))
        self.cov_analysis_enable = bool(
            getattr(training_args, "cov_analysis_enable", False)
        )
        self.cov_analysis_save_matrices = bool(
            getattr(training_args, "cov_analysis_save_matrices", False)
        )
        self.cov_analysis_save_eigvals = bool(
            getattr(training_args, "cov_analysis_save_eigvals", False)
        )
        self.cov_analysis_save_grad_stats = bool(
            getattr(training_args, "cov_analysis_save_grad_stats", False)
        )
        self.cov_analysis_max_tasks = int(
            getattr(training_args, "cov_analysis_max_tasks", 4)
        )
        self._validate_cov_config()

    def _validate_cov_config(self) -> None:
        if self.cov_aux_mode not in SUPPORTED_COV_AUX_MODES:
            raise ValueError(
                "cov_aux_mode must be one of: "
                f"{', '.join(sorted(SUPPORTED_COV_AUX_MODES))}."
            )
        if self.cov_metric not in SUPPORTED_COV_METRICS:
            raise ValueError(
                "cov_metric must be one of: "
                f"{', '.join(sorted(SUPPORTED_COV_METRICS))}."
            )
        if self.cov_aux_factor < 0.0:
            raise ValueError("cov_aux_factor must be non-negative.")
        if not 0.0 <= self.cov_aux_warmup_start_ratio <= 1.0:
            raise ValueError("cov_aux_warmup_start_ratio must be in [0, 1].")
        if not 0.0 <= self.cov_aux_warmup_ratio <= 1.0:
            raise ValueError("cov_aux_warmup_ratio must be in [0, 1].")
        if (
            self.cov_aux_warmup_ratio > 0.0
            and self.cov_aux_warmup_start_ratio + self.cov_aux_warmup_ratio > 1.0
        ):
            raise ValueError(
                "cov_aux_warmup_start_ratio + cov_aux_warmup_ratio must be <= 1 "
                "when covariance warmup is enabled."
            )
        if not 0.0 <= self.cov_shrinkage_rho <= 1.0:
            raise ValueError("cov_shrinkage_rho must be in [0, 1].")
        if self.cov_bw_tau < 0.0:
            raise ValueError("cov_bw_tau must be non-negative.")
        if self.cov_aux_mode == "bw_tau" and self.cov_bw_tau <= 0.0:
            raise ValueError("cov_bw_tau must be positive when cov_aux_mode='bw_tau'.")
        if self.cov_trace_norm_eps <= 0.0:
            raise ValueError("cov_trace_norm_eps must be positive.")
        if self.cov_bw_normalization not in SUPPORTED_COV_BW_NORMALIZATIONS:
            raise ValueError(
                "cov_bw_normalization must be one of: "
                f"{', '.join(sorted(SUPPORTED_COV_BW_NORMALIZATIONS))}."
            )
        if self.cov_aux_layer_mode not in {"last", "all", "weighted"}:
            raise ValueError(
                "cov_aux_layer_mode must be one of: last, all, weighted."
            )
        if (
            self.cov_aux_enable
            and self.cov_aux_layer_mode in {"all", "weighted"}
            and self.cov_aux_mode
            not in {"plain_cov", "trace_norm_cov", "diag_shrink_cov"}
        ):
            raise ValueError(
                "Layerwise covariance auxiliary currently supports only "
                "plain_cov, trace_norm_cov, and diag_shrink_cov."
            )
        if self.cov_min_chain_length < 2:
            raise ValueError("cov_min_chain_length must be at least 2.")
        if self.cov_linalg_eps <= 0.0:
            raise ValueError("cov_linalg_eps must be positive.")
        if self.cov_analysis_max_tasks <= 0:
            raise ValueError("cov_analysis_max_tasks must be positive.")
        if self.cov_aux_enable and self.geometry_config.geometry_enable:
            raise ValueError(
                "cov_aux_enable and geometry_enable must not be enabled together."
            )

    def _chain_auxiliary_enabled(self) -> bool:
        return self.cov_aux_enable or super()._chain_auxiliary_enabled()

    def _chain_auxiliary_collect_all_layers(self) -> bool:
        return self.cov_aux_enable and self.cov_aux_layer_mode in {"all", "weighted"}

    def _handle_missing_chain_auxiliary_inputs(
        self,
        *,
        missing_inputs: list[str],
    ) -> None:
        if self.cov_aux_enable:
            missing = ", ".join(missing_inputs)
            raise ValueError(
                "cov_aux_enable=True requires teacher chain "
                f"metadata, but these inputs are missing: {missing}."
            )
        super()._handle_missing_chain_auxiliary_inputs(
            missing_inputs=missing_inputs,
        )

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
        if not self.cov_aux_enable:
            return super()._compute_chain_auxiliary(
                student_chain=student_chain,
                teacher_chain=teacher_chain,
                teacher_valid_mask=teacher_valid_mask,
                geometry_effective_latent_count=geometry_effective_latent_count,
                step=step,
                total_steps=total_steps,
            )

        del geometry_effective_latent_count
        cov_stats = self._compute_single_layer_cov_stats(
            student_chain,
            teacher_chain,
            teacher_valid_mask,
        )
        return self._finalize_cov_stats(
            cov_stats,
            step=step,
            total_steps=total_steps,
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
        del geometry_effective_latent_count
        layer_cov_stats = []
        for layer_idx, ref_hidden_state in enumerate(ref_hidden_states):
            if student_layer_steps[layer_idx]:
                student_chain = torch.stack(student_layer_steps[layer_idx], dim=1)
            else:
                student_chain = ref_hidden_state.new_empty(
                    ref_hidden_state.size(0),
                    0,
                    ref_hidden_state.size(-1),
                )
            teacher_chain, teacher_valid_mask = build_teacher_segment_states(
                ref_hidden_state.detach(),
                ref_question_length,
                geometry_segment_lengths,
                teacher_step_mask,
                self.geometry_pooler,
            )
            layer_stats = self._compute_single_layer_cov_stats(
                student_chain,
                teacher_chain,
                teacher_valid_mask,
            )
            # Layerwise aggregation keeps only scalar diagnostics; drop per-layer
            # analysis artifacts immediately to avoid retaining one payload per
            # hidden state in memory at once.
            layer_stats["geometry_artifacts"] = {}
            layer_cov_stats.append(layer_stats)
        cov_stats = self._aggregate_layerwise_cov_stats(layer_cov_stats)
        cov_stats = self._attach_layerwise_cov_metrics(
            cov_stats,
            layer_cov_stats,
        )
        return self._finalize_cov_stats(
            cov_stats,
            step=step,
            total_steps=total_steps,
        )

    def _compute_single_layer_cov_stats(
        self,
        student_chain: torch.Tensor,
        teacher_chain: torch.Tensor,
        teacher_valid_mask: torch.Tensor,
    ) -> dict[str, Any]:
        teacher_chain_lengths = self._resolve_teacher_chain_lengths(teacher_valid_mask)
        return compute_covariance_auxiliary(
            student_chain,
            teacher_chain,
            teacher_chain_lengths=teacher_chain_lengths,
            mode=self.cov_aux_mode,
            metric=self.cov_metric,
            shrinkage_rho=self.cov_shrinkage_rho,
            bw_tau=self.cov_bw_tau,
            bw_normalization=self.cov_bw_normalization,
            trace_norm_eps=getattr(self, "cov_trace_norm_eps", 1e-8),
            min_chain_length=self.cov_min_chain_length,
            linalg_eps=self.cov_linalg_eps,
            analysis_enable=self.cov_analysis_enable,
            analysis_save_matrices=self.cov_analysis_save_matrices,
            analysis_save_eigvals=self.cov_analysis_save_eigvals,
            analysis_save_grad_stats=self.cov_analysis_save_grad_stats,
            analysis_max_tasks=self.cov_analysis_max_tasks,
        )

    def _aggregate_layerwise_cov_stats(
        self,
        layer_cov_stats: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not layer_cov_stats:
            raise ValueError("layer_cov_stats must not be empty.")
        aggregated: dict[str, Any] = {}
        for key, value in layer_cov_stats[0].items():
            if key == "geometry_artifacts":
                aggregated[key] = {}
                continue
            if torch.is_tensor(value):
                aggregated[key] = aggregate_layerwise_losses(
                    [stats[key] for stats in layer_cov_stats],
                    mode=self.cov_aux_layer_mode,
                    layer_weights=self.cov_aux_layer_weights,
                )
                continue
            aggregated[key] = value
        return aggregated

    def _attach_layerwise_cov_metrics(
        self,
        cov_stats: dict[str, Any],
        layer_cov_stats: list[dict[str, Any]],
    ) -> dict[str, Any]:
        attached = dict(cov_stats)
        for layer_idx, layer_stats in enumerate(layer_cov_stats):
            layer_loss = layer_stats.get("cov_aux_loss")
            if torch.is_tensor(layer_loss):
                attached[f"cov_layer_{layer_idx:02d}_loss"] = layer_loss
        return attached

    def _finalize_cov_stats(
        self,
        cov_stats: dict[str, Any],
        *,
        step: Optional[int],
        total_steps: Optional[int],
    ) -> dict[str, Any]:
        warmup_scale = cov_stats["cov_aux_loss"].new_tensor(
            self._resolve_cov_warmup_scale(
                step=step,
                total_steps=total_steps,
                has_cov_signal=bool(cov_stats["cov_valid_sample_count"].item() > 0),
                device=cov_stats["cov_aux_loss"].device,
            )
        )
        factor = warmup_scale * cov_stats["cov_aux_loss"].new_tensor(
            self.cov_aux_factor
        )
        cov_stats["cov_aux_warmup_scale"] = warmup_scale
        cov_stats["cov_aux_factor_effective"] = factor
        cov_stats["cov_aux_contribution"] = cov_stats["cov_aux_loss"] * factor
        return cov_stats

    def _resolve_teacher_chain_lengths(
        self,
        teacher_valid_mask: torch.Tensor,
    ) -> torch.LongTensor:
        mask = teacher_valid_mask.to(dtype=torch.bool)
        if mask.dim() != 2:
            raise ValueError("teacher_valid_mask must have shape [batch, steps].")
        if mask.size(1) == 0:
            return torch.zeros(mask.size(0), dtype=torch.long, device=mask.device)

        counts = mask.sum(dim=1, dtype=torch.long)
        steps = torch.arange(mask.size(1), device=mask.device).unsqueeze(0)
        expected_prefix_mask = steps < counts.unsqueeze(1)
        if not torch.equal(mask, expected_prefix_mask):
            raise ValueError(
                "Covariance auxiliary expects teacher segment validity to form a "
                "contiguous prefix; gapped teacher masks are unsupported."
            )
        return counts

    def _resolve_batch_num_latent(self, geometry_effective_latent_count):
        if self.cov_aux_enable:
            return self.num_latent
        return super()._resolve_batch_num_latent(geometry_effective_latent_count)

    def _select_explain_indices(
        self,
        explain_step_ids: torch.LongTensor,
        explain_step_mask: Optional[torch.Tensor],
        forward_idx: int,
    ) -> torch.LongTensor:
        if (
            self.cov_aux_enable
            and explain_step_ids is not None
            and forward_idx >= explain_step_ids.size(1)
        ):
            return torch.full(
                (explain_step_ids.size(0), 1),
                fill_value=self.tokenizer.pad_token_id,
                dtype=torch.long,
                device=self.codi.device,
            )
        return super()._select_explain_indices(
            explain_step_ids,
            explain_step_mask,
            forward_idx,
        )

    def _resolve_cov_warmup_scale(
        self,
        *,
        step: Optional[int],
        total_steps: Optional[int],
        has_cov_signal: bool,
        device: torch.device,
    ) -> float:
        if self.cov_aux_warmup_ratio <= 0.0:
            return 1.0
        cov_signal = torch.tensor(
            1 if has_cov_signal else 0,
            device=device,
            dtype=torch.int32,
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                cov_signal,
                op=torch.distributed.ReduceOp.MAX,
            )
        if cov_signal.item() <= 0:
            return 0.0
        if step is None or total_steps is None or total_steps <= 0:
            return 1.0
        warmup_start = float(total_steps) * self.cov_aux_warmup_start_ratio
        warmup_span = max(float(total_steps) * self.cov_aux_warmup_ratio, 1.0)
        return min(max((float(int(step) + 1) - warmup_start) / warmup_span, 0.0), 1.0)


__all__ = [
    "CODICov",
    "CovTrainingArguments",
    "DataArguments",
    "DEFAULT_COV_AUX_FACTORS",
    "ModelArguments",
    "resolve_cov_aux_factor",
]
