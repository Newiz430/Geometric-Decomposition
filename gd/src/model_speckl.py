from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Optional

import torch

try:
    from src.model_cov import CODICov, CovTrainingArguments, DataArguments, ModelArguments
    from src.speckl import compute_speckl_auxiliary
except ImportError:
    from gd.src.model_cov import (
        CODICov,
        CovTrainingArguments,
        DataArguments,
        ModelArguments,
    )
    from gd.src.speckl import compute_speckl_auxiliary


DEFAULT_SPECKL_FACTOR = 0.01


@dataclass
class SpecklTrainingArguments(CovTrainingArguments):
    latent_count_mode: str = field(default="sentence", init=False)
    cov_aux_enable: bool = field(default=True, init=False)
    cov_aux_mode: str = field(default="trace_norm_cov", init=False)
    cov_metric: str = field(default="mse", init=False)
    cov_aux_factor: Optional[float] = field(default=0.0, init=False)
    cov_aux_warmup_start_ratio: float = field(default=0.0, init=False)
    cov_aux_warmup_ratio: float = field(default=0.0, init=False)
    cov_shrinkage_rho: float = field(default=0.1, init=False)
    cov_bw_tau: float = field(default=1e-4, init=False)
    cov_trace_norm_eps: float = field(default=1e-8, init=False)
    cov_bw_normalization: str = field(default="feature_dim", init=False)
    cov_aux_layer_mode: str = field(default="last", init=False)
    cov_aux_layer_weights: Optional[str] = field(default=None, init=False)
    cov_min_chain_length: int = field(default=2, init=False)
    cov_linalg_eps: float = field(default=1e-7, init=False)
    cov_analysis_enable: bool = field(default=False, init=False)
    cov_analysis_save_matrices: bool = field(default=False, init=False)
    cov_analysis_save_eigvals: bool = field(default=False, init=False)
    cov_analysis_save_grad_stats: bool = field(default=False, init=False)
    cov_analysis_max_tasks: int = field(default=4, init=False)

    speckl_beta: float = field(
        default=0.0,
        metadata={
            "help": "Power-smoothing exponent for the teacher residual spectrum. "
            "0.0 uses a uniform residual target; 1.0 keeps the teacher residual shape."
        },
    )
    speckl_factor: float = field(
        default=DEFAULT_SPECKL_FACTOR,
        metadata={
            "help": "Weight for the Spectrum-KL auxiliary contribution."
        },
    )
    speckl_eps_prob: float = field(
        default=1e-8,
        metadata={
            "help": "Probability floor used by the Spectrum-KL auxiliary before log()."
        },
    )
    vMF: bool = field(
        default=False,
        metadata={
            "help": "Enable the negative-correlation vMF direction multiplier for "
            "the Spectrum-KL auxiliary."
        },
    )
    speckl_vmf_kappa: float = field(
        default=1.0,
        metadata={
            "help": "Concentration for the negative-correlation vMF direction "
            "multiplier. Only used when vMF=True."
        },
    )
    speckl_min_chain_length: int = field(
        default=2,
        metadata={
            "help": "Minimum teacher sentence-chain length required to activate the "
            "Spectrum-KL auxiliary."
        },
    )
    speckl_warmup_start_ratio: float = field(
        default=0.0,
        metadata={
            "help": "Fraction of total steps to keep the Spectrum-KL weight at zero "
            "before warmup."
        },
    )
    speckl_warmup_ratio: float = field(
        default=0.03,
        metadata={
            "help": "Fraction of total steps used to warm up the Spectrum-KL weight."
        },
    )


class CODISpeckl(CODICov):
    def __init__(self, model_args, training_args, lora_config):
        super().__init__(model_args, training_args, lora_config)
        self.speckl_beta = float(getattr(training_args, "speckl_beta", 0.0))
        self.speckl_factor = float(
            getattr(training_args, "speckl_factor", DEFAULT_SPECKL_FACTOR)
        )
        self.speckl_eps_prob = float(getattr(training_args, "speckl_eps_prob", 1e-8))
        self.speckl_vmf_enable = bool(getattr(training_args, "vMF", False))
        self.speckl_vmf_kappa = float(getattr(training_args, "speckl_vmf_kappa", 1.0))
        self.speckl_min_chain_length = int(
            getattr(training_args, "speckl_min_chain_length", 2)
        )
        self.speckl_warmup_start_ratio = float(
            getattr(training_args, "speckl_warmup_start_ratio", 0.0)
        )
        self.speckl_warmup_ratio = float(
            getattr(training_args, "speckl_warmup_ratio", 0.03)
        )
        self.cov_aux_factor = self.speckl_factor
        self.cov_aux_warmup_start_ratio = self.speckl_warmup_start_ratio
        self.cov_aux_warmup_ratio = self.speckl_warmup_ratio
        self._validate_speckl_config()

    def _validate_speckl_config(self) -> None:
        latent_count_mode = str(
            getattr(self.geometry_config, "latent_count_mode", "fixed")
        ).lower()
        if latent_count_mode != "sentence":
            raise ValueError("train_speckl.py requires sentence-mode teacher chains.")
        if not self.cov_aux_enable:
            raise ValueError("train_speckl.py requires the auxiliary branch to stay enabled.")
        if self.cov_aux_mode != "trace_norm_cov":
            raise ValueError("train_speckl.py fixes cov_aux_mode to 'trace_norm_cov'.")
        if self.cov_metric != "mse":
            raise ValueError("train_speckl.py fixes cov_metric to 'mse'.")
        if self.cov_aux_layer_mode != "last":
            raise ValueError("train_speckl.py currently requires cov_aux_layer_mode='last'.")
        if self.speckl_beta < 0.0:
            raise ValueError("speckl_beta must be non-negative.")
        if self.speckl_factor < 0.0:
            raise ValueError("speckl_factor must be non-negative.")
        if self.speckl_eps_prob <= 0.0:
            raise ValueError("speckl_eps_prob must be positive.")
        if not math.isfinite(self.speckl_vmf_kappa):
            raise ValueError("speckl_vmf_kappa must be finite.")
        if self.speckl_vmf_kappa < 0.0:
            raise ValueError("speckl_vmf_kappa must be non-negative.")
        if self.speckl_min_chain_length < 2:
            raise ValueError("speckl_min_chain_length must be at least 2.")
        if not 0.0 <= self.speckl_warmup_start_ratio <= 1.0:
            raise ValueError("speckl_warmup_start_ratio must be in [0, 1].")
        if not 0.0 <= self.speckl_warmup_ratio <= 1.0:
            raise ValueError("speckl_warmup_ratio must be in [0, 1].")
        if (
            self.speckl_warmup_ratio > 0.0
            and self.speckl_warmup_start_ratio + self.speckl_warmup_ratio > 1.0
        ):
            raise ValueError(
                "speckl_warmup_start_ratio + speckl_warmup_ratio must be <= 1."
            )
        if getattr(self, "num_latent", 0) < 2:
            raise ValueError("train_speckl.py requires num_latent >= 2.")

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

    def _compute_single_layer_cov_stats(
        self,
        student_chain: torch.Tensor,
        teacher_chain: torch.Tensor,
        teacher_valid_mask: torch.Tensor,
    ) -> dict[str, Any]:
        teacher_chain_lengths = self._resolve_teacher_chain_lengths(teacher_valid_mask)
        return compute_speckl_auxiliary(
            student_chain,
            teacher_chain,
            teacher_chain_lengths=teacher_chain_lengths,
            speckl_beta=self.speckl_beta,
            speckl_eps_prob=self.speckl_eps_prob,
            speckl_vmf_enable=self.speckl_vmf_enable,
            speckl_vmf_kappa=self.speckl_vmf_kappa,
            min_teacher_chain_length=self.speckl_min_chain_length,
            trace_norm_eps=self.cov_trace_norm_eps,
            linalg_eps=self.cov_linalg_eps,
        )

    def _finalize_cov_stats(
        self,
        cov_stats: dict[str, Any],
        *,
        step: Optional[int],
        total_steps: Optional[int],
    ) -> dict[str, Any]:
        cov_stats = super()._finalize_cov_stats(
            cov_stats,
            step=step,
            total_steps=total_steps,
        )
        factor = cov_stats["cov_aux_factor_effective"]
        runtime = cov_stats.get("cov_runtime_diagnostics")
        main_for_contribution = cov_stats.get(
            "cov_speckl_main_loss_weighted_mean",
            cov_stats["cov_speckl_main_loss_mean"],
        )
        residual_for_contribution = cov_stats.get(
            "cov_speckl_residual_loss_weighted_mean",
            cov_stats["cov_speckl_residual_loss_mean"],
        )
        main_contribution = main_for_contribution * factor
        residual_contribution = residual_for_contribution * factor
        cov_stats["cov_speckl_main_contribution"] = main_contribution
        cov_stats["cov_speckl_residual_contribution"] = residual_contribution
        cov_stats["cov_speckl_total_contribution"] = cov_stats["cov_aux_contribution"]
        if isinstance(runtime, dict):
            runtime["speckl_main_contribution"] = float(main_contribution.detach().cpu())
            runtime["speckl_residual_contribution"] = float(
                residual_contribution.detach().cpu()
            )
            runtime["speckl_total_contribution"] = float(
                cov_stats["cov_aux_contribution"].detach().cpu()
            )
        return cov_stats


__all__ = [
    "CODISpeckl",
    "DEFAULT_SPECKL_FACTOR",
    "SpecklTrainingArguments",
    "DataArguments",
    "ModelArguments",
]
