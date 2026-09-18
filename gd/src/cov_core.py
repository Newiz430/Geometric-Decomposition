from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


SUPPORTED_COV_AUX_MODES = {
    "plain_cov",
    "trace_norm_cov",
    "diag_shrink_cov",
    "bw",
    "bw_tau",
}
SUPPORTED_COV_METRICS = {"mse", "smooth_l1"}
SUPPORTED_COV_BW_NORMALIZATIONS = {"feature_dim", "none"}
COV_AUX_MODE_IDS = {
    "plain_cov": 0,
    "diag_shrink_cov": 1,
    "bw": 2,
    "bw_tau": 3,
    "trace_norm_cov": 4,
}


@dataclass
class ChainCovarianceBatch:
    covariances: torch.Tensor
    valid_mask: torch.Tensor
    counts: torch.Tensor


def build_chain_covariances(
    chain: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    min_chain_length: int = 2,
    eps: float = 1e-8,
) -> ChainCovarianceBatch:
    if chain.dim() != 3:
        raise ValueError("chain must have shape [batch, steps, hidden].")
    if valid_mask.dim() != 2:
        raise ValueError("valid_mask must have shape [batch, steps].")
    if chain.shape[:2] != valid_mask.shape:
        raise ValueError("chain and valid_mask batch/step dimensions must match.")
    if min_chain_length < 1:
        raise ValueError("min_chain_length must be positive.")

    work_chain = _promote_linalg_dtype(chain)
    original_finite = torch.isfinite(work_chain).flatten(start_dim=1).all(dim=1)
    safe_chain = torch.nan_to_num(
        work_chain,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    mask = valid_mask.to(device=chain.device, dtype=torch.bool)
    counts = mask.sum(dim=1).to(dtype=work_chain.dtype)
    valid_samples = counts >= float(min_chain_length)

    weighted_mask = mask.to(dtype=work_chain.dtype).unsqueeze(-1)
    safe_counts = counts.clamp_min(1.0)
    mean = (safe_chain * weighted_mask).sum(dim=1) / safe_counts.unsqueeze(-1)
    centered = (safe_chain - mean.unsqueeze(1)) * weighted_mask
    cov = centered.transpose(1, 2) @ centered / safe_counts.view(-1, 1, 1)
    cov = symmetrize(cov)

    finite = torch.isfinite(cov).flatten(start_dim=1).all(dim=1)
    valid_samples = valid_samples & original_finite & finite
    cov = torch.where(valid_samples.view(-1, 1, 1), cov, torch.zeros_like(cov))
    return ChainCovarianceBatch(
        covariances=cov,
        valid_mask=valid_samples,
        counts=counts,
    )


def build_chain_covariances_from_lengths(
    chain: torch.Tensor,
    chain_lengths: torch.Tensor | None = None,
    *,
    min_chain_length: int = 2,
    eps: float = 1e-8,
) -> ChainCovarianceBatch:
    if chain.dim() != 3:
        raise ValueError("chain must have shape [batch, steps, hidden].")
    if chain_lengths is None:
        chain_lengths = torch.full(
            (chain.size(0),),
            chain.size(1),
            dtype=torch.long,
            device=chain.device,
        )
    if chain_lengths.dim() != 1 or chain_lengths.size(0) != chain.size(0):
        raise ValueError("chain_lengths must have shape [batch].")
    if chain.size(1) == 0:
        valid_mask = torch.zeros(
            chain.size(0),
            0,
            dtype=torch.bool,
            device=chain.device,
        )
        return build_chain_covariances(
            chain,
            valid_mask,
            min_chain_length=min_chain_length,
            eps=eps,
        )

    steps = torch.arange(chain.size(1), device=chain.device).unsqueeze(0)
    safe_lengths = chain_lengths.to(device=chain.device, dtype=torch.long).clamp(
        min=0,
        max=chain.size(1),
    )
    valid_mask = steps < safe_lengths.unsqueeze(1)
    return build_chain_covariances(
        chain,
        valid_mask,
        min_chain_length=min_chain_length,
        eps=eps,
    )


def compute_covariance_auxiliary(
    student_chain: torch.Tensor,
    teacher_chain: torch.Tensor,
    *,
    teacher_chain_lengths: torch.Tensor | None = None,
    mode: str,
    metric: str = "mse",
    shrinkage_rho: float = 0.0,
    bw_tau: float = 0.0,
    bw_normalization: str = "feature_dim",
    trace_norm_eps: float = 1e-8,
    min_chain_length: int = 2,
    linalg_eps: float = 1e-7,
    analysis_enable: bool = False,
    analysis_save_matrices: bool = False,
    analysis_save_eigvals: bool = False,
    analysis_save_grad_stats: bool = False,
    analysis_max_tasks: int = 4,
) -> dict[str, Any]:
    mode = mode.lower()
    metric = metric.lower()
    if mode not in SUPPORTED_COV_AUX_MODES:
        raise ValueError(f"Unsupported cov auxiliary mode: {mode}")
    if metric not in SUPPORTED_COV_METRICS:
        raise ValueError(f"Unsupported cov metric: {metric}")
    if bw_normalization not in SUPPORTED_COV_BW_NORMALIZATIONS:
        raise ValueError(
            "Unsupported bw normalization: "
            f"{bw_normalization!r}. Expected one of "
            f"{sorted(SUPPORTED_COV_BW_NORMALIZATIONS)}."
        )
    if not 0.0 <= shrinkage_rho <= 1.0:
        raise ValueError("shrinkage_rho must be in [0, 1].")
    if bw_tau < 0.0:
        raise ValueError("bw_tau must be non-negative.")
    if trace_norm_eps <= 0.0:
        raise ValueError("trace_norm_eps must be positive.")
    if analysis_max_tasks <= 0:
        raise ValueError("analysis_max_tasks must be positive.")

    zero = student_chain.new_zeros(())
    stats: dict[str, Any] = _empty_cov_stats(zero)
    stats["cov_aux_mode_id"] = zero.new_tensor(float(COV_AUX_MODE_IDS[mode]))
    artifacts: dict[str, Any] = _empty_cov_artifacts(
        mode,
        metric,
        bw_normalization=bw_normalization,
    )

    student_cov = build_chain_covariances_from_lengths(
        student_chain,
        min_chain_length=min_chain_length,
        eps=linalg_eps,
    )
    teacher_cov = build_chain_covariances_from_lengths(
        teacher_chain.detach(),
        teacher_chain_lengths,
        min_chain_length=min_chain_length,
        eps=linalg_eps,
    )
    student_mats = student_cov.covariances
    teacher_mats = teacher_cov.covariances
    pair_mask = student_cov.valid_mask & teacher_cov.valid_mask
    valid_count = pair_mask.sum()
    all_student_samples = torch.ones_like(student_cov.valid_mask, dtype=torch.bool)
    all_teacher_samples = torch.ones_like(teacher_cov.valid_mask, dtype=torch.bool)
    stats["cov_valid_sample_count"] = valid_count.to(dtype=zero.dtype)
    stats["cov_student_chain_length_mean"] = _masked_mean(
        student_cov.counts, all_student_samples, zero
    )
    stats["cov_teacher_chain_length_mean"] = _masked_mean(
        teacher_cov.counts, all_teacher_samples, zero
    )
    stats["cov_student_trace_mean"] = _masked_mean(
        _trace(student_mats),
        student_cov.valid_mask,
        zero,
    )
    stats["cov_teacher_trace_mean"] = _masked_mean(
        _trace(teacher_mats),
        teacher_cov.valid_mask,
        zero,
    )

    if mode == "trace_norm_cov":
        active_losses = _compute_trace_norm_block_mode_losses(
            student_chain,
            teacher_chain,
            student_mats,
            teacher_mats,
            student_cov.counts,
            teacher_cov.counts,
            student_cov.valid_mask,
            teacher_cov.valid_mask,
            pair_mask,
            metric=metric,
            trace_norm_eps=trace_norm_eps,
            linalg_eps=linalg_eps,
        )
    else:
        active_losses = _compute_mode_losses(
            student_mats,
            teacher_mats,
            mode=mode,
            metric=metric,
            shrinkage_rho=shrinkage_rho,
            bw_tau=bw_tau,
            bw_normalization=bw_normalization,
            trace_norm_eps=trace_norm_eps,
            linalg_eps=linalg_eps,
        )
    cov_loss = _masked_mean(
        active_losses["active"],
        pair_mask,
        zero,
        preserve_graph=True,
        reference=student_chain,
    )
    stats["cov_aux_loss"] = cov_loss
    _record_active_mode_stat(stats, mode, cov_loss)

    if analysis_enable:
        diagnostic_losses = _compute_analysis_losses(
            student_mats,
            teacher_mats,
            student_chain,
            teacher_chain,
            student_cov.counts,
            teacher_cov.counts,
            student_cov.valid_mask,
            teacher_cov.valid_mask,
            pair_mask,
            metric=metric,
            shrinkage_rho=shrinkage_rho,
            bw_tau=bw_tau,
            bw_normalization=bw_normalization,
            trace_norm_eps=trace_norm_eps,
            linalg_eps=linalg_eps,
        )
        if mode == "trace_norm_cov":
            diagnostic_losses["cov_trace_norm_loss"] = active_losses["active"]
        for key, value in diagnostic_losses.items():
            stats[key] = _masked_mean(value, pair_mask, zero)
        valid_student_mats = student_mats.detach()[pair_mask]
        valid_teacher_mats = teacher_mats.detach()[pair_mask]
        valid_student_effective_mats = active_losses.get(
            "student_effective",
            student_mats,
        ).detach()[pair_mask]
        valid_teacher_effective_mats = active_losses.get(
            "teacher_effective",
            teacher_mats,
        ).detach()[pair_mask]
        valid_active_losses = active_losses["active"].detach()[pair_mask]
        artifacts["probes"] = _build_analysis_probes(
            valid_student_mats,
            valid_teacher_mats,
            valid_student_effective_mats,
            valid_teacher_effective_mats,
            valid_active_losses,
            save_matrices=analysis_save_matrices,
            save_eigvals=analysis_save_eigvals,
            max_tasks=analysis_max_tasks,
        )
        if analysis_save_grad_stats and student_chain.requires_grad:
            grad = torch.autograd.grad(
                cov_loss,
                student_chain,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if grad is not None and torch.isfinite(grad).all():
                stats["cov_aux_grad_norm"] = torch.linalg.vector_norm(grad)
                stats["cov_aux_grad_abs_max"] = grad.abs().max()

    _attach_cov_artifacts(
        stats,
        artifacts,
        analysis_enable=analysis_enable,
    )
    stats["cov_runtime_diagnostics"] = active_losses.get("runtime_diagnostics")
    return stats


def diagonal_target_shrinkage(covariances: torch.Tensor, rho: float) -> torch.Tensor:
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1].")
    diag = torch.diag_embed(covariances.diagonal(dim1=-2, dim2=-1))
    return symmetrize((1.0 - rho) * covariances + rho * diag)


def trace_normalize_covariances(
    covariances: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    if eps <= 0.0:
        raise ValueError("eps must be positive.")
    sym = symmetrize(_promote_linalg_dtype(covariances))
    traces = _trace(sym).clamp_min(eps).view(-1, 1, 1)
    normalized = sym / traces
    return symmetrize(normalized)


def bures_wasserstein_squared(
    student_covariances: torch.Tensor,
    teacher_covariances: torch.Tensor,
    *,
    tau: float = 0.0,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tau < 0.0:
        raise ValueError("tau must be non-negative.")
    student = symmetrize(_promote_linalg_dtype(student_covariances))
    teacher = symmetrize(_promote_linalg_dtype(teacher_covariances))
    if student.shape != teacher.shape:
        raise ValueError("student and teacher covariance shapes must match.")
    if tau > 0.0:
        eye = torch.eye(student.size(-1), device=student.device, dtype=student.dtype)
        student = symmetrize(student + tau * eye)

    teacher_root = matrix_sqrt_psd(teacher, eps=eps)
    middle = symmetrize(teacher_root @ student @ teacher_root)
    middle_root = matrix_sqrt_psd(middle, eps=eps)
    bw2 = _trace(student) + _trace(teacher) - 2.0 * _trace(middle_root)
    return bw2.clamp_min(0.0), student


def matrix_sqrt_psd(matrix: torch.Tensor, *, eps: float = 1e-7) -> torch.Tensor:
    sym = symmetrize(_promote_linalg_dtype(matrix))
    eigvals, eigvecs = torch.linalg.eigh(sym)
    sqrt_vals = eigvals.clamp_min(0.0).sqrt()
    root = eigvecs @ torch.diag_embed(sqrt_vals) @ eigvecs.transpose(-1, -2)
    return symmetrize(root)


def symmetrize(matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * (matrix + matrix.transpose(-1, -2))


def _graph_connected_zero(reference: torch.Tensor) -> torch.Tensor:
    safe_reference = torch.nan_to_num(
        reference,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return safe_reference.sum() * 0.0


def _compute_mode_losses(
    student_mats: torch.Tensor,
    teacher_mats: torch.Tensor,
    *,
    mode: str,
    metric: str,
    shrinkage_rho: float,
    bw_tau: float,
    bw_normalization: str,
    trace_norm_eps: float,
    linalg_eps: float,
) -> dict[str, torch.Tensor]:
    if mode == "plain_cov":
        return {
            "active": _matrix_fit_losses(student_mats, teacher_mats, metric=metric),
            "student_effective": student_mats,
            "teacher_effective": teacher_mats,
        }
    if mode == "trace_norm_cov":
        student_eff = trace_normalize_covariances(student_mats, eps=trace_norm_eps)
        teacher_eff = trace_normalize_covariances(teacher_mats, eps=trace_norm_eps)
        return {
            "active": _matrix_fit_losses(student_eff, teacher_eff, metric=metric),
            "student_effective": student_eff,
            "teacher_effective": teacher_eff,
        }
    if mode == "diag_shrink_cov":
        student_eff = diagonal_target_shrinkage(student_mats, shrinkage_rho)
        teacher_eff = diagonal_target_shrinkage(teacher_mats, shrinkage_rho)
        return {
            "active": _matrix_fit_losses(student_eff, teacher_eff, metric=metric),
            "student_effective": student_eff,
            "teacher_effective": teacher_eff,
        }
    if mode == "bw":
        bw2, student_eff = bures_wasserstein_squared(
            student_mats,
            teacher_mats,
            tau=0.0,
            eps=linalg_eps,
        )
        return {
            "active": _normalize_bw_losses(
                bw2,
                student_mats,
                normalization=bw_normalization,
            ),
            "student_effective": student_eff,
            "teacher_effective": teacher_mats,
        }
    if mode == "bw_tau":
        bw2, student_eff = bures_wasserstein_squared(
            student_mats,
            teacher_mats,
            tau=bw_tau,
            eps=linalg_eps,
        )
        return {
            "active": _normalize_bw_losses(
                bw2,
                student_mats,
                normalization=bw_normalization,
            ),
            "student_effective": student_eff,
            "teacher_effective": teacher_mats,
        }
    raise ValueError(f"Unsupported cov auxiliary mode: {mode}")


def _compute_analysis_losses(
    student_mats: torch.Tensor,
    teacher_mats: torch.Tensor,
    student_chain: torch.Tensor,
    teacher_chain: torch.Tensor,
    student_counts: torch.Tensor,
    teacher_counts: torch.Tensor,
    student_valid_mask: torch.Tensor,
    teacher_valid_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    metric: str,
    shrinkage_rho: float,
    bw_tau: float,
    bw_normalization: str,
    trace_norm_eps: float,
    linalg_eps: float,
) -> dict[str, torch.Tensor]:
    shrink_student = diagonal_target_shrinkage(student_mats, shrinkage_rho)
    shrink_teacher = diagonal_target_shrinkage(teacher_mats, shrinkage_rho)
    trace_norm_losses = _compute_trace_norm_block_mode_losses(
        student_chain,
        teacher_chain,
        student_mats,
        teacher_mats,
        student_counts,
        teacher_counts,
        student_valid_mask,
        teacher_valid_mask,
        pair_mask,
        metric=metric,
        trace_norm_eps=trace_norm_eps,
        linalg_eps=linalg_eps,
    )["active"]
    raw_bw, _ = bures_wasserstein_squared(
        student_mats,
        teacher_mats,
        tau=0.0,
        eps=linalg_eps,
    )
    tau_bw, _ = bures_wasserstein_squared(
        student_mats,
        teacher_mats,
        tau=bw_tau,
        eps=linalg_eps,
    )
    return {
        "cov_plain_loss": _matrix_fit_losses(student_mats, teacher_mats, metric=metric),
        "cov_trace_norm_loss": trace_norm_losses,
        "cov_diag_shrink_loss": _matrix_fit_losses(
            shrink_student,
            shrink_teacher,
            metric=metric,
        ),
        "cov_bw_loss": _normalize_bw_losses(
            raw_bw,
            student_mats,
            normalization=bw_normalization,
        ),
        "cov_bw_tau_loss": _normalize_bw_losses(
            tau_bw,
            student_mats,
            normalization=bw_normalization,
        ),
    }


def _matrix_fit_losses(
    student_mats: torch.Tensor,
    teacher_mats: torch.Tensor,
    *,
    metric: str,
) -> torch.Tensor:
    if metric == "mse":
        losses = F.mse_loss(student_mats, teacher_mats, reduction="none")
    elif metric == "smooth_l1":
        losses = F.smooth_l1_loss(student_mats, teacher_mats, reduction="none")
    else:
        raise ValueError(f"Unsupported cov metric: {metric}")
    return losses.flatten(start_dim=1).mean(dim=1)


def _normalize_bw_losses(
    bw_losses: torch.Tensor,
    student_mats: torch.Tensor,
    *,
    normalization: str,
) -> torch.Tensor:
    if normalization == "none":
        return bw_losses
    if normalization == "feature_dim":
        feature_dim = float(student_mats.size(-1))
        return bw_losses / feature_dim
    raise ValueError(
        "Unsupported bw normalization: "
        f"{normalization!r}. Expected one of "
        f"{sorted(SUPPORTED_COV_BW_NORMALIZATIONS)}."
    )


def _record_active_mode_stat(
    stats: dict[str, Any],
    mode: str,
    cov_loss: torch.Tensor,
) -> None:
    if mode == "plain_cov":
        stats["cov_plain_loss"] = cov_loss
    elif mode == "trace_norm_cov":
        stats["cov_trace_norm_loss"] = cov_loss
    elif mode == "diag_shrink_cov":
        stats["cov_diag_shrink_loss"] = cov_loss
    elif mode == "bw":
        stats["cov_bw_loss"] = cov_loss
    elif mode == "bw_tau":
        stats["cov_bw_tau_loss"] = cov_loss


def _build_analysis_probes(
    student_mats: torch.Tensor,
    teacher_mats: torch.Tensor,
    student_effective_mats: torch.Tensor,
    teacher_effective_mats: torch.Tensor,
    active_losses: torch.Tensor,
    *,
    save_matrices: bool,
    save_eigvals: bool,
    max_tasks: int,
) -> list[dict[str, Any]]:
    probe_count = min(max_tasks, student_mats.size(0))
    probes: list[dict[str, Any]] = []
    for idx in range(probe_count):
        probe: dict[str, Any] = {
            "index": idx,
            "cov_aux_loss": float(active_losses[idx].detach().cpu()),
        }
        if save_matrices:
            probe["student_covariance"] = student_mats[idx].detach().cpu().tolist()
            probe["teacher_covariance"] = teacher_mats[idx].detach().cpu().tolist()
            probe["student_effective_covariance"] = (
                student_effective_mats[idx].detach().cpu().tolist()
            )
            probe["teacher_effective_covariance"] = (
                teacher_effective_mats[idx].detach().cpu().tolist()
            )
        if save_eigvals:
            probe["student_eigvals"] = (
                torch.linalg.eigvalsh(symmetrize(student_mats[idx]))
                .detach()
                .cpu()
                .tolist()
            )
            probe["teacher_eigvals"] = (
                torch.linalg.eigvalsh(symmetrize(teacher_mats[idx]))
                .detach()
                .cpu()
                .tolist()
            )
            probe["student_effective_eigvals"] = (
                torch.linalg.eigvalsh(symmetrize(student_effective_mats[idx]))
                .detach()
                .cpu()
                .tolist()
            )
            probe["teacher_effective_eigvals"] = (
                torch.linalg.eigvalsh(symmetrize(teacher_effective_mats[idx]))
                .detach()
                .cpu()
                .tolist()
            )
        probes.append(probe)
    return probes


def _compute_trace_norm_block_mode_losses(
    student_chain: torch.Tensor,
    teacher_chain: torch.Tensor,
    student_mats: torch.Tensor,
    teacher_mats: torch.Tensor,
    student_counts: torch.Tensor,
    teacher_counts: torch.Tensor,
    student_valid_mask: torch.Tensor,
    teacher_valid_mask: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    metric: str,
    trace_norm_eps: float,
    linalg_eps: float,
) -> dict[str, Any]:
    student_effective = trace_normalize_covariances(student_mats, eps=trace_norm_eps)
    teacher_effective = trace_normalize_covariances(teacher_mats, eps=trace_norm_eps)
    active_losses: list[torch.Tensor] = []
    runtime_diagnostics = None
    longest_teacher = -1

    for batch_idx in range(student_chain.size(0)):
        batch_zero = _graph_connected_zero(student_chain[batch_idx])
        student_length = int(student_counts[batch_idx].item())
        teacher_length = int(teacher_counts[batch_idx].item())
        student_valid = bool(student_valid_mask[batch_idx].item())
        teacher_valid = bool(teacher_valid_mask[batch_idx].item())
        pair_valid = bool(pair_mask[batch_idx].item())
        trace_student = _trace(student_mats[batch_idx : batch_idx + 1])[0]
        trace_teacher = _trace(teacher_mats[batch_idx : batch_idx + 1])[0]

        teacher_top_rank = min(
            max(teacher_length - 1, 0),
            student_chain.size(-1),
        )
        teacher_top_eigvals_list: list[float] = []
        if teacher_valid and teacher_top_rank > 0:
            teacher_top_eigvals_list = _top_cov_eigvals_from_centered_chain(
                _center_chain_prefix(
                    teacher_chain[batch_idx].detach(),
                    teacher_length,
                ),
                teacher_length,
                teacher_top_rank,
            ).detach().cpu().tolist()

        if not pair_valid:
            active_losses.append(batch_zero)
            if teacher_valid and teacher_length > longest_teacher:
                longest_teacher = teacher_length
                runtime_diagnostics = {
                    "mode": "trace_norm_cov",
                    "status": "student_invalid",
                    "pair_valid": False,
                    "student_stats_valid": False,
                    "teacher_stats_valid": True,
                    "student_length": student_length,
                    "teacher_length": teacher_length,
                    "r": None,
                    "r_target": None,
                    "teacher_trace": float(trace_teacher.detach().cpu()),
                    "student_trace": None,
                    "teacher_top_eigvals": teacher_top_eigvals_list,
                    "student_top_eigvals": None,
                    "student_teacher_basis_block_diag": None,
                    "student_teacher_basis_block": None,
                    "student_edge_mse": None,
                    "teacher_edge_mse": _adjacent_edge_mse(
                        teacher_chain[batch_idx],
                        teacher_length,
                    ),
                }
            continue

        target_rank = min(
            max(student_length - 1, 0),
            max(teacher_length - 1, 0),
            student_chain.size(-1),
        )
        if target_rank <= 0:
            active_losses.append(batch_zero)
            continue

        centered_student = _center_chain_prefix(student_chain[batch_idx], student_length)
        centered_teacher = _center_chain_prefix(
            teacher_chain[batch_idx].detach(),
            teacher_length,
        )
        teacher_top_eigvals, teacher_basis, effective_rank = (
            _teacher_active_subspace_from_centered_chain(
                centered_teacher,
                teacher_length,
                target_rank,
                linalg_eps,
            )
        )
        student_top_eigvals = _top_cov_eigvals_from_centered_chain(
            centered_student,
            student_length,
            target_rank,
        )

        if effective_rank <= 0:
            loss_value = batch_zero
            student_block_diag = []
            student_block_matrix = []
        else:
            active_basis = teacher_basis[:, :effective_rank]
            projected_student = centered_student @ active_basis
            student_block = symmetrize(
                projected_student.transpose(0, 1) @ projected_student
                / float(student_length)
            ) / (trace_student + trace_norm_eps)
            teacher_diag = teacher_top_eigvals[:effective_rank] / (
                trace_teacher + trace_norm_eps
            )
            target_block = torch.diag(teacher_diag)
            loss_value = _block_fit_loss(
                student_block,
                target_block,
                metric=metric,
            )
            student_block_diag = (
                student_block.diagonal(dim1=-2, dim2=-1).detach().cpu().tolist()
            )
            student_block_matrix = student_block.detach().cpu().tolist()
        active_losses.append(loss_value)

        if teacher_length > longest_teacher:
            longest_teacher = teacher_length
            runtime_diagnostics = {
                "mode": "trace_norm_cov",
                "pair_valid": True,
                "student_stats_valid": True,
                "teacher_stats_valid": True,
                "student_length": student_length,
                "teacher_length": teacher_length,
                "r": effective_rank,
                "r_target": target_rank,
                "teacher_trace": float(trace_teacher.detach().cpu()),
                "student_trace": float(trace_student.detach().cpu()),
                "teacher_top_eigvals": teacher_top_eigvals.detach().cpu().tolist(),
                "student_top_eigvals": student_top_eigvals.detach().cpu().tolist(),
                "student_teacher_basis_block_diag": student_block_diag,
                "student_teacher_basis_block": student_block_matrix,
                "student_edge_mse": _adjacent_edge_mse(
                    student_chain[batch_idx],
                    student_length,
                ),
                "teacher_edge_mse": _adjacent_edge_mse(
                    teacher_chain[batch_idx],
                    teacher_length,
                ),
            }

    if runtime_diagnostics is None:
        runtime_diagnostics = {"mode": "trace_norm_cov", "status": "no_valid_pair"}

    return {
        "active": torch.stack(active_losses),
        "student_effective": student_effective,
        "teacher_effective": teacher_effective,
        "runtime_diagnostics": runtime_diagnostics,
    }


def _center_chain_prefix(chain: torch.Tensor, count: int) -> torch.Tensor:
    if count <= 0:
        return chain.new_empty((0, chain.size(-1)))
    prefix = _promote_linalg_dtype(chain[:count])
    prefix = torch.nan_to_num(prefix, nan=0.0, posinf=0.0, neginf=0.0)
    return prefix - prefix.mean(dim=0, keepdim=True)


def _teacher_active_subspace_from_centered_chain(
    centered_chain: torch.Tensor,
    count: int,
    target_rank: int,
    eig_floor: float,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    gram = symmetrize(centered_chain @ centered_chain.transpose(0, 1) / float(count))
    eigvals, eigvecs = torch.linalg.eigh(gram)
    eigvals = torch.flip(eigvals, dims=[0]).clamp_min(0.0)
    eigvecs = torch.flip(eigvecs, dims=[1])
    top_eigvals = eigvals[:target_rank]
    effective_rank = int((top_eigvals > eig_floor).sum().item())
    if effective_rank <= 0:
        empty_basis = centered_chain.new_empty((centered_chain.size(-1), 0))
        return top_eigvals, empty_basis, 0

    positive_vals = top_eigvals[:effective_rank].clamp_min(eig_floor)
    positive_vecs = eigvecs[:, :effective_rank]
    basis = centered_chain.transpose(0, 1) @ positive_vecs
    basis = basis / torch.sqrt(positive_vals).unsqueeze(0)
    basis = basis / (float(count) ** 0.5)
    return top_eigvals, basis, effective_rank


def _top_cov_eigvals_from_centered_chain(
    centered_chain: torch.Tensor,
    count: int,
    target_rank: int,
) -> torch.Tensor:
    gram = symmetrize(centered_chain @ centered_chain.transpose(0, 1) / float(count))
    eigvals = torch.linalg.eigvalsh(gram)
    eigvals = torch.flip(eigvals, dims=[0]).clamp_min(0.0)
    return eigvals[:target_rank]


def _block_fit_loss(
    student_block: torch.Tensor,
    teacher_block: torch.Tensor,
    *,
    metric: str,
) -> torch.Tensor:
    if metric == "mse":
        return (student_block - teacher_block).pow(2).mean()
    if metric == "smooth_l1":
        return F.smooth_l1_loss(student_block, teacher_block, reduction="mean")
    raise ValueError(f"Unsupported cov metric: {metric}")


def _adjacent_edge_mse(chain: torch.Tensor, count: int) -> list[float]:
    if count <= 1:
        return []
    deltas = _promote_linalg_dtype(chain[1:count] - chain[: count - 1])
    deltas = torch.nan_to_num(deltas, nan=0.0, posinf=0.0, neginf=0.0)
    return deltas.pow(2).mean(dim=-1).detach().cpu().tolist()


def _empty_cov_stats(zero: torch.Tensor) -> dict[str, Any]:
    return {
        "geometry_loss_raw": zero,
        "geometry_loss_weighted": zero,
        "geometry_loss_warmup_scale": zero,
        "geometry_loss_factor_effective": zero,
        "geometry_valid_window_count": zero,
        "cov_aux_loss": zero,
        "cov_aux_contribution": zero,
        "cov_aux_factor_effective": zero,
        "cov_aux_warmup_scale": zero,
        "cov_valid_sample_count": zero,
        "cov_student_chain_length_mean": zero,
        "cov_teacher_chain_length_mean": zero,
        "cov_student_trace_mean": zero,
        "cov_teacher_trace_mean": zero,
    }


def _empty_cov_artifacts(
    mode: str,
    metric: str,
    *,
    bw_normalization: str,
) -> dict[str, Any]:
    return {
        "cov_aux_mode": mode,
        "cov_metric": metric,
        "cov_bw_normalization": bw_normalization,
        "probes": [],
    }


def _attach_cov_artifacts(
    stats: dict[str, Any],
    artifacts: dict[str, Any],
    *,
    analysis_enable: bool,
) -> None:
    if analysis_enable:
        stats["geometry_artifacts"] = {"covariance_auxiliary": artifacts}
    else:
        stats["geometry_artifacts"] = {}


def _masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    zero: torch.Tensor,
    *,
    preserve_graph: bool = False,
    reference: torch.Tensor | None = None,
) -> torch.Tensor:
    mask_values = mask.to(device=values.device, dtype=values.dtype)
    safe_values = torch.nan_to_num(
        values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    masked_values = safe_values * mask_values
    if preserve_graph:
        denominator = mask_values.sum().clamp_min(1.0)
        masked_mean = masked_values.sum() / denominator
        graph_zero = _graph_connected_zero(values if reference is None else reference)
        has_valid = (mask_values.sum() > 0).to(dtype=masked_mean.dtype)
        return has_valid * masked_mean + (masked_mean.new_tensor(1.0) - has_valid) * graph_zero
    if not bool(mask.any().item()):
        return zero
    return masked_values.sum() / mask_values.sum()


def _trace(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1)


def _promote_linalg_dtype(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype in (torch.float16, torch.bfloat16):
        return tensor.to(torch.float32)
    return tensor
