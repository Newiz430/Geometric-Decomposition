from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Any

import torch
import torch.nn.functional as F

try:
    from src.cov_core import (
        _adjacent_edge_mse,
        _center_chain_prefix,
        _masked_mean,
        _promote_linalg_dtype,
        _teacher_active_subspace_from_centered_chain,
        _top_cov_eigvals_from_centered_chain,
        _trace,
        build_chain_covariances_from_lengths,
    )
except ImportError:
    from gd.src.cov_core import (
        _adjacent_edge_mse,
        _center_chain_prefix,
        _masked_mean,
        _promote_linalg_dtype,
        _teacher_active_subspace_from_centered_chain,
        _top_cov_eigvals_from_centered_chain,
        _trace,
        build_chain_covariances_from_lengths,
    )


_SPECKL_VMF_MAX_EXPONENT = 20.0
_SPECKL_VMF_POWER_ITERATIONS = 8


def compute_speckl_auxiliary(
    student_chain: torch.Tensor,
    teacher_chain: torch.Tensor,
    *,
    teacher_chain_lengths: torch.Tensor,
    speckl_beta: float = 0.0,
    speckl_eps_prob: float = 1e-8,
    speckl_vmf_enable: bool = False,
    speckl_vmf_kappa: float = 1.0,
    min_teacher_chain_length: int = 2,
    trace_norm_eps: float = 1e-8,
    linalg_eps: float = 1e-7,
) -> dict[str, Any]:
    if student_chain.dim() != 3:
        raise ValueError("student_chain must have shape [batch, steps, hidden].")
    if teacher_chain.dim() != 3:
        raise ValueError("teacher_chain must have shape [batch, steps, hidden].")
    if student_chain.size(0) != teacher_chain.size(0):
        raise ValueError("student_chain and teacher_chain must share batch size.")
    if teacher_chain_lengths.dim() != 1 or teacher_chain_lengths.size(0) != teacher_chain.size(0):
        raise ValueError("teacher_chain_lengths must have shape [batch].")
    if speckl_beta < 0.0:
        raise ValueError("speckl_beta must be non-negative.")
    if speckl_eps_prob <= 0.0:
        raise ValueError("speckl_eps_prob must be positive.")
    if not math.isfinite(float(speckl_vmf_kappa)):
        raise ValueError("speckl_vmf_kappa must be finite.")
    if speckl_vmf_kappa < 0.0:
        raise ValueError("speckl_vmf_kappa must be non-negative.")
    if min_teacher_chain_length < 2:
        raise ValueError("min_teacher_chain_length must be at least 2.")
    if trace_norm_eps <= 0.0:
        raise ValueError("trace_norm_eps must be positive.")
    if linalg_eps <= 0.0:
        raise ValueError("linalg_eps must be positive.")

    zero = student_chain.new_zeros(())
    stats = _empty_speckl_stats(zero)
    work_student = _promote_linalg_dtype(student_chain)
    work_teacher = _promote_linalg_dtype(teacher_chain).detach()

    batch_size, student_chain_length, hidden_dim = work_student.shape
    student_chain_lengths = torch.full(
        (batch_size,),
        student_chain_length,
        dtype=torch.long,
        device=student_chain.device,
    )
    teacher_chain_lengths = teacher_chain_lengths.to(
        device=teacher_chain.device,
        dtype=torch.long,
    )

    student_cov = build_chain_covariances_from_lengths(
        student_chain,
        student_chain_lengths,
        min_chain_length=2,
    )
    teacher_cov = build_chain_covariances_from_lengths(
        teacher_chain.detach(),
        teacher_chain_lengths,
        min_chain_length=2,
    )
    student_mats = student_cov.covariances
    teacher_mats = teacher_cov.covariances

    all_student_samples = torch.ones(
        batch_size,
        dtype=torch.bool,
        device=student_chain.device,
    )
    all_teacher_samples = torch.ones(
        batch_size,
        dtype=torch.bool,
        device=teacher_chain.device,
    )
    student_counts_float = student_cov.counts
    teacher_counts_float = teacher_cov.counts
    stats["cov_student_chain_length_mean"] = _masked_mean(
        student_counts_float,
        all_student_samples,
        zero,
    )
    stats["cov_teacher_chain_length_mean"] = _masked_mean(
        teacher_counts_float,
        all_teacher_samples,
        zero,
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

    if batch_size == 0 or student_chain_length == 0:
        stats["cov_aux_loss"] = _graph_connected_zero(student_chain)
        stats["cov_runtime_diagnostics"] = {
            "mode": "speckl",
            "status": "no_valid_pair",
        }
        return stats

    total_losses: list[torch.Tensor] = []
    valid_mask: list[bool] = []
    teacher_top_eigvals_all: list[torch.Tensor] = []
    student_top_eigvals_all: list[torch.Tensor] = []
    teacher_main_ratio_values: list[torch.Tensor] = []
    student_main_ratio_values: list[torch.Tensor] = []
    teacher_residual_mass_values: list[torch.Tensor] = []
    student_residual_mass_values: list[torch.Tensor] = []
    residual_rank_values: list[torch.Tensor] = []
    main_loss_values: list[torch.Tensor] = []
    residual_loss_values: list[torch.Tensor] = []
    weighted_main_loss_values: list[torch.Tensor] = []
    weighted_residual_loss_values: list[torch.Tensor] = []
    vmf_cos_values: list[torch.Tensor] = []
    vmf_weight_values: list[torch.Tensor] = []

    runtime_diagnostics = None
    runtime_priority = None
    original_student_finite = torch.isfinite(work_student).flatten(start_dim=1).all(dim=1)
    original_teacher_finite = torch.isfinite(work_teacher).flatten(start_dim=1).all(dim=1)

    with _autocast_disabled_for_linalg(work_student):
        safe_student = torch.nan_to_num(
            work_student,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).to(dtype=torch.float32)
        safe_teacher = torch.nan_to_num(
            work_teacher,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).to(dtype=torch.float32)

        for batch_idx in range(batch_size):
            batch_zero = _graph_connected_zero(student_chain[batch_idx])
            student_length = int(student_chain_lengths[batch_idx].item())
            teacher_length = int(teacher_chain_lengths[batch_idx].item())
            student_chain_finite = bool(original_student_finite[batch_idx].item())
            teacher_chain_finite = bool(original_teacher_finite[batch_idx].item())
            student_stats_valid = bool(student_cov.valid_mask[batch_idx].item()) and student_chain_finite
            teacher_stats_valid = bool(teacher_cov.valid_mask[batch_idx].item()) and teacher_chain_finite
            target_rank = min(
                max(student_length - 1, 0),
                max(teacher_length - 1, 0),
                hidden_dim,
            )

            centered_student = None
            student_top_eigvals = None
            if student_stats_valid and target_rank > 0:
                centered_student = _center_chain_prefix(
                    safe_student[batch_idx],
                    student_length,
                ).to(dtype=torch.float32)
                student_top_eigvals = _top_cov_eigvals_from_centered_chain(
                    centered_student,
                    student_length,
                    target_rank,
                )

            centered_teacher = None
            teacher_top_eigvals = None
            teacher_axis = None
            teacher_effective_rank = 0
            if teacher_stats_valid and target_rank > 0:
                centered_teacher = _center_chain_prefix(
                    safe_teacher[batch_idx],
                    teacher_length,
                ).to(dtype=torch.float32)
                teacher_top_eigvals, teacher_basis, teacher_effective_rank = (
                    _teacher_active_subspace_from_centered_chain(
                        centered_teacher,
                        teacher_length,
                        target_rank,
                        linalg_eps,
                    )
                )
                if teacher_effective_rank > 0:
                    teacher_axis = F.normalize(
                        teacher_basis[:, 0],
                        dim=0,
                        eps=linalg_eps,
                    )

            speckl_valid = (
                student_stats_valid
                and teacher_stats_valid
                and student_length >= 2
                and teacher_length >= min_teacher_chain_length
                and centered_student is not None
                and teacher_axis is not None
                and teacher_top_eigvals is not None
                and teacher_top_eigvals.numel() > 0
            )

            rho_t = None
            a_s = None
            teacher_residual_dist = None
            student_residual_ratios = None
            main_loss_raw = batch_zero
            residual_loss_raw = batch_zero
            total_loss_raw = batch_zero
            vmf_cos = None
            vmf_weight = batch_zero.new_tensor(1.0)
            residual_rank = 0

            if speckl_valid:
                student_trace = _trace(student_mats[batch_idx : batch_idx + 1])[0]
                teacher_trace = _trace(teacher_mats[batch_idx : batch_idx + 1])[0]
                projected_student_axis = centered_student @ teacher_axis
                teacher_top1 = teacher_top_eigvals[0]
                axis_student_var = projected_student_axis.pow(2).sum() / float(student_length)
                rho_t = teacher_top1 / (teacher_trace + trace_norm_eps)
                a_s = axis_student_var / (student_trace + trace_norm_eps)
                main_loss_raw = -(rho_t * torch.log(a_s + speckl_eps_prob))

                residual_rank = max(int(teacher_effective_rank) - 1, 0)
                if residual_rank > 0:
                    teacher_residual_eigs = teacher_top_eigvals[1 : 1 + residual_rank]
                    teacher_residual_weights = (teacher_residual_eigs + trace_norm_eps).pow(
                        speckl_beta
                    )
                    teacher_residual_dist = teacher_residual_weights / teacher_residual_weights.sum().clamp_min(
                        trace_norm_eps
                    )
                    projected_student = centered_student - projected_student_axis.unsqueeze(1) * teacher_axis.unsqueeze(0)
                    student_residual_eigs = _top_cov_eigvals_from_centered_chain(
                        projected_student,
                        student_length,
                        residual_rank,
                    )
                    student_residual_ratios = student_residual_eigs / (
                        student_trace + trace_norm_eps
                    )
                    residual_loss_raw = -(
                        (1.0 - rho_t)
                        * (
                            teacher_residual_dist
                            * torch.log(student_residual_ratios + speckl_eps_prob)
                        ).sum()
                    )
                total_loss_raw = main_loss_raw + residual_loss_raw
                total_loss = total_loss_raw
                if speckl_vmf_enable:
                    student_axis = _power_iteration_axis_from_centered_chain(
                        centered_student,
                        student_length,
                        teacher_axis,
                        linalg_eps,
                    )
                    teacher_anchor = _farthest_chronological_anchor(
                        safe_teacher[batch_idx],
                        teacher_length,
                        linalg_eps,
                    )
                    if student_axis is not None and teacher_anchor is not None:
                        vmf_weight, vmf_cos = _vmf_negative_correlation_weight(
                            teacher_axis,
                            student_axis,
                            teacher_anchor,
                            kappa=speckl_vmf_kappa,
                            eps=linalg_eps,
                        )
                        total_loss = total_loss * vmf_weight
                teacher_top_eigvals_all.append(teacher_top_eigvals[0 : max(teacher_effective_rank, 1)])
                if student_top_eigvals is not None:
                    student_top_eigvals_all.append(student_top_eigvals[0 : max(target_rank, 1)])
                teacher_main_ratio_values.append(rho_t)
                student_main_ratio_values.append(a_s)
                teacher_residual_mass_values.append(1.0 - rho_t)
                if student_residual_ratios is None:
                    student_residual_mass_values.append(batch_zero)
                else:
                    student_residual_mass_values.append(student_residual_ratios.sum())
                residual_rank_values.append(
                    batch_zero.new_tensor(float(residual_rank))
                )
                main_loss_values.append(main_loss_raw)
                residual_loss_values.append(residual_loss_raw)
                weighted_main_loss_values.append(main_loss_raw * vmf_weight)
                weighted_residual_loss_values.append(residual_loss_raw * vmf_weight)
                if speckl_vmf_enable:
                    vmf_weight_values.append(vmf_weight)
                if vmf_cos is not None:
                    vmf_cos_values.append(vmf_cos)
            else:
                total_loss = batch_zero

            total_losses.append(total_loss)
            valid_mask.append(speckl_valid)

            candidate_priority = (
                int(speckl_valid),
                residual_rank,
                teacher_length,
            )
            if runtime_priority is None or candidate_priority > runtime_priority:
                runtime_priority = candidate_priority
                runtime_diagnostics = {
                    "mode": "speckl",
                    "status": (
                        "ok"
                        if speckl_valid and residual_rank > 0
                        else ("main_only" if speckl_valid else "invalid_alignment")
                    ),
                    "student_stats_valid": student_stats_valid,
                    "teacher_stats_valid": teacher_stats_valid,
                    "student_length": student_length,
                    "teacher_length": teacher_length,
                    "target_rank": target_rank,
                    "teacher_effective_rank": teacher_effective_rank,
                    "residual_rank": residual_rank,
                    "teacher_trace": (
                        float(_trace(teacher_mats[batch_idx : batch_idx + 1])[0].detach().cpu())
                        if teacher_stats_valid
                        else None
                    ),
                    "student_trace": (
                        float(_trace(student_mats[batch_idx : batch_idx + 1])[0].detach().cpu())
                        if student_stats_valid
                        else None
                    ),
                    "teacher_top_eigvals": (
                        teacher_top_eigvals.detach().cpu().tolist()
                        if teacher_top_eigvals is not None
                        else None
                    ),
                    "student_top_eigvals": (
                        student_top_eigvals.detach().cpu().tolist()
                        if student_top_eigvals is not None
                        else None
                    ),
                    "teacher_main_ratio_target": (
                        float(rho_t.detach().cpu()) if rho_t is not None else None
                    ),
                    "student_main_ratio": (
                        float(a_s.detach().cpu()) if a_s is not None else None
                    ),
                    "teacher_residual_distribution": (
                        teacher_residual_dist.detach().cpu().tolist()
                        if teacher_residual_dist is not None
                        else []
                    ),
                    "student_residual_ratios": (
                        student_residual_ratios.detach().cpu().tolist()
                        if student_residual_ratios is not None
                        else []
                    ),
                    "speckl_main_loss_raw": float(main_loss_raw.detach().cpu()),
                    "speckl_residual_loss_raw": float(residual_loss_raw.detach().cpu()),
                    "speckl_total_loss_raw": float(total_loss_raw.detach().cpu()),
                    "speckl_total_loss_weighted": float(total_loss.detach().cpu()),
                    "speckl_vmf_enabled": bool(speckl_vmf_enable),
                    "speckl_vmf_cos": (
                        float(vmf_cos.detach().cpu()) if vmf_cos is not None else None
                    ),
                    "speckl_vmf_weight": (
                        float(vmf_weight.detach().cpu()) if speckl_vmf_enable else 1.0
                    ),
                    "student_edge_mse": (
                        _adjacent_edge_mse(student_chain[batch_idx], student_length)
                        if student_stats_valid
                        else None
                    ),
                    "teacher_edge_mse": (
                        _adjacent_edge_mse(teacher_chain[batch_idx], teacher_length)
                        if teacher_stats_valid
                        else None
                    ),
                }

    mask_tensor = torch.tensor(
        valid_mask,
        device=student_chain.device,
        dtype=torch.bool,
    )
    stats["cov_valid_sample_count"] = mask_tensor.sum().to(dtype=zero.dtype)
    stats["cov_aux_loss"] = _masked_mean(
        torch.stack(total_losses),
        mask_tensor,
        zero,
        preserve_graph=True,
        reference=student_chain,
    )
    if teacher_main_ratio_values:
        stats["cov_speckl_target_main_ratio_mean"] = _masked_mean(
            torch.stack(teacher_main_ratio_values),
            torch.ones(
                len(teacher_main_ratio_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if student_main_ratio_values:
        stats["cov_speckl_student_main_ratio_mean"] = _masked_mean(
            torch.stack(student_main_ratio_values),
            torch.ones(
                len(student_main_ratio_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if teacher_residual_mass_values:
        stats["cov_speckl_target_residual_mass_mean"] = _masked_mean(
            torch.stack(teacher_residual_mass_values),
            torch.ones(
                len(teacher_residual_mass_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if student_residual_mass_values:
        stats["cov_speckl_student_residual_mass_mean"] = _masked_mean(
            torch.stack(student_residual_mass_values),
            torch.ones(
                len(student_residual_mass_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if residual_rank_values:
        stats["cov_speckl_residual_rank_mean"] = _masked_mean(
            torch.stack(residual_rank_values),
            torch.ones(
                len(residual_rank_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if main_loss_values:
        stats["cov_speckl_main_loss_mean"] = _masked_mean(
            torch.stack(main_loss_values),
            torch.ones(
                len(main_loss_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if residual_loss_values:
        stats["cov_speckl_residual_loss_mean"] = _masked_mean(
            torch.stack(residual_loss_values),
            torch.ones(
                len(residual_loss_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if weighted_main_loss_values:
        stats["cov_speckl_main_loss_weighted_mean"] = _masked_mean(
            torch.stack(weighted_main_loss_values),
            torch.ones(
                len(weighted_main_loss_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if weighted_residual_loss_values:
        stats["cov_speckl_residual_loss_weighted_mean"] = _masked_mean(
            torch.stack(weighted_residual_loss_values),
            torch.ones(
                len(weighted_residual_loss_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if vmf_cos_values:
        stats["cov_speckl_vmf_cos_mean"] = _masked_mean(
            torch.stack(vmf_cos_values),
            torch.ones(
                len(vmf_cos_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if vmf_weight_values:
        stats["cov_speckl_vmf_weight_mean"] = _masked_mean(
            torch.stack(vmf_weight_values),
            torch.ones(
                len(vmf_weight_values),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if teacher_top_eigvals_all:
        stats["cov_teacher_top1_mean"] = _masked_mean(
            torch.stack([values[0] for values in teacher_top_eigvals_all]),
            torch.ones(
                len(teacher_top_eigvals_all),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )
    if student_top_eigvals_all:
        stats["cov_student_top1_mean"] = _masked_mean(
            torch.stack([values[0] for values in student_top_eigvals_all]),
            torch.ones(
                len(student_top_eigvals_all),
                dtype=torch.bool,
                device=student_chain.device,
            ),
            zero,
        )

    stats["geometry_artifacts"] = {}
    stats["cov_runtime_diagnostics"] = runtime_diagnostics or {
        "mode": "speckl",
        "status": "no_valid_pair",
    }
    return stats


def _empty_speckl_stats(zero: torch.Tensor) -> dict[str, Any]:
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
        "cov_teacher_top1_mean": zero,
        "cov_student_top1_mean": zero,
        "cov_speckl_target_main_ratio_mean": zero,
        "cov_speckl_student_main_ratio_mean": zero,
        "cov_speckl_target_residual_mass_mean": zero,
        "cov_speckl_student_residual_mass_mean": zero,
        "cov_speckl_residual_rank_mean": zero,
        "cov_speckl_main_loss_mean": zero,
        "cov_speckl_residual_loss_mean": zero,
        "cov_speckl_vmf_cos_mean": zero,
        "cov_speckl_vmf_weight_mean": zero + 1.0,
        "cov_speckl_main_contribution": zero,
        "cov_speckl_residual_contribution": zero,
        "cov_speckl_total_contribution": zero,
        "geometry_artifacts": {},
    }


def _graph_connected_zero(reference: torch.Tensor) -> torch.Tensor:
    safe_reference = torch.nan_to_num(
        reference,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return safe_reference.sum() * 0.0


def _principal_axis_from_centered_chain(
    centered_chain: torch.Tensor,
    count: int,
    eig_floor: float,
) -> torch.Tensor | None:
    _, basis, effective_rank = _teacher_active_subspace_from_centered_chain(
        centered_chain,
        count,
        1,
        eig_floor,
    )
    if effective_rank <= 0:
        return None
    return F.normalize(basis[:, 0], dim=0, eps=eig_floor)


def _power_iteration_axis_from_centered_chain(
    centered_chain: torch.Tensor,
    count: int,
    init_axis: torch.Tensor,
    eps: float,
    *,
    iterations: int = _SPECKL_VMF_POWER_ITERATIONS,
) -> torch.Tensor | None:
    if count < 2:
        return None
    axis = F.normalize(
        init_axis.detach().to(device=centered_chain.device, dtype=centered_chain.dtype),
        dim=0,
        eps=eps,
    )
    for _ in range(iterations):
        next_axis = centered_chain.transpose(0, 1) @ (centered_chain @ axis)
        next_axis = next_axis / float(count)
        next_axis = torch.nan_to_num(next_axis, nan=0.0, posinf=0.0, neginf=0.0)
        norm = torch.linalg.vector_norm(next_axis)
        axis = next_axis / norm.clamp_min(eps)
    return F.normalize(axis, dim=0, eps=eps)


def _farthest_chronological_anchor(
    chain: torch.Tensor,
    count: int,
    eps: float,
) -> torch.Tensor | None:
    if count < 2:
        return None
    prefix = chain[:count]
    diffs = prefix.unsqueeze(0) - prefix.unsqueeze(1)
    sq_dists = diffs.pow(2).sum(dim=-1)
    mask = torch.triu(
        torch.ones(
            count,
            count,
            dtype=torch.bool,
            device=chain.device,
        ),
        diagonal=1,
    )
    if not bool(mask.any().item()):
        return None
    flat_index = sq_dists.masked_fill(~mask, -1.0).argmax()
    start = flat_index // count
    end = flat_index % count
    anchor = diffs[start, end]
    if not bool(torch.isfinite(anchor).all().item()):
        return None
    if float(torch.linalg.vector_norm(anchor).detach().cpu()) <= eps:
        return None
    return anchor


def _orient_axis_by_anchor(
    axis: torch.Tensor,
    anchor: torch.Tensor,
) -> torch.Tensor:
    sign = torch.where(
        torch.dot(axis, anchor) < 0.0,
        axis.new_tensor(-1.0),
        axis.new_tensor(1.0),
    )
    return sign * axis


def _vmf_negative_correlation_weight(
    teacher_axis: torch.Tensor,
    student_axis: torch.Tensor,
    anchor: torch.Tensor,
    *,
    kappa: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    anchor = F.normalize(anchor, dim=0, eps=eps)
    teacher_mu = _orient_axis_by_anchor(teacher_axis, anchor)
    student_mu = _orient_axis_by_anchor(student_axis, anchor)
    cosine = torch.sum(teacher_mu * student_mu).clamp(-1.0, 1.0)
    exponent = (float(kappa) * torch.relu(-cosine)).clamp(
        max=_SPECKL_VMF_MAX_EXPONENT
    )
    weight = torch.exp(exponent)
    return weight, cosine


def _autocast_disabled_for_linalg(tensor: torch.Tensor):
    if tensor.device.type in {"cpu", "cuda"}:
        return torch.amp.autocast(device_type=tensor.device.type, enabled=False)
    return nullcontext()


__all__ = [
    "compute_speckl_auxiliary",
]
