from __future__ import annotations

from typing import Dict, Optional

import torch

from .config import GeometryConfig
from .difference import difference_anchor_index
from .diagnostics import discrete_curvature, discrete_torsion, summarize_chain_geometry
from .metrics import compute_geometry_distance, reduce_masked_losses
from .objects import build_geometry_object
from .svd import CompactSVDResult, compact_svd
from .windows import build_local_windows


def analyze_geometry_alignment(
    student_chain: torch.Tensor,
    teacher_chain: torch.Tensor,
    *,
    valid_mask: torch.Tensor,
    geometry_config: GeometryConfig,
    probe_samples: Optional[int] = None,
    artifact_feature_limit: int = 64,
) -> Dict[str, object]:
    zero = student_chain.new_zeros(())
    stats = {
        "geometry_loss_raw": zero,
        "geometry_loss_weighted": zero,
        "geometry_valid_window_count": zero,
        "geometry_student_object_fro_mean": zero,
        "geometry_teacher_object_fro_mean": zero,
        "geometry_object_diff_fro_mean": zero,
        "geometry_student_object_abs_mean": zero,
        "geometry_teacher_object_abs_mean": zero,
        "geometry_object_diff_abs_mean": zero,
        "geometry_student_sigma_mean": zero,
        "geometry_teacher_sigma_mean": zero,
        "geometry_sigma_diff_mean": zero,
        "teacher_curvature_mean": zero,
        "student_curvature_mean": zero,
        "curvature_abs_diff_mean": zero,
        "teacher_torsion_mean": zero,
        "student_torsion_mean": zero,
        "torsion_abs_diff_mean": zero,
    }
    artifacts = {
        "geometry_object": geometry_config.geometry_object,
        "geometry_metric": geometry_config.geometry_metric,
        "geometry_normalization": geometry_config.geometry_normalization,
        "geometry_difference_scheme": geometry_config.geometry_difference_scheme,
        "probes": [],
    }

    if student_chain.numel() == 0 or teacher_chain.numel() == 0:
        stats["geometry_artifacts"] = artifacts
        return stats

    compare_len = min(student_chain.size(1), teacher_chain.size(1), valid_mask.size(1))
    if compare_len == 0:
        stats["geometry_artifacts"] = artifacts
        return stats

    student_chain = student_chain[:, :compare_len, :]
    teacher_chain = teacher_chain[:, :compare_len, :]
    valid_mask = valid_mask[:, :compare_len].to(dtype=torch.bool)
    window_anchor_offset = (
        difference_anchor_index(
            geometry_config.geometry_window_size,
            geometry_config.geometry_difference_scheme,
        )
        if geometry_config.geometry_object == "difference"
        else geometry_config.geometry_window_size // 2
    )

    chain_diagnostics = summarize_chain_geometry(
        teacher_chain,
        student_chain,
        teacher_valid_mask=valid_mask,
        student_valid_mask=valid_mask,
    )
    stats.update(
        {
            "teacher_curvature_mean": _batch_scalar_mean(
                chain_diagnostics["teacher_curvature_mean"]
            ),
            "student_curvature_mean": _batch_scalar_mean(
                chain_diagnostics["student_curvature_mean"]
            ),
            "curvature_abs_diff_mean": _batch_scalar_mean(
                chain_diagnostics["curvature_abs_diff_mean"]
            ),
            "teacher_torsion_mean": _batch_scalar_mean(
                chain_diagnostics["teacher_torsion_mean"]
            ),
            "student_torsion_mean": _batch_scalar_mean(
                chain_diagnostics["student_torsion_mean"]
            ),
            "torsion_abs_diff_mean": _batch_scalar_mean(
                chain_diagnostics["torsion_abs_diff_mean"]
            ),
        }
    )

    student_windows = build_local_windows(
        student_chain,
        window_size=geometry_config.geometry_window_size,
        valid_mask=valid_mask,
        anchor_offset=window_anchor_offset,
    )
    teacher_windows = build_local_windows(
        teacher_chain,
        window_size=geometry_config.geometry_window_size,
        valid_mask=valid_mask,
        anchor_offset=window_anchor_offset,
    )
    valid_window_mask = student_windows.valid_mask & teacher_windows.valid_mask
    stats["geometry_valid_window_count"] = valid_window_mask.sum().to(dtype=zero.dtype)
    if student_windows.centered_windows.numel() == 0:
        stats["geometry_artifacts"] = artifacts
        return stats
    if not valid_window_mask.any():
        stats["geometry_artifacts"] = artifacts
        return stats

    student_valid_svd = None
    teacher_valid_svd = None
    if geometry_config.geometry_object == "difference":
        student_valid_object = build_geometry_object(
            None,
            geometry_object=geometry_config.geometry_object,
            normalization=geometry_config.geometry_normalization,
            windows=student_windows.windows[valid_window_mask],
            difference_scheme=geometry_config.geometry_difference_scheme,
        )
        teacher_valid_object = build_geometry_object(
            None,
            geometry_object=geometry_config.geometry_object,
            normalization=geometry_config.geometry_normalization,
            windows=teacher_windows.windows[valid_window_mask],
            difference_scheme=geometry_config.geometry_difference_scheme,
        )
    else:
        student_valid_svd = compact_svd(
            student_windows.centered_windows[valid_window_mask],
            trunc_rank=geometry_config.svd_trunc_rank,
        )
        teacher_valid_svd = compact_svd(
            teacher_windows.centered_windows[valid_window_mask],
            trunc_rank=geometry_config.svd_trunc_rank,
        )
        student_valid_object = build_geometry_object(
            student_valid_svd,
            geometry_object=geometry_config.geometry_object,
            normalization=geometry_config.geometry_normalization,
            difference_scheme=geometry_config.geometry_difference_scheme,
        )
        teacher_valid_object = build_geometry_object(
            teacher_valid_svd,
            geometry_object=geometry_config.geometry_object,
            normalization=geometry_config.geometry_normalization,
            difference_scheme=geometry_config.geometry_difference_scheme,
        )
    object_diff_valid = student_valid_object - teacher_valid_object

    window_losses = compute_geometry_distance(
        student_valid_object,
        teacher_valid_object,
        metric=geometry_config.geometry_metric,
        procrustes_group=geometry_config.geometry_procrustes_group,
    )
    geometry_loss_raw = reduce_masked_losses(
        window_losses,
        reduction="mean",
    )
    stats["geometry_loss_raw"] = geometry_loss_raw
    stats["geometry_loss_weighted"] = (
        geometry_loss_raw * geometry_config.geometry_loss_factor
    )
    stats["geometry_student_object_fro_mean"] = _matrix_norm_mean(student_valid_object)
    stats["geometry_teacher_object_fro_mean"] = _matrix_norm_mean(teacher_valid_object)
    stats["geometry_object_diff_fro_mean"] = _matrix_norm_mean(object_diff_valid)
    stats["geometry_student_object_abs_mean"] = _value_mean(student_valid_object.abs())
    stats["geometry_teacher_object_abs_mean"] = _value_mean(teacher_valid_object.abs())
    stats["geometry_object_diff_abs_mean"] = _value_mean(object_diff_valid.abs())
    if student_valid_svd is not None and teacher_valid_svd is not None:
        stats["geometry_student_sigma_mean"] = _value_mean(student_valid_svd.masked_s)
        stats["geometry_teacher_sigma_mean"] = _value_mean(teacher_valid_svd.masked_s)
        stats["geometry_sigma_diff_mean"] = _value_mean(
            (student_valid_svd.masked_s - teacher_valid_svd.masked_s).abs()
        )
        student_svd = _scatter_svd_result(
            student_valid_svd,
            valid_window_mask=valid_window_mask,
            rows=student_windows.centered_windows.size(-2),
            cols=student_windows.centered_windows.size(-1),
        )
        teacher_svd = _scatter_svd_result(
            teacher_valid_svd,
            valid_window_mask=valid_window_mask,
            rows=teacher_windows.centered_windows.size(-2),
            cols=teacher_windows.centered_windows.size(-1),
        )
    else:
        student_svd = None
        teacher_svd = None
    student_object = _scatter_window_values(student_valid_object, valid_window_mask)
    teacher_object = _scatter_window_values(teacher_valid_object, valid_window_mask)
    object_diff = _scatter_window_values(object_diff_valid, valid_window_mask)

    artifacts["probes"] = _build_probe_artifacts(
        student_chain=student_chain,
        teacher_chain=teacher_chain,
        valid_mask=valid_mask,
        student_object=student_object,
        teacher_object=teacher_object,
        object_diff=object_diff,
        student_svd=student_svd,
        teacher_svd=teacher_svd,
        valid_window_mask=valid_window_mask,
        probe_samples=(
            geometry_config.geometry_probe_samples
            if probe_samples is None
            else probe_samples
        ),
        artifact_feature_limit=artifact_feature_limit,
    )
    stats["geometry_artifacts"] = artifacts
    return stats


def _build_probe_artifacts(
    *,
    student_chain: torch.Tensor,
    teacher_chain: torch.Tensor,
    valid_mask: torch.Tensor,
    student_object: torch.Tensor,
    teacher_object: torch.Tensor,
    object_diff: torch.Tensor,
    student_svd,
    teacher_svd,
    valid_window_mask: torch.Tensor,
    probe_samples: int,
    artifact_feature_limit: int,
):
    probes = []
    valid_positions = valid_window_mask.nonzero(as_tuple=False)
    for probe_index, position in enumerate(valid_positions[:probe_samples]):
        batch_idx = int(position[0].item())
        window_idx = int(position[1].item())
        sample_valid = valid_mask[batch_idx]
        sample_teacher = teacher_chain[batch_idx, sample_valid]
        sample_student = student_chain[batch_idx, sample_valid]
        teacher_curvature, _ = discrete_curvature(sample_teacher.unsqueeze(0))
        student_curvature, _ = discrete_curvature(sample_student.unsqueeze(0))
        teacher_torsion, _ = discrete_torsion(sample_teacher.unsqueeze(0))
        student_torsion, _ = discrete_torsion(sample_student.unsqueeze(0))
        teacher_coords, student_coords = _project_chain_pair(sample_teacher, sample_student)
        probes.append(
            {
                "probe_index": probe_index,
                "batch_index": batch_idx,
                "window_index": window_idx,
                "teacher_object": _limit_matrix(teacher_object[batch_idx, window_idx], artifact_feature_limit),
                "student_object": _limit_matrix(student_object[batch_idx, window_idx], artifact_feature_limit),
                "object_diff": _limit_matrix(object_diff[batch_idx, window_idx], artifact_feature_limit),
                "teacher_singular_values": (
                    teacher_svd.masked_s[batch_idx, window_idx].detach().cpu()
                    if teacher_svd is not None
                    else torch.empty(0)
                ),
                "student_singular_values": (
                    student_svd.masked_s[batch_idx, window_idx].detach().cpu()
                    if student_svd is not None
                    else torch.empty(0)
                ),
                "teacher_projected_chain": teacher_coords.detach().cpu(),
                "student_projected_chain": student_coords.detach().cpu(),
                "teacher_curvature": teacher_curvature.squeeze(0).detach().cpu(),
                "student_curvature": student_curvature.squeeze(0).detach().cpu(),
                "curvature_abs_diff": (teacher_curvature - student_curvature).abs().squeeze(0).detach().cpu(),
                "teacher_torsion": teacher_torsion.squeeze(0).detach().cpu(),
                "student_torsion": student_torsion.squeeze(0).detach().cpu(),
                "torsion_abs_diff": (teacher_torsion - student_torsion).abs().squeeze(0).detach().cpu(),
            }
        )
    return probes


def _project_chain_pair(teacher_chain: torch.Tensor, student_chain: torch.Tensor):
    combined = torch.cat([teacher_chain, student_chain], dim=0)
    centered = combined - combined.mean(dim=0, keepdim=True)
    if centered.size(0) == 0:
        empty = combined.new_empty(0, 3)
        return empty, empty
    svd_result = compact_svd(centered.unsqueeze(0), trunc_rank=3)
    basis = svd_result.v[0]
    centered = centered.to(dtype=basis.dtype)
    coords = centered @ basis
    coords = _pad_last_dim(coords, 3)
    teacher_len = teacher_chain.size(0)
    return coords[:teacher_len], coords[teacher_len:]


def _masked_matrix_norm_mean(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    norms = torch.linalg.matrix_norm(values, ord="fro", dim=(-2, -1))
    return _masked_value_mean(norms, valid_mask)


def _masked_abs_mean(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    flat = values.abs().flatten(start_dim=2).mean(dim=-1)
    return _masked_value_mean(flat, valid_mask)


def _masked_value_mean(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0 or valid_mask.numel() == 0:
        return values.new_zeros(())
    expanded_mask = valid_mask
    while expanded_mask.dim() < values.dim():
        expanded_mask = expanded_mask.unsqueeze(-1)
    masked_values = values.masked_fill(~expanded_mask, 0)
    denom = expanded_mask.sum().clamp_min(1)
    return masked_values.sum() / denom.to(dtype=masked_values.dtype)


def _batch_scalar_mean(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_zeros(())
    return values.mean()


def _matrix_norm_mean(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_zeros(())
    norms = torch.linalg.matrix_norm(values, ord="fro", dim=(-2, -1))
    return norms.mean()


def _value_mean(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_zeros(())
    return values.mean()


def _limit_matrix(value: torch.Tensor, feature_limit: int) -> torch.Tensor:
    if value.dim() != 2:
        return value.detach().cpu()
    return value[:feature_limit, :feature_limit].detach().cpu()


def _pad_last_dim(value: torch.Tensor, size: int) -> torch.Tensor:
    if value.size(-1) >= size:
        return value[..., :size]
    padding = value.new_zeros(*value.shape[:-1], size - value.size(-1))
    return torch.cat([value, padding], dim=-1)


def _scatter_window_values(
    valid_values: torch.Tensor,
    valid_window_mask: torch.Tensor,
) -> torch.Tensor:
    output = valid_values.new_zeros(*valid_window_mask.shape, *valid_values.shape[1:])
    output[valid_window_mask] = valid_values
    return output


def _scatter_svd_result(
    valid_svd: CompactSVDResult,
    *,
    valid_window_mask: torch.Tensor,
    rows: int,
    cols: int,
) -> CompactSVDResult:
    max_rank = valid_svd.max_rank
    batch_shape = valid_window_mask.shape
    u = valid_svd.u.new_zeros(*batch_shape, rows, max_rank)
    s = valid_svd.s.new_zeros(*batch_shape, max_rank)
    vh = valid_svd.vh.new_zeros(*batch_shape, max_rank, cols)
    ranks = valid_svd.ranks.new_zeros(*batch_shape)

    u[valid_window_mask] = valid_svd.u
    s[valid_window_mask] = valid_svd.s
    vh[valid_window_mask] = valid_svd.vh
    ranks[valid_window_mask] = valid_svd.ranks

    component_ids = torch.arange(max_rank, device=valid_window_mask.device)
    view_shape = (1,) * ranks.dim() + (max_rank,)
    component_mask = component_ids.view(view_shape) < ranks.unsqueeze(-1)

    return CompactSVDResult(
        u=u,
        s=s,
        vh=vh,
        ranks=ranks,
        component_mask=component_mask,
        max_rank=max_rank,
        svd_mode=valid_svd.svd_mode,
    )
