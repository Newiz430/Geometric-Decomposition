from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from .objects import build_geometry_object
from .svd import compact_svd
from .windows import build_local_windows


def discrete_curvature(
    chain: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if chain.dim() != 3:
        raise ValueError("chain must have shape [batch, length, hidden_size].")
    if chain.size(1) < 3:
        empty = chain.new_empty(chain.size(0), 0)
        empty_mask = torch.zeros(chain.size(0), 0, dtype=torch.bool, device=chain.device)
        return empty, empty_mask

    prev_edges = chain[:, 1:-1, :] - chain[:, :-2, :]
    next_edges = chain[:, 2:, :] - chain[:, 1:-1, :]

    prev_norm = torch.linalg.vector_norm(prev_edges, dim=-1).clamp_min(eps)
    next_norm = torch.linalg.vector_norm(next_edges, dim=-1).clamp_min(eps)
    cosine = (prev_edges * next_edges).sum(dim=-1) / (prev_norm * next_norm)
    turning_angle = torch.arccos(cosine.clamp(-1.0, 1.0))
    local_scale = 0.5 * (prev_norm + next_norm)
    curvature = turning_angle / local_scale.clamp_min(eps)

    curvature_mask = torch.ones_like(curvature, dtype=torch.bool)
    if valid_mask is not None:
        if valid_mask.shape != chain.shape[:2]:
            raise ValueError("valid_mask must have shape [batch, length].")
        curvature_mask = (
            valid_mask[:, :-2] & valid_mask[:, 1:-1] & valid_mask[:, 2:]
        ).to(dtype=torch.bool)
    return curvature, curvature_mask


def discrete_torsion(
    chain: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if chain.dim() != 3:
        raise ValueError("chain must have shape [batch, length, hidden_size].")
    if chain.size(1) < 4:
        empty = chain.new_empty(chain.size(0), 0)
        empty_mask = torch.zeros(chain.size(0), 0, dtype=torch.bool, device=chain.device)
        return empty, empty_mask

    window_batch = build_local_windows(chain, window_size=4, valid_mask=valid_mask)
    local_coordinates = _compute_local_torsion_coordinates(
        window_batch.centered_windows,
        window_batch.valid_mask,
    )

    edge_1 = local_coordinates[:, :, 1, :] - local_coordinates[:, :, 0, :]
    edge_2 = local_coordinates[:, :, 2, :] - local_coordinates[:, :, 1, :]
    edge_3 = local_coordinates[:, :, 3, :] - local_coordinates[:, :, 2, :]

    cross_12 = torch.cross(edge_1, edge_2, dim=-1)
    numerator = (cross_12 * edge_3).sum(dim=-1)
    denominator = cross_12.pow(2).sum(dim=-1).clamp_min(eps)
    torsion = numerator / denominator
    return torsion, window_batch.valid_mask


def summarize_chain_geometry(
    teacher_chain: torch.Tensor,
    student_chain: torch.Tensor,
    teacher_valid_mask: Optional[torch.Tensor] = None,
    student_valid_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    teacher_curvature, teacher_curvature_mask = discrete_curvature(
        teacher_chain,
        valid_mask=teacher_valid_mask,
    )
    student_curvature, student_curvature_mask = discrete_curvature(
        student_chain,
        valid_mask=student_valid_mask,
    )
    teacher_torsion, teacher_torsion_mask = discrete_torsion(
        teacher_chain,
        valid_mask=teacher_valid_mask,
    )
    student_torsion, student_torsion_mask = discrete_torsion(
        student_chain,
        valid_mask=student_valid_mask,
    )

    curvature_mask = teacher_curvature_mask & student_curvature_mask
    torsion_mask = teacher_torsion_mask & student_torsion_mask

    curvature_abs_diff = (teacher_curvature - student_curvature).abs()
    torsion_abs_diff = (teacher_torsion - student_torsion).abs()

    return {
        "teacher_curvature_mean": _masked_batch_mean(teacher_curvature, curvature_mask),
        "student_curvature_mean": _masked_batch_mean(student_curvature, curvature_mask),
        "curvature_abs_diff_mean": _masked_batch_mean(curvature_abs_diff, curvature_mask),
        "teacher_torsion_mean": _masked_batch_mean(teacher_torsion, torsion_mask),
        "student_torsion_mean": _masked_batch_mean(student_torsion, torsion_mask),
        "torsion_abs_diff_mean": _masked_batch_mean(torsion_abs_diff, torsion_mask),
    }


def _masked_batch_mean(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_zeros(values.shape[0])

    masked_values = values.masked_fill(~valid_mask, 0)
    denom = valid_mask.sum(dim=-1).clamp_min(1)
    return masked_values.sum(dim=-1) / denom


def _pad_to_three_coordinates(coords: torch.Tensor) -> torch.Tensor:
    if coords.size(-1) == 3:
        return coords
    if coords.size(-1) > 3:
        return coords[..., :3]

    pad_width = 3 - coords.size(-1)
    padding = coords.new_zeros(*coords.shape[:-1], pad_width)
    return torch.cat([coords, padding], dim=-1)


def _compute_local_torsion_coordinates(
    centered_windows: torch.Tensor,
    valid_window_mask: torch.Tensor,
) -> torch.Tensor:
    local_dtype = centered_windows.dtype
    if local_dtype in (torch.float16, torch.bfloat16):
        local_dtype = torch.float32
    local_coordinates = torch.zeros(
        *centered_windows.shape[:3],
        3,
        dtype=local_dtype,
        device=centered_windows.device,
    )
    if not valid_window_mask.any():
        return local_coordinates

    valid_centered_windows = centered_windows[valid_window_mask]
    svd_result = compact_svd(valid_centered_windows, trunc_rank=3)
    valid_local_coordinates = build_geometry_object(
        svd_result,
        geometry_object="u_sigma",
        normalization="none",
    )
    valid_local_coordinates = _pad_to_three_coordinates(valid_local_coordinates)
    valid_local_coordinates = valid_local_coordinates.to(dtype=local_coordinates.dtype)
    local_coordinates[valid_window_mask] = valid_local_coordinates
    return local_coordinates
