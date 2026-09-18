from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def compute_geometry_distance(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    metric: str,
    procrustes_group: str = "so",
    smooth_l1_beta: float = 1.0,
) -> torch.Tensor:
    metric = metric.lower()
    if lhs.shape != rhs.shape:
        raise ValueError("lhs and rhs must have the same shape for geometry distance.")

    if metric == "frobenius":
        diff = lhs - rhs
        return torch.linalg.matrix_norm(diff, ord="fro", dim=(-2, -1)).pow(2)
    if metric == "mse":
        return (lhs - rhs).pow(2).mean(dim=(-2, -1))
    if metric == "smooth_l1":
        return F.smooth_l1_loss(
            lhs,
            rhs,
            reduction="none",
            beta=smooth_l1_beta,
        ).mean(dim=(-2, -1))
    if metric == "procrustes":
        return orthogonal_procrustes_distance(lhs, rhs, group=procrustes_group)

    raise ValueError(f"Unsupported geometry metric: {metric}")


def orthogonal_procrustes_distance(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    group: str = "so",
) -> torch.Tensor:
    if lhs.dim() < 2 or rhs.dim() < 2:
        raise ValueError("Procrustes inputs must have at least two dimensions.")
    if lhs.shape != rhs.shape:
        raise ValueError("lhs and rhs must have the same shape for Procrustes distance.")
    if lhs.size(-1) == 0:
        return lhs.new_zeros(lhs.shape[:-2])

    with torch.amp.autocast(device_type=lhs.device.type, enabled=False):
        lhs_linalg = _promote_linalg_dtype(lhs)
        rhs_linalg = _promote_linalg_dtype(rhs)
        rotation = orthogonal_procrustes_rotation(lhs_linalg, rhs_linalg, group=group)
        aligned_rhs = rhs_linalg @ rotation
        residual = lhs_linalg - aligned_rhs
        return torch.linalg.matrix_norm(residual, ord="fro", dim=(-2, -1)).pow(2)


def orthogonal_procrustes_rotation(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    group: str = "so",
) -> torch.Tensor:
    group = group.lower()
    if group not in {"o", "so"}:
        raise ValueError("group must be 'o' or 'so'.")

    cross_covariance = _promote_linalg_dtype(rhs.transpose(-1, -2) @ lhs)
    u, _, vh = torch.linalg.svd(cross_covariance, full_matrices=False)
    rotation = _promote_linalg_dtype(u @ vh)
    if group == "o":
        return rotation

    det = torch.linalg.det(rotation)
    correction = torch.eye(
        rotation.size(-1),
        dtype=rotation.dtype,
        device=rotation.device,
    ).expand(rotation.shape)
    correction = correction.clone()
    correction[..., -1, -1] = torch.where(
        det < 0,
        -torch.ones_like(det),
        torch.ones_like(det),
    )
    return u @ correction @ vh


def _promote_linalg_dtype(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.dtype in (torch.float16, torch.bfloat16):
        return matrix.to(torch.float32)
    return matrix

def reduce_masked_losses(
    losses: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    reduction = reduction.lower()
    if reduction == "none":
        return losses

    if valid_mask is None:
        valid_mask = torch.ones_like(losses, dtype=torch.bool)
    if valid_mask.shape != losses.shape:
        raise ValueError("valid_mask must have the same shape as losses.")

    valid_mask = valid_mask.to(dtype=torch.bool)
    if reduction == "sum":
        return losses.masked_fill(~valid_mask, 0).sum()
    if reduction != "mean":
        raise ValueError("reduction must be one of: none, mean, sum.")

    valid_losses = losses.masked_fill(~valid_mask, 0)
    valid_count = valid_mask.sum()
    if valid_count.item() == 0:
        return losses.new_zeros(())
    return valid_losses.sum() / valid_count



