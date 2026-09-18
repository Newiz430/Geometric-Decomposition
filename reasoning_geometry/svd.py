from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class CompactSVDResult:
    u: torch.Tensor
    s: torch.Tensor
    vh: torch.Tensor
    ranks: torch.Tensor
    component_mask: torch.Tensor
    max_rank: int
    svd_mode: str

    @property
    def v(self) -> torch.Tensor:
        return self.vh.transpose(-1, -2)

    @property
    def masked_s(self) -> torch.Tensor:
        return self.s * self.component_mask.to(dtype=self.s.dtype)


def compact_svd(
    matrix: torch.Tensor,
    trunc_rank: Optional[int] = None,
    rank_rtol: Optional[float] = None,
) -> CompactSVDResult:
    if matrix.dim() < 2:
        raise ValueError("matrix must have at least two dimensions.")

    max_compact_rank = min(matrix.size(-2), matrix.size(-1))
    if trunc_rank is not None:
        if trunc_rank <= 0:
            raise ValueError("trunc_rank must be positive when provided.")
        max_compact_rank = min(max_compact_rank, trunc_rank)

    svd_input = _promote_linalg_dtype(matrix)
    rows = svd_input.size(-2)
    cols = svd_input.size(-1)
    batch_shape = svd_input.shape[:-2]
    flat_svd_input = svd_input.reshape(-1, rows, cols)
    flat_count = flat_svd_input.size(0)

    flat_u = svd_input.new_zeros(flat_count, rows, max_compact_rank)
    flat_s = svd_input.new_zeros(flat_count, max_compact_rank)
    flat_vh = svd_input.new_zeros(flat_count, max_compact_rank, cols)
    flat_ranks = torch.zeros(flat_count, dtype=torch.long, device=matrix.device)

    for flat_index in range(flat_count):
        sample = flat_svd_input[flat_index]
        if not torch.isfinite(sample).all():
            continue

        try:
            sample_u, sample_s, sample_vh = torch.linalg.svd(sample, full_matrices=False)
        except RuntimeError:
            continue

        if (
            not torch.isfinite(sample_u).all()
            or not torch.isfinite(sample_s).all()
            or not torch.isfinite(sample_vh).all()
        ):
            continue

        sample_rank = _infer_rank_from_singular_values(
            sample_s,
            rows=rows,
            cols=cols,
            rank_rtol=rank_rtol,
        )
        sample_rank = min(sample_rank, max_compact_rank)

        flat_u[flat_index] = sample_u[:, :max_compact_rank]
        flat_s[flat_index] = sample_s[:max_compact_rank]
        flat_vh[flat_index] = sample_vh[:max_compact_rank, :]
        flat_ranks[flat_index] = sample_rank

    u = flat_u.reshape(*batch_shape, rows, max_compact_rank)
    s = flat_s.reshape(*batch_shape, max_compact_rank)
    vh = flat_vh.reshape(*batch_shape, max_compact_rank, cols)
    ranks = flat_ranks.reshape(*batch_shape)

    component_ids = torch.arange(max_compact_rank, device=matrix.device)
    view_shape = (1,) * ranks.dim() + (max_compact_rank,)
    component_mask = component_ids.view(view_shape) < ranks.unsqueeze(-1)

    return CompactSVDResult(
        u=u,
        s=s,
        vh=vh,
        ranks=ranks,
        component_mask=component_mask,
        max_rank=max_compact_rank,
        svd_mode="compact",
    )


def _promote_linalg_dtype(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.dtype in (torch.float16, torch.bfloat16):
        return matrix.to(torch.float32)
    return matrix


def _infer_rank_from_singular_values(
    singular_values: torch.Tensor,
    *,
    rows: int,
    cols: int,
    rank_rtol: Optional[float],
) -> int:
    if singular_values.numel() == 0:
        return 0

    max_sigma = singular_values.max()
    if not torch.isfinite(max_sigma) or max_sigma <= 0:
        return 0

    if rank_rtol is None:
        effective_rtol = max(rows, cols) * torch.finfo(singular_values.dtype).eps
    else:
        effective_rtol = rank_rtol

    threshold = max_sigma * effective_rtol
    return int((singular_values > threshold).sum().item())
