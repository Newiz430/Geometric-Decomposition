from __future__ import annotations

import torch

from .difference import build_difference_table, normalize_difference_rows
from .svd import CompactSVDResult


def build_geometry_object(
    svd_result: CompactSVDResult | None,
    geometry_object: str,
    normalization: str = "none",
    eps: float = 1e-8,
    *,
    windows: torch.Tensor | None = None,
    difference_scheme: str = "central",
) -> torch.Tensor:
    geometry_object = geometry_object.lower()
    if geometry_object == "gram":
        if svd_result is None:
            raise ValueError("svd_result is required for geometry_object='gram'.")
        obj = _build_gram(svd_result)
    elif geometry_object == "u_sigma":
        if svd_result is None:
            raise ValueError("svd_result is required for geometry_object='u_sigma'.")
        obj = _build_u_sigma(svd_result)
    elif geometry_object == "covariance":
        if svd_result is None:
            raise ValueError("svd_result is required for geometry_object='covariance'.")
        obj = _build_covariance(svd_result)
    elif geometry_object == "v_sigma":
        if svd_result is None:
            raise ValueError("svd_result is required for geometry_object='v_sigma'.")
        obj = _build_v_sigma(svd_result)
    elif geometry_object == "difference":
        if windows is None:
            raise ValueError("windows is required for geometry_object='difference'.")
        obj = build_difference_table(windows, scheme=difference_scheme)
    else:
        raise ValueError(f"Unsupported geometry_object: {geometry_object}")

    return normalize_geometry_object(
        obj,
        geometry_object=geometry_object,
        normalization=normalization,
        eps=eps,
    )


def normalize_geometry_object(
    obj: torch.Tensor,
    geometry_object: str,
    normalization: str,
    eps: float = 1e-8,
) -> torch.Tensor:
    normalization = normalization.lower()
    if normalization == "none":
        return obj
    if normalization == "diag":
        if geometry_object in {"gram", "covariance"}:
            return _normalize_square_by_diagonal(obj, eps=eps)
        if geometry_object in {"u_sigma", "v_sigma", "difference"}:
            return _normalize_factor_rows(obj, eps=eps)
        raise ValueError(f"diag normalization is not supported for {geometry_object!r}.")
    if normalization == "fro_norm":
        denom = torch.linalg.matrix_norm(obj, ord="fro", dim=(-2, -1))
        return obj / denom.clamp_min(eps).unsqueeze(-1).unsqueeze(-1)
    if normalization == "trace":
        if geometry_object not in {"gram", "covariance"}:
            raise ValueError(
                "trace normalization is only valid for 'gram' and 'covariance'."
            )
        trace = obj.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        return obj / trace.clamp_min(eps).unsqueeze(-1).unsqueeze(-1)

    raise ValueError(f"Unsupported normalization: {normalization}")


def _normalize_square_by_diagonal(obj: torch.Tensor, eps: float) -> torch.Tensor:
    scale = obj.diagonal(dim1=-2, dim2=-1).clamp_min(eps).rsqrt()
    return scale.unsqueeze(-1) * obj * scale.unsqueeze(-2)


def _normalize_factor_rows(obj: torch.Tensor, eps: float) -> torch.Tensor:
    return normalize_difference_rows(obj, eps=eps)


def _build_gram(svd_result: CompactSVDResult) -> torch.Tensor:
    u_sigma = _build_u_sigma(svd_result)
    return u_sigma @ u_sigma.transpose(-1, -2)


def _build_covariance(svd_result: CompactSVDResult) -> torch.Tensor:
    v_sigma = _build_v_sigma(svd_result)
    return v_sigma @ v_sigma.transpose(-1, -2)


def _build_u_sigma(svd_result: CompactSVDResult) -> torch.Tensor:
    masked_s = svd_result.masked_s.unsqueeze(-2)
    return svd_result.u * masked_s


def _build_v_sigma(svd_result: CompactSVDResult) -> torch.Tensor:
    masked_s = svd_result.masked_s.unsqueeze(-2)
    return svd_result.v * masked_s
