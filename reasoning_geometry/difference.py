from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional

import torch

try:
    from findiff import coefficients as findiff_coefficients
except ImportError:  # pragma: no cover - exercised in dependency checks
    findiff_coefficients = None


SUPPORTED_DIFFERENCE_SCHEMES = frozenset({"central", "forward"})


def build_difference_table(
    windows: torch.Tensor,
    *,
    scheme: str,
) -> torch.Tensor:
    if windows.dim() != 3:
        raise ValueError("windows must have shape [num_windows, window_size, hidden_size].")

    scheme = scheme.lower()
    window_size = windows.size(1)
    validate_difference_window_size(window_size, scheme)

    calc_dtype = _difference_calc_dtype(windows.dtype)
    windows = windows.to(dtype=calc_dtype)
    anchor_index = difference_anchor_index(window_size, scheme)
    offsets = difference_offsets(window_size, scheme)

    rows = [windows[:, anchor_index, :]]
    for order in range(1, window_size):
        coeffs = torch.tensor(
            _difference_coefficients(order, offsets),
            dtype=calc_dtype,
            device=windows.device,
        )
        rows.append(torch.einsum("w,nwd->nd", coeffs, windows))
    return torch.stack(rows, dim=1)


def summarize_point_difference_table(
    chain: torch.Tensor,
    *,
    point_index: int,
    window_size: int,
    scheme: str,
    preview_dims: int = 3,
) -> Optional[Dict[str, object]]:
    if chain.dim() != 2:
        raise ValueError("chain must have shape [length, hidden_size].")

    window = extract_difference_window(
        chain,
        point_index=point_index,
        window_size=window_size,
        scheme=scheme,
    )
    if window is None:
        return None

    table = build_difference_table(window.unsqueeze(0), scheme=scheme)[0]
    preview_dims = max(1, int(preview_dims))
    row_norms = torch.linalg.vector_norm(table, dim=-1)
    rows = []
    for order in range(table.size(0)):
        rows.append(
            {
                "order": int(order),
                "norm": float(row_norms[order].item()),
                "preview": table[order, :preview_dims].detach().cpu().tolist(),
            }
        )

    anchor_index = difference_anchor_index(window_size, scheme)
    if scheme == "central":
        window_start = point_index - anchor_index
    else:
        window_start = point_index
    return {
        "scheme": scheme,
        "window_size": int(window_size),
        "window_start": int(window_start),
        "window_end": int(window_start + window_size - 1),
        "rows": rows,
    }


def extract_difference_window(
    chain: torch.Tensor,
    *,
    point_index: int,
    window_size: int,
    scheme: str,
) -> Optional[torch.Tensor]:
    scheme = scheme.lower()
    validate_difference_window_size(window_size, scheme)

    if point_index < 0 or point_index >= chain.size(0):
        raise IndexError(
            f"point_index={point_index} is out of range for chain length {chain.size(0)}."
        )

    if scheme == "central":
        radius = window_size // 2
        start = point_index - radius
        end = point_index + radius + 1
    else:
        start = point_index
        end = point_index + window_size

    if start < 0 or end > chain.size(0):
        return None
    return chain[start:end]


def normalize_difference_rows(obj: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    row_sq = (obj * obj).sum(dim=-1, keepdim=True)
    return obj / row_sq.clamp_min(eps).sqrt()


def difference_anchor_index(window_size: int, scheme: str) -> int:
    scheme = scheme.lower()
    validate_difference_window_size(window_size, scheme)
    if scheme == "central":
        return window_size // 2
    return 0


def difference_offsets(window_size: int, scheme: str) -> tuple[int, ...]:
    scheme = scheme.lower()
    validate_difference_window_size(window_size, scheme)
    if scheme == "central":
        radius = window_size // 2
        return tuple(range(-radius, radius + 1))
    return tuple(range(window_size))


def validate_difference_window_size(window_size: int, scheme: str) -> None:
    scheme = scheme.lower()
    if scheme not in SUPPORTED_DIFFERENCE_SCHEMES:
        supported = ", ".join(sorted(SUPPORTED_DIFFERENCE_SCHEMES))
        raise ValueError(f"scheme must be one of: {supported}. Got: {scheme!r}")
    if scheme == "central":
        if window_size < 3 or window_size % 2 == 0:
            raise ValueError(
                "central difference requires window_size to be an odd integer greater than or equal to 3."
            )
        return
    if window_size < 2:
        raise ValueError(
            "forward difference requires window_size to be greater than or equal to 2."
        )


def require_findiff() -> None:
    if findiff_coefficients is None:  # pragma: no cover - exercised in dependency checks
        raise ImportError(
            "difference geometry requires the 'findiff' package. Install it with `pip install findiff`."
        )


@lru_cache(maxsize=None)
def _difference_coefficients(order: int, offsets: tuple[int, ...]) -> tuple[float, ...]:
    require_findiff()
    coeff_info = findiff_coefficients(deriv=order, offsets=list(offsets))
    coeffs = coeff_info["coefficients"]
    return tuple(float(value) for value in coeffs)


def _difference_calc_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype
