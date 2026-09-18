from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class LocalWindowBatch:
    windows: torch.Tensor
    centered_windows: torch.Tensor
    window_means: torch.Tensor
    valid_mask: torch.Tensor
    center_positions: torch.Tensor
    window_size: int


def build_local_windows(
    sequence: torch.Tensor,
    window_size: int,
    valid_mask: Optional[torch.Tensor] = None,
    anchor_offset: Optional[int] = None,
) -> LocalWindowBatch:
    if sequence.dim() != 3:
        raise ValueError("sequence must have shape [batch, length, hidden_size].")
    if window_size < 1:
        raise ValueError("window_size must be positive.")
    if anchor_offset is None:
        anchor_offset = window_size // 2
    if anchor_offset < 0 or anchor_offset >= window_size:
        raise ValueError("anchor_offset must be in [0, window_size).")

    batch_size, seq_len, hidden_size = sequence.shape
    if valid_mask is not None:
        if valid_mask.shape != (batch_size, seq_len):
            raise ValueError(
                "valid_mask must have shape [batch, length] matching the sequence."
            )
        valid_mask = valid_mask.to(dtype=torch.bool)

    if window_size > seq_len:
        empty_windows = sequence.new_empty(batch_size, 0, window_size, hidden_size)
        empty_means = sequence.new_empty(batch_size, 0, 1, hidden_size)
        empty_mask = torch.zeros(batch_size, 0, dtype=torch.bool, device=sequence.device)
        empty_positions = torch.empty(0, dtype=torch.long, device=sequence.device)
        return LocalWindowBatch(
            windows=empty_windows,
            centered_windows=empty_windows,
            window_means=empty_means,
            valid_mask=empty_mask,
            center_positions=empty_positions,
            window_size=window_size,
        )

    windows = sequence.unfold(dimension=1, size=window_size, step=1).transpose(-1, -2)
    window_means = windows.mean(dim=-2, keepdim=True)
    centered_windows = windows - window_means

    if valid_mask is None:
        window_valid_mask = torch.ones(
            windows.shape[:2], dtype=torch.bool, device=sequence.device
        )
    else:
        window_valid_mask = valid_mask.unfold(dimension=1, size=window_size, step=1).all(
            dim=-1
        )

    center_positions = torch.arange(
        windows.size(1),
        dtype=torch.long,
        device=sequence.device,
    ) + anchor_offset
    return LocalWindowBatch(
        windows=windows,
        centered_windows=centered_windows,
        window_means=window_means,
        valid_mask=window_valid_mask,
        center_positions=center_positions,
        window_size=window_size,
    )
