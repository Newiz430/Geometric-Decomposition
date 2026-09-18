from __future__ import annotations

import torch
import torch.nn as nn


def pool_segments(
    segment_hidden_states: torch.Tensor,
    segment_token_mask: torch.Tensor,
    mode: str = "mean",
    projector: nn.Module | None = None,
) -> torch.Tensor:
    if segment_hidden_states.dim() != 4:
        raise ValueError(
            "segment_hidden_states must have shape [batch, segments, tokens, hidden]."
        )
    if segment_token_mask.shape != segment_hidden_states.shape[:3]:
        raise ValueError(
            "segment_token_mask must have shape [batch, segments, tokens]."
        )

    mode = mode.lower()
    mask = segment_token_mask.to(dtype=segment_hidden_states.dtype)
    denom = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean_state = (segment_hidden_states * mask.unsqueeze(-1)).sum(dim=-2) / denom
    if mode == "mean":
        return mean_state
    if mode == "last":
        return _last_token_state(segment_hidden_states, segment_token_mask)

    if mode != "mean_last_proj":
        raise ValueError(f"Unsupported segment pooling mode: {mode}")
    if projector is None:
        raise ValueError("projector is required for mode='mean_last_proj'.")

    last_state = _last_token_state(segment_hidden_states, segment_token_mask)
    pooled = torch.cat([mean_state, last_state], dim=-1)
    return projector(pooled)


def _last_token_state(
    segment_hidden_states: torch.Tensor,
    segment_token_mask: torch.Tensor,
) -> torch.Tensor:
    token_positions = torch.arange(
        segment_hidden_states.size(-2),
        device=segment_hidden_states.device,
    ).view(1, 1, -1)
    last_indices = (
        token_positions * segment_token_mask.to(dtype=torch.long)
    ).max(dim=-1).values
    gather_index = last_indices.unsqueeze(-1).unsqueeze(-1).expand(
        -1,
        -1,
        1,
        segment_hidden_states.size(-1),
    )
    last_state = segment_hidden_states.gather(dim=-2, index=gather_index).squeeze(-2)
    valid_segment_mask = segment_token_mask.any(dim=-1, keepdim=True)
    return last_state.masked_fill(~valid_segment_mask, 0)


class SegmentPooler(nn.Module):
    def __init__(self, hidden_size: int, mode: str = "mean") -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.mode = mode.lower()
        if self.mode in {"mean", "last"}:
            self.projector = None
        elif self.mode == "mean_last_proj":
            self.projector = nn.Linear(hidden_size * 2, hidden_size)
        else:
            raise ValueError(f"Unsupported segment pooling mode: {mode}")

    def forward(
        self,
        segment_hidden_states: torch.Tensor,
        segment_token_mask: torch.Tensor,
    ) -> torch.Tensor:
        return pool_segments(
            segment_hidden_states=segment_hidden_states,
            segment_token_mask=segment_token_mask,
            mode=self.mode,
            projector=self.projector,
        )
