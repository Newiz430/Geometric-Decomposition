import torch

from reasoning_geometry import (
    GeometryConfig,
    SegmentPooler,
    analyze_geometry_alignment,
)


def build_teacher_segment_states(
    ref_hidden_states: torch.Tensor,
    ref_question_length: torch.Tensor,
    geometry_segment_lengths: torch.Tensor,
    geometry_segment_mask: torch.Tensor,
    pooler: SegmentPooler,
):
    batch_size, _, hidden_size = ref_hidden_states.shape
    max_segments = geometry_segment_lengths.size(1)
    max_tokens = (
        int(geometry_segment_lengths.max().item())
        if geometry_segment_lengths.numel() > 0
        else 0
    )
    if max_segments == 0 or max_tokens == 0:
        empty = ref_hidden_states.new_empty(batch_size, 0, hidden_size)
        empty_mask = torch.zeros(
            batch_size,
            0,
            dtype=torch.bool,
            device=ref_hidden_states.device,
        )
        return empty, empty_mask

    pooled_segments = ref_hidden_states.new_zeros(
        batch_size,
        max_segments,
        hidden_size,
    )
    for batch_idx in range(batch_size):
        cursor = int(ref_question_length[batch_idx].item())
        for segment_idx in range(max_segments):
            if not geometry_segment_mask[batch_idx, segment_idx]:
                continue
            token_count = int(geometry_segment_lengths[batch_idx, segment_idx].item())
            if token_count <= 0:
                continue
            segment_end = cursor + token_count
            if segment_end > ref_hidden_states.size(1):
                raise ValueError(
                    "Teacher segment metadata exceeds reference hidden-state "
                    f"length for batch index {batch_idx}: "
                    f"cursor={cursor}, token_count={token_count}, "
                    f"seq_len={ref_hidden_states.size(1)}."
                )
            segment_tokens = ref_hidden_states[batch_idx, cursor:segment_end]
            pooled_segments[batch_idx, segment_idx] = _pool_segment_tokens(
                segment_tokens,
                pooler,
            )
            cursor += token_count

    return pooled_segments, geometry_segment_mask.to(
        dtype=torch.bool
    )


def _pool_segment_tokens(
    segment_tokens: torch.Tensor,
    pooler: SegmentPooler,
) -> torch.Tensor:
    if segment_tokens.size(0) == 0:
        return segment_tokens.new_zeros(segment_tokens.size(-1))

    if not hasattr(pooler, "mode"):
        pooled = pooler(
            segment_tokens.unsqueeze(0).unsqueeze(0),
            torch.ones(
                1,
                1,
                segment_tokens.size(0),
                dtype=torch.bool,
                device=segment_tokens.device,
            ),
        )
        return pooled.squeeze(0).squeeze(0)

    mode = pooler.mode.lower()
    mean_state = segment_tokens.mean(dim=0)
    if mode == "mean":
        return mean_state
    if mode == "last":
        return segment_tokens[-1]
    if mode == "mean_last_proj":
        last_state = segment_tokens[-1]
        pooled = torch.cat([mean_state, last_state], dim=0)
        if pooler.projector is None:
            raise ValueError("projector is required for mode='mean_last_proj'.")
        return pooler.projector(pooled)
    raise ValueError(f"Unsupported segment pooling mode: {pooler.mode}")


def compute_codi_geometry_auxiliary(
    student_chain: torch.Tensor,
    teacher_chain: torch.Tensor,
    *,
    geometry_segment_mask: torch.Tensor,
    geometry_config: GeometryConfig,
    artifact_feature_limit: int = 64,
):
    return analyze_geometry_alignment(
        student_chain,
        teacher_chain,
        valid_mask=geometry_segment_mask,
        geometry_config=geometry_config,
        probe_samples=geometry_config.geometry_probe_samples,
        artifact_feature_limit=artifact_feature_limit,
    )
