from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from .segmentation import (
    build_canonical_reasoning_segments,
    build_canonical_reasoning_segments_from_sample,
)


@dataclass(frozen=True)
class InferenceReasoningTarget:
    source: str
    source_text: str
    segments: tuple[str, ...]
    segment_count: int
    effective_latent_count: int


def maybe_build_inference_reasoning_target_from_sample(
    sample: Mapping[str, Any],
    *,
    sentence_latent_cap: Optional[int] = None,
    include_last_step: bool = True,
) -> Optional[InferenceReasoningTarget]:
    try:
        canonical = build_canonical_reasoning_segments_from_sample(
            sample,
            latent_count_mode="sentence",
            fixed_latent_count=None,
            sentence_latent_cap=sentence_latent_cap,
            include_last_step=include_last_step,
        )
    except ValueError:
        return None
    return InferenceReasoningTarget(
        source="gold",
        source_text=canonical.source_text,
        segments=canonical.segments,
        segment_count=canonical.segment_count,
        effective_latent_count=canonical.effective_latent_count,
    )


def build_inference_reasoning_target_from_text(
    reasoning_text: str,
    *,
    sentence_latent_cap: Optional[int] = None,
    include_last_step: bool = True,
    source: str = "generated",
) -> InferenceReasoningTarget:
    canonical = build_canonical_reasoning_segments(
        text=reasoning_text,
        latent_count_mode="sentence",
        fixed_latent_count=None,
        sentence_latent_cap=sentence_latent_cap,
        include_last_step=include_last_step,
    )
    return InferenceReasoningTarget(
        source=source,
        source_text=canonical.source_text,
        segments=canonical.segments,
        segment_count=canonical.segment_count,
        effective_latent_count=canonical.effective_latent_count,
    )


def require_inference_reasoning_target_from_sample(
    sample: Mapping[str, Any],
    *,
    sample_label: str,
    sentence_latent_cap: Optional[int] = None,
    include_last_step: bool = True,
) -> InferenceReasoningTarget:
    target = maybe_build_inference_reasoning_target_from_sample(
        sample,
        sentence_latent_cap=sentence_latent_cap,
        include_last_step=include_last_step,
    )
    if target is None:
        raise ValueError(
            f"{sample_label} does not include a gold reasoning chain compatible with sentence-mode inference."
        )
    return target


def resolve_inference_reasoning_target(
    sample: Mapping[str, Any],
    *,
    sample_label: str,
    sentence_latent_cap: Optional[int] = None,
    include_last_step: bool = True,
    teacher_generate_fn: Optional[Callable[[Mapping[str, Any], str], str]] = None,
) -> InferenceReasoningTarget:
    target = maybe_build_inference_reasoning_target_from_sample(
        sample,
        sentence_latent_cap=sentence_latent_cap,
        include_last_step=include_last_step,
    )
    if target is not None:
        return target
    raise ValueError(
        f"{sample_label} does not include a gold reasoning chain compatible with "
        "sentence-mode inference. Teacher-generated rationale fallback is disabled "
        "because it does not match the training-time supervision source."
    )
