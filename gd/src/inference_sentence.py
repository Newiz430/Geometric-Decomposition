from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reasoning_geometry import InferenceReasoningTarget, resolve_inference_reasoning_target


def resolve_sentence_latent_targets(
    samples: Sequence[Mapping[str, object]],
    *,
    sentence_latent_cap: Optional[int] = None,
    teacher_generate_fn: Optional[Callable[[Mapping[str, object], str], str]] = None,
    include_last_step: bool = True,
) -> list[InferenceReasoningTarget]:
    targets: list[InferenceReasoningTarget] = []
    for sample_index, sample in enumerate(samples):
        targets.append(
            resolve_inference_reasoning_target(
                sample,
                sample_label=f"CODI eval sample {sample_index}",
                sentence_latent_cap=sentence_latent_cap,
                include_last_step=include_last_step,
                teacher_generate_fn=teacher_generate_fn,
            )
        )
    return targets


def resolve_sentence_plot_targets(
    samples: Sequence[Mapping[str, object]],
    *,
    sentence_latent_cap: Optional[int] = None,
) -> list[InferenceReasoningTarget]:
    return resolve_sentence_latent_targets(
        samples,
        sentence_latent_cap=sentence_latent_cap,
        include_last_step=True,
    )
