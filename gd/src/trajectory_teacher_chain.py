from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from reasoning_geometry import SegmentPooler, build_canonical_reasoning_segments

from src.geometry_core import build_teacher_segment_states


@dataclass(frozen=True)
class TeacherTrajectoryChain:
    display_text: str
    point_mode: str
    point_texts: tuple[str, ...]
    segment_token_ids: tuple[tuple[int, ...], ...]
    flat_token_ids: tuple[int, ...]


def _decode_single_token(tokenizer, token_id: int) -> str:
    return tokenizer.decode(
        [int(token_id)],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def _wrap_step_labels(labels: Sequence[str]) -> tuple[str, ...]:
    return tuple(f"<<{str(label).strip()}>>" for label in labels if str(label).strip())


def _single_sequence(value: Any, *, pair_values: bool = False) -> list[Any]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], (list, tuple)):
        is_pair_sequence = (
            pair_values
            and len(value[0]) == 2
            and all(not isinstance(item, (list, tuple)) for item in value[0])
        )
        if not is_pair_sequence:
            value = value[0]
    return list(value)


def _locate_segment_char_spans(
    source_text: str,
    segments: Sequence[str],
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for segment in segments:
        normalized = str(segment).strip()
        start = source_text.find(normalized, cursor)
        if start < 0:
            raise ValueError(
                "Unable to locate a canonical reasoning segment in the source text: "
                f"{normalized[:80]!r}"
            )
        end = start + len(normalized)
        spans.append((start, end))
        cursor = end
    return spans


def _tokenize_sentence_segments(
    *,
    source_text: str,
    segments: Sequence[str],
    tokenizer,
) -> tuple[list[list[int]], list[int]]:
    """Tokenize the source once, then partition its token IDs by sentence offsets."""
    normalized_segments = [str(segment).strip() for segment in segments if str(segment).strip()]
    if not normalized_segments:
        return [], []

    char_spans = _locate_segment_char_spans(source_text, normalized_segments)
    tokenized_text = source_text[: char_spans[-1][1]]
    if not callable(tokenizer):
        return _fallback_tokenize_sentence_segments(normalized_segments, tokenizer)
    try:
        encoded = tokenizer(
            tokenized_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        token_ids = [int(token_id) for token_id in _single_sequence(
            encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        )]
        offsets = _single_sequence(
            encoded["offset_mapping"] if isinstance(encoded, Mapping) else encoded.offset_mapping,
            pair_values=True,
        )
        if len(token_ids) != len(offsets):
            raise ValueError("Tokenizer returned mismatched input IDs and offset mappings.")
        if any(int(offset[1]) <= int(offset[0]) for offset in offsets):
            raise ValueError(
                "Tokenizer returned a zero-length offset for a sentence-level token span."
            )
    except (AttributeError, KeyError, NotImplementedError, TypeError) as exc:
        if bool(getattr(tokenizer, "is_fast", False)):
            raise ValueError(
                "Sentence-level teacher pooling requires a fast tokenizer with offset_mapping."
            ) from exc
        return _fallback_tokenize_sentence_segments(normalized_segments, tokenizer)

    grouped_token_ids: list[list[int]] = [[] for _ in normalized_segments]
    for token_id, raw_offset in zip(token_ids, offsets):
        token_start, token_end = (int(raw_offset[0]), int(raw_offset[1]))
        owner = len(char_spans) - 1
        for segment_idx, (_, segment_end) in enumerate(char_spans):
            if token_start < segment_end:
                owner = segment_idx
                break
        grouped_token_ids[owner].append(token_id)

    if any(not segment for segment in grouped_token_ids):
        raise ValueError(
            "Tokenizer offset mapping produced an empty token span for a canonical reasoning segment."
        )
    return grouped_token_ids, token_ids


def _fallback_tokenize_sentence_segments(
    segments: Sequence[str],
    tokenizer,
) -> tuple[list[list[int]], list[int]]:
    """Support minimal test tokenizers without weakening real tokenizer alignment."""
    segment_token_ids = [
        [int(token_id) for token_id in tokenizer.encode(segment, add_special_tokens=False)]
        for segment in segments
    ]
    return segment_token_ids, [
        int(token_id)
        for segment in segment_token_ids
        for token_id in segment
    ]


def _clean_steps(raw_steps: Sequence[Any] | None, *, data_name: str) -> list[str]:
    if raw_steps is None:
        return []
    if isinstance(raw_steps, (str, bytes)):
        raw_steps = [raw_steps]
    steps = [str(step).strip() for step in raw_steps if str(step).strip()]
    if "prontoqa" in str(data_name).lower() and steps:
        steps = steps[:-1]
    return steps


def _resolve_reasoning_source(
    *,
    raw_cot: Any | None,
    raw_steps: Sequence[Any] | None,
    data_name: str,
) -> tuple[str, Optional[Sequence[str]]]:
    cleaned_steps = _clean_steps(raw_steps, data_name=data_name)
    if cleaned_steps:
        return "\n".join(cleaned_steps), cleaned_steps
    reasoning_text = "" if raw_cot is None else str(raw_cot).strip()
    return reasoning_text, None


def _cov_teacher_chain_mode(training_args) -> str | None:
    if not bool(getattr(training_args, "cov_aux_enable", False)):
        return None
    mode = str(getattr(training_args, "latent_count_mode", "fixed")).lower()
    if mode not in {"sentence", "fixed"}:
        raise ValueError(
            "Covariance trajectory plotting only supports latent_count_mode='sentence' "
            "or latent_count_mode='fixed'."
        )
    return mode


def build_teacher_trajectory_chain(
    *,
    raw_cot: Any | None,
    raw_steps: Sequence[Any] | None,
    data_name: str,
    tokenizer,
    training_args,
) -> TeacherTrajectoryChain:
    include_last_step = bool(getattr(training_args, "include_last_cot", False))
    reasoning_text, reasoning_steps = _resolve_reasoning_source(
        raw_cot=raw_cot,
        raw_steps=raw_steps,
        data_name=data_name,
    )
    cov_teacher_chain_mode = _cov_teacher_chain_mode(training_args)
    if not reasoning_text and not reasoning_steps:
        return TeacherTrajectoryChain(
            display_text="",
            point_mode="token" if cov_teacher_chain_mode == "fixed" else "step",
            point_texts=tuple(),
            segment_token_ids=tuple(),
            flat_token_ids=tuple(),
        )

    if cov_teacher_chain_mode == "fixed":
        token_ids = tokenizer.encode(reasoning_text, add_special_tokens=False)
        if not include_last_step and token_ids:
            token_ids = token_ids[:-1]
        point_texts = tuple(
            _decode_single_token(tokenizer, token_id)
            for token_id in token_ids
        )
        return TeacherTrajectoryChain(
            display_text=tokenizer.decode(
                token_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            ).strip(),
            point_mode="token",
            point_texts=point_texts,
            segment_token_ids=tuple((int(token_id),) for token_id in token_ids),
            flat_token_ids=tuple(int(token_id) for token_id in token_ids),
        )

    canonical = build_canonical_reasoning_segments(
        text=None if reasoning_steps is not None else reasoning_text,
        steps=reasoning_steps,
        latent_count_mode="sentence",
        fixed_latent_count=None,
        sentence_latent_cap=getattr(training_args, "sentence_latent_cap", None),
        include_last_step=include_last_step,
    )
    effective_count = min(
        int(canonical.effective_latent_count),
        len(canonical.segments),
    )
    point_labels = canonical.segments[:effective_count]
    segment_token_ids, flat_token_ids = _tokenize_sentence_segments(
        source_text=reasoning_text,
        segments=point_labels,
        tokenizer=tokenizer,
    )
    return TeacherTrajectoryChain(
        display_text=" ".join(_wrap_step_labels(point_labels)),
        point_mode="step",
        point_texts=tuple(str(label) for label in point_labels),
        segment_token_ids=tuple(tuple(int(token_id) for token_id in segment) for segment in segment_token_ids),
        flat_token_ids=tuple(int(token_id) for token_id in flat_token_ids),
    )


def _tokenize_question_text(question_text: str, tokenizer, *, max_length: Optional[int]) -> torch.Tensor:
    kwargs: Dict[str, Any] = {
        "text": question_text,
        "return_tensors": "pt",
        "padding": "longest",
        "return_attention_mask": False,
    }
    if max_length is not None:
        kwargs["max_length"] = int(max_length)
        kwargs["truncation"] = True
    tokenized = tokenizer(**kwargs)
    return tokenized.input_ids[0].to(torch.long)


def _resolve_plot_pooler(model, training_args, hidden_size: int) -> SegmentPooler:
    existing = getattr(model, "geometry_pooler", None)
    if existing is not None:
        return existing

    mode = str(getattr(training_args, "geometry_pooling", "mean")).lower()
    # Render-only CODI checkpoints do not carry a trained projection layer.
    if mode == "mean_last_proj":
        mode = "mean"
    pooler = SegmentPooler(hidden_size=hidden_size, mode=mode)
    return pooler.to(device=next(model.codi.parameters()).device, dtype=next(model.codi.parameters()).dtype)


def collect_teacher_chain_batch(
    *,
    model,
    tokenizer,
    training_args,
    examples: Sequence[Mapping[str, Any]],
    device: torch.device,
    data_name: str,
    question_max_length: Optional[int],
):
    if not examples:
        return [], [], [], [], [], []

    chains = [
        build_teacher_trajectory_chain(
            raw_cot=example.get("teacher_source_cot", example.get("plot_cot", example.get("cot", example.get("teacher_cot_text")))),
            raw_steps=example.get("teacher_source_steps", example.get("steps")),
            data_name=data_name,
            tokenizer=tokenizer,
            training_args=training_args,
        )
        for example in examples
    ]

    question_ids = [
        _tokenize_question_text(
            str(example["question"]),
            tokenizer,
            max_length=question_max_length,
        )
        for example in examples
    ]
    cot_ids = [
        torch.tensor(list(chain.flat_token_ids), dtype=torch.long)
        for chain in chains
    ]

    if not getattr(training_args, "remove_eos", False):
        question_ids = [
            torch.tensor(ids.tolist() + [tokenizer.eos_token_id], dtype=torch.long)
            for ids in question_ids
        ]
        cot_ids = [
            torch.tensor(
                ids.tolist() + [tokenizer.eos_token_id],
                dtype=torch.long,
            )
            if len(ids) > 0
            else torch.tensor([tokenizer.eos_token_id], dtype=torch.long)
            for ids in cot_ids
        ]

    ref_question_length = torch.tensor(
        [len(ids) for ids in question_ids],
        dtype=torch.long,
        device=device,
    )
    ref_input_ids = [
        torch.cat([question_id, cot_id]).to(torch.long)
        for question_id, cot_id in zip(question_ids, cot_ids)
    ]
    ref_input_ids = pad_sequence(
        ref_input_ids,
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    ).to(device)
    ref_attention_mask = ref_input_ids.ne(tokenizer.pad_token_id)

    attention_mask = ref_attention_mask if getattr(training_args, "fix_attn_mask", False) else None
    outputs = model.codi(
        input_ids=ref_input_ids,
        output_hidden_states=True,
        attention_mask=attention_mask,
        use_cache=False,
    )
    final_states = outputs.hidden_states[-1].detach()

    teacher_point_modes = [chain.point_mode for chain in chains]
    if any(mode != teacher_point_modes[0] for mode in teacher_point_modes):
        raise ValueError("Mixed teacher chain point modes within one plotting batch are unsupported.")

    teacher_states = []
    if teacher_point_modes[0] == "token":
        for row_idx, chain in enumerate(chains):
            source_len = int(ref_question_length[row_idx].item())
            cot_len = len(chain.flat_token_ids)
            teacher_states.append(final_states[row_idx, source_len : source_len + cot_len, :])
    else:
        max_segments = max((len(chain.segment_token_ids) for chain in chains), default=0)
        geometry_segment_lengths = torch.zeros(
            (len(chains), max_segments),
            dtype=torch.long,
            device=device,
        )
        geometry_segment_mask = torch.zeros(
            (len(chains), max_segments),
            dtype=torch.bool,
            device=device,
        )
        for batch_idx, chain in enumerate(chains):
            lengths = [len(segment) for segment in chain.segment_token_ids]
            if lengths:
                geometry_segment_lengths[batch_idx, : len(lengths)] = torch.tensor(
                    lengths,
                    dtype=torch.long,
                    device=device,
                )
                geometry_segment_mask[batch_idx, : len(lengths)] = True

        pooler = _resolve_plot_pooler(
            model=model,
            training_args=training_args,
            hidden_size=final_states.size(-1),
        )
        pooled_states, _ = build_teacher_segment_states(
            final_states,
            ref_question_length,
            geometry_segment_lengths,
            geometry_segment_mask,
            pooler,
        )
        for row_idx, chain in enumerate(chains):
            teacher_states.append(pooled_states[row_idx, : len(chain.point_texts), :])

    teacher_token_ids = [list(chain.flat_token_ids) for chain in chains]
    teacher_token_texts = [
        [
            _decode_single_token(tokenizer, token_id)
            for token_id in chain.flat_token_ids
        ]
        for chain in chains
    ]
    teacher_point_texts = [list(chain.point_texts) for chain in chains]
    teacher_display_texts = [chain.display_text for chain in chains]

    return (
        teacher_states,
        teacher_token_ids,
        teacher_token_texts,
        teacher_point_texts,
        teacher_point_modes,
        teacher_display_texts,
    )
