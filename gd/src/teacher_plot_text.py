from __future__ import annotations

from typing import Any, Sequence

from src.cot_splitting import split_reasoning_steps


def _clean_steps(raw_steps: Sequence[Any] | None, *, data_name: str) -> list[str]:
    if raw_steps is None:
        return []

    steps = [str(step).strip() for step in raw_steps if str(step).strip()]
    if "prontoqa" in str(data_name).lower() and steps:
        steps = steps[:-1]
    return steps


def _wrap_steps(steps: Sequence[str]) -> str:
    return " ".join(f"<<{step}>>" for step in steps if str(step).strip())


def normalize_teacher_plot_text(
    *,
    raw_cot: Any | None,
    raw_steps: Sequence[Any] | None = None,
    data_name: str,
) -> str:
    if raw_cot is None:
        teacher_cot_text = ""
    else:
        teacher_cot_text = str(raw_cot).strip()

    if not teacher_cot_text:
        steps = _clean_steps(raw_steps, data_name=data_name)
        return _wrap_steps(steps) if steps else ""
    if "<<" in teacher_cot_text and ">>" in teacher_cot_text:
        return teacher_cot_text

    steps = _clean_steps(raw_steps, data_name=data_name)
    if steps:
        return _wrap_steps(steps)

    split_steps = [
        segment.strip()
        for segment in split_reasoning_steps(teacher_cot_text)
        if segment.strip()
    ]
    if not split_steps:
        split_steps = [teacher_cot_text]
    return _wrap_steps(split_steps)
