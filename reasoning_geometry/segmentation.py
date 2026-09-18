from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence
import re

try:
    from gd.src.cot_splitting import split_reasoning_steps
except ImportError:
    from src.cot_splitting import split_reasoning_steps


@dataclass(frozen=True)
class CanonicalReasoningSegments:
    source_text: str
    segments: tuple[str, ...]
    segment_count: int
    effective_latent_count: int
    latent_count_mode: str


_ASY_OPENER_INLINE_RE = re.compile(r"(?i)\[asy\]")
_ASY_CLOSER_INLINE_RE = re.compile(r"(?i)\[/asy\]")
_LATEX_ENV_START_RE = re.compile(r"\\begin\{([A-Za-z*]+)\}")
_LATEX_ENV_END_RE = re.compile(r"\\end\{([A-Za-z*]+)\}")
_CODE_BLOCK_HINT_RE = re.compile(
    r"(?i)(?:\[/?asy\]|\bimport\s+graph\b|\bsize\s*\(|\bdraw\s*\(|\bdot\s*\(|\blabel\s*\(|"
    r"\bxaxis\b|\byaxis\b|\bpair\b|\breal\b|\bpen\b|\bvoid\b|\bdefaultpen\b|\bfontsize\b|"
    r"\blinewidth\b|\breturn\b|^\s*[{}]\s*$)"
)
_CODE_BLOCK_INTRO_RE = re.compile(
    r"(?i)(?:shown below|shown in the following|following picture|following graph|graph is shown|"
    r"the graph of|picture below|diagram below|figure below)\s*:?\s*$"
)
_POST_MATH_DISCOURSE_RE = re.compile(
    r"(?i)(?:\\end\{[A-Za-z*]+\}|\\\]|\\\)|\$\$|[.?!])\s*"
    r"(?:Since|Thus|Therefore|So|Then|However|But|Next|Finally|Recall|Observe|Notice)\b"
)
_LATEX_COMMAND_RE = re.compile(r"\\[A-Za-z]+(?:\*?)")


def canonicalize_reasoning_steps(
    *,
    text: Optional[str] = None,
    steps: Optional[Sequence[str]] = None,
    include_last_step: bool = True,
) -> list[str]:
    if steps is not None:
        segments: list[str] = []
        for step, preserve_atomic in _merge_structured_steps(steps):
            normalized_step = str(step).strip()
            if not normalized_step:
                continue
            if preserve_atomic:
                segments.append(normalized_step)
            else:
                split_step = [segment.strip() for segment in split_reasoning_steps(normalized_step)]
                split_step = [segment for segment in split_step if segment]
                if split_step:
                    segments.extend(split_step)
                else:
                    segments.append(normalized_step)
    else:
        reasoning_text = normalize_reasoning_text(text=text, steps=None)
        segments = [segment.strip() for segment in split_reasoning_steps(reasoning_text)]
        segments = [segment for segment in segments if segment]
    if not include_last_step and segments:
        segments = segments[:-1]
    return segments


def _merge_structured_steps(steps: Sequence[str]) -> list[tuple[str, bool]]:
    normalized_steps = [str(step).strip() for step in steps if str(step).strip()]
    if not normalized_steps:
        return []

    merged: list[tuple[str, bool]] = []
    current = ""
    current_atomic = False
    current_math_merged = False
    index = 0

    while index < len(normalized_steps):
        step = normalized_steps[index]

        if current and _has_unresolved_math_constructs(current):
            current = _join_step_fragments(current, step)
            current_math_merged = True
            index += 1
            continue

        if current:
            merged.append((current, current_atomic or _should_preserve_math_merged_block(current, current_math_merged)))
            current = ""
            current_atomic = False
            current_math_merged = False

        if _contains_asy_opener(step):
            preface, asy_block_start = _split_inline_asy_opener(step)
            if preface:
                merged.append((preface, False))
            asy_parts = [asy_block_start]
            trailing = ""
            index += 1
            while index < len(normalized_steps):
                candidate = normalized_steps[index]
                asy_parts.append(candidate)
                if _contains_asy_closer(candidate):
                    trailing = _extract_trailing_after_asy_closer(asy_parts)
                    break
                index += 1
            merged.append(("\n".join(part for part in asy_parts if part.strip()), True))
            if trailing:
                current = trailing
            index += 1
            continue

        previous_text = merged[-1][0] if merged else None
        if _should_start_code_block(previous_text, step):
            code_parts = [step]
            index += 1
            while index < len(normalized_steps) and _looks_code_block_step(normalized_steps[index]):
                code_parts.append(normalized_steps[index])
                index += 1
            merged.append(("\n".join(code_parts), True))
            continue

        current = step
        index += 1

    if current:
        merged.append((current, current_atomic or _should_preserve_math_merged_block(current, current_math_merged)))
    return merged


def _contains_asy_opener(text: str) -> bool:
    return _ASY_OPENER_INLINE_RE.search(text) is not None


def _contains_asy_closer(text: str) -> bool:
    return _ASY_CLOSER_INLINE_RE.search(text) is not None


def _split_inline_asy_opener(text: str) -> tuple[str, str]:
    match = _ASY_OPENER_INLINE_RE.search(text)
    if match is None:
        return "", text.strip()
    preface = text[: match.start()].strip()
    remainder = text[match.end() :].strip()
    if remainder:
        return preface, "[asy]\n" + remainder
    return preface, "[asy]"


def _extract_trailing_after_asy_closer(parts: list[str]) -> str:
    last = parts[-1]
    match = _ASY_CLOSER_INLINE_RE.search(last)
    if match is None:
        return ""
    before = last[: match.start()].strip()
    after = last[match.end() :].strip()
    rebuilt_last = before + ("\n[/asy]" if before else "[/asy]")
    parts[-1] = rebuilt_last
    return after


def _should_start_code_block(previous_step: Optional[str], step: str) -> bool:
    if not _looks_code_block_step(step):
        return False
    if _contains_asy_opener(step):
        return True
    if previous_step and _CODE_BLOCK_INTRO_RE.search(previous_step):
        return True
    return False


def _looks_code_block_step(text: str) -> bool:
    return _CODE_BLOCK_HINT_RE.search(text) is not None


def _join_step_fragments(left: str, right: str) -> str:
    separator = "\n"
    if left.endswith((" ", "\n")):
        separator = ""
    return left + separator + right


def _should_preserve_math_merged_block(text: str, was_math_merged: bool) -> bool:
    if not was_math_merged:
        return False
    if _POST_MATH_DISCOURSE_RE.search(text):
        return False
    cleaned = _LATEX_COMMAND_RE.sub(" ", text)
    cleaned = re.sub(r"[$\\{}\[\]()<>=_+\-*/^&|,:;.!?]", " ", cleaned)
    word_count = len(re.findall(r"[A-Za-z]{3,}", cleaned))
    return word_count <= 18


def _has_unresolved_math_constructs(text: str) -> bool:
    if _contains_asy_opener(text) and not _contains_asy_closer(text):
        return True
    if text.count(r"\[") > text.count(r"\]"):
        return True
    if text.count(r"\(") > text.count(r"\)"):
        return True
    if text.count("$$") % 2 == 1:
        return True
    if _count_unescaped_dollars(text) % 2 == 1:
        return True
    if _brace_balance(text) > 0:
        return True
    if _latex_env_balance(text) > 0:
        return True
    return False


def _count_unescaped_dollars(text: str) -> int:
    count = 0
    index = 0
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == "$":
            count += 1
        index += 1
    return count


def _brace_balance(text: str) -> int:
    balance = 0
    escape = False
    for char in text:
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == "{":
            balance += 1
        elif char == "}":
            balance -= 1
    return balance


def _latex_env_balance(text: str) -> int:
    starts = len(_LATEX_ENV_START_RE.findall(text))
    ends = len(_LATEX_ENV_END_RE.findall(text))
    return starts - ends


def build_canonical_reasoning_segments(
    *,
    text: Optional[str] = None,
    steps: Optional[Sequence[str]] = None,
    latent_count_mode: str = "fixed",
    fixed_latent_count: Optional[int] = None,
    sentence_latent_cap: Optional[int] = None,
    include_last_step: bool = True,
) -> CanonicalReasoningSegments:
    reasoning_text = normalize_reasoning_text(text=text, steps=steps)
    segments = canonicalize_reasoning_steps(
        text=text if steps is None else None,
        steps=steps,
        include_last_step=include_last_step,
    )
    effective_latent_count = resolve_effective_latent_count(
        segment_count=len(segments),
        latent_count_mode=latent_count_mode,
        fixed_latent_count=fixed_latent_count,
        sentence_latent_cap=sentence_latent_cap,
    )
    return CanonicalReasoningSegments(
        source_text=reasoning_text,
        segments=tuple(segments),
        segment_count=len(segments),
        effective_latent_count=effective_latent_count,
        latent_count_mode=latent_count_mode,
    )


def build_canonical_reasoning_segments_from_sample(
    sample: Mapping[str, Any],
    *,
    text_keys: Sequence[str] = ("cot", "reasoning", "rationale", "response"),
    step_keys: Sequence[str] = ("steps",),
    latent_count_mode: str = "fixed",
    fixed_latent_count: Optional[int] = None,
    sentence_latent_cap: Optional[int] = None,
    include_last_step: bool = True,
) -> CanonicalReasoningSegments:
    text_value = None
    steps_value = None

    for key in step_keys:
        value = sample.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            steps_value = value
            break

    if steps_value is None:
        for key in text_keys:
            value = sample.get(key)
            if isinstance(value, str) and value.strip():
                text_value = value
                break

    return build_canonical_reasoning_segments(
        text=text_value,
        steps=steps_value,
        latent_count_mode=latent_count_mode,
        fixed_latent_count=fixed_latent_count,
        sentence_latent_cap=sentence_latent_cap,
        include_last_step=include_last_step,
    )


def normalize_reasoning_text(
    *,
    text: Optional[str] = None,
    steps: Optional[Sequence[str]] = None,
) -> str:
    if text is not None and text.strip():
        return text
    if steps is not None:
        normalized_steps = [str(step).strip() for step in steps if str(step).strip()]
        return "\n".join(normalized_steps)
    raise ValueError("Either text or steps must be provided for canonical segmentation.")


def resolve_effective_latent_count(
    *,
    segment_count: int,
    latent_count_mode: str,
    fixed_latent_count: Optional[int],
    sentence_latent_cap: Optional[int] = None,
) -> int:
    latent_count_mode = latent_count_mode.lower()
    if latent_count_mode == "fixed":
        if fixed_latent_count is None:
            raise ValueError("fixed_latent_count is required when latent_count_mode='fixed'.")
        if fixed_latent_count < 0:
            raise ValueError("fixed_latent_count must be non-negative.")
        return fixed_latent_count
    if latent_count_mode != "sentence":
        raise ValueError(f"Unsupported latent_count_mode: {latent_count_mode}")

    effective_count = max(0, segment_count)
    if sentence_latent_cap is not None:
        if sentence_latent_cap <= 0:
            raise ValueError("sentence_latent_cap must be positive when provided.")
        effective_count = min(effective_count, sentence_latent_cap)
    return effective_count
