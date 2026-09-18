from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from typing import Iterable


ANSWER_MARKER = "The answer is:"
ORIGINAL_NUMERIC_MATCH_DATASETS = frozenset({"gsm-hard"})
_MATH_COMMA_SPACING_RE = re.compile(r"\s*,\s*")
_LATEX_COMMAND_BACKSLASH_RE = re.compile(r"\\+([A-Za-z]+)")
_LATEX_SIZING_COMMAND_RE = re.compile(r"\\(?:left|right)(?=\s|[()[\]{}|.]|\\)")
_CIRCLED_DIGIT_VALUES = {chr(0x24EA): "0"}
_CIRCLED_DIGIT_VALUES.update(
    {chr(codepoint): str(index) for index, codepoint in enumerate(range(0x2460, 0x2474), start=1)}
)
_CIRCLED_DIGIT_WORD_SEPARATOR_RE = re.compile(r"\band\b", re.IGNORECASE)
_GENERIC_ANSWER_MARKER_RE = re.compile(
    r"(?:the answer is|final answer)\s*(?::|\uFF1A)?\s*|(?:answer)\s*(?::|\uFF1A)\s*",
    re.IGNORECASE,
)
_CHOICE_LETTER_RE = re.compile(r"^\(?\s*([A-E])\s*\)?\s*[.。:：;；]?$", re.IGNORECASE)
_CHOICE_LABEL_PREFIX_RE = re.compile(r"^([A-E])\s*[\)\].:：]", re.IGNORECASE)
_CHOICE_NAMED_RE = re.compile(
    r"^(?:option|choice)\s*(?:is\s*)?[\(\[]?\s*([A-E])\s*[\)\].:：]?(?:\s|$)",
    re.IGNORECASE,
)
_CHOICE_ANSWER_TEXT_RE = re.compile(
    r"^(?:the\s+)?(?:correct\s+)?answer\s+(?:is\s*)?(?:option\s*)?[\(\[]?\s*([A-E])\s*[\)\].:：]?(?:\s|$)",
    re.IGNORECASE,
)
_CHOICE_REASON_TAIL_RE = re.compile(r"^([A-E])\b\s*(?:because|since|as)\b", re.IGNORECASE)
_CHOICE_OPTION_LINE_RE = re.compile(r"^([A-E])\s*[\)\].:：]\s*(.*)$", re.IGNORECASE)
_CHOICE_OPTION_MARKER_RE = re.compile(r"([A-E])\s*[\)\].:：]", re.IGNORECASE)
_CHOICE_TRAILING_PUNCTUATION = " .;。；"


def infer_answer_dataset_family(data_name: str | os.PathLike[str] | None) -> str | None:
    if data_name is None:
        return None
    lowered = str(data_name).replace("\\", "/").lower()
    if (
        re.search(r"(^|[/_.-])math[_-]?qa($|[/_.-])", lowered)
        or re.search(r"(^|[/_.-])aqua(?:[_-]?rat)?($|[/_.-])", lowered)
    ):
        return "multiple_choice"
    if (
        re.search(r"(^|[/_.-])math($|[/_.-])", lowered)
        or "competition_math" in lowered
        or "math500" in lowered
        or "numinamath" in lowered
        or "olympiadbench" in lowered
        or re.search(r"(^|[/_.-])aime($|[/_.-]|\d)", lowered)
        or re.search(r"(^|[/_.-])amc(?:23|[_-]?2023)($|[/_.-])", lowered)
        or "oe_to_maths" in lowered
        or "oe_to_physics" in lowered
    ):
        return "math"
    return None


def iter_answer_candidates(text: object) -> tuple[object, ...]:
    if isinstance(text, Sequence) and not isinstance(text, (str, bytes, bytearray)):
        return tuple(text)
    return (text,)


def _strip_answer_wrappers(text: object) -> str:
    value = str(text)
    if "####" in value:
        value = value.rsplit("####", 1)[-1]
    if ANSWER_MARKER in value:
        value = value.rsplit(ANSWER_MARKER, 1)[-1]
    return value.strip()


def _extract_boxed_content_span(text: str, start: int) -> tuple[str, int]:
    token = "\\boxed"
    if not text.startswith(token, start):
        return "", -1

    cursor = start + len(token)
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    if cursor >= len(text):
        return "", -1

    if text[cursor] == "{":
        depth = 0
        content_start = cursor + 1
        for idx in range(cursor, len(text)):
            char = text[idx]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[content_start:idx].strip(), idx + 1
        return "", -1

    end = cursor
    while end < len(text) and not text[end].isspace():
        end += 1
    return text[cursor:end].strip(), end


def _extract_last_boxed_content(text: str) -> str:
    token = "\\boxed"
    start = text.rfind(token)
    if start < 0:
        return ""
    content, _ = _extract_boxed_content_span(text, start)
    return content


def _strip_boxed_wrapper(text: str) -> str:
    value = text.strip()
    if not value.startswith("\\boxed"):
        return value
    return _extract_last_boxed_content(value) or value


def _strip_math_delimiters(text: str) -> str:
    value = text.strip()
    for left, right in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if value.startswith(left) and value.endswith(right) and len(value) >= len(left) + len(right):
            value = value[len(left) : -len(right)].strip()
    value = _strip_boxed_wrapper(value)
    value = value.replace("$$", "").replace("$", "")
    value = value.replace("\\(", "").replace("\\)", "")
    value = value.replace("\\[", "").replace("\\]", "")
    value = _strip_boxed_wrapper(value)
    return value.strip()


def _finalize_math_payload(value: str) -> str:
    value = _MATH_COMMA_SPACING_RE.sub(",", value)
    value = value.strip().rstrip(" .;")
    if re.fullmatch(r"[+-]?\d+", value):
        return str(int(value))
    return value


def _canonicalize_latex_command_backslashes(value: str) -> str:
    return _LATEX_COMMAND_BACKSLASH_RE.sub(lambda match: "\\" + match.group(1), value)


def _strip_latex_sizing_commands(value: str) -> str:
    return _LATEX_SIZING_COMMAND_RE.sub("", value)


def _is_circled_digit_selection_payload(payload: str) -> bool:
    if not any(char in _CIRCLED_DIGIT_VALUES for char in payload):
        return False
    remainder = "".join(char for char in payload if char not in _CIRCLED_DIGIT_VALUES)
    remainder = _CIRCLED_DIGIT_WORD_SEPARATOR_RE.sub("", remainder)
    return all(char.isspace() or char in ",;，、()[]{}" for char in remainder)


def _normalize_math_payload(text: object) -> str:
    value = _strip_math_delimiters(_strip_answer_wrappers(text))
    value = _canonicalize_latex_command_backslashes(value)
    value = _strip_latex_sizing_commands(value)
    return _finalize_math_payload(value)


def _math_payload_variants(payload: str) -> tuple[str, ...]:
    variants = [payload]
    if _is_circled_digit_selection_payload(payload):
        circled_digits = [
            _CIRCLED_DIGIT_VALUES[char]
            for char in payload
            if char in _CIRCLED_DIGIT_VALUES
        ]
        variants.append(",".join(circled_digits))
        variants.append(" and ".join(circled_digits))
    return tuple(dict.fromkeys(_finalize_math_payload(variant) for variant in variants if variant))


def _extract_after_last_generic_marker(text: object) -> str:
    value = str(text).strip()
    matches = list(_GENERIC_ANSWER_MARKER_RE.finditer(value))
    if not matches:
        return ""
    tail = value[matches[-1].end() :].strip()
    if not tail:
        return ""
    for line in tail.splitlines():
        line = line.strip()
        if line:
            return line
    return tail


def _extract_multiple_choice_label(value: str, *, allow_reason_tail: bool = False) -> str:
    collapsed = re.sub(r"\s+", " ", _strip_math_delimiters(value).strip().strip("\"'`"))
    if not collapsed:
        return ""
    for pattern in (
        _CHOICE_LETTER_RE,
        _CHOICE_LABEL_PREFIX_RE,
        _CHOICE_NAMED_RE,
        _CHOICE_ANSWER_TEXT_RE,
    ):
        match = pattern.search(collapsed)
        if match:
            return match.group(1).upper()
    if allow_reason_tail:
        match = _CHOICE_REASON_TAIL_RE.search(collapsed)
        if match:
            return match.group(1).upper()
    return ""


def _normalize_multiple_choice_content(value: str) -> str:
    collapsed = re.sub(r"\s+", " ", _strip_math_delimiters(value).strip().strip("\"'`"))
    return collapsed.rstrip(_CHOICE_TRAILING_PUNCTUATION).strip().lower()


def _normalize_multiple_choice_payload(text: object) -> str:
    raw_value = str(text).strip()
    if not raw_value:
        return ""

    marked = _extract_after_last_generic_marker(raw_value)
    candidates: list[str] = []
    if marked:
        candidates.append(marked)

    stripped = _strip_answer_wrappers(raw_value)
    candidates.append(stripped)

    lines = [line.strip().lstrip("#").strip() for line in raw_value.splitlines() if line.strip()]
    if lines:
        candidates.append(lines[-1])

    for candidate in candidates:
        label = _extract_multiple_choice_label(candidate, allow_reason_tail=True)
        if label:
            return label
    return _normalize_multiple_choice_content(candidates[0]) if candidates else ""


def _multiple_choice_gold_payloads(answer: object) -> tuple[str, ...]:
    payloads = []
    for candidate in iter_answer_candidates(answer):
        payload = _normalize_multiple_choice_payload(candidate)
        if payload:
            payloads.append(payload)
    return tuple(dict.fromkeys(payloads))


def _iter_multiple_choice_options(options: object) -> tuple[tuple[str, str], ...]:
    if options is None:
        return ()
    if isinstance(options, Sequence) and not isinstance(options, (str, bytes, bytearray)):
        option_items = [str(option).strip() for option in options if str(option).strip()]
    else:
        text = str(options).strip()
        markers = list(_CHOICE_OPTION_MARKER_RE.finditer(text))
        if not markers:
            option_items = [text] if text else []
        else:
            option_items = []
            for idx, marker in enumerate(markers):
                start = marker.start()
                end = markers[idx + 1].start() if idx + 1 < len(markers) else len(text)
                option_items.append(text[start:end].strip(" ,;\t\r\n"))

    parsed = []
    for option in option_items:
        match = _CHOICE_OPTION_LINE_RE.match(option)
        if not match:
            continue
        parsed.append((match.group(1).upper(), match.group(2).strip()))
    return tuple(parsed)


def build_multiple_choice_answer_candidates(answer: object, options: object = None) -> tuple[str, ...]:
    candidates = list(_multiple_choice_gold_payloads(answer))
    labels = [candidate for candidate in candidates if re.fullmatch(r"[A-E]", candidate)]
    if not labels:
        return tuple(dict.fromkeys(candidates))

    parsed_options = _iter_multiple_choice_options(options)
    text_by_label = {label: text for label, text in parsed_options}
    text_counts = {}
    for _label, text in parsed_options:
        normalized_text = _normalize_multiple_choice_content(text)
        if normalized_text:
            text_counts[normalized_text] = text_counts.get(normalized_text, 0) + 1

    for label in labels:
        option_text = text_by_label.get(label, "")
        normalized_text = _normalize_multiple_choice_content(option_text)
        if normalized_text and text_counts.get(normalized_text, 0) == 1:
            candidates.append(normalized_text)
    return tuple(dict.fromkeys(candidates))


def build_gold_answer_for_evaluation(
    data_name: str | os.PathLike[str] | None,
    answer: object,
    sample: Mapping[str, object] | None = None,
) -> object:
    if infer_answer_dataset_family(data_name) != "multiple_choice":
        return answer
    options = sample.get("options") if sample is not None else None
    return build_multiple_choice_answer_candidates(answer, options)


def extract_answer_display_payload(
    text: object,
    *,
    data_name: str | os.PathLike[str] | None = None,
) -> str:
    values = [
        _strip_answer_wrappers(candidate)
        for candidate in iter_answer_candidates(text)
        if str(candidate).strip()
    ]
    if not values:
        return ""
    family = infer_answer_dataset_family(data_name)
    if family == "math":
        values = [_strip_math_delimiters(value) for value in values]
    elif family == "multiple_choice":
        values = [_normalize_multiple_choice_payload(value) for value in values]
    else:
        values = [value.replace(",", "").strip() for value in values]
    return " | ".join(value for value in values if value)


def extract_answer_candidate(
    text: object,
    *,
    data_name: str | os.PathLike[str] | None = None,
) -> str:
    raw_value = str(text).strip()
    if not raw_value:
        return ""

    if "####" in raw_value or ANSWER_MARKER in raw_value:
        return extract_answer_display_payload(raw_value, data_name=data_name)

    marked = _extract_after_last_generic_marker(raw_value)
    if marked:
        return marked

    lines = [line.strip() for line in raw_value.splitlines() if line.strip()]
    if lines:
        return lines[-1].lstrip("#").strip()
    return raw_value


def format_answer_text_for_display(
    text: object,
    *,
    data_name: str | os.PathLike[str] | None = None,
) -> str:
    payload = extract_answer_display_payload(text, data_name=data_name)
    if not payload:
        return ANSWER_MARKER
    return f"{ANSWER_MARKER} {payload}"


def prepare_answer_text_for_evaluation(
    text: object,
    *,
    data_name: str | os.PathLike[str] | None = None,
) -> str:
    candidate = extract_answer_candidate(text, data_name=data_name)
    if not candidate:
        return str(text).strip()
    return format_answer_text_for_display(candidate, data_name=data_name)


def extract_answer_payload(
    text: object,
    *,
    data_name: str | os.PathLike[str] | None = None,
) -> str:
    payloads = extract_answer_payloads(text, data_name=data_name)
    return payloads[0] if payloads else ""


def extract_answer_payloads(
    text: object,
    *,
    data_name: str | os.PathLike[str] | None = None,
) -> tuple[str, ...]:
    payloads = []
    family = infer_answer_dataset_family(data_name)
    for candidate in iter_answer_candidates(text):
        if not str(candidate).strip():
            continue
        if family == "math":
            payload = _normalize_math_payload(candidate)
            if payload:
                payloads.extend(_math_payload_variants(payload))
            continue
        if family == "multiple_choice":
            payload = _normalize_multiple_choice_payload(candidate)
            if payload:
                payloads.append(payload)
            continue
        else:
            payload = _strip_answer_wrappers(candidate).replace(",", "").strip()
        if payload:
            payloads.append(payload)
    return tuple(dict.fromkeys(payloads))


def extract_answer_number(text: object) -> float:
    value = extract_answer_payload(text)
    fraction_match = re.fullmatch(r"(-?\d+)\s*/\s*(-?\d+)", value)
    if fraction_match:
        numerator = float(fraction_match.group(1))
        denominator = float(fraction_match.group(2))
        if denominator != 0:
            return numerator / denominator
        return float("inf")

    pred = [s for s in re.findall(r"-?\d+\.?\d*", value)]
    if not pred:
        return float("inf")
    return float(pred[-1])


def compute_answer_exact_match(
    gold: Iterable[object],
    pred: Iterable[object],
    *,
    data_name: str | os.PathLike[str] | None = None,
) -> float:
    gold_list = list(gold)
    pred_list = list(pred)
    if not gold_list:
        return 0.0

    correct = 0
    for pred_item, gold_item in zip(pred_list, gold_list):
        pred_payloads = extract_answer_payloads(pred_item, data_name=data_name)
        gold_payloads = extract_answer_payloads(gold_item, data_name=data_name)
        if any(
            pred_payload == gold_payload
            for pred_payload in pred_payloads
            for gold_payload in gold_payloads
        ):
            correct += 1
    return correct / len(gold_list)


def compute_answer_numeric_match(gold: Iterable[object], pred: Iterable[object]) -> float:
    gold_list = list(gold)
    pred_list = list(pred)
    if not gold_list:
        return 0.0

    correct = 0
    for pred_item, gold_item in zip(pred_list, gold_list):
        pred_numbers = [extract_answer_number(candidate) for candidate in iter_answer_candidates(pred_item)]
        gold_numbers = [extract_answer_number(candidate) for candidate in iter_answer_candidates(gold_item)]
        if any(
            math.isfinite(pred_number)
            and math.isfinite(gold_number)
            and pred_number == gold_number
            for pred_number in pred_numbers
            for gold_number in gold_numbers
        ):
            correct += 1
    return correct / len(gold_list)


def compute_dataset_answer_accuracy(data_name: str, gold: Iterable[object], pred: Iterable[object]) -> float:
    if data_name.lower() in ORIGINAL_NUMERIC_MATCH_DATASETS:
        return compute_answer_numeric_match(gold, pred)
    return compute_answer_exact_match(gold, pred, data_name=data_name)
