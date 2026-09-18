import re


_ANSWER_MARKER_RE = re.compile(r"\bthe\s+answer\s+is\s*:", re.IGNORECASE)
_BOXED_PAYLOAD_PREFIX_RE = re.compile(r"\s*\$*\s*\\+boxed\s*\{", re.IGNORECASE)
_TEXT_PREFIX_RE = re.compile(r"\\+text\s*\{", re.IGNORECASE)
_BEGIN_ENV_RE = re.compile(r"\\+begin\s*\{[^{}]*\}", re.IGNORECASE)
_END_ENV_RE = re.compile(r"\\+end\s*\{[^{}]*\}", re.IGNORECASE)
_LEFT_DELIMITER_RE = re.compile(r"\\+left(?![A-Za-z])", re.IGNORECASE)
_RIGHT_DELIMITER_RE = re.compile(r"\\+right(?![A-Za-z])", re.IGNORECASE)


def _normalize_answer_probe(value: object) -> str:
    text = str(value).lower()
    text = _ANSWER_MARKER_RE.sub("", text)
    text = text.replace("$", "")
    text = text.replace("\\left", "")
    text = text.replace("\\right", "")
    while "\\\\" in text:
        text = text.replace("\\\\", "\\")
    return "".join(text.split())


def _neutralize_answer_markers(text: str) -> str:
    return _ANSWER_MARKER_RE.sub(
        lambda match: match.group(0).rsplit(":", 1)[0].rstrip(),
        text,
    )


def neutralize_answer_markers(text: object) -> str:
    return _neutralize_answer_markers(str(text).strip())


def _find_balanced_brace_end(text: str, open_brace_index: int) -> int | None:
    depth = 0
    index = open_brace_index
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] in "{}":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return None


def _top_level_answer_markers(text: str) -> list[re.Match]:
    matches = []
    depth = 0
    math_depth = 0
    env_depth = 0
    delimiter_depth = 0
    dollar_delimiter = None
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] in "{}":
            index += 2
            continue
        if dollar_delimiter is None:
            if text.startswith(r"\(", index) or text.startswith(r"\[", index):
                math_depth += 1
                index += 2
                continue
            if text.startswith(r"\)", index) or text.startswith(r"\]", index):
                math_depth = max(0, math_depth - 1)
                index += 2
                continue
            begin_match = _BEGIN_ENV_RE.match(text, index)
            if begin_match is not None:
                env_depth += 1
                index = begin_match.end()
                continue
            end_match = _END_ENV_RE.match(text, index)
            if end_match is not None:
                env_depth = max(0, env_depth - 1)
                index = end_match.end()
                continue
            left_match = _LEFT_DELIMITER_RE.match(text, index)
            if left_match is not None:
                delimiter_depth += 1
                index = left_match.end()
                continue
            right_match = _RIGHT_DELIMITER_RE.match(text, index)
            if right_match is not None:
                delimiter_depth = max(0, delimiter_depth - 1)
                index = right_match.end()
                continue
            if text.startswith("$$", index):
                dollar_delimiter = "$$"
                index += 2
                continue
            if char == "$":
                dollar_delimiter = "$"
                index += 1
                continue
        else:
            if text.startswith(dollar_delimiter, index):
                index += len(dollar_delimiter)
                dollar_delimiter = None
                continue
            index += 1
            continue
        if char == "{":
            depth += 1
            index += 1
            continue
        if char == "}":
            depth = max(0, depth - 1)
            index += 1
            continue
        if depth == 0 and math_depth == 0 and env_depth == 0 and delimiter_depth == 0:
            match = _ANSWER_MARKER_RE.match(text, index)
            if match is not None:
                matches.append(match)
                index = match.end()
                continue
        index += 1
    return matches


def _format_text_payload(payload: str) -> str:
    payload = payload.strip()
    if not payload:
        return ""
    if "\\" in payload or "{" in payload or "}" in payload:
        return payload
    return rf"\text{{{payload}}}"


def _clean_text_blocks_with_answer_markers(text: str) -> str:
    pieces = []
    cursor = 0
    while True:
        match = _TEXT_PREFIX_RE.search(text, cursor)
        if match is None:
            pieces.append(text[cursor:])
            break

        open_brace_index = match.end() - 1
        close_brace_index = _find_balanced_brace_end(text, open_brace_index)
        if close_brace_index is None:
            pieces.append(text[cursor:])
            break

        content = text[open_brace_index + 1 : close_brace_index]
        marker_matches = _top_level_answer_markers(content)
        if not marker_matches:
            pieces.append(text[cursor : open_brace_index + 1])
            pieces.append(_clean_text_blocks_with_answer_markers(content))
            pieces.append("}")
        else:
            pieces.append(text[cursor : match.start()])
            payload = content[marker_matches[-1].end() :].strip()
            pieces.append(_format_text_payload(payload))

        cursor = close_brace_index + 1
    return "".join(pieces)


def clean_numinamath_answer_value(answer_value: object) -> str:
    text = str(answer_value).strip().replace("####", "").strip()

    text = _clean_text_blocks_with_answer_markers(text).strip()
    marker_matches = _top_level_answer_markers(text)
    if marker_matches:
        text = text[marker_matches[-1].end() :].strip()
    text = _neutralize_answer_markers(text).strip()
    text = re.sub(r"^(?:\\quad|\\qquad|\\,|\\;|\\:|\\!|\s)+", "", text).strip()
    text = re.sub(r"\\+text\s*\{\s*\}", "", text).strip()
    return text


def _payload_starts_with_answer(payload: str, answer_value: object) -> bool:
    answer_text = clean_numinamath_answer_value(answer_value)
    if not answer_text:
        return False

    stripped_payload = payload.lstrip()
    while stripped_payload.startswith("$"):
        stripped_payload = stripped_payload[1:].lstrip()

    if re.fullmatch(r"[A-Za-z0-9]+", answer_text):
        return (
            re.match(
                rf"{re.escape(answer_text)}(?![A-Za-z0-9])",
                stripped_payload,
                re.IGNORECASE,
            )
            is not None
        )

    answer_probe = _normalize_answer_probe(answer_text)
    return bool(answer_probe) and _normalize_answer_probe(stripped_payload).startswith(
        answer_probe
    )


def strip_numinamath_embedded_answer(cot_text: object, answer_value: object) -> str:
    text = str(cot_text).strip()
    matches = _top_level_answer_markers(text)
    if not matches:
        return _neutralize_answer_markers(text)

    last_marker = matches[-1]
    payload = text[last_marker.end() :]
    if _BOXED_PAYLOAD_PREFIX_RE.match(payload):
        return _neutralize_answer_markers(text[: last_marker.start()]).rstrip()

    if _payload_starts_with_answer(payload, answer_value):
        return _neutralize_answer_markers(text[: last_marker.start()]).rstrip()

    return _neutralize_answer_markers(text)
