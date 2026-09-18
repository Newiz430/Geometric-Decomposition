from __future__ import annotations

import re
from typing import Iterator, List, Tuple


_CLOSING_CHARS = frozenset(
    "\"')}]"
    "\u201d\u2019"
    "\u3011\u300b\u300d\u300f"
)
_STRUCTURAL_LINE_RE = re.compile(r"^\s*(?:#{1,6}\s|//|/\*|\*\s|--\s|>\s?|[-+*]\s|\d+[.)]\s)")
_CODE_KEYWORD_RE = re.compile(
    r"^(?:\s*(?:def|class|import|from|const|let|var|public|private|static|void)\b|"
    r"\s*(?:if|elif|else|for|while|try|except|with)\b.*(?:[:({])|"
    r".*\breturn\b\s+[A-Za-z0-9_({\['\"-]|"
    r".*\bfunction\b\s*(?:[A-Za-z_]\w*)?\s*\(|"
    r".*\b(?:int|float|double|bool|string)\s+[A-Za-z_]\w*\s*(?:[=;,(]|\[\]))"
)
_FENCE_OPENER_RE = re.compile(r"^[ \t]*(?P<fence>`{3,}|~{3,})[^\r\n]*$")
_ASY_FENCE_OPENER_RE = re.compile(r"^[ \t]*\[asy\][ \t]*$", re.IGNORECASE)
_ASY_FENCE_CLOSER_RE = re.compile(r"^[ \t]*\[/asy\][ \t]*$", re.IGNORECASE)
_DISPLAY_MATH_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"\$(?:\\.|[^$\\])+\$")
_BRACKET_DISPLAY_MATH_RE = re.compile(r"\\\[(?:.|\n)*?\\\]", re.DOTALL)
_PAREN_INLINE_MATH_RE = re.compile(r"\\\((?:.|\n)*?\\\)", re.DOTALL)
_LATEX_ENV_BLOCK_RE = re.compile(r"\\begin\{([A-Za-z*]+)\}(?:.|\n)*?\\end\{\1\}", re.DOTALL)
_LATEX_COMMAND_WITH_ARGS_RE = re.compile(r"\\[A-Za-z]+(?:\*?)(?:\{[^{}]*\})+")
_LATEX_COMMAND_RE = re.compile(r"\\[A-Za-z]+(?:\*?)")
_DISCOURSE_START_RE = re.compile(
    r"^(?:Therefore|Thus|So|Hence|Then|Conversely|Similarly|Finally|Recall|Observe|Notice|It follows)\b"
)
_SEMICOLON_DISCOURSE_START_RE = re.compile(
    r"^(?:and\s+)?(?:finally|therefore|thus|then|so|hence)\b",
    re.IGNORECASE,
)


def split_reasoning_steps(text: str) -> List[str]:
    if not text:
        return []

    steps: List[str] = []
    for kind, block in _iter_top_level_blocks(text):
        if kind == "fenced":
            if block.strip():
                steps.append(block)
            continue
        steps.extend(_split_text_block(block))

    return [step for step in steps if step.strip()]


def format_reasoning_cot(text: str, include_last_step: bool = True) -> str:
    steps = split_reasoning_steps(text)
    if not include_last_step:
        steps = steps[:-1]

    rebuilt = "".join(steps).strip()
    if not rebuilt:
        return ""
    return rebuilt + "\n"


def _iter_top_level_blocks(text: str) -> Iterator[Tuple[str, str]]:
    normal_buffer: List[str] = []
    fence_buffer: List[str] = []
    fence_info: Tuple[str, object] | None = None

    for line in text.splitlines(keepends=True):
        if fence_info is None:
            parsed_fence = _parse_fence_opener(line)
            if parsed_fence is None:
                normal_buffer.append(line)
                continue

            if normal_buffer:
                yield "text", "".join(normal_buffer)
                normal_buffer = []

            fence_info = parsed_fence
            fence_buffer.append(line)
            continue

        fence_buffer.append(line)
        if _is_fence_closer(line, *fence_info):
            yield "fenced", "".join(fence_buffer)
            fence_buffer = []
            fence_info = None

    if fence_buffer:
        yield "fenced", "".join(fence_buffer)
    elif normal_buffer:
        yield "text", "".join(normal_buffer)


def _parse_fence_opener(line: str) -> Tuple[str, int] | None:
    match = _FENCE_OPENER_RE.match(line.rstrip("\r\n"))
    if match is not None:
        fence = match.group("fence")
        return fence[0], len(fence)
    if _ASY_FENCE_OPENER_RE.match(line.rstrip("\r\n")):
        return "asy", None
    return None


def _is_fence_closer(line: str, fence_char: str, fence_len: object) -> bool:
    line = line.rstrip("\r\n")
    if fence_char == "asy":
        return _ASY_FENCE_CLOSER_RE.match(line) is not None
    return re.match(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line) is not None


def _split_text_block(text: str) -> List[str]:
    steps: List[str] = []
    paragraph_lines: List[str] = []

    for line in text.splitlines(keepends=True):
        if not line.strip():
            if paragraph_lines:
                steps.extend(_split_paragraph("".join(paragraph_lines)))
                paragraph_lines = []
            if steps:
                steps[-1] += line
            continue

        if _looks_atomic_line(line):
            if paragraph_lines:
                steps.extend(_split_paragraph("".join(paragraph_lines)))
                paragraph_lines = []
            steps.append(line)
            continue

        paragraph_lines.append(line)

    if paragraph_lines:
        steps.extend(_split_paragraph("".join(paragraph_lines)))

    return steps


def _looks_atomic_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False

    if re.match(r"^(?: {4,}|\t+)", line):
        return True
    if _STRUCTURAL_LINE_RE.match(line):
        return True

    analysis_text = _strip_inline_code_spans(stripped)
    analysis_text = _strip_latex_markup_for_atomic_detection(analysis_text)

    hints = 0
    if re.search(r"[{}\[\]]|=>|->|::|:=|==|!=|<=|>=|&&|\|\|", analysis_text):
        hints += 1
    if _CODE_KEYWORD_RE.search(analysis_text):
        hints += 1
    if ";" in analysis_text and "=" in analysis_text:
        hints += 1
    if re.search(r"[A-Za-z_]\w*\.[A-Za-z_]\w*", analysis_text):
        hints += 1
    if re.search(r"</?[A-Za-z][^>]*>", analysis_text):
        hints += 1
    return hints >= 2


def _strip_latex_markup_for_atomic_detection(text: str) -> str:
    stripped = _DISPLAY_MATH_RE.sub(" ", text)
    stripped = _INLINE_MATH_RE.sub(" ", stripped)
    stripped = _BRACKET_DISPLAY_MATH_RE.sub(" ", stripped)
    stripped = _PAREN_INLINE_MATH_RE.sub(" ", stripped)
    stripped = _LATEX_ENV_BLOCK_RE.sub(" ", stripped)

    previous = None
    while stripped != previous:
        previous = stripped
        stripped = _LATEX_COMMAND_WITH_ARGS_RE.sub(" ", stripped)

    stripped = _LATEX_COMMAND_RE.sub(" ", stripped)
    return stripped


def _split_paragraph(text: str) -> List[str]:
    steps: List[str] = []
    current: List[str] = []
    index = 0

    while index < len(text):
        if _should_split_before_discourse_marker(text, index, current):
            _flush_current_step(current, steps)
            continue

        if text[index] == "`":
            inline_end = _consume_inline_code(text, index)
            current.append(text[index:inline_end])
            index = inline_end
            continue

        dot_run_end = _consume_dot_run(text, index)
        if dot_run_end - index >= 3:
            current.append(text[index:dot_run_end])
            if _should_split_after_punctuation(text, index, dot_run_end, punctuation="..."):
                trailer_end = _consume_trailing_boundary_text(text, dot_run_end)
                current.append(text[dot_run_end:trailer_end])
                _flush_current_step(current, steps)
                index = trailer_end
                continue
            index = dot_run_end
            continue

        punctuation = text[index]
        current.append(punctuation)

        if punctuation in ".!?;" "\u3002\uff01\uff1f\uff1b\uff0e\u2026" and _should_split_after_punctuation(
            text,
            index,
            index + 1,
            punctuation=punctuation,
        ):
            trailer_end = _consume_trailing_boundary_text(text, index + 1)
            current.append(text[index + 1:trailer_end])
            _flush_current_step(current, steps)
            index = trailer_end
            continue

        index += 1

    _flush_current_step(current, steps)
    return steps


def _consume_inline_code(text: str, start: int) -> int:
    run_end = start
    while run_end < len(text) and text[run_end] == "`":
        run_end += 1

    marker = text[start:run_end]
    closing = text.find(marker, run_end)
    if closing < 0:
        return run_end
    return closing + len(marker)


def _strip_inline_code_spans(text: str) -> str:
    cleaned: List[str] = []
    index = 0
    while index < len(text):
        if text[index] == "`":
            index = _consume_inline_code(text, index)
            continue
        cleaned.append(text[index])
        index += 1
    return "".join(cleaned)


def _consume_dot_run(text: str, start: int) -> int:
    end = start
    while end < len(text) and text[end] == ".":
        end += 1
    return end


def _should_split_after_punctuation(text: str, start: int, end: int, punctuation: str) -> bool:
    prev_char = text[start - 1] if start > 0 else ""
    next_char = text[end] if end < len(text) else ""

    if punctuation == ".":
        if prev_char.isdigit() and next_char.isdigit():
            return False
        if _is_identifier_char(prev_char) and _is_identifier_char(next_char):
            return False

    if punctuation == "...":
        if next_char and not next_char.isspace():
            return False

    if (
        punctuation in {";", "\uff1b"}
        and not _starts_semicolon_discourse_clause(text, end)
        and _looks_codeish_semicolon_context(text, start, end)
    ):
        return False

    lookahead = _advance_past_post_punctuation_boundary_markup(text, end)

    if lookahead >= len(text):
        return True

    next_index = _next_non_space_index(text, lookahead)
    if next_index >= len(text):
        return True

    had_transparent_markup = lookahead > end
    has_whitespace_gap = next_index > lookahead
    next_visible = text[next_index]

    if punctuation in {".", "...", ";"} and not (has_whitespace_gap or had_transparent_markup):
        return False

    return _looks_sentence_start(text, next_index, has_whitespace_gap=has_whitespace_gap, next_visible=next_visible)


def _consume_trailing_boundary_text(text: str, start: int) -> int:
    return _advance_past_post_punctuation_boundary_markup(text, start)


def _next_non_space_index(text: str, start: int) -> int:
    index = start
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _looks_sentence_start(text: str, index: int, has_whitespace_gap: bool, next_visible: str) -> bool:
    del has_whitespace_gap
    if _starts_latex_math_opener(text, index):
        return True
    if _is_cjk(next_visible) or next_visible.isdigit() or next_visible in (
        "\"'`([{"
        "\u201c\u2018"
        "\uff08\u3010\u300a\u300c\u300e"
    ):
        return True
    if "A" <= next_visible <= "Z":
        return True

    return False


def _looks_codeish_semicolon_context(text: str, start: int, end: int) -> bool:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)

    line = text[line_start:line_end]
    if "=" in line:
        return True
    if _looks_atomic_line(line):
        return True

    before = text[line_start:start]
    after = text[end:line_end]
    prev_token = re.search(r"([A-Za-z_][\w.]*)\s*$", before)
    next_token = re.match(r"\s*([A-Za-z_][\w.]*)", after)
    if prev_token and next_token and next_token.group(1)[0].islower():
        return True
    return False


def _is_identifier_char(char: str) -> bool:
    return bool(char) and (char.isalnum() or char == "_")


def _is_cjk(char: str) -> bool:
    if not char:
        return False
    return (
        "\u3400" <= char <= "\u4dbf"
        or "\u4e00" <= char <= "\u9fff"
        or "\uf900" <= char <= "\ufaff"
    )


def _consume_transparent_post_punctuation_markup(text: str, start: int) -> int:
    index = start
    while True:
        advanced = False
        while index < len(text) and text[index] in _CLOSING_CHARS:
            index += 1
            advanced = True

        if text.startswith(r"\)", index) or text.startswith(r"\]", index):
            index += 2
            advanced = True
            continue

        if text.startswith(r"\end{", index):
            closing = text.find("}", index + len(r"\end{"))
            if closing >= 0:
                index = closing + 1
                advanced = True
                continue

        consumed_dollars = _consume_probable_latex_dollar_closer(text, index)
        if consumed_dollars > index:
            index = consumed_dollars
            advanced = True
            continue

        if not advanced:
            break
    return index


def _advance_past_post_punctuation_boundary_markup(text: str, start: int) -> int:
    index = _consume_transparent_post_punctuation_markup(text, start)
    while True:
        spaced_index = _next_non_space_index(text, index)
        advanced = _consume_transparent_post_punctuation_markup(text, spaced_index)
        if advanced == spaced_index:
            return spaced_index
        index = advanced


def _consume_probable_latex_dollar_closer(text: str, start: int) -> int:
    if start >= len(text) or text[start] != "$":
        return start

    end = start
    while end < len(text) and text[end] == "$":
        end += 1

    next_index = _next_non_space_index(text, end)
    if next_index >= len(text):
        return end

    if _starts_latex_sentence_after_closer(text, next_index):
        return end
    return start


def _starts_latex_sentence_after_closer(text: str, index: int) -> bool:
    if index >= len(text):
        return True
    if text.startswith(r"\)", index) or text.startswith(r"\]", index) or text.startswith(r"\end{", index):
        return True
    next_visible = text[index]
    if _starts_latex_math_opener(text, index):
        return True
    if _is_cjk(next_visible) or next_visible.isdigit():
        return True
    if "A" <= next_visible <= "Z":
        return True
    if next_visible in "\"'`([{\u201c\u2018\uff08\u3010\u300a\u300c\u300e":
        return True
    return False


def _starts_latex_math_opener(text: str, index: int) -> bool:
    return (
        text.startswith("$$", index)
        or text.startswith("$", index)
        or text.startswith(r"\(", index)
        or text.startswith(r"\[", index)
        or text.startswith(r"\begin{", index)
    )


def _starts_discourse_clause(text: str, index: int) -> bool:
    next_index = _next_non_space_index(text, index)
    if next_index >= len(text):
        return False
    return _DISCOURSE_START_RE.match(text[next_index:]) is not None


def _starts_semicolon_discourse_clause(text: str, index: int) -> bool:
    next_index = _next_non_space_index(text, index)
    if next_index >= len(text):
        return False
    return _SEMICOLON_DISCOURSE_START_RE.match(text[next_index:]) is not None


def _should_split_before_discourse_marker(text: str, index: int, current: List[str]) -> bool:
    if not current:
        return False
    if not _starts_discourse_clause(text, index):
        return False
    prefix = "".join(current)
    if re.search(r"(?:\$|\\\]|\\\)|\\end\{[^}]+\})\s*$", prefix):
        return True
    return False


def _flush_current_step(current: List[str], steps: List[str]) -> None:
    if not current:
        return

    step = "".join(current)
    if step.strip():
        steps.append(step)
    current.clear()
