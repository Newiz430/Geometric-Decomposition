from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import requests

try:
    from gd.src.eval_answer import (
        extract_answer_payload,
        extract_answer_payloads,
        infer_answer_dataset_family,
    )
except ImportError:
    from src.eval_answer import (
        extract_answer_payload,
        extract_answer_payloads,
        infer_answer_dataset_family,
    )


TRUE_FALSE_RE = re.compile(r"\b(True|False)\b", re.IGNORECASE)
ANSWER_MARKER_RE = re.compile(
    r"(?:the answer is|final answer)\s*(?::|\uFF1A)?\s*|(?:answer)\s*(?::|\uFF1A)\s*",
    re.IGNORECASE,
)
def infer_special_dataset_family(dataset_hint: str | os.PathLike[str] | None) -> Optional[str]:
    if dataset_hint is None:
        return None
    lowered = str(dataset_hint).replace("\\", "/").lower()
    if "prontoqa" in lowered:
        return "prontoqa"
    if infer_answer_dataset_family(dataset_hint) == "math":
        return "math"
    return None


def is_special_eval_dataset(dataset_hint: str | os.PathLike[str] | None) -> bool:
    return infer_special_dataset_family(dataset_hint) is not None


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip())


def _strip_outer_math_delimiters(text: str) -> str:
    value = _collapse_ws(text)
    for left, right in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if value.startswith(left) and value.endswith(right) and len(value) >= len(left) + len(right):
            value = value[len(left) : -len(right)].strip()
    return value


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


def _strip_boxed_wrapper(text: str) -> str:
    value = _collapse_ws(text)
    if not value.startswith("\\boxed"):
        return value
    payload = _extract_last_boxed_content(value)
    return payload or value


def _trim_answer_candidate(text: str) -> str:
    value = str(text).strip()
    value = value.strip("# \n\t")
    value = _strip_boxed_wrapper(value)
    value = _strip_outer_math_delimiters(value)
    value = value.rstrip(" .;")
    return _collapse_ws(value)


def _extract_last_boxed_content(text: str) -> str:
    token = "\\boxed"
    start = text.rfind(token)
    if start < 0:
        return ""
    content, _ = _extract_boxed_content_span(text, start)
    return content

def _extract_after_last_marker(text: str) -> str:
    matches = list(ANSWER_MARKER_RE.finditer(text))
    if not matches:
        return ""
    start = matches[-1].end()
    tail = text[start:].strip()
    if not tail:
        return ""
    for line in tail.splitlines():
        line = line.strip()
        if line:
            return line
    return tail


def extract_math_answer_candidate(model_output: str) -> str:
    boxed = _extract_last_boxed_content(model_output)
    if boxed:
        return _trim_answer_candidate(boxed)
    marked = _extract_after_last_marker(model_output)
    if marked:
        return _trim_answer_candidate(marked)
    lines = [line.strip() for line in str(model_output).splitlines() if line.strip()]
    if lines:
        return _trim_answer_candidate(lines[-1])
    return _trim_answer_candidate(model_output)


def _normalize_math_exact_match(text: str) -> str:
    return extract_answer_payload(text, data_name="math")


def _normalize_math_exact_candidates(text: Any) -> tuple[str, ...]:
    return extract_answer_payloads(text, data_name="math")


def extract_prontoqa_answer_candidate(model_output: str) -> str:
    marked = _extract_after_last_marker(model_output)
    if marked:
        bool_match = TRUE_FALSE_RE.search(marked)
        if bool_match:
            return bool_match.group(1).title()
    matches = TRUE_FALSE_RE.findall(model_output)
    if matches:
        return matches[-1].title()
    return ""


def _normalize_prontoqa_exact_match(text: str) -> str:
    value = _collapse_ws(text).strip(" .;")
    if value.lower() == "true":
        return "True"
    if value.lower() == "false":
        return "False"
    return value


def _build_math_judge_prompt(candidate_answer: str, gold_answer: str) -> str:
    return (
        "Determine whether the candidate final answer is mathematically equivalent to the "
        "reference answer. The candidate may come from a boxed answer or an answer marker. "
        'Reply with only "YES" or "NO".\n'
        f"Candidate final answer: {candidate_answer}\n"
        f"Reference answer: {gold_answer}"
    )


def _build_prontoqa_judge_prompt(candidate_answer: str, gold_answer: str) -> str:
    return (
        "Determine whether the candidate final answer is equivalent to the reference answer "
        "for a boolean proof question. Treat logically equivalent final answers as correct. "
        'Reply with only "YES" or "NO".\n'
        f"Candidate final answer: {candidate_answer}\n"
        f"Reference answer: {gold_answer}"
    )


def _build_openai_chat_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    if trimmed.endswith("/v1"):
        return f"{trimmed}/chat/completions"
    return f"{trimmed}/v1/chat/completions"


class LLMJudgeClient:
    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.model_name = model_name or os.environ.get("SIMCOT_LLM_JUDGE_MODEL") or "gpt-4.1-mini"
        self.timeout_seconds = timeout_seconds
        self._memory_cache: dict[str, bool] = {}

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.model_name)

    def judge_yes_no(self, prompt: str) -> bool:
        cache_key = json.dumps({"model": self.model_name, "prompt": prompt}, ensure_ascii=False)
        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]

        if not self.available:
            raise RuntimeError("LLM judge is unavailable because OPENAI_API_KEY is not configured.")

        response = requests.post(
            _build_openai_chat_url(self.base_url),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        content = (
            payload.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        verdict = "YES" in content.upper()
        self._memory_cache[cache_key] = verdict
        return verdict


@dataclass
class AnswerEvalResult:
    dataset_family: str
    gold_answer: Any
    extracted_answer: str
    normalized_gold: str
    normalized_prediction: str
    exact_match: bool
    rule_judge_used: bool
    rule_judge_correct: Optional[bool]
    rule_judge_error: Optional[str]
    llm_judge_enabled: bool
    llm_judge_used: bool
    llm_judge_correct: Optional[bool]
    llm_judge_error: Optional[str]
    final_correct: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AnswerEvalSummary:
    dataset_family: str
    total: int
    exact_match_count: int
    rule_judge_used_count: int
    rule_judge_yes_count: int
    rule_judge_error_count: int
    llm_judge_used_count: int
    llm_judge_yes_count: int
    llm_judge_error_count: int
    final_correct_count: int

    def to_dict(self) -> dict:
        total = max(self.total, 1)
        return {
            "dataset_family": self.dataset_family,
            "total": self.total,
            "exact_match_count": self.exact_match_count,
            "exact_match_accuracy": self.exact_match_count / total,
            "rule_judge_used_count": self.rule_judge_used_count,
            "rule_judge_yes_count": self.rule_judge_yes_count,
            "rule_judge_accuracy_when_used": (
                self.rule_judge_yes_count / self.rule_judge_used_count
                if self.rule_judge_used_count
                else None
            ),
            "rule_judge_error_count": self.rule_judge_error_count,
            "llm_judge_used_count": self.llm_judge_used_count,
            "llm_judge_yes_count": self.llm_judge_yes_count,
            "llm_judge_accuracy_when_used": (
                self.llm_judge_yes_count / self.llm_judge_used_count
                if self.llm_judge_used_count
                else None
            ),
            "llm_judge_error_count": self.llm_judge_error_count,
            "final_correct_count": self.final_correct_count,
            "final_accuracy": self.final_correct_count / total,
        }


class SpecialAnswerEvaluator:
    def __init__(self, dataset_family: str) -> None:
        if dataset_family not in {"math", "prontoqa"}:
            raise ValueError(f"Unsupported special evaluator family: {dataset_family}")
        self.dataset_family = dataset_family
        self.llm_client = LLMJudgeClient()

    @classmethod
    def from_dataset_hint(cls, dataset_hint: str | os.PathLike[str] | None) -> Optional["SpecialAnswerEvaluator"]:
        family = infer_special_dataset_family(dataset_hint)
        if family is None:
            return None
        return cls(family)

    @property
    def llm_judge_available(self) -> bool:
        return self.llm_client.available

    @property
    def rule_judge_available(self) -> bool:
        if self.dataset_family != "math":
            return False
        try:
            from math_verify import ExprExtractionConfig  # noqa: F401
            from latex2sympy2_extended import NormalizationConfig  # noqa: F401
        except Exception:  # noqa: BLE001
            return False
        return True

    @property
    def has_non_exact_fallback(self) -> bool:
        return self.rule_judge_available or self.llm_judge_available

    def _evaluate_math_rule_equivalence(
        self,
        candidate_answer: str,
        gold_answer: str,
    ) -> tuple[bool, Optional[bool], Optional[str]]:
        if not self.rule_judge_available:
            return False, None, None
        try:
            from math_verify import (
                ExprExtractionConfig,
                LatexExtractionConfig,
                parse,
                verify,
            )
            from latex2sympy2_extended import NormalizationConfig

            gold_payload = gold_answer if gold_answer.strip().startswith("$") else f"${gold_answer}$"
            gold = parse(
                gold_payload,
                extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()],
            )
            answer = parse(
                candidate_answer,
                extraction_config=[
                    LatexExtractionConfig(
                        normalization_config=NormalizationConfig(
                            nits=False,
                            malformed_operators=False,
                            basic_latex=True,
                            boxed="all",
                            units=True,
                        ),
                        boxed_match_priority=0,
                        try_extract_without_anchor=False,
                    ),
                    ExprExtractionConfig(),
                ],
                extraction_mode="first_match",
            )
            if len(gold) == 0 or len(answer) == 0:
                return True, False, None
            return True, bool(verify(gold, answer)), None
        except Exception as exc:  # noqa: BLE001
            return True, None, str(exc)

    def _evaluate_math_rule_equivalence_any(
        self,
        candidate_answer: str,
        gold_answers: tuple[str, ...],
    ) -> tuple[bool, Optional[bool], Optional[str]]:
        rule_judge_used = False
        saw_negative = False
        errors = []
        for gold_answer in gold_answers:
            used, correct, error = self._evaluate_math_rule_equivalence(
                candidate_answer,
                gold_answer,
            )
            rule_judge_used = rule_judge_used or used
            if correct is True:
                return rule_judge_used, True, None
            if correct is False:
                saw_negative = True
            if error:
                errors.append(error)
        if saw_negative:
            return rule_judge_used, False, errors[0] if errors else None
        return rule_judge_used, None, errors[0] if errors else None

    def evaluate_response(self, model_output: str, gold_answer: Any) -> AnswerEvalResult:
        if self.dataset_family == "math":
            extracted_answer = extract_math_answer_candidate(model_output)
            normalized_gold_candidates = _normalize_math_exact_candidates(gold_answer)
            normalized_gold = " | ".join(normalized_gold_candidates)
            normalized_prediction = _normalize_math_exact_match(extracted_answer or model_output)
            prompt_builder = _build_math_judge_prompt
        else:
            extracted_answer = extract_prontoqa_answer_candidate(model_output)
            normalized_gold = _normalize_prontoqa_exact_match(gold_answer)
            normalized_prediction = _normalize_prontoqa_exact_match(extracted_answer)
            prompt_builder = _build_prontoqa_judge_prompt

        if self.dataset_family == "math":
            exact_match = bool(normalized_prediction) and normalized_prediction in normalized_gold_candidates
        else:
            exact_match = bool(normalized_prediction) and normalized_prediction == normalized_gold
        rule_judge_used = False
        rule_judge_correct = None
        rule_judge_error = None
        llm_judge_used = False
        llm_judge_correct = None
        llm_judge_error = None

        if not exact_match and self.dataset_family == "math":
            (
                rule_judge_used,
                rule_judge_correct,
                rule_judge_error,
            ) = self._evaluate_math_rule_equivalence_any(
                extracted_answer or normalized_prediction or str(model_output),
                normalized_gold_candidates,
            )

        if not exact_match and rule_judge_correct is not True and self.llm_client.available:
            llm_judge_used = True
            try:
                candidate_for_judge = extracted_answer or _collapse_ws(str(model_output))[-512:]
                if self.dataset_family == "math":
                    llm_judge_correct = any(
                        self.llm_client.judge_yes_no(prompt_builder(candidate_for_judge, gold_candidate))
                        for gold_candidate in normalized_gold_candidates
                    )
                else:
                    llm_judge_correct = self.llm_client.judge_yes_no(
                        prompt_builder(candidate_for_judge, gold_answer)
                    )
            except Exception as exc:  # noqa: BLE001
                llm_judge_error = str(exc)
                llm_judge_correct = None

        final_correct = exact_match or bool(rule_judge_correct) or bool(llm_judge_correct)
        return AnswerEvalResult(
            dataset_family=self.dataset_family,
            gold_answer=gold_answer,
            extracted_answer=extracted_answer,
            normalized_gold=normalized_gold,
            normalized_prediction=normalized_prediction,
            exact_match=exact_match,
            rule_judge_used=rule_judge_used,
            rule_judge_correct=rule_judge_correct,
            rule_judge_error=rule_judge_error,
            llm_judge_enabled=self.llm_client.available,
            llm_judge_used=llm_judge_used,
            llm_judge_correct=llm_judge_correct,
            llm_judge_error=llm_judge_error,
            final_correct=final_correct,
        )

    def summarize(self, results: list[AnswerEvalResult]) -> AnswerEvalSummary:
        return AnswerEvalSummary(
            dataset_family=self.dataset_family,
            total=len(results),
            exact_match_count=sum(result.exact_match for result in results),
            rule_judge_used_count=sum(result.rule_judge_used for result in results),
            rule_judge_yes_count=sum(result.rule_judge_correct is True for result in results),
            rule_judge_error_count=sum(bool(result.rule_judge_error) for result in results),
            llm_judge_used_count=sum(result.llm_judge_used for result in results),
            llm_judge_yes_count=sum(result.llm_judge_correct is True for result in results),
            llm_judge_error_count=sum(bool(result.llm_judge_error) for result in results),
            final_correct_count=sum(result.final_correct for result in results),
        )
