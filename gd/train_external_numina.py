# Modified from https://github.com/tatsu-lab/stanford_alpaca/blob/main/train.py
import logging
import os
import re
import sys
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Dict, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import transformers
from peft import LoraConfig, TaskType
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer

from reasoning_geometry.segmentation import (
    build_canonical_reasoning_segments,
    canonicalize_reasoning_steps,
    normalize_reasoning_text,
)
from src.distributed_runtime import validate_partitioned_training_configuration
from src.data_geometry import (
    DistributedBucketedBatchSampler,
    OriginalStepAlignedDistributedBucketedBatchSampler,
)
from src.model import CODI, DataArguments, ModelArguments, TrainingArguments as BaseTrainingArguments
from src.numinamath_formatting import (
    clean_numinamath_answer_value,
    neutralize_answer_markers,
    strip_numinamath_embedded_answer,
)
from src.step_diagnostics import (
    StepDiagnosticsMixin,
    to_scalar,
    write_task_metadata_jsonl,
)

import json

try:
    from train_geometry import _format_cov_runtime_summary
except ImportError:
    from gd.train_geometry import _format_cov_runtime_summary


IGNORE_INDEX = -100
_DEBUG_ANSWER_MARKER_RE = re.compile(r"\bthe\s+answer\s+is\s*:", re.IGNORECASE)


@dataclass
class TrainingArguments(BaseTrainingArguments):
    train_data_fraction: float = 1.0


def _debug_int_env(name: str, default: int) -> int:
    raw_value = os.environ.get(name, "").strip()
    if not raw_value:
        return default
    try:
        return int(raw_value)
    except ValueError:
        return default


_DEBUG_MAX_FORMAT_EXAMPLES = _debug_int_env("SIMCOT_TEST_DEBUG_MAX_FORMAT_EXAMPLES", 20)
_DEBUG_PREVIEW_CHARS = _debug_int_env("SIMCOT_TEST_DEBUG_PREVIEW_CHARS", 800)
_DEBUG_DECODE_CONTEXT = _debug_int_env("SIMCOT_TEST_DEBUG_DECODE_CONTEXT", 64)
_debug_format_examples_printed = 0


def _debug_prefix() -> str:
    return (
        "[train_external_test]"
        f"[rank={os.environ.get('RANK', '?')}]"
        f"[local_rank={os.environ.get('LOCAL_RANK', '?')}]"
        f"[pid={os.getpid()}]"
    )


def _debug_print(message: str) -> None:
    print(f"{_debug_prefix()} {message}", flush=True)


def _debug_preview(value: object, limit: Optional[int] = None) -> str:
    limit = _DEBUG_PREVIEW_CHARS if limit is None else limit
    text = str(value)
    text = text.replace("\r", "\\r").replace("\n", "\\n")
    if len(text) > limit:
        return text[:limit] + f"...<truncated {len(text) - limit} chars>"
    return text


def _debug_count_answer_markers(value: object) -> int:
    return len(_DEBUG_ANSWER_MARKER_RE.findall(str(value)))


def _debug_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _debug_len_summary(name: str, sequences: Sequence[torch.Tensor]) -> None:
    lengths = [len(sequence) for sequence in sequences]
    if not lengths:
        _debug_print(f"[tokenize_summary] {name}: count=0")
        return
    top = sorted(range(len(lengths)), key=lambda index: lengths[index], reverse=True)[:5]
    _debug_print(
        "[tokenize_summary] "
        + _debug_json(
            {
                "name": name,
                "count": len(lengths),
                "min": min(lengths),
                "max": max(lengths),
                "avg": round(sum(lengths) / len(lengths), 2),
                "top": [{"index": index, "length": lengths[index]} for index in top],
            }
        )
    )


def _resolve_train_data_fraction_limit(raw_data_len: Optional[int], training_args: TrainingArguments) -> Optional[int]:
    fraction = float(getattr(training_args, "train_data_fraction", 1.0))
    if fraction >= 1.0:
        return None
    if raw_data_len is None:
        raise ValueError("--train_data_fraction < 1.0 requires raw_data to support len().")
    return max(1, ceil(raw_data_len * fraction))


def _debug_prompt_match_indices(tokens: torch.Tensor, prompt: torch.Tensor) -> list[int]:
    if len(prompt) == 0 or len(tokens) < len(prompt):
        return []
    prompt = prompt.to(tokens.device)
    return [
        int(index)
        for index in (
            (tokens.unfold(0, len(prompt), 1) == prompt)
            .all(dim=1)
            .nonzero(as_tuple=True)[0]
            .detach()
            .cpu()
            .tolist()
        )
    ]


def _debug_decode_window(
    tokenizer: transformers.PreTrainedTokenizer,
    tokens: torch.Tensor,
    position: int,
    prompt_len: int,
) -> str:
    start = max(0, int(position) - _DEBUG_DECODE_CONTEXT)
    end = min(len(tokens), int(position) + prompt_len + _DEBUG_DECODE_CONTEXT)
    ids = [int(token_id) for token_id in tokens[start:end].detach().cpu().tolist()]
    try:
        return tokenizer.decode(ids, skip_special_tokens=False)
    except Exception as exc:  # pragma: no cover - diagnostic fallback only.
        return f"<decode failed: {type(exc).__name__}: {exc}; ids={ids}>"


def _debug_segment_for_position(debug_record: Optional[dict], sequence_name: str, position: int) -> str:
    if not debug_record:
        return "unknown"
    if sequence_name == "ref":
        source_len = int(debug_record.get("source_token_len", 0))
        cot_len = int(debug_record.get("cot_token_len", 0))
        if position < source_len:
            return "question/source"
        if position < source_len + cot_len:
            return "cot/target"
        return "answer"
    if sequence_name == "decoder":
        decoder_prefix_len = int(debug_record.get("decoder_prefix_len", 1))
        if position < decoder_prefix_len:
            return "decoder_prefix"
        return "answer"
    return "unknown"


def _debug_print_prompt_failure(
    *,
    sequence_name: str,
    tokens: torch.Tensor,
    answer_prompts: Sequence[torch.Tensor],
    tokenizer: transformers.PreTrainedTokenizer,
    debug_record: Optional[dict],
) -> None:
    reports = []
    for prompt_index, prompt in enumerate(answer_prompts):
        match_indices = _debug_prompt_match_indices(tokens, prompt)
        reports.append(
            {
                "prompt_index": prompt_index,
                "prompt_len": len(prompt),
                "prompt_ids": [int(token_id) for token_id in prompt.detach().cpu().tolist()],
                "match_count": len(match_indices),
                "match_indices": match_indices[:20],
            }
        )

    main_matches = reports[0]["match_indices"]
    payload = {
        "event": "answer_prompt_match_failure",
        "sequence_name": sequence_name,
        "token_length": len(tokens),
        "reports": reports,
    }
    if debug_record:
        payload.update(
            {
                "task_id": debug_record.get("task_id"),
                "formatted_index": debug_record.get("formatted_index"),
                "raw_marker_counts": debug_record.get("raw_marker_counts"),
                "formatted_marker_counts": debug_record.get("formatted_marker_counts"),
                "source_token_len": debug_record.get("source_token_len"),
                "cot_token_len": debug_record.get("cot_token_len"),
                "answer_token_len": debug_record.get("answer_token_len"),
                "ref_token_len": debug_record.get("ref_token_len"),
                "decoder_token_len": debug_record.get("decoder_token_len"),
            }
        )
    _debug_print("[answer_position_failure] " + _debug_json(payload))

    if debug_record:
        for key in (
            "raw_question",
            "formatted_question",
            "raw_cot",
            "formatted_cot",
            "raw_answer",
            "clean_answer_value",
            "answer_text",
        ):
            _debug_print(f"[answer_position_failure.{key}] {_debug_preview(debug_record.get(key, ''))}")

    positions_to_decode = main_matches if main_matches else [0, max(0, len(tokens) - 1)]
    for position in positions_to_decode[:20]:
        _debug_print(
            "[answer_position_failure.context] "
            + _debug_json(
                {
                    "sequence_name": sequence_name,
                    "position": int(position),
                    "segment": _debug_segment_for_position(debug_record, sequence_name, int(position)),
                    "decoded": _debug_decode_window(
                        tokenizer,
                        tokens,
                        int(position),
                        len(answer_prompts[0]),
                    ),
                }
            )
        )


def _collect_basic_logs(loss, outputs):
    return {
        "loss": to_scalar(loss),
        "ce_loss": to_scalar(outputs.get("ce_loss")),
        "distill_loss": to_scalar(outputs.get("distill_loss")),
        "ref_ce_loss": to_scalar(outputs.get("ref_ce_loss")),
    }


def read_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def _find_first_existing_path(candidates: Sequence[Path | str]) -> Path:
    checked = []
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        checked.append(str(path))
        if path.exists():
            return path
    raise FileNotFoundError("None of the candidate dataset paths exist: " + ", ".join(checked))


def _load_hf_dataset_split(dataset_name: str, split_name: str):
    from datasets import load_dataset

    return load_dataset(dataset_name)[split_name]


def _is_numinamath_cot_name(data_name: str) -> bool:
    normalized = str(data_name).replace("\\", "/").lower().replace("-", "_")
    basename = normalized.rsplit("/", 1)[-1]
    stem = basename[:-5] if basename.endswith(".json") else basename
    return stem in {"numinamath", "numinamath_cot", "numinamath_cot_train"}


def load_training_records(data_name: str, training_args: TrainingArguments):
    explicit_path = Path(data_name).expanduser()
    if not explicit_path.is_absolute():
        repo_relative_path = (PROJECT_ROOT / explicit_path).resolve()
        if repo_relative_path.is_file():
            return read_json(str(repo_relative_path))
    if explicit_path.is_file():
        return read_json(str(explicit_path.resolve()))

    normalized_name = data_name.lower()
    if "strategy" in normalized_name:
        return _load_hf_dataset_split("zen-E/StrategyQA_CoT_GPT4o", "train")
    if "commonsense" in normalized_name:
        return _load_hf_dataset_split("zen-E/CommonsenseQA-GPT4omini", "train")
    if "prontoqa" in normalized_name:
        candidate = _find_first_existing_path(
            [
                PROJECT_ROOT
                / "artifacts"
                / "external_datasets"
                / "processed"
                / "prontoqa"
                / "prontoqa_train.json",
                PROJECT_ROOT / "data" / "prontoqa_train.json",
            ]
        )
        return read_json(str(candidate))
    if _is_numinamath_cot_name(normalized_name):
        candidate = _find_first_existing_path(
            [
                PROJECT_ROOT
                / "artifacts"
                / "external_datasets"
                / "processed"
                / "numinamath_cot"
                / "numinamath_cot_train.json",
            ]
        )
        return read_json(str(candidate))
    if "math" in normalized_name:
        candidate = _find_first_existing_path(
            [
                PROJECT_ROOT
                / "artifacts"
                / "external_datasets"
                / "processed"
                / "math"
                / "math_train.json",
            ]
        )
        return read_json(str(candidate))
    if "icot" in normalized_name:
        candidate = _find_first_existing_path(
            [
                Path(training_args.icot_train_path),
                PROJECT_ROOT
                / "artifacts"
                / "coconut_repro"
                / "upstream_gsm_icot"
                / "processed"
                / "gsm_train.json",
                PROJECT_ROOT / "data" / "gsm_train.json",
            ]
        )
        return read_json(str(candidate))
    raise NotImplementedError(
        f"Unsupported data_name={data_name!r}. Pass a local JSON path or one of "
        "'icot', 'math', 'numinamath_cot', 'prontoqa', 'strategy', 'commonsense'."
    )


def _tokenize_fn(
    strings: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    *,
    add_special_tokens: bool = True,
) -> Dict:
    input_ids = [
        torch.tensor(
            tokenizer.encode(text, add_special_tokens=add_special_tokens),
            dtype=torch.long,
        )
        for text in strings
    ]
    labels = input_ids
    input_ids_lens = labels_lens = [len(sequence) for sequence in input_ids]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


def get_answer_token_position(
    tokens,
    answer_prompts,
    *,
    tokenizer: Optional[transformers.PreTrainedTokenizer] = None,
    sequence_name: str = "unknown",
    debug_record: Optional[dict] = None,
):
    if len(answer_prompts[0]) == 0 or len(tokens) < len(answer_prompts[0]):
        match_indices_tensor = torch.empty(0, dtype=torch.long, device=tokens.device)
    else:
        match_indices_tensor = (
            (tokens.unfold(0, len(answer_prompts[0]), 1) == answer_prompts[0])
            .all(dim=1)
            .nonzero(as_tuple=True)[0]
        )
    if match_indices_tensor.numel() != 1:
        if tokenizer is not None:
            _debug_print_prompt_failure(
                sequence_name=sequence_name,
                tokens=tokens,
                answer_prompts=answer_prompts,
                tokenizer=tokenizer,
                debug_record=debug_record,
            )
        else:
            _debug_print(
                "[answer_position_failure] "
                + _debug_json(
                    {
                        "sequence_name": sequence_name,
                        "token_length": len(tokens),
                        "match_count": int(match_indices_tensor.numel()),
                        "match_indices": [
                            int(index)
                            for index in match_indices_tensor.detach().cpu().tolist()[:20]
                        ],
                    }
                )
            )
        raise RuntimeError(
            f"{sequence_name} sequence has {int(match_indices_tensor.numel())} "
            "matches for 'The answer is:'; diagnostic context printed above."
        )
    match_index = int(match_indices_tensor.item())
    return match_index + len(answer_prompts[0])


def _resolve_effective_sequence_limit(
    tokenizer: transformers.PreTrainedTokenizer,
    training_args: TrainingArguments,
) -> Optional[int]:
    limits = []
    max_token_num = int(getattr(training_args, "max_token_num", 0) or 0)
    if max_token_num > 0:
        limits.append(max_token_num)
    model_max_length = int(getattr(training_args, "model_max_length", 0) or 0)
    if 0 < model_max_length < 10**20:
        limits.append(model_max_length)
    tokenizer_max_length = int(getattr(tokenizer, "model_max_length", 0) or 0)
    if 0 < tokenizer_max_length < 10**20:
        limits.append(tokenizer_max_length)
    if not limits:
        return None
    return min(limits)


def preprocess(
    sources: Sequence[str],
    targets: Sequence[str],
    answers: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    bot_id: int,
    eot_id: int,
    training_args: TrainingArguments,
    debug_records: Optional[Sequence[dict]] = None,
) -> Dict:
    logging.warning("Tokenizing inputs... This may take some time...")
    sources_id = _tokenize_fn(sources, tokenizer, add_special_tokens=True)["input_ids"]
    cot_id = _tokenize_fn(targets, tokenizer, add_special_tokens=False)["input_ids"]
    answers_id = _tokenize_fn(answers, tokenizer, add_special_tokens=False)["input_ids"]
    _debug_print(
        "[preprocess_start] "
        + _debug_json(
            {
                "count": len(sources),
                "remove_eos": bool(training_args.remove_eos),
                "max_token_num": training_args.max_token_num,
                "model_max_length": training_args.model_max_length,
                "tokenizer_model_max_length": getattr(tokenizer, "model_max_length", None),
                "bos_token_id": tokenizer.bos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "pad_token_id": tokenizer.pad_token_id,
                "bot_id": bot_id,
                "eot_id": eot_id,
            }
        )
    )
    _debug_len_summary("source", sources_id)
    _debug_len_summary("cot", cot_id)
    _debug_len_summary("answer_before_eos", answers_id)

    if not training_args.remove_eos:
        sources_id = [
            torch.tensor(sequence.tolist() + [tokenizer.eos_token_id], dtype=torch.long)
            for sequence in sources_id
        ]
        cot_id = [
            torch.tensor(sequence.tolist() + [tokenizer.eos_token_id], dtype=torch.long)
            for sequence in cot_id
        ]
    answers_id = [
        torch.tensor(sequence.tolist() + [tokenizer.eos_token_id], dtype=torch.long)
        for sequence in answers_id
    ]

    if answers_id and len(answers_id[0]) > 0 and answers_id[0][0] == tokenizer.bos_token_id:
        answers_id = [sequence[1:] for sequence in answers_id]

    sequence_limit = _resolve_effective_sequence_limit(tokenizer, training_args)
    _debug_print(
        "[sequence_limit] "
        + _debug_json(
            {
                "sequence_limit": sequence_limit,
                "max_token_num": training_args.max_token_num,
                "model_max_length": training_args.model_max_length,
                "tokenizer_model_max_length": getattr(tokenizer, "model_max_length", None),
            }
        )
    )
    kept_indices = []
    filtered_sources_id = []
    filtered_cot_id = []
    filtered_answers_id = []
    filtered_debug_records = []
    ref_input_ids = []
    dropped_by_sequence_limit = 0
    debug_records_list = list(debug_records) if debug_records is not None else [None] * len(sources_id)
    for index, (source_ids, cot_ids, answer_ids) in enumerate(zip(sources_id, cot_id, answers_id)):
        ref_ids = torch.cat([source_ids, cot_ids, answer_ids]).to(torch.long)
        debug_record = debug_records_list[index] if index < len(debug_records_list) else None
        if debug_record is not None:
            debug_record["source_token_len"] = len(source_ids)
            debug_record["cot_token_len"] = len(cot_ids)
            debug_record["answer_token_len"] = len(answer_ids)
            debug_record["ref_token_len"] = len(ref_ids)
        if sequence_limit is not None and len(ref_ids) > sequence_limit:
            dropped_by_sequence_limit += 1
            if dropped_by_sequence_limit <= _DEBUG_MAX_FORMAT_EXAMPLES:
                _debug_print(
                    "[sequence_limit_drop] "
                    + _debug_json(
                        {
                            "index": index,
                            "task_id": debug_record.get("task_id") if debug_record else None,
                            "ref_token_len": len(ref_ids),
                            "source_token_len": len(source_ids),
                            "cot_token_len": len(cot_ids),
                            "answer_token_len": len(answer_ids),
                            "sequence_limit": sequence_limit,
                        }
                    )
                )
                if debug_record:
                    _debug_print(f"[sequence_limit_drop.question] {_debug_preview(debug_record.get('formatted_question', ''))}")
                    _debug_print(f"[sequence_limit_drop.answer] {_debug_preview(debug_record.get('answer_text', ''))}")
            continue
        kept_indices.append(index)
        filtered_sources_id.append(source_ids)
        filtered_cot_id.append(cot_ids)
        filtered_answers_id.append(answer_ids)
        filtered_debug_records.append(debug_record)
        ref_input_ids.append(ref_ids)
    if dropped_by_sequence_limit:
        logging.warning(
            "Dropped %d examples whose final ref_input_ids exceeded %d tokens.",
            dropped_by_sequence_limit,
            sequence_limit,
        )
    if not ref_input_ids:
        raise ValueError(
            "No examples left after tokenization. "
            f"sequence_limit={sequence_limit}, max_token_num={training_args.max_token_num}, "
            f"model_max_length={training_args.model_max_length}"
        )
    sources_id = filtered_sources_id
    cot_id = filtered_cot_id
    answers_id = filtered_answers_id

    ref_labels = []
    for ref_ids, source_ids in zip(ref_input_ids, sources_id):
        labels = ref_ids.clone()
        labels[: len(source_ids)] = IGNORE_INDEX
        ref_labels.append(labels)

    sources_id = [
        torch.tensor(sequence.tolist() + [bot_id], dtype=torch.long)
        for sequence in sources_id
    ]
    if training_args.remove_eos:
        answers_id = [torch.tensor([eot_id] + sequence.tolist(), dtype=torch.long) for sequence in answers_id]
    else:
        answers_id = [
            torch.tensor([eot_id, tokenizer.eos_token_id] + sequence.tolist(), dtype=torch.long)
            for sequence in answers_id
        ]
    for debug_record, decoder_ids in zip(filtered_debug_records, answers_id):
        if debug_record is not None:
            debug_record["decoder_prefix_len"] = 1 if training_args.remove_eos else 2
            debug_record["decoder_token_len"] = len(decoder_ids)

    answer_prompts = [
        torch.tensor(tokenizer.encode("The answer is:")),
        torch.tensor(tokenizer.encode("The next step result is:")),
    ]
    if answer_prompts[0][0] == tokenizer.bos_token_id:
        answer_prompts[0] = answer_prompts[0][1:]
        answer_prompts[1] = answer_prompts[1][1:]

    _debug_print(
        "[answer_prompts] "
        + _debug_json(
            {
                "answer_prompt_ids": [int(token_id) for token_id in answer_prompts[0].tolist()],
                "next_step_prompt_ids": [int(token_id) for token_id in answer_prompts[1].tolist()],
            }
        )
    )

    ref_answer_position = [
        get_answer_token_position(
            x,
            answer_prompts,
            tokenizer=tokenizer,
            sequence_name="ref",
            debug_record=filtered_debug_records[index] if index < len(filtered_debug_records) else None,
        )
        for index, x in enumerate(ref_input_ids)
    ]
    model_answer_position = [
        get_answer_token_position(
            x,
            answer_prompts,
            tokenizer=tokenizer,
            sequence_name="decoder",
            debug_record=filtered_debug_records[index] if index < len(filtered_debug_records) else None,
        )
        for index, x in enumerate(answers_id)
    ]
    ref_eos_position = [len(x) - 1 for x in ref_input_ids]
    model_eos_position = [len(x) - 1 for x in answers_id]

    return dict(
        encoder_input_ids=sources_id,
        decoder_input_ids=answers_id,
        ref_input_ids=ref_input_ids,
        labels=answers_id,
        kept_indices=kept_indices,
        ref_answer_position=ref_answer_position,
        model_answer_position=model_answer_position,
        ref_eos_position=ref_eos_position,
        model_eos_position=model_eos_position,
        ref_labels=ref_labels,
    )


def _extract_steps(example) -> list[str]:
    steps = example.get("steps", [])
    if isinstance(steps, list):
        return [str(step).strip() for step in steps if str(step).strip()]
    if isinstance(steps, str) and steps.strip():
        return [steps.strip()]
    return []


def _resolve_student_latent_count_from_reasoning_text(
    reasoning_text: str,
    training_args: TrainingArguments,
) -> int:
    if getattr(training_args, "latent_count_mode", "fixed") != "sentence":
        return int(training_args.num_latent)
    normalized_text = normalize_reasoning_text(text=reasoning_text, steps=None)
    if not normalized_text:
        return 0
    canonical = build_canonical_reasoning_segments(
        text=normalized_text,
        latent_count_mode="sentence",
        fixed_latent_count=getattr(training_args, "num_latent", None),
        sentence_latent_cap=getattr(training_args, "sentence_latent_cap", None),
        include_last_step=True,
    )
    return int(canonical.effective_latent_count)


def _derive_reasoning_text(
    example,
    data_name: str,
    training_args: TrainingArguments,
) -> tuple[str, str, int]:
    normalized_name = data_name.lower()
    steps = _extract_steps(example)
    raw_cot = example.get("cot")

    if "prontoqa" in normalized_name:
        selected_steps = steps[:-1] if len(steps) > 1 else steps
        text = "\n".join(selected_steps).strip()
        rendered = text + ("\n" if text else "")
        return (
            rendered,
            text,
            _resolve_student_latent_count_from_reasoning_text(
                rendered,
                training_args,
            ),
        )

    if raw_cot is None or not str(raw_cot).strip():
        if "math" in normalized_name:
            raw_cot = "\n".join(steps)
        else:
            raw_cot = " ".join(steps)

    cot_text = str(raw_cot).strip()
    if _is_numinamath_cot_name(data_name):
        cot_text = strip_numinamath_embedded_answer(
            cot_text,
            str(example.get("answer", "")).strip().replace("####", "").strip(),
        )
    if not cot_text and not steps:
        return "", "", 0
    if "icot" in normalized_name and "full" in normalized_name:
        canonical = build_canonical_reasoning_segments(
            text=cot_text if not steps else None,
            steps=steps if steps else None,
            latent_count_mode=getattr(training_args, "latent_count_mode", "fixed"),
            fixed_latent_count=getattr(training_args, "num_latent", None),
            sentence_latent_cap=getattr(training_args, "sentence_latent_cap", None),
            include_last_step=training_args.include_last_cot,
        )
        joined = "".join(
            segment if segment.endswith("\n") else segment + "\n"
            for segment in canonical.segments
        )
        source_text = normalize_reasoning_text(
            text=cot_text if not steps else None,
            steps=steps if steps else None,
        )
        return joined, source_text, canonical.effective_latent_count
    if "icot" in normalized_name:
        tokens = cot_text.split()
        if not training_args.include_last_cot and tokens:
            tokens = tokens[:-1]
        joined = " ".join(tokens).strip()
        return (
            joined,
            cot_text,
            _resolve_student_latent_count_from_reasoning_text(
                joined,
                training_args,
            ),
        )
    if cot_text:
        rendered = cot_text + ("\n" if not cot_text.endswith("\n") else "")
        return (
            rendered,
            cot_text,
            _resolve_student_latent_count_from_reasoning_text(
                rendered,
                training_args,
            ),
        )
    return "", "", 0


def _format_answer_text(answer_value: str) -> str:
    if answer_value.lower().startswith("the answer is:"):
        return answer_value
    return f"The answer is: {answer_value}"


def _should_filter_non_numeric_gsm_answer(data_name: str) -> bool:
    normalized_name = str(data_name).lower()
    basename = Path(normalized_name).name
    return normalized_name in {"icot", "icot-full"} or basename == "gsm_train.json"


class CustomTrainer(StepDiagnosticsMixin, Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.args.remove_unused_columns = False
        self._last_logged_step = None
        self._init_step_diagnostics()

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        del num_items_in_batch
        step = self.state.global_step
        batch_metadata = self._pop_step_diagnostics_batch_metadata(inputs)
        batch_size = self.args.per_device_train_batch_size
        gradient_accumulation_steps = self.args.gradient_accumulation_steps
        total_steps = ceil(
            len(self.train_dataset)
            / (batch_size * self.args.world_size * gradient_accumulation_steps)
        ) * self.args.num_train_epochs
        inputs["step_ratio"] = step / total_steps
        inputs["step"] = step
        outputs = model(**inputs)
        loss = outputs["loss"]
        self._record_step_diagnostics_microbatch(
            step, batch_metadata, loss, outputs
        )
        last_logged_step = getattr(self, "_last_logged_step", None)
        if step % self.args.logging_steps == 0 and step != last_logged_step:
            logs = _collect_basic_logs(loss, outputs)
            is_world_process_zero = (
                self.is_world_process_zero()
                if hasattr(self, "is_world_process_zero")
                else getattr(self, "is_global_zero", True)
            )
            if is_world_process_zero:
                self.log(logs)
                monitor_model = getattr(model, "module", model)
                runtime_summary = _format_cov_runtime_summary(
                    getattr(monitor_model, "last_geometry_artifacts", {})
                )
                if runtime_summary:
                    print(runtime_summary, flush=True)
            self._last_logged_step = step
        if return_outputs:
            return loss, outputs
        return loss

    def log(self, logs, start_time=None):
        del start_time
        if self.state.global_step is not None:
            for key, value in logs.items():
                super().log({key: value})

    def get_train_dataloader(self):
        if (
            getattr(self.args, "latent_count_mode", "fixed") == "sentence"
            and hasattr(self.train_dataset, "latent_counts")
        ):
            sampler_cls = (
                OriginalStepAlignedDistributedBucketedBatchSampler
                if int(getattr(self.args, "world_size", 1)) > 1
                else DistributedBucketedBatchSampler
            )
            batch_sampler = sampler_cls(
                self.train_dataset.latent_counts,
                batch_size=self.args.per_device_train_batch_size,
                num_replicas=self.args.world_size,
                rank=self.args.process_index,
                shuffle=True,
                seed=self.args.seed,
                drop_last=self.args.dataloader_drop_last,
            )
            dataloader = DataLoader(
                self.train_dataset,
                batch_sampler=batch_sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
            )
            return self.accelerator.prepare(dataloader)
        return super().get_train_dataloader()


class SupervisedDataset(Dataset):
    def __init__(self, data_name, raw_data, tokenizer, bot, eot, training_args):
        global _debug_format_examples_printed
        super().__init__()
        logging.warning("Formatting inputs...")
        try:
            raw_data_len = len(raw_data)
        except TypeError:
            raw_data_len = None
        _debug_print(
            "[dataset_init] "
            + _debug_json(
                {
                    "data_name": data_name,
                    "raw_data_len": raw_data_len,
                    "is_numinamath_cot_name": _is_numinamath_cot_name(data_name),
                    "include_last_cot": training_args.include_last_cot,
                    "latent_count_mode": training_args.latent_count_mode,
                    "num_latent": training_args.num_latent,
                    "sentence_latent_cap": training_args.sentence_latent_cap,
                    "max_token_num": training_args.max_token_num,
                    "model_max_length": training_args.model_max_length,
                    "train_data_fraction": training_args.train_data_fraction,
                    "exp_mode": training_args.exp_mode,
                    "exp_data_num": training_args.exp_data_num,
                    "remove_eos": training_args.remove_eos,
                }
            )
        )

        self.data_name = data_name
        self.training_args = training_args
        train_data_fraction_limit = _resolve_train_data_fraction_limit(raw_data_len, training_args)
        if train_data_fraction_limit is not None:
            _debug_print(
                "[train_data_fraction_limit] "
                + _debug_json(
                    {
                        "raw_data_len": raw_data_len,
                        "train_data_fraction": training_args.train_data_fraction,
                        "raw_limit": train_data_fraction_limit,
                        "note": "Using the first raw_limit examples before formatting/token filtering.",
                    }
                )
            )
        questions, cots, answers = [], [], []
        task_ids, plot_cots, latent_counts = [], [], []
        debug_records = []
        format_stats = {
            "raw_seen": 0,
            "raw_question_marker": 0,
            "raw_cot_marker": 0,
            "raw_answer_marker": 0,
            "formatted_question_marker": 0,
            "formatted_cot_marker": 0,
            "answer_text_marker_not_one": 0,
            "answer_value_changed": 0,
            "cot_changed": 0,
            "question_changed": 0,
            "dropped_empty_cot": 0,
            "dropped_non_numeric_gsm_answer": 0,
            "dropped_pre_token_limit": 0,
        }

        # Legacy CODI/train.py overwrote every loaded dataset with a hard-coded GSM
        # JSON right before formatting. That likely kept old GSM experiments stable
        # against schema drift, but it also erased whichever dataset the caller
        # requested. This new entry point keeps loading and formatting separate so
        # new datasets such as MATH/PrOntoQA are not silently replaced by GSM.
        for num_iter, example in enumerate(raw_data):
            if train_data_fraction_limit is not None and num_iter >= train_data_fraction_limit:
                break
            if training_args.exp_mode and num_iter > training_args.exp_data_num:
                break
            format_stats["raw_seen"] += 1

            try:
                raw_question_value = example["question"]
                raw_answer_value = example["answer"]
            except Exception as exc:
                keys = list(example.keys()) if hasattr(example, "keys") else None
                _debug_print(
                    "[format_missing_required_field] "
                    + _debug_json(
                        {
                            "raw_index": num_iter,
                            "error": f"{type(exc).__name__}: {exc}",
                            "keys": keys,
                        }
                    )
                )
                raise
            raw_cot_value = example.get("cot", "") if hasattr(example, "get") else ""

            raw_marker_counts = {
                "question": _debug_count_answer_markers(raw_question_value),
                "cot": _debug_count_answer_markers(raw_cot_value),
                "answer": _debug_count_answer_markers(raw_answer_value),
            }
            if raw_marker_counts["question"]:
                format_stats["raw_question_marker"] += 1
            if raw_marker_counts["cot"]:
                format_stats["raw_cot_marker"] += 1
            if raw_marker_counts["answer"]:
                format_stats["raw_answer_marker"] += 1

            question = str(raw_question_value).strip()
            question_before_clean = question
            if _is_numinamath_cot_name(data_name):
                question = neutralize_answer_markers(question)
            if question != question_before_clean:
                format_stats["question_changed"] += 1
            if "strategy" in data_name.lower() or "commonsense" in data_name.lower() or "prontoqa" in data_name.lower() or "math" in data_name.lower():
                question = question + "\n"

            cot, plot_cot, student_latent_count = _derive_reasoning_text(
                example,
                data_name,
                training_args,
            )
            if not cot.strip():
                format_stats["dropped_empty_cot"] += 1
                continue
            if str(raw_cot_value).strip() and cot.strip() != str(raw_cot_value).strip():
                format_stats["cot_changed"] += 1

            answer_value = str(raw_answer_value).strip().replace("####", "").strip()
            answer_value_before_clean = answer_value
            if _is_numinamath_cot_name(data_name):
                answer_value = clean_numinamath_answer_value(answer_value)
            if answer_value != answer_value_before_clean:
                format_stats["answer_value_changed"] += 1
            if "icot" in data_name.lower():
                answer_value = answer_value.split(" ")[-1]
                if (
                    _should_filter_non_numeric_gsm_answer(data_name)
                    and (not answer_value or not answer_value[0].isdigit())
                ):
                    format_stats["dropped_non_numeric_gsm_answer"] += 1
                    continue
            answer_text = _format_answer_text(answer_value)
            formatted_marker_counts = {
                "question": _debug_count_answer_markers(question),
                "cot": _debug_count_answer_markers(cot),
                "answer_text": _debug_count_answer_markers(answer_text),
            }
            if formatted_marker_counts["question"]:
                format_stats["formatted_question_marker"] += 1
            if formatted_marker_counts["cot"]:
                format_stats["formatted_cot_marker"] += 1
            if formatted_marker_counts["answer_text"] != 1:
                format_stats["answer_text_marker_not_one"] += 1

            debug_record = {
                "task_id": num_iter,
                "formatted_index": len(cots),
                "raw_marker_counts": raw_marker_counts,
                "formatted_marker_counts": formatted_marker_counts,
                "raw_question": str(raw_question_value),
                "formatted_question": question,
                "raw_cot": str(raw_cot_value),
                "formatted_cot": cot,
                "raw_answer": str(raw_answer_value),
                "clean_answer_value": answer_value,
                "answer_text": answer_text,
                "student_latent_count": int(student_latent_count),
            }

            token_num = len(tokenizer.encode(question + " " + cot + " " + answer_text))
            debug_record["precheck_token_num"] = token_num
            if token_num > training_args.max_token_num:
                format_stats["dropped_pre_token_limit"] += 1
                if format_stats["dropped_pre_token_limit"] <= _DEBUG_MAX_FORMAT_EXAMPLES:
                    _debug_print(
                        "[format_pre_token_limit_drop] "
                        + _debug_json(
                            {
                                "raw_index": num_iter,
                                "formatted_index": len(cots),
                                "precheck_token_num": token_num,
                                "max_token_num": training_args.max_token_num,
                                "marker_counts": formatted_marker_counts,
                            }
                        )
                    )
                    _debug_print(f"[format_pre_token_limit_drop.question] {_debug_preview(question)}")
                    _debug_print(f"[format_pre_token_limit_drop.answer] {_debug_preview(answer_text)}")
                continue

            suspicious_marker_layout = (
                formatted_marker_counts["question"] > 0
                or formatted_marker_counts["cot"] > 0
                or formatted_marker_counts["answer_text"] != 1
            )
            if suspicious_marker_layout and _debug_format_examples_printed < _DEBUG_MAX_FORMAT_EXAMPLES:
                _debug_format_examples_printed += 1
                _debug_print(
                    "[format_marker_suspicious] "
                    + _debug_json(
                        {
                            "raw_index": num_iter,
                            "formatted_index": len(cots),
                            "raw_marker_counts": raw_marker_counts,
                            "formatted_marker_counts": formatted_marker_counts,
                            "precheck_token_num": token_num,
                        }
                    )
                )
                _debug_print(f"[format_marker_suspicious.question] {_debug_preview(question)}")
                _debug_print(f"[format_marker_suspicious.cot] {_debug_preview(cot)}")
                _debug_print(f"[format_marker_suspicious.answer] {_debug_preview(answer_text)}")

            task_ids.append(num_iter)
            questions.append(question)
            cots.append(cot)
            plot_cots.append(plot_cot)
            answers.append(answer_text)
            latent_counts.append(int(student_latent_count))
            debug_records.append(debug_record)

        if training_args.exp_mode:
            task_ids = task_ids[: training_args.exp_data_num]
            questions = questions[: training_args.exp_data_num]
            cots = cots[: training_args.exp_data_num]
            plot_cots = plot_cots[: training_args.exp_data_num]
            answers = answers[: training_args.exp_data_num]
            latent_counts = latent_counts[: training_args.exp_data_num]
            debug_records = debug_records[: training_args.exp_data_num]

        logging.warning("%s data in total...", len(cots))
        _debug_print("[format_summary] " + _debug_json(format_stats))
        self.data_dict = preprocess(
            questions,
            cots,
            answers,
            tokenizer,
            bot,
            eot,
            training_args,
            debug_records=debug_records,
        )
        kept_indices = self.data_dict.pop("kept_indices")
        if len(kept_indices) != len(task_ids):
            task_ids = [task_ids[index] for index in kept_indices]
            questions = [questions[index] for index in kept_indices]
            cots = [cots[index] for index in kept_indices]
            plot_cots = [plot_cots[index] for index in kept_indices]
            answers = [answers[index] for index in kept_indices]
            latent_counts = [latent_counts[index] for index in kept_indices]
            debug_records = [debug_records[index] for index in kept_indices]
        self.data_dict["task_id"] = task_ids
        self.data_dict["student_latent_count"] = latent_counts
        self.keys = list(self.data_dict.keys())
        self.latent_counts = list(latent_counts)
        self.metadata = []
        for dataset_index, (task_id, question, cot, plot_cot, answer, student_latent_count) in enumerate(
            zip(task_ids, questions, cots, plot_cots, answers, latent_counts)
        ):
            self.metadata.append(
                {
                    "task_id": task_id,
                    "dataset_index": dataset_index,
                    "question": question,
                    "cot": cot,
                    "plot_cot": plot_cot if plot_cot else cot,
                    "answer_text": answer,
                    "student_latent_count": int(student_latent_count),
                }
            )

    def __len__(self):
        return len(self.data_dict["encoder_input_ids"])

    def __getitem__(self, i):
        item = {key: self.data_dict[key][i] for key in self.keys}
        if "task_id" not in item:
            item["task_id"] = self.metadata[i]["task_id"] if i < len(self.metadata) else i
        if "student_latent_count" not in item:
            if i < len(self.latent_counts):
                item["student_latent_count"] = int(self.latent_counts[i])
            else:
                item["student_latent_count"] = int(
                    getattr(self.training_args, "num_latent", 0)
                )
        return item


@dataclass
class DataCollatorForSupervisedDataset:
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances):
        encoder_input_ids = [instance["encoder_input_ids"] for instance in instances]
        decoder_input_ids = [instance["decoder_input_ids"] for instance in instances]
        ref_input_ids = [instance["ref_input_ids"] for instance in instances]
        labels = [instance["labels"] for instance in instances]
        ref_answer_position = [instance["ref_answer_position"] for instance in instances]
        model_answer_position = [instance["model_answer_position"] for instance in instances]
        ref_labels = [instance["ref_labels"] for instance in instances]
        student_latent_count = [
            int(instance.get("student_latent_count", 0)) for instance in instances
        ]
        task_id = [int(instance.get("task_id", -1)) for instance in instances]

        reversed_input_ids = [sequence.flip(0) for sequence in encoder_input_ids]
        encoder_input_ids = torch.nn.utils.rnn.pad_sequence(
            reversed_input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        ).flip(1)
        ref_input_ids = torch.nn.utils.rnn.pad_sequence(
            ref_input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        ref_labels = torch.nn.utils.rnn.pad_sequence(
            ref_labels,
            batch_first=True,
            padding_value=IGNORE_INDEX,
        )
        decoder_input_ids = torch.nn.utils.rnn.pad_sequence(
            decoder_input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels,
            batch_first=True,
            padding_value=IGNORE_INDEX,
        )

        return dict(
            encoder_input_ids=encoder_input_ids,
            decoder_input_ids=decoder_input_ids,
            ref_input_ids=ref_input_ids,
            labels=labels,
            task_id=torch.tensor(task_id, dtype=torch.long),
            student_latent_count=torch.tensor(student_latent_count, dtype=torch.long),
            encoder_attention_mask=encoder_input_ids.ne(self.tokenizer.pad_token_id),
            ref_answer_position=torch.tensor(ref_answer_position, dtype=torch.long),
            model_answer_position=torch.tensor(model_answer_position, dtype=torch.long),
            ref_attention_mask=ref_input_ids.ne(self.tokenizer.pad_token_id),
            ref_labels=ref_labels,
        )


def make_supervised_data_module(tokenizer, data_args, training_args, model):
    raw_data = load_training_records(data_args.data_name, training_args)
    try:
        raw_data_len = len(raw_data)
    except TypeError:
        raw_data_len = None
    _debug_print(
        "[raw_data_loaded] "
        + _debug_json(
            {
                "data_name": data_args.data_name,
                "raw_data_type": type(raw_data).__name__,
                "raw_data_len": raw_data_len,
                "train_data_fraction": training_args.train_data_fraction,
            }
        )
    )
    train_dataset = SupervisedDataset(
        data_name=data_args.data_name,
        raw_data=raw_data,
        tokenizer=tokenizer,
        bot=model.bot_id,
        eot=model.eot_id,
        training_args=training_args,
    )
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)


def build_lora_config(model_args):
    model_name = model_args.model_name_or_path.lower()
    if any(name in model_name for name in ["llama", "mistral", "falcon", "qwen"]):
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
    elif "phi" in model_name:
        target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
    elif any(name in model_name for name in ["gpt2", "gsm-cot"]):
        target_modules = ["c_attn", "c_proj", "c_fc"]
    else:
        raise ValueError(f"Unsupported base model for LoRA init: {model_args.model_name_or_path}")
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=0.1,
        target_modules=target_modules,
        init_lora_weights=model_args.lora_init,
    )


def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    _debug_print(
        "[startup] "
        + _debug_json(
            {
                "script": str(Path(__file__).resolve()),
                "cwd": os.getcwd(),
                "data_name": data_args.data_name,
                "model_name_or_path": model_args.model_name_or_path,
                "output_dir": training_args.output_dir,
                "expt_name": training_args.expt_name,
                "max_token_num": training_args.max_token_num,
                "model_max_length": training_args.model_max_length,
                "train_data_fraction": training_args.train_data_fraction,
                "remove_eos": training_args.remove_eos,
                "include_last_cot": training_args.include_last_cot,
                "latent_count_mode": training_args.latent_count_mode,
                "num_latent": training_args.num_latent,
                "sentence_latent_cap": training_args.sentence_latent_cap,
                "world_size": getattr(training_args, "world_size", None),
                "process_index": getattr(training_args, "process_index", None),
                "local_rank": getattr(training_args, "local_rank", None),
            }
        )
    )
    if not (0.0 < training_args.train_data_fraction <= 1.0):
        raise ValueError(
            f"train_data_fraction must be in (0, 1], got {training_args.train_data_fraction}."
        )
    if training_args.latent_count_mode not in {"fixed", "sentence"}:
        raise ValueError(
            f"latent_count_mode must be 'fixed' or 'sentence', got {training_args.latent_count_mode!r}."
        )
    if training_args.sentence_latent_cap is not None and training_args.sentence_latent_cap <= 0:
        raise ValueError("sentence_latent_cap must be a positive integer when provided.")
    validate_partitioned_training_configuration(
        training_args,
        script_name="train_external_test.py",
    )
    lora_config = build_lora_config(model_args) if training_args.use_lora else None
    model = CODI(model_args, training_args, lora_config)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        token=model_args.token,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        tokenizer.pad_token_id = model.pad_token_id
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("[PAD]")
    _debug_print(
        "[tokenizer_loaded] "
        + _debug_json(
            {
                "tokenizer_class": type(tokenizer).__name__,
                "model_max_length": getattr(tokenizer, "model_max_length", None),
                "bos_token_id": tokenizer.bos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "pad_token_id": tokenizer.pad_token_id,
                "padding_side": tokenizer.padding_side,
                "answer_prompt_ids": tokenizer.encode("The answer is:"),
                "answer_prompt_ids_no_special": tokenizer.encode(
                    "The answer is:",
                    add_special_tokens=False,
                ),
            }
        )
    )

    training_args.output_dir = os.path.join(
        training_args.output_dir,
        training_args.expt_name,
        model_args.model_name_or_path.split("/")[-1],
        f"ep_{int(training_args.num_train_epochs)}",
        f"lr_{training_args.learning_rate}",
        f"seed_{training_args.seed}",
    )

    data_module = make_supervised_data_module(
        tokenizer=tokenizer,
        data_args=data_args,
        training_args=training_args,
        model=model,
    )
    disable_task_metadata = os.environ.get("SIMCOT_DISABLE_TASK_METADATA", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if getattr(training_args, "process_index", 0) == 0 and not disable_task_metadata:
        write_task_metadata_jsonl(
            training_args.output_dir,
            data_module["train_dataset"],
        )
    trainer = CustomTrainer(model=model, tokenizer=tokenizer, args=training_args, **data_module)
    if training_args.trajectory_plot_mode not in {"disabled", "train_epoch"}:
        raise ValueError(
            "train_external.py only supports trajectory_plot_mode=disabled or train_epoch. "
            f"Got {training_args.trajectory_plot_mode!r}."
        )
    if training_args.trajectory_plot_mode == "train_epoch":
        if training_args.trajectory_plot_dims not in {2, 3}:
            raise ValueError(f"trajectory_plot_dims must be 2 or 3, got {training_args.trajectory_plot_dims}.")
        if training_args.trajectory_plot_method not in {"pca", "pca_tsne", "umap"}:
            raise ValueError(
                "trajectory_plot_method must be one of {'pca', 'pca_tsne', 'umap'}, "
                f"got {training_args.trajectory_plot_method!r}."
            )

    trajectory_collector = None
    if training_args.trajectory_plot_mode == "train_epoch":
        from src.trajectory_cache import TrajectoryCacheCallback, TrajectoryCacheCollector

        trajectory_collector = TrajectoryCacheCollector(
            model=model,
            tokenizer=tokenizer,
            train_dataset=data_module["train_dataset"],
            data_collator=data_module["data_collator"],
            training_args=training_args,
            data_args=data_args,
        )
        trainer.add_callback(TrajectoryCacheCallback(trajectory_collector))

    trainer.train()
    if trajectory_collector is not None and (
        not hasattr(trainer, "is_world_process_zero") or trainer.is_world_process_zero()
    ):
        from src.trajectory_plotting import render_cached_epochs

        selected_epochs = render_cached_epochs(
            cache_dir=trajectory_collector.cache_dir,
            output_dir=trajectory_collector.plot_dir,
            max_epochs_to_plot=training_args.trajectory_plot_max_epochs,
            method=training_args.trajectory_plot_method,
            dims=training_args.trajectory_plot_dims,
            random_seed=training_args.seed,
        )
        logging.warning(
            "Rendered trajectory plots for epochs %s under %s",
            selected_epochs,
            trajectory_collector.plot_dir,
        )

    trainer.save_state()
    trainer.save_model(output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
