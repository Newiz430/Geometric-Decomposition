#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import hashlib
import itertools
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import transformers
from torch.nn.utils.rnn import pad_sequence

from peft import PeftModel
from safetensors.torch import load_file

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import DataArguments, ModelArguments, TrainingArguments
from src.eval_sentence_data import (
    load_base_eval_records,
    load_sentence_gold_records,
    validate_sentence_gold_alignment,
)
from src.inference_sentence import (
    resolve_sentence_latent_targets,
)
from src.cot_splitting import split_reasoning_steps
from src.eval_answer import (
    ANSWER_MARKER,
    build_gold_answer_for_evaluation,
    compute_dataset_answer_accuracy,
    extract_answer_payload,
    format_answer_text_for_display,
    prepare_answer_text_for_evaluation,
)
from src.trajectory_eval import (
    build_local_teacher_examples,
    build_trajectory_eval_records,
    collect_teacher_batch,
    render_trajectory_eval_records,
    select_trajectory_eval_indices,
    trajectory_eval_storage_dtype,
)
from reasoning_geometry import SegmentPooler, build_canonical_reasoning_segments
from reasoning_geometry.external_eval import (
    SpecialAnswerEvaluator,
    extract_math_answer_candidate,
    extract_prontoqa_answer_candidate,
)

do_print = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_EVAL_PROMPT_SUFFIX = (
    "\nLet's think step by step.\n"
    "Then write the final answer in the exact form: The answer is: <final answer>\n"
)
BASE_EVAL_NOCOT_PROMPT_SUFFIX = (
    "\nWrite only the final answer in the exact form: The answer is: <final answer>\n"
    "Do not show reasoning.\n"
)
print(device)


def _normalize_base_eval_mode(base_eval_mode: str) -> str:
    mode = str(base_eval_mode).strip().lower()
    if mode not in {"cot", "nocot"}:
        raise ValueError(f"base_eval_mode must be 'cot' or 'nocot', got {base_eval_mode!r}.")
    return mode


def _format_seconds(value: Optional[float]) -> str:
    if value is None:
        return "nan"
    return f"{float(value):.2f}"


def _sync_cuda_if_needed() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _start_inference_timer() -> float:
    _sync_cuda_if_needed()
    return time.perf_counter()


def _stop_inference_timer(start_time: float) -> float:
    _sync_cuda_if_needed()
    return float(time.perf_counter() - start_time)


def _normalize_base_chat_template_mode(base_use_chat_template: str) -> str:
    mode = str(base_use_chat_template).strip().lower()
    if mode not in {"auto", "true", "false"}:
        raise ValueError(
            "base_use_chat_template must be 'auto', 'true', or 'false', "
            f"got {base_use_chat_template!r}."
        )
    return mode


def _is_qwen_model(model_name_or_path: Optional[str]) -> bool:
    return "qwen" in str(model_name_or_path or "").lower()


def _tokenizer_has_chat_template(tokenizer) -> bool:
    return callable(getattr(tokenizer, "apply_chat_template", None)) and bool(
        getattr(tokenizer, "chat_template", None)
    )


def _should_use_base_chat_template(
    *,
    tokenizer,
    model_name_or_path: Optional[str],
    base_use_chat_template: str,
) -> bool:
    mode = _normalize_base_chat_template_mode(base_use_chat_template)
    if mode == "false":
        return False
    if not _tokenizer_has_chat_template(tokenizer):
        return False
    if mode == "true":
        return True
    return _is_qwen_model(model_name_or_path)

ARTIFACTS_DIR = Path(os.environ.get("SIMCOT_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
DATA_DIR = Path(os.environ.get("SIMCOT_DATA_DIR", ARTIFACTS_DIR / "data"))
DATASET_FILES = {
    "gsm8k": "gsm8k_test.json",
    "gsm-hard": "gsm_hard_test.json",
    "multi-arith": "multi_arith_test.json",
    "svamp": "svamp_test.json",
    "olympiadbench": "olympiadbench_math_physics_comp_test.json",
    "olympiadbench-math-physics": "olympiadbench_math_physics_comp_test.json",
    "olympiadbench-math-physics-comp": "olympiadbench_math_physics_comp_test.json",
    "olympiadbench_math_physics": "olympiadbench_math_physics_comp_test.json",
    "olympiadbench_math_physics_comp": "olympiadbench_math_physics_comp_test.json",
    "aime": "aime_2024_test.json",
    "aime-2024": "aime_2024_test.json",
    "aime_2024": "aime_2024_test.json",
    "amc23": "amc23_test.json",
    "amc23-test": "amc23_test.json",
    "amc23_test": "amc23_test.json",
    "amc-2023": "amc23_test.json",
    "amc_2023": "amc23_test.json",
    "mathqa": "mathqa_test.json",
    "math_qa": "mathqa_test.json",
    "mathqa-test": "mathqa_test.json",
    "mathqa_test": "mathqa_test.json",
    "math-qa": "mathqa_test.json",
    "aqua": "aqua_rat_test.json",
    "aqua-rat": "aqua_rat_test.json",
    "aqua_rat": "aqua_rat_test.json",
    "aquarat": "aqua_rat_test.json",
    "aqua-rat-raw": "aqua_rat_test.json",
    "numinamath": str(
        PROJECT_ROOT
        / "artifacts"
        / "external_datasets"
        / "processed"
        / "numinamath_cot"
        / "numinamath_cot_test.json"
    ),
    "numinamath-cot": str(
        PROJECT_ROOT
        / "artifacts"
        / "external_datasets"
        / "processed"
        / "numinamath_cot"
        / "numinamath_cot_test.json"
    ),
    "numinamath_cot": str(
        PROJECT_ROOT
        / "artifacts"
        / "external_datasets"
        / "processed"
        / "numinamath_cot"
        / "numinamath_cot_test.json"
    ),
}


@dataclass
class TestModelArguments(ModelArguments):
    teacher_model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Legacy compatibility field. Sentence-mode evaluation now requires gold rationale and does not generate teacher CoT online."
        },
    )
    teacher_ckpt_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Legacy compatibility field paired with teacher_model_name_or_path; unused when sentence-mode evaluation requires gold rationale."},
    )


@dataclass
class TestTrainingArguments(TrainingArguments):
    latent_count_mode: str = field(
        default="fixed",
        metadata={"help": "Evaluation-time latent count mode: fixed or sentence."},
    )
    inf_num_iterations: int = field(
        default=1,
        metadata={"help": "Number of repeated base-model evaluation passes."},
    )
    sentence_latent_cap: Optional[int] = field(
        default=None,
        metadata={"help": "Optional cap applied to sentence-derived latent counts for plotting."},
    )
    base_eval_mode: str = field(
        default="cot",
        metadata={"help": "Base-model prompt mode for test_base.py: cot or nocot."},
    )
    base_use_chat_template: str = field(
        default="auto",
        metadata={
            "help": "Prompt rendering for base evaluation: auto, true, or false. "
            "auto uses chat templates only for Qwen-style models."
        },
    )
    base_qwen_enable_thinking: bool = field(
        default=False,
        metadata={
            "help": "Qwen chat-template thinking switch for base evaluation. "
            "Defaults to False so final-answer extraction is not polluted by Qwen thinking text."
        },
    )


class BaseEvalModel:
    def __init__(self, codi, *, model_name: str, pad_token_id: int, eos_token_id: Optional[int]) -> None:
        self.codi = codi
        self.model_name = model_name
        token_fallback = eos_token_id if eos_token_id is not None else pad_token_id
        if token_fallback is None:
            raise ValueError("Base evaluation requires either eos_token_id or pad_token_id.")
        self.bot_id = int(token_fallback)
        self.eot_id = int(token_fallback)
        self.decoder = None
        self.decoder_restore_missing_keys: list[str] = []
        self.geometry_pooler = None

    def eval(self):
        self.codi.eval()
        return self


class TeacherCotGenerator:
    def __init__(self, model_args: TestModelArguments, training_args: TestTrainingArguments):
        self.model_args = model_args
        self.training_args = training_args
        self.model = None
        self.tokenizer = None

    def _ensure_loaded(self):
        if self.model is not None and self.tokenizer is not None:
            return
        if not self.model_args.teacher_model_name_or_path:
            raise ValueError(
                "sentence-mode trajectory plotting requires teacher_model_name_or_path when the evaluation data has no gold rationale."
            )

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.model_args.teacher_model_name_or_path,
            token=self.model_args.token,
            model_max_length=self.training_args.model_max_length,
            padding_side="left",
            use_fast=False,
        )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            else:
                self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})

        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            self.model_args.teacher_model_name_or_path,
            token=self.model_args.token,
        )

        if self.model_args.teacher_ckpt_dir:
            adapter_config = os.path.join(self.model_args.teacher_ckpt_dir, "adapter_config.json")
            safetensors_path = os.path.join(self.model_args.teacher_ckpt_dir, "model.safetensors")
            safetensors_index_path = os.path.join(self.model_args.teacher_ckpt_dir, "model.safetensors.index.json")
            pytorch_path = os.path.join(self.model_args.teacher_ckpt_dir, "pytorch_model.bin")
            pytorch_index_path = os.path.join(self.model_args.teacher_ckpt_dir, "pytorch_model.bin.index.json")
            if os.path.exists(adapter_config):
                self.model = PeftModel.from_pretrained(self.model, self.model_args.teacher_ckpt_dir)
            elif os.path.exists(safetensors_path):
                state_dict = load_file(safetensors_path)
                self.model.load_state_dict(state_dict, strict=False)
            elif os.path.exists(safetensors_index_path) or os.path.exists(pytorch_index_path):
                from transformers.modeling_utils import load_sharded_checkpoint

                load_sharded_checkpoint(
                    self.model,
                    self.model_args.teacher_ckpt_dir,
                    strict=False,
                    prefer_safe=True,
                )
            elif os.path.exists(pytorch_path):
                state_dict = torch.load(pytorch_path, map_location="cpu")
                self.model.load_state_dict(state_dict, strict=False)

        self.model = self.model.to(device)
        self.model.to(torch.bfloat16)
        self.model.eval()

    def generate(self, questions: Sequence[str]) -> List[str]:
        self._ensure_loaded()
        prompts = [f"{question.strip()}\nLet's think step by step.\n" for question in questions]
        batch = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.training_args.model_max_length,
        ).to(device)
        with torch.no_grad():
            generated = self.model.generate(
                **batch,
                max_new_tokens=self.training_args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        outputs = []
        input_lengths = batch["attention_mask"].sum(dim=1).tolist()
        for row_idx, input_length in enumerate(input_lengths):
            text = self.tokenizer.decode(generated[row_idx, input_length:], skip_special_tokens=True).strip()
            if "The answer is:" in text:
                text = text.split("The answer is:")[0].strip()
            outputs.append(text)
        return outputs

def save_jsonl_line(filepath, data):
    if not isinstance(data, dict):
        raise ValueError("data must be a dict")

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        json_line = json.dumps(data, ensure_ascii=False)
        f.write(json_line + "\n")

def read_json(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            return data
    except Exception as e:
        print(f"Error reading JSON file: {e}")
        return None

def write_json(data, file_path):
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as file:
            json.dump(data, file, ensure_ascii=False, indent=4)
    except Exception as e:
        print(f"Error writing JSON file: {e}")

def resolve_path(path_str):
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def resolve_dataset_path(data_name):
    explicit_path = resolve_path(data_name)
    if explicit_path.exists():
        return explicit_path
    try:
        filename = DATASET_FILES[data_name]
    except KeyError as exc:
        raise NotImplementedError(
            f"Unsupported data_name '{data_name}'. Supported local values: {sorted(DATASET_FILES)}"
        ) from exc

    dataset_path = DATA_DIR / filename
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {dataset_path}. "
            "Prepare the evaluation JSON locally and copy it into artifacts/data before running."
        )
    return dataset_path


def _sentence_count_cache_path(
    data_name: str,
    model_args: TestModelArguments,
    training_args: TestTrainingArguments,
) -> Path:
    cache_root = ARTIFACTS_DIR / "eval_sentence_cache"
    fingerprint = hashlib.sha1(
        json.dumps(
            {
                "data_name": data_name,
                "teacher_model_name_or_path": model_args.teacher_model_name_or_path,
                "teacher_ckpt_dir": model_args.teacher_ckpt_dir,
                "sentence_latent_cap": training_args.sentence_latent_cap,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    return cache_root / f"{data_name}_{fingerprint}.json"


def _load_sentence_count_cache(cache_path: Path, expected_count: int) -> Optional[Dict[int, int]]:
    if not cache_path.exists():
        return None
    payload = read_json(str(cache_path))
    if not isinstance(payload, dict):
        return None
    counts = payload.get("counts")
    if not isinstance(counts, list) or len(counts) != expected_count:
        return None
    try:
        return {idx: max(1, int(count)) for idx, count in enumerate(counts)}
    except (TypeError, ValueError):
        return None


def _save_sentence_count_cache(cache_path: Path, counts_by_index: Dict[int, int]) -> None:
    ordered = [max(1, int(counts_by_index[idx])) for idx in range(len(counts_by_index))]
    write_json({"counts": ordered}, str(cache_path))


def _extract_gold_rationale(example: Dict[str, Any]) -> Optional[str]:
    for key in ("cot", "plot_cot", "rationale", "reasoning", "solution", "explanation"):
        value = example.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    steps = example.get("steps")
    if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
        parts = [str(step).strip() for step in steps if str(step).strip()]
        if parts:
            return "\n".join(parts)
    return None


def _normalize_reasoning_steps(raw_cot: str, sentence_latent_cap: Optional[int]) -> List[str]:
    steps = [segment.strip() for segment in split_reasoning_steps(str(raw_cot).strip()) if segment.strip()]
    if not steps and str(raw_cot).strip():
        steps = [str(raw_cot).strip()]
    if sentence_latent_cap is not None:
        steps = steps[: sentence_latent_cap]
    return steps


def _derive_sentence_count(raw_cot: str, sentence_latent_cap: Optional[int]) -> int:
    steps = _normalize_reasoning_steps(raw_cot, sentence_latent_cap)
    if not steps:
        raise ValueError("Unable to derive sentence-aware latent count from rationale text.")
    return len(steps)


def _prepare_sentence_latent_counts(
    test_set,
    question: Sequence[str],
    data_name: str,
    data_args: DataArguments,
    model_args: TestModelArguments,
    training_args: TestTrainingArguments,
    teacher_generator: Optional[TeacherCotGenerator],
    reasoning_text_cache: Dict[int, str],
) -> Dict[int, int]:
    cache_path = _sentence_count_cache_path(data_name, model_args, training_args)
    cached = _load_sentence_count_cache(cache_path, expected_count=len(question))
    if cached is not None:
        logging.warning(f"Loaded cached sentence latent counts from {cache_path}")
        return cached

    counts_by_index: Dict[int, int] = {}
    missing_indices: List[int] = []
    missing_questions: List[str] = []

    for global_idx, example in enumerate(test_set):
        raw_cot = _extract_gold_rationale(example)
        if raw_cot is None:
            missing_indices.append(global_idx)
            missing_questions.append(question[global_idx])
            continue
        reasoning_text_cache[global_idx] = raw_cot
        counts_by_index[global_idx] = _derive_sentence_count(raw_cot, training_args.sentence_latent_cap)

    if missing_indices:
        # Legacy teacher-generated sentence counts are intentionally disabled.
        # Training uses dataset-provided reference CoT via teacher forcing, so
        # evaluation must derive latent lengths from dataset-provided gold CoT.
        #
        # if teacher_generator is None:
        #     raise ValueError(
        #         "sentence-aware accuracy requires gold rationale in the evaluation data or "
        #         "teacher_model_name_or_path / teacher_ckpt_dir to generate teacher CoT."
        #     )
        # teacher_batch_size = max(1, min(int(data_args.batch_size), 32))
        # generated_count = 0
        # for start in range(0, len(missing_questions), teacher_batch_size):
        #     stop = start + teacher_batch_size
        #     generated_cots = teacher_generator.generate(missing_questions[start:stop])
        #     for offset, raw_cot in enumerate(generated_cots):
        #         global_idx = missing_indices[start + offset]
        #         reasoning_text_cache[global_idx] = raw_cot
        #         counts_by_index[global_idx] = _derive_sentence_count(raw_cot, training_args.sentence_latent_cap)
        #         generated_count += 1
        # logging.warning(
        #     f"Derived sentence latent counts from teacher CoT for {generated_count} evaluation examples."
        # )
        raise ValueError(
            "sentence-aware accuracy now requires dataset-provided gold rationale. "
            "Teacher-generated rationale fallback is disabled because it does not match the training-time supervision source."
        )

    _save_sentence_count_cache(cache_path, counts_by_index)
    logging.warning(f"Saved sentence latent counts to {cache_path}")
    return counts_by_index


def _collect_sentence_plot_student_states(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    training_args: TestTrainingArguments,
    sentence_counts: Sequence[int],
) -> List[torch.Tensor]:
    del sentence_counts
    cached_batch = getattr(model, "_cached_generation_batch", None)
    if cached_batch is None:
        raise ValueError("Student plotting states require a cached base-model generation batch.")
    prompt_rows = _extract_prompt_rows(input_ids=input_ids, attention_mask=attention_mask)
    student_batch = collect_base_student_batch(
        model=model,
        tokenizer=cached_batch["tokenizer"],
        prompt_rows=prompt_rows,
        prediction_texts=cached_batch["prediction_texts"],
        training_args=training_args,
        decode_step_texts=False,
    )
    return list(student_batch["student_states"])


def _build_plot_examples_for_indices(
    test_set,
    question: Sequence[str],
    answer_name: str,
    selected_indices: Sequence[int],
    data_name: str,
    training_args: TestTrainingArguments,
    teacher_generator: Optional[TeacherCotGenerator],
    plot_example_cache: Dict[int, Dict[str, Any]],
    sentence_count_cache: Dict[int, int],
    reasoning_text_cache: Dict[int, str],
) -> List[Dict[str, Any]]:
    missing_indices = []
    generated_questions = []
    raw_examples = []

    for global_idx in selected_indices:
        if global_idx in plot_example_cache:
            continue
        raw_cot = reasoning_text_cache.get(global_idx)
        if raw_cot is None:
            raw_cot = _extract_gold_rationale(test_set[global_idx])
        if raw_cot is None:
            missing_indices.append(global_idx)
            generated_questions.append(question[global_idx])
        else:
            raw_examples.append((global_idx, raw_cot))

    if missing_indices:
        # Legacy teacher-generated plotting CoT is intentionally disabled.
        # Training-time supervision uses dataset-provided reference CoT, so
        # plotting in sentence mode should inspect the same gold reasoning source.
        #
        # if teacher_generator is None:
        #     raise ValueError(
        #         "trajectory plotting with latent_count_mode=sentence requires gold rationale in the evaluation data "
        #         "or teacher_model_name_or_path / teacher_ckpt_dir to generate teacher CoT."
        #     )
        # generated_cots = teacher_generator.generate(generated_questions)
        # for global_idx, generated_cot in zip(missing_indices, generated_cots):
        #     reasoning_text_cache[global_idx] = generated_cot
        #     raw_examples.append((global_idx, generated_cot))
        raise ValueError(
            "trajectory plotting in sentence mode now requires dataset-provided gold rationale. "
            "Teacher-generated rationale fallback is disabled because it does not match the training-time supervision source."
        )

    raw_examples = sorted(raw_examples, key=lambda item: int(item[0]))
    if raw_examples:
        prepared_raw_examples = []
        prepared_indices = []
        prepared_counts = []
        for global_idx, raw_cot in raw_examples:
            steps = _normalize_reasoning_steps(raw_cot, training_args.sentence_latent_cap)
            if not steps:
                raise ValueError(f"Unable to derive any reasoning steps for plotted example {global_idx}.")
            prepared_indices.append(int(global_idx))
            prepared_counts.append(len(steps))
            prepared_raw_examples.append(
                {
                    "question": question[global_idx],
                    "answer": test_set[global_idx][answer_name],
                    "cot": raw_cot,
                    "steps": steps,
                }
            )

        normalized_examples = build_local_teacher_examples(prepared_raw_examples, data_name=data_name)
        for local_idx, global_idx in enumerate(prepared_indices):
            normalized_examples[local_idx]["task_id"] = int(global_idx)
            normalized_examples[local_idx]["dataset_index"] = int(global_idx)
            plot_example_cache[global_idx] = normalized_examples[local_idx]
            sentence_count_cache[global_idx] = prepared_counts[local_idx]

    return [plot_example_cache[int(global_idx)] for global_idx in selected_indices]


def _resolve_base_model_dtype(training_args: TestTrainingArguments):
    if device.type != "cuda":
        return None
    if getattr(training_args, "bf16", False):
        return torch.bfloat16
    if getattr(training_args, "fp16", False):
        return torch.float16
    return None


def load_base_model_and_tokenizer(
    model_args: TestModelArguments,
    training_args: TestTrainingArguments,
):
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        token=model_args.token,
        model_max_length=training_args.model_max_length,
        padding_side="left",
        use_fast=False,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    model_kwargs: Dict[str, Any] = {}
    model_dtype = _resolve_base_model_dtype(training_args)
    if model_dtype is not None:
        model_kwargs["torch_dtype"] = model_dtype

    backbone = transformers.AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        token=model_args.token,
        **model_kwargs,
    )
    if len(tokenizer) > backbone.get_input_embeddings().num_embeddings:
        backbone.resize_token_embeddings(len(tokenizer))
    backbone.config.pad_token_id = tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        backbone.config.eos_token_id = tokenizer.eos_token_id
    if getattr(backbone, "generation_config", None) is not None:
        backbone.generation_config.pad_token_id = tokenizer.pad_token_id
        if tokenizer.eos_token_id is not None:
            backbone.generation_config.eos_token_id = tokenizer.eos_token_id
    backbone = backbone.to(device)
    backbone.eval()
    return (
        BaseEvalModel(
            backbone,
            model_name=model_args.model_name_or_path,
            pad_token_id=int(tokenizer.pad_token_id),
            eos_token_id=tokenizer.eos_token_id,
        ),
        tokenizer,
    )


def prepare_base_question_batches(
    *,
    questions: Sequence[str],
    tokenizer,
    batch_size: int,
    base_eval_mode: str = "cot",
    model_name_or_path: Optional[str] = None,
    base_use_chat_template: str = "auto",
    base_qwen_enable_thinking: bool = False,
) -> list[tuple[Dict[str, torch.Tensor], list[int]]]:
    rendered_prompts = [
        _render_base_eval_prompt(
            question,
            tokenizer=tokenizer,
            model_name_or_path=model_name_or_path,
            base_eval_mode=base_eval_mode,
            base_use_chat_template=base_use_chat_template,
            base_qwen_enable_thinking=base_qwen_enable_thinking,
        )
        for question in questions
    ]
    prompts = [prompt for prompt, _ in rendered_prompts]
    prompts_use_chat_template = any(use_chat_template for _, use_chat_template in rendered_prompts)
    eval_step = math.ceil(len(questions) / batch_size)
    question_data = []
    for i in range(eval_step):
        start = i * batch_size
        end = min((i + 1) * batch_size, len(questions))
        tokenizer_kwargs = {
            "return_tensors": "pt",
            "padding": "longest",
        }
        if prompts_use_chat_template:
            tokenizer_kwargs["add_special_tokens"] = False
        batch = tokenizer(prompts[start:end], **tokenizer_kwargs)
        batch["input_len"] = int(batch["input_ids"].size(1))
        question_data.append((batch, list(range(start, end))))
    return question_data


def _build_base_eval_prompt(question: str, *, base_eval_mode: str = "cot") -> str:
    mode = _normalize_base_eval_mode(base_eval_mode)
    if mode == "cot":
        suffix = BASE_EVAL_PROMPT_SUFFIX
    else:
        suffix = BASE_EVAL_NOCOT_PROMPT_SUFFIX
    return f"{str(question).strip()}{suffix}"


def _render_base_eval_prompt(
    question: str,
    *,
    tokenizer=None,
    model_name_or_path: Optional[str] = None,
    base_eval_mode: str = "cot",
    base_use_chat_template: str = "auto",
    base_qwen_enable_thinking: bool = False,
) -> tuple[str, bool]:
    prompt = _build_base_eval_prompt(question, base_eval_mode=base_eval_mode)
    use_chat_template = (
        tokenizer is not None
        and _should_use_base_chat_template(
            tokenizer=tokenizer,
            model_name_or_path=model_name_or_path,
            base_use_chat_template=base_use_chat_template,
        )
    )
    if not use_chat_template:
        return prompt, False

    template_kwargs: Dict[str, Any] = {}
    if _is_qwen_model(model_name_or_path):
        template_kwargs["enable_thinking"] = bool(base_qwen_enable_thinking)
    return (
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        ),
        True,
    )


def _extract_prompt_rows(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> List[torch.Tensor]:
    prompt_rows: List[torch.Tensor] = []
    for row_idx in range(input_ids.size(0)):
        prompt_rows.append(input_ids[row_idx][attention_mask[row_idx].bool()].to(torch.long))
    return prompt_rows


def _resolve_base_generation_kwargs(
    *,
    tokenizer,
    training_args: TestTrainingArguments,
    gen_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    resolved = {
        "max_new_tokens": int(gen_kwargs.get("max_new_tokens", 256)),
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if tokenizer.eos_token_id is not None:
        resolved["eos_token_id"] = tokenizer.eos_token_id
    if training_args.greedy:
        resolved["do_sample"] = False
    else:
        resolved["do_sample"] = bool(gen_kwargs.get("do_sample", True))
        resolved["temperature"] = float(gen_kwargs.get("temperature", 0.1))
        resolved["top_k"] = int(gen_kwargs.get("top_k", 40))
        resolved["top_p"] = float(gen_kwargs.get("top_p", 0.95))
    return resolved


def generate_base_batch(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    training_args: TestTrainingArguments,
    gen_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    resolved_kwargs = _resolve_base_generation_kwargs(
        tokenizer=tokenizer,
        training_args=training_args,
        gen_kwargs=gen_kwargs,
    )
    prompt_width = int(input_ids.size(1))
    with torch.inference_mode():
        sequences = model.codi.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **resolved_kwargs,
        )

    generated_only = sequences[:, prompt_width:]
    prediction_texts: List[str] = []
    raw_generated_texts: List[str] = []
    generated_token_ids: List[List[int]] = []
    generated_lengths: List[int] = []
    for row_idx in range(generated_only.size(0)):
        tokens = [int(token_id) for token_id in generated_only[row_idx].tolist()]
        if tokenizer.eos_token_id is not None and tokenizer.eos_token_id in tokens:
            tokens = tokens[: tokens.index(tokenizer.eos_token_id)]
        generated_token_ids.append(tokens)
        generated_lengths.append(len(tokens))
        prediction_texts.append(tokenizer.decode(tokens, skip_special_tokens=True))
        raw_generated_texts.append(
            tokenizer.decode(
                tokens,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        )
    return {
        "prediction_texts": prediction_texts,
        "raw_generated_texts": raw_generated_texts,
        "generated_token_ids": generated_token_ids,
        "generated_lengths": generated_lengths,
    }


def _find_last_token_subsequence(
    token_ids: Sequence[int],
    marker_token_ids: Sequence[int],
) -> Optional[int]:
    if not marker_token_ids or len(marker_token_ids) > len(token_ids):
        return None

    last_start = None
    marker_length = len(marker_token_ids)
    for start in range(len(token_ids) - marker_length + 1):
        if list(token_ids[start : start + marker_length]) == list(marker_token_ids):
            last_start = start
    return last_start


def split_generated_token_counts(
    tokenizer,
    generated_token_ids: Sequence[int],
    *,
    base_eval_mode: str,
) -> tuple[int, int]:
    """Split generated text tokens at the final answer marker."""
    token_ids = [int(token_id) for token_id in generated_token_ids]
    total_count = len(token_ids)
    if base_eval_mode == "nocot":
        return 0, total_count

    # Leading whitespace may be merged into the first marker token.
    marker_starts = []
    for marker_text in (
        ANSWER_MARKER,
        f" {ANSWER_MARKER}",
        f"\n{ANSWER_MARKER}",
        f"\n\n{ANSWER_MARKER}",
        f"\t{ANSWER_MARKER}",
    ):
        marker_token_ids = tokenizer.encode(marker_text, add_special_tokens=False)
        marker_start = _find_last_token_subsequence(token_ids, marker_token_ids)
        if marker_start is not None:
            marker_starts.append(marker_start)
    if not marker_starts:
        return total_count, 0

    reasoning_count = max(marker_starts)
    return reasoning_count, total_count - reasoning_count


def _extract_reasoning_prefix(prediction_text: str) -> str:
    text = str(prediction_text).strip()
    if ANSWER_MARKER in text:
        text = text.split(ANSWER_MARKER, 1)[0].strip()
    return text


def _prepare_special_eval_input(
    evaluator: Optional[SpecialAnswerEvaluator],
    prediction_text: str,
) -> str:
    raw_text = str(prediction_text)
    if evaluator is None:
        return raw_text

    if evaluator.dataset_family == "math":
        normalized_text = prepare_answer_text_for_evaluation(raw_text, data_name="math")
        candidate = extract_math_answer_candidate(normalized_text)
        data_name = "math"
    else:
        normalized_text = prepare_answer_text_for_evaluation(raw_text)
        candidate = extract_prontoqa_answer_candidate(normalized_text)
        data_name = None

    if not candidate:
        return raw_text
    return format_answer_text_for_display(candidate, data_name=data_name)


def _format_evaluation_method_summary(
    *,
    special_evaluator: Optional[SpecialAnswerEvaluator],
    special_summary: Optional[Dict[str, Any]],
) -> str:
    if special_evaluator is None or special_summary is None:
        return "exact_match"

    total = int(special_summary.get("total", 0))
    exact_match_count = int(special_summary.get("exact_match_count", 0))
    parts = [
        f"{special_evaluator.dataset_family}/final_accuracy",
        f"exact_match={exact_match_count}/{total}",
    ]

    if special_evaluator.dataset_family == "math":
        parts.append(
            "rule_judge("
            f"available={special_evaluator.rule_judge_available}, "
            f"used={int(special_summary.get('rule_judge_used_count', 0))}, "
            f"yes={int(special_summary.get('rule_judge_yes_count', 0))}, "
            f"errors={int(special_summary.get('rule_judge_error_count', 0))}"
            ")"
        )

    parts.append(
        "llm_judge("
        f"available={special_evaluator.llm_judge_available}, "
        f"used={int(special_summary.get('llm_judge_used_count', 0))}, "
        f"yes={int(special_summary.get('llm_judge_yes_count', 0))}, "
        f"errors={int(special_summary.get('llm_judge_error_count', 0))}"
        ")"
    )
    return " | ".join(parts)


def build_base_student_chain_spec(
    *,
    reasoning_text: str,
    tokenizer,
    training_args: TestTrainingArguments,
) -> Dict[str, Any]:
    cleaned_text = str(reasoning_text).strip()
    include_last_step = bool(getattr(training_args, "include_last_cot", False))
    latent_count_mode = str(getattr(training_args, "latent_count_mode", "fixed")).lower()
    if latent_count_mode not in {"fixed", "sentence"}:
        raise ValueError(f"Unsupported latent_count_mode: {latent_count_mode}")

    if not cleaned_text:
        return {
            "point_mode": "step",
            "point_texts": [],
            "segment_token_ids": [],
            "flat_token_ids": [],
            "display_text": "",
        }

    if bool(getattr(training_args, "cov_aux_enable", False)) and latent_count_mode == "fixed":
        token_ids = tokenizer.encode(cleaned_text, add_special_tokens=False)
        if not include_last_step and token_ids:
            token_ids = token_ids[:-1]
        point_texts = [
            tokenizer.decode(
                [int(token_id)],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            for token_id in token_ids
        ]
        return {
            "point_mode": "token",
            "point_texts": point_texts,
            "segment_token_ids": [[int(token_id)] for token_id in token_ids],
            "flat_token_ids": [int(token_id) for token_id in token_ids],
            "display_text": tokenizer.decode(
                token_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            ).strip(),
        }

    fixed_latent_count = None
    if latent_count_mode == "fixed":
        fixed_latent_count = int(getattr(training_args, "inf_latent_iterations", 0))
    canonical = build_canonical_reasoning_segments(
        text=cleaned_text,
        latent_count_mode=latent_count_mode,
        fixed_latent_count=fixed_latent_count,
        sentence_latent_cap=getattr(training_args, "sentence_latent_cap", None),
        include_last_step=include_last_step,
    )
    segment_token_ids = [
        tokenizer.encode(segment, add_special_tokens=False)
        for segment in canonical.segments
    ]
    effective_count = min(int(canonical.effective_latent_count), len(segment_token_ids))
    point_texts = list(canonical.segments[:effective_count])
    segment_token_ids = segment_token_ids[:effective_count]
    flat_token_ids = [
        int(token_id)
        for token_id in itertools.chain.from_iterable(segment_token_ids)
    ]
    wrapped = [f"<<{str(segment).strip()}>>" for segment in point_texts if str(segment).strip()]
    return {
        "point_mode": "step",
        "point_texts": point_texts,
        "segment_token_ids": [list(segment) for segment in segment_token_ids],
        "flat_token_ids": flat_token_ids,
        "display_text": " ".join(wrapped),
    }


def _resolve_base_plot_pooler(model, training_args, hidden_size: int) -> SegmentPooler:
    existing = getattr(model, "geometry_pooler", None)
    if existing is not None:
        return existing
    mode = str(getattr(training_args, "geometry_pooling", "mean")).lower()
    if mode == "mean_last_proj":
        mode = "mean"
    pooler = SegmentPooler(hidden_size=hidden_size, mode=mode)
    return pooler.to(device=next(model.codi.parameters()).device, dtype=next(model.codi.parameters()).dtype)


def collect_base_student_batch(
    *,
    model,
    tokenizer,
    prompt_rows: Sequence[torch.Tensor],
    prediction_texts: Sequence[str],
    training_args: TestTrainingArguments,
    decode_step_texts: bool = False,
) -> Dict[str, Any]:
    chain_specs = [
        build_base_student_chain_spec(
            reasoning_text=_extract_reasoning_prefix(prediction_text),
            tokenizer=tokenizer,
            training_args=training_args,
        )
        for prediction_text in prediction_texts
    ]
    hidden_size = int(model.codi.config.hidden_size)
    empty_state = torch.empty(0, hidden_size, device=device)
    if not chain_specs:
        return {
            "student_states": [],
            "student_step_texts": [] if decode_step_texts else None,
            "student_counts": [],
        }

    full_input_ids = []
    prompt_lengths: List[int] = []
    flat_lengths: List[int] = []
    for prompt_ids, spec in zip(prompt_rows, chain_specs):
        prompt_tensor = prompt_ids.to(device=device, dtype=torch.long)
        prompt_lengths.append(int(prompt_tensor.numel()))
        flat_token_ids = list(spec["flat_token_ids"])
        flat_lengths.append(len(flat_token_ids))
        if flat_token_ids:
            flat_tensor = torch.tensor(flat_token_ids, dtype=torch.long, device=device)
            full_input_ids.append(torch.cat([prompt_tensor, flat_tensor], dim=0))
        else:
            full_input_ids.append(prompt_tensor)

    padded_input_ids = pad_sequence(
        full_input_ids,
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    ).to(device)
    attention_mask = padded_input_ids.ne(tokenizer.pad_token_id)
    with torch.inference_mode():
        outputs = model.codi(
            input_ids=padded_input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
    final_states = outputs.hidden_states[-1].detach()
    pooler = _resolve_base_plot_pooler(model, training_args, hidden_size=final_states.size(-1))

    student_states: List[torch.Tensor] = []
    student_counts: List[int] = []
    student_step_texts: Optional[List[List[str]]] = [] if decode_step_texts else None

    for row_idx, spec in enumerate(chain_specs):
        flat_len = flat_lengths[row_idx]
        if flat_len == 0:
            student_states.append(empty_state.clone())
            student_counts.append(0)
            if student_step_texts is not None:
                student_step_texts.append([])
            continue

        prompt_len = prompt_lengths[row_idx]
        token_states = final_states[row_idx, prompt_len : prompt_len + flat_len, :]
        if spec["point_mode"] == "token":
            current_states = token_states
        else:
            segment_token_ids = list(spec["segment_token_ids"])
            max_segment_tokens = max((len(segment) for segment in segment_token_ids), default=0)
            segment_hidden_states = token_states.new_zeros(
                (1, len(segment_token_ids), max_segment_tokens, token_states.size(-1))
            )
            segment_token_mask = torch.zeros(
                (1, len(segment_token_ids), max_segment_tokens),
                dtype=torch.bool,
                device=token_states.device,
            )
            offset = 0
            for segment_idx, segment in enumerate(segment_token_ids):
                segment_length = len(segment)
                if segment_length <= 0:
                    continue
                segment_hidden_states[0, segment_idx, :segment_length, :] = token_states[offset : offset + segment_length, :]
                segment_token_mask[0, segment_idx, :segment_length] = True
                offset += segment_length
            current_states = pooler(segment_hidden_states, segment_token_mask)[0]
        current_states = current_states.detach()
        student_states.append(current_states)
        student_counts.append(int(current_states.size(0)))
        if student_step_texts is not None:
            student_step_texts.append([str(text) for text in spec["point_texts"]])

    return {
        "student_states": student_states,
        "student_step_texts": student_step_texts,
        "student_counts": student_counts,
    }


def _run_uniform_latent_generation(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    training_args: TestTrainingArguments,
    model_args: TestModelArguments,
    latent_iterations: int,
    gen_kwargs: Dict[str, Any],
    device_name: str,
) -> (List[str], List[int]):
    del model_args, latent_iterations, device_name
    generated = generate_base_batch(
        model=model,
        tokenizer=tokenizer,
        input_ids=input_ids,
        attention_mask=attention_mask,
        training_args=training_args,
        gen_kwargs=gen_kwargs,
    )
    model._cached_generation_batch = {
        "tokenizer": tokenizer,
        "prediction_texts": list(generated["prediction_texts"]),
    }
    return list(generated["prediction_texts"]), list(generated["generated_lengths"])


def evaluation(model_args, data_args, training_args):
    base_eval_mode = _normalize_base_eval_mode(getattr(training_args, "base_eval_mode", "cot"))
    base_chat_template_mode = _normalize_base_chat_template_mode(
        getattr(training_args, "base_use_chat_template", "auto")
    )
    if model_args.adapter_name_or_path:
        logging.warning("test_base.py ignores adapter_name_or_path and evaluates the plain base model only.")
    if model_args.ckpt_dir:
        logging.warning("test_base.py ignores ckpt_dir and evaluates model_name_or_path directly.")
    if model_args.use_decoder:
        logging.warning("test_base.py has no auxiliary decoder path; latent-step decoding will use text segments when available.")
    if model_args.soft_weight:
        logging.warning("test_base.py ignores soft_weight because base-model evaluation has no latent rollout.")
    model, tokenizer = load_base_model_and_tokenizer(model_args, training_args)
    chat_template_enabled = _should_use_base_chat_template(
        tokenizer=tokenizer,
        model_name_or_path=model_args.model_name_or_path,
        base_use_chat_template=base_chat_template_mode,
    )
    if chat_template_enabled:
        qwen_thinking = (
            bool(getattr(training_args, "base_qwen_enable_thinking", False))
            if _is_qwen_model(model_args.model_name_or_path)
            else None
        )
        logging.warning(
            "test_base.py is using tokenizer.apply_chat_template for base prompts "
            "(base_eval_mode=%s, qwen_enable_thinking=%s).",
            base_eval_mode,
            qwen_thinking,
        )
    ######################
    #      dataset       #
    ######################
    logging.warning("Loading evaluation data")
    question_name = "question"
    answer_name = "answer"
    test_set = load_base_eval_records(data_args.data_name, project_root=PROJECT_ROOT)
    training_args.data_name = data_args.data_name
    special_evaluator = SpecialAnswerEvaluator.from_dataset_hint(data_args.data_name)
    if special_evaluator is not None and not special_evaluator.has_non_exact_fallback:
        logging.warning(
            "Special evaluation for MATH/PrOntoQA is active, but neither math_verify nor "
            "OPENAI_API_KEY is available. Falling back to exact match only."
        )

    logging.warning("Formatting inputs...")
    question = [f"{example[question_name].strip().replace('  ', ' ')}" for example in test_set]
    answer = []
    raw_answers = [example[answer_name] for example in test_set]

    if training_args.latent_count_mode not in {"fixed", "sentence"}:
        raise ValueError(
            f"latent_count_mode must be 'fixed' or 'sentence', got {training_args.latent_count_mode!r}."
        )
    if training_args.sentence_latent_cap is not None and training_args.sentence_latent_cap <= 0:
        raise ValueError("sentence_latent_cap must be a positive integer when provided.")
    if training_args.trajectory_plot_mode not in {"disabled", "test_checkpoint"}:
        raise ValueError(
            "test.py only supports trajectory_plot_mode=disabled or test_checkpoint. "
            f"Got {training_args.trajectory_plot_mode!r}."
        )
    if training_args.trajectory_plot_mode == "test_checkpoint":
        if training_args.trajectory_plot_dims not in {2, 3}:
            raise ValueError(
                f"trajectory_plot_dims must be 2 or 3, got {training_args.trajectory_plot_dims}."
            )
        if training_args.trajectory_plot_method not in {"pca", "pca_tsne", "umap"}:
            raise ValueError(
                "trajectory_plot_method must be one of {'pca', 'pca_tsne', 'umap'}, "
                f"got {training_args.trajectory_plot_method!r}."
            )
        if getattr(training_args, "trajectory_plot_principal_direction_cone_scale", 1.0) <= 0.0:
            raise ValueError("trajectory_plot_principal_direction_cone_scale must be positive.")
        if training_args.trajectory_plot_teacher_vr_mode not in {"global", "local"}:
            raise ValueError(
                "trajectory_plot_teacher_vr_mode must be one of {'global', 'local'}, "
                f"got {training_args.trajectory_plot_teacher_vr_mode!r}."
            )
        if training_args.trajectory_plot_teacher_vr_point_mode not in {"auto", "step", "token"}:
            raise ValueError(
                "trajectory_plot_teacher_vr_point_mode must be one of {'auto', 'step', 'token'}, "
                f"got {training_args.trajectory_plot_teacher_vr_point_mode!r}."
            )
        if training_args.trajectory_plot_teacher_vr_local_window < 1:
            raise ValueError("trajectory_plot_teacher_vr_local_window must be at least 1.")
        if (
            training_args.trajectory_plot_skip_standard_plots
            and not training_args.trajectory_plot_teacher_vr_enabled
        ):
            raise ValueError(
                "trajectory_plot_skip_standard_plots=True requires "
                "trajectory_plot_teacher_vr_enabled=True."
            )

    # Standard exact match compares the payload after "The answer is:".
    if special_evaluator is not None:
        answer = raw_answers
        answer_for_eval = raw_answers
    else:
        answer = [example[answer_name] for example in test_set]
        answer_for_eval = [
            build_gold_answer_for_evaluation(
                data_args.data_name,
                example[answer_name],
                example,
            )
            for example in test_set
        ]

    output_dir = resolve_path(training_args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    data_name_path = Path(data_args.data_name)
    if data_name_path.suffix.lower() == ".json":
        result_prefix = data_name_path.stem
    else:
        result_prefix = data_args.data_name.replace("/", "__").replace("\\", "__")
    result_json_path = output_dir / f"{result_prefix}.json"
    result_jsonl_path = output_dir / f"{result_prefix}.jsonl"

    trajectory_plot_enabled = training_args.trajectory_plot_mode == "test_checkpoint"
    trajectory_records = []
    trajectory_storage_dtype = trajectory_eval_storage_dtype(training_args)
    trajectory_selected_index_set = set()
    plot_example_cache: Dict[int, Dict[str, Any]] = {}
    plot_eligible_index_set = None
    sentence_count_cache: Dict[int, int] = {}
    reasoning_text_cache: Dict[int, str] = {}
    teacher_generator = None

    if training_args.latent_count_mode == "sentence":
        sentence_gold_records = load_sentence_gold_records(
            data_name=data_args.data_name,
            base_records=test_set,
            sentence_eval_gold_path=data_args.sentence_eval_gold_path,
            project_root=PROJECT_ROOT,
        )
        validate_sentence_gold_alignment(
            test_set,
            sentence_gold_records,
            data_name=data_args.data_name,
        )
        # Legacy teacher-generated sentence counts are intentionally disabled.
        # Training uses dataset-provided reference CoT via teacher forcing, so
        # evaluation must keep the same supervision source instead of switching
        # to online teacher-generated chains at test time.
        #
        # missing_rationale = any(_extract_gold_rationale(example) is None for example in test_set)
        # if missing_rationale:
        #     if not model_args.teacher_model_name_or_path:
        #         raise ValueError(
        #             "sentence-aware accuracy requires teacher_model_name_or_path when the evaluation data "
        #             "does not provide gold rationale."
        #         )
        #     teacher_generator = TeacherCotGenerator(model_args, training_args)
        sentence_targets = resolve_sentence_latent_targets(
            sentence_gold_records,
            sentence_latent_cap=training_args.sentence_latent_cap,
            include_last_step=training_args.include_last_cot,
        )
        sentence_count_cache = {
            idx: target.effective_latent_count for idx, target in enumerate(sentence_targets)
        }
        reasoning_text_cache = {
            idx: target.source_text for idx, target in enumerate(sentence_targets)
        }
        if trajectory_plot_enabled:
            plot_eligible_index_set = set()
            raw_plot_examples = []
            raw_plot_indices = []
            skipped_plot_indices = []
            for idx, target in enumerate(sentence_targets):
                if not target.segments:
                    skipped_plot_indices.append(idx)
                    continue
                raw_plot_indices.append(idx)
                raw_plot_examples.append(
                    {
                        "question": question[idx],
                        "answer": sentence_gold_records[idx][answer_name],
                        "cot": target.source_text,
                        "steps": list(target.segments),
                    }
                )

            if skipped_plot_indices:
                logging.warning(
                    "Skipping %d trajectory plot examples with empty gold steps; first skipped dataset index=%d",
                    len(skipped_plot_indices),
                    skipped_plot_indices[0],
                )

            if raw_plot_examples:
                normalized_plot_examples = build_local_teacher_examples(
                    raw_plot_examples,
                    data_name=data_args.data_name,
                )
                for local_idx, example in enumerate(normalized_plot_examples):
                    dataset_index = raw_plot_indices[local_idx]
                    example["task_id"] = dataset_index
                    example["dataset_index"] = dataset_index
                    plot_example_cache[dataset_index] = example
                    plot_eligible_index_set.add(dataset_index)
            else:
                logging.warning(
                    "No usable trajectory plot examples were found in the sentence gold records; plotting will be skipped."
                )

    if trajectory_plot_enabled:
        trajectory_selected_index_set = set(
            select_trajectory_eval_indices(
                total=len(question),
                max_tasks=training_args.trajectory_plot_max_tasks,
            )
        )

    logging.warning("Tokenizing inputs...")
    eval_step = math.ceil(len(question)/data_args.batch_size)
    logging.warning(f"Total example: {len(question)} | eval batch size: {data_args.batch_size}"
                    f"eval steps: {eval_step}")
    question_data = prepare_base_question_batches(
        questions=question,
        tokenizer=tokenizer,
        batch_size=data_args.batch_size,
        base_eval_mode=base_eval_mode,
        model_name_or_path=model_args.model_name_or_path,
        base_use_chat_template=base_chat_template_mode,
        base_qwen_enable_thinking=bool(getattr(training_args, "base_qwen_enable_thinking", False)),
    )

    model.eval()
    gen_kwargs = {
        "max_new_tokens": training_args.max_new_tokens,
        "temperature":0.1,
        "top_k": 40,
        "top_p": 0.95,
        "do_sample": True,
    }

    ans_pred_list = []
    special_eval_results = []
    ans_pred_list_accu_at_n_passes = []
    attention_map_weights = []
    attention_to_latents_against_len_sum = []
    attention_to_latents_against_len_count = []
    #set_seed(42)
    gating_probs_sums = None
    len_cot = []
    reasoning_token_counts = []
    answer_token_counts = []
    model.eval()
    attn_to_latent_list = []
    total_inference_time_seconds = 0.0
    per_question_inference_time_seconds: List[float] = []

    for step, (batch, batch_indices) in enumerate(question_data):
        batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        batch_size = batch["input_ids"].size(0)
        start_time = _start_inference_timer()
        generation_batch = generate_base_batch(
            model=model,
            tokenizer=tokenizer,
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            training_args=training_args,
            gen_kwargs=gen_kwargs,
        )
        batch_inference_time_seconds = _stop_inference_timer(start_time)
        total_inference_time_seconds += batch_inference_time_seconds
        per_question_batch_time = (
            batch_inference_time_seconds / batch_size if batch_size else 0.0
        )
        per_question_inference_time_seconds.extend(
            [per_question_batch_time] * len(batch_indices)
        )
        batch_prediction_texts = list(generation_batch["prediction_texts"])
        batch_generated_token_ids = list(generation_batch["generated_token_ids"])
        batch_prediction_lengths = list(generation_batch["generated_lengths"])
        model._cached_generation_batch = {
            "tokenizer": tokenizer,
            "prediction_texts": batch_prediction_texts,
        }

        for mini_step, decoded_pred in enumerate(batch_prediction_texts):
            len_cot.append(batch_prediction_lengths[mini_step])
            reasoning_count, answer_count = split_generated_token_counts(
                tokenizer,
                batch_generated_token_ids[mini_step],
                base_eval_mode=base_eval_mode,
            )
            reasoning_token_counts.append(reasoning_count)
            answer_token_counts.append(answer_count)
            global_idx = step * data_args.batch_size + mini_step
            if special_evaluator is not None:
                eval_input = _prepare_special_eval_input(
                    special_evaluator,
                    decoded_pred,
                )
                eval_result = special_evaluator.evaluate_response(
                    eval_input,
                    raw_answers[global_idx],
                )
                special_eval_results.append(eval_result)
                pred_value = eval_result.extracted_answer or eval_result.normalized_prediction
                ans_pred_list.append(pred_value)
                prediction_for_log = pred_value
            else:
                eval_input = prepare_answer_text_for_evaluation(
                    decoded_pred,
                    data_name=data_args.data_name,
                )
                prediction_for_log = extract_answer_payload(
                    eval_input,
                    data_name=data_args.data_name,
                )
                ans_pred_list.append(prediction_for_log)
            if do_print:
                print(f"Question {global_idx} Starts...")
                print(f"Q: {question[global_idx]}")
                print(decoded_pred)
                print(f"Question {global_idx} Ends")
                print(f"Prediction={prediction_for_log}; Groundtruth={answer[global_idx]}")
                print("")
        if trajectory_plot_enabled:
            selected_rows = [
                row_idx
                for row_idx, global_idx in enumerate(batch_indices)
                if int(global_idx) in trajectory_selected_index_set
                and (
                    plot_eligible_index_set is None
                    or int(global_idx) in plot_eligible_index_set
                )
            ]
            if selected_rows:
                selected_indices = [int(batch_indices[row_idx]) for row_idx in selected_rows]
                plot_examples = _build_plot_examples_for_indices(
                    test_set=test_set,
                    question=question,
                    answer_name=answer_name,
                    selected_indices=selected_indices,
                    data_name=data_args.data_name,
                    training_args=training_args,
                    teacher_generator=teacher_generator,
                    plot_example_cache=plot_example_cache,
                    sentence_count_cache=sentence_count_cache,
                    reasoning_text_cache=reasoning_text_cache,
                )
                selected_prompt_rows = _extract_prompt_rows(
                    input_ids=batch["input_ids"][selected_rows],
                    attention_mask=batch["attention_mask"][selected_rows],
                )
                selected_prediction_texts = [
                    batch_prediction_texts[row_idx]
                    for row_idx in selected_rows
                ]
                selected_student_batch = collect_base_student_batch(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_rows=selected_prompt_rows,
                    prediction_texts=selected_prediction_texts,
                    training_args=training_args,
                    decode_step_texts=training_args.trajectory_plot_decode_latent_steps,
                )
                selected_student_states = list(selected_student_batch["student_states"])
                student_counts = list(selected_student_batch["student_counts"])
                eval_counts = list(selected_student_batch["student_counts"])
                student_step_texts = selected_student_batch["student_step_texts"]
                student_state_lookup = [None] * batch_size
                for local_idx, row_idx in enumerate(selected_rows):
                    student_state_lookup[row_idx] = selected_student_states[local_idx]

                (
                    teacher_states,
                    teacher_token_ids,
                    teacher_token_texts,
                    teacher_point_texts,
                    teacher_point_modes,
                    _teacher_display_texts,
                ) = collect_teacher_batch(
                    model=model,
                    tokenizer=tokenizer,
                    training_args=training_args,
                    examples=plot_examples,
                    device=torch.device(device),
                )
                trajectory_records.extend(
                    build_trajectory_eval_records(
                        examples=plot_examples,
                        selected_rows=selected_rows,
                        teacher_states=teacher_states,
                        teacher_token_ids=teacher_token_ids,
                        teacher_token_texts=teacher_token_texts,
                        teacher_point_texts=teacher_point_texts,
                        teacher_point_modes=teacher_point_modes,
                        student_states=student_state_lookup,
                        prediction_texts=batch_prediction_texts,
                        storage_dtype=trajectory_storage_dtype,
                        student_step_texts=student_step_texts,
                        student_eval_counts=eval_counts,
                        student_plot_counts=student_counts,
                    )
                )
    mean_inference_time_seconds = (
        total_inference_time_seconds / len(question) if question else None
    )
    result_payload = {
        "ans": ans_pred_list,
        "mean_inference_time_seconds": mean_inference_time_seconds,
        "inference_time_seconds": per_question_inference_time_seconds,
    }
    special_summary = None
    if special_evaluator is not None:
        special_summary = special_evaluator.summarize(special_eval_results).to_dict()
        result_payload["special_metrics"] = special_summary
        result_payload["special_results"] = [result.to_dict() for result in special_eval_results]
        accuracy = special_summary["final_accuracy"]
    else:
        accuracy = compute_accuracy(data_args.data_name, answer_for_eval, ans_pred_list)
    result_payload["mean_reasoning_token_count"] = (
        sum(reasoning_token_counts) / len(reasoning_token_counts)
        if reasoning_token_counts
        else 0.0
    )
    result_payload["mean_answer_token_count"] = (
        sum(answer_token_counts) / len(answer_token_counts)
        if answer_token_counts
        else 0.0
    )
    write_json(result_payload, str(result_json_path))

    if trajectory_plot_enabled:
        trajectory_records = sorted(
            trajectory_records,
            key=lambda record: int(record.get("dataset_index", record.get("task_id", 0))),
        )
        payload_path = render_trajectory_eval_records(
            output_dir=training_args.trajectory_plot_dir,
            data_name=data_args.data_name,
            records=trajectory_records,
            method=training_args.trajectory_plot_method,
            dims=training_args.trajectory_plot_dims,
            random_seed=training_args.seed,
            render_standard_plots=not training_args.trajectory_plot_skip_standard_plots,
            render_summary_plots=training_args.trajectory_plot_render_summary,
            teacher_vr_enabled=training_args.trajectory_plot_teacher_vr_enabled,
            teacher_vr_mode=training_args.trajectory_plot_teacher_vr_mode,
            teacher_vr_local_window=training_args.trajectory_plot_teacher_vr_local_window,
            teacher_vr_point_mode=training_args.trajectory_plot_teacher_vr_point_mode,
            teacher_pooling_mode=getattr(training_args, "geometry_pooling", "mean"),
            geometry_object=getattr(training_args, "geometry_object", "gram"),
            geometry_window_size=getattr(training_args, "geometry_window_size", 3),
            geometry_difference_scheme=getattr(
                training_args,
                "geometry_difference_scheme",
                "central",
            ),
            principal_direction_cone_scale=getattr(
                training_args,
                "trajectory_plot_principal_direction_cone_scale",
                1.0,
            ),
        )
        print(f"trajectory payload: {payload_path}")
        print(f"trajectory plots: {os.path.join(os.path.dirname(payload_path), 'plots')}")

    evaluation_method_summary = _format_evaluation_method_summary(
        special_evaluator=special_evaluator,
        special_summary=special_summary,
    )
    print(f"evaluation method: {evaluation_method_summary}")
    print(
        f"model: {model_args.model_name_or_path} | "
        f"{data_args.data_name} test accuracy: {100*accuracy:.2f}% | "
        f"mean inference time: {_format_seconds(mean_inference_time_seconds)} s | "
    )
    print(f"average length of COT: {sum(len_cot)/len(len_cot)}")
    print(f"average reasoning token count: {result_payload['mean_reasoning_token_count']}")
    print(f"average answer token count: {result_payload['mean_answer_token_count']}")
    # import pdb; pdb.set_trace()
    if model_args.save_ablation:
        save_jsonl_line(
            str(result_jsonl_path),
            {
                "model_name": str(Path(model_args.model_name_or_path).name),
                "data_name": data_args.data_name,
                "soft_weight": model_args.soft_weight,
                "acc.": accuracy,
            },
        )
    return 100*accuracy

def compute_accuracy(data_name: str, gold: list, pred: list):
    return compute_dataset_answer_accuracy(data_name, gold, pred)


if __name__ == "__main__":
    parser = transformers.HfArgumentParser((TestModelArguments, DataArguments, TestTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    accu_list = []
    for i in range(training_args.inf_num_iterations):
        accu = evaluation(model_args, data_args, training_args)
        accu_list.append(accu)
    print(f"Average accuracy over {training_args.inf_num_iterations} sampling: {sum(accu_list)/len(accu_list)}")
