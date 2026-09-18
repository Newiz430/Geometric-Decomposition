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

import logging
import math
import os
import hashlib
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import transformers
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import json

from peft import PeftModel, LoraConfig, TaskType, get_peft_model
from peft import PeftModel
from accelerate.utils import set_seed
from safetensors.torch import load_file

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import (
    CODI,
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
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
    build_gold_answer_for_evaluation,
    compute_dataset_answer_accuracy,
    extract_answer_payload,
    format_answer_text_for_display,
    prepare_answer_text_for_evaluation,
)
from src.trajectory_cache import (
    format_trajectory_gold_answer_text,
)
from src.trajectory_eval import (
    build_local_teacher_examples,
    build_trajectory_eval_records,
    collect_teacher_batch,
    maybe_decode_student_step_texts,
    render_trajectory_eval_records,
    select_trajectory_eval_indices,
    trajectory_eval_storage_dtype,
)
from reasoning_geometry.external_eval import (
    SpecialAnswerEvaluator,
    extract_math_answer_candidate,
    extract_prontoqa_answer_candidate,
)

do_print = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)


def _prepare_special_eval_input(
    evaluator: Optional[SpecialAnswerEvaluator],
    prediction_text: str,
) -> str:
    raw_text = str(prediction_text)
    if evaluator is None:
        return raw_text

    if evaluator.dataset_family == "math":
        candidate = extract_math_answer_candidate(raw_text)
        data_name = "math"
    else:
        candidate = extract_prontoqa_answer_candidate(raw_text)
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

import json
from peft import PeftModel, LoraConfig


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
    inf_latent_iterations: str = field(
        default="1",
        metadata={
            "help": "Evaluation latent rollout steps. Use an integer for fixed rollout "
            "or 'auto' for distance-based early stopping."
        },
    )
    latent_count_mode: str = field(
        default="fixed",
        metadata={"help": "Evaluation-time latent count mode: fixed or sentence."},
    )
    sentence_latent_cap: Optional[int] = field(
        default=None,
        metadata={"help": "Optional cap applied to sentence-derived latent counts for plotting."},
    )
    auto_latent_eps: float = field(
        default=0.01,
        metadata={"help": "Auto latent early-stop distance threshold."},
    )
    auto_latent_tolerance: int = field(
        default=2,
        metadata={"help": "Auto latent early-stop consecutive-hit tolerance."},
    )
    answer_hidden_state_stats: bool = field(
        default=False,
        metadata={
            "help": (
                "Collect the final student latent state and the teacher state at the gold "
                "'The answer is:' prefix for hidden-state evaluation. Uses gold CoT when available."
            )
        },
    )
    answer_hidden_state_teacher_batch_size: int = field(
        default=1,
        metadata={
            "help": "Teacher microbatch size used by answer_hidden_state_stats."
        },
    )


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
    if not sentence_counts:
        return []

    max_count = max(max(0, int(count)) for count in sentence_counts)
    if max_count == 0:
        with torch.inference_mode():
            outputs = _forward_codi_backbone(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        hidden_size = int(outputs.last_hidden_state.size(-1))
        return [
            outputs.last_hidden_state.new_empty(0, hidden_size)
            for _ in sentence_counts
        ]

    with torch.inference_mode():
        outputs = _forward_codi_backbone(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        past_key_values = outputs.past_key_values
        latent_embd = outputs.last_hidden_state[:, -1, :].unsqueeze(1)
        if training_args.use_prj:
            latent_embd = model.prj(latent_embd)

        hidden_steps = []
        for _ in range(max_count):
            outputs = _forward_codi_backbone(
                model=model,
                inputs_embeds=latent_embd,
                past_key_values=past_key_values,
            )
            past_key_values = outputs.past_key_values
            latent_hidden = outputs.last_hidden_state[:, -1, :].unsqueeze(1)
            hidden_steps.append(latent_hidden.squeeze(1).detach())
            latent_embd = latent_hidden
            if training_args.use_prj:
                latent_embd = model.prj(latent_embd)

    stacked = torch.stack(hidden_steps, dim=1)
    per_example = []
    for row_idx, count in enumerate(sentence_counts):
        effective_count = min(max(0, int(count)), stacked.size(1))
        per_example.append(stacked[row_idx, :effective_count, :].detach())
    return per_example


def _resolve_decoder_restore_missing_keys(
    *,
    model_args: TestModelArguments,
    missing_keys: Sequence[str],
) -> List[str]:
    decoder_missing_keys = [
        key
        for key in missing_keys
        if key.startswith("decoder.") or key.startswith("pj_in.") or key.startswith("pj_out.")
    ]
    if model_args.use_decoder and decoder_missing_keys:
        preload_prefixes = ("decoder.",)
        ignored = [key for key in decoder_missing_keys if key.startswith(preload_prefixes)]
        if ignored:
            logging.info(
                "Ignoring %d decoder keys missing from checkpoint because decoder weights were "
                "initialized from model_name_or_path/decoder_path.",
                len(ignored),
            )
        decoder_missing_keys = [
            key for key in decoder_missing_keys if not key.startswith(preload_prefixes)
        ]
    return decoder_missing_keys


def _build_teacherless_plot_example(
    *,
    dataset_index: int,
    question_text: str,
    answer_value: Any,
    data_name: str,
) -> Dict[str, Any]:
    return {
        "task_id": int(dataset_index),
        "dataset_index": int(dataset_index),
        "data_name": str(data_name),
        "question": str(question_text).strip(),
        "teacher_cot_text": "",
        "teacher_source_cot": None,
        "teacher_source_steps": None,
        "answer_text": format_trajectory_gold_answer_text(
            answer_value,
            data_name=data_name,
        ),
        "answer_value": answer_value,
    }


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
    latent_count_mode = str(training_args.latent_count_mode).lower()
    missing_indices = []
    placeholder_indices = []
    raw_examples = []

    for global_idx in selected_indices:
        if global_idx in plot_example_cache:
            continue
        raw_cot = reasoning_text_cache.get(global_idx)
        if raw_cot is None:
            raw_cot = _extract_gold_rationale(test_set[global_idx])
        if raw_cot is None:
            if latent_count_mode == "sentence":
                missing_indices.append(global_idx)
            else:
                placeholder_indices.append(global_idx)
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

    if placeholder_indices:
        logging.info(
            "Trajectory plotting will omit teacher chains for %d fixed-mode examples lacking gold CoT; "
            "first dataset index=%d",
            len(placeholder_indices),
            int(placeholder_indices[0]),
        )
        for global_idx in placeholder_indices:
            plot_example_cache[global_idx] = _build_teacherless_plot_example(
                dataset_index=int(global_idx),
                question_text=question[global_idx],
                answer_value=test_set[global_idx][answer_name],
                data_name=data_name,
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


def _sync_cuda_if_needed() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _start_inference_timer() -> float:
    _sync_cuda_if_needed()
    return time.perf_counter()


def _stop_inference_timer(start_time: float) -> float:
    _sync_cuda_if_needed()
    return float(time.perf_counter() - start_time)


def _format_seconds(value: Optional[float]) -> str:
    if value is None:
        return "nan"
    return f"{float(value):.2f}"


def _latent_edge_mse(previous_hidden: torch.Tensor, current_hidden: torch.Tensor) -> float:
    diff = previous_hidden.float() - current_hidden.float()
    return float(diff.pow(2).mean().item())


def _resolve_inference_rollout_config(training_args: TestTrainingArguments) -> Dict[str, Any]:
    raw_value = getattr(training_args, "inf_latent_iterations", 1)
    normalized = str(raw_value).strip().lower()
    if normalized == "auto":
        if str(training_args.latent_count_mode).lower() != "fixed":
            raise ValueError(
                "inf_latent_iterations='auto' only supports latent_count_mode='fixed'."
            )
        tolerance = int(getattr(training_args, "auto_latent_tolerance", 0))
        if tolerance <= 0:
            raise ValueError("auto_latent_tolerance must be a positive integer.")
        eps = float(getattr(training_args, "auto_latent_eps", 0.0))
        if eps < 0:
            raise ValueError("auto_latent_eps must be non-negative.")
        max_budget = max(0, int(getattr(training_args, "num_latent", 0)))
        return {
            "mode": "auto",
            "fixed_iterations": None,
            "max_budget": max_budget,
            "eps": eps,
            "tolerance": tolerance,
        }

    fixed_iterations = max(0, int(normalized))
    return {
        "mode": "fixed",
        "fixed_iterations": fixed_iterations,
        "max_budget": None,
        "eps": None,
        "tolerance": None,
    }


def _prepare_next_latent_embedding(
    *,
    model,
    latent_hidden: torch.Tensor,
    training_args: TestTrainingArguments,
    model_args: TestModelArguments,
    embedding_matrix: Optional[torch.Tensor],
) -> torch.Tensor:
    latent_embd = latent_hidden
    if training_args.use_prj:
        latent_embd = model.prj(latent_embd)

    if model_args.soft_weight:
        soft_probs = F.softmax(model.codi.lm_head(latent_embd).to(model.codi.device), dim=-1)
        soft_probs_expanded = soft_probs.squeeze(dim=1)
        soft_embeds = (soft_probs_expanded.unsqueeze(dim=2) * embedding_matrix).sum(dim=1)
        if training_args.use_prj:
            soft_embeds = model.prj(soft_embeds)
        latent_embd = latent_embd + model_args.soft_weight * soft_embeds
    return latent_embd


def _decode_answer_from_past(
    *,
    model,
    tokenizer,
    training_args: TestTrainingArguments,
    past_key_values,
    batch_size: int,
    gen_kwargs: Dict[str, Any],
    device_name: str,
) -> Tuple[List[str], List[int]]:
    if training_args.remove_eos:
        eot_tokens = [model.eot_id]
    else:
        eot_tokens = [model.eot_id, tokenizer.eos_token_id]
    eot_emb = model.get_embd(model.codi, model.model_name)(
        torch.tensor(eot_tokens, dtype=torch.long, device=device_name)
    ).unsqueeze(0).to(device_name)
    output = eot_emb.expand(batch_size, -1, -1)

    finished = torch.zeros(batch_size, dtype=torch.bool, device=device_name)
    pred_tokens = [[] for _ in range(batch_size)]
    for _ in range(gen_kwargs["max_new_tokens"]):
        out = model.codi(
            inputs_embeds=output,
            output_hidden_states=False,
            attention_mask=None,
            use_cache=True,
            output_attentions=False,
            past_key_values=past_key_values,
        )
        past_key_values = out.past_key_values
        logits = out.logits[:, -1, : model.codi.config.vocab_size - 1]

        if training_args.greedy:
            next_token_ids = torch.argmax(logits, dim=-1).reshape(-1)
        else:
            logits /= gen_kwargs["temperature"]
            if gen_kwargs["top_k"] > 1:
                top_k_values, _ = torch.topk(logits, gen_kwargs["top_k"], dim=-1)
                min_top_k_value = top_k_values[:, -1].unsqueeze(-1)
                logits[logits < min_top_k_value] = -float("inf")

            if gen_kwargs["top_p"] < 1.0:
                sorted_logit, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logit, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > gen_kwargs["top_p"]
                if sorted_indices_to_remove.any():
                    sorted_indices_to_remove = sorted_indices_to_remove.roll(1, dims=-1)
                    sorted_indices_to_remove[:, 0] = False

                for row_idx in range(logits.size(0)):
                    logits[row_idx, sorted_indices[row_idx, sorted_indices_to_remove[row_idx]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_token_ids = torch.multinomial(probs, num_samples=1).reshape(-1)

        for row_idx in range(batch_size):
            if not finished[row_idx]:
                pred_tokens[row_idx].append(next_token_ids[row_idx].item())
                if next_token_ids[row_idx] == tokenizer.eos_token_id:
                    finished[row_idx] = True

        if finished.all():
            break

        output = model.get_embd(model.codi, model.model_name)(next_token_ids).unsqueeze(1).to(device_name)

    decoded_texts = [tokenizer.decode(tokens, skip_special_tokens=True) for tokens in pred_tokens]
    decoded_lengths = [len(tokens) for tokens in pred_tokens]
    return decoded_texts, decoded_lengths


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
    collect_final_latent_states: bool = False,
) -> Tuple[List[str], List[int], List[int]] | Tuple[List[str], List[int], List[int], torch.Tensor]:
    batch_size = input_ids.size(0)
    latent_iterations = max(0, int(latent_iterations))

    with torch.inference_mode():
        outputs = _forward_codi_backbone(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        past_key_values = outputs.past_key_values
        latent_hidden = outputs.last_hidden_state[:, -1, :].unsqueeze(1)

        embedding_matrix = None
        if model_args.soft_weight:
            embedding_matrix = model.codi.get_base_model().model.embed_tokens.weight.data.to(model.codi.device)
        latent_embd = _prepare_next_latent_embedding(
            model=model,
            latent_hidden=latent_hidden,
            training_args=training_args,
            model_args=model_args,
            embedding_matrix=embedding_matrix,
        )

        for _ in range(latent_iterations):
            outputs = _forward_codi_backbone(
                model=model,
                inputs_embeds=latent_embd,
                past_key_values=past_key_values,
            )
            past_key_values = outputs.past_key_values
            latent_hidden = outputs.last_hidden_state[:, -1, :].unsqueeze(1)
            latent_embd = _prepare_next_latent_embedding(
                model=model,
                latent_hidden=latent_hidden,
                training_args=training_args,
                model_args=model_args,
                embedding_matrix=embedding_matrix,
            )

        final_latent_states = latent_hidden.squeeze(1).detach() if collect_final_latent_states else None

        decoded_texts, decoded_lengths = _decode_answer_from_past(
            model=model,
            tokenizer=tokenizer,
            training_args=training_args,
            past_key_values=past_key_values,
            batch_size=batch_size,
            gen_kwargs=gen_kwargs,
            device_name=device_name,
        )

    if collect_final_latent_states:
        if final_latent_states is None:
            raise RuntimeError("Final latent states were requested but were not collected.")
        return decoded_texts, decoded_lengths, [latent_iterations] * batch_size, final_latent_states
    return decoded_texts, decoded_lengths, [latent_iterations] * batch_size


def _run_single_auto_latent_generation(
    *,
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    training_args: TestTrainingArguments,
    model_args: TestModelArguments,
    rollout_config: Dict[str, Any],
    gen_kwargs: Dict[str, Any],
    device_name: str,
    collect_final_latent_state: bool = False,
) -> Tuple[str, int, int] | Tuple[str, int, int, torch.Tensor]:
    with torch.inference_mode():
        outputs = _forward_codi_backbone(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        past_key_values = outputs.past_key_values
        previous_hidden = outputs.last_hidden_state[:, -1, :].unsqueeze(1)

        embedding_matrix = None
        if model_args.soft_weight:
            embedding_matrix = model.codi.get_base_model().model.embed_tokens.weight.data.to(model.codi.device)
        latent_embd = _prepare_next_latent_embedding(
            model=model,
            latent_hidden=previous_hidden,
            training_args=training_args,
            model_args=model_args,
            embedding_matrix=embedding_matrix,
        )

        small_count = 0
        actual_iterations = 0
        for _ in range(int(rollout_config["max_budget"])):
            outputs = _forward_codi_backbone(
                model=model,
                inputs_embeds=latent_embd,
                past_key_values=past_key_values,
            )
            past_key_values = outputs.past_key_values
            current_hidden = outputs.last_hidden_state[:, -1, :].unsqueeze(1)
            actual_iterations += 1

            distance = _latent_edge_mse(previous_hidden, current_hidden)
            if distance < float(rollout_config["eps"]):
                small_count += 1
            else:
                small_count = 0

            previous_hidden = current_hidden
            latent_embd = _prepare_next_latent_embedding(
                model=model,
                latent_hidden=current_hidden,
                training_args=training_args,
                model_args=model_args,
                embedding_matrix=embedding_matrix,
            )
            if small_count >= int(rollout_config["tolerance"]):
                break

        decoded_texts, decoded_lengths = _decode_answer_from_past(
            model=model,
            tokenizer=tokenizer,
            training_args=training_args,
            past_key_values=past_key_values,
            batch_size=1,
            gen_kwargs=gen_kwargs,
            device_name=device_name,
        )

    if collect_final_latent_state:
        return (
            decoded_texts[0],
            decoded_lengths[0],
            actual_iterations,
            previous_hidden.squeeze(0).squeeze(0).detach(),
        )
    return decoded_texts[0], decoded_lengths[0], actual_iterations


def _run_codi_generation_batch(
    *,
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    training_args: TestTrainingArguments,
    model_args: TestModelArguments,
    gen_kwargs: Dict[str, Any],
    device_name: str,
    rollout_config: Dict[str, Any],
    allow_per_sample_timing: bool,
    collect_final_latent_states: bool = False,
) -> Dict[str, Any]:
    batch_size = int(input_ids.size(0))
    prediction_texts: List[str] = []
    prediction_lengths: List[int] = []
    latent_counts: List[int] = []
    final_latent_states: List[Optional[torch.Tensor]] = [None] * batch_size
    per_sample_times: List[Optional[float]] = [None] * batch_size
    total_inference_time_seconds = 0.0

    if rollout_config["mode"] == "auto":
        for row_idx in range(batch_size):
            start_time = _start_inference_timer()
            auto_result = _run_single_auto_latent_generation(
                model=model,
                tokenizer=tokenizer,
                input_ids=input_ids[row_idx : row_idx + 1],
                attention_mask=attention_mask[row_idx : row_idx + 1],
                training_args=training_args,
                model_args=model_args,
                rollout_config=rollout_config,
                gen_kwargs=gen_kwargs,
                device_name=device_name,
                collect_final_latent_state=collect_final_latent_states,
            )
            if collect_final_latent_states:
                prediction_text, prediction_length, actual_iterations, final_latent_state = auto_result
                final_latent_states[row_idx] = final_latent_state
            else:
                prediction_text, prediction_length, actual_iterations = auto_result
            elapsed = _stop_inference_timer(start_time)
            total_inference_time_seconds += elapsed
            prediction_texts.append(prediction_text)
            prediction_lengths.append(prediction_length)
            latent_counts.append(actual_iterations)
            if allow_per_sample_timing:
                per_sample_times[row_idx] = elapsed
    else:
        start_time = _start_inference_timer()
        uniform_result = _run_uniform_latent_generation(
            model=model,
            tokenizer=tokenizer,
            input_ids=input_ids,
            attention_mask=attention_mask,
            training_args=training_args,
            model_args=model_args,
            latent_iterations=int(rollout_config["fixed_iterations"]),
            gen_kwargs=gen_kwargs,
            device_name=device_name,
            collect_final_latent_states=collect_final_latent_states,
        )
        if collect_final_latent_states:
            prediction_texts, prediction_lengths, latent_counts, batch_final_latent_states = uniform_result
            final_latent_states = [state.detach() for state in batch_final_latent_states]
        else:
            prediction_texts, prediction_lengths, latent_counts = uniform_result
        total_inference_time_seconds = _stop_inference_timer(start_time)
        if allow_per_sample_timing:
            per_sample_times[0] = total_inference_time_seconds

    return {
        "prediction_texts": prediction_texts,
        "prediction_lengths": prediction_lengths,
        "latent_counts": latent_counts,
        "final_latent_states": final_latent_states,
        "per_sample_inference_times": per_sample_times,
        "batch_inference_time_seconds": total_inference_time_seconds,
    }


def _build_answer_hidden_state_examples(examples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized_examples: List[Dict[str, Any]] = []
    for dataset_index, example in enumerate(examples):
        if "question" not in example:
            raise ValueError(
                "answer_hidden_state_stats requires a 'question' field for every sample; "
                f"missing it in record {dataset_index}."
            )

        raw_cot = example.get("cot")
        raw_steps = example.get("steps")
        source_steps = None
        if isinstance(raw_steps, (str, bytes)):
            if not str(raw_cot or "").strip():
                raw_cot = raw_steps
        elif raw_steps is not None:
            source_steps = list(raw_steps)

        normalized_examples.append(
            {
                "question": str(example["question"]).strip().replace("  ", " "),
                "teacher_source_cot": raw_cot,
                "teacher_source_steps": source_steps,
                "teacher_cot_text": None,
            }
        )
    return normalized_examples


def _collect_teacher_answer_prefix_hidden_states(
    *,
    model,
    tokenizer,
    training_args: TestTrainingArguments,
    examples: Sequence[Dict[str, Any]],
    device_name: str,
) -> torch.Tensor:
    if not examples:
        hidden_size = int(getattr(model.codi.config, "hidden_size", 0))
        return torch.empty((0, hidden_size), device=device_name)

    answer_prefix_ids = tokenizer.encode("The answer is:", add_special_tokens=False)
    if not answer_prefix_ids:
        raise ValueError("Tokenizer produced no tokens for the answer prefix 'The answer is:'.")

    teacher_batch_size = int(training_args.answer_hidden_state_teacher_batch_size)
    states: List[torch.Tensor] = []
    for start_idx in range(0, len(examples), teacher_batch_size):
        chunk = examples[start_idx : start_idx + teacher_batch_size]
        question_ids = [
            torch.tensor(
                tokenizer.encode(str(example["question"]), add_special_tokens=True),
                dtype=torch.long,
            )
            for example in chunk
        ]
        cot_ids = []
        for example in chunk:
            # The answer-prefix state conditions on the full gold CoT, not a trajectory subset.
            cot_text = example.get("teacher_source_cot")
            if not str(cot_text or "").strip():
                raw_steps = example.get("teacher_source_steps")
                if raw_steps is not None:
                    cot_text = "\n".join(str(step) for step in raw_steps if str(step).strip())
            if not str(cot_text or "").strip():
                cot_text = example.get("teacher_cot_text")
            cot_text = str(cot_text or "")
            cot_ids.append(
                torch.tensor(
                    tokenizer.encode(cot_text, add_special_tokens=False),
                    dtype=torch.long,
                )
            )
        if not training_args.remove_eos:
            question_ids = [
                torch.cat([ids, ids.new_tensor([tokenizer.eos_token_id])])
                for ids in question_ids
            ]
            cot_ids = [
                torch.cat([ids, ids.new_tensor([tokenizer.eos_token_id])])
                if ids.numel() > 0
                else ids
                for ids in cot_ids
            ]

        sequences = [
            torch.cat([question_id, cot_id, question_id.new_tensor(answer_prefix_ids)])
            for question_id, cot_id in zip(question_ids, cot_ids)
        ]
        answer_positions = torch.tensor(
            [len(sequence) - 1 for sequence in sequences],
            dtype=torch.long,
            device=device_name,
        )
        input_ids = pad_sequence(
            sequences,
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        ).to(device_name)
        sequence_lengths = torch.tensor(
            [len(sequence) for sequence in sequences],
            dtype=torch.long,
            device=device_name,
        )
        attention_mask = torch.arange(input_ids.size(1), device=device_name).unsqueeze(0) < sequence_lengths.unsqueeze(1)
        with torch.inference_mode():
            outputs = model.codi(
                input_ids=input_ids,
                attention_mask=attention_mask if training_args.fix_attn_mask else None,
                output_hidden_states=True,
                use_cache=False,
            )
        final_hidden_states = outputs.hidden_states[-1]
        states.append(
            final_hidden_states.gather(
                1,
                answer_positions.view(-1, 1, 1).expand(-1, 1, final_hidden_states.size(-1)),
            ).squeeze(1).detach()
        )
    return torch.cat(states, dim=0)


def _answer_hidden_state_metrics(
    student_states: Sequence[torch.Tensor],
    teacher_states: torch.Tensor,
) -> List[Dict[str, float]]:
    if len(student_states) != teacher_states.size(0):
        raise ValueError("Student and teacher answer-state batches have different sizes.")
    if any(state is None for state in student_states):
        raise RuntimeError("Answer hidden-state statistics requested, but a student latent state is missing.")

    student_tensor = torch.stack([state for state in student_states], dim=0).float()
    teacher_tensor = teacher_states.float()
    if student_tensor.shape != teacher_tensor.shape:
        raise ValueError(
            "Student and teacher answer-state tensors must have equal shapes, got "
            f"{tuple(student_tensor.shape)} and {tuple(teacher_tensor.shape)}."
        )
    mse_values = (student_tensor - teacher_tensor).square().mean(dim=-1)
    cosine_values = F.cosine_similarity(student_tensor, teacher_tensor, dim=-1, eps=1e-8)
    return [
        {
            "student_final_to_teacher_answer_mse": float(mse.item()),
            "student_final_to_teacher_answer_cosine": float(cosine.item()),
        }
        for mse, cosine in zip(mse_values, cosine_values)
    ]


def _summarize_answer_hidden_state_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Optional[float]]]:
    summary: Dict[str, Dict[str, Optional[float]]] = {}
    groups = {
        "all": list(records),
        "correct": [record for record in records if record["student_correct"]],
        "wrong": [record for record in records if not record["student_correct"]],
    }
    for name, group in groups.items():
        summary[name] = {
            "count": len(group),
            "mean_student_final_to_teacher_answer_mse": (
                sum(record["student_final_to_teacher_answer_mse"] for record in group) / len(group)
                if group
                else None
            ),
            "mean_student_final_to_teacher_answer_cosine": (
                sum(record["student_final_to_teacher_answer_cosine"] for record in group) / len(group)
                if group
                else None
            ),
        }
    return summary


def _get_codi_backbone_module(model):
    base_model = model.codi.get_base_model() if hasattr(model.codi, "get_base_model") else model.codi
    for attr_name in ("model", "transformer", "gpt_neox"):
        backbone = getattr(base_model, attr_name, None)
        if backbone is not None:
            return backbone
    raise NotImplementedError(
        f"Unsupported backbone layout for evaluation latent rollout: {type(base_model).__name__}"
    )


def _forward_codi_backbone(
    model,
    *,
    input_ids: Optional[torch.Tensor] = None,
    inputs_embeds: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values=None,
    use_cache: bool = True,
):
    backbone = _get_codi_backbone_module(model)
    return backbone(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=use_cache,
        output_hidden_states=False,
        return_dict=True,
    )


def evaluation(model_args, data_args, training_args):
    if model_args.lora_init:
        task_type = TaskType.CAUSAL_LM
        if any(name in model_args.model_name_or_path.lower() for name in ["llama", "mistral", "falcon", "qwen"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["phi"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["gpt2"]):
            target_modules = ["c_attn", "c_proj", 'c_fc']
        else:
            raise ValueError(f"Only support LLAMA, Mistral, Falcon, Phi-2, but got {model_args.model_name_or_path}.")
        lora_config = LoraConfig(
            task_type=task_type,
            inference_mode=False,
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=0.1,
            target_modules=target_modules,
            init_lora_weights=True,
        )
    else:
        raise NotImplementedError
    # import pdb; pdb.set_trace()
    model = CODI(model_args, training_args, lora_config)
    #if "llama" in model_args.model_name_or_path:
    #    model.codi.resize_token_embeddings(128261)
    # import pdb; pdb.set_trace()
    try:
        state_dict = load_file(os.path.join(model_args.ckpt_dir, "model.safetensors"))
    except Exception:
        state_dict = torch.load(os.path.join(model_args.ckpt_dir, "pytorch_model.bin"))
    
    # new_state_dict = { k.replace("coconut", "codi"): v for k, v in state_dict.items() }
    # torch.save(new_state_dict, "/scratch/prj/inf_multimodal_qa/scratch_tmp/transfer/pytorch_model.bin")
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = list(getattr(incompatible, "missing_keys", []))
    unexpected = list(getattr(incompatible, "unexpected_keys", []))
    if missing:
        logging.warning("Missing keys while loading checkpoint: %s", missing[:10])
    if unexpected:
        logging.warning("Unexpected keys while loading checkpoint: %s", unexpected[:10])
    model.decoder_restore_missing_keys = _resolve_decoder_restore_missing_keys(
        model_args=model_args,
        missing_keys=missing,
    )
    model.codi.tie_weights()
    
    tokenizer_path = model_args.model_name_or_path 
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        tokenizer_path,
        token=model_args.token,
        model_max_length=training_args.model_max_length,
        padding_side="left",
        use_fast=False,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        tokenizer.pad_token_id = model.pad_token_id
        if tokenizer.pad_token_id is None: # error handling
            tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids('[PAD]')

    device = "cuda"
    model = model.to('cuda')
    model.to(torch.bfloat16)
    # import pdb; pdb.set_trace()
    ######################
    #      dataset       #
    ######################
    logging.warning("Loading evaluation data")
    question_name = "question"
    answer_name = "answer"
    test_set = load_base_eval_records(data_args.data_name, project_root=PROJECT_ROOT)
    training_args.data_name = data_args.data_name
    special_evaluator = SpecialAnswerEvaluator.from_dataset_hint(data_args.data_name)
    answer_hidden_state_stats_enabled = bool(training_args.answer_hidden_state_stats)
    if (
        answer_hidden_state_stats_enabled
        and special_evaluator is not None
        and special_evaluator.llm_judge_available
    ):
        raise ValueError(
            "answer_hidden_state_stats does not support an available LLM judge because "
            "correct/error groups must use a deterministic evaluator."
        )
    if (
        answer_hidden_state_stats_enabled
        and training_args.answer_hidden_state_teacher_batch_size <= 0
    ):
        raise ValueError("answer_hidden_state_teacher_batch_size must be positive.")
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
    rollout_config = _resolve_inference_rollout_config(training_args)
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
    answer_hidden_examples: Optional[List[Dict[str, Any]]] = None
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

    if answer_hidden_state_stats_enabled:
        if training_args.latent_count_mode == "sentence":
            raw_answer_hidden_examples = [
                {
                    "question": question[idx],
                    "answer": raw_answers[idx],
                    "cot": sentence_targets[idx].source_text,
                    "steps": list(sentence_targets[idx].segments),
                }
                for idx in range(len(test_set))
            ]
        else:
            raw_answer_hidden_examples = test_set
        answer_hidden_examples = _build_answer_hidden_state_examples(raw_answer_hidden_examples)
        if len(answer_hidden_examples) != len(test_set):
            raise RuntimeError("Gold-CoT answer-state records do not align with the evaluation data.")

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
    
    question_data = []
    # import pdb; pdb.set_trace()
    for i in range(eval_step):
        start = i * data_args.batch_size
        end = min((i + 1) * data_args.batch_size, len(question))
        if i < eval_step - 1:
            batch = tokenizer(
                question[start:end],
                return_tensors="pt",
                padding="longest",
            )
        else:
            batch = tokenizer(
                question[start:end],
                return_tensors="pt",
                padding="longest",
            )
        
        if training_args.remove_eos:
            bot_tensor = torch.tensor([model.bot_id], dtype=torch.long).expand(batch["input_ids"].size(0), 1)
        else:
            bot_tensor = torch.tensor([tokenizer.eos_token_id, model.bot_id], dtype=torch.long).expand(batch["input_ids"].size(0), 2)
        batch["input_ids"] = torch.cat((batch["input_ids"], bot_tensor), dim=1)
        batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones_like(bot_tensor)), dim=1)
        batch['input_len'] = len(batch['input_ids'][0])
        question_data.append((batch, list(range(start, end))))

    model.eval()
    gen_kwargs = {
        "max_new_tokens": training_args.max_new_tokens,
        "temperature":0.1,
        "top_k": 40,
        "top_p": 0.95,
        "do_sample": True,
    }

    ans_pred_list = []
    result_records = []
    special_eval_results = []
    ans_pred_list_accu_at_n_passes = []
    attention_map_weights = []
    attention_to_latents_against_len_sum = []
    attention_to_latents_against_len_count = []
    #set_seed(42)
    gating_probs_sums = None
    len_cot = []
    model.eval()
    attn_to_latent_list = []
    if model_args.soft_weight:
        embedding_matrix = model.codi.get_base_model().model.embed_tokens.weight.data.to(model.codi.device)
        vocab_center = embedding_matrix.mean(dim=0)
    total_inference_time_seconds = 0.0
    
    for step, (batch, batch_indices) in enumerate(question_data):
        batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        batch_size = batch["input_ids"].size(0)
        generation_batch = _run_codi_generation_batch(
            model=model,
            tokenizer=tokenizer,
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            training_args=training_args,
            model_args=model_args,
            gen_kwargs=gen_kwargs,
            device_name=device,
            rollout_config=rollout_config,
            allow_per_sample_timing=(int(data_args.batch_size) == 1),
            collect_final_latent_states=answer_hidden_state_stats_enabled,
        )
        batch_prediction_texts = list(generation_batch["prediction_texts"])
        batch_prediction_lengths = list(generation_batch["prediction_lengths"])
        batch_latent_counts = list(generation_batch["latent_counts"])
        batch_inference_times = list(generation_batch["per_sample_inference_times"])
        total_inference_time_seconds += float(generation_batch["batch_inference_time_seconds"])
        answer_hidden_metrics = None
        if answer_hidden_state_stats_enabled:
            if answer_hidden_examples is None:
                raise RuntimeError("Gold-CoT answer-state examples were not initialized.")
            teacher_answer_states = _collect_teacher_answer_prefix_hidden_states(
                model=model,
                tokenizer=tokenizer,
                training_args=training_args,
                examples=[answer_hidden_examples[index] for index in batch_indices],
                device_name=device,
            )
            answer_hidden_metrics = _answer_hidden_state_metrics(
                generation_batch["final_latent_states"],
                teacher_answer_states,
            )

        for mini_step, decoded_pred in enumerate(batch_prediction_texts):
            len_cot.append(batch_prediction_lengths[mini_step])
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
                student_correct = bool(
                    compute_dataset_answer_accuracy(
                        data_args.data_name,
                        [answer_for_eval[global_idx]],
                        [prediction_for_log],
                    )
                )
            if do_print:
                print(f"Question {global_idx} Starts...")
                print(f"Q: {question[global_idx]}")
                print(decoded_pred)
                print(f"Question {global_idx} Ends")
                print(f"Prediction={prediction_for_log}; Groundtruth={answer[global_idx]}")
                print("")
            if special_evaluator is not None:
                student_correct = bool(special_eval_results[-1].final_correct)
            result_record = {
                "task_id": int(global_idx),
                "dataset_index": int(global_idx),
                "question": question[global_idx],
                "answer": answer[global_idx],
                "prediction_text": decoded_pred,
                "prediction_value": prediction_for_log,
                "student_correct": bool(student_correct),
                "latent_iterations_used": int(batch_latent_counts[mini_step]),
                "inference_time_seconds": batch_inference_times[mini_step],
            }
            if answer_hidden_metrics is not None:
                result_record.update(answer_hidden_metrics[mini_step])
            result_records.append(result_record)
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
                student_counts = [
                    int(batch_latent_counts[row_idx])
                    for row_idx in selected_rows
                ]
                eval_counts = [
                    int(batch_latent_counts[row_idx])
                    for row_idx in selected_rows
                ]
                selected_student_states = _collect_sentence_plot_student_states(
                    model=model,
                    input_ids=batch["input_ids"][selected_rows],
                    attention_mask=batch["attention_mask"][selected_rows],
                    training_args=training_args,
                    sentence_counts=student_counts,
                )
                student_step_texts = maybe_decode_student_step_texts(
                    training_args=training_args,
                    model=model,
                    tokenizer=tokenizer,
                    student_states=selected_student_states,
                )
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
        "records": result_records,
        "mean_inference_time_seconds": mean_inference_time_seconds,
    }
    if answer_hidden_state_stats_enabled:
        result_payload["answer_hidden_state_metrics"] = _summarize_answer_hidden_state_metrics(
            result_records
        )
    special_summary = None
    if special_evaluator is not None:
        special_summary = special_evaluator.summarize(special_eval_results).to_dict()
        result_payload["special_metrics"] = special_summary
        result_payload["special_results"] = [result.to_dict() for result in special_eval_results]
        accuracy = special_summary["final_accuracy"]
    else:
        accuracy = compute_accuracy(data_args.data_name, answer_for_eval, ans_pred_list)
    result_payload["accuracy"] = accuracy
    result_payload["final_accuracy"] = accuracy
    write_json(result_payload, str(result_json_path))
    if answer_hidden_state_stats_enabled:
        answer_hidden_summary = result_payload["answer_hidden_state_metrics"]
        all_metrics = answer_hidden_summary["all"]
        correct_metrics = answer_hidden_summary["correct"]
        wrong_metrics = answer_hidden_summary["wrong"]
        print(
            "answer hidden-state metrics: "
            f"all(n={all_metrics['count']}, mse={all_metrics['mean_student_final_to_teacher_answer_mse']}, "
            f"cos={all_metrics['mean_student_final_to_teacher_answer_cosine']}) | "
            f"correct(n={correct_metrics['count']}, mse={correct_metrics['mean_student_final_to_teacher_answer_mse']}, "
            f"cos={correct_metrics['mean_student_final_to_teacher_answer_cosine']}) | "
            f"wrong(n={wrong_metrics['count']}, mse={wrong_metrics['mean_student_final_to_teacher_answer_mse']}, "
            f"cos={wrong_metrics['mean_student_final_to_teacher_answer_cosine']})"
        )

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
        f"adapter: {model_args.adapter_name_or_path} | "
        f"{data_args.data_name} test accuracy: {100*accuracy:.2f}% | "
        f"mean inference time: {_format_seconds(mean_inference_time_seconds)} s | "
    )
    print(f"average length of COT: {sum(len_cot)/len(len_cot)}")
    # import pdb; pdb.set_trace()
    if model_args.save_ablation:
        save_jsonl_line(str(result_jsonl_path), {'model_name': '-'.join(model_args.ckpt_dir.split('/')[5:]), 'data_name': data_args.data_name, 'soft_weight': model_args.soft_weight, 'acc.': accuracy})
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
