# Modified from https://github.com/tatsu-lab/stanford_alpaca/blob/main/train.py
import logging
import os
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
from src.model import CODI, DataArguments, ModelArguments, TrainingArguments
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


def get_answer_token_position(tokens, answer_prompts):
    match_indices = (
        (tokens.unfold(0, len(answer_prompts[0]), 1) == answer_prompts[0])
        .all(dim=1)
        .nonzero(as_tuple=True)[0]
        .item()
    )
    return match_indices + len(answer_prompts[0])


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
) -> Dict:
    logging.warning("Tokenizing inputs... This may take some time...")
    sources_id = _tokenize_fn(sources, tokenizer, add_special_tokens=True)["input_ids"]
    cot_id = _tokenize_fn(targets, tokenizer, add_special_tokens=False)["input_ids"]
    answers_id = _tokenize_fn(answers, tokenizer, add_special_tokens=False)["input_ids"]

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
    kept_indices = []
    filtered_sources_id = []
    filtered_cot_id = []
    filtered_answers_id = []
    ref_input_ids = []
    dropped_by_sequence_limit = 0
    for index, (source_ids, cot_ids, answer_ids) in enumerate(zip(sources_id, cot_id, answers_id)):
        ref_ids = torch.cat([source_ids, cot_ids, answer_ids]).to(torch.long)
        if sequence_limit is not None and len(ref_ids) > sequence_limit:
            dropped_by_sequence_limit += 1
            continue
        kept_indices.append(index)
        filtered_sources_id.append(source_ids)
        filtered_cot_id.append(cot_ids)
        filtered_answers_id.append(answer_ids)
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

    answer_prompts = [
        torch.tensor(tokenizer.encode("The answer is:")),
        torch.tensor(tokenizer.encode("The next step result is:")),
    ]
    if answer_prompts[0][0] == tokenizer.bos_token_id:
        answer_prompts[0] = answer_prompts[0][1:]
        answer_prompts[1] = answer_prompts[1][1:]

    ref_answer_position = [get_answer_token_position(x, answer_prompts) for x in ref_input_ids]
    model_answer_position = [get_answer_token_position(x, answer_prompts) for x in answers_id]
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
        super().__init__()
        logging.warning("Formatting inputs...")

        self.data_name = data_name
        self.training_args = training_args
        questions, cots, answers = [], [], []
        task_ids, plot_cots, latent_counts = [], [], []

        # Legacy CODI/train.py overwrote every loaded dataset with a hard-coded GSM
        # JSON right before formatting. That likely kept old GSM experiments stable
        # against schema drift, but it also erased whichever dataset the caller
        # requested. This new entry point keeps loading and formatting separate so
        # new datasets such as MATH/PrOntoQA are not silently replaced by GSM.
        for num_iter, example in enumerate(raw_data):
            if training_args.exp_mode and num_iter > training_args.exp_data_num:
                break

            question = str(example["question"]).strip()
            if _is_numinamath_cot_name(data_name):
                question = neutralize_answer_markers(question)
            if "strategy" in data_name.lower() or "commonsense" in data_name.lower() or "prontoqa" in data_name.lower() or "math" in data_name.lower():
                question = question + "\n"

            cot, plot_cot, student_latent_count = _derive_reasoning_text(
                example,
                data_name,
                training_args,
            )
            if not cot.strip():
                continue

            answer_value = str(example["answer"]).strip().replace("####", "").strip()
            if _is_numinamath_cot_name(data_name):
                answer_value = clean_numinamath_answer_value(answer_value)
            if "icot" in data_name.lower():
                answer_value = answer_value.split(" ")[-1]
                if (
                    _should_filter_non_numeric_gsm_answer(data_name)
                    and (not answer_value or not answer_value[0].isdigit())
                ):
                    continue
            answer_text = _format_answer_text(answer_value)

            token_num = len(tokenizer.encode(question + " " + cot + " " + answer_text))
            if token_num > training_args.max_token_num:
                continue

            task_ids.append(num_iter)
            questions.append(question)
            cots.append(cot)
            plot_cots.append(plot_cot)
            answers.append(answer_text)
            latent_counts.append(int(student_latent_count))

        if training_args.exp_mode:
            task_ids = task_ids[: training_args.exp_data_num]
            questions = questions[: training_args.exp_data_num]
            cots = cots[: training_args.exp_data_num]
            plot_cots = plot_cots[: training_args.exp_data_num]
            answers = answers[: training_args.exp_data_num]
            latent_counts = latent_counts[: training_args.exp_data_num]

        logging.warning("%s data in total...", len(cots))
        self.data_dict = preprocess(questions, cots, answers, tokenizer, bot, eot, training_args)
        kept_indices = self.data_dict.pop("kept_indices")
        if len(kept_indices) != len(task_ids):
            task_ids = [task_ids[index] for index in kept_indices]
            questions = [questions[index] for index in kept_indices]
            cots = [cots[index] for index in kept_indices]
            plot_cots = [plot_cots[index] for index in kept_indices]
            answers = [answers[index] for index in kept_indices]
            latent_counts = [latent_counts[index] for index in kept_indices]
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
    if training_args.latent_count_mode not in {"fixed", "sentence"}:
        raise ValueError(
            f"latent_count_mode must be 'fixed' or 'sentence', got {training_args.latent_count_mode!r}."
        )
    if training_args.sentence_latent_cap is not None and training_args.sentence_latent_cap <= 0:
        raise ValueError("sentence_latent_cap must be a positive integer when provided.")
    validate_partitioned_training_configuration(
        training_args,
        script_name="train_external.py",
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
