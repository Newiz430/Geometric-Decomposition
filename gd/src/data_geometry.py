import itertools
import json
import logging
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
import transformers
from torch.utils.data import Dataset, Sampler

from reasoning_geometry import (
    build_bucketed_batches,
    build_canonical_reasoning_segments,
    bucket_indices_by_count,
)
from src.numinamath_formatting import (
    clean_numinamath_answer_value,
    neutralize_answer_markers,
    strip_numinamath_embedded_answer,
)


IGNORE_INDEX = -100
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_json(file_path: str):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def _should_filter_non_numeric_gsm_answer(data_name: str) -> bool:
    normalized_name = str(data_name).lower()
    basename = Path(normalized_name).name
    return normalized_name in {"icot", "icot-full"} or basename == "gsm_train.json"


def _tokenize_fn(
    strings: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    *,
    max_length: int = 256,
) -> Dict:
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=max_length,
            truncation=True,
            return_attention_mask=False,
        )
        for text in strings
    ]
    input_ids = [tokenized.input_ids[0] for tokenized in tokenized_list]
    input_ids_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item()
        for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=input_ids,
        input_ids_lens=input_ids_lens,
        labels_lens=input_ids_lens,
    )


def get_answer_token_position(tokens, answer_prompts):
    match_indices = (
        (tokens.unfold(0, len(answer_prompts[0]), 1) == answer_prompts[0])
        .all(dim=1)
        .nonzero(as_tuple=True)[0]
        .item()
    )
    return match_indices + len(answer_prompts[0])


def _is_numinamath_cot_name(data_name: str) -> bool:
    normalized = str(data_name).replace("\\", "/").lower().replace("-", "_")
    basename = normalized.rsplit("/", 1)[-1]
    stem = basename[:-5] if basename.endswith(".json") else basename
    return stem in {"numinamath", "numinamath_cot", "numinamath_cot_train"}


def load_raw_training_data(data_name: str):
    normalized_name = data_name.lower()
    explicit_path = Path(data_name).expanduser()
    if not explicit_path.is_absolute():
        repo_relative = (PROJECT_ROOT / explicit_path).resolve()
        if repo_relative.is_file():
            return read_json(str(repo_relative))
    if explicit_path.is_file():
        return read_json(str(explicit_path.resolve()))
    if _is_numinamath_cot_name(normalized_name):
        return read_json(
            str(
                PROJECT_ROOT
                / "artifacts"
                / "external_datasets"
                / "processed"
                / "numinamath_cot"
                / "numinamath_cot_train.json"
            )
        )
    if normalized_name == "math":
        return read_json(
            str(
                PROJECT_ROOT
                / "artifacts"
                / "external_datasets"
                / "processed"
                / "math"
                / "math_train.json"
            )
        )
    if normalized_name == "prontoqa":
        return read_json(
            str(
                PROJECT_ROOT
                / "artifacts"
                / "external_datasets"
                / "processed"
                / "prontoqa"
                / "prontoqa_train.json"
            )
        )
    if "strategy" in data_name:
        from datasets import load_dataset
        return load_dataset("zen-E/StrategyQA_CoT_GPT4o")["train"]
    if "commonsense" in data_name:
        from datasets import load_dataset
        return load_dataset("zen-E/CommonsenseQA-GPT4omini")["train"]

    raise NotImplementedError(
        f"Geometry train path does not know how to load data_name={data_name!r}. "
        "Pass a local JSON path or one of the supported dataset aliases "
        "('math', 'numinamath_cot', 'prontoqa', 'strategy', 'commonsense')."
    )



def _build_explain_step_groups(
    tokenized_segments,
    *,
    target_step_count: int,
    eos_token_id: int,
    pad_token_id: int,
    fill_shortfall_mode: str = "pad",
):
    if target_step_count <= 0:
        return [], []

    step_groups = [list(tokens) + [eos_token_id] for tokens in tokenized_segments if tokens]
    if len(step_groups) > target_step_count:
        kept = step_groups[: target_step_count - 1]
        merged = []
        for step in step_groups[target_step_count - 1 :]:
            if step and step[-1] == eos_token_id:
                merged.extend(step[:-1])
            else:
                merged.extend(step)
        merged.append(eos_token_id)
        step_groups = kept + [merged]
    elif len(step_groups) < target_step_count:
        shortfall = target_step_count - len(step_groups)
        if fill_shortfall_mode == "pad":
            filler_steps = [[pad_token_id]] * shortfall
        elif fill_shortfall_mode == "repeat_last":
            if step_groups:
                filler_steps = [list(step_groups[-1]) for _ in range(shortfall)]
            else:
                filler_steps = [[eos_token_id] for _ in range(shortfall)]
        else:
            raise ValueError(
                "fill_shortfall_mode must be either 'pad' or 'repeat_last'."
            )
        step_groups = step_groups + filler_steps

    step_lengths = [0 if step == [pad_token_id] else len(step) for step in step_groups]
    step_tensors = [torch.tensor(step, dtype=torch.long) for step in step_groups]
    return step_tensors, step_lengths


def _resolve_decoder_step_count(
    *,
    effective_count: int,
    decoder_slot_count: Optional[int],
) -> int:
    if decoder_slot_count is None:
        return effective_count + 1
    if decoder_slot_count < 0:
        raise ValueError("decoder_slot_count must be non-negative when provided.")
    return decoder_slot_count


def _decoder_uses_fixed_student_chain(model, training_args) -> bool:
    if not bool(getattr(getattr(model, "model_args", None), "use_decoder", False)):
        return False

    configured_num_latent = getattr(model, "num_latent", None)
    if configured_num_latent is None:
        return False

    latent_count_mode = str(
        getattr(training_args, "latent_count_mode", "fixed")
    ).lower()
    if latent_count_mode != "sentence":
        return True

    resolve_batch_num_latent = getattr(model, "_resolve_batch_num_latent", None)
    if resolve_batch_num_latent is None:
        return False

    probe_counts = torch.tensor(
        [0, max(1, int(configured_num_latent) + 1)],
        dtype=torch.long,
    )
    try:
        resolved_num_latent = int(resolve_batch_num_latent(probe_counts))
    except Exception:
        return False
    return resolved_num_latent == int(configured_num_latent)


def _cov_teacher_chain_mode(training_args) -> str | None:
    if not (
        bool(getattr(training_args, "cov_aux_enable", False))
        or bool(getattr(training_args, "tangent_enable", False))
    ):
        return None
    mode = str(getattr(training_args, "latent_count_mode", "fixed")).lower()
    if mode not in {"sentence", "fixed"}:
        raise ValueError(
            "Covariance/tangent training only supports latent_count_mode='sentence' "
            "or latent_count_mode='fixed'."
        )
    return mode


def _append_trailing_newline(segments: Sequence[str]) -> list[str]:
    return [
        segment if segment.endswith("\n") else segment + "\n"
        for segment in segments
    ]


def _format_cov_teacher_chain_example(
    *,
    reasoning_text: str,
    reasoning_steps,
    training_args,
    tokenizer,
) -> dict:
    teacher_chain_mode = _cov_teacher_chain_mode(training_args)
    include_last_step = bool(getattr(training_args, "include_last_cot", False))
    if teacher_chain_mode == "sentence":
        has_reasoning_steps = reasoning_steps is not None and len(reasoning_steps) > 0
        has_reasoning_text = bool(str(reasoning_text).strip())
        if not has_reasoning_steps and not has_reasoning_text:
            return {
                "segment_texts": [],
                "segment_token_ids": None,
                "effective_latent_count": 0,
                "segment_count": 0,
            }
        canonical = build_canonical_reasoning_segments(
            text=None if reasoning_steps is not None else reasoning_text,
            steps=reasoning_steps,
            latent_count_mode="sentence",
            fixed_latent_count=None,
            sentence_latent_cap=getattr(training_args, "sentence_latent_cap", None),
            include_last_step=include_last_step,
        )
        return {
            "segment_texts": _append_trailing_newline(canonical.segments),
            "segment_token_ids": None,
            "effective_latent_count": canonical.effective_latent_count,
            "segment_count": canonical.segment_count,
        }

    token_ids = tokenizer.encode(reasoning_text, add_special_tokens=False)
    if not include_last_step and token_ids:
        token_ids = token_ids[:-1]
    segment_token_ids = [[int(token_id)] for token_id in token_ids]
    return {
        "segment_texts": [],
        "segment_token_ids": segment_token_ids,
        "effective_latent_count": len(segment_token_ids),
        "segment_count": len(segment_token_ids),
    }


def format_geometry_example(example, data_name, training_args, tokenizer):
    question = str(example["question"]).strip()
    if _is_numinamath_cot_name(data_name):
        question = neutralize_answer_markers(question)
    question = question + ("\n" if not question.endswith("\n") else "")
    reasoning_steps = None

    if "prontoqa" in data_name:
        reasoning_steps = [
            str(step).strip()
            for step in example["steps"][:-1]
            if str(step).strip()
        ]
        reasoning_text = "\n".join(reasoning_steps)
        answer_value = str(example["answer"]).strip()
        answer_text = f"The answer is: {answer_value}"
    else:
        raw_reasoning = example.get("cot")
        if raw_reasoning is None:
            raw_steps = [
                str(step).strip()
                for step in example.get("steps", [])
                if str(step).strip()
            ]
            if raw_steps:
                reasoning_steps = raw_steps
                raw_reasoning = "\n".join(raw_steps)
            else:
                raw_reasoning = ""
        reasoning_text = str(raw_reasoning).strip()
        answer_value = str(example["answer"]).strip().replace("####", "").strip()
        if _is_numinamath_cot_name(data_name):
            answer_value = clean_numinamath_answer_value(answer_value)
        if "icot" in data_name and answer_value:
            answer_value = answer_value.split(" ")[-1]
            if (
                _should_filter_non_numeric_gsm_answer(data_name)
                and (not answer_value or not answer_value[0].isdigit())
            ):
                return None
        if answer_value.lower().startswith("the answer is:"):
            answer_text = answer_value
        else:
            answer_text = f"The answer is: {answer_value}"
        if _is_numinamath_cot_name(data_name):
            reasoning_text = strip_numinamath_embedded_answer(
                reasoning_text,
                answer_value,
            )

    if _cov_teacher_chain_mode(training_args) is not None:
        teacher_chain = _format_cov_teacher_chain_example(
            reasoning_text=reasoning_text,
            reasoning_steps=reasoning_steps,
            training_args=training_args,
            tokenizer=tokenizer,
        )
    else:
        canonical = build_canonical_reasoning_segments(
            text=None if reasoning_steps is not None else reasoning_text,
            steps=reasoning_steps,
            latent_count_mode=getattr(training_args, "latent_count_mode", "fixed"),
            fixed_latent_count=getattr(training_args, "num_latent", None),
            sentence_latent_cap=getattr(training_args, "sentence_latent_cap", None),
            include_last_step=getattr(training_args, "include_last_cot", False),
        )
        teacher_chain = {
            "segment_texts": _append_trailing_newline(canonical.segments),
            "segment_token_ids": None,
            "effective_latent_count": canonical.effective_latent_count,
            "segment_count": canonical.segment_count,
        }

    segment_texts = teacher_chain["segment_texts"]
    segment_token_ids = teacher_chain["segment_token_ids"]
    if not segment_texts and not segment_token_ids and teacher_chain["effective_latent_count"] != 0:
        return None

    if segment_token_ids is None:
        token_budget = len(tokenizer.encode(question + "".join(segment_texts) + answer_text))
    else:
        token_budget = (
            len(tokenizer.encode(question))
            + sum(len(segment) for segment in segment_token_ids)
            + len(tokenizer.encode(answer_text))
        )
    if token_budget > training_args.max_token_num:
        return None

    return {
        "question": question,
        "segment_texts": segment_texts,
        "segment_token_ids": segment_token_ids,
        "cot": reasoning_text,
        "plot_cot": reasoning_text,
        "answer": answer_text,
        "answer_value": answer_value,
        "effective_latent_count": teacher_chain["effective_latent_count"],
        "segment_count": teacher_chain["segment_count"],
    }


def preprocess_geometry(
    examples: Sequence[Dict],
    tokenizer: transformers.PreTrainedTokenizer,
    bot_id: int,
    eot_id: int,
    training_args,
    decoder_slot_count: Optional[int] = None,
    decoder_slot_fill_shortfall_mode: str = "pad",
) -> Dict:
    questions = [example["question"] for example in examples]
    sources_id = _tokenize_fn(questions, tokenizer)["input_ids"]

    segment_tokenized = []
    geometry_segment_lengths = []
    geometry_effective_latent_count = []
    geometry_total_segment_count = []
    explain_step_ids = []
    explain_step_lengths = []
    for example in examples:
        if example.get("segment_token_ids") is not None:
            tokenized_segments = [
                list(map(int, segment))
                for segment in example["segment_token_ids"]
            ]
        else:
            tokenized_segments = [
                tokenizer.encode(segment, add_special_tokens=False)
                for segment in example["segment_texts"]
            ]
        segment_tokenized.append(tokenized_segments)
        effective_count = min(example["effective_latent_count"], len(tokenized_segments))
        geometry_segment_lengths.append(
            [len(segment) for segment in tokenized_segments[:effective_count]]
        )
        geometry_effective_latent_count.append(effective_count)
        geometry_total_segment_count.append(example["segment_count"])
        explain_steps, explain_lengths = _build_explain_step_groups(
            tokenized_segments,
            target_step_count=_resolve_decoder_step_count(
                effective_count=effective_count,
                decoder_slot_count=decoder_slot_count,
            ),
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            fill_shortfall_mode=decoder_slot_fill_shortfall_mode,
        )
        explain_step_ids.append(explain_steps)
        explain_step_lengths.append(explain_lengths)

    cot_id = [
        torch.tensor(list(itertools.chain.from_iterable(segments)), dtype=torch.long)
        for segments in segment_tokenized
    ]
    answers_id = _tokenize_fn([example["answer"] for example in examples], tokenizer)[
        "input_ids"
    ]

    if not training_args.remove_eos:
        sources_id = [
            torch.tensor(sequence.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long)
            for sequence in sources_id
        ]
        cot_id = [
            torch.tensor(sequence.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long)
            if len(sequence) > 0
            else torch.tensor([tokenizer.eos_token_id], dtype=torch.long)
            for sequence in cot_id
        ]
    answers_id = [
        torch.tensor(sequence.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long)
        for sequence in answers_id
    ]

    if len(answers_id) > 0 and len(answers_id[0]) > 0 and answers_id[0][0] == tokenizer.bos_token_id:
        answers_id = [sequence[1:] for sequence in answers_id]

    ref_input_ids = [
        torch.cat([source, cot, answer]).to(torch.long)
        for source, cot, answer in zip(sources_id, cot_id, answers_id)
    ]
    ref_labels = []
    for ref_tokens, source_tokens in zip(ref_input_ids, sources_id):
        labels = ref_tokens.clone()
        labels[: len(source_tokens)] = IGNORE_INDEX
        ref_labels.append(labels)

    encoder_input_ids = [
        torch.tensor(sequence.numpy().tolist() + [bot_id], dtype=torch.long)
        for sequence in sources_id
    ]
    if training_args.remove_eos:
        decoder_input_ids = [
            torch.tensor([eot_id] + sequence.numpy().tolist(), dtype=torch.long)
            for sequence in answers_id
        ]
    else:
        decoder_input_ids = [
            torch.tensor([eot_id, tokenizer.eos_token_id] + sequence.numpy().tolist(), dtype=torch.long)
            for sequence in answers_id
        ]

    answer_prompts = [
        torch.tensor(tokenizer.encode("The answer is:")),
        torch.tensor(tokenizer.encode("The next step result is:")),
    ]
    if answer_prompts[0][0] == tokenizer.bos_token_id:
        answer_prompts[0] = answer_prompts[0][1:]
        answer_prompts[1] = answer_prompts[1][1:]

    ref_answer_position = [
        get_answer_token_position(tokens, answer_prompts) for tokens in ref_input_ids
    ]
    model_answer_position = [
        get_answer_token_position(tokens, answer_prompts) for tokens in decoder_input_ids
    ]

    return dict(
        encoder_input_ids=encoder_input_ids,
        decoder_input_ids=decoder_input_ids,
        ref_input_ids=ref_input_ids,
        labels=decoder_input_ids,
        ref_answer_position=ref_answer_position,
        model_answer_position=model_answer_position,
        ref_eos_position=[len(sequence) - 1 for sequence in ref_input_ids],
        model_eos_position=[len(sequence) - 1 for sequence in decoder_input_ids],
        ref_labels=ref_labels,
        ref_question_length=[len(sequence) for sequence in sources_id],
        geometry_segment_lengths=geometry_segment_lengths,
        geometry_effective_latent_count=geometry_effective_latent_count,
        geometry_total_segment_count=geometry_total_segment_count,
        explain_step_ids=explain_step_ids,
        explain_step_lengths=explain_step_lengths,
    )


class GeometrySupervisedDataset(Dataset):
    def __init__(
        self,
        data_name,
        raw_data,
        tokenizer,
        bot,
        eot,
        training_args,
        decoder_slot_count: Optional[int] = None,
        decoder_slot_fill_shortfall_mode: str = "pad",
    ):
        super().__init__()
        logging.warning("Formatting geometry inputs...")
        formatted_examples = []
        for num_iter, example in enumerate(raw_data):
            if training_args.exp_mode and num_iter > training_args.exp_data_num:
                break
            formatted = format_geometry_example(
                example,
                data_name=data_name,
                training_args=training_args,
                tokenizer=tokenizer,
            )
            if formatted is None:
                continue
            formatted_examples.append(formatted)

        if training_args.exp_mode:
            formatted_examples = formatted_examples[: training_args.exp_data_num]
        logging.warning("Tokenizing geometry inputs... This may take some time...")
        self.data_dict = preprocess_geometry(
            formatted_examples,
            tokenizer,
            bot,
            eot,
            training_args,
            decoder_slot_count=decoder_slot_count,
            decoder_slot_fill_shortfall_mode=decoder_slot_fill_shortfall_mode,
        )
        self.keys = list(self.data_dict.keys())
        self.latent_counts = list(self.data_dict["geometry_effective_latent_count"])
        self.curriculum_lengths = [
            int(example["segment_count"]) for example in formatted_examples
        ]
        self.metadata = []
        for dataset_index, example in enumerate(formatted_examples):
            self.metadata.append(
                {
                    "task_id": dataset_index,
                    "dataset_index": dataset_index,
                    "question": example["question"],
                    "cot": example["cot"],
                    "plot_cot": example["plot_cot"],
                    "answer_text": example["answer"],
                    "answer_value": example["answer_value"],
                    "effective_latent_count": int(example["effective_latent_count"]),
                    "segment_count": int(example["segment_count"]),
                }
            )

    def __len__(self) -> int:
        return len(self.data_dict["encoder_input_ids"])

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        item = {key: self.data_dict[key][i] for key in self.keys}
        item["task_id"] = self.metadata[i]["task_id"]
        return item


@dataclass
class DataCollatorForGeometrySupervisedDataset(object):
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        (
            encoder_input_ids,
            decoder_input_ids,
            ref_input_ids,
            labels,
            ref_answer_position,
            model_answer_position,
            ref_labels,
            ref_question_length,
            geometry_segment_lengths,
            geometry_effective_latent_count,
            geometry_total_segment_count,
            explain_step_ids,
            explain_step_lengths,
            task_ids,
        ) = tuple(
            [instance[key] for instance in instances]
            for key in (
                "encoder_input_ids",
                "decoder_input_ids",
                "ref_input_ids",
                "labels",
                "ref_answer_position",
                "model_answer_position",
                "ref_labels",
                "ref_question_length",
                "geometry_segment_lengths",
                "geometry_effective_latent_count",
                "geometry_total_segment_count",
                "explain_step_ids",
                "explain_step_lengths",
                "task_id",
            )
        )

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

        max_segments = max((len(lengths) for lengths in geometry_segment_lengths), default=0)
        geometry_segment_lengths_tensor = torch.zeros(
            (len(geometry_segment_lengths), max_segments),
            dtype=torch.long,
        )
        geometry_segment_mask = torch.zeros(
            (len(geometry_segment_lengths), max_segments),
            dtype=torch.bool,
        )
        for batch_idx, lengths in enumerate(geometry_segment_lengths):
            if len(lengths) == 0:
                continue
            geometry_segment_lengths_tensor[batch_idx, : len(lengths)] = torch.tensor(
                lengths,
                dtype=torch.long,
            )
            geometry_segment_mask[batch_idx, : len(lengths)] = True

        max_explain_steps = max((len(steps) for steps in explain_step_ids), default=0)
        max_explain_tokens = max(
            (len(step) for steps in explain_step_ids for step in steps),
            default=0,
        )
        explain_step_ids_tensor = torch.full(
            (len(explain_step_ids), max_explain_steps, max_explain_tokens),
            fill_value=self.tokenizer.pad_token_id,
            dtype=torch.long,
        )
        explain_step_mask = torch.zeros(
            (len(explain_step_ids), max_explain_steps),
            dtype=torch.bool,
        )
        for batch_idx, (steps, lengths) in enumerate(zip(explain_step_ids, explain_step_lengths)):
            for step_idx, (step_tensor, step_length) in enumerate(zip(steps, lengths)):
                if step_tensor.numel() > 0:
                    explain_step_ids_tensor[
                        batch_idx,
                        step_idx,
                        : step_tensor.numel(),
                    ] = step_tensor
                if step_length > 0:
                    explain_step_mask[batch_idx, step_idx] = True

        return dict(
            encoder_input_ids=encoder_input_ids,
            decoder_input_ids=decoder_input_ids,
            ref_input_ids=ref_input_ids,
            labels=labels,
            encoder_attention_mask=encoder_input_ids.ne(self.tokenizer.pad_token_id),
            ref_answer_position=torch.tensor(ref_answer_position, dtype=torch.long),
            model_answer_position=torch.tensor(model_answer_position, dtype=torch.long),
            ref_attention_mask=ref_input_ids.ne(self.tokenizer.pad_token_id),
            ref_labels=ref_labels,
            ref_question_length=torch.tensor(ref_question_length, dtype=torch.long),
            geometry_segment_lengths=geometry_segment_lengths_tensor,
            geometry_segment_mask=geometry_segment_mask,
            geometry_effective_latent_count=torch.tensor(
                geometry_effective_latent_count,
                dtype=torch.long,
            ),
            geometry_total_segment_count=torch.tensor(
                geometry_total_segment_count,
                dtype=torch.long,
            ),
            explain_step_ids=explain_step_ids_tensor,
            explain_step_mask=explain_step_mask,
            task_id=torch.tensor(task_ids, dtype=torch.long),
        )


class DistributedBucketedBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        counts: Sequence[int],
        batch_size: int,
        *,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
        curriculum_lengths: Sequence[int] | None = None,
        curriculum_shuffle_ties: bool = True,
    ) -> None:
        self.counts = list(counts)
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.curriculum_lengths = (
            None if curriculum_lengths is None else list(curriculum_lengths)
        )
        self.curriculum_shuffle_ties = curriculum_shuffle_ties
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_batches(self, *, shuffle: bool, seed: int):
        return build_bucketed_batches(
            self.counts,
            self.batch_size,
            shuffle=shuffle,
            seed=seed,
            drop_last=self.drop_last,
            curriculum_lengths=self.curriculum_lengths,
            curriculum_shuffle_ties=self.curriculum_shuffle_ties,
        )

    def _tail_pad_batches(self, batches: list[list[int]], target: int) -> list[list[int]]:
        if not batches or target <= len(batches):
            return batches
        if self.curriculum_lengths is None:
            return batches + batches[: target - len(batches)]
        pad_count = target - len(batches)
        tail_window = batches[
            max(0, len(batches) - min(pad_count, len(batches))) :
        ]
        if not tail_window:
            tail_window = batches[-1:]
        padded = list(batches)
        while len(padded) < target:
            for batch in tail_window:
                if len(padded) >= target:
                    break
                padded.append(batch)
        return padded

    def _drop_last_batches(self, batches: list[list[int]]) -> list[list[int]]:
        usable = (len(batches) // self.num_replicas) * self.num_replicas
        if usable >= len(batches) or self.curriculum_lengths is None:
            return batches[:usable]
        drop_count = len(batches) - usable
        drop_start = (
            len(batches)
            - drop_count
            - ((self.epoch * drop_count) % len(batches))
        ) % len(batches)
        drop_positions = {
            (drop_start + offset) % len(batches) for offset in range(drop_count)
        }
        return [
            batch for batch_index, batch in enumerate(batches)
            if batch_index not in drop_positions
        ]

    def __iter__(self):
        batches = self._build_batches(
            shuffle=self.shuffle,
            seed=self.seed + self.epoch,
        )
        if self.num_replicas == 1:
            return iter(batches)

        if self.drop_last:
            batches = self._drop_last_batches(batches)
        else:
            target = math.ceil(len(batches) / self.num_replicas) * self.num_replicas
            batches = self._tail_pad_batches(batches, target)

        return iter(batches[self.rank :: self.num_replicas])

    def __len__(self) -> int:
        batches = self._build_batches(shuffle=False, seed=self.seed)
        if self.num_replicas == 1:
            return len(batches)
        if self.drop_last:
            return len(batches) // self.num_replicas
        return math.ceil(len(batches) / self.num_replicas)


class AlignedDistributedBucketedBatchSampler(Sampler[list[int]]):
    """Keep each global DDP step within one latent-count bucket."""

    def __init__(
        self,
        counts: Sequence[int],
        batch_size: int,
        *,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
        curriculum_lengths: Sequence[int] | None = None,
        curriculum_shuffle_ties: bool = True,
    ) -> None:
        self.counts = list(counts)
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.curriculum_lengths = (
            None if curriculum_lengths is None else list(curriculum_lengths)
        )
        self.curriculum_shuffle_ties = curriculum_shuffle_ties
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _ordered_bucket_indices(
        self,
        bucket_indices: list[int],
        *,
        shuffle: bool,
        rng: random.Random,
    ) -> list[int]:
        if self.curriculum_lengths is not None:
            ordered_bucket_indices: list[int] = []
            curriculum_value_to_indices: dict[int, list[int]] = {}
            for index in bucket_indices:
                curriculum_value_to_indices.setdefault(
                    int(self.curriculum_lengths[index]),
                    [],
                ).append(index)
            for curriculum_value in sorted(curriculum_value_to_indices):
                tied_indices = list(curriculum_value_to_indices[curriculum_value])
                if shuffle and self.curriculum_shuffle_ties:
                    rng.shuffle(tied_indices)
                ordered_bucket_indices.extend(tied_indices)
            return ordered_bucket_indices
        if shuffle:
            bucket_indices = list(bucket_indices)
            rng.shuffle(bucket_indices)
        return list(bucket_indices)

    def _build_bucket_batches(
        self,
        *,
        shuffle: bool,
        seed: int,
    ) -> list[list[list[int]]]:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.curriculum_lengths is not None and len(self.curriculum_lengths) != len(
            self.counts
        ):
            raise ValueError("curriculum_lengths must match counts length.")

        rng = random.Random(seed)
        grouped_batches: list[list[list[int]]] = []
        buckets = bucket_indices_by_count(self.counts)
        for count in sorted(buckets):
            bucket_indices = self._ordered_bucket_indices(
                buckets[count],
                shuffle=shuffle,
                rng=rng,
            )
            bucket_batches: list[list[int]] = []
            for start in range(0, len(bucket_indices), self.batch_size):
                batch = bucket_indices[start : start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                bucket_batches.append(batch)
            if not bucket_batches:
                continue
            if self.num_replicas == 1:
                grouped_batches.extend([[batch] for batch in bucket_batches])
                continue
            if self.drop_last:
                usable = (len(bucket_batches) // self.num_replicas) * self.num_replicas
                bucket_batches = bucket_batches[:usable]
            else:
                target = (
                    math.ceil(len(bucket_batches) / self.num_replicas)
                    * self.num_replicas
                )
                bucket_batches = self._tail_pad_bucket_batches(
                    bucket_batches,
                    target,
                )
            for start in range(0, len(bucket_batches), self.num_replicas):
                group = bucket_batches[start : start + self.num_replicas]
                if len(group) == self.num_replicas:
                    grouped_batches.append(group)
        if shuffle and self.curriculum_lengths is None:
            rng.shuffle(grouped_batches)
        return grouped_batches

    def _tail_pad_bucket_batches(
        self,
        batches: list[list[int]],
        target: int,
    ) -> list[list[int]]:
        if not batches or target <= len(batches):
            return batches
        pad_count = target - len(batches)
        tail_window = batches[max(0, len(batches) - min(pad_count, len(batches))) :]
        if not tail_window:
            tail_window = batches[-1:]
        padded = list(batches)
        while len(padded) < target:
            for batch in tail_window:
                if len(padded) >= target:
                    break
                padded.append(list(batch))
        return padded

    def __iter__(self):
        grouped_batches = self._build_bucket_batches(
            shuffle=self.shuffle,
            seed=self.seed + self.epoch,
        )
        if self.num_replicas == 1:
            return iter([group[0] for group in grouped_batches])
        return iter([group[self.rank] for group in grouped_batches])

    def __len__(self) -> int:
        return len(
            self._build_bucket_batches(
                shuffle=False,
                seed=self.seed,
            )
        )


class AlignedBucketedBatchSampler(Sampler[list[int]]):
    """Build a global batch from one latent-count bucket before DDP sharding."""

    def __init__(
        self,
        counts: Sequence[int],
        batch_size: int,
        *,
        num_replicas: int = 1,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
        curriculum_lengths: Sequence[int] | None = None,
        curriculum_shuffle_ties: bool = True,
    ) -> None:
        self.batch_size = int(batch_size) * int(num_replicas)
        self._distributed_sampler = AlignedDistributedBucketedBatchSampler(
            counts,
            batch_size=batch_size,
            num_replicas=num_replicas,
            rank=0,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
            curriculum_lengths=curriculum_lengths,
            curriculum_shuffle_ties=curriculum_shuffle_ties,
        )

    def set_epoch(self, epoch: int) -> None:
        self._distributed_sampler.set_epoch(epoch)

    def _grouped_batches(
        self,
        *,
        shuffle: bool,
        seed: int,
    ) -> list[list[list[int]]]:
        return self._distributed_sampler._build_bucket_batches(  # noqa: SLF001
            shuffle=shuffle,
            seed=seed,
        )

    def __iter__(self):
        grouped_batches = self._grouped_batches(
            shuffle=self._distributed_sampler.shuffle,
            seed=self._distributed_sampler.seed + self._distributed_sampler.epoch,
        )
        return iter(
            [
                list(itertools.chain.from_iterable(group))
                for group in grouped_batches
            ]
        )

    def __len__(self) -> int:
        return len(
            self._grouped_batches(
                shuffle=False,
                seed=self._distributed_sampler.seed,
            )
        )


class OriginalStepAlignedDistributedBucketedBatchSampler(Sampler[list[int]]):
    """Match original step budget while keeping same-step buckets aligned across ranks."""

    def __init__(
        self,
        counts: Sequence[int],
        batch_size: int,
        *,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
        curriculum_lengths: Sequence[int] | None = None,
        curriculum_shuffle_ties: bool = True,
    ) -> None:
        self.counts = list(counts)
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.curriculum_lengths = (
            None if curriculum_lengths is None else list(curriculum_lengths)
        )
        self.curriculum_shuffle_ties = curriculum_shuffle_ties
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_aligned_groups(
        self,
        *,
        shuffle: bool,
        seed: int,
    ) -> list[list[list[int]]]:
        helper = AlignedDistributedBucketedBatchSampler(
            self.counts,
            batch_size=self.batch_size,
            num_replicas=self.num_replicas,
            rank=0,
            shuffle=self.shuffle,
            seed=self.seed,
            drop_last=self.drop_last,
            curriculum_lengths=self.curriculum_lengths,
            curriculum_shuffle_ties=self.curriculum_shuffle_ties,
        )
        helper.set_epoch(self.epoch)
        return helper._build_bucket_batches(  # noqa: SLF001
            shuffle=shuffle,
            seed=seed,
        )

    def _baseline_local_length(self) -> int:
        baseline_sampler = DistributedBucketedBatchSampler(
            self.counts,
            batch_size=self.batch_size,
            num_replicas=self.num_replicas,
            rank=self.rank,
            shuffle=False,
            seed=self.seed,
            drop_last=self.drop_last,
            curriculum_lengths=self.curriculum_lengths,
            curriculum_shuffle_ties=self.curriculum_shuffle_ties,
        )
        return len(baseline_sampler)

    def _target_effective_steps(self) -> int:
        baseline_local_length = self._baseline_local_length()
        if self.num_replicas == 1:
            return baseline_local_length
        if self.drop_last:
            return baseline_local_length // self.num_replicas
        return math.ceil(baseline_local_length / self.num_replicas)

    def _tail_pad_groups(
        self,
        groups: list[list[list[int]]],
        target: int,
    ) -> list[list[list[int]]]:
        if not groups or target <= len(groups):
            return groups
        pad_count = target - len(groups)
        tail_window = groups[max(0, len(groups) - min(pad_count, len(groups))) :]
        if not tail_window:
            tail_window = groups[-1:]
        padded = list(groups)
        while len(padded) < target:
            for group in tail_window:
                if len(padded) >= target:
                    break
                padded.append([list(batch) for batch in group])
        return padded

    def _selected_groups(
        self,
        *,
        shuffle: bool,
        seed: int,
    ) -> list[list[list[int]]]:
        groups = self._build_aligned_groups(
            shuffle=shuffle,
            seed=seed,
        )
        target_effective_steps = self._target_effective_steps()
        if target_effective_steps <= 0:
            return []
        groups = self._tail_pad_groups(groups, target_effective_steps)
        return groups[:target_effective_steps]

    def _pad_local_batch(self, batch: Sequence[int]) -> list[int]:
        batch = list(batch)
        if len(batch) >= self.batch_size:
            return batch
        if not batch:
            raise ValueError("Aligned bucket sampler produced an empty batch.")
        padded = list(batch)
        cursor = 0
        while len(padded) < self.batch_size:
            padded.append(batch[cursor % len(batch)])
            cursor += 1
        return padded

    def __iter__(self):
        groups = self._selected_groups(
            shuffle=self.shuffle,
            seed=self.seed + self.epoch,
        )
        if self.num_replicas == 1:
            return iter(
                [self._pad_local_batch(group[0]) for group in groups]
            )

        repeated_batches: list[list[int]] = []
        for group in groups:
            local_batch = self._pad_local_batch(group[self.rank])
            for _ in range(self.num_replicas):
                repeated_batches.append(list(local_batch))
        return iter(repeated_batches)

    def __len__(self) -> int:
        target_effective_steps = self._target_effective_steps()
        if self.num_replicas == 1:
            return target_effective_steps
        return target_effective_steps * self.num_replicas


def make_supervised_geometry_data_module(model, tokenizer, data_args, training_args) -> Dict:
    raw_data = load_raw_training_data(data_args.data_name)
    decoder_slot_count = None
    decoder_slot_fill_shortfall_mode = "pad"
    if _decoder_uses_fixed_student_chain(model, training_args):
        decoder_slot_count = int(model.num_latent) + 1
        decoder_slot_fill_shortfall_mode = "repeat_last"
    train_dataset = GeometrySupervisedDataset(
        data_name=data_args.data_name,
        raw_data=raw_data,
        tokenizer=tokenizer,
        bot=model.bot_id,
        eot=model.eot_id,
        training_args=training_args,
        decoder_slot_count=decoder_slot_count,
        decoder_slot_fill_shortfall_mode=decoder_slot_fill_shortfall_mode,
    )
    data_collator = DataCollatorForGeometrySupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
