import json
import logging
import os
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import TrainerCallback

from reasoning_geometry.external_eval import SpecialAnswerEvaluator
from src.eval_answer import (
    compute_dataset_answer_accuracy,
    extract_answer_payload,
    format_answer_text_for_display,
    prepare_answer_text_for_evaluation,
)
from reasoning_geometry.external_eval import (
    extract_math_answer_candidate,
    extract_prontoqa_answer_candidate,
)
from src.trajectory_teacher_chain import collect_teacher_chain_batch

def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(os.getcwd(), path))


def resolve_train_epoch_root(path: str) -> str:
    resolved = _resolve_path(path)
    base_name = os.path.basename(resolved)
    if base_name == "train_epoch":
        return resolved
    if base_name == "cache" and os.path.basename(os.path.dirname(resolved)) == "train_epoch":
        return os.path.dirname(resolved)
    return os.path.join(resolved, "train_epoch")


def _resolve_cache_dir(path: str) -> str:
    return os.path.join(resolve_train_epoch_root(path), "cache")


def _to_storage_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "float32":
        return torch.float32
    return torch.float16


def _decode_single_token(tokenizer, token_id: int) -> str:
    return tokenizer.decode(
        [int(token_id)],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

def format_trajectory_gold_answer_text(
    raw_answer: Any,
    *,
    data_name: str | None = None,
) -> str:
    return format_answer_text_for_display(raw_answer, data_name=data_name)


def _prepare_special_eval_input(
    evaluator: SpecialAnswerEvaluator,
    prediction_text: Any,
) -> str:
    raw_text = str(prediction_text)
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


def evaluate_trajectory_answer(
    data_name: str,
    gold_answer_value: Any,
    prediction_text: Any,
) -> tuple[Any, bool]:
    special_evaluator = SpecialAnswerEvaluator.from_dataset_hint(data_name)
    prediction_text = str(prediction_text)
    if special_evaluator is not None:
        eval_input = _prepare_special_eval_input(
            special_evaluator,
            prediction_text,
        )
        eval_result = special_evaluator.evaluate_response(
            eval_input,
            gold_answer_value,
        )
        prediction_value = (
            eval_result.extracted_answer
            or eval_result.normalized_prediction
            or extract_answer_payload(prediction_text, data_name=data_name)
        )
        return prediction_value, bool(eval_result.final_correct)

    eval_input = prepare_answer_text_for_evaluation(
        prediction_text,
        data_name=data_name,
    )
    prediction_value = extract_answer_payload(eval_input, data_name=data_name)
    is_correct = bool(
        compute_dataset_answer_accuracy(
            data_name,
            [gold_answer_value],
            [eval_input],
        )
        > 0.5
    )
    return prediction_value, is_correct


def _dist_ready() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _dist_rank() -> int:
    if not _dist_ready():
        return 0
    return torch.distributed.get_rank()


def _dist_world_size() -> int:
    if not _dist_ready():
        return 1
    return torch.distributed.get_world_size()


def _dist_barrier() -> None:
    if _dist_ready():
        torch.distributed.barrier()


class IndexedDataset(Dataset):
    def __init__(self, base_dataset: Dataset, indices: Sequence[int]):
        self.base_dataset = base_dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.base_dataset[self.indices[idx]]


class TrajectoryCacheCollector:
    def __init__(self, model, tokenizer, train_dataset, data_collator, training_args, data_args):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.data_collator = data_collator
        self.training_args = training_args
        self.data_args = data_args
        self.output_root = resolve_train_epoch_root(training_args.trajectory_plot_dir)
        self.cache_dir = _resolve_cache_dir(training_args.trajectory_plot_dir)
        self.plot_dir = os.path.join(self.output_root, "plots")
        self.storage_dtype = _to_storage_dtype(training_args.trajectory_plot_dtype)
        self.device = next(self.model.parameters()).device
        self.model_dtype = next(self.model.codi.parameters()).dtype
        self.rank = _dist_rank()
        self.world_size = _dist_world_size()
        self.is_main_process = self.rank == 0
        self.latent_iterations = (
            training_args.num_latent
            if training_args.trajectory_plot_latent_iterations < 0
            else training_args.trajectory_plot_latent_iterations
        )
        self.indices = self._select_indices()
        self.local_indices = self._select_local_indices(self.indices)
        self.manifest_path = os.path.join(self.cache_dir, "manifest.json")

        os.makedirs(self.cache_dir, exist_ok=True)
        _dist_barrier()
        if self.is_main_process:
            self._write_manifest()
        _dist_barrier()

    def _select_indices(self) -> List[int]:
        total = len(self.train_dataset)
        limit = self.training_args.trajectory_plot_max_tasks
        if limit is None or limit < 0 or limit >= total:
            return list(range(total))
        return list(range(limit))

    def _select_local_indices(self, indices: Sequence[int]) -> List[int]:
        if self.world_size <= 1:
            return list(indices)
        return list(indices[self.rank :: self.world_size])

    def _write_manifest(self):
        manifest = {
            "data_name": self.data_args.data_name,
            "cache_dir": self.cache_dir,
            "num_total_tasks": len(self.train_dataset),
            "num_cached_tasks": len(self.indices),
            "cached_dataset_indices": self.indices,
            "cached_task_ids": [
                int(self.train_dataset.metadata[idx]["task_id"])
                for idx in self.indices
            ],
            "latent_iterations": self.latent_iterations,
            "max_new_tokens": self.training_args.trajectory_plot_max_new_tokens,
            "trajectory_plot_dtype": self.training_args.trajectory_plot_dtype,
            "world_size": self.world_size,
            "epochs": [],
        }
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, "r", encoding="utf-8") as handle:
                old_manifest = json.load(handle)
            manifest["epochs"] = old_manifest.get("epochs", [])

        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)

    def _register_epoch(self, epoch_index: int, global_step: int, file_name: str):
        with open(self.manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)

        manifest["epochs"] = [
            entry
            for entry in manifest.get("epochs", [])
            if int(entry["epoch"]) != int(epoch_index)
        ]
        manifest["epochs"].append(
            {
                "epoch": int(epoch_index),
                "global_step": int(global_step),
                "file": file_name,
            }
        )
        manifest["epochs"] = sorted(
            manifest["epochs"],
            key=lambda entry: int(entry["epoch"]),
        )

        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)

    def cache_epoch(self, epoch_index: int, global_step: int):
        epoch_file = f"epoch_{int(epoch_index):04d}.pt"
        epoch_path = os.path.join(self.cache_dir, epoch_file)
        if self.world_size <= 1:
            logging.warning("Caching trajectories for epoch %s into %s", epoch_index, epoch_path)
            records = self._collect_records()
            payload = {
                "epoch": int(epoch_index),
                "global_step": int(global_step),
                "data_name": self.data_args.data_name,
                "latent_iterations": int(self.latent_iterations),
                "records": records,
            }
            torch.save(payload, epoch_path)
            self._register_epoch(epoch_index=epoch_index, global_step=global_step, file_name=epoch_file)
            return

        shard_dir = os.path.join(self.cache_dir, "_shards")
        os.makedirs(shard_dir, exist_ok=True)
        shard_path = os.path.join(
            shard_dir,
            f"epoch_{int(epoch_index):04d}.rank_{self.rank:04d}.pt",
        )
        logging.warning(
            "Caching trajectories for epoch %s on rank %s into %s",
            epoch_index,
            self.rank,
            shard_path,
        )
        shard_payload = {
            "epoch": int(epoch_index),
            "rank": int(self.rank),
            "global_step": int(global_step),
            "records": self._collect_records(),
        }
        torch.save(shard_payload, shard_path)

        _dist_barrier()
        if self.is_main_process:
            payload = {
                "epoch": int(epoch_index),
                "global_step": int(global_step),
                "data_name": self.data_args.data_name,
                "latent_iterations": int(self.latent_iterations),
                "records": self._merge_distributed_records(epoch_index=epoch_index, shard_dir=shard_dir),
            }
            torch.save(payload, epoch_path)
            self._register_epoch(epoch_index=epoch_index, global_step=global_step, file_name=epoch_file)
        _dist_barrier()

    def _merge_distributed_records(self, epoch_index: int, shard_dir: str) -> List[Dict[str, Any]]:
        order = {
            int(dataset_index): position
            for position, dataset_index in enumerate(self.indices)
        }
        records: List[Dict[str, Any]] = []
        for rank in range(self.world_size):
            shard_path = os.path.join(
                shard_dir,
                f"epoch_{int(epoch_index):04d}.rank_{rank:04d}.pt",
            )
            shard_payload = torch.load(shard_path, map_location="cpu")
            records.extend(shard_payload.get("records", []))
        return sorted(
            records,
            key=lambda record: order.get(
                int(record["dataset_index"]),
                int(record["dataset_index"]),
            ),
        )

    def _collect_records(self) -> List[Dict[str, Any]]:
        subset = IndexedDataset(self.train_dataset, self.local_indices)
        loader = DataLoader(
            subset,
            batch_size=max(1, self.training_args.trajectory_plot_batch_size),
            shuffle=False,
            collate_fn=self.data_collator,
        )
        records: List[Dict[str, Any]] = []

        was_training = self.model.training
        self.model.eval()

        offset = 0
        with torch.no_grad():
            for batch in loader:
                batch = {
                    key: value.to(self.device) if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
                batch_size = batch["encoder_input_ids"].size(0)
                metadata = [
                    self.train_dataset.metadata[self.local_indices[offset + idx]]
                    for idx in range(batch_size)
                ]
                offset += batch_size

                (
                    teacher_states,
                    teacher_token_ids,
                    teacher_token_texts,
                    teacher_point_texts,
                    teacher_point_modes,
                    teacher_display_texts,
                ) = self._collect_teacher(metadata)
                student_states, prediction_texts = self._collect_student(batch)

                for row_idx in range(batch_size):
                    meta = metadata[row_idx]
                    prediction_text = prediction_texts[row_idx]
                    gold_answer_value = meta.get("answer_value", meta["answer_text"])
                    gold_answer_text = format_trajectory_gold_answer_text(
                        gold_answer_value,
                        data_name=self.data_args.data_name,
                    )
                    pred_value, student_correct = evaluate_trajectory_answer(
                        self.data_args.data_name,
                        gold_answer_value,
                        prediction_text,
                    )
                    records.append(
                        {
                            "task_id": int(meta["task_id"]),
                            "dataset_index": int(meta["dataset_index"]),
                            "data_name": str(self.data_args.data_name),
                            "question": meta["question"],
                            "teacher_cot_text": teacher_display_texts[row_idx],
                            "answer_text": gold_answer_text,
                            "answer_value": gold_answer_value,
                            "student_prediction_text": prediction_text,
                            "student_prediction_value": pred_value,
                            "student_correct": student_correct,
                            "teacher_token_ids": teacher_token_ids[row_idx],
                            "teacher_token_texts": teacher_token_texts[row_idx],
                            "teacher_hidden_states": teacher_states[row_idx].to(self.storage_dtype).cpu(),
                            "teacher_point_texts": teacher_point_texts[row_idx],
                            "teacher_point_mode": teacher_point_modes[row_idx],
                            "student_hidden_states": student_states[row_idx].to(self.storage_dtype).cpu(),
                        }
                    )

        if was_training:
            self.model.train()

        return records

    def _collect_teacher(self, metadata: Sequence[Dict[str, Any]]):
        return collect_teacher_chain_batch(
            model=self.model,
            tokenizer=self.tokenizer,
            training_args=self.training_args,
            examples=metadata,
            device=self.device,
            data_name=self.data_args.data_name,
            question_max_length=256,
        )

    def _collect_student(self, batch: Dict[str, torch.Tensor]):
        outputs = self.model.codi(
            input_ids=batch["encoder_input_ids"],
            use_cache=True,
            output_hidden_states=True,
            past_key_values=None,
            attention_mask=batch["encoder_attention_mask"],
        )
        past_key_values = outputs.past_key_values
        latent_hidden = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
        hidden_steps = []
        latent_input = self.model.prj(latent_hidden) if self.training_args.use_prj else latent_hidden
        latent_input = latent_input.to(self.model_dtype)

        for _ in range(self.latent_iterations):
            outputs = self.model.codi(
                inputs_embeds=latent_input,
                use_cache=True,
                output_hidden_states=True,
                past_key_values=past_key_values,
            )
            past_key_values = outputs.past_key_values
            latent_hidden = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
            hidden_steps.append(latent_hidden.squeeze(1).detach())
            latent_input = self.model.prj(latent_hidden) if self.training_args.use_prj else latent_hidden
            latent_input = latent_input.to(self.model_dtype)

        if hidden_steps:
            student_states = torch.stack(hidden_steps, dim=1)
        else:
            student_states = latent_hidden.new_empty(
                latent_hidden.size(0),
                0,
                latent_hidden.size(-1),
            )
        prediction_texts = self._decode_student_predictions(
            past_key_values=past_key_values,
            batch_size=batch["encoder_input_ids"].size(0),
        )
        return student_states, prediction_texts

    def _decode_student_predictions(self, past_key_values, batch_size: int) -> List[str]:
        if self.training_args.remove_eos:
            eot_token_ids = [self.model.eot_id]
        else:
            eot_token_ids = [self.model.eot_id, self.tokenizer.eos_token_id]

        eot_tensor = torch.tensor(
            eot_token_ids,
            dtype=torch.long,
            device=self.device,
        )
        output = self.model.get_embd(self.model.codi, self.model.model_name)(eot_tensor).unsqueeze(0)
        output = output.expand(batch_size, -1, -1).to(self.model_dtype)

        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        pred_tokens = [[] for _ in range(batch_size)]

        for _ in range(self.training_args.trajectory_plot_max_new_tokens):
            out = self.model.codi(
                inputs_embeds=output,
                output_hidden_states=False,
                attention_mask=None,
                use_cache=True,
                output_attentions=False,
                past_key_values=past_key_values,
            )
            past_key_values = out.past_key_values
            logits = out.logits[:, -1, : self.model.codi.config.vocab_size - 1]

            if self.training_args.trajectory_plot_greedy:
                next_token_ids = torch.argmax(logits, dim=-1)
            else:
                probs = F.softmax(logits, dim=-1)
                next_token_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)

            for batch_idx in range(batch_size):
                if not finished[batch_idx]:
                    pred_tokens[batch_idx].append(int(next_token_ids[batch_idx].item()))
                    if next_token_ids[batch_idx] == self.tokenizer.eos_token_id:
                        finished[batch_idx] = True

            if finished.all():
                break

            output = self.model.get_embd(self.model.codi, self.model.model_name)(next_token_ids).unsqueeze(1)
            output = output.to(self.model_dtype)

        return [
            self.tokenizer.decode(tokens, skip_special_tokens=True)
            for tokens in pred_tokens
        ]


class TrajectoryCacheCallback(TrainerCallback):
    def __init__(self, collector: TrajectoryCacheCollector):
        self.collector = collector
        self.cached_epochs = set()

    def on_train_begin(self, args, state, control, **kwargs):
        if 0 not in self.cached_epochs:
            self.collector.cache_epoch(epoch_index=0, global_step=state.global_step or 0)
            self.cached_epochs.add(0)
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        if state.epoch is None:
            return control

        epoch_index = int(round(float(state.epoch)))
        if epoch_index in self.cached_epochs:
            return control

        self.collector.cache_epoch(epoch_index=epoch_index, global_step=state.global_step or 0)
        self.cached_epochs.add(epoch_index)
        return control
