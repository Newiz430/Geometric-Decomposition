import logging
import os
import sys
from dataclasses import dataclass, field
from itertools import islice
from math import ceil
from pathlib import Path

import transformers
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_geometry import (
    DataCollatorForGeometrySupervisedDataset,
    DistributedBucketedBatchSampler,
    GeometrySupervisedDataset,
    OriginalStepAlignedDistributedBucketedBatchSampler,
    _decoder_uses_fixed_student_chain,
    load_raw_training_data,
)
from src.distributed_runtime import validate_partitioned_training_configuration
from src.model_speckl import (
    CODISpeckl,
    DataArguments,
    ModelArguments,
    SpecklTrainingArguments,
)
from src.step_diagnostics import write_task_metadata_jsonl
from src.trajectory_cache import TrajectoryCacheCallback, TrajectoryCacheCollector

try:
    from train_geometry import GeometryTrainer, build_lora_config
except ImportError:
    from gd.train_geometry import GeometryTrainer, build_lora_config


@dataclass
class TrainingArguments(SpecklTrainingArguments):
    train_data_fraction: float = field(
        default=1.0,
        metadata={
            "help": "Use the first fraction of raw training examples before formatting/token filtering. Must be in (0, 1]."
        },
    )
    speckl_main_only_enable: bool = field(
        default=False,
        metadata={
            "help": "Use only the main-axis term of the Spectrum-KL auxiliary."
        },
    )
    speckl_residual_only_enable: bool = field(
        default=False,
        metadata={
            "help": "Use only the residual-spectrum term of the Spectrum-KL auxiliary."
        },
    )


class CODISpecklTest(CODISpeckl):
    def __init__(self, model_args, training_args, lora_config):
        self.speckl_main_only_enable = bool(
            getattr(training_args, "speckl_main_only_enable", False)
        )
        self.speckl_residual_only_enable = bool(
            getattr(training_args, "speckl_residual_only_enable", False)
        )
        super().__init__(model_args, training_args, lora_config)

    def _validate_speckl_config(self) -> None:
        super()._validate_speckl_config()
        if self.speckl_main_only_enable and self.speckl_residual_only_enable:
            raise ValueError(
                "train_speckl_test.py does not allow speckl_main_only_enable "
                "and speckl_residual_only_enable to be enabled together."
            )

    def _resolve_ablation_loss(self, cov_stats, weighted_key, raw_key):
        active_loss = cov_stats.get(weighted_key, cov_stats[raw_key])
        valid_count = cov_stats.get("cov_valid_sample_count")
        if valid_count is not None and torch.is_tensor(valid_count):
            if bool((valid_count.detach() <= 0).item()):
                return cov_stats["cov_aux_loss"] * 0.0
        return active_loss

    def _finalize_cov_stats(
        self,
        cov_stats,
        *,
        step,
        total_steps,
    ):
        cov_stats = super()._finalize_cov_stats(
            cov_stats,
            step=step,
            total_steps=total_steps,
        )
        runtime = cov_stats.get("cov_runtime_diagnostics")
        factor = cov_stats["cov_aux_factor_effective"]
        if self.speckl_main_only_enable:
            active_loss = self._resolve_ablation_loss(
                cov_stats,
                "cov_speckl_main_loss_weighted_mean",
                "cov_speckl_main_loss_mean",
            )
            cov_stats["cov_aux_loss"] = active_loss
            cov_stats["cov_aux_contribution"] = active_loss * factor
            cov_stats["cov_speckl_main_contribution"] = cov_stats[
                "cov_aux_contribution"
            ]
            cov_stats["cov_speckl_residual_contribution"] = active_loss.new_zeros(())
            cov_stats["cov_speckl_total_contribution"] = cov_stats["cov_aux_contribution"]
            if isinstance(runtime, dict):
                runtime["speckl_ablation_mode"] = "main_only"
                runtime["speckl_main_contribution"] = float(
                    cov_stats["cov_speckl_main_contribution"].detach().cpu()
                )
                runtime["speckl_residual_contribution"] = 0.0
                runtime["speckl_total_loss_raw"] = float(
                    cov_stats["cov_speckl_main_loss_mean"].detach().cpu()
                )
                runtime["speckl_total_loss_weighted"] = float(active_loss.detach().cpu())
                runtime["speckl_total_contribution"] = float(
                    cov_stats["cov_aux_contribution"].detach().cpu()
                )
        elif self.speckl_residual_only_enable:
            active_loss = self._resolve_ablation_loss(
                cov_stats,
                "cov_speckl_residual_loss_weighted_mean",
                "cov_speckl_residual_loss_mean",
            )
            cov_stats["cov_aux_loss"] = active_loss
            cov_stats["cov_aux_contribution"] = active_loss * factor
            cov_stats["cov_speckl_main_contribution"] = active_loss.new_zeros(())
            cov_stats["cov_speckl_residual_contribution"] = cov_stats[
                "cov_aux_contribution"
            ]
            cov_stats["cov_speckl_total_contribution"] = cov_stats["cov_aux_contribution"]
            if isinstance(runtime, dict):
                runtime["speckl_ablation_mode"] = "residual_only"
                runtime["speckl_main_contribution"] = 0.0
                runtime["speckl_residual_contribution"] = float(
                    cov_stats["cov_speckl_residual_contribution"].detach().cpu()
                )
                runtime["speckl_total_loss_raw"] = float(
                    cov_stats["cov_speckl_residual_loss_mean"].detach().cpu()
                )
                runtime["speckl_total_loss_weighted"] = float(active_loss.detach().cpu())
                runtime["speckl_total_contribution"] = float(
                    cov_stats["cov_aux_contribution"].detach().cpu()
                )
        else:
            if isinstance(runtime, dict):
                runtime["speckl_ablation_mode"] = "full"
        return cov_stats


def _slice_raw_training_data(raw_data, limit: int):
    if isinstance(raw_data, list):
        return raw_data[:limit]
    if isinstance(raw_data, tuple):
        return raw_data[:limit]
    if hasattr(raw_data, "select"):
        return raw_data.select(range(limit))
    return list(islice(raw_data, limit))


def make_supervised_speckl_test_data_module(model, tokenizer, data_args, training_args):
    raw_data = load_raw_training_data(data_args.data_name)
    try:
        raw_data_len = len(raw_data)
    except TypeError:
        raw_data_len = None

    fraction = float(getattr(training_args, "train_data_fraction", 1.0))
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"train_data_fraction must be in (0, 1], got {fraction}.")
    if fraction < 1.0:
        if raw_data_len is None:
            raise ValueError("--train_data_fraction < 1.0 requires raw_data to support len().")
        limit = max(1, ceil(raw_data_len * fraction))
        logging.warning(
            "Using first %d/%d raw training examples because train_data_fraction=%s.",
            limit,
            raw_data_len,
            fraction,
        )
        raw_data = _slice_raw_training_data(raw_data, limit)
    else:
        logging.warning("Using full raw training data: %s examples.", raw_data_len)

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


class SpecklTrainer(GeometryTrainer):
    def get_train_dataloader(self):
        curriculum_enabled = self._curriculum_enabled()
        use_sentence_bucket = bool(getattr(self.args, "sentence_bucket_loader", False))
        if (use_sentence_bucket or curriculum_enabled) and hasattr(self.train_dataset, "latent_counts"):
            if curriculum_enabled and not hasattr(self.train_dataset, "curriculum_lengths"):
                raise ValueError(
                    "curriculum_mode='chain_length' requires the training dataset to expose "
                    "curriculum_lengths."
                )
            counts = (
                self.train_dataset.latent_counts
                if use_sentence_bucket
                else [0] * len(self.train_dataset)
            )
            sampler_cls = (
                OriginalStepAlignedDistributedBucketedBatchSampler
                if int(getattr(self.args, "world_size", 1)) > 1
                else DistributedBucketedBatchSampler
            )
            batch_sampler = sampler_cls(
                counts,
                batch_size=self.args.per_device_train_batch_size,
                num_replicas=self.args.world_size,
                rank=self.args.process_index,
                shuffle=True,
                seed=self.args.seed,
                drop_last=self.args.dataloader_drop_last,
                curriculum_lengths=(
                    self.train_dataset.curriculum_lengths if curriculum_enabled else None
                ),
                curriculum_shuffle_ties=getattr(self.args, "curriculum_shuffle_ties", True),
            )
            dataloader = DataLoader(
                self.train_dataset,
                batch_sampler=batch_sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
            )
            return self.accelerator.prepare(dataloader)
        return transformers.Trainer.get_train_dataloader(self)


def train():
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    if not (0.0 < training_args.train_data_fraction <= 1.0):
        raise ValueError(
            f"train_data_fraction must be in (0, 1], got {training_args.train_data_fraction}."
        )
    validate_partitioned_training_configuration(
        training_args,
        script_name="train_speckl_test.py",
    )
    lora_config = build_lora_config(model_args)
    model = CODISpecklTest(model_args, training_args, lora_config)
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

    data_module = make_supervised_speckl_test_data_module(
        model=model,
        tokenizer=tokenizer,
        data_args=data_args,
        training_args=training_args,
    )
    if getattr(training_args, "process_index", 0) == 0:
        write_task_metadata_jsonl(
            training_args.output_dir,
            data_module["train_dataset"],
        )
    trainer = SpecklTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        **data_module,
    )
    if training_args.trajectory_plot_mode not in {"disabled", "train_epoch"}:
        raise ValueError(
            "train_speckl.py only supports trajectory_plot_mode=disabled or train_epoch. "
            f"Got {training_args.trajectory_plot_mode!r}."
        )
    trajectory_collector = None
    if training_args.trajectory_plot_mode == "train_epoch":
        if training_args.trajectory_plot_dims not in {2, 3}:
            raise ValueError(
                f"trajectory_plot_dims must be 2 or 3, got {training_args.trajectory_plot_dims}."
            )
        if training_args.trajectory_plot_method not in {"pca", "pca_tsne", "umap"}:
            raise ValueError(
                "trajectory_plot_method must be one of {'pca', 'pca_tsne', 'umap'}, "
                f"got {training_args.trajectory_plot_method!r}."
            )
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
    if trajectory_collector is not None and trainer.is_world_process_zero():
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
    try:
        trainer.save_state()
        trainer.save_model(output_dir=training_args.output_dir)
        if not getattr(trainer, "_partitioned_runtime", False):
            try:
                trainer.export_final_probe()
            except Exception:
                logging.exception(
                    "export_final_probe() failed after training; checkpoint artifacts were already saved."
                )
    finally:
        if trainer.geometry_monitor is not None:
            trainer.geometry_monitor.finalize()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    train()
