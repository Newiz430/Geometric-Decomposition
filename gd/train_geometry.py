import logging
import os
from math import ceil

import torch
import transformers
from peft import LoraConfig, TaskType
from torch.utils.data import DataLoader
from transformers import Trainer

from src.data_geometry import (
    DistributedBucketedBatchSampler,
    make_supervised_geometry_data_module,
)
from src.distributed_runtime import (
    describe_partitioned_runtime,
    training_args_uses_partitioned_runtime,
    validate_partitioned_training_configuration,
)
from reasoning_geometry import GeometryMonitor

from src.model_geometry import (
    CODIGeometry,
    DataArguments,
    GeometryTrainingArguments,
    ModelArguments,
)
from src.step_diagnostics import (
    StepDiagnosticsMixin,
    to_scalar,
    write_task_metadata_jsonl,
)
from src.trajectory_cache import TrajectoryCacheCallback, TrajectoryCacheCollector


def _report_to_includes_tensorboard(report_to) -> bool:
    if report_to is None:
        return False
    if isinstance(report_to, str):
        values = [report_to]
    else:
        values = list(report_to)
    normalized = {str(value).strip().lower() for value in values}
    return "tensorboard" in normalized or "all" in normalized


def _geometry_monitor_tensorboard_enabled(training_args) -> bool:
    return bool(getattr(training_args, "geometry_tensorboard", True)) and not (
        _report_to_includes_tensorboard(getattr(training_args, "report_to", None))
    )


def _resolve_aux_log_enabled(monitor_model, geometry_stats, attr_name, prefix) -> bool:
    explicit_value = getattr(monitor_model, attr_name, None)
    if explicit_value is None:
        return any(key.startswith(prefix) for key in geometry_stats)
    return bool(explicit_value)


def _collect_geometry_logs(loss, outputs, monitor_model):
    logs = {
        "loss": to_scalar(loss),
        "ce_loss": to_scalar(outputs.get("ce_loss")),
        "distill_loss": to_scalar(outputs.get("distill_loss")),
        "ref_ce_loss": to_scalar(outputs.get("ref_ce_loss")),
    }
    if "explain_loss" in outputs:
        logs["explain_loss"] = to_scalar(outputs.get("explain_loss"))

    geometry_enabled = bool(
        getattr(getattr(monitor_model, "geometry_config", None), "geometry_enable", False)
    )
    kd_chain_enabled = bool(getattr(monitor_model, "kd_chain_diff_enable", False))
    geometry_stats = getattr(monitor_model, "last_geometry_stats", {})
    cov_enabled = _resolve_aux_log_enabled(
        monitor_model,
        geometry_stats,
        "cov_aux_enable",
        "cov_",
    )
    logdet_enabled = _resolve_aux_log_enabled(
        monitor_model,
        geometry_stats,
        "logdet_enable",
        "logdet_",
    )
    tangent_enabled = _resolve_aux_log_enabled(
        monitor_model,
        geometry_stats,
        "tangent_enable",
        "tangent_",
    )

    if geometry_enabled:
        logs["geometry_loss_raw"] = to_scalar(outputs.get("geometry_loss_raw"))
        logs["geometry_loss_weighted"] = to_scalar(outputs.get("geometry_loss_weighted"))
        logs["geometry_valid_window_count"] = to_scalar(
            outputs.get("geometry_valid_window_count")
        )
    if kd_chain_enabled:
        logs["kd_chain_geometry_loss_raw"] = to_scalar(
            outputs.get("kd_chain_geometry_loss_raw")
        )
        logs["kd_chain_geometry_loss_weighted"] = to_scalar(
            outputs.get("kd_chain_geometry_loss_weighted")
        )
        logs["kd_chain_diff_loss"] = to_scalar(outputs.get("kd_chain_diff_loss"))
        logs["kd_chain_diff2_loss"] = to_scalar(outputs.get("kd_chain_diff2_loss"))

    for key, value in geometry_stats.items():
        if key in logs:
            continue
        if key.startswith("geometry_") and not geometry_enabled:
            continue
        if key.startswith("kd_chain_") and not kd_chain_enabled:
            continue
        if key.startswith("cov_") and not cov_enabled:
            continue
        if key.startswith("logdet_") and not logdet_enabled:
            continue
        if key.startswith("tangent_") and not tangent_enabled:
            continue
        scalar_value = to_scalar(value)
        if scalar_value is not None:
            logs[key] = scalar_value
    return {
        key: value
        for key, value in logs.items()
        if value is not None
    }


def _format_cov_runtime_value_list(values):
    if values is None:
        return "invalid"
    return "[" + ",".join(f"{float(value):.4g}" for value in values) + "]"


def _format_cov_runtime_matrix(values):
    if values is None:
        return "invalid"
    rows = [_format_cov_runtime_value_list(row) for row in values]
    return "[" + ";".join(rows) + "]"


def _format_cov_runtime_scalar(value):
    if value is None:
        return "invalid"
    return f"{float(value):.4g}"


def _format_cov_runtime_summary(artifacts):
    if not isinstance(artifacts, dict):
        return None
    runtime = artifacts.get("cov_runtime_diagnostics")
    if not isinstance(runtime, dict):
        return None
    mode = str(runtime.get("mode", "trace_norm_cov"))
    if runtime.get("status") == "no_valid_pair":
        if mode == "spectral":
            label = "cov-spectral"
        elif mode == "speckl":
            label = "speckl"
        elif mode == "spectral_base":
            label = "cov-spectral-base"
        else:
            label = "cov-trace-norm"
        return f"[{label}] no-valid-pair"
    student_valid = bool(runtime.get("student_stats_valid", True))
    teacher_valid = bool(runtime.get("teacher_stats_valid", True))
    teacher_eigs = _format_cov_runtime_value_list(
        runtime.get("teacher_top_eigvals") if teacher_valid else None
    )
    student_eigs = _format_cov_runtime_value_list(
        runtime.get("student_top_eigvals") if student_valid else None
    )
    student_block_diag = _format_cov_runtime_value_list(
        runtime.get("student_teacher_basis_block_diag") if student_valid else None
    )
    student_block = _format_cov_runtime_matrix(
        runtime.get("student_teacher_basis_block") if student_valid else None
    )
    student_edges = _format_cov_runtime_value_list(
        runtime.get("student_edge_mse") if student_valid else None
    )
    teacher_edges = _format_cov_runtime_value_list(
        runtime.get("teacher_edge_mse") if teacher_valid else None
    )
    cov_aux_mode = str(runtime.get("cov_aux_mode", "plain_cov"))
    if mode == "speckl":
        residual_rank = runtime.get("residual_rank")
        rank_label = "invalid" if residual_rank is None else str(residual_rank)
        return (
            "[speckl] "
            f"teacher_len={runtime.get('teacher_length', 0)} "
            f"student_len={runtime.get('student_length', 0)} "
            f"r={rank_label} "
            f"tr_t={_format_cov_runtime_scalar(runtime.get('teacher_trace') if teacher_valid else None)} "
            f"eig_t={teacher_eigs} "
            f"tr_s={_format_cov_runtime_scalar(runtime.get('student_trace') if student_valid else None)} "
            f"eig_s={student_eigs} "
            f"rho_t={_format_cov_runtime_scalar(runtime.get('teacher_main_ratio_target') if teacher_valid else None)} "
            f"a_s={_format_cov_runtime_scalar(runtime.get('student_main_ratio') if student_valid else None)} "
            f"main_contrib={_format_cov_runtime_scalar(runtime.get('speckl_main_contribution'))} "
            f"residual_contrib={_format_cov_runtime_scalar(runtime.get('speckl_residual_contribution'))} "
            f"speckl_contrib={_format_cov_runtime_scalar(runtime.get('speckl_total_contribution'))} "
            f"student_edge_mse={student_edges} "
            f"teacher_edge_mse={teacher_edges}"
        )
    if mode == "spectral":
        ratio_suffix = ""
        if cov_aux_mode == "trace_norm_cov":
            ratio_suffix = (
                f" axis_t_ratio={_format_cov_runtime_scalar(runtime.get('teacher_axis_ratio_target') if teacher_valid else None)} "
                f"axis_s_ratio={_format_cov_runtime_scalar(runtime.get('student_axis_ratio') if student_valid else None)} "
            )
        return (
            "[cov-spectral] "
            f"cov_mode={cov_aux_mode} "
            f"teacher_len={runtime.get('teacher_length', 0)} "
            f"student_len={runtime.get('student_length', 0)} "
            f"tr_t={_format_cov_runtime_scalar(runtime.get('teacher_trace') if teacher_valid else None)} eig_t={teacher_eigs} "
            f"tr_s={_format_cov_runtime_scalar(runtime.get('student_trace') if student_valid else None)} eig_s={student_eigs} "
            f"axis_t={_format_cov_runtime_scalar(runtime.get('teacher_axis_target') if teacher_valid else None)} "
            f"axis_s={_format_cov_runtime_scalar(runtime.get('student_axis_var') if student_valid else None)} "
            f"{ratio_suffix}"
            f"student_edge_mse={student_edges} "
            f"teacher_edge_mse={teacher_edges}"
        )
    if mode == "spectral_base":
        ratio_suffix = ""
        if cov_aux_mode == "trace_norm_cov":
            ratio_suffix = (
                f" axis_t_ratio={_format_cov_runtime_scalar(runtime.get('teacher_axis_ratio_target') if teacher_valid else None)} "
                f"axis_s_ratio={_format_cov_runtime_scalar(runtime.get('student_axis_ratio') if student_valid else None)} "
            )
        return (
            "[cov-spectral-base] "
            f"cov_mode={cov_aux_mode} "
            f"align={runtime.get('alignment_mode', 'top1')} "
            f"logdet={runtime.get('logdet_space', 'orthogonal')} "
            f"teacher_len={runtime.get('teacher_length', 0)} "
            f"student_len={runtime.get('student_length', 0)} "
            f"tr_t={_format_cov_runtime_scalar(runtime.get('teacher_trace') if teacher_valid else None)} eig_t={teacher_eigs} "
            f"tr_s={_format_cov_runtime_scalar(runtime.get('student_trace') if student_valid else None)} eig_s={student_eigs} "
            f"axis_t={_format_cov_runtime_scalar(runtime.get('teacher_axis_target') if teacher_valid else None)} "
            f"axis_s={_format_cov_runtime_scalar(runtime.get('student_axis_var') if student_valid else None)} "
            f"{ratio_suffix}"
            f"student_edge_mse={student_edges} "
            f"teacher_edge_mse={teacher_edges}"
        )
    rank_value = runtime.get("r")
    target_rank = runtime.get("r_target")
    if rank_value is None or target_rank is None:
        rank_label = "invalid"
    else:
        rank_label = (
            str(rank_value) if rank_value == target_rank else f"{rank_value}/{target_rank}"
        )
    return (
        "[cov-trace-norm] "
        f"teacher_len={runtime.get('teacher_length', 0)} "
        f"student_len={runtime.get('student_length', 0)} "
        f"r={rank_label} "
        f"tr_t={_format_cov_runtime_scalar(runtime.get('teacher_trace') if teacher_valid else None)} eig_t={teacher_eigs} "
        f"tr_s={_format_cov_runtime_scalar(runtime.get('student_trace') if student_valid else None)} eig_s={student_eigs} "
        f"teacher_basis_diag_s={student_block_diag} "
        f"teacher_basis_block_s={student_block} "
        f"student_edge_mse={student_edges} "
        f"teacher_edge_mse={teacher_edges}"
    )


class GeometryTrainer(StepDiagnosticsMixin, Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.args.remove_unused_columns = False
        self._partitioned_runtime = training_args_uses_partitioned_runtime(self.args)
        self._geometry_monitor_artifacts_enabled = not self._partitioned_runtime
        self.geometry_monitor = None
        if self._partitioned_runtime and self.is_world_process_zero():
            logging.warning(
                "GeometryMonitor artifacts and final_probe are disabled under %s; scalar monitor logs remain enabled.",
                describe_partitioned_runtime(self.args),
            )
        if self.is_world_process_zero():
            self.geometry_monitor = GeometryMonitor(
                os.path.join(self.args.output_dir, "geometry_monitor"),
                artifact_interval=getattr(self.args, "geometry_artifact_interval", 1000),
                tensorboard_enable=_geometry_monitor_tensorboard_enabled(self.args),
            )
        self._last_logged_step = None
        self._init_step_diagnostics()

    def _unwrap_monitor_model(self, model):
        unwrapped = self.accelerator.unwrap_model(model)
        return getattr(unwrapped, "module", unwrapped)

    def _build_geometry_logs(self, loss, outputs, monitor_model):
        return _collect_geometry_logs(loss, outputs, monitor_model)

    def _resolve_step_ratio(self, step):
        total_steps = self._resolve_total_steps()
        if total_steps <= 0:
            return 0.0
        return min((step + 1) / total_steps, 1.0)

    def _curriculum_enabled(self):
        curriculum_mode = getattr(self.args, "curriculum_mode", "disabled").lower()
        if curriculum_mode not in {"disabled", "chain_length"}:
            raise ValueError(
                f"Unsupported curriculum_mode={curriculum_mode!r}. "
                "Expected 'disabled' or 'chain_length'."
            )
        return curriculum_mode == "chain_length"

    def _resolve_total_steps(self):
        state_max_steps = getattr(self.state, "max_steps", None)
        if state_max_steps is not None and state_max_steps > 0:
            return int(state_max_steps)

        args_max_steps = getattr(self.args, "max_steps", None)
        if args_max_steps is not None and args_max_steps > 0:
            return int(args_max_steps)

        batch_size = self.args.per_device_train_batch_size
        gradient_accumulation_steps = self.args.gradient_accumulation_steps
        num_epochs = self.args.num_train_epochs
        dataset_size = len(self.train_dataset)
        effective_batch_size = (
            batch_size * self.args.world_size * gradient_accumulation_steps
        )
        return ceil(dataset_size / effective_batch_size) * num_epochs

    def _step_diagnostics_latent_count_key(self):
        return "geometry_effective_latent_count"

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        del num_items_in_batch
        step = self.state.global_step
        if hasattr(self, "_pop_step_diagnostics_batch_metadata"):
            batch_metadata = self._pop_step_diagnostics_batch_metadata(inputs)
        else:
            batch_metadata = {}
        total_steps = self._resolve_total_steps()
        inputs["step_ratio"] = self._resolve_step_ratio(step)
        inputs["step"] = step
        inputs["total_steps"] = total_steps
        outputs = model(**inputs)
        loss = outputs["loss"]
        if hasattr(self, "_record_step_diagnostics_microbatch"):
            self._record_step_diagnostics_microbatch(
                step, batch_metadata, loss, outputs
            )
        last_logged_step = getattr(self, "_last_logged_step", None)
        if step % self.args.logging_steps == 0 and step != last_logged_step:
            if hasattr(self, "_unwrap_monitor_model"):
                monitor_model = self._unwrap_monitor_model(model)
            else:
                monitor_model = getattr(model, "module", model)
            if hasattr(self, "_build_geometry_logs"):
                logs = self._build_geometry_logs(loss, outputs, monitor_model)
            else:
                logs = _collect_geometry_logs(loss, outputs, monitor_model)
            is_world_process_zero = (
                self.is_world_process_zero()
                if hasattr(self, "is_world_process_zero")
                else getattr(self, "is_global_zero", True)
            )
            if is_world_process_zero:
                self.log(logs)
                runtime_summary = _format_cov_runtime_summary(
                    getattr(monitor_model, "last_geometry_artifacts", {})
                )
                if runtime_summary:
                    print(runtime_summary, flush=True)
                if getattr(self, "geometry_monitor", None) is not None:
                    artifacts = (
                        getattr(monitor_model, "last_geometry_artifacts", {})
                        if getattr(self, "_geometry_monitor_artifacts_enabled", True)
                        else None
                    )
                    self.geometry_monitor.log(
                        "train",
                        step,
                        logs,
                        artifacts=artifacts,
                    )
            self._last_logged_step = step
        if return_outputs:
            return loss, outputs
        return loss

    def log(self, logs, start_time=None):
        del start_time
        if self.state.global_step is not None:
            super().log(logs)

    def export_final_probe(self):
        if getattr(self, "_partitioned_runtime", False):
            return
        if self.train_dataset is None:
            return
        if hasattr(self, "get_train_dataloader"):
            probe_loader = self.get_train_dataloader()
        else:
            probe_loader = DataLoader(
                self.train_dataset,
                batch_size=self.args.per_device_train_batch_size,
                shuffle=False,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
            )
        probe_batch = next(iter(probe_loader), None)
        if probe_batch is None:
            return
        wrapped_model = self.model
        monitor_model = self._unwrap_monitor_model(wrapped_model)
        was_training = wrapped_model.training
        wrapped_model.eval()
        with torch.no_grad():
            inputs = dict(self._prepare_inputs(probe_batch))
            if hasattr(self, "_pop_step_diagnostics_batch_metadata"):
                self._pop_step_diagnostics_batch_metadata(inputs)
            total_steps = self._resolve_total_steps()
            inputs["step"] = self.state.global_step
            inputs["step_ratio"] = self._resolve_step_ratio(self.state.global_step)
            inputs["total_steps"] = total_steps
            outputs = wrapped_model(**inputs)
        if was_training:
            wrapped_model.train()
        if self.is_world_process_zero() and self.geometry_monitor is not None:
            logs = self._build_geometry_logs(outputs["loss"], outputs, monitor_model)
            self.geometry_monitor.log(
                "final_probe",
                self.state.global_step,
                logs,
                artifacts=getattr(monitor_model, "last_geometry_artifacts", {}),
                force_artifacts=True,
            )

    def get_train_dataloader(self):
        curriculum_enabled = self._curriculum_enabled()
        if (
            (getattr(self.args, "latent_count_mode", "fixed") == "sentence")
            or curriculum_enabled
        ) and hasattr(self.train_dataset, "latent_counts"):
            if curriculum_enabled and not hasattr(self.train_dataset, "curriculum_lengths"):
                raise ValueError(
                    "curriculum_mode='chain_length' requires the training dataset to expose "
                    "curriculum_lengths."
                )
            counts = (
                self.train_dataset.latent_counts
                if getattr(self.args, "latent_count_mode", "fixed") == "sentence"
                else [0] * len(self.train_dataset)
            )
            batch_sampler = DistributedBucketedBatchSampler(
                counts,
                batch_size=self.args.per_device_train_batch_size,
                num_replicas=self.args.world_size,
                rank=self.args.process_index,
                shuffle=True,
                seed=self.args.seed,
                drop_last=self.args.dataloader_drop_last,
                curriculum_lengths=(
                    self.train_dataset.curriculum_lengths
                    if curriculum_enabled
                    else None
                ),
                curriculum_shuffle_ties=getattr(
                    self.args,
                    "curriculum_shuffle_ties",
                    True,
                ),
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


def build_lora_config(model_args):
    task_type = TaskType.CAUSAL_LM
    model_name = model_args.model_name_or_path.lower()
    if any(name in model_name for name in ["llama", "mistral", "falcon", "qwen"]):
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "up_proj",
            "down_proj",
            "gate_proj",
        ]
    elif "phi" in model_name:
        target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
    elif any(name in model_name for name in ["gpt2", "gsm-cot"]):
        target_modules = ["c_attn", "c_proj", "c_fc"]
    else:
        raise ValueError(f"Unsupported model for LoRA init: {model_args.model_name_or_path}")
    return LoraConfig(
        task_type=task_type,
        inference_mode=False,
        r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=0.1,
        target_modules=target_modules,
        init_lora_weights=model_args.lora_init,
    )


def train():
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, GeometryTrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    validate_partitioned_training_configuration(
        training_args,
        script_name="train_geometry.py",
    )
    lora_config = build_lora_config(model_args)
    model = CODIGeometry(model_args, training_args, lora_config)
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

    data_module = make_supervised_geometry_data_module(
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
    trainer = GeometryTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        **data_module,
    )
    if training_args.trajectory_plot_mode not in {"disabled", "train_epoch"}:
        raise ValueError(
            "train_geometry.py only supports trajectory_plot_mode=disabled or train_epoch. "
            f"Got {training_args.trajectory_plot_mode!r}."
        )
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
    trajectory_collector = None
    if training_args.trajectory_plot_mode == "train_epoch":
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
