from __future__ import annotations

from collections import deque
from contextlib import nullcontext
import json
import logging
import math
import os
import re

import torch
import transformers
from safetensors.torch import save_file

from src.distributed_runtime import trainer_uses_partitioned_runtime


_STEP_DIAGNOSTIC_MEAN_KEYS = (
    "loss",
    "ce_loss",
    "distill_loss",
    "ref_ce_loss",
    "geometry_loss_weighted",
    "explain_loss",
    "cov_aux_contribution",
    "logdet_loss",
    "logdet_contribution",
    "tangent_loss",
    "tangent_contribution",
    "kd_chain_geometry_loss_weighted",
    "kd_chain_diff_loss",
    "kd_chain_diff2_loss",
    "kd_chain_diff_loss_effective",
    "kd_chain_diff2_loss_effective",
)
_STEP_DIAGNOSTIC_SUM_KEYS = (
    "kd_chain_diff_order1_count",
    "kd_chain_diff_order2_count",
)
_STEP_DIAGNOSTIC_COMPONENT_GRAD_KEYS = (
    "ce_loss",
    "distill_loss",
    "ref_ce_loss",
    "geometry_loss_weighted",
    "explain_loss",
    "cov_aux_contribution",
    "logdet_contribution",
    "tangent_contribution",
    "kd_chain_geometry_loss_weighted",
    "kd_chain_diff_loss_effective",
    "kd_chain_diff2_loss_effective",
)
_PARAM_PROBE_ROLLING_WINDOW = 20
_PARAM_PROBE_LOSS_SIGMA = 3.0
_PARAM_PROBE_LOSS_MULTIPLIER = 2.0
_PARAM_PROBE_RING_SIZE = 3
_PARAM_PROBE_DEFAULT_FOCUS_LAYER_COUNT = 4


def tensor_to_int_list(value):
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().reshape(-1)
        return [int(item) for item in tensor.tolist()]
    return [int(item) for item in value]


def encode_compact_int_list(values):
    if not values:
        return ""
    encoded = []
    start = prev = int(values[0])
    for raw_value in values[1:]:
        value = int(raw_value)
        if value == prev + 1:
            prev = value
            continue
        if start == prev:
            encoded.append(str(start))
        else:
            encoded.append(f"{start}-{prev}")
        start = prev = value
    if start == prev:
        encoded.append(str(start))
    else:
        encoded.append(f"{start}-{prev}")
    return ",".join(encoded)


def to_scalar(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().float().mean().item()
    return float(x)


def _materialize_tensor_view(value):
    tensor = value.detach()
    if tensor.is_sparse:
        tensor = tensor.coalesce().values()
    return tensor.float()


def tensor_l2_norm(value):
    if value is None:
        return None
    tensor = _materialize_tensor_view(value)
    if tensor.numel() == 0:
        return 0.0
    return tensor.norm(2).item()


def summarize_tensor(value):
    tensor = _materialize_tensor_view(value)
    if tensor.numel() == 0:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "mean_abs": 0.0,
            "l2_norm": 0.0,
        }
    min_value = tensor.min().item()
    max_value = tensor.max().item()
    mean_value = tensor.mean().item()
    std_value = tensor.std(unbiased=False).item() if tensor.numel() > 1 else 0.0
    mean_abs = tensor.abs().mean().item()
    l2_norm = tensor.norm(2).item()
    return {
        "min": min_value,
        "max": max_value,
        "mean": mean_value,
        "std": std_value,
        "mean_abs": mean_abs,
        "l2_norm": l2_norm,
    }


def write_task_metadata_jsonl(output_dir, dataset, *, filename="task_metadata.jsonl"):
    metadata = getattr(dataset, "metadata", None)
    if not metadata:
        return None
    os.makedirs(output_dir, exist_ok=True)
    metadata_path = os.path.join(output_dir, filename)
    with open(metadata_path, "w", encoding="utf-8") as handle:
        for row in metadata:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return metadata_path


def collect_step_diagnostic_scalars(loss, outputs):
    grad_terms = outputs.get("_step_diagnostic_grad_terms", {})
    return {
        "loss": to_scalar(loss),
        "ce_loss": to_scalar(outputs.get("ce_loss")),
        "distill_loss": to_scalar(outputs.get("distill_loss")),
        "ref_ce_loss": to_scalar(outputs.get("ref_ce_loss")),
        "geometry_loss_weighted": to_scalar(
            outputs.get("geometry_loss_weighted", grad_terms.get("geometry_loss_weighted"))
        ),
        "explain_loss": to_scalar(outputs.get("explain_loss", grad_terms.get("explain_loss"))),
        "cov_aux_contribution": to_scalar(
            outputs.get("cov_aux_contribution", grad_terms.get("cov_aux_contribution"))
        ),
        "logdet_loss": to_scalar(outputs.get("logdet_loss")),
        "logdet_contribution": to_scalar(
            outputs.get("logdet_contribution", grad_terms.get("logdet_contribution"))
        ),
        "tangent_loss": to_scalar(outputs.get("tangent_loss")),
        "tangent_contribution": to_scalar(
            outputs.get("tangent_contribution", grad_terms.get("tangent_contribution"))
        ),
        "kd_chain_geometry_loss_weighted": to_scalar(
            outputs.get("kd_chain_geometry_loss_weighted")
        ),
        "kd_chain_diff_loss": to_scalar(outputs.get("kd_chain_diff_loss")),
        "kd_chain_diff2_loss": to_scalar(outputs.get("kd_chain_diff2_loss")),
        "kd_chain_diff_loss_effective": to_scalar(
            grad_terms.get("kd_chain_diff_loss_effective")
        ),
        "kd_chain_diff2_loss_effective": to_scalar(
            grad_terms.get("kd_chain_diff2_loss_effective")
        ),
        "kd_chain_diff_order1_count": to_scalar(
            outputs.get("kd_chain_diff_order1_count")
        ),
        "kd_chain_diff_order2_count": to_scalar(
            outputs.get("kd_chain_diff_order2_count")
        ),
    }


class StepDiagnosticsCallback(transformers.TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_begin(self, args, state, control, **kwargs):
        del args, kwargs
        self.trainer._begin_step_diagnostics_window(state.global_step)
        return control

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        del args, kwargs
        if hasattr(self.trainer, "_capture_param_probe_pre_optimizer_step"):
            self.trainer._capture_param_probe_pre_optimizer_step(state.global_step)
        return control

    def on_optimizer_step(self, args, state, control, **kwargs):
        del args, kwargs
        if hasattr(self.trainer, "_capture_param_probe_post_optimizer_step"):
            self.trainer._capture_param_probe_post_optimizer_step(state.global_step)
        self.trainer._emit_step_diagnostics(state.global_step)
        return control


class StepDiagnosticsMixin:
    def _init_step_diagnostics(self):
        self._step_diagnostics_enable = bool(
            getattr(self.args, "step_diagnostics_enable", False)
        )
        self._param_probe_enable = bool(
            getattr(self.args, "param_probe_enable", False)
        )
        self._step_diagnostics_path = None
        self._step_diagnostics_state = None
        self._step_diagnostics_last_grad_norm_pre_clip = None
        self._step_diagnostics_last_clip_triggered = False
        self._step_diagnostics_last_clip_captured = False
        self._step_diagnostics_trainable_parameters_cache = None
        self._param_probe_dir = None
        self._param_probe_stats_path = None
        self._param_probe_manifest_path = None
        self._param_probe_snapshot_dir = None
        self._param_probe_focus_pattern = None
        self._param_probe_named_parameters_cache = None
        self._param_probe_snapshot_names_cache = None
        self._param_probe_snapshot_ring = deque(maxlen=_PARAM_PROBE_RING_SIZE)
        self._param_probe_state = None
        self._param_probe_rolling_history = {
            "loss": deque(maxlen=_PARAM_PROBE_ROLLING_WINDOW),
            "ce_loss": deque(maxlen=_PARAM_PROBE_ROLLING_WINDOW),
            "ref_ce_loss": deque(maxlen=_PARAM_PROBE_ROLLING_WINDOW),
        }
        if self._step_diagnostics_enable:
            self._step_diagnostics_path = self._resolve_step_diagnostics_path()
            if (
                trainer_uses_partitioned_runtime(self)
                and self.is_world_process_zero()
            ):
                logging.warning(
                    "step_diagnostics under partitioned training will skip per-loss component grad norms "
                    "and local grad-norm fallback scans."
                )
        if self._param_probe_enable:
            if not self._param_probe_supports_current_distribution():
                raise ValueError(
                    "param_probe_enable currently supports replicated training only. "
                    f"Got distributed_type={getattr(getattr(self, 'accelerator', None), 'distributed_type', None)!r}."
                )
            self._init_param_probe_paths()
        if self._step_artifacts_enabled():
            if self.is_world_process_zero():
                if self._step_diagnostics_path:
                    diagnostics_dir = os.path.dirname(self._step_diagnostics_path)
                    if diagnostics_dir:
                        os.makedirs(diagnostics_dir, exist_ok=True)
                if self._param_probe_enable:
                    os.makedirs(self._param_probe_dir, exist_ok=True)
                    os.makedirs(self._param_probe_snapshot_dir, exist_ok=True)
            self._install_step_diagnostics_grad_clip_hook()
            self.add_callback(StepDiagnosticsCallback(self))

    def _step_artifacts_enabled(self):
        return bool(self._step_diagnostics_enable or self._param_probe_enable)

    def _param_probe_supports_current_distribution(self):
        return not trainer_uses_partitioned_runtime(self)

    def _step_diagnostics_supports_component_grad_norms(self):
        return not trainer_uses_partitioned_runtime(self)

    def _step_diagnostics_component_grad_norms_enabled(self):
        helper = getattr(
            self,
            "_step_diagnostics_supports_component_grad_norms",
            None,
        )
        if helper is None:
            return True
        return bool(helper())

    def _step_diagnostics_latent_count_key(self):
        return "student_latent_count"

    def _step_diagnostics_include_endpoint(self) -> bool:
        return bool(
            getattr(self.args, "kd_chain_diff_enable", False)
            and getattr(self.args, "kd_chain_include_endpoint", False)
        )

    def _resolve_step_diagnostics_path(self):
        configured = getattr(self.args, "step_diagnostics_path", None)
        if configured:
            return os.path.abspath(configured)
        return os.path.join(self.args.output_dir, "step_diagnostics.jsonl")

    def _init_param_probe_paths(self):
        configured_dir = getattr(self.args, "param_probe_dir", None)
        if configured_dir:
            self._param_probe_dir = os.path.abspath(configured_dir)
        else:
            self._param_probe_dir = os.path.join(
                self.args.output_dir,
                "param_probe",
            )
        self._param_probe_stats_path = os.path.join(
            self._param_probe_dir,
            "param_probe_stats.jsonl",
        )
        self._param_probe_manifest_path = os.path.join(
            self._param_probe_dir,
            "probe_manifest.jsonl",
        )
        self._param_probe_snapshot_dir = os.path.join(
            self._param_probe_dir,
            "probe_snapshots",
        )
        focus_regex = getattr(self.args, "param_probe_focus_regex", None)
        self._param_probe_focus_pattern = (
            re.compile(focus_regex) if focus_regex else None
        )

    def _build_empty_step_diagnostics_state(self, step: int):
        return {
            "step": int(step),
            "metric_sums": {key: 0.0 for key in _STEP_DIAGNOSTIC_MEAN_KEYS},
            "metric_counts": {key: 0 for key in _STEP_DIAGNOSTIC_MEAN_KEYS},
            "count_sums": {key: 0.0 for key in _STEP_DIAGNOSTIC_SUM_KEYS},
            "component_grad_norm_sums": {
                key: 0.0 for key in _STEP_DIAGNOSTIC_COMPONENT_GRAD_KEYS
            },
            "component_grad_norm_counts": {
                key: 0 for key in _STEP_DIAGNOSTIC_COMPONENT_GRAD_KEYS
            },
            "task_ids": [],
            "sample_effective_latent_counts": [],
            "sample_kd_chain_lengths": [],
            "sample_ref_token_counts": [],
        }

    def _begin_step_diagnostics_window(self, step: int):
        if not (
            getattr(self, "_step_diagnostics_enable", False)
            or getattr(self, "_param_probe_enable", False)
        ):
            return
        self._step_diagnostics_state = self._build_empty_step_diagnostics_state(step)
        self._step_diagnostics_last_grad_norm_pre_clip = None
        self._step_diagnostics_last_clip_triggered = False
        self._step_diagnostics_last_clip_captured = False
        if getattr(self, "_param_probe_enable", False):
            self._begin_param_probe_window(step)

    def _begin_param_probe_window(self, step: int):
        self._param_probe_state = {
            "step": int(step),
            "params": {},
            "focus_pre_snapshot": None,
            "focus_post_snapshot": None,
            "captured_backward_after": False,
            "captured_pre_step": False,
            "captured_post_step": False,
        }

    def _ensure_param_probe_state(self, step: int):
        state = self._param_probe_state
        if state is None or state["step"] != int(step):
            self._begin_param_probe_window(step)
            state = self._param_probe_state
        return state

    def _unwrap_step_artifact_model(self):
        model = getattr(self, "model", None)
        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None and model is not None and hasattr(accelerator, "unwrap_model"):
            try:
                model = accelerator.unwrap_model(model)
            except Exception:
                model = self.model
        return getattr(model, "module", model)

    def _get_param_probe_named_parameters(self):
        cached = getattr(self, "_param_probe_named_parameters_cache", None)
        if cached is not None:
            return cached
        model = self._unwrap_step_artifact_model()
        named_parameters = tuple(
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and (name.endswith(".weight") or name.endswith(".bias"))
        )
        self._param_probe_named_parameters_cache = named_parameters
        return named_parameters

    def _extract_param_probe_layer_index(self, name: str):
        match = re.search(r"(?:^|\.)(?:layers|h)\.(\d+)\.", name)
        if match is None:
            return None
        return int(match.group(1))

    def _get_param_probe_snapshot_param_names(self):
        cached = getattr(self, "_param_probe_snapshot_names_cache", None)
        if cached is not None:
            return cached
        named_parameters = self._get_param_probe_named_parameters()
        if self._param_probe_focus_pattern is not None:
            selected = [
                name
                for name, _ in named_parameters
                if self._param_probe_focus_pattern.search(name)
            ]
            self._param_probe_snapshot_names_cache = tuple(selected)
            return self._param_probe_snapshot_names_cache

        lora_layers = sorted(
            {
                layer_index
                for name, _ in named_parameters
                for layer_index in [self._extract_param_probe_layer_index(name)]
                if layer_index is not None and ("lora_A" in name or "lora_B" in name)
            }
        )
        focus_layers = set(lora_layers[-_PARAM_PROBE_DEFAULT_FOCUS_LAYER_COUNT :])
        selected = []
        for name, _ in named_parameters:
            if (
                name.startswith("prj.")
                or name.startswith("pj_in.")
                or name.startswith("pj_out.")
            ):
                selected.append(name)
                continue
            layer_index = self._extract_param_probe_layer_index(name)
            if (
                layer_index is not None
                and layer_index in focus_layers
                and ("lora_A" in name or "lora_B" in name)
            ):
                selected.append(name)
        self._param_probe_snapshot_names_cache = tuple(selected)
        return self._param_probe_snapshot_names_cache

    def _clone_param_probe_focus_snapshot(self):
        snapshot_names = set(self._get_param_probe_snapshot_param_names())
        if not snapshot_names:
            return {}
        tensors = {}
        for name, parameter in self._get_param_probe_named_parameters():
            if name not in snapshot_names:
                continue
            tensors[name] = parameter.detach().cpu().clone().contiguous()
        return tensors

    def _record_param_probe_phase(
        self,
        step: int,
        *,
        phase: str,
        include_param_stats: bool,
        include_grad_stats: bool,
    ):
        if not self._param_probe_enable:
            return
        state = self._ensure_param_probe_state(step)
        for name, parameter in self._get_param_probe_named_parameters():
            phase_entry = {}
            if include_param_stats:
                phase_entry.update(summarize_tensor(parameter))
            if include_grad_stats:
                phase_entry["grad_norm"] = tensor_l2_norm(parameter.grad)
            state["params"].setdefault(name, {})[phase] = phase_entry

    def _capture_param_probe_backward_after(self, step: int):
        if not self._param_probe_enable:
            return
        state = self._ensure_param_probe_state(step)
        if state["captured_backward_after"]:
            return
        self._record_param_probe_phase(
            step,
            phase="backward_after",
            include_param_stats=True,
            include_grad_stats=True,
        )
        state["captured_backward_after"] = True

    def _capture_param_probe_pre_step(self, step: int):
        if not self._param_probe_enable:
            return
        state = self._ensure_param_probe_state(step)
        if state["captured_pre_step"]:
            return
        self._record_param_probe_phase(
            step,
            phase="pre_step",
            include_param_stats=False,
            include_grad_stats=True,
        )
        state["focus_pre_snapshot"] = self._clone_param_probe_focus_snapshot()
        self._param_probe_snapshot_ring.append(
            {
                "step": int(step),
                "phase": "pre",
                "tensors": state["focus_pre_snapshot"],
            }
        )
        state["captured_pre_step"] = True

    def _capture_param_probe_post_optimizer_step(self, step: int):
        if not self._param_probe_enable:
            return
        state = self._ensure_param_probe_state(step)
        if state["captured_post_step"]:
            return
        self._record_param_probe_phase(
            step,
            phase="post_step",
            include_param_stats=True,
            include_grad_stats=False,
        )
        state["focus_post_snapshot"] = self._clone_param_probe_focus_snapshot()
        state["captured_post_step"] = True

    def _capture_param_probe_pre_optimizer_step(self, step: int):
        if not self._param_probe_enable:
            return
        state = self._ensure_param_probe_state(step)
        if not state["captured_backward_after"]:
            self._capture_param_probe_backward_after(step)
        if not state["captured_pre_step"]:
            self._capture_param_probe_pre_step(step)

    def _install_step_diagnostics_grad_clip_hook(self):
        accelerator = getattr(self, "accelerator", None)
        clip_grad_norm = getattr(accelerator, "clip_grad_norm_", None)
        if clip_grad_norm is None or getattr(
            accelerator, "_step_diagnostics_clip_hook_installed", False
        ):
            return

        def wrapped_clip_grad_norm_(parameters, max_norm, *args, **kwargs):
            current_step = int(getattr(getattr(self, "state", None), "global_step", 0))
            if self._param_probe_enable:
                self._capture_param_probe_backward_after(current_step)
            total_norm = clip_grad_norm(parameters, max_norm, *args, **kwargs)
            total_norm_scalar = to_scalar(total_norm)
            self._step_diagnostics_last_grad_norm_pre_clip = total_norm_scalar
            self._step_diagnostics_last_clip_triggered = bool(
                total_norm_scalar is not None
                and math.isfinite(total_norm_scalar)
                and total_norm_scalar > float(max_norm)
            )
            self._step_diagnostics_last_clip_captured = True
            if self._param_probe_enable:
                self._capture_param_probe_pre_step(current_step)
            return total_norm

        accelerator.clip_grad_norm_ = wrapped_clip_grad_norm_
        accelerator._step_diagnostics_clip_hook_installed = True

    def _pop_step_diagnostics_batch_metadata(self, inputs):
        task_ids = tensor_to_int_list(inputs.pop("task_id", None))
        effective_latent_counts = tensor_to_int_list(
            inputs.get(self._step_diagnostics_latent_count_key())
        )
        include_endpoint = self._step_diagnostics_include_endpoint()
        kd_chain_lengths = [
            count + (1 if include_endpoint else 0)
            for count in effective_latent_counts
        ]
        ref_attention_mask = inputs.get("ref_attention_mask")
        if ref_attention_mask is not None:
            ref_token_counts = tensor_to_int_list(
                ref_attention_mask.detach().sum(dim=1)
            )
        else:
            ref_token_counts = []
        return {
            "task_ids": task_ids,
            "sample_effective_latent_counts": effective_latent_counts,
            "sample_kd_chain_lengths": kd_chain_lengths,
            "sample_ref_token_counts": ref_token_counts,
        }

    def _record_step_diagnostics_microbatch(self, step, batch_metadata, loss, outputs):
        if not (
            getattr(self, "_step_diagnostics_enable", False)
            or getattr(self, "_param_probe_enable", False)
        ):
            return
        state = self._step_diagnostics_state
        if state is None or state["step"] != int(step):
            self._begin_step_diagnostics_window(step)
            state = self._step_diagnostics_state
        scalars = collect_step_diagnostic_scalars(loss, outputs)
        for key in _STEP_DIAGNOSTIC_MEAN_KEYS:
            value = scalars.get(key)
            if value is None:
                continue
            state["metric_sums"][key] += float(value)
            state["metric_counts"][key] += 1
        for key in _STEP_DIAGNOSTIC_SUM_KEYS:
            value = scalars.get(key)
            if value is None:
                continue
            state["count_sums"][key] += float(value)
        component_grad_norms = {}
        if (
            hasattr(self, "_compute_component_grad_norms")
            and getattr(
                self,
                "_step_diagnostics_component_grad_norms_enabled",
                lambda: True,
            )()
        ):
            component_grad_norms = self._compute_component_grad_norms(loss, outputs)
        for key, value in component_grad_norms.items():
            if value is None:
                continue
            state["component_grad_norm_sums"][key] += float(value)
            state["component_grad_norm_counts"][key] += 1
        for key in (
            "task_ids",
            "sample_effective_latent_counts",
            "sample_kd_chain_lengths",
            "sample_ref_token_counts",
        ):
            state[key].extend(batch_metadata.get(key, []))

    def _compute_current_grad_norm(self):
        total = 0.0
        saw_grad = False
        for parameter in self.model.parameters():
            grad = getattr(parameter, "grad", None)
            if grad is None:
                continue
            saw_grad = True
            grad_data = grad.detach()
            if grad_data.is_sparse:
                grad_data = grad_data.coalesce().values()
            grad_norm = grad_data.float().norm(2).item()
            total += grad_norm * grad_norm
        if not saw_grad:
            return None
        return math.sqrt(total)

    def _get_step_diagnostics_trainable_parameters(self):
        cached = getattr(self, "_step_diagnostics_trainable_parameters_cache", None)
        if cached is not None:
            return cached
        parameters = tuple(
            parameter for parameter in self.model.parameters() if parameter.requires_grad
        )
        self._step_diagnostics_trainable_parameters_cache = parameters
        return parameters

    def _compute_grad_norm_from_tensors(self, gradients):
        total = 0.0
        saw_grad = False
        for grad in gradients:
            if grad is None:
                continue
            saw_grad = True
            grad_data = grad.detach()
            if grad_data.is_sparse:
                grad_data = grad_data.coalesce().values()
            grad_norm = grad_data.float().norm(2).item()
            total += grad_norm * grad_norm
        if not saw_grad:
            return None
        return math.sqrt(total)

    def _compute_component_grad_norms(self, loss, outputs):
        del loss
        grad_terms = outputs.get("_step_diagnostic_grad_terms", {})
        if not grad_terms:
            return {}
        if not getattr(
            self,
            "_step_diagnostics_component_grad_norms_enabled",
            lambda: True,
        )():
            return {}
        parameters = self._get_step_diagnostics_trainable_parameters()
        if not parameters:
            return {}
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and hasattr(self.model, "no_sync")
        ):
            sync_context = self.model.no_sync()
        else:
            sync_context = nullcontext()
        grad_norms = {}
        with sync_context:
            for key in _STEP_DIAGNOSTIC_COMPONENT_GRAD_KEYS:
                term = grad_terms.get(key)
                if term is None:
                    continue
                if not isinstance(term, torch.Tensor):
                    grad_norms[key] = float(term)
                    continue
                if not term.requires_grad:
                    grad_norms[key] = 0.0
                    continue
                gradients = torch.autograd.grad(
                    term,
                    parameters,
                    retain_graph=True,
                    allow_unused=True,
                )
                grad_norm = self._compute_grad_norm_from_tensors(gradients)
                grad_norms[key] = 0.0 if grad_norm is None else grad_norm
        return grad_norms

    def _distributed_mean_scalar(self, value):
        if value is None:
            return None
        device = getattr(getattr(self, "accelerator", None), "device", torch.device("cpu"))
        tensor = torch.tensor([float(value), 1.0], device=device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
        if tensor[1].item() <= 0.0:
            return None
        return tensor[0].item() / tensor[1].item()

    def _distributed_sum_scalar(self, value):
        if value is None:
            return None
        device = getattr(getattr(self, "accelerator", None), "device", torch.device("cpu"))
        tensor = torch.tensor([float(value)], device=device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
        return tensor.item()

    def _distributed_bool_or(self, value: bool) -> bool:
        device = getattr(getattr(self, "accelerator", None), "device", torch.device("cpu"))
        tensor = torch.tensor([1 if value else 0], device=device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX)
        return bool(tensor.item())

    def _distributed_gather_int_lists(self, values):
        gathered = [list(values)]
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            gathered = [None for _ in range(world_size)]
            torch.distributed.all_gather_object(gathered, list(values))
        flat = []
        for shard in gathered:
            flat.extend(int(item) for item in shard)
        return flat

    def _param_probe_metric_is_outlier(self, metric_name: str, current_value):
        if current_value is None:
            return False
        history = self._param_probe_rolling_history.get(metric_name)
        if history is None or len(history) < _PARAM_PROBE_ROLLING_WINDOW:
            return False
        mean_value = sum(history) / len(history)
        variance = sum((value - mean_value) ** 2 for value in history) / len(history)
        std_value = math.sqrt(max(variance, 0.0))
        if metric_name == "loss":
            if std_value <= 0.0:
                return False
            return current_value > (mean_value + _PARAM_PROBE_LOSS_SIGMA * std_value)
        if mean_value <= 0.0:
            return False
        return current_value > (mean_value * _PARAM_PROBE_LOSS_MULTIPLIER)

    def _param_probe_update_rolling_history(self, row):
        for key in ("loss", "ce_loss", "ref_ce_loss"):
            value = row.get(key)
            if value is None:
                continue
            self._param_probe_rolling_history[key].append(float(value))

    def _build_param_probe_trigger_reasons(self, row):
        reasons = []
        if row.get("clip_triggered"):
            reasons.append("clip_triggered")
        grad_norm_pre_clip = row.get("grad_norm_pre_clip")
        max_grad_norm = getattr(self.args, "max_grad_norm", None)
        if (
            grad_norm_pre_clip is not None
            and max_grad_norm is not None
            and max_grad_norm > 0
            and math.isfinite(float(grad_norm_pre_clip))
            and float(grad_norm_pre_clip) > float(max_grad_norm)
        ):
            reasons.append("grad_norm_exceeded")
        if self._param_probe_metric_is_outlier("loss", row.get("loss")):
            reasons.append("loss_spike")
        if self._param_probe_metric_is_outlier("ce_loss", row.get("ce_loss")):
            reasons.append("ce_loss_spike")
        if self._param_probe_metric_is_outlier("ref_ce_loss", row.get("ref_ce_loss")):
            reasons.append("ref_ce_loss_spike")
        return reasons

    def _save_param_probe_snapshot(self, step: int, phase: str, tensors):
        if not tensors:
            return None
        snapshot_path = os.path.join(
            self._param_probe_snapshot_dir,
            f"step_{int(step):08d}_{phase}.safetensors",
        )
        save_file(tensors, snapshot_path)
        return snapshot_path

    def _emit_param_probe(self, row):
        if not self._param_probe_enable:
            return
        state = self._param_probe_state
        if state is None:
            return
        reasons = self._build_param_probe_trigger_reasons(row)
        summary_row = {
            "step": row.get("step"),
            "epoch": row.get("epoch"),
            "lr": row.get("lr"),
            "loss": row.get("loss"),
            "ce_loss": row.get("ce_loss"),
            "distill_loss": row.get("distill_loss"),
            "ref_ce_loss": row.get("ref_ce_loss"),
            "grad_norm_pre_clip": row.get("grad_norm_pre_clip"),
            "clip_triggered": row.get("clip_triggered"),
            "task_id_count": row.get("task_id_count"),
            "task_ids_compact": row.get("task_ids_compact"),
            "triggered": bool(reasons),
            "trigger_reasons": reasons,
            "params": state["params"],
        }

        if self.is_world_process_zero():
            snapshot_files = {}
            if reasons:
                previous_pre = next(
                    (
                        item
                        for item in reversed(self._param_probe_snapshot_ring)
                        if item["step"] < int(row["step"]) and item["phase"] == "pre"
                    ),
                    None,
                )
                if previous_pre is not None:
                    previous_path = self._save_param_probe_snapshot(
                        previous_pre["step"],
                        "pre",
                        previous_pre["tensors"],
                    )
                    if previous_path is not None:
                        snapshot_files["previous_pre"] = previous_path
                current_pre = state.get("focus_pre_snapshot")
                current_post = state.get("focus_post_snapshot")
                current_pre_path = self._save_param_probe_snapshot(
                    row["step"],
                    "pre",
                    current_pre,
                )
                if current_pre_path is not None:
                    snapshot_files["current_pre"] = current_pre_path
                current_post_path = self._save_param_probe_snapshot(
                    row["step"],
                    "post",
                    current_post,
                )
                if current_post_path is not None:
                    snapshot_files["current_post"] = current_post_path
            summary_row["snapshot_files"] = snapshot_files
            with open(self._param_probe_stats_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary_row, ensure_ascii=False) + "\n")
            if reasons:
                manifest_row = {
                    "step": row.get("step"),
                    "epoch": row.get("epoch"),
                    "trigger_reasons": reasons,
                    "loss": row.get("loss"),
                    "ce_loss": row.get("ce_loss"),
                    "ref_ce_loss": row.get("ref_ce_loss"),
                    "grad_norm_pre_clip": row.get("grad_norm_pre_clip"),
                    "clip_triggered": row.get("clip_triggered"),
                    "task_ids": row.get("task_ids", []),
                    "task_ids_compact": row.get("task_ids_compact"),
                    "snapshot_files": snapshot_files,
                }
                with open(self._param_probe_manifest_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
        self._param_probe_update_rolling_history(row)

    def _emit_step_diagnostics(self, step: int):
        if not (
            getattr(self, "_step_diagnostics_enable", False)
            or getattr(self, "_param_probe_enable", False)
        ):
            return
        state = self._step_diagnostics_state
        if state is None or state["step"] != int(step):
            return

        grad_norm_pre_clip = self._step_diagnostics_last_grad_norm_pre_clip
        clipping_enabled = (
            getattr(self.args, "max_grad_norm", None) is not None
            and self.args.max_grad_norm > 0
        )
        if (
            grad_norm_pre_clip is None
            and not clipping_enabled
            and getattr(
                self,
                "_step_diagnostics_component_grad_norms_enabled",
                lambda: True,
            )()
        ):
            grad_norm_pre_clip = self._compute_current_grad_norm()
        clip_triggered = (
            self._step_diagnostics_last_clip_triggered
            if self._step_diagnostics_last_clip_captured
            else None
        )
        if (
            grad_norm_pre_clip is not None
            and clip_triggered is False
            and clipping_enabled
            and math.isfinite(grad_norm_pre_clip)
        ):
            clip_triggered = grad_norm_pre_clip > float(self.args.max_grad_norm)

        row = {
            "step": int(step),
            "epoch": None if self.state.epoch is None else float(self.state.epoch),
            "lr": self._distributed_mean_scalar(self._get_learning_rate()),
            "grad_norm_pre_clip": self._distributed_mean_scalar(grad_norm_pre_clip),
            "loss_grad_norm": self._distributed_mean_scalar(grad_norm_pre_clip),
            "clip_triggered": (
                None
                if clip_triggered is None
                else self._distributed_bool_or(bool(clip_triggered))
            ),
        }
        task_ids = self._distributed_gather_int_lists(state["task_ids"])
        row["task_ids"] = task_ids
        row["task_id_count"] = len(task_ids)
        row["task_ids_compact"] = encode_compact_int_list(task_ids)
        row["sample_effective_latent_counts"] = self._distributed_gather_int_lists(
            state["sample_effective_latent_counts"]
        )
        row["sample_kd_chain_lengths"] = self._distributed_gather_int_lists(
            state["sample_kd_chain_lengths"]
        )
        row["sample_ref_token_counts"] = self._distributed_gather_int_lists(
            state["sample_ref_token_counts"]
        )
        for key in _STEP_DIAGNOSTIC_MEAN_KEYS:
            count = state["metric_counts"][key]
            local_value = state["metric_sums"][key] / count if count > 0 else None
            row[key] = self._distributed_mean_scalar(local_value)
        for key in _STEP_DIAGNOSTIC_SUM_KEYS:
            row[key] = self._distributed_sum_scalar(state["count_sums"][key])
        for key in _STEP_DIAGNOSTIC_COMPONENT_GRAD_KEYS:
            count = state["component_grad_norm_counts"][key]
            local_value = (
                state["component_grad_norm_sums"][key] / count if count > 0 else None
            )
            row[f"{key}_grad_norm"] = self._distributed_mean_scalar(local_value)

        if self._step_diagnostics_enable and self.is_world_process_zero():
            with open(self._step_diagnostics_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        if getattr(self, "_param_probe_enable", False):
            self._emit_param_probe(row)
        self._step_diagnostics_state = None
        self._step_diagnostics_last_grad_norm_pre_clip = None
        self._step_diagnostics_last_clip_triggered = False
        self._step_diagnostics_last_clip_captured = False
        self._param_probe_state = None
