from __future__ import annotations


def training_args_uses_deepspeed(training_args) -> bool:
    return bool(getattr(training_args, "deepspeed", None))


def training_args_uses_fsdp(training_args) -> bool:
    fsdp_value = getattr(training_args, "fsdp", None)
    if fsdp_value is None:
        return False
    if isinstance(fsdp_value, str):
        return bool(fsdp_value.strip())
    if isinstance(fsdp_value, (list, tuple, set)):
        return any(str(item).strip() for item in fsdp_value)
    return bool(fsdp_value)


def training_args_uses_partitioned_runtime(training_args) -> bool:
    if training_args is None:
        return False
    return training_args_uses_deepspeed(training_args) or training_args_uses_fsdp(
        training_args
    )


def trainer_uses_partitioned_runtime(trainer) -> bool:
    if training_args_uses_partitioned_runtime(getattr(trainer, "args", None)):
        return True
    distributed_type = str(
        getattr(getattr(trainer, "accelerator", None), "distributed_type", "")
    ).upper()
    return any(token in distributed_type for token in ("DEEPSPEED", "FSDP", "MEGATRON"))


def describe_partitioned_runtime(training_args) -> str:
    if training_args_uses_deepspeed(training_args):
        return "DeepSpeed"
    if training_args_uses_fsdp(training_args):
        return "FSDP"
    return "partitioned distributed runtime"


def validate_partitioned_training_configuration(training_args, *, script_name: str) -> None:
    if not training_args_uses_partitioned_runtime(training_args):
        return
    runtime_label = describe_partitioned_runtime(training_args)
    if getattr(training_args, "param_probe_enable", False):
        raise ValueError(
            f"{script_name} does not support param_probe_enable under {runtime_label}. "
            "Disable param_probe_enable or use replicated training."
        )
    trajectory_plot_mode = getattr(training_args, "trajectory_plot_mode", "disabled")
    if trajectory_plot_mode != "disabled":
        raise ValueError(
            f"{script_name} does not support trajectory_plot_mode={trajectory_plot_mode!r} "
            f"under {runtime_label}. Set trajectory_plot_mode=disabled."
        )
