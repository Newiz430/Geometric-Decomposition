import json
import os
from typing import Any, Dict, List, Sequence

import torch.nn.functional as F
import torch

from src.trajectory_cache import (
    _to_storage_dtype,
    evaluate_trajectory_answer,
    format_trajectory_gold_answer_text,
)
from src.teacher_plot_text import normalize_teacher_plot_text
from src.trajectory_teacher_chain import collect_teacher_chain_batch
from src.trajectory_plotting import (
    render_records_bundle,
    render_teacher_vr_bundle,
    validate_principal_direction_cone_scale,
)


def resolve_test_checkpoint_root(path: str) -> str:
    if os.path.isabs(path):
        base = path
    else:
        base = os.path.abspath(os.path.join(os.getcwd(), path))
    base_name = os.path.basename(base)
    if base_name == "test_checkpoint":
        return base
    if base_name == "trajectory_eval.pt" and os.path.basename(os.path.dirname(base)) == "test_checkpoint":
        return os.path.dirname(base)
    return os.path.join(base, "test_checkpoint")


def select_trajectory_eval_indices(total: int, max_tasks: int) -> List[int]:
    if max_tasks is None or max_tasks < 0 or max_tasks >= total:
        return list(range(total))
    return list(range(max_tasks))

def _normalize_question(raw_question: str) -> str:
    return str(raw_question).strip().replace("  ", " ")


def build_local_teacher_examples(examples: Sequence[Dict[str, Any]], data_name: str) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for dataset_index, example in enumerate(examples):
        if "question" not in example or "answer" not in example:
            raise ValueError(
                f"trajectory plotting requires 'question' and 'answer'. "
                f"Missing fields in record {dataset_index} for data_name={data_name!r}."
            )

        raw_cot = example.get("cot")
        raw_steps = example.get("steps")
        teacher_cot_text = normalize_teacher_plot_text(
            raw_cot=raw_cot,
            raw_steps=raw_steps,
            data_name=data_name,
        )
        if not teacher_cot_text:
            raise ValueError(
                f"trajectory plotting in test_checkpoint mode requires teacher reasoning "
                f"under 'cot' or 'steps'. Missing or empty reasoning in record {dataset_index} "
                f"for data_name={data_name!r}."
            )

        source_steps = None
        if raw_steps is not None and not isinstance(raw_steps, (str, bytes)):
            source_steps = list(raw_steps)
        answer_text = format_trajectory_gold_answer_text(
            example["answer"],
            data_name=data_name,
        )
        normalized.append(
            {
                "task_id": int(dataset_index),
                "dataset_index": int(dataset_index),
                "data_name": str(data_name),
                "question": _normalize_question(example["question"]),
                "teacher_cot_text": teacher_cot_text,
                "teacher_source_cot": raw_cot,
                "teacher_source_steps": source_steps,
                "answer_text": answer_text,
                "answer_value": example["answer"],
            }
        )
    return normalized


def collect_teacher_batch(model, tokenizer, training_args, examples: Sequence[Dict[str, Any]], device: torch.device):
    return collect_teacher_chain_batch(
        model=model,
        tokenizer=tokenizer,
        training_args=training_args,
        examples=examples,
        device=device,
        data_name=getattr(training_args, "data_name", "") or "",
        question_max_length=None,
    )


def decode_student_step_texts(
    model,
    tokenizer,
    student_states: Sequence[torch.Tensor],
    max_new_tokens: int,
    greedy: bool = True,
) -> List[List[str]]:
    if not student_states:
        return []
    decoder = getattr(model, "decoder", None)
    if decoder is None:
        raise ValueError(
            "Latent-step decoding requires an auxiliary decoder. Re-run evaluation with "
            "--use_decoder True and the matching decoder weights."
        )
    missing_restore_keys = list(getattr(model, "decoder_restore_missing_keys", []))
    if missing_restore_keys:
        raise ValueError(
            "Latent-step decoding was enabled, but the loaded checkpoint is missing decoder-related "
            f"weights (first missing keys: {missing_restore_keys[:5]})."
        )

    counts: List[int] = []
    flat_states: List[torch.Tensor] = []
    for states in student_states:
        if states is None:
            counts.append(0)
            continue
        if states.dim() != 2:
            raise ValueError(
                f"Expected each student latent chain to have shape [steps, hidden], got {tuple(states.shape)}."
            )
        step_count = int(states.size(0))
        counts.append(step_count)
        if step_count > 0:
            flat_states.append(states)

    if not flat_states:
        return [[] for _ in student_states]

    decoder_device = next(decoder.parameters()).device
    decoder_dtype = next(decoder.parameters()).dtype
    flat_hidden = torch.cat(flat_states, dim=0).to(device=decoder_device)
    flat_hidden = flat_hidden.unsqueeze(1)

    if hasattr(model, "pj_in"):
        flat_hidden = model.pj_in(flat_hidden)
    flat_hidden = flat_hidden.to(dtype=decoder_dtype)

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    blocked_token_ids = []
    for token_id in (
        getattr(model, "pad_token_id", None),
        getattr(model, "bot_id", None),
        getattr(model, "eot_id", None),
    ):
        if token_id is not None:
            blocked_token_ids.append(int(token_id))
    finished = torch.zeros(flat_hidden.size(0), dtype=torch.bool, device=decoder_device)
    pred_tokens = [[] for _ in range(flat_hidden.size(0))]

    with torch.no_grad():
        outputs = decoder(
            inputs_embeds=flat_hidden,
            output_hidden_states=False,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values

        for _ in range(max(0, int(max_new_tokens))):
            logits = outputs.logits[:, -1, :]
            if hasattr(model, "pj_out"):
                logits = model.pj_out(logits)
            if blocked_token_ids:
                valid_blocked_ids = [
                    token_id for token_id in blocked_token_ids if 0 <= token_id < logits.size(-1)
                ]
                if valid_blocked_ids:
                    logits[:, valid_blocked_ids] = torch.finfo(logits.dtype).min

            if greedy:
                next_token_ids = torch.argmax(logits, dim=-1)
            else:
                probs = F.softmax(logits, dim=-1)
                next_token_ids = torch.multinomial(probs, num_samples=1).reshape(-1)

            for row_idx in range(flat_hidden.size(0)):
                if finished[row_idx]:
                    continue
                token_id = int(next_token_ids[row_idx].item())
                pred_tokens[row_idx].append(token_id)
                if token_id == eos_token_id or token_id == pad_token_id:
                    finished[row_idx] = True

            if finished.all():
                break

            next_embeds = model.get_embd(model.codi, model.model_name)(next_token_ids).unsqueeze(1)
            if hasattr(model, "pj_in"):
                next_embeds = model.pj_in(next_embeds)
            next_embeds = next_embeds.to(device=decoder_device, dtype=decoder_dtype)
            outputs = decoder(
                inputs_embeds=next_embeds,
                output_hidden_states=False,
                use_cache=True,
                past_key_values=past_key_values,
            )
            past_key_values = outputs.past_key_values

    decoded_steps: List[List[str]] = []
    offset = 0
    for step_count in counts:
        if step_count <= 0:
            decoded_steps.append([])
            continue
        decoded_steps.append(
            [
                tokenizer.decode(tokens, skip_special_tokens=True).strip()
                for tokens in pred_tokens[offset : offset + step_count]
            ]
        )
        offset += step_count
    return decoded_steps


def maybe_decode_student_step_texts(
    *,
    training_args,
    model,
    tokenizer,
    student_states: Sequence[torch.Tensor],
) -> List[List[str]] | None:
    if not bool(getattr(training_args, "trajectory_plot_decode_latent_steps", False)):
        return None
    return decode_student_step_texts(
        model=model,
        tokenizer=tokenizer,
        student_states=student_states,
        max_new_tokens=int(getattr(training_args, "trajectory_plot_decode_max_new_tokens", 64)),
        greedy=bool(getattr(training_args, "trajectory_plot_decode_greedy", True)),
    )


def build_trajectory_eval_records(
    examples: Sequence[Dict[str, Any]],
    selected_rows: Sequence[int],
    teacher_states: Sequence[torch.Tensor],
    teacher_token_ids: Sequence[Sequence[int]],
    teacher_token_texts: Sequence[Sequence[str]],
    teacher_point_texts: Sequence[Sequence[str]] | None,
    teacher_point_modes: Sequence[str] | None,
    student_states: torch.Tensor,
    prediction_texts: Sequence[str],
    storage_dtype: torch.dtype,
    student_step_texts: Sequence[Sequence[str]] | None = None,
    student_eval_counts: Sequence[int] | None = None,
    student_plot_counts: Sequence[int] | None = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for record_idx, row_idx in enumerate(selected_rows):
        example = examples[record_idx]
        prediction_text = prediction_texts[row_idx]
        data_name = str(example.get("data_name", ""))
        gold_value = example["answer_value"]
        pred_value, student_correct = evaluate_trajectory_answer(
            data_name,
            gold_value,
            prediction_text,
        )
        record = {
            "task_id": int(example["task_id"]),
            "dataset_index": int(example["dataset_index"]),
            "data_name": data_name,
            "question": example["question"],
            "teacher_cot_text": example["teacher_cot_text"],
            "answer_text": example["answer_text"],
            "answer_value": gold_value,
            "student_prediction_text": prediction_text,
            "student_prediction_value": pred_value,
            "student_correct": student_correct,
            "teacher_token_ids": list(teacher_token_ids[record_idx]),
            "teacher_token_texts": list(teacher_token_texts[record_idx]),
            "teacher_hidden_states": teacher_states[record_idx].to(storage_dtype).cpu(),
            "teacher_point_texts": (
                [str(label) for label in teacher_point_texts[record_idx]]
                if teacher_point_texts is not None
                else None
            ),
            "teacher_point_mode": (
                str(teacher_point_modes[record_idx])
                if teacher_point_modes is not None
                else None
            ),
            "student_hidden_states": student_states[row_idx].to(storage_dtype).cpu(),
            "student_eval_latent_count": (
                int(student_eval_counts[record_idx])
                if student_eval_counts is not None
                else None
            ),
            "student_plot_latent_count": (
                int(student_plot_counts[record_idx])
                if student_plot_counts is not None
                else None
            ),
        }
        if student_step_texts is not None:
            record["student_step_texts"] = [
                str(step_text)
                for step_text in student_step_texts[record_idx]
            ]
        records.append(record)
    return records


def save_trajectory_eval_payload(
    output_dir: str,
    data_name: str,
    records: Sequence[Dict[str, Any]],
    render_metadata: Dict[str, Any] | None = None,
) -> str:
    output_dir = resolve_test_checkpoint_root(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    payload = {
        "data_name": data_name,
        "split": "test",
        "record_count": len(records),
        "records": list(records),
    }
    if render_metadata:
        payload["render_metadata"] = dict(render_metadata)
    payload_path = os.path.join(output_dir, "trajectory_eval.pt")
    torch.save(payload, payload_path)

    metadata = {
        "data_name": data_name,
        "split": "test",
        "record_count": len(records),
        "payload_file": os.path.basename(payload_path),
    }
    if render_metadata:
        metadata["render_metadata"] = dict(render_metadata)
    with open(os.path.join(output_dir, "trajectory_eval.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    return payload_path


def render_trajectory_eval_payload(
    payload_path: str,
    output_dir: str,
    method: str,
    dims: int,
    random_seed: int,
    render_standard_plots: bool = True,
    render_summary_plots: bool = False,
    teacher_vr_enabled: bool = False,
    teacher_vr_mode: str = "global",
    teacher_vr_local_window: int = 4,
    teacher_vr_point_mode: str = "auto",
    teacher_pooling_mode: str | None = None,
    geometry_object: str | None = None,
    geometry_window_size: int | None = None,
    geometry_difference_scheme: str | None = None,
    principal_direction_cone_scale: float | None = None,
    trajectory_metrics_enabled: bool | None = None,
) -> None:
    payload = torch.load(payload_path, map_location="cpu")
    data_name = payload.get("data_name", "eval")
    refreshed_records = []
    for record in payload["records"]:
        updated_record = dict(record)
        updated_record.setdefault("data_name", data_name)
        if "answer_text" in updated_record and "student_prediction_text" in updated_record:
            gold_value = updated_record.get("answer_value", updated_record["answer_text"])
            pred_value, student_correct = evaluate_trajectory_answer(
                str(updated_record.get("data_name", data_name)),
                gold_value,
                updated_record["student_prediction_text"],
            )
            updated_record["student_prediction_value"] = pred_value
            updated_record["student_correct"] = student_correct
        refreshed_records.append(updated_record)
    split = payload.get("split", "test")
    render_metadata = payload.get("render_metadata", {})
    teacher_pooling_mode = (
        render_metadata.get("teacher_pooling_mode", "mean")
        if teacher_pooling_mode is None
        else teacher_pooling_mode
    )
    geometry_object = (
        render_metadata.get("geometry_object", "gram")
        if geometry_object is None
        else geometry_object
    )
    geometry_window_size = (
        int(render_metadata.get("geometry_window_size", 3))
        if geometry_window_size is None
        else int(geometry_window_size)
    )
    geometry_difference_scheme = (
        render_metadata.get("geometry_difference_scheme", "central")
        if geometry_difference_scheme is None
        else geometry_difference_scheme
    )
    principal_direction_cone_scale = validate_principal_direction_cone_scale(
        render_metadata.get("principal_direction_cone_scale", 1.0)
        if principal_direction_cone_scale is None
        else principal_direction_cone_scale
    )
    trajectory_metrics_enabled = bool(
        render_metadata.get("trajectory_metrics_enabled", False)
        if trajectory_metrics_enabled is None
        else trajectory_metrics_enabled
    )
    title_suffix = f"{data_name} {split}"
    plots_dir = os.path.join(resolve_test_checkpoint_root(output_dir), "plots")
    if render_standard_plots:
        render_records_bundle(
            records=refreshed_records,
            output_dir=plots_dir,
            method=method,
            dims=dims,
            random_seed=random_seed,
            title_suffix=title_suffix,
            render_summary_plots=render_summary_plots,
            teacher_pooling_mode=teacher_pooling_mode,
            geometry_object=geometry_object,
            geometry_window_size=geometry_window_size,
            geometry_difference_scheme=geometry_difference_scheme,
            principal_direction_cone_scale=principal_direction_cone_scale,
            trajectory_metrics_enabled=trajectory_metrics_enabled,
        )
    if teacher_vr_enabled:
        render_teacher_vr_bundle(
            records=refreshed_records,
            output_dir=plots_dir,
            method=method,
            random_seed=random_seed,
            point_mode=teacher_vr_point_mode,
            vr_mode=teacher_vr_mode,
            local_window=teacher_vr_local_window,
            title_suffix=title_suffix,
            teacher_pooling_mode=teacher_pooling_mode,
        )


def render_trajectory_eval_records(
    output_dir: str,
    data_name: str,
    records: Sequence[Dict[str, Any]],
    method: str,
    dims: int,
    random_seed: int,
    render_standard_plots: bool = True,
    render_summary_plots: bool = False,
    teacher_vr_enabled: bool = False,
    teacher_vr_mode: str = "global",
    teacher_vr_local_window: int = 4,
    teacher_vr_point_mode: str = "auto",
    teacher_pooling_mode: str | None = None,
    geometry_object: str | None = None,
    geometry_window_size: int | None = None,
    geometry_difference_scheme: str | None = None,
    principal_direction_cone_scale: float = 1.0,
    trajectory_metrics_enabled: bool = False,
) -> str:
    output_dir = resolve_test_checkpoint_root(output_dir)
    principal_direction_cone_scale = validate_principal_direction_cone_scale(
        principal_direction_cone_scale
    )
    render_metadata = {
        "teacher_pooling_mode": teacher_pooling_mode or "mean",
        "geometry_object": geometry_object or "gram",
        "geometry_window_size": int(geometry_window_size or 3),
        "geometry_difference_scheme": geometry_difference_scheme or "central",
        "principal_direction_cone_scale": principal_direction_cone_scale,
        "trajectory_metrics_enabled": bool(trajectory_metrics_enabled),
    }
    payload_path = save_trajectory_eval_payload(
        output_dir=output_dir,
        data_name=data_name,
        records=records,
        render_metadata=render_metadata,
    )
    render_trajectory_eval_payload(
        payload_path=payload_path,
        output_dir=output_dir,
        method=method,
        dims=dims,
        random_seed=random_seed,
        render_standard_plots=render_standard_plots,
        render_summary_plots=render_summary_plots,
        teacher_vr_enabled=teacher_vr_enabled,
        teacher_vr_mode=teacher_vr_mode,
        teacher_vr_local_window=teacher_vr_local_window,
        teacher_vr_point_mode=teacher_vr_point_mode,
        teacher_pooling_mode=render_metadata["teacher_pooling_mode"],
        geometry_object=render_metadata["geometry_object"],
        geometry_window_size=render_metadata["geometry_window_size"],
        geometry_difference_scheme=render_metadata["geometry_difference_scheme"],
        principal_direction_cone_scale=render_metadata["principal_direction_cone_scale"],
        trajectory_metrics_enabled=render_metadata["trajectory_metrics_enabled"],
    )
    return payload_path


def trajectory_eval_storage_dtype(training_args) -> torch.dtype:
    return _to_storage_dtype(training_args.trajectory_plot_dtype)
