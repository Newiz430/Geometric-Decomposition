# Adapter-aware explicit CoT evaluation entry point.
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import transformers
from peft import PeftModel
from safetensors import safe_open
from safetensors.torch import load_file

CODI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODI_DIR.parents[0]
if str(CODI_DIR) not in sys.path:
    sys.path.insert(0, str(CODI_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from test_base import (
        BaseEvalModel,
        DataArguments,
        SpecialAnswerEvaluator,
        TestModelArguments,
        TestTrainingArguments,
        _format_evaluation_method_summary,
        _format_seconds,
        _normalize_base_chat_template_mode,
        _normalize_base_eval_mode,
        _prepare_special_eval_input,
        _resolve_base_model_dtype,
        _should_use_base_chat_template,
        _start_inference_timer,
        _stop_inference_timer,
        build_gold_answer_for_evaluation,
        compute_accuracy,
        device,
        extract_answer_payload,
        generate_base_batch,
        load_base_eval_records,
        prepare_answer_text_for_evaluation,
        prepare_base_question_batches,
        save_jsonl_line,
        split_generated_token_counts,
        write_json,
    )
except ImportError:
    from gd.test_base import (
        BaseEvalModel,
        DataArguments,
        SpecialAnswerEvaluator,
        TestModelArguments,
        TestTrainingArguments,
        _format_evaluation_method_summary,
        _format_seconds,
        _normalize_base_chat_template_mode,
        _normalize_base_eval_mode,
        _prepare_special_eval_input,
        _resolve_base_model_dtype,
        _should_use_base_chat_template,
        _start_inference_timer,
        _stop_inference_timer,
        build_gold_answer_for_evaluation,
        compute_accuracy,
        device,
        extract_answer_payload,
        generate_base_batch,
        load_base_eval_records,
        prepare_answer_text_for_evaluation,
        prepare_base_question_batches,
        save_jsonl_line,
        split_generated_token_counts,
        write_json,
    )


do_print = True


def _resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _has_tokenizer_files(path: Path) -> bool:
    return path.is_dir() and any(
        (path / filename).is_file()
        for filename in (
            "tokenizer_config.json",
            "tokenizer.json",
            "tokenizer.model",
            "vocab.json",
        )
    )


def _is_vocab_weight_key(key: str) -> bool:
    if not key.endswith(".weight") or "lora_" in key:
        return False
    return "embed_tokens" in key or "lm_head" in key


def _shape_vocab_size(key: str, shape) -> Optional[int]:
    if not _is_vocab_weight_key(key) or len(shape) != 2:
        return None
    return int(shape[0])


def _state_dict_vocab_size(state_dict) -> Optional[int]:
    if isinstance(state_dict, dict) and isinstance(state_dict.get("state_dict"), dict):
        state_dict = state_dict["state_dict"]
    if not isinstance(state_dict, dict):
        return None

    sizes = []
    for key, tensor in state_dict.items():
        shape = getattr(tensor, "shape", None)
        if shape is None:
            continue
        vocab_size = _shape_vocab_size(str(key), tuple(shape))
        if vocab_size is not None:
            sizes.append(vocab_size)
    return max(sizes) if sizes else None


def _state_dict_has_codi_wrapper_keys(state_dict) -> bool:
    if isinstance(state_dict, dict) and isinstance(state_dict.get("state_dict"), dict):
        state_dict = state_dict["state_dict"]
    if not isinstance(state_dict, dict):
        return False
    return any(str(key).startswith("codi.") or str(key).startswith("prj.") for key in state_dict)


def _safetensors_vocab_size(path: Path) -> Optional[int]:
    sizes = []
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if not _is_vocab_weight_key(key):
                continue
            try:
                shape = tuple(handle.get_slice(key).get_shape())
            except Exception:
                shape = tuple(handle.get_tensor(key).shape)
            vocab_size = _shape_vocab_size(key, shape)
            if vocab_size is not None:
                sizes.append(vocab_size)
    return max(sizes) if sizes else None


def _checkpoint_file_vocab_size(path: Path, *, allow_adapter: bool, allow_full: bool) -> Optional[int]:
    if not path.is_file():
        return None
    filename = path.name
    is_adapter = filename.startswith("adapter_model")
    is_full = filename.startswith("model") or filename.startswith("pytorch_model")
    if is_adapter and not allow_adapter:
        return None
    if is_full and not allow_full:
        return None
    if path.suffix == ".safetensors":
        return _safetensors_vocab_size(path)
    if path.suffix == ".bin":
        return _state_dict_vocab_size(torch.load(str(path), map_location="cpu"))
    return None


def _checkpoint_index_vocab_size(
    checkpoint_dir: Path,
    index_filename: str,
    *,
    allow_adapter: bool,
    allow_full: bool,
) -> Optional[int]:
    index_path = checkpoint_dir / index_filename
    if not index_path.is_file():
        return None
    is_adapter = index_filename.startswith("adapter_model")
    is_full = index_filename.startswith("model") or index_filename.startswith("pytorch_model")
    if is_adapter and not allow_adapter:
        return None
    if is_full and not allow_full:
        return None

    with index_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    weight_map = payload.get("weight_map", {})
    if not isinstance(weight_map, dict):
        return None

    shard_names = {
        str(shard_name)
        for key, shard_name in weight_map.items()
        if _is_vocab_weight_key(str(key))
    }
    sizes = []
    for shard_name in shard_names:
        vocab_size = _checkpoint_file_vocab_size(
            checkpoint_dir / shard_name,
            allow_adapter=allow_adapter,
            allow_full=allow_full,
        )
        if vocab_size is not None:
            sizes.append(vocab_size)
    return max(sizes) if sizes else None


def _checkpoint_index_has_codi_wrapper_keys(checkpoint_dir: Path, index_filename: str) -> bool:
    index_path = checkpoint_dir / index_filename
    if not index_path.is_file():
        return False
    with index_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    weight_map = payload.get("weight_map", {})
    if not isinstance(weight_map, dict):
        return False
    return any(str(key).startswith("codi.") or str(key).startswith("prj.") for key in weight_map)


def _checkpoint_tokenizer_vocab_size(
    checkpoint_dir: Path,
    model_args: TestModelArguments,
    training_args: TestTrainingArguments,
) -> Optional[int]:
    if not _has_tokenizer_files(checkpoint_dir):
        return None
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(checkpoint_dir),
            token=model_args.token,
            model_max_length=training_args.model_max_length,
            use_fast=False,
        )
    except Exception as exc:
        logging.warning("Could not read tokenizer vocab size from %s: %s", checkpoint_dir, exc)
        return None
    try:
        return len(tokenizer)
    except TypeError:
        logging.warning(
            "Tokenizer loaded from %s has no vocabulary length (type=%s); "
            "falling back to checkpoint weight shapes.",
            checkpoint_dir,
            type(tokenizer).__name__,
        )
        return None


def _checkpoint_dir_vocab_size(
    checkpoint_dir: Path,
    model_args: TestModelArguments,
    training_args: TestTrainingArguments,
    *,
    allow_adapter: bool,
    allow_full: bool,
) -> Optional[int]:
    sizes = []
    tokenizer_vocab_size = _checkpoint_tokenizer_vocab_size(checkpoint_dir, model_args, training_args)
    if tokenizer_vocab_size is not None:
        sizes.append(tokenizer_vocab_size)

    for filename in (
        "adapter_model.safetensors",
        "model.safetensors",
        "adapter_model.bin",
        "pytorch_model.bin",
    ):
        vocab_size = _checkpoint_file_vocab_size(
            checkpoint_dir / filename,
            allow_adapter=allow_adapter,
            allow_full=allow_full,
        )
        if vocab_size is not None:
            sizes.append(vocab_size)

    for filename in (
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "adapter_model.safetensors.index.json",
        "adapter_model.bin.index.json",
    ):
        vocab_size = _checkpoint_index_vocab_size(
            checkpoint_dir,
            filename,
            allow_adapter=allow_adapter,
            allow_full=allow_full,
        )
        if vocab_size is not None:
            sizes.append(vocab_size)

    return max(sizes) if sizes else None


def _select_checkpoint_source(model_args: TestModelArguments) -> Optional[Path]:
    if model_args.adapter_name_or_path:
        adapter_path = _resolve_path(model_args.adapter_name_or_path)
        return adapter_path if adapter_path.is_dir() else None
    if model_args.ckpt_dir:
        ckpt_path = _resolve_path(model_args.ckpt_dir)
        return ckpt_path if ckpt_path.is_dir() else None
    return None


def _will_load_adapter(model_args: TestModelArguments) -> bool:
    if model_args.adapter_name_or_path:
        return True
    if model_args.ckpt_dir:
        ckpt_path = _resolve_path(model_args.ckpt_dir)
        return (ckpt_path / "adapter_config.json").is_file()
    return False


def _infer_checkpoint_vocab_size(
    model_args: TestModelArguments,
    training_args: TestTrainingArguments,
) -> Optional[int]:
    checkpoint_dir = _select_checkpoint_source(model_args)
    if checkpoint_dir is None:
        return None
    load_adapter = _will_load_adapter(model_args)
    return _checkpoint_dir_vocab_size(
        checkpoint_dir,
        model_args,
        training_args,
        allow_adapter=load_adapter,
        allow_full=not load_adapter,
    )


def _select_tokenizer_source(model_args: TestModelArguments):
    return model_args.model_name_or_path


def _build_tokenizer(model_args: TestModelArguments, training_args: TestTrainingArguments):
    tokenizer_source = _select_tokenizer_source(model_args)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        tokenizer_source,
        token=model_args.token,
        model_max_length=training_args.model_max_length,
        padding_side="left",
        use_fast=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("[PAD]")
    return tokenizer


def _load_full_checkpoint(backbone, checkpoint_dir: Path) -> bool:
    safetensors_path = checkpoint_dir / "model.safetensors"
    safetensors_index_path = checkpoint_dir / "model.safetensors.index.json"
    pytorch_path = checkpoint_dir / "pytorch_model.bin"
    pytorch_index_path = checkpoint_dir / "pytorch_model.bin.index.json"

    if safetensors_index_path.exists() or pytorch_index_path.exists():
        if _checkpoint_index_has_codi_wrapper_keys(
            checkpoint_dir,
            "model.safetensors.index.json",
        ) or _checkpoint_index_has_codi_wrapper_keys(
            checkpoint_dir,
            "pytorch_model.bin.index.json",
        ):
            raise ValueError(
                "test_cot.py expects an explicit CoT LM checkpoint or PEFT adapter, "
                f"but {checkpoint_dir} appears to be a CODI latent wrapper checkpoint. "
                "Use CODI/test.py for CODI latent checkpoints."
            )
        from transformers.modeling_utils import load_sharded_checkpoint

        try:
            load_sharded_checkpoint(
                backbone,
                str(checkpoint_dir),
                strict=False,
                prefer_safe=True,
            )
        except TypeError:
            load_sharded_checkpoint(
                backbone,
                str(checkpoint_dir),
                strict=False,
            )
        return True
    if safetensors_path.exists():
        state_dict = load_file(str(safetensors_path))
        if _state_dict_has_codi_wrapper_keys(state_dict):
            raise ValueError(
                "test_cot.py expects an explicit CoT LM checkpoint or PEFT adapter, "
                f"but {safetensors_path} appears to be a CODI latent wrapper checkpoint. "
                "Use CODI/test.py for CODI latent checkpoints."
            )
        incompatible = backbone.load_state_dict(state_dict, strict=False)
        _log_incompatible_checkpoint(incompatible)
        return True
    if pytorch_path.exists():
        state_dict = torch.load(str(pytorch_path), map_location="cpu")
        if _state_dict_has_codi_wrapper_keys(state_dict):
            raise ValueError(
                "test_cot.py expects an explicit CoT LM checkpoint or PEFT adapter, "
                f"but {pytorch_path} appears to be a CODI latent wrapper checkpoint. "
                "Use CODI/test.py for CODI latent checkpoints."
            )
        incompatible = backbone.load_state_dict(state_dict, strict=False)
        _log_incompatible_checkpoint(incompatible)
        return True
    return False


def _log_incompatible_checkpoint(incompatible) -> None:
    if incompatible is None:
        return
    missing = getattr(incompatible, "missing_keys", [])
    unexpected = getattr(incompatible, "unexpected_keys", [])
    if missing:
        logging.warning("Checkpoint missing keys (first 10): %s", missing[:10])
    if unexpected:
        logging.warning("Checkpoint unexpected keys (first 10): %s", unexpected[:10])


def _load_adapter_or_checkpoint(backbone, model_args: TestModelArguments):
    adapter_source = model_args.adapter_name_or_path
    if not adapter_source and model_args.ckpt_dir:
        ckpt_path = _resolve_path(model_args.ckpt_dir)
        if (ckpt_path / "adapter_config.json").is_file():
            adapter_source = str(ckpt_path)

    if adapter_source:
        adapter_path = _resolve_path(adapter_source)
        resolved_adapter_source = str(adapter_path) if adapter_path.exists() else adapter_source
        logging.warning("Loading explicit CoT adapter from %s", resolved_adapter_source)
        return PeftModel.from_pretrained(backbone, resolved_adapter_source)

    if model_args.ckpt_dir:
        ckpt_path = _resolve_path(model_args.ckpt_dir)
        if not ckpt_path.is_dir():
            raise FileNotFoundError(f"--ckpt_dir does not exist or is not a directory: {ckpt_path}")
        if _load_full_checkpoint(backbone, ckpt_path):
            logging.warning("Loaded explicit CoT full checkpoint from %s", ckpt_path)
        else:
            raise FileNotFoundError(
                "No adapter_config.json or full-model checkpoint found under "
                f"--ckpt_dir={ckpt_path}. Refusing to evaluate the base model by accident."
            )
    return backbone


def load_cot_model_and_tokenizer(
    model_args: TestModelArguments,
    training_args: TestTrainingArguments,
):
    tokenizer = _build_tokenizer(model_args, training_args)
    model_kwargs: Dict[str, Any] = {}
    model_dtype = _resolve_base_model_dtype(training_args)
    if model_dtype is not None:
        model_kwargs["torch_dtype"] = model_dtype

    backbone = transformers.AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        token=model_args.token,
        **model_kwargs,
    )
    current_vocab_size = backbone.get_input_embeddings().num_embeddings
    checkpoint_vocab_size = _infer_checkpoint_vocab_size(model_args, training_args)
    target_vocab_size = max(len(tokenizer), checkpoint_vocab_size or 0)
    if target_vocab_size > current_vocab_size:
        backbone.resize_token_embeddings(target_vocab_size)
        logging.warning(
            "Resized explicit CoT backbone token embeddings from %d to %d before checkpoint load.",
            current_vocab_size,
            target_vocab_size,
        )
    backbone.config.pad_token_id = tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        backbone.config.eos_token_id = tokenizer.eos_token_id
    if getattr(backbone, "generation_config", None) is not None:
        backbone.generation_config.pad_token_id = tokenizer.pad_token_id
        if tokenizer.eos_token_id is not None:
            backbone.generation_config.eos_token_id = tokenizer.eos_token_id

    backbone = _load_adapter_or_checkpoint(backbone, model_args)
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


def _result_paths(output_dir: Path, data_name: str):
    data_name_path = Path(data_name)
    if data_name_path.suffix.lower() == ".json":
        result_prefix = data_name_path.stem
    else:
        result_prefix = data_name.replace("/", "__").replace("\\", "__")
    return output_dir / f"{result_prefix}.json", output_dir / f"{result_prefix}.jsonl"


def evaluation(model_args, data_args, training_args):
    base_eval_mode = _normalize_base_eval_mode(getattr(training_args, "base_eval_mode", "cot"))
    base_chat_template_mode = _normalize_base_chat_template_mode(
        getattr(training_args, "base_use_chat_template", "auto")
    )
    if training_args.trajectory_plot_mode != "disabled":
        raise ValueError(
            "test_cot.py is explicit CoT text evaluation only and supports trajectory_plot_mode=disabled."
        )
    if model_args.use_decoder:
        logging.warning("test_cot.py ignores use_decoder because explicit CoT generation uses the LM head.")
    if model_args.soft_weight:
        logging.warning("test_cot.py ignores soft_weight because there is no latent rollout.")

    model, tokenizer = load_cot_model_and_tokenizer(model_args, training_args)
    chat_template_enabled = _should_use_base_chat_template(
        tokenizer=tokenizer,
        model_name_or_path=model_args.model_name_or_path,
        base_use_chat_template=base_chat_template_mode,
    )
    if chat_template_enabled:
        logging.warning(
            "test_cot.py is using tokenizer.apply_chat_template for explicit CoT prompts "
            "(base_eval_mode=%s).",
            base_eval_mode,
        )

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
    raw_answers = [example[answer_name] for example in test_set]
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

    output_dir = _resolve_path(training_args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    result_json_path, result_jsonl_path = _result_paths(output_dir, data_args.data_name)

    logging.warning("Tokenizing inputs...")
    eval_step = math.ceil(len(question) / data_args.batch_size)
    logging.warning(
        "Total example: %s | eval batch size: %s eval steps: %s",
        len(question),
        data_args.batch_size,
        eval_step,
    )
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
        "temperature": 0.1,
        "top_k": 40,
        "top_p": 0.95,
        "do_sample": True,
    }

    ans_pred_list = []
    prediction_texts: List[str] = []
    raw_generated_texts: List[str] = []
    generated_token_ids: List[List[int]] = []
    special_eval_results = []
    len_cot = []
    reasoning_token_counts = []
    answer_token_counts = []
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
        batch_raw_generated_texts = list(generation_batch["raw_generated_texts"])
        batch_generated_token_ids = list(generation_batch["generated_token_ids"])
        batch_prediction_lengths = list(generation_batch["generated_lengths"])
        prediction_texts.extend(batch_prediction_texts)
        raw_generated_texts.extend(batch_raw_generated_texts)
        generated_token_ids.extend(batch_generated_token_ids)

        for mini_step, decoded_pred in enumerate(batch_prediction_texts):
            len_cot.append(batch_prediction_lengths[mini_step])
            reasoning_count, answer_count = split_generated_token_counts(
                tokenizer,
                batch_generated_token_ids[mini_step],
                base_eval_mode=base_eval_mode,
            )
            reasoning_token_counts.append(reasoning_count)
            answer_token_counts.append(answer_count)
            global_idx = int(batch_indices[mini_step])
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

    mean_inference_time_seconds = (
        total_inference_time_seconds / len(question) if question else None
    )
    result_payload = {
        "ans": ans_pred_list,
        "prediction_texts": prediction_texts,
        "raw_generated_texts": raw_generated_texts,
        "generated_token_ids": generated_token_ids,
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

    evaluation_method_summary = _format_evaluation_method_summary(
        special_evaluator=special_evaluator,
        special_summary=special_summary,
    )
    print(f"evaluation method: {evaluation_method_summary}")
    print(
        f"model: {model_args.model_name_or_path} | "
        f"{data_args.data_name} test accuracy: {100 * accuracy:.2f}% | "
        f"mean inference time: {_format_seconds(mean_inference_time_seconds)} s | "
    )
    average_cot_length = sum(len_cot) / len(len_cot) if len_cot else 0.0
    print(f"average length of COT: {average_cot_length}")
    print(f"average reasoning token count: {result_payload['mean_reasoning_token_count']}")
    print(f"average answer token count: {result_payload['mean_answer_token_count']}")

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
    return 100 * accuracy


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    parser = transformers.HfArgumentParser(
        (TestModelArguments, DataArguments, TestTrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    accu_list = []
    for _ in range(training_args.inf_num_iterations):
        accu = evaluation(model_args, data_args, training_args)
        accu_list.append(accu)
    print(
        f"Average accuracy over {training_args.inf_num_iterations} sampling: "
        f"{sum(accu_list) / len(accu_list)}"
    )
