# Modified from https://github.com/tatsu-lab/stanford_alpaca/blob/main/train.py
import copy
import logging
import os
import re
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import json
import transformers
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer
from safetensors.torch import load_file
from tqdm import tqdm
from math import ceil
from peft import PeftModel, LoraConfig, TaskType, get_peft_model
from datasets import load_dataset
from functools import partial
from tqdm import tqdm
from reasoning_geometry.segmentation import build_canonical_reasoning_segments
from src.data_geometry import (
    DistributedBucketedBatchSampler,
    OriginalStepAlignedDistributedBucketedBatchSampler,
)
from src.model import (
    CODI,
    ModelArguments,
    DataArguments,
    TrainingArguments,
    freeze_model
)
from src.distributed_runtime import validate_partitioned_training_configuration
from src.trajectory_cache import TrajectoryCacheCallback, TrajectoryCacheCollector
from src.step_diagnostics import StepDiagnosticsMixin, to_scalar, write_task_metadata_jsonl
import json


def _to_scalar(x):
    """Convert Tensor/number/None to python float (mean-reduced if needed)."""
    import torch
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().float().mean().item()
    return float(x)
def read_json(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            return data
    except Exception as e:
        print(f"Error reading JSON file: {e}")
        return None
IGNORE_INDEX = -100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

def _collect_basic_logs(loss, outputs):
    return {
        "loss": to_scalar(loss),
        "ce_loss": to_scalar(outputs.get("ce_loss")),
        "distill_loss": to_scalar(outputs.get("distill_loss")),
        "ref_ce_loss": to_scalar(outputs.get("ref_ce_loss")),
    }


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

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
            )
        )
        student_latent_count = [
            int(instance.get("student_latent_count", 0)) for instance in instances
        ]

        reversed_input_ids = [seq.flip(0) for seq in encoder_input_ids]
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
        task_id = torch.tensor(
            [int(instance.get("task_id", -1)) for instance in instances],
            dtype=torch.long,
        )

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
            task_id=task_id,
            student_latent_count=torch.tensor(student_latent_count, dtype=torch.long),
        )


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
        # Extract the global step from the optimizer
        step = self.state.global_step
        batch_metadata = self._pop_step_diagnostics_batch_metadata(inputs)

        # Get total training steps
        batch_size = self.args.per_device_train_batch_size
        gradient_accumulation_steps = self.args.gradient_accumulation_steps
        num_epochs = self.args.num_train_epochs
        dataset_size = len(self.train_dataset)

        effective_batch_size = batch_size * self.args.world_size * gradient_accumulation_steps
        total_steps = ceil(dataset_size / effective_batch_size) * num_epochs

        # Add the step information to the inputs dictionary
        inputs["step_ratio"] = step / total_steps
        inputs["step"] = step
        # Call the model's forward method
        outputs = model(**inputs)
        loss = outputs["loss"]
        self._record_step_diagnostics_microbatch(step, batch_metadata, loss, outputs)
        loss_for_log = loss.detach() if isinstance(loss, torch.Tensor) else loss
        last_logged_step = getattr(self, "_last_logged_step", None)
        if step % self.args.logging_steps == 0 and step != last_logged_step:
            logs = _collect_basic_logs(loss_for_log, outputs)
            is_world_process_zero = (
                self.is_world_process_zero()
                if hasattr(self, "is_world_process_zero")
                else getattr(self, "is_global_zero", True)
            )
            if is_world_process_zero:
                self.log(logs)
            self._last_logged_step = step
        #"ce_loss": ce_loss_total, "mse_loss": mse_loss_total, "ref_ce_loss": ref_ce_loss
        # if step % self.args.logging_steps == 0:
        #     self.log({"loss": loss.item(), "ce_loss": outputs["ce_loss"], "distill_loss": outputs["distill_loss"], "ref_ce_loss": outputs["ref_ce_loss"],})

        if return_outputs:
            return loss, outputs
        return loss

    def log(self, logs, start_time=None):
        del start_time
        if self.state.global_step is not None:
            for k, v in logs.items():
                super().log({k: v})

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

def _tokenize_fn(strings: Sequence[str], tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=256,#training_args.model_max_length,
            truncation=True,
            return_attention_mask=False
        )
        for text in strings
    ]
    input_ids = labels = [tokenized.input_ids[0] for tokenized in tokenized_list]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item() for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )

def extract_answer_number(sentence: str) -> float:
    sentence = sentence.replace(',', '')
    pred = [s for s in re.findall(r'-?\d+\.?\d*', sentence)]
    if not pred:
        return float('inf')
    segment = [sentence]
    if len(segment) > 1:
        pred_answer = segment[1]
        pred_answer = [s for s in re.findall(r'-?\d+\.?\d*', pred_answer)]
        if len(pred_answer) > 0:
            pred_answer = pred_answer[0]
        else:
            pred_answer = float(pred[-1])
    else:
        # use the last number as the answer
        pred_answer = float(pred[-1])

    if isinstance(pred_answer, str):
        try:
            pred_answer = float(pred_answer)
        except ValueError as e:
            pred_answer = float('inf')
    return pred_answer


def _resolve_student_latent_count_from_cot(
    cot_text: str,
    training_args: TrainingArguments,
) -> int:
    if getattr(training_args, "latent_count_mode", "fixed") != "sentence":
        return int(training_args.num_latent)
    normalized_cot = str(cot_text).strip()
    if not normalized_cot:
        return 0
    canonical = build_canonical_reasoning_segments(
        text=normalized_cot,
        latent_count_mode="sentence",
        fixed_latent_count=getattr(training_args, "num_latent", None),
        sentence_latent_cap=getattr(training_args, "sentence_latent_cap", None),
        include_last_step=True,
    )
    return int(canonical.effective_latent_count)


def _should_filter_non_numeric_gsm_answer(data_name: str) -> bool:
    normalized_name = str(data_name).lower()
    basename = Path(normalized_name).name
    return normalized_name in {"icot", "icot-full"} or basename == "gsm_train.json"

def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    validate_partitioned_training_configuration(
        training_args,
        script_name="train.py",
    )

    ##########################
    #       Peft Model       #
    ##########################
    if model_args.lora_init:
        task_type = TaskType.CAUSAL_LM
        if any(name in model_args.model_name_or_path.lower() for name in ["llama", "mistral", "falcon", "qwen"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["phi"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["gpt2", "gsm-cot"]):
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

    # import pdb; pdb.set_trace()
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
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        tokenizer.pad_token_id = model.pad_token_id
        if tokenizer.pad_token_id is None: # error handling
            tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids('[PAD]')

    def get_answer_token_position(tokens, answer_prompts, tokenizer):
        #answer_prompt = torch.tensor([464, 3280, 318, 25])
        # import pdb; pdb.set_trace()
        try:
            match_indices = (tokens.unfold(0, len(answer_prompts[0]), 1) == answer_prompts[0]).all(dim=1).nonzero(as_tuple=True)[0].item()
            answer_token_id = match_indices + len(answer_prompts[0])
            return answer_token_id
        except Exception as exc:
            prompt_tokens = answer_prompts[0].tolist()
            token_preview = tokens[: min(len(tokens), 32)].tolist()
            raise ValueError(
                "Failed to locate answer prompt tokens in sequence. "
                f"prompt_tokens={prompt_tokens}, token_preview={token_preview}"
            ) from exc
        
    # def get_steps_

    def preprocess(
        sources: Sequence[str], 
        targets: Sequence[str], 
        answers: Sequence[str],
        tokenizer: transformers.PreTrainedTokenizer, 
        bot_id: int,
        eot_id: int,
    ) -> Dict:
        print("Tokenizing inputs... This may take some time...")
        sources_id = _tokenize_fn(sources, tokenizer)["input_ids"]
        cot_id = _tokenize_fn(targets, tokenizer)["input_ids"]
        answers_id = _tokenize_fn(answers, tokenizer)["input_ids"]

        # add eos token to accomodate pretrained model's format
        if not training_args.remove_eos:
            sources_id = [torch.tensor(x.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long) for x in sources_id]
            cot_id = [torch.tensor(x.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long) for x in cot_id]
        answers_id = [torch.tensor(x.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long) for x in answers_id]

        if cot_id[0][0] == tokenizer.bos_token_id:
            cot_id = [x[1:] for x in cot_id]
            answers_id = [x[1:] for x in answers_id]

        ref_input_ids = [torch.cat([x, y, z]).to(torch.long) for x, y, z in zip(sources_id, cot_id, answers_id)]
        ref_labels = []
        for x, y in zip(ref_input_ids, sources_id):
            z = x.clone()
            z[:len(y)] = -100
            ref_labels.append(z)
        
        # add eot to source
        sources_id = [torch.tensor(x.numpy().tolist() + [bot_id], dtype=torch.long) for x in sources_id]
        # add eot and eos
        if training_args.remove_eos:
            answers_id = [torch.tensor([eot_id] + x.numpy().tolist(), dtype=torch.long) for x in answers_id]
        else:
            answers_id = [torch.tensor([eot_id, tokenizer.eos_token_id] + x.numpy().tolist(), dtype=torch.long) for x in answers_id]

        answer_prompts = [torch.tensor(tokenizer.encode("The answer is:")), torch.tensor(tokenizer.encode("The next step result is:"))]
        if answer_prompts[0][0] == tokenizer.bos_token_id: # remove the bos
            answer_prompts[0] = answer_prompts[0][1:]
            answer_prompts[1] = answer_prompts[1][1:]
        # import pdb; pdb.set_trace()
        ref_answer_position = [get_answer_token_position(x, answer_prompts, tokenizer) for i, x in enumerate(ref_input_ids)]
        model_answer_position = [get_answer_token_position(x, answer_prompts, tokenizer) for x in answers_id]

        ref_eos_position = [len(x)-1 for x in ref_input_ids]
        model_eos_position = [len(x)-1 for x in answers_id]
        return dict(encoder_input_ids=sources_id, decoder_input_ids=answers_id, ref_input_ids=ref_input_ids, labels=answers_id, \
                    ref_answer_position=ref_answer_position, model_answer_position=model_answer_position, \
                        ref_eos_position=ref_eos_position, model_eos_position=model_eos_position, ref_labels=ref_labels)


    class SupervisedDataset(Dataset):
        QUESTION_PROMPT = "\nAnswer the above question. First think step by step and then answer the final number.\n"
        QUESTION_DA_PROMPT = "\nAnswer the above question. Answer the final number directly in one number.\n"
        def __init__(self, data_name, raw_data, tokenizer, bot, eot):
            super(SupervisedDataset, self).__init__()
            logging.warning("Formatting inputs...")
            
            self.data_name = data_name
            questions, cots, answers = [], [], []
            task_ids, plot_cots, latent_counts = [], [], []
            num_ops_list = []
            operators = ["+", "-", "*", "/"]

            token_nums = []
            if raw_data is None:
                candidate_path = training_args.icot_train_path
                if data_name not in {"icot", "icot-full"} and os.path.isfile(data_name):
                    candidate_path = data_name
                raw_data = read_json(candidate_path)
                if raw_data is None:
                    raise ValueError(
                        f"Failed to load training data for {data_name!r} from {candidate_path!r}."
                    )
            for num_iter, example in tqdm(enumerate(raw_data)):
                if 'cot' not in example: 
                    example['cot'] = example['steps']
                    example['cot'] = ' '.join(example['cot'])
                if training_args.exp_mode and num_iter > training_args.exp_data_num:
                    break
                question = f"{example['question']}"
                plot_cot = None
                if "icot" in self.data_name and "full" in self.data_name: # icot-full (GSM8k-Aug-NL)
                    # bad data
                    if example["answer"] is None or example["response"] is None:
                        continue
                    
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(example["question"] + example["cot"] + example["answer"]))
                    if token_num > training_args.max_token_num:
                        continue
 
                    cot = f"{example['cot']}".split(". ")
                    if not (training_args.include_last_cot):
                        cot = cot[:-1]
                    plot_cot = str(example["cot"]).strip()
                    answer = f"The answer is: {example['answer'].split(' ')[-1]}"
                    answer = answer.replace("####", "")
                    task_ids.append(num_iter)
                    questions.append(question)
                    cot_text = ". ".join(cot)+".\n"
                    cots.append(cot_text)
                    plot_cots.append(plot_cot)
                    answers.append(answer)
                    latent_counts.append(
                        _resolve_student_latent_count_from_cot(
                            cot_text,
                            training_args,
                        )
                    )
                elif "icot" in self.data_name: # icot (GSM8k-Aug)
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(example["question"] + example["cot"] + example["answer"]))
                    if token_num > training_args.max_token_num:
                        continue
 
                    cot_list = []
                    cot = f"{example['cot']}".split(" ")
                    if not training_args.include_last_cot:
                        cot = cot[:-1]
                    plot_cot = str(example["cot"]).strip()
                    
                    len_cot = len(cot) 
                    for i in range(training_args.num_latent):
                        cot_list.append(" ".join(cot[:max(0, len_cot-i)]))
                    answer = example['answer'].split(' ')[-1]
                    
                    # Keep the legacy numeric-only guard scoped to GSM-style icot
                    # training data; symbolic answers such as MATH \frac should
                    # not be filtered here.
                    if (
                        _should_filter_non_numeric_gsm_answer(self.data_name)
                        and not answer[0].isdigit()
                    ):
                        continue

                    answer = f"The answer is: {answer}" 
                    answer = answer.replace("####", "")
                    task_ids.append(num_iter)
                    questions.append(question)
                    cot_text = " ".join(cot)
                    cots.append(cot_text)
                    plot_cots.append(plot_cot)
                    answers.append(answer)
                    latent_counts.append(
                        _resolve_student_latent_count_from_cot(
                            cot_text,
                            training_args,
                        )
                    )
                elif "commonsense" in self.data_name or "strategy" in self.data_name:
                    question = example['question'].strip() + '\n'
                    cot = example['cot'].strip() + "\n"
                    plot_cot = cot.strip()
                    answer = f"The answer is: {str(example['answer']).strip()}"
                    
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(question + " " + cot + " " + answer))
                    if token_num > training_args.max_token_num: 
                        continue
                    task_ids.append(num_iter)
                    questions.append(question)
                    cots.append(cot)
                    plot_cots.append(plot_cot)
                    answers.append(answer)
                    latent_counts.append(
                        _resolve_student_latent_count_from_cot(
                            cot,
                            training_args,
                        )
                    )
                elif "prontoqa" in data_args.data_name:
                    question = example['question'].strip() + '\n'
                    cot = '\n'.join(example['steps'][:-1]) + "\n"
                    plot_cot = cot.strip()
                    answer = f"The answer is: {str(example['answer']).strip()}"
                    
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(question + " " + cot + " " + answer))
                    if token_num > training_args.max_token_num: 
                        continue
                    task_ids.append(num_iter)
                    questions.append(question)
                    cots.append(cot)
                    plot_cots.append(plot_cot)
                    answers.append(answer)
                    latent_counts.append(
                        _resolve_student_latent_count_from_cot(
                            cot,
                            training_args,
                        )
                    )
                else:
                    raise NotImplementedError
            if training_args.exp_mode:
                task_ids = task_ids[:training_args.exp_data_num]
                questions = questions[:training_args.exp_data_num]
                cots = cots[:training_args.exp_data_num]
                plot_cots = plot_cots[:training_args.exp_data_num]
                answers = answers[:training_args.exp_data_num]
                latent_counts = latent_counts[:training_args.exp_data_num]
            
            print(f"{len(cots)} data in total...")
            logging.warning("Tokenizing inputs... This may take some time...")

            self.data_dict = preprocess(questions, cots, answers, tokenizer, bot, eot)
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
                        "plot_cot": plot_cot if plot_cot is not None else cot,
                        "answer_text": answer,
                        "student_latent_count": int(student_latent_count),
                    }
                )


        def __len__(self):
            return len(self.data_dict["encoder_input_ids"])

        def __getitem__(self, i) -> Dict[str, torch.Tensor]:
            instance = {key: self.data_dict[key][i] for key in self.keys}
            instance["task_id"] = int(self.metadata[i]["task_id"])
            if "student_latent_count" not in instance:
                if i < len(self.latent_counts):
                    instance["student_latent_count"] = int(self.latent_counts[i])
                else:
                    instance["student_latent_count"] = int(training_args.num_latent)
            return instance

    def make_supervised_data_module(tokenizer, data_args) -> Dict:
        """Make dataset and collator for supervised fine-tuning."""
        logging.warning("Downloading Data")
        if "icot" in data_args.data_name:
            # dataset = load_dataset("zen-E/GSM8k-Aug")["train"]
            dataset = None
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "strategy" in data_args.data_name:
            dataset = load_dataset("zen-E/StrategyQA_CoT_GPT4o")["train"]
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "commonsense" in data_args.data_name:
            dataset = load_dataset("zen-E/CommonsenseQA-GPT4omini")["train"]
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "prontoqa" in data_args.data_name:
            with open("prontoqa_train.json") as f:
                dataset = json.load(f)
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        else:
            raise NotImplementedError(f"Dataset {data_args.data_name} is not supported.")

    training_args.output_dir = os.path.join(
        training_args.output_dir,
        training_args.expt_name,
        model_args.model_name_or_path.split('/')[-1],
        f"ep_{int(training_args.num_train_epochs)}",
        f"lr_{training_args.learning_rate}",
        f"seed_{training_args.seed}",
    )

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    if getattr(training_args, "process_index", 0) == 0:
        write_task_metadata_jsonl(
            training_args.output_dir,
            data_module["train_dataset"],
        )
    trainer = CustomTrainer(model=model, tokenizer=tokenizer, args=training_args, **data_module)
    if training_args.trajectory_plot_mode not in {"disabled", "train_epoch"}:
        raise ValueError(
            "train.py only supports trajectory_plot_mode=disabled or train_epoch. "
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

    # to avoid the error of saving the model
    #if "llama" in model_args.model_name_or_path:
    #    trainer.model.codi.model.model.embed_tokens.weight = torch.nn.Parameter(model.codi.model.lm_head.weight.clone())
    #if "gpt2" in model_args.model_name_or_path:
    #    trainer.model.codi.transformer.wte.weight = torch.nn.Parameter(model.codi.lm_head.weight.clone())
    #if "qwen" in model_args.model_name_or_path.lower():
    #    trainer.model.codi.base_model.model.model.embed_tokens.weight = torch.nn.Parameter(model.codi.base_model.model.lm_head.weight.clone())

    trainer.save_state()
    trainer.save_model(output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
