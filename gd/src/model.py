import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, GPTNeoXForCausalLM
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from dataclasses import dataclass, field
from typing import Optional
from peft import (
    get_peft_model,
    PeftModel,
    PeftConfig
)
from torch.nn.functional import gelu
import math
from safetensors.torch import load_file
from transformers.modeling_outputs import ModelOutput
import random
import copy
from torch.cuda.amp import autocast
from typing import List, Sequence, Iterable, Union, Optional
from pathlib import Path
from transformers.modeling_utils import load_sharded_checkpoint
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="mistralai/Mistral-7B-Instruct-v0.2")
    separate_decoder_name: str = field(default="")
    lora_r: int = field(default=128, metadata={"help": "lora rank"})
    lora_dropout: float = field(default=0.05, metadata={"help": "lora dropout"})
    full_precision: bool = field(default=True, metadata={"help": "whether use int4 for the base model"})
    use_decoder: bool = field(default=False, metadata={"help": 'use decoder'})
    decoder_path: str = field(default=None)
    soft_weight: float = field(default=None, metadata={"help": "soft weight"})
    save_ablation: bool = field(
        default=False,
        metadata={"help": "Save ablation results. Only True when specified in command line."},
    )
    train: bool = field(
        default=True,
        metadata={
            "help": "if true, the model ckpt will be initialized for training; else, it's for inference"
        },
    )
    lora_init: bool = field(
        default=False,
        metadata={"help": "True: Use zero and gaussian initialization; False: Load adapters from LoftQ in HF hub."},
    )
    token: Optional[str] = field(
        default=None,
        metadata={"help": "HF token to access to private models, e.g., meta-llama"},
    )
    adapter_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the LoRA adapter. Used in evaluation or resuming from the checkpoint."},
    )
    lora_alpha: int = field(
        default=16,
        metadata={"help": "LoftQ does not require this config. Used for QLoRA."},
    )
    ckpt_dir: Optional[str] = field(default=None, metadata={"help": "checkpoint dir for inference."})

@dataclass
class DataArguments:
    data_name: str = field(
        default=None, metadata={"help": "Path to the training data."}
    )
    sentence_eval_gold_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Optional JSON file with gold `cot`/`steps` for sentence-mode evaluation."
        },
    )
    debug_data: bool = field(
        default=False,
        metadata={
            "help": "Enable debug dataset to quickly verify the training process"
        },
    )
    batch_size: int = field(default=1, metadata={"help": "batch size during inference"})

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=28000,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    restore_from: str = field(
        default="",
        metadata={
            "help": "The checkpoint that should be restored from for fine-tuning"
        },
    )
    per_device_train_batch_size: int = field(
        default=1,
    )
    per_device_eval_batch_size: int = field(
        default=1,
    )
    expt_name: str = field(
        default="default",
        metadata={"help": "Experiment name"},
    )
    icot_train_path: str = field(default="/users/k24020023/efficient_cot/icae/code/coconut/icot_gsm8k/train.txt", metadata={"help":"The training data path"})
    num_latent: int = field(default=5, metadata={"help": "The number of latent for training or inference."})
    use_lora: bool = field(default=True, metadata={"help": "Use lora or not."})
    greedy: bool = field(default=False, metadata={"help": "Greedy decoding during inference."})
    exp_mode: bool = field(default=False, metadata={"help": "Use partial number of data. for debugging."})
    exp_data_num: int = field(default=10000, metadata={"help": "The number of data used in exp mode"}) 
    use_prj: bool = field(default=False, metadata={"help": "Use a prj module after the llm for latent generation."}) 
    prj_dim: int = field(default=2048, metadata={"help": "The hidden dim of the projection module."})
    prj_dropout: float = field(default=0.0, metadata={"help": "Dropout ratio of the projection module."})
    prj_no_ln: bool = field(default=False, metadata={"help": "Remove the Layer Norm layer for the projection module."})
    distill_loss_div_std: bool = field(default=False, metadata={"help": "Divide the distillation loss by a std for normallisation."})
    distill_loss_type: str = field(default="smooth_l1", metadata={"help": "Specify the distillation loss. Use smoothL1 by default."})
    distill_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the distillation loss."})
    explain_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the explain loss."})
    explain_loss_backprop_to_llm: bool = field(
        default=True,
        metadata={
            "help": "Whether the auxiliary decoder explain loss backpropagates into the LLM-side latent states and token embeddings. False keeps decoder/pj_in/pj_out trainable while stopping explain-loss gradients into the main model."
        },
    )
    step_diagnostics_enable: bool = field(
        default=False,
        metadata={
            "help": "When enabled, append one JSONL diagnostics row per optimizer step."
        },
    )
    step_diagnostics_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Optional override path for optimizer-step diagnostics JSONL output."
        },
    )
    param_probe_enable: bool = field(
        default=False,
        metadata={
            "help": "When enabled, write lightweight per-step trainable-parameter probe statistics and anomaly snapshots."
        },
    )
    param_probe_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Optional override directory for parameter probe outputs. Defaults to <output_dir>/param_probe."
        },
    )
    param_probe_focus_regex: Optional[str] = field(
        default=None,
        metadata={
            "help": "Optional regex override for anomaly snapshot parameter selection. Summary stats still cover all trainable weight/bias tensors."
        },
    )
    ref_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the distillation loss."})
    inf_latent_iterations: int = field(default=1, metadata={"help": ""})
    inf_num_iterations: int = field(default=5, metadata={"help": "Run multiple times during inference"})
    max_new_tokens: int = field(
        default=256,
        metadata={"help": "Maximum number of new tokens generated during evaluation-time answer decoding."},
    )
    remove_eos: bool = field(default=False, metadata={"help": "Do not add <eos> as a delimiter to split QA."})
    print_ref_model_stats: bool = field(default=False, metadata={"help": "Print some stats for the teacher task."})
    include_last_cot: bool = field(default=False, metadata={"help": "Include the last CoT step in the training data."})
    geometry_object: str = field(
        default="gram",
        metadata={
            "help": "Geometry object selection for geometry-aware training/evaluation helpers: gram, covariance, u_sigma, v_sigma, or difference."
        },
    )
    geometry_window_size: int = field(
        default=3,
        metadata={"help": "Local window size used by geometry-aware helpers and difference diagnostics."},
    )
    geometry_pooling: str = field(
        default="mean",
        metadata={
            "help": "Sentence hidden-state pooling mode: mean, last, or mean_last_proj. Render-only paths treat mean_last_proj as mean."
        },
    )
    geometry_difference_scheme: str = field(
        default="central",
        metadata={
            "help": "Difference-table stencil for geometry_object='difference': central or forward."
        },
    )
    latent_count_mode: str = field(
        default="fixed",
        metadata={"help": "Training/evaluation latent count mode: fixed or sentence."},
    )
    sentence_latent_cap: Optional[int] = field(
        default=None,
        metadata={"help": "Optional cap applied to sentence-derived latent counts."},
    )
    fix_attn_mask: bool = field(default=False, metadata={"help": "Correct a bug about attention mask."})
    log_full: bool = field(default=False, metadata={"help": "Log all losses."})
    print_loss: bool = field(default=True)
    max_token_num: int = field(default=1000, metadata={"help": "Limit the longest data to avoid OOM."})
    trajectory_plot_mode: str = field(
        default="disabled",
        metadata={"help": "Trajectory plotting mode: disabled, train_epoch, or test_checkpoint."},
    )
    trajectory_plot_dir: str = field(
        default="./trajectory_plots",
        metadata={"help": "Root directory used to save trajectory payloads and rendered plots."},
    )
    trajectory_plot_method: str = field(
        default="pca_tsne",
        metadata={"help": "Dimensionality reduction pipeline used by trajectory plotting: pca, pca_tsne, or umap."},
    )
    trajectory_plot_dims: int = field(
        default=3,
        metadata={"help": "Trajectory plot dimensionality. Supported values are 2 or 3."},
    )
    trajectory_plot_max_tasks: int = field(
        default=300,
        metadata={"help": "Maximum number of tasks to visualize. -1 means all available tasks."},
    )
    trajectory_plot_batch_size: int = field(
        default=8,
        metadata={"help": "Batch size used while collecting training-time trajectory caches."},
    )
    trajectory_plot_max_epochs: int = field(
        default=10,
        metadata={"help": "Maximum number of cached epochs to render for train_epoch mode."},
    )
    trajectory_plot_max_new_tokens: int = field(
        default=256,
        metadata={"help": "Maximum number of answer tokens decoded for cached trajectory outputs."},
    )
    trajectory_plot_latent_iterations: int = field(
        default=-1,
        metadata={"help": "Latent rollout depth collected for trajectory plots. -1 falls back to num_latent."},
    )
    trajectory_plot_greedy: bool = field(
        default=True,
        metadata={"help": "Use greedy decoding for cached training-time trajectory predictions."},
    )
    trajectory_plot_dtype: str = field(
        default="float16",
        metadata={"help": "Tensor dtype used when persisting trajectory payloads: float16 or float32."},
    )
    trajectory_plot_decode_latent_steps: bool = field(
        default=False,
        metadata={"help": "Decode each plotted student latent step with the auxiliary decoder and store the text in test_checkpoint payloads."},
    )
    trajectory_plot_decode_max_new_tokens: int = field(
        default=64,
        metadata={"help": "Maximum number of tokens generated per decoded latent step during test_checkpoint plotting."},
    )
    trajectory_plot_decode_greedy: bool = field(
        default=True,
        metadata={"help": "Use greedy decoding for latent-step explanations in test_checkpoint plotting."},
    )
    trajectory_plot_teacher_vr_enabled: bool = field(
        default=False,
        metadata={"help": "Render teacher-only VR/simplex plots in test_checkpoint mode."},
    )
    trajectory_plot_teacher_vr_mode: str = field(
        default="global",
        metadata={"help": "Teacher VR construction mode in test_checkpoint mode: global or local."},
    )
    trajectory_plot_teacher_vr_local_window: int = field(
        default=4,
        metadata={"help": "Window size used by local teacher VR construction."},
    )
    trajectory_plot_teacher_vr_point_mode: str = field(
        default="auto",
        metadata={"help": "Teacher point extraction mode for VR plots: auto, step, or token."},
    )
    trajectory_plot_skip_standard_plots: bool = field(
        default=False,
        metadata={"help": "When true in test_checkpoint mode, skip standard chain plots and render only teacher VR plots."},
    )
    trajectory_plot_render_summary: bool = field(
        default=False,
        metadata={"help": "Render plots/summary/*.html alongside plots/single/*.html in test_checkpoint mode."},
    )
    trajectory_plot_principal_direction_cone_scale: float = field(
        default=1.0,
        metadata={
            "help": (
                "Multiplier for 3D Plotly cone arrowheads used by principal-direction plots. "
                "Only affects 3D rendering."
            )
        },
    )

def print_trainable_parameters(model):
    trainable_parameters = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_parameters += param.numel()
    print(
        f"trainable params: {trainable_parameters} || all params: {all_param} || trainable%: {100 * trainable_parameters / all_param}"
    )
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name, param.shape)


def freeze_model(model):
    for _, param in model.named_parameters():
        param.requires_grad = False

def get_steps(
    ref_input_ids: Union[torch.Tensor, Sequence[Sequence[int]]],
    latent_num: int = 2,
    start_ids: Iterable[int] = (2501, 1134),
    end_id: int = 2511,
    eot_id: int = 128009,
    pad_id: int = 128256,
    stop_ids: Iterable[int] = (128009, 128256),
    trim_at_first_stop: bool = True,
) -> List[List[List[int]]]:
    if isinstance(ref_input_ids, torch.Tensor):
        assert ref_input_ids.dim() == 2, "ref_input_ids should be [B, T]"
        batch = ref_input_ids
        B, T = batch.size()
        as_lists = batch.detach().cpu().tolist()
    else:
        as_lists = ref_input_ids
        B = len(as_lists)

    start_set = set(start_ids)
    stop_set = set(stop_ids)

    result: List[List[List[int]]] = []
    for b in range(B):
        seq: List[int] = list(as_lists[b])
        if trim_at_first_stop:
            for k, tok in enumerate(seq):
                if tok in stop_set:
                    seq = seq[:k]
                    break

        steps_for_sample: List[List[int]] = []
        i = 0
        n = len(seq)
        while i < n:
            tok = seq[i]
            if tok in start_set:
                j = i + 1
                end_pos: Optional[int] = None
                while j < n:
                    if seq[j] == end_id:
                        end_pos = j
                        break
                    if seq[j] in stop_set:
                        break
                    j += 1
                if end_pos is not None:
                    steps_for_sample.append(seq[i:end_pos + 1] + [eot_id])
                    i = end_pos + 1
                    continue
            i += 1
        # >
        max_steps = latent_num
        if len(steps_for_sample) > max_steps:
            kept = steps_for_sample[:max_steps - 1]
            merged: List[int] = []
            for s in steps_for_sample[max_steps - 1:]:
                if len(s) > 0 and s[-1] == eot_id:
                    merged.extend(s[:-1])
                else:
                    merged.extend(s)
            merged.append(eot_id)
            kept.append(merged)
            steps_for_sample = kept
        # <
        elif len(steps_for_sample) < max_steps:
            while len(steps_for_sample) < max_steps:
                steps_for_sample.append([pad_id])
        else:
        # =
            ...

        result.append(steps_for_sample)

    return result

def pad_steps(
    step_list,
    pad_id: int = 128256
):
    max_len = max(len(step) for steps in step_list for step in steps)
    S_max = max(len(steps) for steps in step_list)
    L_max = max(len(step) for steps in step_list for step in steps)
    
    result: List[List[List[int]]] = []
    for steps in step_list:
        padded_steps: List[List[int]] = []
        for step in steps:
            cur = list(step)
            pad_len = L_max - len(cur)
            if pad_len > 0:
                cur = cur + [pad_id] * pad_len
            padded_steps.append(cur)
        while len(padded_steps) < S_max:
            padded_steps.append([pad_id] * L_max)
        result.append(padded_steps)

    return result

def dedup_trailing_pads(explain_embds_list, pad_id=128256):
    if not explain_embds_list:
        return []

    max_len = len(explain_embds_list[0])

    while max_len > 1:
        if all(row[max_len - 2] == pad_id for row in explain_embds_list):
            max_len -= 1
        else:
            break

    return [row[:max_len] for row in explain_embds_list]

class LowRankProjector(nn.Module):
    def __init__(self, input_dim, output_dim, rank=64):
        super(LowRankProjector, self).__init__()
        self.rank = rank
        self.U = nn.Parameter(torch.randn(input_dim, rank))
        self.V = nn.Parameter(torch.randn(rank, output_dim))

    def forward(self, x):
        return torch.matmul(torch.matmul(x, self.U), self.V)


def _from_pretrained_compat(model_wrapper_class, model_name_or_path, **kwargs):
    try:
        return model_wrapper_class.from_pretrained(model_name_or_path, **kwargs)
    except TypeError as exc:
        if "use_flash_attention_2" not in str(exc):
            raise
        retry_kwargs = dict(kwargs)
        retry_kwargs.pop("use_flash_attention_2", None)
        return model_wrapper_class.from_pretrained(model_name_or_path, **retry_kwargs)


def _load_restore_checkpoint(module: nn.Module, restore_from: str):
    restore_path = Path(restore_from).expanduser()
    if not restore_path.exists():
        raise FileNotFoundError(f"Restore checkpoint not found: {restore_path}")

    if restore_path.is_dir():
        safetensors_index_path = restore_path / "model.safetensors.index.json"
        pytorch_index_path = restore_path / "pytorch_model.bin.index.json"
        if safetensors_index_path.exists() or pytorch_index_path.exists():
            try:
                return load_sharded_checkpoint(
                    module,
                    str(restore_path),
                    strict=False,
                    prefer_safe=True,
                )
            except TypeError:
                return load_sharded_checkpoint(
                    module,
                    str(restore_path),
                    strict=False,
                )

        safetensors_path = restore_path / "model.safetensors"
        if safetensors_path.exists():
            state_dict = load_file(str(safetensors_path))
            return module.load_state_dict(state_dict, strict=False)

        pytorch_path = restore_path / "pytorch_model.bin"
        if pytorch_path.exists():
            state_dict = torch.load(str(pytorch_path), map_location="cpu")
            return module.load_state_dict(state_dict, strict=False)

        raise FileNotFoundError(
            f"No supported checkpoint files found in restore directory: {restore_path}"
        )

    suffix = restore_path.suffix.lower()
    if suffix == ".safetensors":
        state_dict = load_file(str(restore_path))
    elif suffix == ".bin":
        state_dict = torch.load(str(restore_path), map_location="cpu")
    else:
        raise ValueError(
            "restore_from must point to a checkpoint directory, a .safetensors file, "
            f"or a .bin file. Got: {restore_path}"
        )
    return module.load_state_dict(state_dict, strict=False)

class CODI(torch.nn.Module):
    def __init__(self, model_args, training_args, lora_config):
        super().__init__()
        self.model_args = model_args
        self.training_args = training_args
        self.model_name = model_args.model_name_or_path
        # import pdb; pdb.set_trace()
        model_wrapper_class = AutoModelForCausalLM 
        if model_args.full_precision:
            self.codi = _from_pretrained_compat(
                model_wrapper_class,
                self.model_name,
                torch_dtype=(
                    torch.float16 if training_args.bf16 is False else torch.bfloat16
                ),
                use_flash_attention_2=False,
                resume_download=True,
            )
        else:
            self.codi = _from_pretrained_compat(
                model_wrapper_class,
                self.model_name,
                torch_dtype=(
                    torch.float16 if training_args.bf16 is False else torch.bfloat16
                ),
                use_flash_attention_2=False,
                resume_download=True,
                quantization_config=transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=False,
                    bnb_4bit_quant_type='nf4',
                ),
            )
        # import pdb; pdb.set_trace()
        if model_args.use_decoder:
            if model_args.decoder_path:
                self.decoder = _from_pretrained_compat(
                    model_wrapper_class,
                    model_args.decoder_path,
                    torch_dtype=(
                        torch.float16 if training_args.bf16 is False else torch.bfloat16
                    ),
                    use_flash_attention_2=False,
                    resume_download=True,
                )
                if self.codi.lm_head.in_features == self.decoder.lm_head.in_features:
                    self.pj_in = nn.Identity()
                else:
                    self.pj_in = nn.Linear(self.codi.lm_head.in_features, self.decoder.lm_head.in_features)
                # self.pj_out = nn.Linear(self.decoder.lm_head.out_features, self.codi.lm_head.out_features)
                input_dim = self.decoder.lm_head.out_features
                output_dim = self.codi.lm_head.out_features
                if input_dim == output_dim:
                    self.pj_out = nn.Identity()
                else:
                    self.pj_out = LowRankProjector(input_dim, output_dim, rank=input_dim // 4)
            else:
                self.decoder = _from_pretrained_compat(
                    model_wrapper_class,
                    self.model_name,
                    torch_dtype=(
                        torch.float16 if training_args.bf16 is False else torch.bfloat16
                    ),
                    use_flash_attention_2=False,
                    resume_download=True,
                )
        
        # import pdb; pdb.set_trace()

        # saved_weights = torch.load(
        #     '/fs-computility/mllm/shared/weixilin/coconut/ckpts/gsm_cot/gsm-cot/checkpoint_13', map_location=torch.device(self.codi.device)
        # )
        # self.codi.load_state_dict(saved_weights, strict=False)
        

        ori_vocab_size = self.codi.config.vocab_size
        self.training = self.model_args.train

        # special tokens to enclose the latent embeddings
        self.pad_token_id = ori_vocab_size
        self.bot_id = ori_vocab_size + 1
        self.eot_id = ori_vocab_size + 2

        self.codi.resize_token_embeddings(
            ori_vocab_size + 3
        )  # dummy values for mem tokens

        self.dim = self.codi.config.hidden_size
        self.num_latent = training_args.num_latent
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)

        # LoRA
        if training_args.use_lora:
            self.codi = get_peft_model(self.codi, lora_config)

        # Projection Layer
        self.use_prj = training_args.use_prj
        self.prj_no_ln = training_args.prj_no_ln
        if training_args.use_prj:
            self.prj = nn.Sequential(
                nn.Dropout(training_args.prj_dropout),
                nn.Linear(self.dim, training_args.prj_dim),
                nn.GELU(),
                nn.Linear(training_args.prj_dim, self.dim),
            )
            if not self.prj_no_ln:
                self.prj.add_module("ln", nn.LayerNorm(self.dim))
                
        # Losses
        self.print_loss = training_args.print_loss
        self.ref_loss_factor = training_args.ref_loss_factor

        # Cross Entropy Loss
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100) 
        
        # Distillation Loss
        self.distill_loss_div_std = training_args.distill_loss_div_std
        self.distill_loss_type = training_args.distill_loss_type
        self.distill_loss_factor = training_args.distill_loss_factor
        if self.distill_loss_type == "smooth_l1":
            self.distill_loss_fct = nn.SmoothL1Loss()
        elif self.distill_loss_type == "l2":
            self.distill_loss_fct = nn.MSELoss()
        else:
            raise NotImplementedError

        # Explain Loss
        self.explain_loss_factor = training_args.explain_loss_factor
        # general 
        self.fix_attn_mask = training_args.fix_attn_mask

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            self.tokenizer.pad_token_id = self.pad_token_id

        if self.training:
            self.init()

    @property
    def config(self):
        if hasattr(self, "codi") and hasattr(self.codi, "config"):
            return self.codi.config
        raise AttributeError("CODI wrapper has no underlying model config.")

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        for module_name in ("codi", "decoder"):
            module = getattr(self, module_name, None)
            if module is not None and hasattr(module, "gradient_checkpointing_enable"):
                module.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
                )
                if hasattr(module, "enable_input_require_grads"):
                    module.enable_input_require_grads()

    def gradient_checkpointing_disable(self):
        for module_name in ("codi", "decoder"):
            module = getattr(self, module_name, None)
            if module is not None and hasattr(module, "gradient_checkpointing_disable"):
                module.gradient_checkpointing_disable()

    def get_embd(self, model, model_name):
        try:
            if "pythia" in model_name.lower():
                return model.get_base_model().gpt_neox.embed_in
            elif "gpt2" in model_name.lower():
                try:
                    return model.get_base_model().transformer.wte
                except Exception: # no lora
                    return model.transformer.wte
            else:
                try:
                    return model.get_base_model().model.embed_tokens
                except Exception: # no lora
                    return model.model.embed_tokens
        except AttributeError:
            if "pythia" in model_name:
                return model.gpt_neox.embed_in
            raise NotImplementedError

    def _explain_loss_backprop_to_llm(self) -> bool:
        return bool(getattr(self.training_args, "explain_loss_backprop_to_llm", True))

    def _build_explain_decoder_inputs(
        self,
        latent_embd: torch.Tensor,
        indices: torch.LongTensor,
    ) -> torch.Tensor:
        explain_latent = latent_embd
        explain_token_embds = self.get_embd(self.codi, self.model_name)(indices)
        if not self._explain_loss_backprop_to_llm():
            explain_latent = explain_latent.detach()
            explain_token_embds = explain_token_embds.detach()
        explain_embds = torch.concat([explain_latent, explain_token_embds], dim=1)
        if self.model_args.decoder_path:
            explain_embds = self.pj_in(explain_embds)
        return explain_embds

    def _decoder_only_fastpath_enabled(self) -> bool:
        return bool(
            getattr(self.model_args, "use_decoder", False)
            and getattr(self.training_args, "decoder_only_fastpath", False)
        )

    def _select_base_explain_indices(
        self,
        *,
        forward_idx: int,
        explain_step_ids: Optional[torch.LongTensor],
        explain_step_mask: Optional[torch.Tensor],
        steps_pad_list: Optional[List[List[List[int]]]],
    ) -> torch.LongTensor:
        if explain_step_ids is not None:
            if forward_idx >= explain_step_ids.size(1):
                raise ValueError(
                    f"Explain step index {forward_idx} exceeds prepared step count "
                    f"{explain_step_ids.size(1)}."
                )
            indices = explain_step_ids[:, forward_idx, :].clone()
            if explain_step_mask is not None:
                invalid_rows = ~explain_step_mask[:, forward_idx]
                if invalid_rows.any():
                    indices[invalid_rows] = self.tokenizer.pad_token_id
            explain_rows = dedup_trailing_pads(
                indices.detach().cpu().tolist(),
                pad_id=self.tokenizer.pad_token_id,
            )
            return torch.tensor(
                explain_rows,
                dtype=torch.long,
                device=self.codi.device,
            )

        if steps_pad_list is None:
            raise ValueError(
                "Decoder-only base training requires either prepared explain_step_ids "
                "or ref_input_ids-derived explain steps."
            )
        if not steps_pad_list or forward_idx >= len(steps_pad_list[0]):
            raise ValueError(
                f"Explain step index {forward_idx} exceeds prepared step count "
                f"{0 if not steps_pad_list else len(steps_pad_list[0])}."
            )
        explain_embds_list = [steps[forward_idx] for steps in steps_pad_list]
        explain_embds_list = dedup_trailing_pads(
            explain_embds_list,
            pad_id=self.tokenizer.pad_token_id,
        )
        return torch.tensor(
            explain_embds_list,
            dtype=torch.long,
            device=self.codi.device,
        )

    def _compute_base_explain_step_loss(
        self,
        *,
        latent_embd: torch.Tensor,
        forward_idx: int,
        explain_step_ids: Optional[torch.LongTensor],
        explain_step_mask: Optional[torch.Tensor],
        steps_pad_list: Optional[List[List[List[int]]]],
    ):
        indices = self._select_base_explain_indices(
            forward_idx=forward_idx,
            explain_step_ids=explain_step_ids,
            explain_step_mask=explain_step_mask,
            steps_pad_list=steps_pad_list,
        )
        explain_embds = self._build_explain_decoder_inputs(latent_embd, indices)
        prefix = torch.full(
            (indices.size(0), 1),
            -570,
            dtype=indices.dtype,
            device=indices.device,
        )
        indices_with_prefix = torch.cat([prefix, indices], dim=1)
        explain_attention_mask = indices_with_prefix != self.tokenizer.pad_token_id
        explain_labels = indices_with_prefix.clone().masked_fill(
            (indices_with_prefix == -570)
            | (indices_with_prefix == self.tokenizer.pad_token_id),
            -100,
        )

        with autocast(dtype=torch.bfloat16):
            explain_outputs = self.decoder(
                inputs_embeds=explain_embds,
                attention_mask=explain_attention_mask,
                output_hidden_states=True,
            )
        explain_logits = explain_outputs.logits
        if self.model_args.decoder_path:
            explain_logits = self.pj_out(explain_logits)

        shift_explain_logits = explain_logits[..., :-1, :].contiguous().view(
            -1,
            explain_logits.size(-1),
        )
        shift_explain_labels = explain_labels[..., 1:].contiguous().view(-1)
        if (shift_explain_labels != -100).sum() == 0:
            return shift_explain_logits.sum() * 0.0, 0
        explain_loss = self.loss_fct(shift_explain_logits, shift_explain_labels)
        return explain_loss, 1

    def _build_decoder_only_outputs(
        self,
        explain_loss_total: torch.Tensor,
        *,
        logits=None,
        extra_outputs: Optional[dict] = None,
    ) -> dict:
        # Decoder-only fastpath intentionally skips the answer/teacher losses.
        zero = explain_loss_total.new_zeros(())
        step_diagnostic_grad_terms = {
            "ce_loss": zero,
            "distill_loss": zero,
            "ref_ce_loss": zero,
            "explain_loss": explain_loss_total,
        }
        outputs = {
            "loss": explain_loss_total,
            "logits": logits,
            "decoder_full_loss": explain_loss_total.detach(),
            "ce_loss": zero.detach(),
            "distill_loss": zero.detach(),
            "ref_ce_loss": zero.detach(),
            "explain_loss": explain_loss_total.detach(),
            "_step_diagnostic_grad_terms": step_diagnostic_grad_terms,
        }
        if extra_outputs:
            outputs.update(extra_outputs)
        return outputs

    def _forward_decoder_only_fastpath(
        self,
        *,
        encoder_input_ids: torch.LongTensor,
        encoder_attention_mask: Optional[torch.LongTensor],
        ref_input_ids: Optional[torch.LongTensor],
        num_latent: int,
        explain_step_ids: Optional[torch.LongTensor],
        explain_step_mask: Optional[torch.Tensor],
    ) -> dict:
        past_key_values = None
        outputs = self.codi(
            input_ids=encoder_input_ids,
            use_cache=True,
            output_hidden_states=True,
            past_key_values=past_key_values,
            attention_mask=encoder_attention_mask,
        )
        past_key_values = outputs.past_key_values
        latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)

        steps_pad_list = None
        if explain_step_ids is None:
            if ref_input_ids is None:
                raise ValueError(
                    "Decoder-only base training requires explain_step_ids or ref_input_ids."
                )
            if "llama" in self.model_args.model_name_or_path.lower():
                steps_list = get_steps(ref_input_ids, num_latent + 1)
                steps_pad_list = pad_steps(steps_list)
            elif "qwen" in self.model_args.model_name_or_path.lower():
                raise ValueError(
                    "Qwen decoder fallback requires prepared explain_step_ids; "
                    "use --use_decoder False for standard CODI training."
                )
            elif "gpt" in self.model_args.model_name_or_path.lower():
                steps_list = get_steps(
                    ref_input_ids,
                    num_latent + 1,
                    start_ids=(16791, 9959),
                    end_id=4211,
                    eot_id=self.tokenizer.eos_token_id,
                    pad_id=self.tokenizer.pad_token_id,
                    stop_ids=(
                        self.tokenizer.eos_token_id,
                        self.tokenizer.pad_token_id,
                    ),
                )
                steps_pad_list = pad_steps(
                    steps_list,
                    pad_id=self.tokenizer.pad_token_id,
                )
            else:
                raise ValueError("no implementaion")

        explain_loss_total = latent_embd.new_zeros(())
        effective_steps_cnt = 0
        forward_idx = 0

        if self.use_prj:
            with autocast(dtype=torch.bfloat16, enabled=True):
                latent_embd = self.prj(latent_embd)

        explain_loss, effective_step = self._compute_base_explain_step_loss(
            latent_embd=latent_embd,
            forward_idx=forward_idx,
            explain_step_ids=explain_step_ids,
            explain_step_mask=explain_step_mask,
            steps_pad_list=steps_pad_list,
        )
        explain_loss_total += explain_loss
        effective_steps_cnt += effective_step
        forward_idx += 1

        for _ in range(num_latent):
            with autocast(dtype=torch.bfloat16):
                outputs = self.codi(
                    inputs_embeds=latent_embd,
                    use_cache=True,
                    output_hidden_states=True,
                    past_key_values=past_key_values,
                )
            past_key_values = outputs.past_key_values
            latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
            if self.use_prj:
                with autocast(dtype=torch.bfloat16, enabled=True):
                    latent_embd = self.prj(latent_embd)

            explain_loss, effective_step = self._compute_base_explain_step_loss(
                latent_embd=latent_embd,
                forward_idx=forward_idx,
                explain_step_ids=explain_step_ids,
                explain_step_mask=explain_step_mask,
                steps_pad_list=steps_pad_list,
            )
            explain_loss_total += explain_loss
            effective_steps_cnt += effective_step
            forward_idx += 1

        explain_loss_total *= self.explain_loss_factor
        explain_loss_total /= max(1.0, effective_steps_cnt)
        return self._build_decoder_only_outputs(explain_loss_total)

    def init(self):
        print_trainable_parameters(self)
        if (
            self.training_args.restore_from is not None
            and self.training_args.restore_from != ""
        ):
            print(
                f"Loading from the pretrained checkpoint: {self.training_args.restore_from}..."
            )
            incompatible = _load_restore_checkpoint(self, self.training_args.restore_from)
            if incompatible is not None:
                missing = getattr(incompatible, "missing_keys", [])
                unexpected = getattr(incompatible, "unexpected_keys", [])
                if missing:
                    print(
                        "Restore checkpoint missing keys (first 10): "
                        f"{missing[:10]}"
                    )
                if unexpected:
                    print(
                        "Restore checkpoint unexpected keys (first 10): "
                        f"{unexpected[:10]}"
                    )
            print(f"Finished loading from {self.training_args.restore_from}")

    def forward(
        self,
        encoder_input_ids: torch.LongTensor = None,
        decoder_input_ids: torch.LongTensor = None,
        ref_input_ids: torch.LongTensor = None,
        labels: Optional[torch.LongTensor] = None,
        student_latent_count: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.LongTensor] = None,
        ref_answer_position: Optional[torch.LongTensor] = None,
        model_answer_position: Optional[torch.LongTensor] = None,
        ref_attention_mask: Optional[torch.LongTensor] = None,
        ref_labels: torch.LongTensor = None,
        explain_step_ids: Optional[torch.LongTensor] = None,
        explain_step_mask: Optional[torch.Tensor] = None,
        step: int = None,
        step_ratio: float = None
    ):
        latent_count_mode = getattr(self.training_args, "latent_count_mode", "fixed").lower()
        if latent_count_mode == "sentence":
            if student_latent_count is None:
                raise ValueError(
                    "student_latent_count is required when latent_count_mode='sentence'."
                )
            batch_latent_counts = student_latent_count.detach().view(-1)
            if batch_latent_counts.numel() == 0:
                num_latent = 0
            else:
                min_latent = int(batch_latent_counts.min().item())
                max_latent = int(batch_latent_counts.max().item())
                if min_latent != max_latent:
                    raise ValueError(
                        "sentence-mode training expects each batch to share one latent count. "
                        "Use bucketed batching to group examples by count."
                    )
                num_latent = max_latent
        else:
            num_latent = self.num_latent

        if self._decoder_only_fastpath_enabled():
            return self._forward_decoder_only_fastpath(
                encoder_input_ids=encoder_input_ids,
                encoder_attention_mask=encoder_attention_mask,
                ref_input_ids=ref_input_ids,
                num_latent=num_latent,
                explain_step_ids=explain_step_ids,
                explain_step_mask=explain_step_mask,
            )

        if not self.fix_attn_mask:
            ref_attention_mask = None
        
        # Encode the question
        past_key_values = None
        outputs = self.codi(input_ids=encoder_input_ids, use_cache=True, output_hidden_states=True, past_key_values=past_key_values, attention_mask=encoder_attention_mask)
        past_key_values = outputs.past_key_values
        latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1) # as the next input
        # import pdb; pdb.set_trace()
        
        if self.model_args.use_decoder:
            forward_idx = 0
            explain_loss_total = latent_embd.new_zeros(())
            effective_steps_cnt = 0
            steps_pad_list = None
            if explain_step_ids is None:
                if "llama" in self.model_args.model_name_or_path.lower():
                    steps_list = get_steps(ref_input_ids, num_latent + 1)
                    steps_pad_list = pad_steps(steps_list)
                elif "qwen" in self.model_args.model_name_or_path.lower():
                    raise ValueError(
                        "Qwen decoder fallback requires prepared explain_step_ids; "
                        "use --use_decoder False for standard CODI training."
                    )
                elif 'gpt' in self.model_args.model_name_or_path.lower():
                    steps_list = get_steps(ref_input_ids, num_latent + 1, start_ids=(16791, 9959), end_id=4211,
                                           eot_id=self.tokenizer.eos_token_id, pad_id=self.tokenizer.pad_token_id,
                                           stop_ids=(self.tokenizer.eos_token_id, self.tokenizer.pad_token_id))
                    steps_pad_list = pad_steps(steps_list, pad_id=self.tokenizer.pad_token_id)

                else:
                    raise ValueError("no implementaion")
        
        if self.use_prj:
            with autocast(dtype=torch.bfloat16, enabled=True):
                latent_embd = self.prj(latent_embd)
            # latent_embd = self.prj(latent_embd)


        if self.model_args.use_decoder:
            explain_loss, effective_step = self._compute_base_explain_step_loss(
                latent_embd=latent_embd,
                forward_idx=forward_idx,
                explain_step_ids=explain_step_ids,
                explain_step_mask=explain_step_mask,
                steps_pad_list=steps_pad_list,
            )
            forward_idx += 1
            effective_steps_cnt += effective_step
            explain_loss_total += explain_loss

        len_pred_loss = 0
        dynamic_mask = None
        if self.fix_attn_mask:
            dynamic_mask = torch.ones(
                (encoder_attention_mask.size(0), num_latent),
                device=ref_labels.device,
            )

        # Iterate over the latent embeddings
        distill_loss_total = 0
        ce_loss_total = 0

        with torch.no_grad():
            ref_outputs = self.codi(input_ids=ref_input_ids, output_hidden_states=True, attention_mask=ref_attention_mask)
        ref_outputs_with_grad = self.codi(input_ids=ref_input_ids, output_hidden_states=True, attention_mask=ref_attention_mask) 
        
        # Formatting for deprecated exps
        ref_outputs_list = [ref_outputs] 
        ref_input_ids = [ref_input_ids] 

        # Process the position tensor
        # Normalise the position definition 
        if "llama" in self.model_name.lower() or "qwen" in self.model_name.lower(): # there is one more token standing for " " 
            model_answer_position = model_answer_position + 1
            ref_answer_position = ref_answer_position + 1
       
        # For DEBUG: Print the probability of the teacher task to predict the correct answer
        if self.training_args.print_ref_model_stats:
            for i, (ref_inputs, ref_outputs) in enumerate(zip(ref_input_ids, ref_outputs_list)):
                # evalutae the reference model
                if len(ref_outputs_list) > 1:
                    pos = ref_answer_position[i]
                else:
                    pos = ref_answer_position
                ref_probs = torch.nn.functional.softmax(ref_outputs.logits, dim=-1)
                input_positions = (pos-1).unsqueeze(1).unsqueeze(1).expand(-1, -1, ref_probs.size(2))
                ref_probs_at_positions = ref_probs.gather(1, input_positions)
                probe_positions_positions = pos.unsqueeze(1)
                probe_positions = ref_inputs.gather(1, probe_positions_positions).unsqueeze(1)
                ref_probs_of_target = ref_probs_at_positions.gather(2, probe_positions)
                print(f'stage{i}: mean of the prob of the target token: {ref_probs_of_target.mean()}')
        
        # the model answer position is the position of the eot token to predict the first token of the response
        model_answer_position = model_answer_position - 1
        ref_answer_position = ref_answer_position -1

        distill_loss = latent_embd.new_zeros(())
        ce_loss = latent_embd.new_zeros(())
        logits = None

        def _compute_student_answer_losses(
            current_past_key_values,
            latent_attention_mask,
        ):
            embds = self.get_embd(self.codi, self.model_name)(decoder_input_ids)

            final_attention_mask = latent_attention_mask
            if final_attention_mask is not None:
                decoder_mask = torch.ones(
                    (embds.size(0), embds.size(1)),
                    dtype=torch.bool,
                    device=final_attention_mask.device,
                )
                final_attention_mask = torch.cat(
                    (encoder_attention_mask, final_attention_mask, decoder_mask),
                    dim=1,
                ).bool()

            with autocast(dtype=torch.bfloat16):
                student_outputs = self.codi(
                    inputs_embeds=embds,
                    use_cache=True,
                    output_hidden_states=True,
                    past_key_values=current_past_key_values,
                    attention_mask=final_attention_mask,
                )
            ref_outputs = ref_outputs_list[0]

            answer_distill_loss = embds.new_zeros(())
            for out, ref_out in zip(student_outputs.hidden_states, ref_outputs.hidden_states):
                ref_selected = ref_out.gather(
                    1,
                    ref_answer_position.unsqueeze(-1).unsqueeze(-1).expand(
                        -1, -1, ref_out.size(-1)
                    ),
                )
                out_selected = out.gather(
                    1,
                    model_answer_position.unsqueeze(-1).unsqueeze(-1).expand(
                        -1, -1, out.size(-1)
                    ),
                )

                distill_loss_tmp = self.distill_loss_fct(
                    out_selected,
                    ref_selected.detach(),
                )
                if self.distill_loss_div_std:
                    if self.distill_loss_type == "l2":
                        distill_loss_tmp /= ref_selected.std()
                    distill_loss_tmp /= ref_selected.std()
                answer_distill_loss += distill_loss_tmp

            answer_distill_loss /= len(student_outputs.hidden_states)

            logits = student_outputs.logits
            effective_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
            target_ids = labels[:, 1:].reshape(-1)
            answer_ce_loss = self.loss_fct(effective_logits, target_ids)
            return student_outputs, answer_distill_loss, answer_ce_loss

        if num_latent != 0:
            for i in range(num_latent):
                # Implicit CoT generation
                # import pdb; pdb.set_trace()
                with autocast(dtype=torch.bfloat16):
                    outputs = self.codi(inputs_embeds=latent_embd, use_cache=True, output_hidden_states=True, past_key_values=past_key_values)
                # outputs = self.codi(inputs_embeds=latent_embd, use_cache=True, output_hidden_states=True, past_key_values=past_key_values)
                past_key_values = outputs.past_key_values
                latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
                if self.use_prj:
                    with autocast(dtype=torch.bfloat16, enabled=True):
                        latent_embd = self.prj(latent_embd)
                    # latent_embd = self.prj(latent_embd)

                if self.model_args.use_decoder:
                    explain_loss, effective_step = self._compute_base_explain_step_loss(
                        latent_embd=latent_embd,
                        forward_idx=forward_idx,
                        explain_step_ids=explain_step_ids,
                        explain_step_mask=explain_step_mask,
                        steps_pad_list=steps_pad_list,
                    )
                    forward_idx += 1
                    effective_steps_cnt += effective_step
                    explain_loss_total += explain_loss

                

                # Calculate the distillation loss
                if i == num_latent - 1: # the last latent embedding
                    # Decode the final answer in natural language
                    outputs, distill_loss, ce_loss = _compute_student_answer_losses(
                        past_key_values,
                        dynamic_mask,
                    )
                    logits = outputs.logits
                    
                    if self.print_loss:
                        print(f'latent{i}: distill_loss={distill_loss}')

                    distill_loss_total += distill_loss

                    # Calculate the CE loss for the student task
                    if i == num_latent - 1:
                        ce_loss_total += ce_loss
        else:
            outputs, distill_loss, ce_loss = _compute_student_answer_losses(
                past_key_values,
                dynamic_mask,
            )
            logits = outputs.logits
            distill_loss_total += distill_loss
            ce_loss_total += ce_loss

        # Calculate the CE loss for the teacher task
        ref_ce_loss = 0
        ref_logits = ref_outputs_with_grad.logits
        effective_ref_logits = ref_logits[:, :-1, :]
        effective_ref_logits = effective_ref_logits.reshape(-1, ref_logits.size(-1))
        ref_target_ids = ref_labels[:, 1:].reshape(-1)
        ref_ce_loss = self.loss_fct(effective_ref_logits, ref_target_ids)
        ref_ce_loss *= self.ref_loss_factor 

        # Weigh the distillation loss
        distill_loss *= self.distill_loss_factor
        distill_loss_total *= self.distill_loss_factor
        if self.model_args.use_decoder:
            explain_loss_total *= self.explain_loss_factor
            explain_loss_total /= max(1.0, effective_steps_cnt)

        if self.print_loss:
            if self.model_args.use_decoder:
                print(f'loss={ce_loss+distill_loss}, ce_loss={ce_loss}, distill_loss={distill_loss}, ce_loss_total={ce_loss_total}, distill_loss_total={distill_loss_total}, ref_ce_loss={ref_ce_loss}, explain_loss={explain_loss_total}')    
            else:
                print(f'loss={ce_loss+distill_loss}, ce_loss={ce_loss}, distill_loss={distill_loss}, ce_loss_total={ce_loss_total}, distill_loss_total={distill_loss_total}, ref_ce_loss={ref_ce_loss}')

        loss = ce_loss_total + distill_loss_total + ref_ce_loss

        if self.model_args.use_decoder:
            explain_loss_total = torch.as_tensor(explain_loss_total, device=loss.device, dtype=loss.dtype)
            loss += explain_loss_total
        step_diagnostic_grad_terms = {
            "ce_loss": ce_loss_total,
            "distill_loss": distill_loss_total,
            "ref_ce_loss": ref_ce_loss,
        }
        if self.model_args.use_decoder:
            step_diagnostic_grad_terms["explain_loss"] = explain_loss_total
        # import pdb; pdb.set_trace()
        if ce_loss_total != 0:
            ce_loss_total = ce_loss_total.detach()
        if distill_loss_total != 0:
            distill_loss_total = distill_loss_total.detach()
        if ref_ce_loss != 0:
            ref_ce_loss = ref_ce_loss.detach()
        if self.model_args.use_decoder:
            if explain_loss_total != 0:
                explain_loss_total = explain_loss_total.detach()
        # print(f"{ce_loss_total=}, {distill_loss_total=}, {ref_ce_loss=}, {explain_loss_total}")

        if self.model_args.use_decoder:
            return {
                "loss": loss,
                "logits": logits,
                "ce_loss": ce_loss_total,
                "distill_loss": distill_loss_total,
                "ref_ce_loss": ref_ce_loss,
                "explain_loss": explain_loss_total,
                "_step_diagnostic_grad_terms": step_diagnostic_grad_terms,
            }
        else:
            return {
                "loss": loss,
                "logits": logits,
                "ce_loss": ce_loss_total,
                "distill_loss": distill_loss_total,
                "ref_ce_loss": ref_ce_loss,
                "_step_diagnostic_grad_terms": step_diagnostic_grad_terms,
            }
