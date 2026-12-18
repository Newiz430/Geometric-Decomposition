# Geometric Decomposition of Reasoning Logic in Latent Spaces

<div align="center">

[![Demo](https://img.shields.io/badge/Demo-page-purple?style=for-the-badge&logo=moleculer)](https://newiz430.github.io/Geometric-Decomposition)
[![Github](https://img.shields.io/badge/GitHub-repo-blue?style=for-the-badge&logo=github)](https://github.com/Newiz430/Geometric-Decomposition)
[![Paper](https://img.shields.io/badge/Paper-2612.28819-red?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.28819)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face%20Papers-Link-yellow?style=for-the-badge&logo=huggingface)](https://huggingface.co/papers/2612.28819)

</div>

Code implementation and results of [Geometric Decomposition of Reasoning Logic in Latent Spaces](https://arxiv.org/abs/2612.28819). We introduce a geometric decomposition of latent reasoning chains, linking their principal directions to the core logical form and their orthogonal subspaces to semantic transitions in reasoning.

We theoretically and empirically show that outcome-based supervision can cause intermediate latent states to converge toward a single "ideal exit", leading to spectral collapse. To mitigate this collapse, we align latent reasoning with the principal direction of language CoT and uniformly expand the orthogonal subspace, improving reasoning accuracy on difficult mathematical problems.

<img src="fig/fig1.png"/>

# 3-D plots

The result plotly diagrams can be found in `./plots/`.

> :warning:Note: Plotly cannot directly render in the online preview mode. Download the directories under `./plots/` (with assets) and open the HTMLs instead. We highly recommend our [demo page](https://newiz430.github.io/Geometric-Decomposition) as a better viewing solution.

<img src="fig/fig5.gif" alt="fig5" style="zoom:67%;" />

## Question groups in $\S2.1$ and $\S B.1$

`./plots/fig2_l3_8b/questions/` gives the three question groups created from GSM8K and MATH. Each `.json` file contains 60 questions. Each group consists of 20 consecutive questions: the first 10 employ reasoning template 1 and the last 10 employ reasoning template 2.

# Quantitative results

Just open the JSONs in any folder under `./results/` and search for the key `final_accuracy`.

# Reproduction

## Environment variables

```sh
export HF_HOME=<HF_CACHE_PATH>/hf_cache
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset TRANSFORMERS_CACHE
export RUN_ROOT=./results
```

## Getting started with Llama 3.2-1B-Instruct, MATH

```sh
MATH_TRAIN=<DATASET_PATH>/processed/math/math_train.json
MATH_TEST=<DATASET_PATH>/processed/math/math_test.json

MODEL=<MODEL_CKPT_PATH>/Llama-3.2-1B-Instruct
NPROC_PER_NODE=2 # How many cuda devices you want to use
CUDA_VISIBLE_DEVICES=0,1
PRJ_DIM=2048
EPOCHS=10
LR=8e-4
NUM_LATENT=6 # number of latent states
SEED=11
TRAIN_BATCH_SIZE=4
GRAD_ACCUMULATION=8

# Latent-LM + answer distillation (CODI)
EXPT_NAME=l1b_math_ad
torchrun --standalone --nnodes 1 --nproc_per_node $NPROC_PER_NODE gd/train_external_new.py --output_dir $RUN_ROOT --expt_name $EXPT_NAME --logging_dir $RUN_ROOT/$EXPT_NAME/tensorboard --logging_steps 10 --model_name_or_path $MODEL --data_name $MATH_TRAIN --seed $SEED --model_max_length 2048 --per_device_train_batch_size $TRAIN_BATCH_SIZE --gradient_accumulation_steps $GRAD_ACCUMULATION --bf16 --num_train_epochs $EPOCHS --learning_rate $LR --max_grad_norm 2.0 --use_lora True --lora_r 128 --lora_alpha 32 --lora_init --save_strategy no --save_safetensors False --save_total_limit 1 --weight_decay 0.1 --warmup_ratio 0.03 --lr_scheduler_type cosine --do_train --report_to tensorboard --num_latent $NUM_LATENT --logging_strategy steps --use_prj True --prj_dim $PRJ_DIM --prj_dropout 0.0 --distill_loss_div_std True --exp_mode False --exp_data_num 200 --remove_eos True --print_ref_model_stats False --max_token_num 2048 --include_last_cot False --use_decoder False --trajectory_plot_mode disabled --deepspeed gd/configs/deepspeed_zero3_bf16.json --distill_loss_factor 20 --ref_loss_factor 1.0

# Latent-LM + geometric decomposition
EXPT_NAME=l1b_math_gd
torchrun --standalone --nnodes 1 --nproc_per_node $NPROC_PER_NODE gd/train_speckl.py --output_dir $RUN_ROOT --expt_name $EXPT_NAME --logging_dir $RUN_ROOT/$EXPT_NAME/tensorboard --logging_steps 10 --model_name_or_path $MODEL --data_name $MATH_TRAIN ---seed $SEED --model_max_length 2048 --per_device_train_batch_size 4 --gradient_accumulation_steps 8 --bf16 --num_train_epochs $EPOCHS --learning_rate $LR --max_grad_norm 2.0 --use_lora True --lora_r 128 --lora_alpha 32 --lora_init --save_strategy no --save_safetensors False --save_total_limit 1 --weight_decay 0.1 --warmup_ratio 0.03 --lr_scheduler_type cosine --do_train --report_to tensorboard --num_latent $NUM_LATENT --logging_strategy steps --use_prj True --prj_dim $PRJ_DIM --prj_dropout 0.0 --distill_loss_div_std True --exp_mode False --exp_data_num 200 --remove_eos True --print_ref_model_stats False --max_token_num 2048 --include_last_cot False --trajectory_plot_mode disabled --deepspeed gd/configs/deepspeed_zero3_bf16.json --use_decoder False --distill_loss_factor 0 --ref_loss_factor 1.0 --geometry_enable False --speckl_min_chain_length 2 --speckl_warmup_ratio 0.03 --speckl_eps_prob 1e-8 --speckl_factor 0.1

# test
python gd/test.py --data_name $MATH_TEST --output_dir $RUN_ROOT/${EXPT_NAME}_eval --model_name_or_path $MODEL --ckpt_dir $RUN_ROOT/$EXPT_NAME/$(basename "$MODEL")/ep_${EPOCHS}/lr_${LR}/seed_${SEED} --seed $SEED --model_max_length 2048 --bf16 --lora_r 128 --lora_alpha 32 --lora_init --batch_size 16 --greedy True --num_latent $NUM_LATENT --use_prj True --prj_dim $PRJ_DIM --prj_no_ln False --prj_dropout 0.0 --inf_latent_iterations $NUM_LATENT --inf_num_iterations 1 --remove_eos True --use_lora True --include_last_cot False --trajectory_plot_mode disabled
```

Check the accuracy:

```sh
grep -n '"accuracy"\|"final_accuracy"' $RUN_ROOT/${EXPT_NAME}_eval/math_test.json
```

## Changing configs

### Datasets

* NuminaMath-CoT:

```sh
NUMINA_TRAIN=<DATASET_PATH>/processed/numinamath_cot/numinamath_cot_train.json
NUMINA_TEST=<DATASET_PATH>/processed/numinamath_cot/numinamath_cot_test.json

EXPT_NAME=l1b_numina_gd
torchrun --standalone --nnodes 1 --nproc_per_node $NPROC_PER_NODE gd/train_speckl_numina.py ... --data_name $NUMINA_TRAIN --train_data_fraction 0.1
# test
python gd/test.py ... --data_name $NUMINA_TEST
```

* CommonsenseQA: 

```sh
COMMON_TRAIN=<DATASET_PATH>/processed/commonsense/commonsense_cot_train.json
COMMON_TEST=<DATASET_PATH>/processed/commonsense/commonsense_cot_dev.json
EPOCHS=3

EXPT_NAME=l1b_common_gd
torchrun --standalone --nnodes 1 --nproc_per_node $NPROC_PER_NODE gd/train_speckl.py ... --data_name $COMMON_TRAIN --model_max_length 512 --max_token_num 512
# test
python gd/test.py ... --data_name $COMMON_TEST --model_max_length 512
```

* GSM8k-Aug:

```sh
GSM_TRAIN=<DATASET_PATH>/processed/gsm_train.json
GSM_TEST=<DATASET_PATH>/processed/gsm_test.json
TRAIN_BATCH_SIZE=32
GRAD_ACCUMULATION=2

EXPT_NAME=l1b_gsm8k_gd
torchrun --standalone --nnodes 1 --nproc_per_node $NPROC_PER_NODE gd/train_speckl.py ... --data_name $GSM_TRAIN --model_max_length 512 --max_token_num 200
# test
python gd/test.py ... --data_name $GSM_TEST --model_max_length 512
```

### Models

* Llama 3.1-8B-Instruct:

```sh
MODEL=<MODEL_CKPT_PATH>/Llama-3.1-8B-Instruct
NPROC_PER_NODE=8
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
PRJ_DIM=4096
EPOCHS=6
LR=1e-4
TRAIN_BATCH_SIZE=1
GRAD_ACCUMULATION=8

EXPT_NAME=l8b_math_gd
torchrun --standalone --nnodes 1 --nproc_per_node $NPROC_PER_NODE gd/train_speckl.py ... --speckl_factor 0.01
# test
python gd/test.py ... --batch_size 8
```

* Qwen 3-0.6B:

```sh
MODEL=<MODEL_CKPT_PATH>/Qwen3-0.6B
PRJ_DIM=1024

EXPT_NAME=q0.6b_math_gd
torchrun --standalone --nnodes 1 --nproc_per_node $NPROC_PER_NODE gd/train_speckl.py ... --speckl_factor 0.01
```

* Qwen 3-8B:

```sh
MODEL=<MODEL_CKPT_PATH>/Qwen3-8B
NPROC_PER_NODE=8
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
PRJ_DIM=4096
EPOCHS=6
LR=1e-4
TRAIN_BATCH_SIZE=1
GRAD_ACCUMULATION=8

EXPT_NAME=q8b_math_gd
torchrun --standalone --nnodes 1 --nproc_per_node $NPROC_PER_NODE gd/train_speckl.py ... --speckl_factor 0.05
# test
python gd/test.py ... --batch_size 8
```



## CoT-SFT reproduction

```sh
MATH_TRAIN=<DATASET_PATH>/processed/math/math_train.json
MATH_TEST=<DATASET_PATH>/processed/math/math_test.json

MODEL=<MODEL_CKPT_PATH>/Llama-3.2-1B-Instruct
NPROC_PER_NODE=2 # How many cuda devices you want to use
CUDA_VISIBLE_DEVICES=0,1
EPOCHS=10
LR=8e-4
SEED=11
TRAIN_BATCH_SIZE=4
GRAD_ACCUMULATION=8

EXPT_NAME=l1b_math_cotsft
torchrun --standalone --nnodes 1 --nproc_per_node $NPROC_PER_NODE gd/train_cot.py --output_dir $RUN_ROOT --expt_name $EXPT_NAME --logging_dir $RUN_ROOT/$EXPT_NAME/tensorboard --logging_steps 10 --model_name_or_path $MODEL --data_name $MATH_TRAIN --seed $SEED --model_max_length 2048 --per_device_train_batch_size $TRAIN_BATCH_SIZE --gradient_accumulation_steps $GRAD_ACCUMULATION --bf16 --num_train_epochs $EPOCHS --learning_rate $LR --max_grad_norm 2.0 --use_lora True --lora_r 128 --lora_alpha 32 --lora_init --save_strategy no --save_safetensors False --save_total_limit 1 --weight_decay 0.1 --warmup_ratio 0.03 --lr_scheduler_type cosine --do_train --report_to tensorboard --logging_strategy steps --exp_mode False --exp_data_num 200 --remove_eos True --max_token_num 2048 --include_last_cot False --trajectory_plot_mode disabled --deepspeed $PROJECT_ROOT/CODI/configs/deepspeed_zero3_bf16.json --sft_mode cot

# test
MAX_TOKENS=2048 # 2048 tokens are enough for all models and datasets
TEST_BATCH_SIZE=32

python gd/test_cot.py --data_name $MATH_TEST --output_dir $RUN_ROOT/${EXPT_NAME}_eval --model_name_or_path $MODEL --ckpt_dir $RUN_ROOT/$EXPT_NAME/$(basename "$MODEL")/ep_${EPOCHS}/lr_${LR}/seed_${SEED} --seed $SEED --model_max_length 2048 --bf16 --lora_r 128 --lora_alpha 32 --lora_init --batch_size $TEST_BATCH_SIZE --greedy True --inf_num_iterations 1 --max_new_tokens $MAX_TOKENS --base_eval_mode cot --trajectory_plot_mode disabled
```



# Citation

Please consider citing our work if it helps:

```
@article{geometric-decomposition,
  title={Geometric Decomposition of Reasoning Logic in Latent Spaces}, 
  author={Zhao, Ziwen and He, Haowei and Song, Shuangyong and Yang, Menglin},
  journal={arXiv:2612.28819},
  year={2026}
}
```

