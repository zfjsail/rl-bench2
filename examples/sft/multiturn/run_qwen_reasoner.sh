#!/bin/bash
set -x
wandb login 14a5316013f658f8ff2f0771a42ee134919be51b
wandb online
wandb enabled
wandb login 14a5316013f658f8ff2f0771a42ee134919be51b
# export HYDRA_FULL_ERROR=1
CUDA_VISIBLE_DEVICES=4,5,6,7 \
torchrun --nnodes=1 --nproc_per_node=2 \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=/workspace/pangyunhe/project/crossnd/api/ark_batch_inf/cot_output/cot_output/clean_sft.parquet \
    data.val_files=/workspace/pangyunhe/project/crossnd/api/ark_batch_inf/cot_output/cot_output/clean_sft.parquet \
    data.max_length=30000 \
    data.truncation=left \
    model.lora_rank=16 \
    model.lora_alpha=32 \
    model.target_modules=all-linear \
    optim.lr=2e-5 \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.multiturn.enable_thinking_key=false \
    data.micro_batch_size_per_gpu=1 \
    model.partial_pretrain=/workspace/pangyunhe/models/Qwen/Qwen3-8B \
    trainer.default_local_dir=outputs/sft \
    trainer.project_name=qwen_reasoner \
    trainer.logger='["console","wandb"]' \
    trainer.checkpoint.save_contents='[]' \
    trainer.experiment_name=v1 \
    trainer.logger=console \
    trainer.save_freq=10 \
    trainer.total_epochs=10 \
    ulysses_sequence_parallel_size=2 \
    use_remove_padding=true
    