#!/bin/bash
# Fine-tune the released VISTA-PATH checkpoint on your own dataset.
# These are the settings we used to fine-tune the released checkpoint on each
# pre-training dataset separately (about 160 to 840k CSV rows): 1 GPU, 32 per-device
# batch x 2 gradient-accumulation steps = 64 effective batch, learning rate 1e-5
# (the pre-training 1e-4 at batch 512, scaled linearly to 64 and rounded down),
# 10 epochs, 10% linear warm-up, flips and 90-degree rotations.
#
# Run from the repository root. Build the CSV first with build_train_csv.py and
# put your class map in <json_dir>/<dataset>.json (see README, "Fine-tuning").

export CUDA_VISIBLE_DEVICES=0
export MASTER_PORT=$(shuf -i 20000-65000 -n 1)

dataset_name=MyDataset

# Out of GPU memory? Lower --batch_size and raise --grad_accum_steps so that
# batch_size x grad_accum_steps stays 64.
accelerate launch --num_processes 1 --num_machines 1 --main_process_port=${MASTER_PORT} \
    finetune.py \
    --train_csv ./${dataset_name}_train.csv \
    --json_dir ./idx_to_names \
    --init_checkpoint ./checkpoints/pytorch_model.bin \
    --output_dir ./checkpoints/finetune_${dataset_name}/ \
    --batch_size 32 \
    --grad_accum_steps 2 \
    --num_epochs 10 \
    --crop_size 512 \
    --learning_rate 1e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.1 \
    --num_workers 4

# Small dataset (a few hundred images or fewer)? Hold out images to pick the
# best epoch and stop early by adding, for example:
#     --val_fraction 0.2 --num_epochs 30 --early_stopping_patience 5
# or pass your own split with --val_csv. If it still overfits, add --freeze_encoder.
