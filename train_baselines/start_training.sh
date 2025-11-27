#!/bin/bash

# Set the experiment parameters
envs=("highway-v0")
cuda_devices=(2)
save_freqs=(50000 50000 50000 50000)
seeds=(1789)
# 1687123 12 912391 330)

# mkdir -p /scratch/general/nfs1/$USER/gt_agents

# Loop over the environments and CUDA devices
for seed in "${!seeds[@]}"; do
    for i in "${!envs[@]}"; do
      export CUDA_VISIBLE_DEVICES=
      echo "Starting training for ${envs[$i]} with CUDA_VISIBLE_DEVICES=${cuda_devices[$i]}"
      python train_baselines/train.py --algo ppo --env ${envs[$i]} --verbose 0 --save-freq ${save_freqs[$i]} --seed ${seeds[$seed]} --gym-packages procgen ale_py --log-folder /scratch/general/nfs1/$USER/gt_agents  &
    done
    # Wait for all training processes to finish
    wait
done

echo "All training runs completed."

python train_baselines/train_baselines/benchmark.py --algo ppo --model-base-path /uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/gt_agents