#!/bin/bash

# Set the experiment parameters
#envs=("Swimmer-v5" "HalfCheetah-v5" "Walker2d-v5")
#envs=("Swimmer-v5" "HalfCheetah-v5" "Walker2d-v5")
envs=("Ant-v5" "Swimmer-v5" "Walker2d-v5" "Hopper-v5" "HalfCheetah-v5") # "HalfCheetah-v5" "Ant-v5" "Swimmer-v5" "Walker2d-v5" "metaworld-sweep-into-v2" "Humanoid-v5"
algs=('sac' 'ppo')
seeds=(330 1111 123 12 1789) # 330 12 123 1111 1789
prune_percents=(0.1 0.2 0.3 0.4 0.5)
metrics=('sec_pred_margin')
comparison_densities=('dense')
# Use explicit string values and avoid name collision with loop variable
prune_from_highest_opts=("True")
bt_preference="True"
l2_weights=(None)
use_same_seed_for_second_stage_opts=("False")

# Create a directory for log files if it doesn't exist
mkdir -p logs

# Prepare an array to hold all combinations
declare -a combinations

# Generate all combinations
for seed in "${seeds[@]}"; do
    for env in "${envs[@]}"; do
        for alg in "${algs[@]}"; do
            for prune_percent in "${prune_percents[@]}"; do
                for metric in "${metrics[@]}"; do
                    for prune_from_highest in "${prune_from_highest_opts[@]}"; do
                        for comparison_density in "${comparison_densities[@]}"; do
                            for l2_weight in "${l2_weights[@]}"; do
                                for use_same_seed_for_second_stage in "${use_same_seed_for_second_stage_opts[@]}"; do
                                    combinations+=("$seed $env $alg $prune_percent $metric $prune_from_highest $comparison_density $l2_weight $use_same_seed_for_second_stage")
                                done
                            done
                        done
                    done
                done
            done
        done
    done
done

# Set the batch size (number of jobs per GPU)
batch_size=2
total_combinations=${#combinations[@]}

# Loop over the combinations in batches
for ((i=0; i<$total_combinations; i+=$batch_size)); do
    batch=("${combinations[@]:$i:$batch_size}")
    batch_id=$((i / batch_size))

    # Create a temporary Slurm job script for this batch
    sbatch_script="batch_job_$batch_id.sh"
    cat <<EOT > $sbatch_script
#!/bin/bash
#SBATCH --gres=gpu
#SBATCH --cpus-per-task=6
#SBATCH --ntasks=1
#SBATCH --job-name=sec_RL_$batch_id
#SBATCH --time=10:00:00
#SBATCH --partition=soc-gpu-np
#SBATCH --account=soc-gpu-np   # <- match to a "Project" returned by the "accounts" command
#SBATCH --exclude=notch372,notch369
#SBATCH --output=/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/logs/sec_RL_${batch_id}_%j.out

# Load any necessary modules or activate environments here
# module load python/3.9

# GPU idle monitoring function
monitor_gpu_idle() {
    local idle_threshold=3  # minutes
    local check_interval=10  # seconds
    local idle_count=0
    local max_idle_checks=\$((idle_threshold * 60 / check_interval))  # 3 minutes = 18 checks at 10s intervals
    
    echo "[GPU Monitor] Starting GPU idle monitoring (will cancel if idle for \$idle_threshold minutes)"
    
    while true; do
        # Check if any training processes are still running
        if ! pgrep -f "train_RL_agent.py" > /dev/null; then
            echo "[GPU Monitor] No training processes found, exiting monitor"
            break
        fi
        
        # Get GPU utilization (try multiple methods)
        gpu_util=0
        if command -v nvidia-smi &> /dev/null; then
            # Get GPU utilization percentage, default to 0 if query fails
            gpu_util=\$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1 | sed 's/[^0-9]//g' || echo "0")
            # Ensure it's a valid number
            if ! [[ "\$gpu_util" =~ ^[0-9]+$ ]]; then
                gpu_util=0
            fi
        fi
        
        # Check if GPU is idle (utilization < 1%)
        if [ "\${gpu_util:-0}" -lt 1 ]; then
            idle_count=\$((idle_count + 1))
            echo "[GPU Monitor] GPU idle detected (utilization: \${gpu_util}%), idle count: \$idle_count/\$max_idle_checks"
            
            if [ \$idle_count -ge \$max_idle_checks ]; then
                echo "[GPU Monitor] GPU has been idle for \$idle_threshold minutes. Cancelling job..."
                scancel \$SLURM_JOB_ID
                exit 1
            fi
        else
            # Reset idle count if GPU is being used
            if [ \$idle_count -gt 0 ]; then
                echo "[GPU Monitor] GPU active again (utilization: \${gpu_util}%), resetting idle count"
                idle_count=0
            fi
        fi
        
        sleep \$check_interval
    done
}

# Start GPU monitoring in background
monitor_gpu_idle &
MONITOR_PID=\$!

# Run the training jobs in background
EOT

    # Add each task to the Slurm script
    for combination in "${batch[@]}"; do
        read seed env alg prune_percent metric prune_from_highest comparison_density l2_weight use_same_seed_for_second_stage <<< $combination
        
        # Calculate folder paths based on bt_preference and comparison_density
        if [ "$bt_preference" == "True" ]; then
            reward_model_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/bt_reward_models/${comparison_density}"
            save_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/bt_trained_agents/${comparison_density}"
        else
            reward_model_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/nopick_reward_models/${comparison_density}"
            save_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/nopick_trained_agents/${comparison_density}"
        fi
        
        # Build command (single line to avoid issues with backslash continuation)
        cmd="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/miniconda3/envs/multif/bin/python multi_type_feedback/train_RL_agent.py --algorithm $alg --environment $env --seed $seed --feedback-type comparative --reward-model-folder $reward_model_folder --save-folder $save_folder --metric $metric --cuda_num 0 --prune-percent $prune_percent"
        
        # Add --l2-weight only if value is not None
        if [[ "$l2_weight" != "None" ]]; then
            cmd="$cmd --l2-weight $l2_weight"
        fi
        
        # Add --prune-from-highest only if value is True (case-insensitive)
        if [[ "${prune_from_highest,,}" == "true" ]]; then
            cmd="$cmd --prune-from-highest"
        fi

        if [[ "${use_same_seed_for_second_stage,,}" == "true" ]]; then
            cmd="$cmd --use-same-seed-for-second-stage"
        fi
        # Add & to run in background
        cmd="$cmd &"
        
        echo "$cmd" >> $sbatch_script
    done

    # Wait for all background jobs to finish
    echo "wait" >> $sbatch_script
    
    # Kill the monitor when jobs finish
    echo "kill \$MONITOR_PID 2>/dev/null || true" >> $sbatch_script

    # Submit the Slurm job script
    sbatch $sbatch_script

    # Optional: Remove the temporary Slurm script
    rm $sbatch_script
done

echo "All jobs have been submitted."
