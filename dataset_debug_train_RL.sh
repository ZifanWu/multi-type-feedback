#!/bin/bash

# Set the experiment parameters
envs=("HalfCheetah-v5" "Ant-v5" "Swimmer-v5" "Walker2d-v5" "Hopper-v5") # "HalfCheetah-v5" "Ant-v5" "Swimmer-v5" "Walker2d-v5" "metaworld-sweep-into-v2" "Humanoid-v5"
algs=('ppo')
seeds=(1111 1789 330 12 123) # 1789 1111 12 330 123
prune_percents=(0.1 None)
metrics=('gt_return')
# Use explicit string values and avoid name collision with loop variable
prune_from_highest_opts=("False")
comparison_density='dense'
bt_preference="False"
l2_weights=(None)
flip_percents=(0.3 0.2 0.1)
# Create a directory for log files if it doesn't exist
mkdir -p logs

# Prepare an array to hold all combinations
declare -a combinations

# Generate all combinations
for seed in "${seeds[@]}"; do
    for env in "${envs[@]}"; do
        for alg in "${algs[@]}"; do
            for metric in "${metrics[@]}"; do
                for prune_from_highest in "${prune_from_highest_opts[@]}"; do
                    for prune_percent in "${prune_percents[@]}"; do
                        for l2_weight in "${l2_weights[@]}"; do
                            for flip_percent in "${flip_percents[@]}"; do
                                combinations+=("$seed $env $alg $metric $prune_from_highest $prune_percent $l2_weight $flip_percent")
                            done
                        done
                    done
                done
            done
        done
    done
done

# Set the batch size (number of jobs per GPU)
batch_size=3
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
#SBATCH --cpus-per-task=10
#SBATCH --ntasks=1
#SBATCH --job-name=RL_DATA_DEBUG_$batch_id
#SBATCH --time=10:00:00
#SBATCH --partition=dbrown-gpu-np
#SBATCH --account=dbrown-gpu-np    # <- match to a "Project" returned by the "accounts" command
##SBATCH --qos=dbrown-gpu-np
#####SBATCH --exclude=notch372,notch369
#SBATCH --output=/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/logs/RL_DATA_DEBUG_${batch_id}_%j.out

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
        if ! pgrep -f "train_with_debug.py" > /dev/null; then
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
        read seed env alg metric prune_from_highest prune_percent l2_weight flip_percent <<< $combination
        
        # Calculate folder paths based on bt_preference and comparison_density
        if [ "$bt_preference" == "True" ]; then
            reward_model_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/bt_debug_rms/${comparison_density}"
            save_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/bt_debug_trained_agents/${comparison_density}"
        else
            reward_model_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/debug_rms/${comparison_density}"
            save_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/debug_trained_agents/${comparison_density}"
        fi
        
        # Build command (single line to avoid issues with backslash continuation)
        cmd="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/miniconda3/envs/multif/bin/python dataset_debug/train_RL_agent_with_debug.py --algorithm $alg --environment $env --seed $seed --feedback-type comparative --reward-model-folder $reward_model_folder --save-folder $save_folder --cuda_num 0 --flip-percent $flip_percent"
        # Add --l2-weight only if value is not None
        if [[ "$l2_weight" != "None" ]]; then
            cmd="$cmd --l2-weight $l2_weight"
        fi
        if [[ "${prune_percent,,}" != "None" ]]; then
            cmd="$cmd --prune-percent $prune_percent"
        fi
        # Add --prune-from-highest only if value is True (case-insensitive)
        if [[ "${prune_from_highest,,}" == "true" ]]; then
            cmd="$cmd --prune-from-highest"
        fi
        echo "$cmd &" >> $sbatch_script
    done

    # Wait for all background jobs to finish
    echo "wait" >> $sbatch_script
    
    # Kill the monitor when jobs finish
    echo "kill \$MONITOR_PID 2>/dev/null || true" >> $sbatch_script

    # Submit the Slurm job script
    
    # NOTE If you want to priortize the job, comment the line below and uncomment the line below that:
    sbatch $sbatch_script
    # job_submit_output=$(sbatch $sbatch_script)
    # job_id=$(echo "$job_submit_output" | awk '{print $4}')
    # if [ -n "$job_id" ]; then
    #     scontrol top "$job_id"
    # fi

    # Optional: Remove the temporary Slurm script
    rm $sbatch_script
done

echo "All jobs have been submitted."

# python dataset_debug/train_RL_agent_with_debug.py --environment Ant-v5 --algorithm ppo --feedback-type comparative --flip-percent 0.2 --prune-percent 0.1 --seed 12 --reward-model-folder /uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/debug_rms/dense --save-folder ./tmp --cuda_num 0

