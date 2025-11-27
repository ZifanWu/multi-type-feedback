#!/bin/bash

# Set the experiment parameters
envs=("Hopper-v5" "Walker2d-v5" "HalfCheetah-v5" "Ant-v5" "Swimmer-v5") # "HalfCheetah-v5" "Ant-v5" "Swimmer-v5" "Walker2d-v5" "metaworld-sweep-into-v2" "Humanoid-v5"
algs=('sac' 'ppo')
seeds=(330 1111 123 12 1789) # 1789 1111 12 330 123
prune_percents=(0.1 0.2 0.3 0.4 0.5)
initial_epochs=(10 20 30 40 50)
metrics=('predicted_margin')
# Use explicit string values and avoid name collision with loop variable
prune_from_highest_opts=("False" "True")
comparison_density='dense'
bt_preference="True"
in_distribution=("False")
use_same_seed_for_second_stage=("False")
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
                        for initial_epoch in "${initial_epochs[@]}"; do
                            for in_distribution in "${in_distribution[@]}"; do
                                for use_same_seed_for_second_stage in "${use_same_seed_for_second_stage[@]}"; do
                                    combinations+=("$seed $env $alg $metric $prune_from_highest $prune_percent $initial_epoch $use_same_seed_for_second_stage $in_distribution")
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
batch_size=4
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
#SBATCH --mem=20g
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --job-name=test_RM_$batch_id
#SBATCH --time=00:10:00
#SBATCH --qos=rai-gpu-grn
#SBATCH --partition=rai-gpu-grn
#SBATCH --account=rai    # <- match to a "Project" returned by the "accounts" command
##SBATCH --exclude=notch372,notch369
#SBATCH --output=/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/logs/test_RM_${batch_id}_%j.out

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
        if ! pgrep -f "train_reward_model.py" > /dev/null; then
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
        read seed env alg metric prune_from_highest prune_percent initial_epoch use_same_seed_for_second_stage in_distribution <<< $combination

        # Calculate folder paths based on bt_preference and comparison_density
        if [ "$bt_preference" == "True" ]; then
            feedback_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/bt_feedback/${comparison_density}"
            reward_model_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/bt_reward_models/${comparison_density}"
        else
            feedback_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/nopick_feedback/${comparison_density}"
            reward_model_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/nopick_reward_models/${comparison_density}"
        fi

        cmd="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/miniconda3/envs/multif/bin/python test_reward_model/test_reward_model_accuracy.py --algorithm $alg --feedback-folder $feedback_folder --reward-model-folder $reward_model_folder --environment $env --seed $seed --metric $metric --prune-percent $prune_percent"
        # Add --prune-from-highest only if value is True (case-insensitive)
        if [[ "${prune_from_highest,,}" == "true" ]]; then
            cmd="$cmd --prune-from-highest"
        fi
        if [[ "${in_distribution,,}" == "true" ]]; then
            cmd="$cmd --in-distribution"
        fi
        if [[ "${use_same_seed_for_second_stage,,}" == "true" ]]; then
            cmd="$cmd --use-same-seed-for-second-stage"
        fi

        if [[ "$initial_epoch" != "None" ]]; then
            cmd="$cmd --initial-epochs $initial_epoch"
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
