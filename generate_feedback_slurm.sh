#!/bin/bash

# Set the experiment parameters
envs=("roundabout-v0") # "merge-v0" "roundabout-v0") # "highway-fast-v0" "merge-v0" "roundabout-v0" "highway-v0" "merge-v0" "roundabout-v0" "highway-fast-v0" "metaworld-sweep-into-v2" "Walker2d-v5" "Swimmer-v5" "HalfCheetah-v5" "Ant-v5" "Hopper-v5" "Humanoid-v5"
algs=('ppo')
seeds=(1789)
comparison_densities=('dense') # 'dense' 'sparse'
bt_preference="True"
n_feedbacks=(10000)

# Create a directory for log files if it doesn't exist
mkdir -p logs

# Prepare an array to hold all combinations
declare -a combinations

# Generate all combinations
for seed in "${seeds[@]}"; do
    for env in "${envs[@]}"; do
        for comparison_density in "${comparison_densities[@]}"; do
            for alg in "${algs[@]}"; do
                for n_feedback in "${n_feedbacks[@]}"; do
                    combinations+=("$seed $env $comparison_density $alg $n_feedback")
                done
            done
        done
    done
done

# Set the batch size (number of jobs per GPU)
batch_size=1
total_combinations=${#combinations[@]}
# Loop over the combinations in batches
for ((i=0; i<$total_combinations; i+=$batch_size)); do
    batch=("${combinations[@]:$i:$batch_size}")
    batch_id=$((i / batch_size))

    # Create a temporary Slurm job script for this batch
    sbatch_script="batch_job_$batch_id.sh"
    cat <<EOT > $sbatch_script
#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --ntasks=1
#SBATCH --job-name=generate_feedback_$batch_id
#SBATCH --time=30:30:00
#SBATCH --partition=dbrown-gpu-grn
#SBATCH --qos=dbrown-gpu-grn
#SBATCH --account=dbrown   # <- match to a "Project" returned by the "accounts" command
#####SBATCH --exclude=notch372,notch369
#SBATCH --output=/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/logs/fb_${batch_id}_%j.out

# Load any necessary modules or activate environments here
# module load python/3.9



# Run the training jobs in background
EOT

    # Add each task to the Slurm script
    for combination in "${batch[@]}"; do
        read seed env comparison_density alg n_feedback <<< $combination
        
        # Calculate feedback_folder based on bt_preference and comparison_density
        if [ "$bt_preference" == "True" ]; then
            feedback_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/bt_feedback/${comparison_density}"
        else
            feedback_folder="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/nopick_feedback/${comparison_density}"
        fi

        cmd="/uufs/chpc.utah.edu/common/home/dbrown-group1/zifan/miniconda3/envs/multif/bin/python multi_type_feedback/generate_feedback.py  --algorithm $alg --environment $env --seed $seed --n-feedback $n_feedback --save-folder $feedback_folder --comparison-density $comparison_density --cuda_num 0"

        if [[ "${bt_preference,,}" == "true" ]]; then
            cmd="$cmd --bt-preference"
        fi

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
