#!/bin/bash
# SLURM job script for training DiGress on the CORA leaves dataset.
# Run this script from the DiGress repository root: sbatch slurm/leaves_job.slurm
#
# SLURM will use your default account automatically. To use a specific account,
# add: #SBATCH --account=<name>  (find yours with: sacctmgr show assoc format=Account%15,User | grep $USER)
#
# Monitor with: squeue --me

#SBATCH --job-name=digress-leaves
#SBATCH --partition=GPUQ
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/leaves_%j.out
#SBATCH --error=logs/leaves_%j.err

set -eo pipefail

mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Ensure pixi (installed in home directory) is on PATH
export PATH="$HOME/.pixi/bin:$PATH"

# $SLURM_SUBMIT_DIR is the directory from which sbatch was called
cd "$SLURM_SUBMIT_DIR"

pixi run python src/main.py dataset=leaves +experiment=leaves

echo "=== Job finished: $(date) ==="
