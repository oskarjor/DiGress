#!/bin/bash
# SLURM job script for training SparseDiff on the planar dataset.
# Run from repo root: sbatch slurm/planar_sparse_job.slurm

#SBATCH --job-name=sparse-planar
#SBATCH --partition=GPUQ
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/planar_sparse_%j.out
#SBATCH --error=logs/planar_sparse_%j.err

set -eo pipefail

mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export PATH="$HOME/.pixi/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"

# Verify GPU is accessible from PyTorch before starting training
pixi run python -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available! Aborting.'
print(f'GPU verified: {torch.cuda.get_device_name(0)}')
print(f'CUDA version: {torch.version.cuda}')
print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

pixi run python src/main.py dataset=planar +experiment=planar_sparse

echo "=== Job finished: $(date) ==="
