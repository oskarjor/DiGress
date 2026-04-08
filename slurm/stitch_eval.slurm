#!/bin/bash
# SLURM job script for evaluating stitched planar graphs.
# Run from repo root: sbatch slurm/stitch_eval.slurm
#
# Before running, set CKPT_PATH to the trained leaves model checkpoint:
#   export CKPT_PATH=outputs/.../checkpoints/last.ckpt
#   sbatch slurm/stitch_eval.slurm

#SBATCH --job-name=stitch-eval
#SBATCH --partition=GPUQ
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/stitch_eval_%j.out
#SBATCH --error=logs/stitch_eval_%j.err

set -eo pipefail

mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export PATH="$HOME/.pixi/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"

# Verify GPU
pixi run python -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available! Aborting.'
print(f'GPU verified: {torch.cuda.get_device_name(0)}')
"

# Check that CKPT_PATH is set
if [ -z "$CKPT_PATH" ]; then
    echo "ERROR: CKPT_PATH not set. Usage: CKPT_PATH=path/to/last.ckpt sbatch slurm/stitch_eval.slurm"
    exit 1
fi

echo "Checkpoint: $CKPT_PATH"

pixi run python src/stitching/evaluate_stitched.py \
    --checkpoint "$CKPT_PATH" \
    --tree-dir data/planar/tree \
    --n-graphs 128 \
    --device cuda \
    --output stitch_results.json

echo "=== Job finished: $(date) ==="
