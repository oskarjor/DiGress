#!/bin/bash
# SLURM job script for training the stitching edge predictor.
# Run from repo root: sbatch slurm/edge_predictor_train.slurm

#SBATCH --job-name=edge-pred
#SBATCH --partition=GPUQ
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/edge_predictor_%j.out
#SBATCH --error=logs/edge_predictor_%j.err

set -eo pipefail

mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export PATH="$HOME/.pixi/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"

pixi run python src/stitching/edge_predictor/train.py \
    --tree-dir data/planar/tree \
    --output-dir outputs/edge_predictor \
    --epochs 200 \
    --batch-size 32 \
    --lr 1e-3 \
    --hidden-dim 64 \
    --num-layers 3 \
    --patience 30

echo "=== Job finished: $(date) ==="
