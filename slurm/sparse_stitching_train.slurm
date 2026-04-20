#!/bin/bash
# SLURM job script for training the SparseDiff-based stitching edge predictor.
# Run from repo root: sbatch slurm/sparse_stitching_train.slurm

#SBATCH --job-name=sparse-stitch
#SBATCH --partition=GPUQ
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/sparse_stitching_%j.out
#SBATCH --error=logs/sparse_stitching_%j.err

set -eo pipefail

mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export PATH="$HOME/.pixi/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"

pixi run python src/stitching/sparse_diffusion/train.py \
    --tree-dir data/planar/tree \
    --output-dir outputs/sparse_stitching \
    --run-name planar_default \
    --epochs 500 \
    --batch-size 32 \
    --lr 1e-3 \
    --weight-decay 1e-4 \
    --diffusion-steps 500 \
    --noise-schedule cosine \
    --n-layers 3 \
    --hidden-dx 64 \
    --hidden-de 32 \
    --hidden-dy 64 \
    --n-head 4 \
    --eval-score-t 1.0 \
    --eval-sample-every 20 \
    --patience 100 \
    --num-workers 4

echo "=== Job finished: $(date) ==="
