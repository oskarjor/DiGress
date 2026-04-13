#!/usr/bin/env python3
"""Evaluate a trained stitching edge predictor on the validation set.

Reports AUROC, AP, F1, positive rate, and per-depth breakdowns.

Usage:
    pixi run python src/stitching/edge_predictor/evaluate.py \
        --checkpoint outputs/edge_predictor/checkpoints/best-epoch=189-val/auroc=0.6732.ckpt
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import torch
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
)
from torch_geometric.loader import DataLoader

from src.stitching.edge_predictor.dataset import build_train_val_datasets
from src.stitching.edge_predictor.model import StitchingEdgePredictor


def evaluate(checkpoint: str, tree_dir: str, batch_size: int, seed: int):
    # Load model
    model = StitchingEdgePredictor.load_from_checkpoint(checkpoint, map_location="cpu")
    model.eval()

    # Load val data (same split as training)
    _, val_ds = build_train_val_datasets(tree_dir, train_frac=0.8, seed=seed)
    print(f"Val set: {len(val_ds)} examples")

    # Collect per-example predictions
    all_probs, all_labels = [], []
    per_depth_probs = defaultdict(list)
    per_depth_labels = defaultdict(list)
    example_stats = []

    loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    with torch.no_grad():
        for data in loader:
            logits = model(data)
            probs = torch.sigmoid(logits).cpu().numpy()
            labels = data.target_labels.cpu().numpy()
            depth = data.depth.item()

            all_probs.append(probs)
            all_labels.append(labels)
            per_depth_probs[depth].append(probs)
            per_depth_labels[depth].append(labels)

            n_pairs = len(labels)
            n_pos = labels.sum()
            example_stats.append({
                "n_sep": data.n_sep.item(),
                "n_bl": data.n_bl.item(),
                "n_br": data.n_br.item(),
                "n_pairs": n_pairs,
                "n_pos": int(n_pos),
                "pos_rate": n_pos / n_pairs if n_pairs > 0 else 0,
                "depth": depth,
            })

    all_probs = torch.from_numpy(np.concatenate(all_probs))
    all_labels = torch.from_numpy(np.concatenate(all_labels)).long()

    # Overall metrics
    auroc_m = BinaryAUROC()
    ap_m = BinaryAveragePrecision()
    f1_m = BinaryF1Score()
    prec_m = BinaryPrecision()
    rec_m = BinaryRecall()

    print("\n=== OVERALL METRICS ===")
    print(f"  Total pairs:    {len(all_labels)}")
    print(f"  Positive rate:  {all_labels.float().mean():.4f}")
    print(f"  AUROC:          {auroc_m(all_probs, all_labels):.4f}")
    print(f"  AP:             {ap_m(all_probs, all_labels):.4f}")
    print(f"  F1 (@0.5):      {f1_m(all_probs, all_labels):.4f}")
    print(f"  Precision:      {prec_m(all_probs, all_labels):.4f}")
    print(f"  Recall:         {rec_m(all_probs, all_labels):.4f}")

    # Per-depth breakdown
    print("\n=== PER-DEPTH METRICS ===")
    for depth in sorted(per_depth_probs.keys()):
        dp = torch.from_numpy(np.concatenate(per_depth_probs[depth]))
        dl = torch.from_numpy(np.concatenate(per_depth_labels[depth])).long()
        n_examples = len(per_depth_probs[depth])
        has_both = dl.unique().numel() > 1
        auroc = BinaryAUROC()(dp, dl).item() if has_both else float("nan")
        ap = BinaryAveragePrecision()(dp, dl).item() if has_both else float("nan")
        f1 = BinaryF1Score()(dp, dl).item()
        print(f"  Depth {depth}: {n_examples:3d} examples, "
              f"pos_rate={dl.float().mean():.3f}, AUROC={auroc:.4f}, AP={ap:.4f}, "
              f"F1={f1:.4f}")

    # Data distribution stats
    print("\n=== DATA DISTRIBUTION ===")
    stats = example_stats
    n_seps = [s["n_sep"] for s in stats]
    n_bls = [s["n_bl"] for s in stats]
    n_brs = [s["n_br"] for s in stats]
    n_pairs = [s["n_pairs"] for s in stats]
    pos_rates = [s["pos_rate"] for s in stats]
    print(f"  n_sep:   mean={np.mean(n_seps):.1f}, min={min(n_seps)}, max={max(n_seps)}")
    print(f"  n_bl:    mean={np.mean(n_bls):.1f}, min={min(n_bls)}, max={max(n_bls)}")
    print(f"  n_br:    mean={np.mean(n_brs):.1f}, min={min(n_brs)}, max={max(n_brs)}")
    print(f"  n_pairs: mean={np.mean(n_pairs):.1f}, min={min(n_pairs)}, max={max(n_pairs)}")
    print(f"  pos_rate: mean={np.mean(pos_rates):.4f}, std={np.std(pos_rates):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tree-dir", type=str, default="data/planar/tree")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.tree_dir, args.batch_size, args.seed)


if __name__ == "__main__":
    main()
