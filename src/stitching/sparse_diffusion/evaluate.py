#!/usr/bin/env python3
"""Evaluate a trained SparseDiff stitching model on the validation set.

Reports two metric families:

**Mode (b) -- direct scoring** at a sweep of noise levels:
    For each val example, candidate edges are noised to time ``t`` and the
    model predicts ``p(x_0 = edge)`` at each candidate position. Reported
    at several ``t_norm`` values. ``t_norm=1.0`` is the apples-to-apples
    comparison with the GNN edge predictor: at t=T the candidate channel
    carries no signal, so the model predicts purely from node features +
    known context edges -- the same information the GNN baseline has.
    Lower-t rows expose how much the model relies on residual ground-truth
    signal during denoising.

**Mode (a) -- generative reverse sampling**:
    Full reverse diffusion from t=T to t=0 starting from candidate edges
    drawn from the uniform limit distribution. Reports per-candidate accuracy
    and binary classification metrics (AUROC/AP/F1 using the hard 0/1 samples).

Both metrics report overall + per-depth breakdowns, matching the layout of
``src.stitching.edge_predictor.evaluate``.

Usage
-----
::

    pixi run python src/stitching/sparse_diffusion/evaluate.py \
        --checkpoint outputs/sparse_stitching/default/checkpoints/best-....ckpt

    # Custom t sweep
    pixi run python src/stitching/sparse_diffusion/evaluate.py \
        --checkpoint ....ckpt --eval-score-ts 0.5,1.0
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Dict, List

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

from src.stitching.sparse_diffusion.dataset import build_train_val_datasets
from src.stitching.sparse_diffusion.model import SparseStitchingDiffusion


def _upper_tri_candidate_mask(candidate_mask: torch.Tensor) -> torch.Tensor:
    bs, n, _ = candidate_mask.shape
    triu = torch.triu(
        torch.ones(n, n, device=candidate_mask.device, dtype=torch.bool), diagonal=1,
    ).unsqueeze(0).expand(bs, -1, -1)
    return candidate_mask & triu


@torch.no_grad()
def score_pass(
    model: SparseStitchingDiffusion,
    data,
    t_norm: float,
) -> torch.Tensor:
    """Run forward noising at t_norm, return candidate-edge probabilities p(edge) as (K,)."""
    (X, E_clean, node_mask, candidate_mask, _,
     role_pair, y_base_extras) = model._to_dense(data)
    bs = X.size(0)
    device = X.device
    t_int_val = max(1, int(round(t_norm * model.T)))
    t_int = torch.full((bs, 1), float(t_int_val), device=device)
    t_float = t_int / model.T
    alpha_bar_t = model.noise_schedule.get_alpha_bar(t_int=t_int).view(bs, 1)
    E_t = model._noise_candidates(E_clean, candidate_mask, alpha_bar_t)
    E_aug, y_aug = model._augment_inputs(
        E_t, t_float, role_pair, y_base_extras, node_mask,
    )

    from src import utils
    holder = utils.PlaceHolder(X=X, E=E_aug, y=y_aug).mask(node_mask)
    pred = model.model(holder.X, holder.E, holder.y, node_mask)
    probs = torch.softmax(pred.E, dim=-1)  # (bs, n, n, de)
    mask_up = _upper_tri_candidate_mask(candidate_mask)
    return probs[mask_up][:, 1]  # p(edge) at upper-triangular candidate positions


@torch.no_grad()
def sample_pass(
    model: SparseStitchingDiffusion,
    data,
) -> torch.Tensor:
    """Run full reverse diffusion, return binary sampled edges at candidate positions (K,)."""
    (X, E_clean, node_mask, candidate_mask, _,
     role_pair, y_base_extras) = model._to_dense(data)
    sampled_E = model.sample(
        X, E_clean, node_mask, candidate_mask, role_pair, y_base_extras,
    )
    mask_up = _upper_tri_candidate_mask(candidate_mask)
    return sampled_E[mask_up].argmax(-1).float()  # hard 0/1


@torch.no_grad()
def candidate_labels(data, model: SparseStitchingDiffusion) -> torch.Tensor:
    _, _, _, candidate_mask, labels, _, _ = model._to_dense(data)
    mask_up = _upper_tri_candidate_mask(candidate_mask)
    return labels[mask_up].argmax(-1).long()


def _compute_overall(
    all_scores: torch.Tensor,
    all_labels: torch.Tensor,
    tag: str,
) -> None:
    if all_scores.numel() == 0:
        print(f"[{tag}] no data")
        return
    print(f"\n=== OVERALL ({tag}) ===")
    print(f"  Total pairs:    {len(all_labels)}")
    print(f"  Positive rate:  {all_labels.float().mean():.4f}")
    print(f"  AUROC:          {BinaryAUROC()(all_scores, all_labels):.4f}")
    print(f"  AP:             {BinaryAveragePrecision()(all_scores, all_labels):.4f}")
    print(f"  F1 (@0.5):      {BinaryF1Score()(all_scores, all_labels):.4f}")
    print(f"  Precision:      {BinaryPrecision()(all_scores, all_labels):.4f}")
    print(f"  Recall:         {BinaryRecall()(all_scores, all_labels):.4f}")


def _compute_per_depth(
    per_depth_scores: Dict[int, List[np.ndarray]],
    per_depth_labels: Dict[int, List[np.ndarray]],
    tag: str,
) -> None:
    if not per_depth_scores:
        return
    print(f"\n=== PER-DEPTH ({tag}) ===")
    for depth in sorted(per_depth_scores.keys()):
        dp = torch.from_numpy(np.concatenate(per_depth_scores[depth]))
        dl = torch.from_numpy(np.concatenate(per_depth_labels[depth])).long()
        n_examples = len(per_depth_scores[depth])
        has_both = dl.unique().numel() > 1
        auroc = BinaryAUROC()(dp, dl).item() if has_both else float("nan")
        ap = BinaryAveragePrecision()(dp, dl).item() if has_both else float("nan")
        f1 = BinaryF1Score()(dp, dl).item()
        print(f"  Depth {depth}: {n_examples:3d} examples, "
              f"pos_rate={dl.float().mean():.3f}, AUROC={auroc:.4f}, AP={ap:.4f}, "
              f"F1={f1:.4f}")


def evaluate(
    checkpoint: str,
    tree_dir: str,
    seed: int,
    eval_score_ts: List[float],
    num_sample_seeds: int,
    device: str,
):
    torch.manual_seed(seed)
    model = SparseStitchingDiffusion.load_from_checkpoint(checkpoint, map_location=device)
    model.eval()

    _, val_ds = build_train_val_datasets(tree_dir, train_frac=0.8, seed=seed)
    print(f"Val set: {len(val_ds)} examples")
    loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    score_by_t: Dict[float, List[np.ndarray]] = {t: [] for t in eval_score_ts}
    per_depth_score_by_t: Dict[float, Dict[int, List[np.ndarray]]] = {
        t: defaultdict(list) for t in eval_score_ts
    }
    sample_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    per_depth_sample_scores: Dict[int, List[np.ndarray]] = defaultdict(list)
    per_depth_labels: Dict[int, List[np.ndarray]] = defaultdict(list)

    for data in loader:
        data = data.to(device)
        labels = candidate_labels(data, model).cpu().numpy()

        # Mode B: score at each t
        for t in eval_score_ts:
            s = score_pass(model, data, t_norm=t).cpu().numpy()
            score_by_t[t].append(s)
            per_depth_score_by_t[t][data.depth.item()].append(s)

        # Mode A: average hard samples across seeds
        samples_accum = np.zeros_like(labels, dtype=np.float32)
        for _ in range(num_sample_seeds):
            samples_accum += sample_pass(model, data).cpu().numpy()
        samples = samples_accum / max(num_sample_seeds, 1)

        labels_all.append(labels)
        sample_all.append(samples)

        d = data.depth.item()
        per_depth_labels[d].append(labels)
        per_depth_sample_scores[d].append(samples)

    labels_flat = torch.from_numpy(np.concatenate(labels_all)).long()
    sample_flat = torch.from_numpy(np.concatenate(sample_all))

    # Mode B summary table across t
    print("\n=== MODE B SWEEP (direct scoring at varying t_norm) ===")
    print("t_norm=1.0 is apples-to-apples with the GNN baseline: candidate channel")
    print("carries no signal, model predicts from node features + known edges only.")
    print(f"{'t_norm':>8s}  {'AUROC':>7s}  {'AP':>7s}  {'F1@0.5':>7s}  {'Prec':>6s}  {'Recall':>6s}")
    for t in eval_score_ts:
        s_flat = torch.from_numpy(np.concatenate(score_by_t[t]))
        auroc = BinaryAUROC()(s_flat, labels_flat).item()
        ap = BinaryAveragePrecision()(s_flat, labels_flat).item()
        f1 = BinaryF1Score()(s_flat, labels_flat).item()
        prec = BinaryPrecision()(s_flat, labels_flat).item()
        rec = BinaryRecall()(s_flat, labels_flat).item()
        print(f"  {t:>6.2f}  {auroc:>7.4f}  {ap:>7.4f}  {f1:>7.4f}  {prec:>6.4f}  {rec:>6.4f}")

    # Per-depth table for the apples-to-apples t (= largest t in the sweep)
    headline_t = max(eval_score_ts)
    _compute_per_depth(
        per_depth_score_by_t[headline_t],
        per_depth_labels,
        f"MODE B @ t_norm={headline_t:.2f} (apples-to-apples)",
    )

    # Mode A (unchanged)
    _compute_overall(
        sample_flat, labels_flat,
        f"MODE A: reverse-sampled ({num_sample_seeds} seed avg)",
    )
    _compute_per_depth(per_depth_sample_scores, per_depth_labels, "MODE A")


def _parse_t_list(s: str) -> List[float]:
    ts = [float(x.strip()) for x in s.split(",") if x.strip()]
    for t in ts:
        if not (0.0 < t <= 1.0):
            raise ValueError(f"t_norm must be in (0, 1], got {t}")
    return ts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tree-dir", type=str, default="data/planar/tree")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-score-ts", type=str, default="0.1,0.3,0.5,0.7,0.9,1.0",
                        help="Comma-separated list of normalized timesteps in (0,1] for "
                             "the mode (b) sweep. t=1.0 is apples-to-apples with the GNN.")
    parser.add_argument("--num-sample-seeds", type=int, default=3,
                        help="Number of reverse-sample seeds averaged for mode (a).")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evaluate(
        args.checkpoint, args.tree_dir, args.seed,
        _parse_t_list(args.eval_score_ts), args.num_sample_seeds, args.device,
    )


if __name__ == "__main__":
    main()
