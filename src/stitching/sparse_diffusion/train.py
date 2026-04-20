#!/usr/bin/env python3
"""Train the SparseDiff-based stitching edge predictor.

Usage
-----
::

    # Quick smoke test (2 epochs, tiny batch)
    pixi run python src/stitching/sparse_diffusion/train.py \
        --tree-dir data/planar/tree --epochs 2 --batch-size 4 \
        --diffusion-steps 20

    # Full run
    pixi run python src/stitching/sparse_diffusion/train.py \
        --tree-dir data/planar/tree --epochs 500 --batch-size 32
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch_geometric.loader import DataLoader

from src.stitching.sparse_diffusion.dataset import build_train_val_datasets
from src.stitching.sparse_diffusion.model import SparseStitchingDiffusion


def main():
    parser = argparse.ArgumentParser(description="Train SparseDiff stitching edge predictor")
    parser.add_argument("--tree-dir", type=str, default="data/planar/tree")
    parser.add_argument("--output-dir", type=str, default="outputs/sparse_stitching")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--diffusion-steps", type=int, default=500)
    parser.add_argument("--noise-schedule", type=str, default="cosine")
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--hidden-dx", type=int, default=64)
    parser.add_argument("--hidden-de", type=int, default=32)
    parser.add_argument("--hidden-dy", type=int, default=64)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--eval-score-t", type=float, default=1.0,
                        help="Normalized timestep in (0,1] for the direct-scoring "
                             "eval (mode b). Default 1.0 mirrors the end-use: no "
                             "residual ground-truth signal in the candidate channel, "
                             "so checkpoint selection tracks the apples-to-apples "
                             "metric vs the GNN baseline.")
    parser.add_argument("--eval-sample-every", type=int, default=20,
                        help="Run full reverse-sampling eval every N epochs.")
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--run-name", type=str, default="default")
    args = parser.parse_args()

    pl.seed_everything(args.seed)

    print(f"Loading data from {args.tree_dir}...")
    train_ds, val_ds = build_train_val_datasets(
        args.tree_dir, train_frac=args.train_frac, seed=args.seed,
    )
    print(f"  Train: {len(train_ds)} examples, Val: {len(val_ds)} examples")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )

    model = SparseStitchingDiffusion(
        diffusion_steps=args.diffusion_steps,
        noise_schedule=args.noise_schedule,
        n_layers=args.n_layers,
        hidden_dx=args.hidden_dx,
        hidden_de=args.hidden_de,
        hidden_dy=args.hidden_dy,
        n_head=args.n_head,
        lr=args.lr,
        weight_decay=args.weight_decay,
        eval_score_t=args.eval_score_t,
        eval_sample_every=args.eval_sample_every,
    )
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")

    output_dir = Path(args.output_dir) / args.run_name
    checkpoint_cb = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename="best-{epoch}-{val/auroc_score:.4f}",
        monitor="val/auroc_score",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    early_stop_cb = EarlyStopping(
        monitor="val/auroc_score",
        mode="max",
        patience=args.patience,
    )

    logger = TensorBoardLogger(save_dir=str(output_dir), name="logs")

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        callbacks=[checkpoint_cb, early_stop_cb],
        logger=logger,
        accelerator="auto",
        devices=1,
        check_val_every_n_epoch=1,
        log_every_n_steps=1,
        enable_progress_bar=True,
        fast_dev_run=args.fast_dev_run,
    )

    trainer.fit(model, train_loader, val_loader)

    print(f"\nBest model: {checkpoint_cb.best_model_path}")
    print(f"Best val/auroc_score: {checkpoint_cb.best_model_score}")


if __name__ == "__main__":
    main()
