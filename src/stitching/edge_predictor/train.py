#!/usr/bin/env python3
"""Train the stitching edge predictor.

Usage
-----
    pixi run python src/stitching/edge_predictor/train.py \
        --tree-dir data/planar/tree --epochs 200 --batch-size 32

    # Quick smoke test:
    pixi run python src/stitching/edge_predictor/train.py \
        --tree-dir data/planar/tree --epochs 2 --batch-size 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch_geometric.loader import DataLoader

from src.stitching.edge_predictor.dataset import build_train_val_datasets
from src.stitching.edge_predictor.model import StitchingEdgePredictor


def main():
    parser = argparse.ArgumentParser(description="Train stitching edge predictor")
    parser.add_argument("--tree-dir", type=str, default="data/planar/tree")
    parser.add_argument("--output-dir", type=str, default="outputs/edge_predictor")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pos-weight", type=float, default=2.0)
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    pl.seed_everything(args.seed)

    # Data
    print(f"Loading data from {args.tree_dir}...")
    train_ds, val_ds = build_train_val_datasets(
        args.tree_dir, train_frac=args.train_frac, seed=args.seed
    )
    print(f"  Train: {len(train_ds)} examples, Val: {len(val_ds)} examples")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Model
    model = StitchingEdgePredictor(
        node_feat_dim=4,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        pos_weight=args.pos_weight,
        focal_gamma=args.focal_gamma,
    )
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Callbacks
    output_dir = Path(args.output_dir)
    checkpoint_cb = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename="best-{epoch}-{val/auroc:.4f}",
        monitor="val/auroc",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    early_stop_cb = EarlyStopping(
        monitor="val/auroc",
        mode="max",
        patience=args.patience,
    )

    logger = TensorBoardLogger(
        save_dir=str(output_dir),
        name="logs",
    )

    # Trainer
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        callbacks=[checkpoint_cb, early_stop_cb],
        logger=logger,
        accelerator="auto",
        devices=1,
        check_val_every_n_epoch=1,
        log_every_n_steps=1,
        enable_progress_bar=True,
    )

    trainer.fit(model, train_loader, val_loader)

    print(f"\nBest model: {checkpoint_cb.best_model_path}")
    print(f"Best val/auroc: {checkpoint_cb.best_model_score:.4f}")


if __name__ == "__main__":
    main()
