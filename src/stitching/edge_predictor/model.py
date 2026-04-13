"""GNN-based bipartite edge predictor for stitching.

A GNN encoder computes node embeddings over the stitching subgraph, then an
MLP scores each (separator, boundary) pair for edge existence.
"""

from __future__ import annotations

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision, BinaryF1Score


class StitchingEdgePredictor(pl.LightningModule):
    def __init__(
        self,
        node_feat_dim: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        pos_weight: float = 2.0,
        pair_feat_dim: int = 2,
        focal_gamma: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        # GNN encoder — uses edge_attr (1-dim: known=1, candidate=0)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.convs.append(
            GATConv(node_feat_dim, hidden_dim, heads=num_heads,
                    concat=False, edge_dim=1)
        )
        self.norms.append(nn.LayerNorm(hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(
                GATConv(hidden_dim, hidden_dim, heads=num_heads,
                        concat=False, edge_dim=1)
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # Edge scorer MLP: [h_s || h_b || type_s(3) || type_b(3) || pair_feat] -> 1
        mlp_input_dim = 2 * hidden_dim + 6 + pair_feat_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.register_buffer("pos_weight_val", torch.tensor(pos_weight))
        self.focal_gamma = focal_gamma

        # Metrics
        self.train_auroc = BinaryAUROC()
        self.val_auroc = BinaryAUROC()
        self.val_ap = BinaryAveragePrecision()
        self.val_f1 = BinaryF1Score()

    def encode(
        self, x: torch.Tensor, edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run GNN encoder, return node embeddings."""
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h = conv(h, edge_index, edge_attr=edge_attr)
            h = norm(h)
            h = torch.relu(h)
            h = self.dropout(h)
        return h

    def score_pairs(
        self,
        h: torch.Tensor,
        candidate_pairs: torch.Tensor,
        x: torch.Tensor,
        pair_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score candidate (separator, boundary) pairs.

        Args:
            h: Node embeddings (N, hidden_dim)
            candidate_pairs: (2, num_pairs) local indices
            x: Original node features (N, node_feat_dim) — first 3 dims are type
            pair_features: (num_pairs, pair_feat_dim) structural features per pair

        Returns:
            Logits of shape (num_pairs,)
        """
        src, dst = candidate_pairs[0], candidate_pairs[1]
        h_src = h[src]
        h_dst = h[dst]
        type_src = x[src, :3]  # one-hot role features
        type_dst = x[dst, :3]
        parts = [h_src, h_dst, type_src, type_dst]
        if pair_features is not None:
            parts.append(pair_features)
        pair_feat = torch.cat(parts, dim=-1)
        return self.edge_mlp(pair_feat).squeeze(-1)

    def forward(self, batch) -> torch.Tensor:
        """Return logits for all candidate pairs in the batch."""
        edge_attr = getattr(batch, "edge_attr", None)
        pair_features = getattr(batch, "pair_features", None)
        h = self.encode(batch.x, batch.edge_index, edge_attr=edge_attr)
        return self.score_pairs(h, batch.candidate_pairs, batch.x, pair_features)

    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Weighted BCE or focal loss depending on focal_gamma."""
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        # Apply pos_weight
        weight = torch.where(targets > 0.5, self.pos_weight_val, torch.ones_like(bce))
        bce = bce * weight

        if self.focal_gamma > 0:
            probs = torch.sigmoid(logits)
            p_t = torch.where(targets > 0.5, probs, 1 - probs)
            focal_weight = (1 - p_t) ** self.focal_gamma
            bce = bce * focal_weight

        return bce.mean()

    def _step(self, batch, stage: str):
        logits = self(batch)
        loss = self._compute_loss(logits, batch.target_labels)
        preds = torch.sigmoid(logits)

        if stage == "train":
            self.train_auroc.update(preds, batch.target_labels.long())
            self.log("train/loss", loss, batch_size=batch.num_graphs, prog_bar=True)
        elif stage == "val":
            self.val_auroc.update(preds, batch.target_labels.long())
            self.val_ap.update(preds, batch.target_labels.long())
            self.val_f1.update(preds, batch.target_labels.long())
            self.log("val/loss", loss, batch_size=batch.num_graphs, prog_bar=True)

        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def on_train_epoch_end(self):
        self.log("train/auroc", self.train_auroc.compute(), prog_bar=True)
        self.train_auroc.reset()

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def on_validation_epoch_end(self):
        self.log("val/auroc", self.val_auroc.compute(), prog_bar=True)
        self.log("val/ap", self.val_ap.compute())
        self.log("val/f1", self.val_f1.compute())
        self.val_auroc.reset()
        self.val_ap.reset()
        self.val_f1.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=15
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/auroc",
            },
        }
