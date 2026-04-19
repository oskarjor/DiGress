"""Sparse discrete diffusion model for the stitching edge prediction task.

Only the separator <-> boundary candidate edges are noised during the forward
process; all other positions (in-group known edges, B_L<->B_R forbidden
positions) are held fixed as context throughout training and sampling. This
is a dense-representation implementation of the SparseDiff idea restricted
to a task-specific candidate set -- appropriate for the scale of stitching
subgraphs (tens of nodes).

Reuses the DiGress ``GraphTransformer`` backbone plus the noise schedule and
uniform transition from ``src.diffusion.noise_schedule``. The model predicts
clean edge categories ``x_0`` at candidate positions; standard DiGress
posterior math drives the reverse process.

The edge alphabet is binary (class 0 = no edge, class 1 = edge); the node
alphabet encodes the three roles (separator, left boundary, right boundary)
and is never noised. ``y`` holds the diffusion timestep as a single scalar
feature.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_adj, to_dense_batch
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision, BinaryF1Score

from src import utils
from src.diffusion import diffusion_utils
from src.diffusion.noise_schedule import (
    DiscreteUniformTransition,
    PredefinedNoiseScheduleDiscrete,
)
from src.transformer_model import GraphTransformer


ROLE_CLASSES = 3   # 0 = separator, 1 = left boundary, 2 = right boundary
EDGE_CLASSES = 2   # 0 = no-edge, 1 = edge


class SparseStitchingDiffusion(pl.LightningModule):
    """Discrete diffusion model that only noises separator<->boundary edges.

    Training step
    -------------
    1. Build dense X, E, ``candidate_mask`` from the sparse batch.
    2. Sample a batched timestep ``t`` and derive Qt, Qt_bar.
    3. Noise the candidate positions of E via Qt_bar; keep non-candidate
       positions at their clean (context) value.
    4. Run the GraphTransformer to predict clean edge logits.
    5. Compute cross-entropy loss on candidate positions only.

    Evaluation (two modes)
    ----------------------
    a) Generative: run the full reverse diffusion, binarize the sampled
       adjacency at candidate positions, report AUROC/AP/F1.
    b) Direct scoring: pool the predicted p(x_0 = edge) at candidate
       positions at a fixed scoring timestep (``eval_score_t``); report
       AUROC/AP/F1. This is the apples-to-apples baseline for the GNN
       edge predictor -- the model must predict edges from known context
       with candidate edges heavily noised.
    """

    def __init__(
        self,
        diffusion_steps: int = 500,
        noise_schedule: str = "cosine",
        n_layers: int = 3,
        hidden_mlp_x: int = 64,
        hidden_mlp_e: int = 32,
        hidden_mlp_y: int = 64,
        hidden_dx: int = 64,
        hidden_de: int = 32,
        hidden_dy: int = 64,
        n_head: int = 4,
        dim_ff_x: int = 128,
        dim_ff_e: int = 64,
        dim_ff_y: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        lambda_edge: float = 1.0,
        eval_score_t: float = 0.5,
        eval_num_chunks: int = 1,
        eval_sample_every: int = 10,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.T = diffusion_steps
        self.Xdim_output = ROLE_CLASSES
        self.Edim_output = EDGE_CLASSES
        self.ydim_output = 1  # just the timestep scalar
        self.eval_score_t = eval_score_t
        self.eval_sample_every = eval_sample_every

        self.noise_schedule = PredefinedNoiseScheduleDiscrete(
            noise_schedule, timesteps=diffusion_steps,
        )
        self.transition_model = DiscreteUniformTransition(
            x_classes=ROLE_CLASSES,
            e_classes=EDGE_CLASSES,
            y_classes=1,
        )

        # GraphTransformer input dims match output dims (no extra features);
        # y input is timestep (1-dim).
        self.model = GraphTransformer(
            n_layers=n_layers,
            input_dims={"X": ROLE_CLASSES, "E": EDGE_CLASSES, "y": 1},
            output_dims={"X": ROLE_CLASSES, "E": EDGE_CLASSES, "y": 1},
            hidden_mlp_dims={"X": hidden_mlp_x, "E": hidden_mlp_e, "y": hidden_mlp_y},
            hidden_dims={
                "dx": hidden_dx,
                "de": hidden_de,
                "dy": hidden_dy,
                "n_head": n_head,
                "dim_ffX": dim_ff_x,
                "dim_ffE": dim_ff_e,
                "dim_ffy": dim_ff_y,
            },
            act_fn_in=nn.ReLU(),
            act_fn_out=nn.ReLU(),
        )

        self.train_auroc = BinaryAUROC()
        self.val_auroc_score = BinaryAUROC()
        self.val_ap_score = BinaryAveragePrecision()
        self.val_f1_score = BinaryF1Score()
        self.val_auroc_sample = BinaryAUROC()
        self.val_ap_sample = BinaryAveragePrecision()
        self.val_f1_sample = BinaryF1Score()

    # ------------------------------------------------------------------
    # Batch -> dense conversion
    # ------------------------------------------------------------------

    def _to_dense(self, batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert a PyG batch to dense tensors needed for training.

        Returns
        -------
        X : (bs, n_max, ROLE_CLASSES) one-hot roles.
        E_clean : (bs, n_max, n_max, EDGE_CLASSES) clean edge one-hot. Known
            in-group edges take their true value, candidate positions take
            the *ground-truth* value from ``candidate_labels``, B_L<->B_R
            forbidden positions take "no-edge" (class 0), the diagonal is
            zero.
        node_mask : (bs, n_max) boolean real-node mask.
        candidate_mask : (bs, n_max, n_max) True at candidate positions
            (symmetric in (i,j)).
        candidate_labels : (bs, n_max, n_max, EDGE_CLASSES) ground-truth
            one-hot at candidate positions, zero elsewhere (used for loss).
        """
        X, node_mask = to_dense_batch(batch.x, batch.batch)
        bs, n_max = node_mask.shape

        # Start E from the *known* edges only, one-hot encoded.
        E = to_dense_adj(
            edge_index=batch.edge_index,
            batch=batch.batch,
            edge_attr=batch.edge_attr,
            max_num_nodes=n_max,
        )
        # Fill no-edge indicator (class 0) at empty positions
        E = utils.encode_no_edge(E)

        # Build candidate mask + overlay ground-truth candidate labels onto E.
        candidate_mask = torch.zeros(bs, n_max, n_max, dtype=torch.bool, device=X.device)
        candidate_labels_dense = torch.zeros(
            bs, n_max, n_max, EDGE_CLASSES, device=X.device,
        )

        # candidate_edge_index is (2, total_K) with global (batched) indices
        cei = batch.candidate_edge_index
        clabels = batch.candidate_labels  # (total_K, EDGE_CLASSES)
        if cei.numel() > 0:
            # Determine graph index per candidate edge using batch pointer
            graph_idx = batch.batch[cei[0]]
            offsets = torch.zeros(bs + 1, dtype=torch.long, device=X.device)
            offsets[1:] = torch.bincount(batch.batch, minlength=bs).cumsum(0)
            local_src = cei[0] - offsets[graph_idx]
            local_dst = cei[1] - offsets[graph_idx]

            candidate_mask[graph_idx, local_src, local_dst] = True
            candidate_mask[graph_idx, local_dst, local_src] = True

            candidate_labels_dense[graph_idx, local_src, local_dst] = clabels
            candidate_labels_dense[graph_idx, local_dst, local_src] = clabels

            # Overlay ground-truth labels into E at candidate positions so
            # E is fully clean and correct.
            E[graph_idx, local_src, local_dst] = clabels
            E[graph_idx, local_dst, local_src] = clabels

        return X, E, node_mask, candidate_mask, candidate_labels_dense

    # ------------------------------------------------------------------
    # Forward noise restricted to candidate positions
    # ------------------------------------------------------------------

    def _noise_candidates(
        self,
        E_clean: torch.Tensor,
        candidate_mask: torch.Tensor,
        alpha_bar_t: torch.Tensor,
    ) -> torch.Tensor:
        """Return E_t: clean E with candidate positions replaced by Q_bar_t samples.

        Parameters
        ----------
        E_clean : (bs, n, n, de) clean one-hot edges.
        candidate_mask : (bs, n, n) True at candidate positions.
        alpha_bar_t : (bs, 1) per-graph cumulative retention.
        """
        device = E_clean.device
        Qtb = self.transition_model.get_Qt_bar(alpha_bar_t, device)
        # For each candidate position, draw a new class from
        # p(e_t | e_0) = e_0 @ Qt_bar.E  (bs, de, de)
        bs, n, _, de = E_clean.shape
        # Compute probabilities at every position, then sample only at candidates.
        # probE[b, i, j, :] = E_clean[b, i, j, :] @ Qtb.E[b]
        probE = torch.einsum("bijd,bdk->bijk", E_clean, Qtb.E)  # (bs, n, n, de)

        # Sample
        probE_flat = probE.reshape(-1, de).clamp(min=1e-12)
        sampled = probE_flat.multinomial(1).squeeze(-1).reshape(bs, n, n)
        sampled_onehot = F.one_hot(sampled, num_classes=de).float()

        # Symmetrise sampled candidates: draw from upper triangle and mirror
        triu = torch.triu(torch.ones(n, n, device=device, dtype=torch.bool), diagonal=1).unsqueeze(0)
        keep_mask = candidate_mask & triu.expand(bs, -1, -1)
        E_t = E_clean.clone()
        # Apply sampled upper-triangular, mirror to lower
        E_t = torch.where(keep_mask.unsqueeze(-1), sampled_onehot, E_t)
        lower = keep_mask.transpose(-1, -2)
        E_t_up = E_t.clone()
        # Mirror: lower triangle = upper triangle transposed at candidate positions
        E_t_T = E_t_up.transpose(1, 2)
        E_t = torch.where(lower.unsqueeze(-1), E_t_T, E_t_up)
        return E_t

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _sample_t(self, bs: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        t_int = torch.randint(1, self.T + 1, (bs, 1), device=device).float()
        t_float = t_int / self.T
        return t_int, t_float

    def _build_y(self, t_float: torch.Tensor) -> torch.Tensor:
        """Return (bs, 1) y tensor encoding the timestep."""
        return t_float

    def training_step(self, batch, batch_idx):
        X, E_clean, node_mask, candidate_mask, candidate_labels = self._to_dense(batch)
        bs = X.size(0)
        device = X.device

        t_int, t_float = self._sample_t(bs, device)
        alpha_bar_t = self.noise_schedule.get_alpha_bar(t_int=t_int).view(bs, 1)

        E_t = self._noise_candidates(E_clean, candidate_mask, alpha_bar_t)
        y = self._build_y(t_float)

        # Mask to enforce padded positions to zero
        holder = utils.PlaceHolder(X=X, E=E_t, y=y).mask(node_mask)
        pred = self.model(holder.X, holder.E, holder.y, node_mask)

        # Loss only on candidate positions. Use upper triangle to avoid
        # double-counting (i, j) and (j, i).
        triu = torch.triu(
            torch.ones(X.size(1), X.size(1), device=device, dtype=torch.bool),
            diagonal=1,
        ).unsqueeze(0).expand(bs, -1, -1)
        loss_mask = candidate_mask & triu
        if loss_mask.any():
            pred_e = pred.E[loss_mask]                  # (K, de)
            target = candidate_labels[loss_mask].argmax(-1)
            loss = F.cross_entropy(pred_e, target)

            probs = torch.softmax(pred_e, dim=-1)[:, 1]
            self.train_auroc.update(probs.detach(), target.detach().long())
        else:
            loss = torch.tensor(0.0, device=device, requires_grad=True)

        self.log("train/loss", loss, batch_size=bs, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        try:
            auroc = self.train_auroc.compute()
            self.log("train/auroc", auroc, prog_bar=True)
        except ValueError:
            pass
        self.train_auroc.reset()

    # ------------------------------------------------------------------
    # Validation: both scoring modes
    # ------------------------------------------------------------------

    def validation_step(self, batch, batch_idx):
        X, E_clean, node_mask, candidate_mask, candidate_labels = self._to_dense(batch)
        bs = X.size(0)
        device = X.device

        # --- Mode (b): direct scoring at a fixed eval timestep ---
        t_eval_int = max(1, int(round(self.eval_score_t * self.T)))
        t_int = torch.full((bs, 1), float(t_eval_int), device=device)
        t_float = t_int / self.T
        alpha_bar_t = self.noise_schedule.get_alpha_bar(t_int=t_int).view(bs, 1)
        E_t = self._noise_candidates(E_clean, candidate_mask, alpha_bar_t)
        y = self._build_y(t_float)
        holder = utils.PlaceHolder(X=X, E=E_t, y=y).mask(node_mask)
        pred = self.model(holder.X, holder.E, holder.y, node_mask)

        triu = torch.triu(
            torch.ones(X.size(1), X.size(1), device=device, dtype=torch.bool),
            diagonal=1,
        ).unsqueeze(0).expand(bs, -1, -1)
        loss_mask = candidate_mask & triu

        if loss_mask.any():
            pred_e = pred.E[loss_mask]
            target = candidate_labels[loss_mask].argmax(-1).long()
            loss = F.cross_entropy(pred_e, target)
            probs = torch.softmax(pred_e, dim=-1)[:, 1]
            self.val_auroc_score.update(probs, target)
            self.val_ap_score.update(probs, target)
            self.val_f1_score.update(probs, target)
            self.log("val/score_loss", loss, batch_size=bs, prog_bar=True)

        # --- Mode (a): full reverse diffusion, only every N epochs to save time ---
        if (self.current_epoch + 1) % self.eval_sample_every == 0 and loss_mask.any():
            sampled_E = self.sample(
                X, E_clean, node_mask, candidate_mask,
            )
            pred_cls = sampled_E[loss_mask].argmax(-1).long()
            target = candidate_labels[loss_mask].argmax(-1).long()
            self.val_auroc_sample.update(pred_cls.float(), target)
            self.val_ap_sample.update(pred_cls.float(), target)
            self.val_f1_sample.update(pred_cls.float(), target)

    def on_validation_epoch_end(self):
        try:
            self.log("val/auroc_score", self.val_auroc_score.compute(), prog_bar=True)
            self.log("val/ap_score", self.val_ap_score.compute())
            self.log("val/f1_score", self.val_f1_score.compute())
        except ValueError:
            pass
        self.val_auroc_score.reset()
        self.val_ap_score.reset()
        self.val_f1_score.reset()

        if (self.current_epoch + 1) % self.eval_sample_every == 0:
            try:
                self.log("val/auroc_sample", self.val_auroc_sample.compute())
                self.log("val/ap_sample", self.val_ap_sample.compute())
                self.log("val/f1_sample", self.val_f1_sample.compute())
            except ValueError:
                pass
            self.val_auroc_sample.reset()
            self.val_ap_sample.reset()
            self.val_f1_sample.reset()

    # ------------------------------------------------------------------
    # Reverse sampling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample(
        self,
        X: torch.Tensor,
        E_clean: torch.Tensor,
        node_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run the reverse diffusion to sample candidate edges, keeping context fixed.

        Returns a (bs, n, n, de) one-hot edge tensor where non-candidate
        positions equal ``E_clean`` and candidate positions are sampled.
        """
        bs, n = X.size(0), X.size(1)
        device = X.device

        # Initialize candidate positions at the uniform limit distribution.
        triu = torch.triu(
            torch.ones(n, n, device=device, dtype=torch.bool), diagonal=1,
        ).unsqueeze(0).expand(bs, -1, -1)
        init_probs = torch.full((bs, n, n, EDGE_CLASSES), 1.0 / EDGE_CLASSES, device=device)
        init_flat = init_probs.reshape(-1, EDGE_CLASSES)
        init_sampled = init_flat.multinomial(1).squeeze(-1).reshape(bs, n, n)
        init_onehot = F.one_hot(init_sampled, num_classes=EDGE_CLASSES).float()

        E_t = E_clean.clone()
        upper_cand = candidate_mask & triu
        E_t = torch.where(upper_cand.unsqueeze(-1), init_onehot, E_t)
        # Symmetrise: mirror upper to lower at candidate positions
        E_t = torch.where(
            (candidate_mask & triu.transpose(-1, -2)).unsqueeze(-1),
            E_t.transpose(1, 2),
            E_t,
        )

        for s_int in reversed(range(self.T)):
            t_int = torch.full((bs, 1), float(s_int + 1), device=device)
            s_arr = t_int - 1
            t_float = t_int / self.T
            E_t = self._reverse_step(
                X, E_t, E_clean, candidate_mask, node_mask,
                t_float, t_int, s_arr,
            )
        return E_t

    def _reverse_step(
        self,
        X: torch.Tensor,
        E_t: torch.Tensor,
        E_clean: torch.Tensor,
        candidate_mask: torch.Tensor,
        node_mask: torch.Tensor,
        t_float: torch.Tensor,
        t_int: torch.Tensor,
        s_int: torch.Tensor,
    ) -> torch.Tensor:
        """One reverse step t -> s, sampling only candidate edge positions."""
        bs, n, _, de = E_t.shape
        device = X.device

        beta_t = self.noise_schedule(t_int=t_int).view(bs, 1)
        alpha_t_bar = self.noise_schedule.get_alpha_bar(t_int=t_int).view(bs, 1)
        alpha_s_bar = self.noise_schedule.get_alpha_bar(t_int=s_int.clamp(min=0)).view(bs, 1)

        Qt = self.transition_model.get_Qt(beta_t, device)
        Qtb = self.transition_model.get_Qt_bar(alpha_t_bar, device)
        Qsb = self.transition_model.get_Qt_bar(alpha_s_bar, device)

        y = self._build_y(t_float)
        holder = utils.PlaceHolder(X=X, E=E_t, y=y).mask(node_mask)
        pred = self.model(holder.X, holder.E, holder.y, node_mask)
        pred_E_probs = torch.softmax(pred.E, dim=-1)  # (bs, n, n, de)

        # Posterior p(e_s | e_t, e_0) aggregated over predicted e_0
        # Shape: (bs, n*n, de_0, de_tm1)
        posterior = diffusion_utils.compute_batched_over0_posterior_distribution(
            X_t=E_t, Qt=Qt.E, Qsb=Qsb.E, Qtb=Qtb.E,
        )  # (bs, N, d0, d_s)

        # Weight by predicted x_0 probabilities and marginalize
        pred_flat = pred_E_probs.reshape(bs, -1, de)  # (bs, N, d0)
        weighted = pred_flat.unsqueeze(-1) * posterior  # (bs, N, d0, d_s)
        prob_s = weighted.sum(dim=-2)  # (bs, N, d_s)
        prob_s = prob_s.reshape(bs, n, n, de).clamp(min=1e-12)
        prob_s = prob_s / prob_s.sum(dim=-1, keepdim=True)

        # Sample
        sampled = prob_s.reshape(-1, de).multinomial(1).squeeze(-1).reshape(bs, n, n)
        sampled_onehot = F.one_hot(sampled, num_classes=de).float()

        # Only update candidate positions; keep symmetry via upper triangle -> lower.
        triu = torch.triu(
            torch.ones(n, n, device=device, dtype=torch.bool), diagonal=1,
        ).unsqueeze(0).expand(bs, -1, -1)
        upper_cand = candidate_mask & triu
        new_E = E_clean.clone()
        new_E = torch.where(upper_cand.unsqueeze(-1), sampled_onehot, new_E)
        lower_cand = candidate_mask & triu.transpose(-1, -2)
        new_E = torch.where(lower_cand.unsqueeze(-1), new_E.transpose(1, 2), new_E)
        return new_E

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=20,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/auroc_score",
            },
        }
