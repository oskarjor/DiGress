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

# Conditioning extras (see docstring below for details).
# Role-pair one-hot over undirected {sep-sep, BL-BL, BR-BR, sep-BL, sep-BR, BL-BR}.
ROLE_PAIR_CLASSES = 6
# Pairwise structural: normalized CN, Jaccard, Adamic-Adar.
NUM_STRUCTURAL_FEATS = 3
E_EXTRA_DIM = ROLE_PAIR_CLASSES + NUM_STRUCTURAL_FEATS  # 9
# Global y extras: log(n_sep), log(n_bl), log(n_br), depth, known-edge density.
Y_EXTRA_DIM = 5


class SparseStitchingDiffusion(pl.LightningModule):
    """Discrete diffusion model that only noises separator<->boundary edges.

    Conditioning
    ------------
    The model receives a richer view than just (role one-hot, edge state, t):

    * **X** (``ROLE_CLASSES=3``): one-hot role {sep, B_L, B_R}.
    * **E** (``EDGE_CLASSES + E_EXTRA_DIM = 2 + 9 = 11``):
        - channels [0:2] = edge state (no-edge / edge), noised only at
          candidate positions -- output-coupled via the end skip connection;
        - channels [2:8] = role-pair one-hot over the undirected categories
          {sep-sep, B_L-B_L, B_R-B_R, sep-B_L, sep-B_R, B_L-B_R}, making
          the "kind of pair" explicit at every position;
        - channels [8:11] = pairwise structural features (normalized common
          neighbors, Jaccard, Adamic-Adar) computed from the *current*
          graph state (known edges + noised E_t candidates), recomputed per
          forward call. Using E_t rather than known-only keeps CN(sep, B)
          nonzero -- it's trivially 0 over just the known graph since every
          sep<->boundary edge is a candidate.
    * **y** (``1 + Y_EXTRA_DIM = 6``): [t_float, log(n_sep), log(n_bl),
      log(n_br), depth, known-edge density]. The non-temporal entries are
      constant per example and give the model global size/structure context.

    The GraphTransformer's end-skip copies ``E[..., :EDGE_CLASSES]`` onto
    the prediction, so keeping the edge state in the first two channels is
    required.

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
       AUROC/AP/F1. Default ``eval_score_t=1.0`` mirrors the end-use of
       this model: candidate edges are drawn from the uniform limit
       distribution (zero residual signal), so the model predicts from
       node features + known context edges only -- the same information
       the GNN baseline sees.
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
        eval_score_t: float = 1.0,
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

        # Input dims are larger than output dims because of the conditioning
        # extras (role-pair one-hot + structural features on E, global extras
        # on y). The GraphTransformer's end-skip copies E[..., :EDGE_CLASSES]
        # onto the prediction, so the edge state must stay in the first two E
        # channels -- see the class docstring.
        self.model = GraphTransformer(
            n_layers=n_layers,
            input_dims={
                "X": ROLE_CLASSES,
                "E": EDGE_CLASSES + E_EXTRA_DIM,
                "y": 1 + Y_EXTRA_DIM,
            },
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

    def _to_dense(self, batch) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
    ]:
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
        role_pair : (bs, n_max, n_max, ROLE_PAIR_CLASSES) one-hot role-pair,
            zero at padded/diagonal positions. Static per example; does not
            depend on t.
        y_base_extras : (bs, Y_EXTRA_DIM) per-example global context. Static
            per example (log sizes, depth, known density); t_float is
            concatenated separately at forward time.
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

        role_ids_dense = X.argmax(dim=-1)  # (bs, n_max); invalid at padded nodes
        role_pair = self._compute_role_pair(role_ids_dense, node_mask)
        y_base_extras = self._compute_y_base_extras(batch, node_mask, candidate_mask, E)

        return X, E, node_mask, candidate_mask, candidate_labels_dense, role_pair, y_base_extras

    # ------------------------------------------------------------------
    # Conditioning extras
    # ------------------------------------------------------------------

    def _compute_role_pair(
        self,
        role_ids: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return (bs, n, n, ROLE_PAIR_CLASSES) one-hot role-pair features.

        Categories (undirected):
            0: sep-sep,   1: B_L-B_L, 2: B_R-B_R,
            3: sep-B_L,   4: sep-B_R, 5: B_L-B_R.
        Zero at padded positions and on the diagonal.
        """
        bs, n = role_ids.shape
        device = role_ids.device
        r_i = role_ids.unsqueeze(2).expand(bs, n, n)
        r_j = role_ids.unsqueeze(1).expand(bs, n, n)
        lo = torch.minimum(r_i, r_j)
        hi = torch.maximum(r_i, r_j)
        # Map (lo, hi) with lo <= hi to category id.
        # (0,0)->0, (1,1)->1, (2,2)->2, (0,1)->3, (0,2)->4, (1,2)->5
        cat = torch.zeros_like(lo)
        cat = torch.where((lo == 0) & (hi == 0), torch.full_like(cat, 0), cat)
        cat = torch.where((lo == 1) & (hi == 1), torch.full_like(cat, 1), cat)
        cat = torch.where((lo == 2) & (hi == 2), torch.full_like(cat, 2), cat)
        cat = torch.where((lo == 0) & (hi == 1), torch.full_like(cat, 3), cat)
        cat = torch.where((lo == 0) & (hi == 2), torch.full_like(cat, 4), cat)
        cat = torch.where((lo == 1) & (hi == 2), torch.full_like(cat, 5), cat)
        onehot = F.one_hot(cat.clamp(0, ROLE_PAIR_CLASSES - 1),
                           num_classes=ROLE_PAIR_CLASSES).float()
        # Zero out padding and diagonal
        pair_mask = (node_mask.unsqueeze(1) & node_mask.unsqueeze(2)).float()
        eye = torch.eye(n, device=device, dtype=pair_mask.dtype).unsqueeze(0)
        pair_mask = pair_mask * (1.0 - eye)
        return onehot * pair_mask.unsqueeze(-1)

    def _compute_y_base_extras(
        self,
        batch,
        node_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        E_clean: torch.Tensor,
    ) -> torch.Tensor:
        """Return (bs, Y_EXTRA_DIM) non-temporal global features per example.

        [log1p(n_sep), log1p(n_bl), log1p(n_br), depth, known_density].
        Density is computed over the *known* positions only (excluding
        candidate pairs and the diagonal) so no GT candidate information
        leaks into the global summary.
        """
        bs = node_mask.size(0)
        device = node_mask.device
        n_sep = batch.n_sep.float().view(bs, 1)
        n_bl = batch.n_bl.float().view(bs, 1)
        n_br = batch.n_br.float().view(bs, 1)
        depth = batch.depth.float().view(bs, 1)

        n = node_mask.size(1)
        eye_bool = torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0)
        pair_mask = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
        known_pair_mask = pair_mask & ~candidate_mask & ~eye_bool
        edge_indicator = E_clean[..., 1]  # (bs, n, n)
        known_edges = (edge_indicator * known_pair_mask.float()).sum(dim=(1, 2)) / 2.0
        possible_known = known_pair_mask.float().sum(dim=(1, 2)) / 2.0
        known_density = (known_edges / possible_known.clamp(min=1.0)).view(bs, 1)

        extras = torch.cat([
            torch.log1p(n_sep),
            torch.log1p(n_bl),
            torch.log1p(n_br),
            depth,
            known_density,
        ], dim=1)
        return extras.to(device)

    def _compute_structural_feats(
        self,
        E_current: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return (bs, n, n, NUM_STRUCTURAL_FEATS) pairwise features from E_current.

        Uses channel 1 of ``E_current`` as the current adjacency indicator
        (this includes both known in-group edges and the noised candidates),
        then computes:
            - normalized common-neighbor count (by per-graph max)
            - Jaccard similarity = CN / (deg_i + deg_j - CN)
            - Adamic-Adar = sum_k A_ik A_jk / log(deg_k + 2)

        Using the noised graph rather than known-only keeps CN(sep, boundary)
        nonzero and lets the model see an evolving structural summary as
        denoising progresses.
        """
        bs, n, _, _ = E_current.shape
        device = E_current.device
        pair_mask = (node_mask.unsqueeze(1) & node_mask.unsqueeze(2)).float()
        eye = torch.eye(n, device=device, dtype=pair_mask.dtype).unsqueeze(0)
        A = E_current[..., 1] * pair_mask * (1.0 - eye)  # (bs, n, n) in {0, 1}

        CN = torch.matmul(A, A)
        deg = A.sum(dim=-1)  # (bs, n)
        deg_i = deg.unsqueeze(2).expand(bs, n, n)
        deg_j = deg.unsqueeze(1).expand(bs, n, n)
        union = (deg_i + deg_j - CN).clamp(min=1e-6)
        Jaccard = torch.where(
            (deg_i + deg_j) > 0, CN / union, torch.zeros_like(CN),
        )

        inv_log_deg = 1.0 / torch.log(deg + 2.0)  # (bs, n)
        Aw = A * inv_log_deg.unsqueeze(1)  # weight on the summation index k
        AA = torch.matmul(Aw, A.transpose(-1, -2))

        # Normalize CN and AA per-example by max (matches the GNN baseline).
        cn_max = CN.amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        aa_max = AA.amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        CN_n = CN / cn_max
        AA_n = AA / aa_max

        feats = torch.stack([CN_n, Jaccard, AA_n], dim=-1)  # (bs, n, n, 3)
        return feats * pair_mask.unsqueeze(-1) * (1.0 - eye).unsqueeze(-1)

    def _augment_inputs(
        self,
        E_t: torch.Tensor,
        t_float: torch.Tensor,
        role_pair: torch.Tensor,
        y_base_extras: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Assemble enriched (E_aug, y_aug) from noised state and precomputed extras.

        Returns
        -------
        E_aug : (bs, n, n, EDGE_CLASSES + E_EXTRA_DIM) -- edge state followed
            by role-pair one-hot and structural features.
        y_aug : (bs, 1 + Y_EXTRA_DIM) -- t_float followed by static extras.
        """
        structural = self._compute_structural_feats(E_t, node_mask)
        E_aug = torch.cat([E_t, role_pair, structural], dim=-1)
        y_aug = torch.cat([t_float, y_base_extras], dim=1)
        return E_aug, y_aug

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

    def training_step(self, batch, batch_idx):
        (X, E_clean, node_mask, candidate_mask, candidate_labels,
         role_pair, y_base_extras) = self._to_dense(batch)
        bs = X.size(0)
        device = X.device

        t_int, t_float = self._sample_t(bs, device)
        alpha_bar_t = self.noise_schedule.get_alpha_bar(t_int=t_int).view(bs, 1)

        E_t = self._noise_candidates(E_clean, candidate_mask, alpha_bar_t)
        E_aug, y_aug = self._augment_inputs(
            E_t, t_float, role_pair, y_base_extras, node_mask,
        )

        # Mask to enforce padded positions to zero (operates on the edge-state
        # channels; extras were already masked when built).
        holder = utils.PlaceHolder(X=X, E=E_aug, y=y_aug).mask(node_mask)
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
        (X, E_clean, node_mask, candidate_mask, candidate_labels,
         role_pair, y_base_extras) = self._to_dense(batch)
        bs = X.size(0)
        device = X.device

        # --- Mode (b): direct scoring at a fixed eval timestep ---
        t_eval_int = max(1, int(round(self.eval_score_t * self.T)))
        t_int = torch.full((bs, 1), float(t_eval_int), device=device)
        t_float = t_int / self.T
        alpha_bar_t = self.noise_schedule.get_alpha_bar(t_int=t_int).view(bs, 1)
        E_t = self._noise_candidates(E_clean, candidate_mask, alpha_bar_t)
        E_aug, y_aug = self._augment_inputs(
            E_t, t_float, role_pair, y_base_extras, node_mask,
        )
        holder = utils.PlaceHolder(X=X, E=E_aug, y=y_aug).mask(node_mask)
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
                X, E_clean, node_mask, candidate_mask, role_pair, y_base_extras,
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
        role_pair: torch.Tensor,
        y_base_extras: torch.Tensor,
    ) -> torch.Tensor:
        """Run the reverse diffusion to sample candidate edges, keeping context fixed.

        Returns a (bs, n, n, de) one-hot edge tensor where non-candidate
        positions equal ``E_clean`` and candidate positions are sampled.

        ``role_pair`` and ``y_base_extras`` are the precomputed conditioning
        extras for this batch (obtained from ``_to_dense``).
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
                t_float, t_int, s_arr, role_pair, y_base_extras,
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
        role_pair: torch.Tensor,
        y_base_extras: torch.Tensor,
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

        E_aug, y_aug = self._augment_inputs(
            E_t, t_float, role_pair, y_base_extras, node_mask,
        )
        holder = utils.PlaceHolder(X=X, E=E_aug, y=y_aug).mask(node_mask)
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
