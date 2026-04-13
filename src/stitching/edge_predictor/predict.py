"""Inference wrapper for the learned edge predictor.

Used by assemble.py to replace random bipartite edge placement with learned
predictions at stitching time.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch

from src.stitching.edge_predictor.dataset import StitchingData
from src.stitching.edge_predictor.model import StitchingEdgePredictor


class LearnedEdgePredictor:
    """Wraps a trained StitchingEdgePredictor for use in the stitching pipeline.

    Parameters
    ----------
    checkpoint_path : str
        Path to the trained model checkpoint.
    device : str
        Device for inference ('cpu' or 'cuda').
    threshold : float
        Edge probability threshold (used when mode='threshold').
    mode : str
        'threshold' for deterministic or 'sample' for stochastic predictions.
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        threshold: float = 0.5,
        mode: str = "sample",
    ):
        self.model = StitchingEdgePredictor.load_from_checkpoint(
            checkpoint_path, map_location=device
        )
        self.model.eval()
        self.model.to(device)
        self.device = device
        self.threshold = threshold
        self.mode = mode

    def predict_edges(
        self,
        sep_verts: np.ndarray,
        boundary_left: np.ndarray,
        boundary_right: np.ndarray,
        adj_so_far: np.ndarray,
        template_adj: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> List[Tuple[int, int]]:
        """Predict separator-boundary interface edges.

        Parameters
        ----------
        sep_verts : array of original vertex IDs for separator nodes
        boundary_left : array of original vertex IDs for left boundary nodes
        boundary_right : array of original vertex IDs for right boundary nodes
        adj_so_far : current adjacency matrix (with leaf edges placed)
        template_adj : ground truth adjacency (used for known internal edges)
        rng : random generator (used when mode='sample')

        Returns
        -------
        List of (u, v) edge pairs in original vertex IDs to add.
        """
        if len(boundary_left) == 0 and len(boundary_right) == 0:
            return []

        # Build the stitching subgraph using the same format as training
        data = self._build_inference_data(
            sep_verts, boundary_left, boundary_right, template_adj
        )
        if data is None:
            return []

        data = data.to(self.device)

        with torch.no_grad():
            logits = self.model(data)
            probs = torch.sigmoid(logits).cpu().numpy()

        # Decide which edges to add
        if self.mode == "threshold":
            mask = probs >= self.threshold
        elif self.mode == "sample":
            if rng is None:
                rng = np.random.default_rng()
            mask = rng.random(len(probs)) < probs
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        # Map back to original vertex IDs
        all_orig_ids = np.concatenate([sep_verts, boundary_left, boundary_right])
        pairs = data.candidate_pairs.cpu().numpy()
        edges = []
        for k in np.where(mask)[0]:
            local_s = pairs[0, k]
            local_b = pairs[1, k]
            orig_s = int(all_orig_ids[local_s])
            orig_b = int(all_orig_ids[local_b])
            edges.append((orig_s, orig_b))

        return edges

    def _build_inference_data(
        self,
        sep_verts: np.ndarray,
        boundary_left: np.ndarray,
        boundary_right: np.ndarray,
        adj: np.ndarray,
    ) -> StitchingData | None:
        """Build a StitchingData for inference (same format as training).

        Includes both known structural edges (edge_attr=1) and candidate
        separator-boundary edges (edge_attr=0) so the GNN can propagate
        information across node groups.
        """
        n_sep = len(sep_verts)
        n_bl = len(boundary_left)
        n_br = len(boundary_right)
        n_total = n_sep + n_bl + n_br

        if n_total == 0:
            return None

        # Node features: 3-dim one-hot role + 1-dim degree
        node_type = np.zeros((n_total, 3), dtype=np.float32)
        node_type[:n_sep, 0] = 1.0
        node_type[n_sep : n_sep + n_bl, 1] = 1.0
        node_type[n_sep + n_bl :, 2] = 1.0

        # Build edges with edge features matching training format:
        #   edge_type=1: known structural edges (internal to each group)
        #   edge_type=0: candidate edges (all sep-boundary pairs, both directions)
        edge_src, edge_dst, edge_type = [], [], []

        # Separator internal edges
        sub_adj_sep = adj[np.ix_(sep_verts, sep_verts)]
        rows, cols = np.where(sub_adj_sep > 0)
        for r, c in zip(rows, cols):
            edge_src.append(r)
            edge_dst.append(c)
            edge_type.append(1)

        # Boundary-left internal edges
        if n_bl > 0:
            sub_adj_bl = adj[np.ix_(boundary_left, boundary_left)]
            rows, cols = np.where(sub_adj_bl > 0)
            for r, c in zip(rows, cols):
                edge_src.append(n_sep + r)
                edge_dst.append(n_sep + c)
                edge_type.append(1)

        # Boundary-right internal edges
        if n_br > 0:
            sub_adj_br = adj[np.ix_(boundary_right, boundary_right)]
            rows, cols = np.where(sub_adj_br > 0)
            for r, c in zip(rows, cols):
                edge_src.append(n_sep + n_bl + r)
                edge_dst.append(n_sep + n_bl + c)
                edge_type.append(1)

        # All candidate separator-boundary edges (both directions for message passing)
        sep_indices = np.arange(n_sep)
        boundary_indices = np.arange(n_sep, n_total)
        if len(boundary_indices) == 0:
            return None
        for s_idx in sep_indices:
            for b_idx in boundary_indices:
                edge_src.append(s_idx)
                edge_dst.append(b_idx)
                edge_type.append(0)
                edge_src.append(b_idx)
                edge_dst.append(s_idx)
                edge_type.append(0)

        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_attr = torch.tensor(edge_type, dtype=torch.float32).unsqueeze(-1)

        # Degree in known subgraph only (edge_type==1)
        known_mask = (edge_attr.squeeze(-1) == 1)
        known_ei = edge_index[:, known_mask]
        degree = np.zeros(n_total, dtype=np.float32)
        if known_ei.shape[1] > 0:
            for i in range(n_total):
                degree[i] = (known_ei[0] == i).sum().item()
        max_deg = max(degree.max(), 1.0)
        degree /= max_deg

        x = np.concatenate([node_type, degree.reshape(-1, 1)], axis=1)

        # Candidate pairs (for scoring): all (sep_idx, boundary_idx) — one direction
        pairs_src = np.repeat(sep_indices, len(boundary_indices))
        pairs_dst = np.tile(boundary_indices, len(sep_indices))
        candidate_pairs = np.stack([pairs_src, pairs_dst], axis=0)

        # Pairwise structural features (CN count, Jaccard) from known edges
        known_adj = np.zeros((n_total, n_total), dtype=np.float32)
        if known_ei.shape[1] > 0:
            src_k = known_ei[0].numpy()
            dst_k = known_ei[1].numpy()
            known_adj[src_k, dst_k] = 1.0

        pair_features = np.zeros((len(pairs_src), 2), dtype=np.float32)
        for k in range(len(pairs_src)):
            s, b = pairs_src[k], pairs_dst[k]
            neighbors_s = set(np.where(known_adj[s] > 0)[0])
            neighbors_b = set(np.where(known_adj[b] > 0)[0])
            cn = len(neighbors_s & neighbors_b)
            union = len(neighbors_s | neighbors_b)
            pair_features[k, 0] = cn
            pair_features[k, 1] = cn / union if union > 0 else 0.0
        max_cn = pair_features[:, 0].max()
        if max_cn > 0:
            pair_features[:, 0] /= max_cn

        return StitchingData(
            x=torch.tensor(x, dtype=torch.float32),
            edge_index=edge_index,
            edge_attr=edge_attr,
            candidate_pairs=torch.tensor(candidate_pairs, dtype=torch.long),
            pair_features=torch.tensor(pair_features, dtype=torch.float32),
            target_labels=torch.zeros(len(pairs_src), dtype=torch.float32),
            node_type_ids=torch.tensor(
                [0] * n_sep + [1] * n_bl + [2] * n_br, dtype=torch.long
            ),
            n_sep=torch.tensor(n_sep, dtype=torch.long),
            n_bl=torch.tensor(n_bl, dtype=torch.long),
            n_br=torch.tensor(n_br, dtype=torch.long),
        )
