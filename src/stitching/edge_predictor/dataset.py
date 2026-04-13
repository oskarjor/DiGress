"""Dataset for stitching edge prediction.

Extracts (stitching_subgraph, target_edges) pairs from separator tree triplets.
Each example contains separator nodes + left/right boundary nodes with known
internal edges, and the target is to predict separator-boundary edges.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data, Dataset

from src.leaves.separator_dataclass import SeparatorTreeTrainingDataset


class StitchingData(Data):
    """PyG Data subclass with proper batching for candidate_pairs."""

    def __inc__(self, key: str, value, *args, **kwargs):
        if key == "candidate_pairs":
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key: str, value, *args, **kwargs):
        if key in ("candidate_pairs",):
            return 1  # concatenate along pair dimension
        if key in ("target_labels", "pair_features"):
            return 0  # concatenate along the first dimension
        return super().__cat_dim__(key, value, *args, **kwargs)


def _extract_stitching_example(
    adj: np.ndarray,
    sep_verts: np.ndarray,
    left_leaf_verts: np.ndarray,
    right_leaf_verts: np.ndarray,
) -> Optional[StitchingData]:
    """Build a single stitching PyG Data from a triplet.

    Returns None if either boundary set is empty.
    """
    # Identify actual boundary nodes (child nodes with >= 1 edge to separator)
    left_to_sep = adj[np.ix_(left_leaf_verts, sep_verts)]
    right_to_sep = adj[np.ix_(right_leaf_verts, sep_verts)]

    boundary_left_mask = left_to_sep.sum(axis=1) > 0
    boundary_right_mask = right_to_sep.sum(axis=1) > 0

    boundary_left = left_leaf_verts[boundary_left_mask]
    boundary_right = right_leaf_verts[boundary_right_mask]

    if len(boundary_left) == 0 or len(boundary_right) == 0:
        return None

    # Build local node list: [separator, boundary_left, boundary_right]
    n_sep = len(sep_verts)
    n_bl = len(boundary_left)
    n_br = len(boundary_right)
    n_total = n_sep + n_bl + n_br

    all_orig_ids = np.concatenate([sep_verts, boundary_left, boundary_right])
    orig_to_local = {int(orig): local for local, orig in enumerate(all_orig_ids)}

    # Node features: 3-dim one-hot role + 1-dim degree in known subgraph
    node_type = np.zeros((n_total, 3), dtype=np.float32)
    node_type[:n_sep, 0] = 1.0                         # separator
    node_type[n_sep : n_sep + n_bl, 1] = 1.0           # left boundary
    node_type[n_sep + n_bl :, 2] = 1.0                 # right boundary

    # Build edges with edge features:
    #   edge_type=1: known structural edges (sep-internal, boundary-internal)
    #   edge_type=0: candidate edges (all sep-boundary pairs, both directions)
    # Including candidate edges lets the GNN propagate info across groups.
    edge_src, edge_dst, edge_type = [], [], []

    # Separator internal edges
    sub_adj_sep = adj[np.ix_(sep_verts, sep_verts)]
    rows, cols = np.where(sub_adj_sep > 0)
    for r, c in zip(rows, cols):
        edge_src.append(r)  # already local (0..n_sep-1)
        edge_dst.append(c)
        edge_type.append(1)

    # Boundary-left internal edges
    sub_adj_bl = adj[np.ix_(boundary_left, boundary_left)]
    rows, cols = np.where(sub_adj_bl > 0)
    for r, c in zip(rows, cols):
        edge_src.append(n_sep + r)
        edge_dst.append(n_sep + c)
        edge_type.append(1)

    # Boundary-right internal edges
    sub_adj_br = adj[np.ix_(boundary_right, boundary_right)]
    rows, cols = np.where(sub_adj_br > 0)
    for r, c in zip(rows, cols):
        edge_src.append(n_sep + n_bl + r)
        edge_dst.append(n_sep + n_bl + c)
        edge_type.append(1)

    # All candidate separator-boundary edges (both directions for message passing)
    sep_indices = np.arange(n_sep)
    boundary_indices = np.arange(n_sep, n_total)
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

    # Pairwise structural features (from known edges only):
    #   - Common neighbor count (normalized)
    #   - Jaccard similarity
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

    # Normalize CN count
    max_cn = pair_features[:, 0].max()
    if max_cn > 0:
        pair_features[:, 0] /= max_cn

    # Target labels: does GT edge exist between these pairs?
    target_labels = np.zeros(len(pairs_src), dtype=np.float32)
    for k in range(len(pairs_src)):
        orig_s = all_orig_ids[pairs_src[k]]
        orig_b = all_orig_ids[pairs_dst[k]]
        target_labels[k] = float(adj[orig_s, orig_b] > 0)

    data = StitchingData(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        candidate_pairs=torch.tensor(candidate_pairs, dtype=torch.long),
        pair_features=torch.tensor(pair_features, dtype=torch.float32),
        target_labels=torch.tensor(target_labels, dtype=torch.float32),
        node_type_ids=torch.tensor(
            [0] * n_sep + [1] * n_bl + [2] * n_br, dtype=torch.long
        ),
        n_sep=torch.tensor(n_sep, dtype=torch.long),
        n_bl=torch.tensor(n_bl, dtype=torch.long),
        n_br=torch.tensor(n_br, dtype=torch.long),
    )
    return data


class StitchingEdgeDataset(Dataset):
    """Dataset of stitching edge prediction examples.

    Each item is a PyG Data representing a stitching subgraph with candidate
    pairs and binary target labels for separator-boundary edges.
    """

    def __init__(
        self,
        tree_dir: str | Path,
        graph_ids: Optional[List[int]] = None,
    ):
        super().__init__()
        self.tree_ds = SeparatorTreeTrainingDataset(tree_dir)
        self._items: List[StitchingData] = []
        self._build(graph_ids)

    def _build(self, graph_ids: Optional[List[int]]):
        if graph_ids is None:
            graph_ids = list(range(self.tree_ds.num_graphs))

        for gid in graph_ids:
            graph = self.tree_ds[gid]
            adj = graph.adjacency
            for triplet in graph.separator_triplets:
                data = _extract_stitching_example(
                    adj,
                    triplet.separator_vertices,
                    triplet.left_leaf_vertices,
                    triplet.right_leaf_vertices,
                )
                if data is not None:
                    data.graph_id = torch.tensor(gid, dtype=torch.long)
                    data.depth = torch.tensor(triplet.depth, dtype=torch.long)
                    self._items.append(data)

    def len(self) -> int:
        return len(self._items)

    def get(self, idx: int) -> StitchingData:
        return self._items[idx]


def build_train_val_datasets(
    tree_dir: str | Path,
    train_frac: float = 0.8,
    seed: int = 42,
) -> Tuple[StitchingEdgeDataset, StitchingEdgeDataset]:
    """Build train/val datasets with graph-level split."""
    store = SeparatorTreeTrainingDataset(tree_dir)
    num_graphs = store.num_graphs

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_graphs)
    n_train = int(num_graphs * train_frac)

    train_ids = sorted(perm[:n_train].tolist())
    val_ids = sorted(perm[n_train:].tolist())

    train_ds = StitchingEdgeDataset(tree_dir, graph_ids=train_ids)
    val_ds = StitchingEdgeDataset(tree_dir, graph_ids=val_ids)
    return train_ds, val_ds
