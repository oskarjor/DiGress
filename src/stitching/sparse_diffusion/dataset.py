"""Dataset for sparse-diffusion stitching edge prediction.

Each example is a stitching subgraph (separator + left boundary + right
boundary) with three kinds of node pairs:

* **Known edges** (in-group, i.e. sep-sep / B_L-B_L / B_R-B_R): fixed
  context. Never noised. One-hot edge class 1 (= "edge present") in the
  dense representation where an edge exists, else class 0.
* **Candidate edges** (sep <-> B_L, sep <-> B_R): the diffusion target.
  Binary labels come from the ground-truth adjacency.
* **Forbidden positions** (B_L <-> B_R): always no-edge by construction
  (vertex-separator property). Treated as fixed no-edge context.

The 80/20 graph-level train/val split mirrors
``src.stitching.edge_predictor.dataset.build_train_val_datasets`` so that
metrics are directly comparable to the GNN baseline.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data, Dataset

from src.leaves.separator_dataclass import SeparatorTreeTrainingDataset


class SparseStitchingData(Data):
    """PyG Data subclass with correct batching for stitching-specific fields.

    Inherits default behavior for ``x``, ``edge_index``, ``edge_attr`` (which
    hold the *known* edges). Adds ``candidate_edge_index``, ``candidate_labels``
    with the right ``__inc__``/``__cat_dim__`` rules for batching.
    """

    def __inc__(self, key: str, value, *args, **kwargs):
        if key == "candidate_edge_index":
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key: str, value, *args, **kwargs):
        if key == "candidate_edge_index":
            return 1
        if key in ("candidate_labels", "role_ids"):
            return 0
        return super().__cat_dim__(key, value, *args, **kwargs)


def _extract_example(
    adj: np.ndarray,
    sep_verts: np.ndarray,
    left_leaf_verts: np.ndarray,
    right_leaf_verts: np.ndarray,
) -> Optional[SparseStitchingData]:
    """Build one :class:`SparseStitchingData` example from a tree triplet.

    Returns None if either boundary set is empty (no edges to predict).

    Node layout: [separator, left boundary, right boundary]
    Candidate edges: upper-triangular pairs (local_sep, local_boundary) with
    local_sep < local_boundary (always true given the layout).
    """
    # Boundary = child nodes with >= 1 ground-truth edge to separator
    left_to_sep = adj[np.ix_(left_leaf_verts, sep_verts)]
    right_to_sep = adj[np.ix_(right_leaf_verts, sep_verts)]
    boundary_left = left_leaf_verts[left_to_sep.sum(axis=1) > 0]
    boundary_right = right_leaf_verts[right_to_sep.sum(axis=1) > 0]

    if len(boundary_left) == 0 or len(boundary_right) == 0:
        return None

    n_sep = len(sep_verts)
    n_bl = len(boundary_left)
    n_br = len(boundary_right)
    n_total = n_sep + n_bl + n_br

    all_orig = np.concatenate([sep_verts, boundary_left, boundary_right])

    # Node features: one-hot role (3-dim)
    role_ids = np.concatenate(
        [np.zeros(n_sep, dtype=np.int64),
         np.ones(n_bl, dtype=np.int64),
         2 * np.ones(n_br, dtype=np.int64)]
    )
    x = np.zeros((n_total, 3), dtype=np.float32)
    x[np.arange(n_total), role_ids] = 1.0

    # Known edges = in-group edges (sep-sep, B_L-B_L, B_R-B_R)
    # Edge attr is one-hot 2-class: [no_edge, edge] = [0, 1] for present edges.
    known_src, known_dst = [], []
    for start, verts in (
        (0, sep_verts),
        (n_sep, boundary_left),
        (n_sep + n_bl, boundary_right),
    ):
        sub = adj[np.ix_(verts, verts)]
        rows, cols = np.where(sub > 0)
        # Both directions (undirected)
        known_src.extend((rows + start).tolist())
        known_dst.extend((cols + start).tolist())

    if known_src:
        known_edge_index = torch.tensor([known_src, known_dst], dtype=torch.long)
        known_edge_attr = torch.zeros(len(known_src), 2, dtype=torch.float32)
        known_edge_attr[:, 1] = 1.0  # class 1 = edge present
    else:
        known_edge_index = torch.zeros(2, 0, dtype=torch.long)
        known_edge_attr = torch.zeros(0, 2, dtype=torch.float32)

    # Candidate edges: all (sep, boundary) pairs, upper-triangular only.
    # Node layout guarantees sep indices < boundary indices, so these are
    # already upper-triangular when we put sep in row 0.
    sep_idx = np.arange(n_sep)
    boundary_idx = np.arange(n_sep, n_total)
    pairs_src = np.repeat(sep_idx, len(boundary_idx))
    pairs_dst = np.tile(boundary_idx, len(sep_idx))
    candidate_edge_index = torch.tensor(
        np.stack([pairs_src, pairs_dst], axis=0), dtype=torch.long,
    )

    # Candidate labels: one-hot 2-class using ground-truth adjacency
    K = len(pairs_src)
    candidate_labels = torch.zeros(K, 2, dtype=torch.float32)
    for k in range(K):
        orig_s = all_orig[pairs_src[k]]
        orig_b = all_orig[pairs_dst[k]]
        cls = int(adj[orig_s, orig_b] > 0)
        candidate_labels[k, cls] = 1.0

    data = SparseStitchingData(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=known_edge_index,
        edge_attr=known_edge_attr,
        candidate_edge_index=candidate_edge_index,
        candidate_labels=candidate_labels,
        role_ids=torch.tensor(role_ids, dtype=torch.long),
        n_sep=torch.tensor(n_sep, dtype=torch.long),
        n_bl=torch.tensor(n_bl, dtype=torch.long),
        n_br=torch.tensor(n_br, dtype=torch.long),
    )
    return data


class SparseStitchingDataset(Dataset):
    """Dataset of stitching examples in sparse-diffusion-friendly format.

    Parameters
    ----------
    tree_dir:
        Directory containing separator-tree ``.npz`` files produced by
        ``src.leaves.preprocess``.
    graph_ids:
        Optional list of graph IDs to include. If ``None``, uses all graphs.
    """

    def __init__(
        self,
        tree_dir: str | Path,
        graph_ids: Optional[List[int]] = None,
    ):
        super().__init__()
        self.tree_ds = SeparatorTreeTrainingDataset(tree_dir)
        self._items: List[SparseStitchingData] = []
        self._build(graph_ids)

    def _build(self, graph_ids: Optional[List[int]]):
        if graph_ids is None:
            graph_ids = list(range(self.tree_ds.num_graphs))
        for gid in graph_ids:
            graph = self.tree_ds[gid]
            adj = graph.adjacency
            for triplet in graph.separator_triplets:
                data = _extract_example(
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

    def get(self, idx: int) -> SparseStitchingData:
        return self._items[idx]


def build_train_val_datasets(
    tree_dir: str | Path,
    train_frac: float = 0.8,
    seed: int = 42,
) -> Tuple[SparseStitchingDataset, SparseStitchingDataset]:
    """Build train/val datasets with the same graph-level split used by the GNN baseline.

    Uses ``numpy.random.default_rng(seed)`` permutation of graph IDs; the
    first ``train_frac`` fraction goes to train, the rest to val. Default
    seed=42 matches ``src.stitching.edge_predictor.dataset.build_train_val_datasets``.
    """
    store = SeparatorTreeTrainingDataset(tree_dir)
    num_graphs = store.num_graphs
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_graphs)
    n_train = int(num_graphs * train_frac)
    train_ids = sorted(perm[:n_train].tolist())
    val_ids = sorted(perm[n_train:].tolist())

    train_ds = SparseStitchingDataset(tree_dir, graph_ids=train_ids)
    val_ds = SparseStitchingDataset(tree_dir, graph_ids=val_ids)
    return train_ds, val_ds
