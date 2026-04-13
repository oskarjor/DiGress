"""Tests for the stitching edge predictor."""

import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader

from src.stitching.edge_predictor.dataset import (
    StitchingData,
    StitchingEdgeDataset,
    _extract_stitching_example,
    build_train_val_datasets,
)
from src.stitching.edge_predictor.model import StitchingEdgePredictor


TREE_DIR = "data/planar/tree"


# ---------------------------------------------------------------------------
# Dataset tests
# ---------------------------------------------------------------------------


class TestExtractStitchingExample:
    """Test the core extraction function on a small synthetic graph."""

    def _make_simple_graph(self):
        """6-node graph: sep={0,1}, left={2,3}, right={4,5}
        Edges: 0-1 (sep internal), 2-3 (left internal), 4-5 (right internal),
               0-2, 0-3, 1-4, 1-5 (interface edges = targets)
        """
        adj = np.zeros((6, 6), dtype=np.uint8)
        # sep internal
        adj[0, 1] = adj[1, 0] = 1
        # left internal
        adj[2, 3] = adj[3, 2] = 1
        # right internal
        adj[4, 5] = adj[5, 4] = 1
        # interface (targets)
        adj[0, 2] = adj[2, 0] = 1
        adj[0, 3] = adj[3, 0] = 1
        adj[1, 4] = adj[4, 1] = 1
        adj[1, 5] = adj[5, 1] = 1

        sep = np.array([0, 1])
        left = np.array([2, 3])
        right = np.array([4, 5])
        return adj, sep, left, right

    def test_basic_extraction(self):
        adj, sep, left, right = self._make_simple_graph()
        data = _extract_stitching_example(adj, sep, left, right)

        assert data is not None
        assert data.x.shape[0] == 6  # 2 sep + 2 left + 2 right
        assert data.x.shape[1] == 4  # 3 one-hot + 1 degree

    def test_node_types(self):
        adj, sep, left, right = self._make_simple_graph()
        data = _extract_stitching_example(adj, sep, left, right)

        # First 2 nodes are separator
        assert data.node_type_ids[:2].tolist() == [0, 0]
        # Next 2 are left boundary
        assert data.node_type_ids[2:4].tolist() == [1, 1]
        # Last 2 are right boundary
        assert data.node_type_ids[4:6].tolist() == [2, 2]

    def test_edge_types(self):
        """Known edges have edge_attr=1, candidate edges have edge_attr=0."""
        adj, sep, left, right = self._make_simple_graph()
        data = _extract_stitching_example(adj, sep, left, right)

        assert data.edge_attr is not None
        assert data.edge_attr.shape[0] == data.edge_index.shape[1]

        # Build lookup: (src, dst) -> edge_attr value
        edge_types = {}
        for i in range(data.edge_index.shape[1]):
            s = data.edge_index[0, i].item()
            d = data.edge_index[1, i].item()
            edge_types[(s, d)] = data.edge_attr[i, 0].item()

        # Sep internal (0-1) should be known (edge_attr=1)
        assert edge_types.get((0, 1)) == 1.0
        assert edge_types.get((1, 0)) == 1.0
        # Left internal (2-3) should be known
        assert edge_types.get((2, 3)) == 1.0
        # Right internal (4-5) should be known
        assert edge_types.get((4, 5)) == 1.0

        # Sep-boundary pairs should be candidate (edge_attr=0), both directions
        for s_idx in [0, 1]:
            for b_idx in [2, 3, 4, 5]:
                assert edge_types.get((s_idx, b_idx)) == 0.0
                assert edge_types.get((b_idx, s_idx)) == 0.0

    def test_target_labels_match_gt(self):
        adj, sep, left, right = self._make_simple_graph()
        data = _extract_stitching_example(adj, sep, left, right)

        # 2 sep * 4 boundary = 8 candidate pairs
        assert data.candidate_pairs.shape == (2, 8)
        assert data.target_labels.shape == (8,)

        # 4 positive edges (0-2, 0-3, 1-4, 1-5)
        assert data.target_labels.sum().item() == 4.0

    def test_returns_none_for_no_boundary(self):
        # Graph where left has no edges to separator
        adj = np.zeros((6, 6), dtype=np.uint8)
        adj[0, 1] = adj[1, 0] = 1  # sep internal only
        adj[1, 4] = adj[4, 1] = 1  # right interface only

        sep = np.array([0, 1])
        left = np.array([2, 3])
        right = np.array([4, 5])
        data = _extract_stitching_example(adj, sep, left, right)
        assert data is None


class TestStitchingEdgeDataset:
    """Test dataset loading from actual tree files."""

    def test_loads_successfully(self):
        ds = StitchingEdgeDataset(TREE_DIR, graph_ids=[0, 1, 2])
        assert len(ds) > 0

    def test_data_shapes(self):
        ds = StitchingEdgeDataset(TREE_DIR, graph_ids=[0])
        data = ds[0]

        assert data.x.dim() == 2
        assert data.x.shape[1] == 4
        assert data.edge_index.dim() == 2
        assert data.edge_index.shape[0] == 2
        assert data.candidate_pairs.dim() == 2
        assert data.candidate_pairs.shape[0] == 2
        assert data.target_labels.dim() == 1

        n_sep = data.n_sep.item()
        n_bl = data.n_bl.item()
        n_br = data.n_br.item()
        assert data.x.shape[0] == n_sep + n_bl + n_br
        assert data.candidate_pairs.shape[1] == n_sep * (n_bl + n_br)

    def test_train_val_split(self):
        train_ds, val_ds = build_train_val_datasets(TREE_DIR, train_frac=0.8)
        total = len(train_ds) + len(val_ds)
        # Should cover all triplets (some may be filtered)
        full_ds = StitchingEdgeDataset(TREE_DIR)
        assert total == len(full_ds)

    def test_batching(self):
        ds = StitchingEdgeDataset(TREE_DIR, graph_ids=[0, 1])
        loader = DataLoader(ds, batch_size=len(ds), shuffle=False)
        batch = next(iter(loader))

        # candidate_pairs should have been offset by cumulative node count
        assert batch.candidate_pairs.max().item() < batch.x.shape[0]


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestStitchingEdgePredictor:
    def test_forward_pass(self):
        model = StitchingEdgePredictor(node_feat_dim=4, hidden_dim=32, num_layers=2)
        ds = StitchingEdgeDataset(TREE_DIR, graph_ids=[0])
        loader = DataLoader(ds, batch_size=len(ds))
        batch = next(iter(loader))

        logits = model(batch)
        assert logits.shape == batch.target_labels.shape

    def test_gradients_flow(self):
        model = StitchingEdgePredictor(node_feat_dim=4, hidden_dim=32, num_layers=2)
        ds = StitchingEdgeDataset(TREE_DIR, graph_ids=[0])
        loader = DataLoader(ds, batch_size=len(ds))
        batch = next(iter(loader))

        logits = model(batch)
        loss = model._compute_loss(logits, batch.target_labels)
        loss.backward()

        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        assert has_grad

    def test_batch_independence(self):
        """Verify model gives same predictions regardless of batching."""
        model = StitchingEdgePredictor(node_feat_dim=4, hidden_dim=32, num_layers=2)
        model.eval()

        ds = StitchingEdgeDataset(TREE_DIR, graph_ids=[0, 1])
        if len(ds) < 2:
            pytest.skip("Need at least 2 examples")

        # Single-item prediction
        loader_single = DataLoader(ds, batch_size=1, shuffle=False)
        single_logits = []
        for batch in loader_single:
            with torch.no_grad():
                single_logits.append(model(batch))

        # Batched prediction
        loader_batch = DataLoader(ds, batch_size=len(ds), shuffle=False)
        batch = next(iter(loader_batch))
        with torch.no_grad():
            batch_logits = model(batch)

        # Split batch logits by graph
        offset = 0
        for i, sl in enumerate(single_logits):
            n = sl.shape[0]
            torch.testing.assert_close(
                batch_logits[offset : offset + n], sl, atol=1e-5, rtol=1e-5
            )
            offset += n
