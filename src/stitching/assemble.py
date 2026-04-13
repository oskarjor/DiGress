"""Heuristic graph stitching: reassemble generated leaf subgraphs into full
graphs using separator tree templates from the training set.

Algorithm
---------
1. Load a separator tree template (from ``data/planar/tree/``).
2. For each leaf slot in the tree, pick a generated leaf whose node count
   matches (or is closest to) the slot's size.
3. Place leaf-internal edges into the corresponding block of the full
   adjacency matrix.
4. For each internal node (separator), add random edges between separator
   vertices and the children, matching the edge counts from the template.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Tree template loading
# ---------------------------------------------------------------------------

class TreeTemplate:
    """One separator tree loaded from an .npz file."""

    def __init__(self, path: str | Path):
        d = np.load(path)
        self.adjacency: np.ndarray = d["adjacency"]
        self.node_id: np.ndarray = d["node_id"]
        self.parent_id: np.ndarray = d["parent_id"]
        self.left_child_id: np.ndarray = d["left_child_id"]
        self.right_child_id: np.ndarray = d["right_child_id"]
        self.depths: np.ndarray = d["depths"]
        self._vert_ptr: np.ndarray = d["node_vertices_ptr"]
        self._vert_flat: np.ndarray = d["node_vertices_flat"]
        self.n_nodes = self.adjacency.shape[0]  # total graph vertices

    def vertices(self, tree_node_idx: int) -> np.ndarray:
        """Return the original vertex IDs belonging to a given tree node."""
        s, e = self._vert_ptr[tree_node_idx], self._vert_ptr[tree_node_idx + 1]
        return self._vert_flat[s:e]

    def is_leaf(self, tree_node_idx: int) -> bool:
        return self.left_child_id[tree_node_idx] == -1

    def leaf_indices(self) -> List[int]:
        return [i for i in range(len(self.node_id)) if self.is_leaf(i)]

    def internal_indices(self) -> List[int]:
        return [i for i in range(len(self.node_id)) if not self.is_leaf(i)]

    def all_leaf_vertices_under(self, tree_node_idx: int) -> np.ndarray:
        """Collect all vertices from leaf descendants of a subtree."""
        if self.is_leaf(tree_node_idx):
            return self.vertices(tree_node_idx)
        left = self.left_child_id[tree_node_idx]
        right = self.right_child_id[tree_node_idx]
        return np.concatenate([
            self.all_leaf_vertices_under(left),
            self.all_leaf_vertices_under(right),
        ])


def load_all_templates(tree_dir: str | Path) -> List[TreeTemplate]:
    """Load all graph tree templates from a directory."""
    tree_dir = Path(tree_dir)
    paths = sorted(tree_dir.glob("graph_*.npz"))
    return [TreeTemplate(p) for p in paths]


# ---------------------------------------------------------------------------
# Leaf matching
# ---------------------------------------------------------------------------

def match_leaves_by_size(
    needed_sizes: List[int],
    generated_adjs: List[np.ndarray],
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """For each needed size, pick the generated leaf with closest node count.

    Uses greedy matching with random tie-breaking. Each generated leaf is used
    at most once; if the pool is exhausted, it wraps around (with shuffle).
    """
    pool = list(range(len(generated_adjs)))
    rng.shuffle(pool)
    gen_sizes = np.array([a.shape[0] for a in generated_adjs])

    matched = []
    used = set()
    for needed in needed_sizes:
        # Find unused leaf with closest size
        best_idx = None
        best_diff = float("inf")
        for idx in pool:
            if idx in used:
                continue
            diff = abs(gen_sizes[idx] - needed)
            if diff < best_diff:
                best_diff = diff
                best_idx = idx
                if diff == 0:
                    break

        if best_idx is None:
            # Pool exhausted — reset and reshuffle
            used.clear()
            pool = list(range(len(generated_adjs)))
            rng.shuffle(pool)
            best_idx = pool[0]

        used.add(best_idx)
        matched.append(generated_adjs[best_idx])

    return matched


# ---------------------------------------------------------------------------
# Heuristic edge generation for separators
# ---------------------------------------------------------------------------

def _add_random_bipartite_edges(
    adj: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
    n_edges: int,
    rng: np.random.Generator,
) -> None:
    """Add n_edges random undirected edges between group_a and group_b."""
    if n_edges <= 0 or len(group_a) == 0 or len(group_b) == 0:
        return
    max_possible = len(group_a) * len(group_b)
    n_edges = min(n_edges, max_possible)

    added = 0
    attempts = 0
    max_attempts = n_edges * 10
    while added < n_edges and attempts < max_attempts:
        u = group_a[rng.integers(len(group_a))]
        v = group_b[rng.integers(len(group_b))]
        if adj[u, v] == 0:
            adj[u, v] = 1
            adj[v, u] = 1
            added += 1
        attempts += 1


def _add_random_internal_edges(
    adj: np.ndarray,
    group: np.ndarray,
    n_edges: int,
    rng: np.random.Generator,
) -> None:
    """Add n_edges random undirected edges within a group of vertices."""
    if n_edges <= 0 or len(group) < 2:
        return
    max_possible = len(group) * (len(group) - 1) // 2
    n_edges = min(n_edges, max_possible)

    added = 0
    attempts = 0
    max_attempts = n_edges * 10
    while added < n_edges and attempts < max_attempts:
        i = rng.integers(len(group))
        j = rng.integers(len(group))
        if i == j:
            attempts += 1
            continue
        u, v = group[i], group[j]
        if adj[u, v] == 0:
            adj[u, v] = 1
            adj[v, u] = 1
            added += 1
        attempts += 1


# ---------------------------------------------------------------------------
# Core stitching
# ---------------------------------------------------------------------------

def stitch_graph(
    template: TreeTemplate,
    generated_adjs: List[np.ndarray],
    rng: np.random.Generator,
    edge_predictor=None,
) -> np.ndarray:
    """Assemble a full graph from a tree template and generated leaf subgraphs.

    Parameters
    ----------
    template : TreeTemplate
        Separator tree from a training graph, providing the tree structure,
        vertex assignments, and the original adjacency (used for separator
        edge count statistics).
    generated_adjs : List[np.ndarray]
        Pool of generated leaf adjacency matrices to draw from.
    rng : np.random.Generator
        Random number generator for leaf matching and edge placement.
    edge_predictor : Optional[LearnedEdgePredictor]
        If provided, uses learned predictions for separator-boundary edges
        instead of random placement. Separator-internal edges are copied
        from the ground truth template.

    Returns
    -------
    np.ndarray
        Assembled adjacency matrix of shape (N, N).
    """
    N = template.n_nodes
    adj = np.zeros((N, N), dtype=np.uint8)

    # Step 1: match generated leaves to leaf slots by size
    leaf_idxs = template.leaf_indices()
    needed_sizes = [len(template.vertices(li)) for li in leaf_idxs]
    matched = match_leaves_by_size(needed_sizes, generated_adjs, rng)

    # Step 2: place leaf-internal edges
    for leaf_idx, gen_adj in zip(leaf_idxs, matched):
        orig_ids = template.vertices(leaf_idx)
        n_leaf = len(orig_ids)
        n_gen = gen_adj.shape[0]

        # If sizes don't match exactly, use the smaller dimension
        n_use = min(n_leaf, n_gen)
        for i in range(n_use):
            for j in range(i + 1, n_use):
                if gen_adj[i, j]:
                    adj[orig_ids[i], orig_ids[j]] = 1
                    adj[orig_ids[j], orig_ids[i]] = 1

    # Step 3: add separator edges
    for int_idx in template.internal_indices():
        sep_verts = template.vertices(int_idx)
        if len(sep_verts) == 0:
            continue

        left_child = template.left_child_id[int_idx]
        right_child = template.right_child_id[int_idx]

        left_leaf_verts = template.all_leaf_vertices_under(left_child)
        right_leaf_verts = template.all_leaf_vertices_under(right_child)

        orig = template.adjacency

        if edge_predictor is not None:
            # Use GT separator-internal edges
            for i, si in enumerate(sep_verts):
                for j, sj in enumerate(sep_verts):
                    if i < j and orig[si, sj]:
                        adj[si, sj] = 1
                        adj[sj, si] = 1

            # Use learned predictor for bipartite edges
            # Identify boundary nodes from template (GT boundary identities)
            bl = left_leaf_verts[
                orig[np.ix_(left_leaf_verts, sep_verts)].sum(axis=1) > 0
            ]
            br = right_leaf_verts[
                orig[np.ix_(right_leaf_verts, sep_verts)].sum(axis=1) > 0
            ]

            edges = edge_predictor.predict_edges(
                sep_verts, bl, br, adj, orig, rng=rng
            )
            for u, v in edges:
                adj[u, v] = 1
                adj[v, u] = 1
        else:
            # Random baseline: match edge counts from template
            n_sep_left = int(orig[np.ix_(sep_verts, left_leaf_verts)].sum())
            n_sep_right = int(orig[np.ix_(sep_verts, right_leaf_verts)].sum())
            n_sep_internal = int(orig[np.ix_(sep_verts, sep_verts)].sum()) // 2

            _add_random_bipartite_edges(adj, sep_verts, left_leaf_verts, n_sep_left, rng)
            _add_random_bipartite_edges(adj, sep_verts, right_leaf_verts, n_sep_right, rng)
            _add_random_internal_edges(adj, sep_verts, n_sep_internal, rng)

    return adj


def stitch_many(
    templates: List[TreeTemplate],
    generated_adjs: List[np.ndarray],
    n_graphs: int,
    seed: int = 42,
    edge_predictor=None,
) -> List[np.ndarray]:
    """Stitch multiple full graphs from templates and generated leaves.

    Cycles through templates if n_graphs > len(templates).
    """
    rng = np.random.default_rng(seed)
    results = []
    for i in range(n_graphs):
        tmpl = templates[i % len(templates)]
        adj = stitch_graph(tmpl, generated_adjs, rng, edge_predictor=edge_predictor)
        results.append(adj)
    return results
