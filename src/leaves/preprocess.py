#!/usr/bin/env python3

# Load libmetis BEFORE any other imports (torch/pymetis may load a conflicting
# bundled copy of METIS; RTLD_LOCAL keeps symbol tables separate).
import ctypes
import platform
import sys
from pathlib import Path


def _find_libmetis():
    """Auto-detect the libmetis shared library path."""
    env_prefix = Path(sys.prefix)
    if platform.system() == "Darwin":
        candidates = [
            env_prefix / "lib" / "libmetis.dylib",
            Path("/opt/homebrew/lib/libmetis.dylib"),
            Path("/usr/local/lib/libmetis.dylib"),
        ]
    else:
        candidates = [
            env_prefix / "lib" / "libmetis.so",
            Path("/usr/lib/x86_64-linux-gnu/libmetis.so"),
            Path("/usr/local/lib/libmetis.so"),
        ]

    for p in candidates:
        if p.exists():
            return str(p)

    raise FileNotFoundError(
        f"libmetis not found. Searched: {[str(c) for c in candidates]}. "
        "Install via: pixi add metis  (or brew install metis on macOS)"
    )


_lib = ctypes.CDLL(_find_libmetis(), mode=ctypes.RTLD_LOCAL)

import json
from collections import deque
from typing import Dict, List, Optional
import torch
import scipy.sparse as sp
import numpy as np

def vertex_separator_csr(W):
    """
    Compute a vertex separator from a scipy CSR matrix.
    Returns (separator, part1, part2) as lists of node indices.
    """
    n = W.shape[0]
    c_int = ctypes.c_int32

    # CSR matrix already has the right structure — just cast to int32
    xadj_a = W.indptr.astype(np.int32).ctypes.data_as(ctypes.POINTER(c_int))
    adjncy_a = W.indices.astype(np.int32).ctypes.data_as(ctypes.POINTER(c_int))
    options = (c_int * 40)()
    _lib.METIS_SetDefaultOptions(options)
    nvtxs = c_int(n)
    sepsize = c_int(0)
    part = (c_int * n)()

    ret = _lib.METIS_ComputeVertexSeparator(
        ctypes.byref(nvtxs),
        xadj_a,
        adjncy_a,
        None,  # vwgt: NULL = unit weights
        options,
        ctypes.byref(sepsize),
        part,
    )
    if ret != 1:
        raise RuntimeError(f"METIS_ComputeVertexSeparator failed with code {ret}")

    sep, part1, part2 = [], [], []
    for i in range(n):
        [part1, part2, sep][part[i]].append(i)

    return sep, part1, part2


class SeparatorTreeNode:
    """
    A node in the separator tree representing a subset of vertices.
    """

    def __init__(self, vertices, depth=0):
        self.vertices = vertices  # List of vertex indices in this partition
        self.left = None  # Left child (SeparatorTreeNode)
        self.right = None  # Right child (SeparatorTreeNode)
        self.separator = None  # Separator vertices between left and right children
        self.depth = depth

    def is_leaf(self):
        return self.left is None and self.right is None

    def __repr__(self):
        return f"SeparatorTreeNode(vertices={len(self.vertices)}, separator={len(self.separator) if self.separator else 0})"


def recursive_bisection(W, min_partition_size=128, record_stats=True):
    """
    Recursively bisect a graph using vertex separators.

    Args:
        W: scipy CSR matrix representing the graph adjacency matrix
        min_partition_size: Stop splitting when a partition has <= this many vertices

    Returns:
        SeparatorTreeNode: Root of the separator tree
    """
    if record_stats:
        stats = {
            "size_leaves": [],
            "size_separators": [],
        }
    else:
        stats = {}

    n = W.shape[0]
    initial_vertices = list(range(n))
    root = SeparatorTreeNode(initial_vertices, depth=0)

    # Queue of (node, subgraph_vertices) to process
    queue = [(root, initial_vertices)]

    while queue:
        # Greedily choose the largest partition
        queue.sort(key=lambda x: len(x[1]), reverse=True)
        current_node, subgraph_vertices = queue.pop(0)

        # Stop if partition is too small
        if len(subgraph_vertices) <= min_partition_size:
            if record_stats:
                stats["size_leaves"].append(len(subgraph_vertices))
            continue

        # Extract subgraph for these vertices
        subgraph_vertices = sorted(subgraph_vertices)
        subgraph = W[subgraph_vertices, :][:, subgraph_vertices]

        # If the subgraph has no edges, split into two equal parts
        if subgraph.nnz == 0:
            sep = []
            part1 = subgraph_vertices[: len(subgraph_vertices) // 2]
            part2 = subgraph_vertices[len(subgraph_vertices) // 2 :]
            current_node.separator = sep
            current_node.left = SeparatorTreeNode(part1, depth=current_node.depth + 1)
            current_node.right = SeparatorTreeNode(part2, depth=current_node.depth + 1)
            queue.append((current_node.left, part1))
            queue.append((current_node.right, part2))
            if record_stats:
                stats["size_leaves"].append(len(subgraph_vertices))
            continue

        try:
            # Compute vertex separator
            sep_local, part1_local, part2_local = vertex_separator_csr(subgraph)

            # Map back to original vertex indices
            sep = [subgraph_vertices[i] for i in sep_local]
            part1 = [subgraph_vertices[i] for i in part1_local]
            part2 = [subgraph_vertices[i] for i in part2_local]

            # ensure that len(part1) >= len(part2)
            if len(part1) < len(part2):
                part1, part2 = part2, part1

            if len(part2) == 0:
                if len(sep) == 0:
                    raise Exception("Separator is empty and (at least) one partition is empty")
                else:
                    part2 = sep
                    sep = []

            # TODO: stop if separator is too large. Might be better to accept larger variability in leaf sizes than large/complex separators

            # Create children
            current_node.separator = sep
            current_node.left = SeparatorTreeNode(part1, depth=current_node.depth + 1)
            current_node.right = SeparatorTreeNode(part2, depth=current_node.depth + 1)

            # Add children to queue
            queue.append((current_node.left, part1))
            queue.append((current_node.right, part2))

            # records stats if record_stats is True
            if record_stats:
                stats["size_separators"].append(len(sep))

        except (RuntimeError, Exception) as e:
            # If METIS fails, just leave this as a leaf node
            print("METIS failed:")
            print(e)
            continue

    return root, stats


def _graph_to_csr(graph):
    if isinstance(graph, tuple):
        edge_index, num_nodes = graph
        src, dst = edge_index[0].astype(np.int64), edge_index[1].astype(np.int64)
        W = sp.csr_matrix((np.ones(len(src), np.float32), (src, dst)), shape=(int(num_nodes),) * 2)
    else:
        adj = graph.detach().cpu().numpy() if hasattr(graph, "detach") else np.asarray(graph)
        W = sp.csr_matrix((adj > 0).astype(np.float32))
    W = W.maximum(W.T)
    W.setdiag(0)
    W.eliminate_zeros()
    return W


def _single_stored_graph_to_edge_tuple(data) -> tuple:
    """Unpack one graph from PyG InMemoryDataset storage when slices is None (e.g. Planetoid)."""
    if isinstance(data, dict):
        ei = data["edge_index"]
        if "x" in data and data["x"] is not None:
            num_nodes = int(data["x"].shape[0])
        elif "num_nodes" in data:
            num_nodes = int(data["num_nodes"])
        else:
            ei_np = ei.detach().cpu().numpy() if hasattr(ei, "detach") else np.asarray(ei)
            num_nodes = int(ei_np.max()) + 1 if ei_np.size else 0
    else:
        ei = data.edge_index
        if getattr(data, "num_nodes", None) is not None:
            num_nodes = int(data.num_nodes)
        elif getattr(data, "x", None) is not None:
            num_nodes = int(data.x.shape[0])
        else:
            ei_np = ei.detach().cpu().numpy() if hasattr(ei, "detach") else np.asarray(ei)
            num_nodes = int(ei_np.max()) + 1 if ei_np.size else 0
    if hasattr(ei, "detach"):
        ei = ei.detach().cpu().numpy()
    else:
        ei = np.asarray(ei)
    return ei.astype(np.int64, copy=False), num_nodes


def _iter_graphs_from_processed_file(processed_file: Path):
    obj = torch.load(str(processed_file), map_location="cpu", weights_only=False)

    if isinstance(obj, list):
        for graph in obj[0]:
            yield graph
        return

    data, slices = obj[0], obj[1]
    if slices is None:
        yield _single_stored_graph_to_edge_tuple(data)
        return

    num_graphs = int(slices["edge_index"].shape[0] - 1)
    for i in range(num_graphs):
        e0 = int(slices["edge_index"][i])
        e1 = int(slices["edge_index"][i + 1])
        n0 = int(slices["x"][i])
        n1 = int(slices["x"][i + 1])
        edge_index = data["edge_index"][:, e0:e1].cpu().numpy()
        num_nodes = n1 - n0
        yield edge_index, num_nodes


def _flatten_separator_tree(root: SeparatorTreeNode) -> Dict[str, np.ndarray]:
    bfs_nodes: List[SeparatorTreeNode] = []
    parent_ids: List[int] = []
    left_ids: List[int] = []
    right_ids: List[int] = []
    node_vertices_ptr = [0]
    node_vertices_flat: List[int] = []
    depths: List[int] = []

    queue = deque([(root, -1)])
    id_map: Dict[int, int] = {}
    while queue:
        node, parent_id = queue.popleft()
        node_id = len(bfs_nodes)
        id_map[id(node)] = node_id
        bfs_nodes.append(node)
        parent_ids.append(parent_id)
        left_ids.append(-1)
        right_ids.append(-1)
        depths.append(node.depth)

        if node.is_leaf():
            verts = sorted(node.vertices)
        else:
            verts = sorted(node.separator if node.separator is not None else [])
        node_vertices_flat.extend(verts)
        node_vertices_ptr.append(len(node_vertices_flat))

        if node.left is not None:
            queue.append((node.left, node_id))
        if node.right is not None:
            queue.append((node.right, node_id))

    for node in bfs_nodes:
        node_id = id_map[id(node)]
        if node.left is not None:
            left_ids[node_id] = id_map[id(node.left)]
        if node.right is not None:
            right_ids[node_id] = id_map[id(node.right)]

    # Ensure every graph vertex appears exactly once across all stored node lists.
    all_vertices = np.asarray(node_vertices_flat, dtype=np.int32)
    n = len(root.vertices)
    if all_vertices.shape[0] != n:
        raise ValueError(f"Expected {n} stored vertices across tree nodes, found {all_vertices.shape[0]}")
    if np.unique(all_vertices).shape[0] != n:
        raise ValueError("Stored tree node vertex lists are not unique")

    return {
        "node_id": np.arange(len(bfs_nodes), dtype=np.int32),
        "parent_id": np.asarray(parent_ids, dtype=np.int32),
        "left_child_id": np.asarray(left_ids, dtype=np.int32),
        "right_child_id": np.asarray(right_ids, dtype=np.int32),
        "node_vertices_ptr": np.asarray(node_vertices_ptr, dtype=np.int64),
        "node_vertices_flat": np.asarray(node_vertices_flat, dtype=np.int32),
        "depths": np.asarray(depths, dtype=np.int32),
    }


def _save_graph_tree_file(output_dir: Path, graph_idx: int, adjacency: np.ndarray, tree: Dict[str, np.ndarray]) -> Path:
    graph_file = output_dir / f"graph_{graph_idx:06d}.npz"
    np.savez(
        graph_file,
        adjacency=adjacency.astype(np.uint8),
        node_id=tree["node_id"],
        parent_id=tree["parent_id"],
        left_child_id=tree["left_child_id"],
        right_child_id=tree["right_child_id"],
        node_vertices_ptr=tree["node_vertices_ptr"],
        node_vertices_flat=tree["node_vertices_flat"],
        depths=tree["depths"],
    )
    return graph_file


def build_separator_tree_dataset(
    processed_path,
    output_dir,
    min_partition_size: int = 128,
    max_graphs: Optional[int] = None,
) -> Dict[str, object]:
    """
    Run recursive bisection on all graphs and store:
      - full adjacency matrix per graph
      - BFS tree table (node_id, parent_id, left_child_id, right_child_id)
      - flattened node vertex lists (node_vertices_ptr, node_vertices_flat)
    """
    processed_path = Path(processed_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_graph_ids: List[int] = []
    index_node_ids: List[int] = []

    total_nodes = 0
    total_graphs = 0
    total_vertices = 0
    total_edges = 0

    for graph_idx, graph in enumerate(_iter_graphs_from_processed_file(processed_path)):
        if max_graphs is not None and graph_idx >= max_graphs:
            break

        W = _graph_to_csr(graph)
        total_vertices += int(W.shape[0])
        total_edges += int(W.nnz // 2)

        root, _ = recursive_bisection(W, min_partition_size=min_partition_size, record_stats=False)
        tree_arrays = _flatten_separator_tree(root)
        num_tree_nodes = int(tree_arrays["node_id"].shape[0])
        total_nodes += num_tree_nodes

        _save_graph_tree_file(
            output_dir=output_dir,
            graph_idx=graph_idx,
            adjacency=W.toarray(),
            tree=tree_arrays,
        )

        index_graph_ids.extend([graph_idx] * num_tree_nodes)
        index_node_ids.extend(list(range(num_tree_nodes)))
        total_graphs += 1

    np.savez(
        output_dir / "node_index.npz",
        graph_id=np.asarray(index_graph_ids, dtype=np.int32),
        node_id=np.asarray(index_node_ids, dtype=np.int32),
    )

    meta = {
        "version": 1,
        "processed_path": str(processed_path),
        "min_partition_size": int(min_partition_size),
        "num_graphs": int(total_graphs),
        "num_tree_nodes": int(total_nodes),
        "num_training_instances": int(len(index_node_ids)),
        "total_graph_vertices": int(total_vertices),
        "total_graph_edges_undirected": int(total_edges),
    }
    with (output_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


def _collect_leaves(root: SeparatorTreeNode) -> List[SeparatorTreeNode]:
    """BFS to collect all leaf nodes from a separator tree."""
    leaves: List[SeparatorTreeNode] = []
    queue = deque([root])
    while queue:
        node = queue.popleft()
        if node.is_leaf():
            leaves.append(node)
        else:
            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)
    return leaves


def _save_pyg_format(
    output_dir: Path,
    all_edge_indices: List[np.ndarray],
    all_num_nodes: List[int],
) -> tuple:
    """Save leaf subgraphs in PyG (data, slices) format. Returns (edge_slices, node_slices)."""
    if all_edge_indices:
        edge_index_cat = torch.from_numpy(np.concatenate(all_edge_indices, axis=1))
    else:
        edge_index_cat = torch.zeros((2, 0), dtype=torch.long)

    edge_slices = np.cumsum([0] + [ei.shape[1] for ei in all_edge_indices]).tolist()
    node_slices = np.cumsum([0] + all_num_nodes).tolist()

    data = {"edge_index": edge_index_cat, "x": torch.ones(node_slices[-1], 1)}
    slices = {
        "edge_index": torch.tensor(edge_slices, dtype=torch.long),
        "x": torch.tensor(node_slices, dtype=torch.long),
    }
    torch.save((data, slices), output_dir / "data.pt")
    return edge_slices, node_slices


def build_leaf_subgraph_dataset(
    processed_path,
    output_dir,
    min_partition_size: int = 128,
    max_graphs: Optional[int] = None,
) -> Dict[str, object]:
    """
    Perform recursive bisection on every graph in a PyG dataset and save each
    leaf partition as its own small induced subgraph.
    """
    processed_path = Path(processed_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_edge_indices: List[np.ndarray] = []
    all_num_nodes: List[int] = []
    source_graph_ids: List[int] = []
    source_leaf_ids: List[int] = []
    vertex_map_flat: List[int] = []
    vertex_map_ptr: List[int] = [0]

    for graph_idx, graph in enumerate(_iter_graphs_from_processed_file(processed_path)):
        if max_graphs is not None and graph_idx >= max_graphs:
            break

        W = _graph_to_csr(graph)
        root, _ = recursive_bisection(W, min_partition_size=min_partition_size, record_stats=False)
        leaves = _collect_leaves(root)

        for leaf_idx, leaf in enumerate(leaves):
            vertices = sorted(leaf.vertices)
            if len(vertices) == 0:
                continue

            subgraph = W[vertices, :][:, vertices]
            rows, cols = subgraph.nonzero()
            edge_index = np.stack([rows, cols], axis=0).astype(np.int64)

            all_edge_indices.append(edge_index)
            all_num_nodes.append(len(vertices))
            source_graph_ids.append(graph_idx)
            source_leaf_ids.append(leaf_idx)
            vertex_map_flat.extend(vertices)
            vertex_map_ptr.append(len(vertex_map_flat))

        print(f"Graph {graph_idx}: {W.shape[0]} nodes -> {len(leaves)} leaf subgraphs")

    edge_slices, node_slices = _save_pyg_format(output_dir, all_edge_indices, all_num_nodes)

    np.savez(
        output_dir / "source_mapping.npz",
        source_graph_id=np.array(source_graph_ids, dtype=np.int32),
        source_leaf_id=np.array(source_leaf_ids, dtype=np.int32),
        vertex_map_flat=np.array(vertex_map_flat, dtype=np.int32),
        vertex_map_ptr=np.array(vertex_map_ptr, dtype=np.int64),
    )

    meta = {
        "version": 1,
        "source_processed_path": str(processed_path),
        "min_partition_size": int(min_partition_size),
        "num_leaf_graphs": len(all_num_nodes),
        "total_nodes": int(node_slices[-1]),
        "total_edges_undirected": int(edge_slices[-1] // 2),
    }
    with (output_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Done – {meta['num_leaf_graphs']} leaf subgraphs saved to {output_dir}")
    return meta


if __name__ == "__main__":
    # build_separator_tree_dataset(
    #     processed_path="data/SNAP/ego-facebook/processed/data.pt",
    #     output_dir="data/SNAP/ego-facebook/tree",
    #     min_partition_size=32,
    #     max_graphs=None,
    # )

    build_leaf_subgraph_dataset(
        processed_path="data/CORA/processed/data.pt",
        output_dir="data/CORA/leaves",
        min_partition_size=64,
        max_graphs=None,
    )
