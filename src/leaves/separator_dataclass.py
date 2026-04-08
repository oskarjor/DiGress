import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class SeparatorTreeInstance:
    """Single tree-node instance datapoint."""

    graph_id: int
    node_id: int
    parent_id: int
    left_child_id: int
    right_child_id: int
    contained_node_ids: np.ndarray
    depth: int

    def is_leaf(self) -> bool:
        return self.left_child_id == -1 and self.right_child_id == -1

    def is_internal(self) -> bool:
        return self.left_child_id != -1 and self.right_child_id != -1


@dataclass(frozen=True)
class SeparatorTreeTriplet:
    """One training example centered at an internal separator node."""

    graph_id: int
    separator_node_id: int
    separator_vertices: np.ndarray
    left_child_id: int
    right_child_id: int
    left_leaf_vertices: np.ndarray
    right_leaf_vertices: np.ndarray
    depth: int


@dataclass
class SeparatorTreeGraph:
    """Graph-level datapoint with nested node instances."""

    graph_id: int
    adjacency: np.ndarray
    instances: List[SeparatorTreeInstance]
    depths: np.ndarray

    def num_nodes(self) -> int:
        return int(self.adjacency.shape[0])

    def num_instances(self) -> int:
        return len(self.instances)

    def get_instance(self, node_id: int) -> SeparatorTreeInstance:
        return self.instances_by_id[int(node_id)]

    @cached_property
    def instances_by_id(self) -> Dict[int, SeparatorTreeInstance]:
        return {instance.node_id: instance for instance in self.instances}

    def leaf_instances(self) -> List[SeparatorTreeInstance]:
        return [instance for instance in self.instances if instance.is_leaf()]

    def internal_instances(self) -> List[SeparatorTreeInstance]:
        return [instance for instance in self.instances if instance.is_internal()]

    def leaf_node_ids(self) -> List[int]:
        return [instance.node_id for instance in self.leaf_instances()]

    def internal_node_ids(self) -> List[int]:
        return [instance.node_id for instance in self.internal_instances()]

    def collect_leaf_vertices(self, node_id: int) -> np.ndarray:
        """Recursively collect all leaf vertices under subtree rooted at node_id."""
        return self._leaf_descendants[int(node_id)]

    @cached_property
    def _leaf_descendants(self) -> Dict[int, np.ndarray]:
        cache: Dict[int, np.ndarray] = {}
        self._build_leaf_descendants(int(self.instances[0].node_id), cache)
        return cache

    def _build_leaf_descendants(self, node_id: int, cache: Dict[int, np.ndarray]) -> np.ndarray:
        if node_id in cache:
            return cache[node_id]
        instance = self.instances_by_id[node_id]
        if instance.is_leaf():
            verts = np.asarray(instance.contained_node_ids, dtype=np.int64)
        else:
            parts: List[np.ndarray] = []
            if instance.left_child_id != -1:
                parts.append(self._build_leaf_descendants(instance.left_child_id, cache))
            if instance.right_child_id != -1:
                parts.append(self._build_leaf_descendants(instance.right_child_id, cache))
            verts = np.unique(np.concatenate(parts)) if parts else np.asarray([], dtype=np.int64)
        cache[node_id] = verts
        return verts

    @cached_property
    def separator_triplets(self) -> List[SeparatorTreeTriplet]:
        """Build one triplet per internal node."""
        triplets: List[SeparatorTreeTriplet] = []
        for instance in self.internal_instances():
            left_leaf_vertices = self.collect_leaf_vertices(instance.left_child_id)
            right_leaf_vertices = self.collect_leaf_vertices(instance.right_child_id)
            separator_vertices = np.unique(np.asarray(instance.contained_node_ids, dtype=np.int64))
            if separator_vertices.size == 0 or left_leaf_vertices.size == 0 or right_leaf_vertices.size == 0:
                continue
            triplets.append(
                SeparatorTreeTriplet(
                    graph_id=self.graph_id,
                    separator_node_id=instance.node_id,
                    separator_vertices=separator_vertices,
                    left_child_id=instance.left_child_id,
                    right_child_id=instance.right_child_id,
                    left_leaf_vertices=left_leaf_vertices,
                    right_leaf_vertices=right_leaf_vertices,
                    depth=instance.depth,
                )
            )
        return triplets


class SeparatorTreeGraphStore:
    """Random-access loader for per-graph tree files."""

    def __init__(self, tree_dir):
        self.tree_dir = Path(tree_dir)
        with (self.tree_dir / "meta.json").open("r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self._cache: Dict[int, Dict[str, np.ndarray]] = {}

    def _graph_file(self, graph_id: int) -> Path:
        return self.tree_dir / f"graph_{graph_id:06d}.npz"

    def load_graph(self, graph_id: int) -> Dict[str, np.ndarray]:
        if graph_id in self._cache:
            return self._cache[graph_id]
        data = np.load(self._graph_file(graph_id), allow_pickle=False)
        arrays = {k: data[k] for k in data.files}
        self._cache[graph_id] = arrays
        return arrays


# ---------------------------------------------------------------------------
# Flat dataset views
# ---------------------------------------------------------------------------

class _FlatDatasetBase:
    """Base for flat views over instances from all graphs."""

    def __init__(self, graph_dataset: "SeparatorTreeTrainingDataset"):
        self.graph_dataset = graph_dataset
        self._index: List[Tuple[int, int]] = self._build_index()

    def _build_index(self) -> List[Tuple[int, int]]:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int):
        raise NotImplementedError

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class SeparatorTreeFlatInstanceDataset(_FlatDatasetBase):
    """Flat view over all instances. dataset[i] -> SeparatorTreeInstance"""

    def __init__(self, graph_dataset: "SeparatorTreeTrainingDataset"):
        self.tree_dir = graph_dataset.tree_dir
        super().__init__(graph_dataset)

    def _build_index(self) -> List[Tuple[int, int]]:
        node_index_file = self.tree_dir / "node_index.npz"
        if node_index_file.exists():
            index = np.load(node_index_file, allow_pickle=False)
            graph_ids = index["graph_id"].astype(np.int32)
            node_ids = index["node_id"].astype(np.int32)
            return list(zip(graph_ids.tolist(), node_ids.tolist()))
        return [
            (int(graph.graph_id), int(inst.node_id))
            for graph in self.graph_dataset
            for inst in graph.instances
        ]

    def __getitem__(self, idx: int) -> SeparatorTreeInstance:
        graph_id, node_id = self._index[int(idx)]
        return self.graph_dataset[graph_id].get_instance(node_id)


class SeparatorTreeLeafDataset(_FlatDatasetBase):
    """Flat view over all leaf instances. dataset[i] -> SeparatorTreeInstance"""

    def _build_index(self) -> List[Tuple[int, int]]:
        return [
            (int(graph.graph_id), int(inst.node_id))
            for graph in self.graph_dataset
            for inst in graph.leaf_instances()
        ]

    def __getitem__(self, idx: int) -> SeparatorTreeInstance:
        graph_id, node_id = self._index[int(idx)]
        return self.graph_dataset[graph_id].get_instance(node_id)


class SeparatorTreeTripletDataset(_FlatDatasetBase):
    """Flat view over all internal-node triplets. dataset[i] -> SeparatorTreeTriplet"""

    def _build_index(self) -> List[Tuple[int, int]]:
        return [
            (int(graph.graph_id), int(inst.node_id))
            for graph in self.graph_dataset
            for inst in graph.internal_instances()
        ]

    def __getitem__(self, idx: int) -> SeparatorTreeTriplet:
        graph_id, node_id = self._index[int(idx)]
        graph = self.graph_dataset[graph_id]
        instance = graph.get_instance(node_id)
        separator_vertices = np.unique(np.asarray(instance.contained_node_ids, dtype=np.int64))
        left_leaf_vertices = graph.collect_leaf_vertices(instance.left_child_id)
        right_leaf_vertices = graph.collect_leaf_vertices(instance.right_child_id)
        return SeparatorTreeTriplet(
            graph_id=graph_id,
            separator_node_id=node_id,
            separator_vertices=separator_vertices,
            left_child_id=instance.left_child_id,
            right_child_id=instance.right_child_id,
            left_leaf_vertices=left_leaf_vertices,
            right_leaf_vertices=right_leaf_vertices,
            depth=instance.depth,
        )


class SeparatorTreeTrainingDataset:
    """Graph-level dataset. dataset[i] returns all tree-node instances for graph i."""

    def __init__(self, tree_dir):
        self.tree_dir = Path(tree_dir)
        self.store = SeparatorTreeGraphStore(tree_dir)
        self.num_graphs = int(self.store.meta["num_graphs"])
        self._graph_cache: Dict[int, SeparatorTreeGraph] = {}

    def __len__(self):
        return self.num_graphs

    def get_graph_adjacency(self, graph_id: int) -> np.ndarray:
        return self.store.load_graph(int(graph_id))["adjacency"].astype(np.uint8)

    def _node_instance(self, graph: Dict[str, np.ndarray], graph_id: int, node_id: int) -> SeparatorTreeInstance:
        node_id = int(node_id)
        start = int(graph["node_vertices_ptr"][node_id])
        end = int(graph["node_vertices_ptr"][node_id + 1])
        return SeparatorTreeInstance(
            graph_id=int(graph_id),
            node_id=node_id,
            parent_id=int(graph["parent_id"][node_id]),
            left_child_id=int(graph["left_child_id"][node_id]),
            right_child_id=int(graph["right_child_id"][node_id]),
            contained_node_ids=graph["node_vertices_flat"][start:end].astype(np.int32),
            depth=int(graph["depths"][node_id]),
        )

    def __getitem__(self, idx: int) -> SeparatorTreeGraph:
        graph_id = int(idx)
        if graph_id in self._graph_cache:
            return self._graph_cache[graph_id]
        graph = self.store.load_graph(graph_id)
        instances = [self._node_instance(graph, graph_id, nid) for nid in graph["node_id"].astype(np.int32)]
        out = SeparatorTreeGraph(
            graph_id=graph_id,
            adjacency=graph["adjacency"].astype(np.uint8),
            instances=instances,
            depths=graph["depths"].astype(np.int32),
        )
        self._graph_cache[graph_id] = out
        return out

    def __iter__(self):
        for i in range(self.num_graphs):
            yield self[i]

    def iter_graphs(self) -> Iterator[SeparatorTreeGraph]:
        return iter(self)

    @cached_property
    def flat_instances(self) -> SeparatorTreeFlatInstanceDataset:
        return SeparatorTreeFlatInstanceDataset(self)

    def iter_instances(self) -> Iterator[SeparatorTreeInstance]:
        return iter(self.flat_instances)

    @cached_property
    def leaf_instances(self) -> SeparatorTreeLeafDataset:
        return SeparatorTreeLeafDataset(self)

    def iter_leaf_instances(self) -> Iterator[SeparatorTreeInstance]:
        return iter(self.leaf_instances)

    @cached_property
    def triplets(self) -> SeparatorTreeTripletDataset:
        return SeparatorTreeTripletDataset(self)

    def iter_triplets(self) -> Iterator[SeparatorTreeTriplet]:
        return iter(self.triplets)
