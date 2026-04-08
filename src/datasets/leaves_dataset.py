"""Dataset and data module for CORA leaf subgraphs.

Loads leaf partitions produced by recursive METIS bisection (see
``src/leaves/preprocess.py``). Each leaf is a small induced subgraph of the
original CORA citation network, stored in PyG InMemoryDataset format with
uniform node features and binary edge attributes compatible with DiGress.
"""

import os
import pathlib

import torch
import torch_geometric.data
import torch_geometric.utils
from torch_geometric.data import InMemoryDataset

from src.datasets.abstract_dataset import AbstractDataModule, AbstractDatasetInfos


class LeavesDataset(InMemoryDataset):
    """Single split (train, val, or test) of the CORA leaves dataset.

    Loads pre-built leaf subgraphs from ``data.pt`` produced by
    ``build_leaf_subgraph_dataset``, splits them deterministically, and
    converts each into a PyG ``Data`` object with:

    - ``x``: all-ones node features ``(n, 1)``
    - ``edge_index``: COO edge list
    - ``edge_attr``: one-hot ``(|E|, 2)`` with index 1 set (edge present)
    - ``y``: empty graph label ``(1, 0)``
    - ``n_nodes``: node count ``(1,)``
    """

    def __init__(self, split, root, transform=None, pre_transform=None, pre_filter=None):
        self.split = split
        self._root_path = root
        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_dir(self):
        # data.pt lives directly in the root, not in a raw/ subdirectory
        return self._root_path

    @property
    def raw_file_names(self):
        return ['data.pt']

    @property
    def processed_file_names(self):
        return [self.split + '.pt']

    def download(self):
        # Data is already pre-built by src/leaves/preprocess.py
        pass

    def process(self):
        # Load the concatenated PyG data produced by preprocess.py
        raw_data, raw_slices = torch.load(os.path.join(self.raw_dir, 'data.pt'))

        edge_index_all = raw_data['edge_index']
        x_all = raw_data['x']
        edge_slices = raw_slices['edge_index']
        node_slices = raw_slices['x']

        num_graphs = len(edge_slices) - 1

        # Deterministic split: 80/10/10
        g_cpu = torch.Generator()
        g_cpu.manual_seed(0)
        indices = torch.randperm(num_graphs, generator=g_cpu)

        test_len = int(round(num_graphs * 0.2))
        train_len = int(round((num_graphs - test_len) * 0.8))

        split_map = {}
        for idx in indices[:train_len]:
            split_map[idx.item()] = 'train'
        for idx in indices[train_len:train_len + (num_graphs - train_len - test_len)]:
            split_map[idx.item()] = 'val'
        for idx in indices[num_graphs - test_len:]:
            split_map[idx.item()] = 'test'

        data_list = []
        for i in range(num_graphs):
            if split_map[i] != self.split:
                continue

            e0, e1 = int(edge_slices[i]), int(edge_slices[i + 1])
            n0, n1 = int(node_slices[i]), int(node_slices[i + 1])
            n = n1 - n0

            # Edges are already 0-based per graph from preprocess.py
            edge_index = edge_index_all[:, e0:e1].clone()

            x = torch.ones(n, 1, dtype=torch.float)
            y = torch.zeros([1, 0]).float()
            edge_attr = torch.zeros(edge_index.shape[1], 2, dtype=torch.float)
            edge_attr[:, 1] = 1
            n_nodes = n * torch.ones(1, dtype=torch.long)

            data = torch_geometric.data.Data(
                x=x, edge_index=edge_index, edge_attr=edge_attr,
                y=y, n_nodes=n_nodes
            )

            if self.pre_filter is not None and not self.pre_filter(data):
                continue
            if self.pre_transform is not None:
                data = self.pre_transform(data)

            data_list.append(data)

        torch.save(self.collate(data_list), self.processed_paths[0])


class LeavesDataModule(AbstractDataModule):
    """Lightning data module for the CORA leaves dataset."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.datadir = cfg.dataset.datadir
        base_path = pathlib.Path(os.path.realpath(__file__)).parents[2]
        root_path = os.path.join(base_path, self.datadir)

        datasets = {
            'train': LeavesDataset(split='train', root=root_path),
            'val': LeavesDataset(split='val', root=root_path),
            'test': LeavesDataset(split='test', root=root_path),
        }

        super().__init__(cfg, datasets)
        self.inner = self.train_dataset

    def __getitem__(self, item):
        return self.inner[item]


class LeavesDatasetInfos(AbstractDatasetInfos):
    """Dataset statistics for the CORA leaves graphs."""

    def __init__(self, datamodule, dataset_config):
        self.datamodule = datamodule
        self.name = 'leaves'
        self.n_nodes = self.datamodule.node_counts()
        self.node_types = torch.tensor([1])  # Single node type
        self.edge_types = self.datamodule.edge_counts()
        super().complete_infos(self.n_nodes, self.node_types)
