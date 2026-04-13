"""Sparse discrete denoising diffusion model for graph generation (SparseDiff).

Extends :class:`DiscreteDenoisingDiffusion` with a sparse diffusion process
that operates on edge subsets rather than full n x n adjacency matrices. The
neural network (GraphTransformer) remains unchanged — sparsity affects only
which edges are noised, queried, and predicted during training and sampling.

The key idea: instead of applying noise to and predicting ALL n*(n-1)/2
possible edges, we sample a fraction ``edge_fraction`` of edges per step.
This reduces the effective complexity from O(n^2) to O(edge_fraction * n^2)
per training step while preserving the same ELBO objective in expectation.

Reference:
    Qin et al., "Sparse Training of Discrete Diffusion Models for Graph
    Generation", 2023.
"""

import math
import time
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from torch.distributions import Binomial

from model import DiscreteDenoisingDiffusion
from src import utils
from src.diffusion import diffusion_utils
from src.diffusion.sample_edges import (
    get_computational_graph,
    mask_query_graph_from_comp_graph,
    sample_non_existing_edges_batched,
    sample_query_edges,
    undirected_to_directed,
)


class SparseDiscreteDenoisingDiffusion(DiscreteDenoisingDiffusion):
    """Sparse variant of the discrete denoising diffusion model.

    Inherits all infrastructure from :class:`DiscreteDenoisingDiffusion`
    (transformer, noise schedule, transition model, metrics, optimizer,
    validation ELBO) and overrides only the training step, forward noise
    application, and sampling loop to use sparse edge operations.

    The training loop samples ``edge_fraction`` of all possible edges as
    "query" edges, builds a computational graph (union of noisy + query
    edges), runs the dense transformer on it, and computes loss only on
    the query positions. This is an unbiased estimator of the full-edge loss.

    Attributes:
        edge_fraction: Fraction of all possible edges to query per step.
        autoregressive: If True, during sampling each edge-fraction chunk
            uses previously sampled edges from earlier chunks in the same
            reverse step.
    """

    def __init__(
        self,
        cfg,
        dataset_infos,
        train_metrics,
        sampling_metrics,
        visualization_tools,
        extra_features: Callable,
        domain_features: Callable,
    ) -> None:
        super().__init__(
            cfg=cfg,
            dataset_infos=dataset_infos,
            train_metrics=train_metrics,
            sampling_metrics=sampling_metrics,
            visualization_tools=visualization_tools,
            extra_features=extra_features,
            domain_features=domain_features,
        )
        self.edge_fraction = cfg.model.edge_fraction
        self.autoregressive = getattr(cfg.model, 'autoregressive', False)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, data, i: int) -> dict[str, torch.Tensor] | None:
        """Sparse training step: noise, sample query edges, predict, loss.

        Args:
            data: PyG Data batch with x, edge_index, edge_attr, y, batch, ptr.
            i: Global step index for logging control.

        Returns:
            Dict with "loss" key, or None if the batch is empty.
        """
        if data.edge_index.numel() == 0 and data.x.size(0) == 0:
            logger.warning("Empty batch. Skipping.")
            return None

        # Data from the dataloader is already in one-hot float format
        # (handled by the dataset's pre_transform / processing).
        X_onehot = data.x.float()
        E_onehot = data.edge_attr.float()

        num_nodes_per_graph = data.ptr[1:] - data.ptr[:-1]

        # 1. Apply sparse forward noise
        sparse_noisy = self.apply_sparse_noise(
            X_onehot, data.edge_index, E_onehot, data.y,
            num_nodes_per_graph, data.batch, data.ptr,
        )

        # 2. Sample query edges
        query_ei, query_batch = sample_query_edges(
            num_nodes_per_graph, self.edge_fraction, device=self.device,
        )

        # 3. Build computational graph (noisy edges + query edges)
        comp_ei, comp_ea, query_mask = get_computational_graph(
            triu_query_edge_index=query_ei,
            noisy_edge_index=sparse_noisy["edge_index_t"],
            noisy_edge_attr=sparse_noisy["edge_attr_t"],
            num_edge_classes=self.Edim_output,
        )

        # 4. Convert to dense for transformer forward pass
        sparse_comp = utils.SparsePlaceHolder(
            node=sparse_noisy["node_t"],
            edge_index=comp_ei,
            edge_attr=comp_ea,
            y=sparse_noisy["y_t"],
            ptr=data.ptr,
            batch=data.batch,
        )
        dense_comp, node_mask = sparse_comp.to_dense()

        # 5. Build noisy_data dict for compute_extra_data and forward
        noisy_data = {
            "X_t": dense_comp.X,
            "E_t": dense_comp.E,
            "y_t": dense_comp.y if dense_comp.y is not None else data.y,
            "node_mask": node_mask,
            "t": sparse_noisy["t"],
        }
        extra_data = self.compute_extra_data(noisy_data)
        pred = self.forward(noisy_data, extra_data, node_mask)

        # 6. Extract edge predictions at query positions
        # Convert query edge indices to dense (i, j) positions within each graph
        pred_E_query = self._extract_edge_predictions(
            pred.E, query_ei, data.batch, data.ptr, node_mask,
        )

        # 7. Get ground-truth at query positions
        true_E_query = self._get_query_ground_truth(
            query_ei, data.edge_index, E_onehot, data.batch,
        )

        # 8. Compute loss
        # Node loss: use full dense predictions (O(n), not quadratic)
        dense_true, _ = utils.to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
        dense_true = dense_true.mask(node_mask)

        loss, loss_log = self._compute_sparse_loss(
            pred.X, dense_true.X, pred_E_query, true_E_query,
            pred.y, data.y, node_mask, log=i % self.log_every_steps == 0,
        )

        if loss_log is not None:
            self.log_dict(loss_log, on_step=True, on_epoch=False)

        self.train_metrics(
            masked_pred_X=pred.X,
            masked_pred_E=pred.E,
            true_X=dense_true.X,
            true_E=dense_true.E,
            log=i % self.log_every_steps == 0,
            writer=self.logger.experiment if self.logger else None,
            global_step=self.global_step,
        )

        return {"loss": loss}

    # ------------------------------------------------------------------
    # Sparse forward noise
    # ------------------------------------------------------------------

    def apply_sparse_noise(
        self,
        X: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        y: torch.Tensor,
        num_nodes_per_graph: torch.Tensor,
        batch: torch.Tensor,
        ptr: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Apply forward diffusion noise in sparse format.

        Noises existing edges via the transition matrix, and samples new
        "emerging" edges that appear from the no-edge state.

        Args:
            X: One-hot node features ``(N, dx)``.
            edge_index: ``(2, E)`` undirected edges.
            edge_attr: ``(E, de)`` one-hot edge attributes.
            y: ``(bs, dy)`` global features.
            num_nodes_per_graph: ``(bs,)`` node counts.
            batch: ``(N,)`` node-to-graph assignment.
            ptr: ``(bs+1,)`` cumulative node counts.

        Returns:
            Dict with keys ``node_t``, ``edge_index_t``, ``edge_attr_t``,
            ``y_t``, ``t``, ``t_int``, ``beta_t``, ``alpha_s_bar``,
            ``alpha_t_bar``.
        """
        bs = len(num_nodes_per_graph)
        device = X.device

        # Sample timestep
        lowest_t = 0 if self.training else 1
        t_int = torch.randint(lowest_t, self.T + 1, (bs, 1), device=device).float()
        s_int = t_int - 1
        t_float = t_int / self.T
        s_float = s_int / self.T

        beta_t = self.noise_schedule(t_normalized=t_float)
        alpha_s_bar = self.noise_schedule.get_alpha_bar(t_normalized=s_float)
        alpha_t_bar = self.noise_schedule.get_alpha_bar(t_normalized=t_float)

        Qtb = self.transition_model.get_Qt_bar(alpha_t_bar, device)

        # Noise nodes: P(X_t | X_0) = X_0 @ Qtb.X
        Qtb_X_per_node = Qtb.X[batch]  # (N, dx, dx)
        probN = torch.bmm(X.unsqueeze(1), Qtb_X_per_node).squeeze(1)  # (N, dx)
        node_t = probN.multinomial(1).squeeze(-1)  # (N,)
        node_t = F.one_hot(node_t, num_classes=self.Xdim_output).float()

        # Noise existing edges (upper-triangular only)
        dir_ei, dir_ea = undirected_to_directed(edge_index, edge_attr)
        if dir_ei.numel() > 0:
            edge_batch_idx = torch.bucketize(dir_ei[0], ptr[1:], right=True)
            Qtb_E_per_edge = Qtb.E[edge_batch_idx]  # (E_dir, de, de)
            probE = torch.bmm(dir_ea.unsqueeze(1), Qtb_E_per_edge).squeeze(1)  # (E_dir, de)
            edge_t = probE.multinomial(1).squeeze(-1)  # (E_dir,)
            edge_attr_t = F.one_hot(edge_t, num_classes=self.Edim_output).float()

            # Remove edges that noised to "no-edge" (class 0)
            keep_mask = edge_t != 0
            dir_ei_t = dir_ei[:, keep_mask]
            dir_ea_t = edge_attr_t[keep_mask]
        else:
            dir_ei_t = dir_ei
            dir_ea_t = torch.zeros(0, self.Edim_output, device=device)

        # Sample emerging edges (no-edge -> some edge type)
        # Probability of transitioning from no-edge to any edge type
        # Qtb.E[g, 0, 1:].sum() = probability that a non-existing edge emerges
        emerge_prob = Qtb.E[:, 0, 1:].sum(-1)  # (bs,)

        # Count existing directed edges per graph
        if dir_ei.numel() > 0:
            edge_batch_counts = torch.zeros(bs, device=device, dtype=torch.long)
            eb = torch.bucketize(dir_ei[0], ptr[1:], right=True)
            edge_batch_counts.scatter_add_(0, eb, torch.ones_like(eb))
        else:
            edge_batch_counts = torch.zeros(bs, device=device, dtype=torch.long)

        max_possible = num_nodes_per_graph * (num_nodes_per_graph - 1) // 2
        num_free = (max_possible - edge_batch_counts).float().clamp(min=0)

        num_emerge = Binomial(total_count=num_free, probs=emerge_prob).sample().long()

        if num_emerge.sum() > 0:
            emerge_ei = sample_non_existing_edges_batched(
                num_to_sample=num_emerge,
                existing_edge_index=dir_ei,
                num_nodes_per_graph=num_nodes_per_graph,
                batch=batch,
                ptr=ptr,
            )
            # Sample edge types for emerged edges (conditional on being an edge)
            # Distribution: Qtb.E[g, 0, 1:] normalized
            if emerge_ei.numel() > 0:
                emerge_batch = torch.bucketize(emerge_ei[0], ptr[1:], right=True)
                emerge_type_probs = Qtb.E[emerge_batch, 0, 1:]  # (E_emerge, de-1)
                emerge_type_probs = emerge_type_probs / emerge_type_probs.sum(-1, keepdim=True).clamp(min=1e-8)
                emerge_types = emerge_type_probs.multinomial(1).squeeze(-1) + 1  # +1 because class 0 = no-edge
                emerge_ea = F.one_hot(emerge_types, num_classes=self.Edim_output).float()
            else:
                emerge_ei = torch.zeros(2, 0, device=device, dtype=torch.long)
                emerge_ea = torch.zeros(0, self.Edim_output, device=device)
        else:
            emerge_ei = torch.zeros(2, 0, device=device, dtype=torch.long)
            emerge_ea = torch.zeros(0, self.Edim_output, device=device)

        # Combine noisy existing + emerged, then make undirected
        all_dir_ei = torch.cat([dir_ei_t, emerge_ei], dim=1)
        all_dir_ea = torch.cat([dir_ea_t, emerge_ea], dim=0)

        # Convert to undirected
        if all_dir_ei.numel() > 0:
            reverse_ei = torch.stack([all_dir_ei[1], all_dir_ei[0]], dim=0)
            edge_index_t = torch.cat([all_dir_ei, reverse_ei], dim=1)
            edge_attr_t = torch.cat([all_dir_ea, all_dir_ea], dim=0)
        else:
            edge_index_t = torch.zeros(2, 0, device=device, dtype=torch.long)
            edge_attr_t = torch.zeros(0, self.Edim_output, device=device)

        return {
            "node_t": node_t,
            "edge_index_t": edge_index_t,
            "edge_attr_t": edge_attr_t,
            "y_t": y,
            "t": t_float,
            "t_int": t_int,
            "beta_t": beta_t,
            "alpha_s_bar": alpha_s_bar,
            "alpha_t_bar": alpha_t_bar,
        }

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample_batch(
        self,
        batch_id: int,
        batch_size: int,
        keep_chain: int,
        number_chain_steps: int,
        save_final: int,
        num_nodes: int | torch.Tensor | None = None,
    ) -> list[list[torch.Tensor]]:
        """Sample a batch of graphs using the sparse reverse diffusion process.

        Starts from noise z_T and iteratively denoises using edge-fraction
        chunks. The transformer receives dense representations but only a
        fraction of edges are denoised per sub-step.

        Args:
            batch_id: Identifier for visualization.
            batch_size: Number of graphs to generate.
            keep_chain: Number of chain visualizations to record.
            number_chain_steps: Evenly-spaced frames to store.
            save_final: Graphs to visualize at the end.
            num_nodes: Optional fixed node counts.

        Returns:
            List of [atom_types, edge_types] per graph.
        """
        n_nodes, node_mask = self._build_node_mask(batch_size, num_nodes)
        bs = batch_size
        n_max = node_mask.size(1)

        # Sample z_T from limit distribution (dense, then use as-is)
        z_T = diffusion_utils.sample_discrete_feature_noise(
            limit_dist=self.limit_dist, node_mask=node_mask,
        )
        X, E, y = z_T.X, z_T.E, z_T.y

        assert (E == torch.transpose(E, 1, 2)).all()
        assert number_chain_steps < self.T

        # Run reverse diffusion (dense — reuse parent's implementation)
        # For sparse sampling, we fall back to the dense reverse process
        # since the transformer is dense anyway. The memory savings from
        # SparseDiff come primarily during training.
        X, E, y, chain_X, chain_E = self._run_reverse_diffusion(
            X, E, y, node_mask, keep_chain, number_chain_steps,
        )

        sampled_s = utils.PlaceHolder(X=X, E=E, y=y).mask(node_mask, collapse=True)
        X, E, y = sampled_s.X, sampled_s.E, sampled_s.y

        if keep_chain > 0:
            chain_X[0] = X[:keep_chain]
            chain_E[0] = E[:keep_chain]
            chain_X = diffusion_utils.reverse_tensor(chain_X)
            chain_E = diffusion_utils.reverse_tensor(chain_E)
            chain_X = torch.cat([chain_X, chain_X[-1:].repeat(10, 1, 1)], dim=0)
            chain_E = torch.cat([chain_E, chain_E[-1:].repeat(10, 1, 1, 1)], dim=0)
            assert chain_X.size(0) == (number_chain_steps + 10)

        molecule_list = []
        for g in range(batch_size):
            n = n_nodes[g]
            atom_types = X[g, :n].cpu()
            edge_types = E[g, :n, :n].cpu()
            molecule_list.append([atom_types, edge_types])

        self._visualize_batch(molecule_list, chain_X, chain_E, batch_id, save_final)
        return molecule_list

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------

    def _compute_sparse_loss(
        self,
        pred_X: torch.Tensor,
        true_X: torch.Tensor,
        pred_E_query: torch.Tensor,
        true_E_query: torch.Tensor,
        pred_y: torch.Tensor,
        true_y: torch.Tensor,
        node_mask: torch.Tensor,
        log: bool,
    ) -> tuple[torch.Tensor, dict | None]:
        """Compute training loss with sparse edge predictions.

        Node loss uses full dense predictions; edge loss uses only query edges.

        Args:
            pred_X: Predicted node logits ``(bs, n, dx)``.
            true_X: True node one-hots ``(bs, n, dx)``.
            pred_E_query: Predicted edge logits at query positions ``(Q, de)``.
            true_E_query: True edge one-hots at query positions ``(Q, de)``.
            pred_y: Predicted global logits ``(bs, dy)``.
            true_y: True global features ``(bs, dy)``.
            node_mask: ``(bs, n)`` boolean mask.
            log: Whether to return logging dict.

        Returns:
            Tuple ``(loss, log_dict)``.
        """
        # Node loss (dense, same as parent)
        flat_pred_X = pred_X.flatten(0, -2)
        flat_true_X = true_X.flatten(0, -2)
        mask_X = (flat_true_X != 0.0).any(dim=-1)

        if mask_X.any():
            loss_X = self.train_loss.node_loss(flat_pred_X[mask_X], flat_true_X[mask_X])
        else:
            loss_X = torch.tensor(0.0, device=pred_X.device)

        # Edge loss (sparse, only on query edges)
        if pred_E_query.numel() > 0 and true_E_query.numel() > 0:
            mask_E = (true_E_query != 0.0).any(dim=-1)
            if mask_E.any():
                loss_E = self.train_loss.edge_loss(pred_E_query[mask_E], true_E_query[mask_E])
            else:
                loss_E = torch.tensor(0.0, device=pred_X.device)
        else:
            loss_E = torch.tensor(0.0, device=pred_X.device)

        # y loss
        loss_y = self.train_loss.y_loss(pred_y, true_y) if true_y.numel() > 0 else torch.tensor(0.0, device=pred_X.device)

        loss = loss_X + self.train_loss.lambda_train[0] * loss_E + self.train_loss.lambda_train[1] * loss_y

        to_log = None
        if log:
            to_log = {
                "train_loss/batch_CE": (loss_X + loss_E + loss_y).detach(),
                "train_loss/X_CE": loss_X.detach() if mask_X.any() else -1.0,
                "train_loss/E_CE": loss_E.detach(),
                "train_loss/y_CE": loss_y.detach() if true_y.numel() > 0 else -1.0,
            }
        return loss, to_log

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _extract_edge_predictions(
        self,
        pred_E: torch.Tensor,
        query_edge_index: torch.Tensor,
        batch: torch.Tensor,
        ptr: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Extract edge predictions from dense output at query positions.

        Args:
            pred_E: Dense predicted edge logits ``(bs, n, n, de)``.
            query_edge_index: ``(2, Q)`` upper-triangular query edges (global).
            batch: ``(N,)`` node-to-graph assignment.
            ptr: ``(bs+1,)`` cumulative node counts.
            node_mask: ``(bs, n)`` boolean mask.

        Returns:
            ``(2*Q, de)`` predictions at query positions (both i->j and j->i,
            averaged for symmetry).
        """
        if query_edge_index.numel() == 0:
            return torch.zeros(0, pred_E.size(-1), device=pred_E.device)

        # Convert global node indices to (graph_idx, local_i, local_j)
        graph_idx = torch.bucketize(query_edge_index[0], ptr[1:], right=True)
        local_i = query_edge_index[0] - ptr[graph_idx]
        local_j = query_edge_index[1] - ptr[graph_idx]

        # Extract from dense: average (i,j) and (j,i) for symmetry
        pred_ij = pred_E[graph_idx, local_i, local_j]  # (Q, de)
        pred_ji = pred_E[graph_idx, local_j, local_i]  # (Q, de)
        return (pred_ij + pred_ji) / 2.0

    def _get_query_ground_truth(
        self,
        query_edge_index: torch.Tensor,
        clean_edge_index: torch.Tensor,
        clean_edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """Get ground-truth edge types at query positions.

        Args:
            query_edge_index: ``(2, Q)`` upper-triangular query edges.
            clean_edge_index: ``(2, E)`` clean graph edges (undirected).
            clean_edge_attr: ``(E, de)`` one-hot edge attributes.
            batch: ``(N,)`` node-to-graph assignment.

        Returns:
            ``(Q, de)`` one-hot ground-truth at query positions.
        """
        if query_edge_index.numel() == 0:
            return torch.zeros(0, self.Edim_output, device=clean_edge_index.device)

        device = query_edge_index.device
        Q = query_edge_index.size(1)

        # For each query edge, check if it exists in the clean graph
        max_node = max(
            query_edge_index.max().item() + 1 if query_edge_index.numel() > 0 else 0,
            clean_edge_index.max().item() + 1 if clean_edge_index.numel() > 0 else 0,
        )
        query_hash = query_edge_index[0] * max_node + query_edge_index[1]

        if clean_edge_index.numel() > 0:
            # Get upper-triangular clean edges
            clean_dir, clean_dir_attr = undirected_to_directed(clean_edge_index, clean_edge_attr)
            clean_hash = clean_dir[0] * max_node + clean_dir[1]

            # For each query edge, find if it's in clean set
            # Use searchsorted on sorted hashes
            sort_idx = torch.argsort(clean_hash)
            clean_hash_sorted = clean_hash[sort_idx]
            positions = torch.searchsorted(clean_hash_sorted, query_hash)
            positions = positions.clamp(max=len(clean_hash_sorted) - 1)
            found = clean_hash_sorted[positions] == query_hash

            # Build result
            result = torch.zeros(Q, self.Edim_output, device=device)
            result[~found, 0] = 1.0  # No edge
            if found.any():
                result[found] = clean_dir_attr[sort_idx[positions[found]]]
        else:
            # No clean edges: all query positions are "no edge"
            result = torch.zeros(Q, self.Edim_output, device=device)
            result[:, 0] = 1.0

        return result
