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
    condensed_to_matrix_index_batch,
    get_computational_graph,
    mask_query_graph_from_comp_graph,
    matrix_to_condensed_index_batch,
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
        """Sparse training step: noise, sample query edges, predict, loss."""
        if data.edge_index.numel() == 0 and data.x.size(0) == 0:
            logger.warning("Empty batch. Skipping.")
            return None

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
        total_nodes = data.ptr[-1].item()  # single sync, reused below
        comp_ei, comp_ea, query_mask = get_computational_graph(
            triu_query_edge_index=query_ei,
            noisy_edge_index=sparse_noisy["edge_index_t"],
            noisy_edge_attr=sparse_noisy["edge_attr_t"],
            num_edge_classes=self.Edim_output,
            total_nodes=total_nodes,
        )

        # 4. Compute extra features on the NOISY graph (not comp graph)
        noisy_sparse = utils.SparsePlaceHolder(
            node=sparse_noisy["node_t"],
            edge_index=sparse_noisy["edge_index_t"],
            edge_attr=sparse_noisy["edge_attr_t"],
            y=sparse_noisy["y_t"],
            ptr=data.ptr,
            batch=data.batch,
        )
        dense_noisy, node_mask = noisy_sparse.to_dense()

        noisy_data_for_extra = {
            "X_t": dense_noisy.X,
            "E_t": dense_noisy.E,
            "y_t": dense_noisy.y if dense_noisy.y is not None else data.y,
            "node_mask": node_mask,
            "t": sparse_noisy["t"],
        }
        extra_data = self.compute_extra_data(noisy_data_for_extra)

        # 5. Convert computational graph to dense for transformer forward pass
        sparse_comp = utils.SparsePlaceHolder(
            node=sparse_noisy["node_t"],
            edge_index=comp_ei,
            edge_attr=comp_ea,
            y=sparse_noisy["y_t"],
            ptr=data.ptr,
            batch=data.batch,
        )
        dense_comp, _ = sparse_comp.to_dense()

        noisy_data = {
            "X_t": dense_comp.X,
            "E_t": dense_comp.E,
            "y_t": dense_comp.y if dense_comp.y is not None else data.y,
            "node_mask": node_mask,
            "t": sparse_noisy["t"],
        }
        pred = self.forward(noisy_data, extra_data, node_mask)

        # 6. Extract edge predictions at query positions
        pred_E_query = self._extract_edge_predictions(
            pred.E, query_ei, data.batch, data.ptr, node_mask,
        )

        # 7. Get ground-truth at query positions
        true_E_query = self._get_query_ground_truth(
            query_ei, data.edge_index, E_onehot, data.batch,
            total_nodes=total_nodes,
        )

        # 8. Compute loss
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
        """Apply forward diffusion noise in sparse format."""
        bs = len(num_nodes_per_graph)
        device = X.device

        # Sample timestep — always from [1, T] (never t=0)
        t_int = torch.randint(1, self.T + 1, (bs, 1), device=device).float()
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
            probE = torch.bmm(dir_ea.unsqueeze(1), Qtb_E_per_edge).squeeze(1)
            edge_t = probE.multinomial(1).squeeze(-1)
            edge_attr_t = F.one_hot(edge_t, num_classes=self.Edim_output).float()

            # Remove edges that noised to "no-edge" (class 0)
            keep_mask = edge_t != 0
            dir_ei_t = dir_ei[:, keep_mask]
            dir_ea_t = edge_attr_t[keep_mask]
        else:
            dir_ei_t = dir_ei
            dir_ea_t = torch.zeros(0, self.Edim_output, device=device)

        # Sample emerging edges (no-edge -> some edge type)
        emerge_prob = Qtb.E[:, 0, 1:].sum(-1)  # (bs,)

        if dir_ei.numel() > 0:
            edge_batch_counts = torch.zeros(bs, device=device, dtype=torch.long)
            eb = torch.bucketize(dir_ei[0], ptr[1:], right=True)
            edge_batch_counts.scatter_add_(0, eb, torch.ones_like(eb))
        else:
            edge_batch_counts = torch.zeros(bs, device=device, dtype=torch.long)

        max_possible = num_nodes_per_graph * (num_nodes_per_graph - 1) // 2
        num_free = (max_possible - edge_batch_counts).float().clamp(min=0)

        num_emerge = Binomial(total_count=num_free, probs=emerge_prob).sample().long()

        # Always call — vectorized version handles zero counts without syncing
        emerge_ei = sample_non_existing_edges_batched(
            num_to_sample=num_emerge,
            existing_edge_index=dir_ei,
            num_nodes_per_graph=num_nodes_per_graph,
            batch=batch,
            ptr=ptr,
        )
        if emerge_ei.numel() > 0:
            emerge_batch = torch.bucketize(emerge_ei[0], ptr[1:], right=True)
            emerge_type_probs = Qtb.E[emerge_batch, 0, 1:]
            emerge_type_probs = emerge_type_probs / emerge_type_probs.sum(-1, keepdim=True).clamp(min=1e-8)
            emerge_types = emerge_type_probs.multinomial(1).squeeze(-1) + 1
            emerge_ea = F.one_hot(emerge_types, num_classes=self.Edim_output).float()
        else:
            emerge_ei = torch.zeros(2, 0, device=device, dtype=torch.long)
            emerge_ea = torch.zeros(0, self.Edim_output, device=device)

        # Combine noisy existing + emerged, then make undirected
        all_dir_ei = torch.cat([dir_ei_t, emerge_ei], dim=1)
        all_dir_ea = torch.cat([dir_ea_t, emerge_ea], dim=0)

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
    # Sampling — sparse reverse diffusion with edge chunking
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
        """Sample graphs using the sparse reverse diffusion process.

        For each reverse step t -> s, all possible edges are split into
        1/edge_fraction chunks. Each chunk is processed by building a
        computational graph, running the dense transformer, and sampling
        edges at query positions from the posterior. Results are accumulated
        across chunks to produce the denoised graph at step s.
        """
        n_nodes, node_mask = self._build_node_mask(batch_size, num_nodes)
        bs = batch_size
        n_max = node_mask.size(1)
        num_nodes_per_graph = n_nodes

        # Build ptr and batch for sparse format
        ptr = torch.zeros(bs + 1, device=self.device, dtype=torch.long)
        ptr[1:] = torch.cumsum(num_nodes_per_graph, dim=0)
        total_nodes = ptr[-1].item()
        batch = torch.arange(bs, device=self.device).repeat_interleave(num_nodes_per_graph)

        # Sample z_T from limit distribution (dense), then convert to sparse
        z_T = diffusion_utils.sample_discrete_feature_noise(
            limit_dist=self.limit_dist, node_mask=node_mask,
        )
        # Convert dense node features to sparse (N_total, dx)
        node_t = z_T.X[node_mask]  # (total_nodes, dx)

        # Convert dense edge features to sparse edge_index + edge_attr
        edge_index_t, edge_attr_t = self._dense_E_to_sparse(
            z_T.E, node_mask, num_nodes_per_graph, ptr,
        )
        y_t = z_T.y

        assert number_chain_steps < self.T
        chain_X = torch.zeros(number_chain_steps, keep_chain, n_max)
        chain_E = torch.zeros(number_chain_steps, keep_chain, n_max, n_max)

        log_every = max(1, self.T // 10)

        # Reverse diffusion loop
        for s_int in reversed(range(0, self.T)):
            s_array = s_int * torch.ones((bs, 1), device=self.device)
            t_array = s_array + 1
            s_norm = s_array / self.T
            t_norm = t_array / self.T

            node_t, edge_index_t, edge_attr_t = self._sparse_reverse_step(
                node_t, edge_index_t, edge_attr_t, y_t,
                s_norm, t_norm, node_mask, num_nodes_per_graph,
                ptr, batch, total_nodes=total_nodes,
            )

            if s_int % log_every == 0:
                logger.info("Denoising step {}/{}", self.T - s_int, self.T)

            # Record chain frames
            if keep_chain > 0 and number_chain_steps > 0:
                write_index = (s_int * number_chain_steps) // self.T
                # Convert sparse to dense for chain recording
                dense_X, _ = torch.zeros(bs, n_max, self.Xdim_output, device=self.device), node_mask
                sparse_holder = utils.SparsePlaceHolder(
                    node=node_t, edge_index=edge_index_t, edge_attr=edge_attr_t,
                    y=y_t, ptr=ptr, batch=batch,
                )
                dense_snap, _ = sparse_holder.to_dense()
                discrete = utils.PlaceHolder(X=dense_snap.X, E=dense_snap.E, y=dense_snap.y).mask(node_mask, collapse=True)
                chain_X[write_index] = discrete.X[:keep_chain].cpu()
                chain_E[write_index] = discrete.E[:keep_chain].cpu()

        # Convert final sparse result to dense for output
        final_sparse = utils.SparsePlaceHolder(
            node=node_t, edge_index=edge_index_t, edge_attr=edge_attr_t,
            y=y_t, ptr=ptr, batch=batch,
        )
        dense_final, _ = final_sparse.to_dense()
        sampled_s = utils.PlaceHolder(
            X=dense_final.X, E=dense_final.E, y=dense_final.y,
        ).mask(node_mask, collapse=True)
        X, E, y = sampled_s.X, sampled_s.E, sampled_s.y

        if keep_chain > 0:
            chain_X[0] = X[:keep_chain].cpu()
            chain_E[0] = E[:keep_chain].cpu()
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

    def _sparse_reverse_step(
        self,
        node_t: torch.Tensor,
        edge_index_t: torch.Tensor,
        edge_attr_t: torch.Tensor,
        y_t: torch.Tensor,
        s_norm: torch.Tensor,
        t_norm: torch.Tensor,
        node_mask: torch.Tensor,
        num_nodes_per_graph: torch.Tensor,
        ptr: torch.Tensor,
        batch: torch.Tensor,
        total_nodes: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One sparse reverse diffusion step t -> s with edge chunking.

        Splits all possible edges into ceil(1/edge_fraction) chunks. For each
        chunk, builds a computational graph, runs the transformer, computes
        the posterior at query positions, and samples. Accumulates sampled
        edges across chunks.
        """
        bs = len(num_nodes_per_graph)
        device = node_t.device

        # Noise schedule
        beta_t = self.noise_schedule(t_normalized=t_norm)
        alpha_s_bar = self.noise_schedule.get_alpha_bar(t_normalized=s_norm)
        alpha_t_bar = self.noise_schedule.get_alpha_bar(t_normalized=t_norm)

        Qtb = self.transition_model.get_Qt_bar(alpha_t_bar, device)
        Qsb = self.transition_model.get_Qt_bar(alpha_s_bar, device)
        Qt = self.transition_model.get_Qt(beta_t, device)

        # Precompute node posterior (same for all chunks)
        # Convert sparse node_t to dense for posterior computation
        node_t_dense, _ = torch.zeros(
            bs, node_mask.size(1), node_t.size(-1), device=device
        ), node_mask
        # Scatter sparse nodes into dense
        node_t_dense = torch.zeros(bs, node_mask.size(1), node_t.size(-1), device=device)
        node_t_dense[node_mask] = node_t

        p_s_and_t_given_0_X = diffusion_utils.compute_batched_over0_posterior_distribution(
            X_t=node_t_dense, Qt=Qt.X, Qsb=Qsb.X, Qtb=Qtb.X,
        )

        # Prepare edge chunks: enumerate all possible edges, shuffle, split
        max_edges = num_nodes_per_graph * (num_nodes_per_graph - 1) // 2
        num_edges_per_chunk = torch.ceil(self.edge_fraction * max_edges.float()).long()
        len_loop = math.ceil(1.0 / self.edge_fraction)

        # Sample all possible edge indices (shuffled)
        all_query_ei, all_query_batch = sample_query_edges(
            num_nodes_per_graph, edge_proportion=1.0, device=device,
        )

        # Split into chunks by using a per-graph offset approach
        # For simplicity, we partition the combined edge list into len_loop chunks
        total_query = all_query_ei.size(1)
        chunk_size = math.ceil(total_query / len_loop)

        # Accumulators for sampled edges
        new_edge_index_parts = []
        new_edge_attr_parts = []

        # The current noisy edges used to build comp graph each chunk
        current_ei_t = edge_index_t
        current_ea_t = edge_attr_t

        sampled_node = None

        for chunk_idx in range(len_loop):
            start = chunk_idx * chunk_size
            end = min(start + chunk_size, total_query)
            if start >= total_query:
                break

            chunk_query_ei = all_query_ei[:, start:end]

            # Build computational graph for this chunk
            comp_ei, comp_ea, query_mask = get_computational_graph(
                triu_query_edge_index=chunk_query_ei,
                noisy_edge_index=current_ei_t,
                noisy_edge_attr=current_ea_t,
                num_edge_classes=self.Edim_output,
                total_nodes=total_nodes,
            )

            # Convert noisy graph to dense for extra features
            noisy_sparse = utils.SparsePlaceHolder(
                node=node_t, edge_index=current_ei_t, edge_attr=current_ea_t,
                y=y_t, ptr=ptr, batch=batch,
            )
            dense_noisy, _ = noisy_sparse.to_dense()

            noisy_data_for_extra = {
                "X_t": dense_noisy.X,
                "E_t": dense_noisy.E,
                "y_t": dense_noisy.y if dense_noisy.y is not None else y_t,
                "node_mask": node_mask,
                "t": t_norm,
            }
            extra_data = self.compute_extra_data(noisy_data_for_extra)

            # Convert comp graph to dense for transformer
            sparse_comp = utils.SparsePlaceHolder(
                node=node_t, edge_index=comp_ei, edge_attr=comp_ea,
                y=y_t, ptr=ptr, batch=batch,
            )
            dense_comp, _ = sparse_comp.to_dense()

            noisy_data = {
                "X_t": dense_comp.X,
                "E_t": dense_comp.E,
                "y_t": dense_comp.y if dense_comp.y is not None else y_t,
                "node_mask": node_mask,
                "t": t_norm,
            }

            # Run transformer
            pred = self.forward(noisy_data, extra_data, node_mask)
            pred_X = F.softmax(pred.X, dim=-1)
            pred_E = F.softmax(pred.E, dim=-1)

            # Sample nodes (only once, from first chunk)
            if sampled_node is None:
                weighted_X = pred_X.unsqueeze(-1) * p_s_and_t_given_0_X
                prob_X = weighted_X.sum(dim=-2)
                prob_X[prob_X.sum(dim=-1) == 0] = 1e-5
                prob_X = prob_X / prob_X.sum(dim=-1, keepdim=True)
                prob_X[~node_mask] = 1.0 / prob_X.size(-1)
                sampled_node_idx = prob_X.reshape(-1, prob_X.size(-1)).multinomial(1).reshape(bs, -1)
                sampled_node = F.one_hot(sampled_node_idx, num_classes=self.Xdim_output).float()
                sampled_node = sampled_node[node_mask]  # back to sparse

            # Extract predictions at query positions and compute edge posterior
            pred_E_query = self._extract_edge_predictions(
                pred_E, chunk_query_ei, batch, ptr, node_mask,
            )

            # Get current edge type at query positions from comp graph
            comp_E_query = self._extract_edge_predictions(
                dense_comp.E, chunk_query_ei, batch, ptr, node_mask,
            )

            # Compute per-edge posterior and sample
            sampled_edge_types = self._sample_edges_from_posterior(
                pred_E_query, comp_E_query, chunk_query_ei,
                Qt.E, Qsb.E, Qtb.E, batch, ptr,
            )

            # Keep only non-zero-edge (non "no-edge") sampled edges
            nonzero_mask = sampled_edge_types != 0
            if nonzero_mask.any():
                kept_ei = chunk_query_ei[:, nonzero_mask]
                kept_attr = F.one_hot(
                    sampled_edge_types[nonzero_mask], num_classes=self.Edim_output
                ).float()
                new_edge_index_parts.append(kept_ei)
                new_edge_attr_parts.append(kept_attr)

            # Autoregressive: update current edges for next chunk
            if self.autoregressive and chunk_idx < len_loop - 1:
                if new_edge_index_parts:
                    accum_ei = torch.cat(new_edge_index_parts, dim=1)
                    accum_ea = torch.cat(new_edge_attr_parts, dim=0)
                    # Make undirected
                    rev_ei = torch.stack([accum_ei[1], accum_ei[0]], dim=0)
                    current_ei_t = torch.cat([accum_ei, rev_ei], dim=1)
                    current_ea_t = torch.cat([accum_ea, accum_ea], dim=0)
                else:
                    current_ei_t = torch.zeros(2, 0, device=device, dtype=torch.long)
                    current_ea_t = torch.zeros(0, self.Edim_output, device=device)

        # Assemble final edges: make undirected
        if new_edge_index_parts:
            final_ei = torch.cat(new_edge_index_parts, dim=1)
            final_ea = torch.cat(new_edge_attr_parts, dim=0)
            rev_ei = torch.stack([final_ei[1], final_ei[0]], dim=0)
            edge_index_s = torch.cat([final_ei, rev_ei], dim=1)
            edge_attr_s = torch.cat([final_ea, final_ea], dim=0)
        else:
            edge_index_s = torch.zeros(2, 0, device=device, dtype=torch.long)
            edge_attr_s = torch.zeros(0, self.Edim_output, device=device)

        return sampled_node, edge_index_s, edge_attr_s

    def _sample_edges_from_posterior(
        self,
        pred_E_query: torch.Tensor,
        comp_E_query: torch.Tensor,
        query_ei: torch.Tensor,
        Qt_E: torch.Tensor,
        Qsb_E: torch.Tensor,
        Qtb_E: torch.Tensor,
        batch: torch.Tensor,
        ptr: torch.Tensor,
    ) -> torch.Tensor:
        """Sample edge types from the posterior p(e_s | e_t) at query positions.

        Args:
            pred_E_query: (Q, de) predicted x_0 probabilities at query positions.
            comp_E_query: (Q, de) current z_t one-hot at query positions.
            query_ei: (2, Q) upper-triangular query edge indices.
            Qt_E, Qsb_E, Qtb_E: (bs, de, de) transition matrices.
            batch, ptr: graph assignment tensors.

        Returns:
            (Q,) sampled edge class indices.
        """
        Q = query_ei.size(1)
        if Q == 0:
            return torch.zeros(0, device=query_ei.device, dtype=torch.long)

        # Get graph index for each query edge
        edge_batch = torch.bucketize(query_ei[0], ptr[1:], right=True)
        de = Qt_E.size(-1)

        # Compute posterior p(e_s | e_t, e_0) for each possible e_0
        # For each query edge q in graph g:
        #   left = comp_E_query[q] @ Qt_E[g]^T  → (de,) unnormalized p(e_s) given e_t
        #   right = Qsb_E[g]                    → (de, de) p(e_s | e_0)
        #   numerator[e_0, e_s] = left[e_s] * Qsb_E[g, e_0, e_s]
        #   denominator[e_0] = Qtb_E[g, e_0, :] @ comp_E_query[q]

        Qt_E_T = Qt_E.transpose(-1, -2)  # (bs, de, de)
        left = torch.bmm(
            comp_E_query.unsqueeze(1),  # (Q, 1, de)
            Qt_E_T[edge_batch],         # (Q, de, de)
        ).squeeze(1)  # (Q, de)

        left = left.unsqueeze(1)        # (Q, 1, de)
        right = Qsb_E[edge_batch]       # (Q, de, de)
        numerator = left * right         # (Q, de, de) — [q, e_0, e_s]

        # denominator = Qtb_E[g, e_0, :] @ e_t
        denom = torch.bmm(
            Qtb_E[edge_batch],           # (Q, de, de)
            comp_E_query.unsqueeze(-1),  # (Q, de, 1)
        ).squeeze(-1)                    # (Q, de) — [q, e_0]
        denom[denom == 0] = 1e-6
        denom = denom.unsqueeze(-1)      # (Q, de, 1)

        # p(e_s | e_t, e_0) for each e_0
        p_s_given_t_and_0 = numerator / denom  # (Q, de, de) — [q, e_0, e_s]

        # Weight by predicted p(e_0 | z_t) and marginalize
        # pred_E_query: (Q, de) — predicted probs over e_0
        weighted = pred_E_query.unsqueeze(-1) * p_s_given_t_and_0  # (Q, de, de)
        prob_E = weighted.sum(dim=1)  # (Q, de) — marginalized over e_0

        # Normalize
        prob_E[prob_E.sum(dim=-1) == 0] = 1e-5
        prob_E = prob_E / prob_E.sum(dim=-1, keepdim=True)
        prob_E = prob_E.clamp(min=1e-8)

        # Sample
        sampled = prob_E.multinomial(1).squeeze(-1)  # (Q,)
        return sampled

    def _dense_E_to_sparse(
        self,
        E: torch.Tensor,
        node_mask: torch.Tensor,
        num_nodes_per_graph: torch.Tensor,
        ptr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert dense edge tensor to sparse (edge_index, edge_attr).

        Extracts non-zero-edge positions from the dense representation and
        returns them in undirected COO format with global node indices.

        Args:
            E: Dense edge tensor (bs, n_max, n_max, de), one-hot.
            node_mask: (bs, n_max) boolean mask.
            num_nodes_per_graph: (bs,) node counts.
            ptr: (bs+1,) cumulative node counts.

        Returns:
            (edge_index, edge_attr) in undirected format with global indices.
        """
        device = E.device
        bs, n_max, _, de = E.shape

        all_ei = []
        all_ea = []

        for g in range(bs):
            n = num_nodes_per_graph[g].item()
            E_g = E[g, :n, :n, :]  # (n, n, de)
            # Get upper triangular non-zero-edge positions
            edge_classes = E_g.argmax(dim=-1)  # (n, n)
            triu_mask = torch.triu(torch.ones(n, n, device=device, dtype=torch.bool), diagonal=1)
            nonzero = (edge_classes != 0) & triu_mask
            if nonzero.any():
                rows, cols = nonzero.nonzero(as_tuple=True)
                ei = torch.stack([rows + ptr[g], cols + ptr[g]], dim=0)
                ea = E_g[rows, cols]  # (num_edges, de)
                # Make undirected
                rev_ei = torch.stack([ei[1], ei[0]], dim=0)
                all_ei.append(torch.cat([ei, rev_ei], dim=1))
                all_ea.append(torch.cat([ea, ea], dim=0))

        if all_ei:
            return torch.cat(all_ei, dim=1), torch.cat(all_ea, dim=0)
        return (
            torch.zeros(2, 0, device=device, dtype=torch.long),
            torch.zeros(0, de, device=device),
        )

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

        Edge loss is scaled by 1/edge_fraction to compensate for only
        computing loss on a fraction of edges (unbiased estimator).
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

        # Scale edge loss by 1/edge_fraction to get unbiased estimator
        edge_weight = self.train_loss.lambda_train[0] / self.edge_fraction
        loss = loss_X + edge_weight * loss_E + self.train_loss.lambda_train[1] * loss_y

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

        Returns (Q, de) predictions averaged over (i,j) and (j,i).
        """
        if query_edge_index.numel() == 0:
            return torch.zeros(0, pred_E.size(-1), device=pred_E.device)

        graph_idx = torch.bucketize(query_edge_index[0], ptr[1:], right=True)
        local_i = query_edge_index[0] - ptr[graph_idx]
        local_j = query_edge_index[1] - ptr[graph_idx]

        pred_ij = pred_E[graph_idx, local_i, local_j]
        pred_ji = pred_E[graph_idx, local_j, local_i]
        return (pred_ij + pred_ji) / 2.0

    def _get_query_ground_truth(
        self,
        query_edge_index: torch.Tensor,
        clean_edge_index: torch.Tensor,
        clean_edge_attr: torch.Tensor,
        batch: torch.Tensor,
        total_nodes: int | None = None,
    ) -> torch.Tensor:
        """Get ground-truth edge types at query positions."""
        if query_edge_index.numel() == 0:
            return torch.zeros(0, self.Edim_output, device=clean_edge_index.device)

        device = query_edge_index.device
        Q = query_edge_index.size(1)

        if total_nodes is not None:
            max_node = total_nodes
        else:
            max_node = max(
                query_edge_index.max().item() + 1 if query_edge_index.numel() > 0 else 0,
                clean_edge_index.max().item() + 1 if clean_edge_index.numel() > 0 else 0,
            )
        query_hash = query_edge_index[0] * max_node + query_edge_index[1]

        if clean_edge_index.numel() > 0:
            clean_dir, clean_dir_attr = undirected_to_directed(clean_edge_index, clean_edge_attr)
            clean_hash = clean_dir[0] * max_node + clean_dir[1]

            sort_idx = torch.argsort(clean_hash)
            clean_hash_sorted = clean_hash[sort_idx]
            positions = torch.searchsorted(clean_hash_sorted, query_hash)
            positions = positions.clamp(max=len(clean_hash_sorted) - 1)
            found = clean_hash_sorted[positions] == query_hash

            result = torch.zeros(Q, self.Edim_output, device=device)
            result[~found, 0] = 1.0
            if found.any():
                result[found] = clean_dir_attr[sort_idx[positions[found]]]
        else:
            result = torch.zeros(Q, self.Edim_output, device=device)
            result[:, 0] = 1.0

        return result
