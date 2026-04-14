"""Edge sampling utilities for sparse discrete graph diffusion (SparseDiff).

Provides condensed indexing for upper-triangular edge representations and
functions to sample query edges, non-existing edges, and build computational
graphs for the sparse diffusion training and sampling loops.

Condensed indexing maps the n*(n-1)/2 possible undirected edges of an n-node
graph to contiguous 1-D indices. This allows efficient uniform sampling over
all possible edges without materializing an n x n matrix.

Reference:
    Qin et al., "Sparse Training of Discrete Diffusion Models for Graph
    Generation", 2023.
"""

import torch
from torch import Tensor
import torch.nn.functional as F
from torch_geometric.utils import coalesce, to_undirected


# ---------------------------------------------------------------------------
# Condensed <-> matrix index conversions
# ---------------------------------------------------------------------------

def matrix_to_condensed_index(
    edge_index: Tensor,
    num_nodes: int,
) -> Tensor:
    """Convert upper-triangular (i, j) pairs to 1-D condensed indices.

    For a single graph with ``num_nodes`` nodes, maps each edge (i, j) with
    i < j to a unique index in [0, num_nodes*(num_nodes-1)/2).

    Args:
        edge_index: ``(2, E)`` tensor of directed edges. Each column must
            satisfy ``edge_index[0] < edge_index[1]`` (upper triangular).
        num_nodes: Number of nodes in the graph.

    Returns:
        ``(E,)`` tensor of condensed indices.
    """
    i, j = edge_index[0], edge_index[1]
    n = num_nodes
    return (i * n - i * (i + 1) // 2 + j - i - 1).long()


def condensed_to_matrix_index(
    condensed_index: Tensor,
    num_nodes: int,
) -> Tensor:
    """Convert 1-D condensed indices back to upper-triangular (i, j) pairs.

    Inverse of :func:`matrix_to_condensed_index`.

    Args:
        condensed_index: ``(E,)`` tensor of condensed indices.
        num_nodes: Number of nodes in the graph.

    Returns:
        ``(2, E)`` tensor where row 0 is i and row 1 is j, with i < j.
    """
    n = num_nodes
    b = 1.0 - 2.0 * n
    i = torch.floor((-b - torch.sqrt(b * b - 8.0 * condensed_index.float())) / 2.0).long()
    j = (condensed_index - (i * n - i * (i + 1) // 2) + i + 1).long()
    return torch.stack([i, j], dim=0)


def matrix_to_condensed_index_batch(
    edge_index: Tensor,
    num_nodes: Tensor,
    edge_batch: Tensor,
    ptr: Tensor,
) -> Tensor:
    """Batched conversion from (i, j) to condensed indices.

    Each edge's node indices are expected to be *global* (offset by ptr), so
    we subtract the per-graph offset before computing the per-graph condensed
    index, then add the per-graph cumulative edge count to get a globally
    unique condensed index.

    Args:
        edge_index: ``(2, E)`` global edge indices.
        num_nodes: ``(bs,)`` number of nodes per graph.
        edge_batch: ``(E,)`` graph assignment per edge.
        ptr: ``(bs+1,)`` cumulative node counts.

    Returns:
        ``(E,)`` globally unique condensed indices.
    """
    offset = ptr[edge_batch]
    i = edge_index[0] - offset
    j = edge_index[1] - offset
    n = num_nodes[edge_batch]
    local_condensed = (i * n - i * (i + 1) // 2 + j - i - 1).long()

    # Cumulative edge counts for global offset
    max_edges_per_graph = num_nodes * (num_nodes - 1) // 2
    cum_edges = torch.zeros(len(num_nodes) + 1, device=num_nodes.device, dtype=torch.long)
    cum_edges[1:] = torch.cumsum(max_edges_per_graph, dim=0)
    return local_condensed + cum_edges[edge_batch]


def condensed_to_matrix_index_batch(
    condensed_index: Tensor,
    num_nodes: Tensor,
    edge_batch: Tensor,
    ptr: Tensor,
) -> Tensor:
    """Batched conversion from condensed indices back to global (i, j) pairs.

    Inverse of :func:`matrix_to_condensed_index_batch`.

    Args:
        condensed_index: ``(E,)`` globally unique condensed indices.
        num_nodes: ``(bs,)`` number of nodes per graph.
        edge_batch: ``(E,)`` graph assignment per edge.
        ptr: ``(bs+1,)`` cumulative node counts.

    Returns:
        ``(2, E)`` global edge indices.
    """
    # Remove global offset to get per-graph condensed
    max_edges_per_graph = num_nodes * (num_nodes - 1) // 2
    cum_edges = torch.zeros(len(num_nodes) + 1, device=num_nodes.device, dtype=torch.long)
    cum_edges[1:] = torch.cumsum(max_edges_per_graph, dim=0)
    local_condensed = condensed_index - cum_edges[edge_batch]

    n = num_nodes[edge_batch].float()
    b = 1.0 - 2.0 * n
    i = torch.floor((-b - torch.sqrt(b * b - 8.0 * local_condensed.float())) / 2.0).long()
    j = (local_condensed - (i * n.long() - i * (i + 1) // 2) + i + 1).long()

    # Add global node offset
    offset = ptr[edge_batch]
    return torch.stack([i + offset, j + offset], dim=0)


# ---------------------------------------------------------------------------
# Edge sampling
# ---------------------------------------------------------------------------

def sample_query_edges(
    num_nodes_per_graph: Tensor,
    edge_proportion: float,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample a fraction of all possible edges uniformly for each graph.

    For each graph, computes the total possible undirected edges
    ``n*(n-1)/2`` and samples ``ceil(edge_proportion * total)`` of them
    without replacement.

    Fully vectorized — no Python for-loops or GPU/CPU syncs.

    Args:
        num_nodes_per_graph: ``(bs,)`` node counts.
        edge_proportion: Fraction in (0, 1] of edges to sample.
        device: Target device.

    Returns:
        Tuple ``(query_edge_index, query_edge_batch)`` where
        ``query_edge_index`` is ``(2, E_query)`` upper-triangular global
        edge indices and ``query_edge_batch`` is ``(E_query,)`` graph
        assignments.
    """
    if device is None:
        device = num_nodes_per_graph.device

    bs = len(num_nodes_per_graph)
    max_edges = num_nodes_per_graph * (num_nodes_per_graph - 1) // 2
    num_to_sample = torch.ceil(edge_proportion * max_edges.float()).long()
    num_to_sample = torch.clamp(num_to_sample, min=1)
    num_to_sample = torch.min(num_to_sample, max_edges)

    total_sampled = num_to_sample.sum()
    if total_sampled == 0:
        return (
            torch.zeros(2, 0, device=device, dtype=torch.long),
            torch.zeros(0, device=device, dtype=torch.long),
        )

    # Pad to max_edges_per_graph, generate random keys, argsort to get
    # without-replacement permutation, then select the first k per graph.
    max_e = max_edges.max()  # stays on GPU — no .item()
    # (bs, max_e) random keys; positions beyond max_edges[g] get +inf
    rand_keys = torch.rand(bs, max_e, device=device)
    # Mask out invalid positions (beyond actual edge count per graph)
    arange_e = torch.arange(max_e, device=device).unsqueeze(0)  # (1, max_e)
    valid_mask = arange_e < max_edges.unsqueeze(1)  # (bs, max_e)
    rand_keys[~valid_mask] = float('inf')

    # Argsort gives a permutation; first k entries per graph are the sample
    perm = rand_keys.argsort(dim=1)  # (bs, max_e)

    # Build flat selected condensed indices + batch assignment
    # Mask: position j in graph g is selected if j < num_to_sample[g]
    arange_sel = torch.arange(max_e, device=device).unsqueeze(0)
    sel_mask = arange_sel < num_to_sample.unsqueeze(1)  # (bs, max_e)
    selected_local_condensed = perm[sel_mask]  # flat condensed indices (local per graph)

    # Build batch vector
    query_batch = torch.arange(bs, device=device).unsqueeze(1).expand_as(perm)[sel_mask]

    # Node pointer
    ptr = torch.zeros(bs + 1, device=device, dtype=torch.long)
    ptr[1:] = torch.cumsum(num_nodes_per_graph, dim=0)

    # Add cumulative edge offset to convert local -> global condensed indices
    # (condensed_to_matrix_index_batch expects globally unique condensed indices)
    cum_edges = torch.zeros(bs + 1, device=device, dtype=torch.long)
    cum_edges[1:] = torch.cumsum(max_edges, dim=0)
    selected_condensed = selected_local_condensed + cum_edges[query_batch]

    # Convert condensed -> (i, j) using batched function
    query_ei = condensed_to_matrix_index_batch(
        selected_condensed, num_nodes_per_graph, query_batch, ptr,
    )

    return query_ei, query_batch


def sample_non_existing_edges_batched(
    num_to_sample: Tensor,
    existing_edge_index: Tensor,
    num_nodes_per_graph: Tensor,
    batch: Tensor,
    ptr: Tensor,
) -> Tensor:
    """Sample edges that do NOT exist in the current graph.

    For each graph, identifies the set of non-existing edges (complement of
    existing edges within the upper triangle) and samples ``num_to_sample[g]``
    of them uniformly without replacement.

    Vectorized — uses padded random keys with occupied positions masked out
    to avoid Python for-loops and GPU/CPU syncs.

    Args:
        num_to_sample: ``(bs,)`` number of non-existing edges to sample per
            graph.
        existing_edge_index: ``(2, E)`` upper-triangular existing edges
            (global indices).
        num_nodes_per_graph: ``(bs,)`` node counts.
        batch: ``(N,)`` node-to-graph assignment (unused, kept for API).
        ptr: ``(bs+1,)`` cumulative node counts.

    Returns:
        ``(2, E_sampled)`` upper-triangular global edge indices of sampled
        non-existing edges.
    """
    device = num_nodes_per_graph.device
    bs = len(num_nodes_per_graph)

    max_edges = num_nodes_per_graph * (num_nodes_per_graph - 1) // 2
    total_to_sample = num_to_sample.sum()
    if total_to_sample == 0:
        return torch.zeros(2, 0, device=device, dtype=torch.long)

    max_e = max_edges.max()  # stays on GPU

    # (bs, max_e) random keys
    rand_keys = torch.rand(bs, max_e, device=device)

    # Mask out positions beyond each graph's edge count
    arange_e = torch.arange(max_e, device=device).unsqueeze(0)
    valid_mask = arange_e < max_edges.unsqueeze(1)
    rand_keys[~valid_mask] = float('inf')

    # Mark occupied (existing) edges with inf so they won't be selected
    if existing_edge_index.numel() > 0:
        edge_batch_idx = _edge_to_graph(existing_edge_index, ptr)
        # Convert existing edges to local condensed indices
        offset = ptr[edge_batch_idx]
        local_i = existing_edge_index[0] - offset
        local_j = existing_edge_index[1] - offset
        n = num_nodes_per_graph[edge_batch_idx]
        local_condensed = (local_i * n - local_i * (local_i + 1) // 2 + local_j - local_i - 1).long()
        rand_keys[edge_batch_idx, local_condensed] = float('inf')

    # Argsort: smallest random keys first = sampled edges
    perm = rand_keys.argsort(dim=1)

    # Clamp num_to_sample to available free edges
    num_existing_per_graph = torch.zeros(bs, device=device, dtype=torch.long)
    if existing_edge_index.numel() > 0:
        num_existing_per_graph.scatter_add_(0, edge_batch_idx, torch.ones_like(edge_batch_idx))
    num_free = (max_edges - num_existing_per_graph).clamp(min=0)
    actual_sample = torch.min(num_to_sample, num_free)

    # Select first actual_sample[g] entries per graph
    sel_mask = arange_e < actual_sample.unsqueeze(1)
    if not sel_mask.any():
        return torch.zeros(2, 0, device=device, dtype=torch.long)

    selected_local_condensed = perm[sel_mask]
    sel_batch = torch.arange(bs, device=device).unsqueeze(1).expand_as(perm)[sel_mask]

    # Add cumulative edge offset to convert local -> global condensed indices
    cum_edges = torch.zeros(bs + 1, device=device, dtype=torch.long)
    cum_edges[1:] = torch.cumsum(max_edges, dim=0)
    selected_condensed = selected_local_condensed + cum_edges[sel_batch]

    # Convert to (i, j) pairs with global offsets
    sampled_ei = condensed_to_matrix_index_batch(
        selected_condensed, num_nodes_per_graph, sel_batch, ptr,
    )
    return sampled_ei


def _edge_to_graph(edge_index: Tensor, ptr: Tensor) -> Tensor:
    """Assign each edge to its graph using node pointer offsets.

    Args:
        edge_index: ``(2, E)`` global edge indices.
        ptr: ``(bs+1,)`` cumulative node counts.

    Returns:
        ``(E,)`` graph index per edge.
    """
    return torch.bucketize(edge_index[0], ptr[1:], right=True)


def undirected_to_directed(
    edge_index: Tensor,
    edge_attr: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Keep only the upper-triangular half of an undirected edge set.

    Filters to edges where ``edge_index[0] < edge_index[1]``.

    Args:
        edge_index: ``(2, E)`` edge indices.
        edge_attr: ``(E, d)`` edge attributes, or None.

    Returns:
        Filtered ``(edge_index, edge_attr)`` with only i < j edges.
    """
    mask = edge_index[0] < edge_index[1]
    ei = edge_index[:, mask]
    ea = edge_attr[mask] if edge_attr is not None else None
    return ei, ea


def get_computational_graph(
    triu_query_edge_index: Tensor,
    noisy_edge_index: Tensor,
    noisy_edge_attr: Tensor,
    num_edge_classes: int,
    total_nodes: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Merge query edges with noisy edges into a computational graph.

    The computational graph is the union of the noisy edge set (with their
    current attributes) and the query edges (assigned a default "no-edge"
    attribute). A boolean mask identifies which edges in the merged set are
    query edges whose predictions contribute to the loss.

    Query edges are first converted to undirected (both directions) to match
    the noisy edge format.

    Args:
        triu_query_edge_index: ``(2, Q)`` upper-triangular query edge indices.
        noisy_edge_index: ``(2, E_noisy)`` noisy edge indices (undirected).
        noisy_edge_attr: ``(E_noisy, de)`` one-hot edge attributes.
        num_edge_classes: Number of edge classes (de).

    Returns:
        Tuple ``(comp_edge_index, comp_edge_attr, query_mask)`` where:
        - ``comp_edge_index``: ``(2, E_comp)`` merged edge indices.
        - ``comp_edge_attr``: ``(E_comp, de)`` merged attributes.
        - ``query_mask``: ``(E_comp,)`` boolean mask, True for query edges.
    """
    Q = triu_query_edge_index.size(1)
    device = triu_query_edge_index.device

    # Make query edges undirected
    query_undirected = to_undirected(triu_query_edge_index)
    Q_undir = query_undirected.size(1)

    # Default "no-edge" attribute for query edges (class 0 = 1, rest = 0)
    query_attr = torch.zeros(Q_undir, num_edge_classes, device=device)
    query_attr[:, 0] = 1.0

    # Concatenate: [noisy, query]
    E_noisy = noisy_edge_index.size(1)
    comp_edge_index = torch.cat([noisy_edge_index, query_undirected], dim=1)
    comp_edge_attr = torch.cat([noisy_edge_attr, query_attr], dim=0)

    # Use a marker to identify query edges before coalescing
    # Marker: 0 for noisy edges, 1 for query edges
    marker = torch.cat([
        torch.zeros(E_noisy, device=device),
        torch.ones(Q_undir, device=device),
    ])

    # Use caller-provided total_nodes to avoid a GPU/CPU sync from .max().item()
    if total_nodes is not None:
        num_nodes = total_nodes
    else:
        num_nodes = int(comp_edge_index.max()) + 1 if comp_edge_index.numel() > 0 else 0

    # Sort edges and find unique; for duplicates, noisy edges override query
    # We want: if an edge exists in both noisy and query, keep noisy attr
    # Strategy: coalesce with reduce="min" on marker (noisy=0 wins over query=1)
    # Then separately coalesce with reduce for attributes
    combined = torch.cat([comp_edge_attr, marker.unsqueeze(1)], dim=1)
    comp_edge_index_c, combined_c = coalesce(
        comp_edge_index, combined, num_nodes=num_nodes, reduce="min"
    )

    comp_edge_attr_c = combined_c[:, :-1]
    marker_c = combined_c[:, -1]

    # For edges that existed in noisy set (marker=0 after min), we need the
    # actual noisy attr, not the min. Re-coalesce with the correct attrs.
    # Simpler approach: coalesce noisy first, then add query-only edges.
    noisy_ei_c, noisy_ea_c = coalesce(noisy_edge_index, noisy_edge_attr, num_nodes=num_nodes)

    # Find query edges that are NOT in the noisy set
    # Use a hash-based approach for set difference
    query_hash = query_undirected[0] * num_nodes + query_undirected[1]
    noisy_hash = noisy_ei_c[0] * num_nodes + noisy_ei_c[1]
    query_only_mask = ~torch.isin(query_hash, noisy_hash)

    query_only_ei = query_undirected[:, query_only_mask]
    query_only_attr = query_attr[query_only_mask]

    # Final computational graph: noisy + query-only
    comp_edge_index = torch.cat([noisy_ei_c, query_only_ei], dim=1)
    comp_edge_attr = torch.cat([noisy_ea_c, query_only_attr], dim=0)

    # Query mask: edges that came from query set (whether they overlapped or not)
    # An edge is a "query" edge if it was in the original query set
    comp_hash = comp_edge_index[0] * num_nodes + comp_edge_index[1]
    query_mask = torch.isin(comp_hash, query_hash)

    return comp_edge_index, comp_edge_attr, query_mask


def mask_query_graph_from_comp_graph(
    triu_query_edge_index: Tensor,
    clean_edge_index: Tensor,
    clean_edge_attr: Tensor,
    num_edge_classes: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Get ground-truth edge attributes at query positions.

    Merges query edges with the clean (ground-truth) graph to determine the
    true edge type at each query position. Query edges not present in the
    clean graph receive the "no-edge" label (class 0).

    Args:
        triu_query_edge_index: ``(2, Q)`` upper-triangular query edges.
        clean_edge_index: ``(2, E)`` clean graph edges (undirected).
        clean_edge_attr: ``(E, de)`` clean edge attributes (one-hot).
        num_edge_classes: Number of edge classes.

    Returns:
        Tuple ``(query_mask, comp_edge_attr, comp_edge_index)`` where:
        - ``query_mask``: ``(E_comp,)`` True for query positions in merged set.
        - ``comp_edge_attr``: ``(E_comp, de)`` true attributes at all positions.
        - ``comp_edge_index``: ``(2, E_comp)`` merged edge indices.
    """
    device = triu_query_edge_index.device

    query_undirected = to_undirected(triu_query_edge_index)
    Q_undir = query_undirected.size(1)

    # Default no-edge attribute for query positions
    query_attr = torch.zeros(Q_undir, num_edge_classes, device=device)
    query_attr[:, 0] = 1.0

    num_nodes = max(
        clean_edge_index.max().item() + 1 if clean_edge_index.numel() > 0 else 0,
        query_undirected.max().item() + 1 if query_undirected.numel() > 0 else 0,
    )

    # Coalesce clean edges
    clean_ei_c, clean_ea_c = coalesce(clean_edge_index, clean_edge_attr, num_nodes=num_nodes)

    # Find query edges in clean set (these get clean attrs) and query-only (get no-edge)
    query_hash = query_undirected[0] * num_nodes + query_undirected[1]
    clean_hash = clean_ei_c[0] * num_nodes + clean_ei_c[1]

    # Merge: clean + query-only
    query_only_mask = ~torch.isin(query_hash, clean_hash)
    query_only_ei = query_undirected[:, query_only_mask]
    query_only_attr = query_attr[query_only_mask]

    comp_edge_index = torch.cat([clean_ei_c, query_only_ei], dim=1)
    comp_edge_attr = torch.cat([clean_ea_c, query_only_attr], dim=0)

    # Query mask
    comp_hash = comp_edge_index[0] * num_nodes + comp_edge_index[1]
    query_mask = torch.isin(comp_hash, query_hash)

    return query_mask, comp_edge_attr, comp_edge_index
