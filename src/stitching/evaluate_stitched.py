#!/usr/bin/env python3
"""Evaluate stitched graphs: generate leaves with a trained DiGress model,
assemble them into full graphs using separator tree templates, then compute
spectre metrics against the planar test set.

Usage
-----
    pixi run python src/stitching/evaluate_stitched.py \
        --checkpoint outputs/.../checkpoints/last.ckpt \
        --tree-dir data/planar/tree \
        --n-graphs 128 \
        [--seed 42]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch

# Ensure project root is on the path
_project_root = str(Path(__file__).resolve().parents[2])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
    sys.path.insert(0, str(Path(_project_root) / "src"))

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.stitching.assemble import TreeTemplate, load_all_templates, stitch_many


# ---------------------------------------------------------------------------
# Leaf generation from checkpoint
# ---------------------------------------------------------------------------

def generate_leaves(
    checkpoint_path: str,
    n_leaves: int,
    batch_size: int = 64,
    device: str = "cpu",
) -> list[np.ndarray]:
    """Load a trained leaves model and generate leaf adjacency matrices."""
    from src.model import DiscreteDenoisingDiffusion
    from src.datasets.leaves_dataset import LeavesDataModule, LeavesDatasetInfos
    from src.metrics.abstract_metrics import TrainAbstractMetricsDiscrete
    from src.diffusion.extra_features import ExtraFeatures

    # Load config from checkpoint
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt["hyper_parameters"]["cfg"]

    # Build datamodule and model components
    datamodule = LeavesDataModule(cfg)
    dataset_infos = LeavesDatasetInfos(datamodule, cfg.dataset)

    extra_features = ExtraFeatures(cfg.model.extra_features, dataset_info=dataset_infos)
    from src.diffusion.extra_features import DummyExtraFeatures
    domain_features = DummyExtraFeatures()

    dataset_infos.compute_input_output_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
    )

    # Load model
    model = DiscreteDenoisingDiffusion.load_from_checkpoint(
        checkpoint_path,
        dataset_infos=dataset_infos,
        train_metrics=TrainAbstractMetricsDiscrete(),
        sampling_metrics=None,  # Not needed for generation
        visualization_tools=None,
        extra_features=extra_features,
        domain_features=domain_features,
    )
    model.eval()
    model = model.to(device)

    # Generate leaves in batches
    all_adjs = []
    remaining = n_leaves
    batch_id = 0
    while remaining > 0:
        bs = min(batch_size, remaining)
        with torch.no_grad():
            samples = model.sample_batch(
                batch_id=batch_id,
                batch_size=bs,
                keep_chain=0,
                number_chain_steps=0,
                save_final=0,
            )
        for atom_types, edge_types in samples:
            adj = edge_types.bool().numpy().astype(np.uint8)
            all_adjs.append(adj)
        remaining -= bs
        batch_id += 1
        print(f"  Generated {n_leaves - remaining}/{n_leaves} leaves")

    return all_adjs


# ---------------------------------------------------------------------------
# Load planar train/test graphs
# ---------------------------------------------------------------------------

def load_planar_graphs(split: str) -> list[nx.Graph]:
    """Load planar graphs from the processed .pt file as NetworkX graphs."""
    from torch_geometric.data import Data
    from torch_geometric.utils import to_dense_adj

    pt_path = f"data/planar/processed/{split}.pt"
    data, slices = torch.load(pt_path, weights_only=False)

    graphs = []
    n_graphs = len(slices["x"]) - 1
    for i in range(n_graphs):
        # Extract per-graph data
        e_start = int(slices["edge_index"][i])
        e_end = int(slices["edge_index"][i + 1])
        n_start = int(slices["x"][i])
        n_end = int(slices["x"][i + 1])
        n = n_end - n_start

        edge_index = data["edge_index"][:, e_start:e_end] - n_start

        # Build adjacency and convert to NetworkX
        adj = torch.zeros(n, n)
        adj[edge_index[0], edge_index[1]] = 1
        G = nx.from_numpy_array(adj.numpy())
        graphs.append(G)

    return graphs


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    train_graphs: list[nx.Graph],
    test_graphs: list[nx.Graph],
    gen_graphs: list[nx.Graph],
) -> dict:
    """Compute spectre metrics and return raw + scaled values."""
    from src.analysis.spectre_utils import (
        degree_stats,
        spectral_stats,
        clustering_stats,
        orbit_stats_all,
        eval_acc_planar_graph,
        eval_fraction_unique_non_isomorphic_valid,
        eval_fraction_isomorphic,
        is_planar_graph,
    )

    results = {}

    print("Computing degree stats...")
    results["degree"] = degree_stats(test_graphs, gen_graphs,
                                      is_parallel=True, compute_emd=False)
    baseline_degree = degree_stats(train_graphs, test_graphs,
                                    is_parallel=True, compute_emd=False)

    print("Computing spectral stats...")
    results["spectre"] = spectral_stats(test_graphs, gen_graphs,
                                         is_parallel=True, n_eigvals=-1,
                                         compute_emd=False)
    baseline_spectre = spectral_stats(train_graphs, test_graphs,
                                       is_parallel=True, n_eigvals=-1,
                                       compute_emd=False)

    print("Computing clustering stats...")
    results["clustering"] = clustering_stats(test_graphs, gen_graphs,
                                              bins=100, is_parallel=True,
                                              compute_emd=False)
    baseline_clustering = clustering_stats(train_graphs, test_graphs,
                                            bins=100, is_parallel=True,
                                            compute_emd=False)

    print("Computing orbit stats...")
    results["orbit"] = orbit_stats_all(test_graphs, gen_graphs,
                                        compute_emd=False)
    baseline_orbit = orbit_stats_all(train_graphs, test_graphs,
                                      compute_emd=False)

    print("Computing planarity...")
    results["planar_acc"] = eval_acc_planar_graph(gen_graphs)

    print("Computing uniqueness...")
    frac_unique, frac_unique_non_iso, frac_uni_non_iso_valid = \
        eval_fraction_unique_non_isomorphic_valid(
            gen_graphs, train_graphs, is_planar_graph)
    frac_non_iso = 1.0 - eval_fraction_isomorphic(gen_graphs, train_graphs)
    results["frac_unique"] = frac_unique
    results["frac_unique_non_iso"] = frac_unique_non_iso
    results["frac_unique_non_iso_valid"] = frac_uni_non_iso_valid
    results["frac_non_iso"] = frac_non_iso

    # Scaled metrics: d(test, gen) / d(train, test) — target is 1.0
    baselines = {
        "degree": baseline_degree,
        "spectre": baseline_spectre,
        "clustering": baseline_clustering,
        "orbit": baseline_orbit,
    }
    for name, baseline in baselines.items():
        if baseline > 0:
            results[f"{name}_scaled"] = results[name] / baseline
        results[f"{name}_baseline"] = baseline

    return results


# ---------------------------------------------------------------------------
# Graph statistics summary
# ---------------------------------------------------------------------------

def graph_stats(graphs: list[nx.Graph], label: str) -> None:
    """Print summary statistics for a list of graphs."""
    n_nodes = [G.number_of_nodes() for G in graphs]
    n_edges = [G.number_of_edges() for G in graphs]
    connected = sum(1 for G in graphs if nx.is_connected(G))
    print(f"\n{label} ({len(graphs)} graphs):")
    print(f"  Nodes: mean={np.mean(n_nodes):.1f}, min={np.min(n_nodes)}, max={np.max(n_nodes)}")
    print(f"  Edges: mean={np.mean(n_edges):.1f}, min={np.min(n_edges)}, max={np.max(n_edges)}")
    print(f"  Connected: {connected}/{len(graphs)} ({connected/len(graphs)*100:.1f}%)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate stitched planar graphs")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained leaves model checkpoint (.ckpt)")
    parser.add_argument("--tree-dir", type=str, default="data/planar/tree",
                        help="Directory with separator tree .npz files")
    parser.add_argument("--n-graphs", type=int, default=128,
                        help="Number of full graphs to generate and evaluate")
    parser.add_argument("--n-leaves", type=int, default=0,
                        help="Number of leaves to generate (0 = auto based on n-graphs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device for leaf generation (cpu or cuda)")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save results JSON")
    parser.add_argument("--edge-predictor", type=str, default=None,
                        help="Path to trained edge predictor checkpoint. "
                             "If None, uses random baseline.")
    parser.add_argument("--edge-predictor-mode", type=str, default="sample",
                        choices=["sample", "threshold"],
                        help="Edge predictor inference mode")
    parser.add_argument("--edge-predictor-threshold", type=float, default=0.5,
                        help="Threshold for edge predictor (when mode=threshold)")
    args = parser.parse_args()

    print("=" * 60)
    print("Stitched Graph Evaluation")
    print("=" * 60)

    # Load tree templates
    print(f"\nLoading tree templates from {args.tree_dir}...")
    templates = load_all_templates(args.tree_dir)
    print(f"  Loaded {len(templates)} templates")

    # Compute how many leaves we need
    if args.n_leaves <= 0:
        # Estimate: average ~4 leaves per tree, generate 2x for matching flexibility
        avg_leaves = np.mean([len(t.leaf_indices()) for t in templates])
        args.n_leaves = int(args.n_graphs * avg_leaves * 2)
    print(f"  Will generate {args.n_leaves} leaf subgraphs")

    # Generate leaves
    print(f"\nGenerating {args.n_leaves} leaves from checkpoint...")
    generated_adjs = generate_leaves(
        args.checkpoint, args.n_leaves, device=args.device
    )
    leaf_sizes = [a.shape[0] for a in generated_adjs]
    print(f"  Generated {len(generated_adjs)} leaves, sizes: "
          f"mean={np.mean(leaf_sizes):.1f}, min={min(leaf_sizes)}, max={max(leaf_sizes)}")

    # Load edge predictor if provided
    ep = None
    if args.edge_predictor:
        print(f"\nLoading edge predictor from {args.edge_predictor}...")
        from src.stitching.edge_predictor.predict import LearnedEdgePredictor
        ep = LearnedEdgePredictor(
            args.edge_predictor,
            device=args.device,
            threshold=args.edge_predictor_threshold,
            mode=args.edge_predictor_mode,
        )
        print(f"  Mode: {args.edge_predictor_mode}, threshold: {args.edge_predictor_threshold}")

    # Stitch
    print(f"\nStitching {args.n_graphs} full graphs...")
    stitched_adjs = stitch_many(
        templates, generated_adjs, args.n_graphs, seed=args.seed,
        edge_predictor=ep,
    )
    stitched_nx = [nx.from_numpy_array(adj) for adj in stitched_adjs]

    # Load reference graphs
    print("\nLoading planar reference graphs...")
    train_graphs = load_planar_graphs("train")
    test_graphs = load_planar_graphs("test")

    # Print stats
    graph_stats(train_graphs, "Train (planar)")
    graph_stats(test_graphs, "Test (planar)")
    graph_stats(stitched_nx, "Stitched (generated)")

    # Compute metrics
    print("\nComputing metrics...")
    results = compute_metrics(train_graphs, test_graphs, stitched_nx)

    # Print results
    print("\n" + "=" * 60)
    print("RESULTS: d(test, gen) / d(train, test)  [target: 1.0]")
    print("=" * 60)
    for name in ["degree", "spectre", "clustering", "orbit"]:
        raw = results.get(name, float("nan"))
        scaled = results.get(f"{name}_scaled", float("nan"))
        baseline = results.get(f"{name}_baseline", float("nan"))
        print(f"  {name:12s}:  raw={raw:.6f}  baseline={baseline:.6f}  scaled={scaled:.4f}")

    print(f"\n  planar_acc:           {results.get('planar_acc', 0):.4f}")
    print(f"  frac_unique:          {results.get('frac_unique', 0):.4f}")
    print(f"  frac_non_isomorphic:  {results.get('frac_non_iso', 0):.4f}")
    print(f"  frac_uni_non_iso_val: {results.get('frac_unique_non_iso_valid', 0):.4f}")

    # Save results
    if args.output:
        import json
        results_serializable = {k: float(v) for k, v in results.items()}
        with open(args.output, "w") as f:
            json.dump(results_serializable, f, indent=2)
        print(f"\nResults saved to {args.output}")

    # Also save generated adjacency matrices for inspection
    np.savez("stitched_adjs.npz", *stitched_adjs)
    print("Stitched adjacency matrices saved to stitched_adjs.npz")


if __name__ == "__main__":
    main()
