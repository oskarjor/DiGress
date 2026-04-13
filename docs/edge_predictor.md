# Stitching Edge Predictor

## Purpose

At each internal node of the separator tree, we need to predict **interface edges** — the edges connecting separator nodes to boundary nodes of the left and right child subtrees. The edge predictor replaces random/heuristic bipartite edge generation with a learned GNN model.

## Problem Formulation

Given:
- **Separator nodes** S with their internal edges
- **Left boundary nodes** B_L with their internal edges
- **Right boundary nodes** B_R with their internal edges

Predict: which (separator, boundary) pairs should have an edge.

This is a **bipartite link prediction** task: edges only exist between S and B_L ∪ B_R, never within B_L or B_R across groups.

## Architecture (v1)

### Input Graph Construction

Each training example is a subgraph containing three node groups with two types of edges:

- **Known edges** (edge_attr=1): Internal edges within separator, within left boundary, and within right boundary. These provide structural context.
- **Candidate edges** (edge_attr=0): All possible separator↔boundary pairs (both directions). These allow the GNN to propagate information across groups before scoring.

Node features (4-dim):
- One-hot role encoding (3-dim): separator / left boundary / right boundary
- Normalized degree in known subgraph (1-dim)

### Model

1. **GNN Encoder**: 3-layer GATConv with 4 attention heads, hidden_dim=64. Uses `edge_attr` (1-dim) so the model can distinguish known vs. candidate edges during message passing.
2. **Edge Scorer MLP**: For each candidate (s, b) pair, concatenates `[h_s || h_b || type_s || type_b]` (2×64 + 2×3 = 134-dim) and predicts edge probability via 3-layer MLP.
3. **Loss**: BCEWithLogitsLoss with pos_weight=2.0 (class imbalance — most candidate pairs are negative).

### Inference Modes

- **threshold**: Deterministic — add edge if p ≥ threshold (default 0.5)
- **sample**: Stochastic — sample edge with probability p (default for generation)

## Data Pipeline

Training data is extracted from separator tree triplets (`SeparatorTreeTrainingDataset`):
1. For each internal tree node, extract the separator + left/right leaf vertices
2. Identify boundary nodes (child nodes with ≥1 edge to separator)
3. Build the stitching subgraph with known + candidate edges
4. Labels: ground-truth adjacency for each candidate pair

Graph-level train/val split (80/20) prevents data leakage.

## Training

```bash
# Smoke test
pixi run python src/stitching/edge_predictor/train.py \
    --tree-dir data/planar/tree --epochs 2 --batch-size 4

# Full training (SLURM)
sbatch slurm/edge_predictor_train.slurm
```

Config: `configs/stitching/edge_predictor.yaml`

## Key Design Decisions

1. **Candidate edges in the input graph** (not just known edges): Without candidate edges, separator and boundary nodes are in disconnected components — the GNN cannot propagate information between them, forcing the MLP to work from isolated embeddings. Including candidate edges with edge_attr=0 lets the GNN learn cross-group representations while distinguishing them from known structure.

2. **Boundary-only nodes** (not all child nodes): Only child nodes with ≥1 GT edge to the separator are included. Interior leaf nodes far from the separator are irrelevant for interface prediction and would bloat the graph.

3. **Both directions for candidate edges**: GNN message passing is directional; including both sep→boundary and boundary→sep ensures information flows both ways.

## Changelog

- **2026-04-13**: Updated predict.py to match new candidate-edge input format. Updated tests. All 12 tests pass.
- **2026-04-13**: Added candidate edges (edge_attr=0) to dataset.py input graph; updated model.py GATConv to use edge_dim=1.
- **Initial**: Dataset, model, training script, prediction wrapper, tests, config, SLURM script.

## Literature & Future Improvements

### Key Papers

| Paper | Key Idea | Relevance |
|-------|----------|-----------|
| **SEAL** (Zhang & Chen, NeurIPS 2018) | Enclosing subgraph extraction + Double Radius Node Labeling (DRNL) per target link | Labeling trick makes GNN pair-aware; our subgraphs are already small so full SEAL is overkill |
| **BUDDY / ELPH** (Chamberlain et al., ICLR 2023) | Precomputed subgraph sketches (common neighbors, Jaccard) approximate per-pair structural features without per-pair subgraph extraction | Directly applicable — we already run a full-graph GNN, just need to add structural features to scorer |
| **NBFNet** (Zhu et al., NeurIPS 2021) | Neural Bellman-Ford for path-based representations | Strong generalization but heavy implementation; lower priority |
| **BiGLP** (Pattern Recognition, 2024) | Group link prediction in bipartite graphs with separate intra/inter-group modeling | Closest to our separator-vs-boundary structure |
| **Bipartite GNN w/ Adaptive Message Passing** (Li et al., CVPR 2021) | Learnable skip-connections + attention-based cross-group aggregation for bipartite graphs | Relevant pattern for our two-phase message passing idea |

### Prioritized Improvements

1. **Pairwise structural features (BUDDY-style)** — Highest signal, easiest to add. Precompute common-neighbor count and Jaccard similarity for each (sep, boundary) pair from known edges. Concatenate to MLP scorer input alongside GNN embeddings. No GNN architecture change needed.

2. **Distance-based node features** — Compute BFS distance from each node to the separator set and to the boundary set (2 extra dims). Approximates SEAL's node labeling without per-pair extraction.

3. **Focal loss or adaptive pos_weight** — Replace fixed pos_weight with per-batch adaptive weighting from actual positive ratio, or use focal loss `-(1-p)^γ log(p)` to down-weight easy negatives. Trivial to implement.

4. **Two-phase message passing** — Split each GATConv layer into intra-group (known edges) then cross-group (candidate edges) steps. Prevents diluting known-edge signals with candidate-edge noise. Can use PyG's `HeteroConv` or manual edge-type masking.

5. **Full SEAL per-pair subgraph extraction** — High effort, likely unnecessary given our subgraphs are already small. Only pursue if the above plateau below ~0.9 AUROC.

### References

- SEAL: https://graph-neural-networks.github.io/static/file/chapter10.pdf
- BUDDY: https://arxiv.org/abs/2209.15486
- NBFNet: https://arxiv.org/abs/2106.06935
- BiGLP: Pattern Recognition 2024, DOI: 10.1016/j.patcog.2024.110728
- Bipartite GNN: CVPR 2021
