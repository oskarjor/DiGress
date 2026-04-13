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

Pair features (2-dim, per candidate pair):
- Common neighbor count (normalized) from known edges
- Jaccard similarity from known edges

### Model

1. **GNN Encoder**: 3-layer GATConv with 4 attention heads, hidden_dim=64. Uses `edge_attr` (1-dim) so the model can distinguish known vs. candidate edges during message passing.
2. **Edge Scorer MLP**: For each candidate (s, b) pair, concatenates `[h_s || h_b || type_s || type_b || pair_features]` (2×64 + 2×3 + 2 = 136-dim) and predicts edge probability via 3-layer MLP.
3. **Loss**: BCEWithLogitsLoss with pos_weight=2.0 (class imbalance — most candidate pairs are negative). Focal loss option available (`focal_gamma` parameter) but did not improve results.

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

## Experimental Results

### Ablation Study (planar dataset, 200 graphs, 80/20 split)

| Configuration | Val AUROC | Val AP | Val F1 | Notes |
|--------------|-----------|--------|--------|-------|
| Baseline (candidate edges, no pair features) | 0.6732 | 0.4639 | 0.4503 | |
| + Pairwise structural features (CN, Jaccard) | **0.6801** | **0.4713** | **0.4650** | **Best config** |
| + Distance-based node features (BFS to sep/bnd) | 0.6724 | 0.4635 | 0.4353 | Hurt; sep/bnd disconnected in known graph |
| + Focal loss (gamma=2.0) | 0.6745 | 0.4699 | 0.4532 | No improvement |
| Larger model (h=128, L=4, H=8, 400 epochs) | 0.6801 | 0.4733 | 0.4771 | Same AUROC; not capacity-limited |

### Per-Depth Breakdown (best config)

| Depth | Examples | Pos Rate | AUROC | AP |
|-------|----------|----------|-------|-----|
| 0 (root) | 26 | 0.212 | 0.590 | 0.264 |
| 1 | 52 | 0.380 | 0.687 | 0.562 |
| 2 (leaves) | 6 | 0.428 | 0.691 | 0.627 |

### Key Findings

- **Performance is modest** (AUROC ~0.68). Depth-0 separators are hardest (AUROC 0.59, nearly random).
- **Not capacity-limited**: 4x larger model gives identical AUROC. Bottleneck is data (only 334 training examples from 200 planar graphs) or the problem formulation.
- **Structural features help slightly**: CN/Jaccard give consistent +0.007 AUROC across all depths.
- **Distance features hurt**: BFS distances are uninformative because separator and boundary nodes are in separate connected components within the known-edge subgraph.
- **Focal loss neutral**: The class imbalance (28% positive) is moderate enough that pos_weight=2.0 handles it adequately.

### Scaling Up

To improve further, the most promising directions are:
1. **More training data** — train on larger/more diverse graph datasets
2. **Rethink the problem** — the GNN may struggle because the known-edge graph has no cross-group edges by construction (sep and boundary are disconnected). The candidate edges help but they're uniform (all equally unknown). Conditioning on the **generated** leaf subgraphs (not just boundary nodes) could provide richer signal.
3. **Per-depth models** — depth-0 and depth-1+ may need different treatment

## Changelog

- **2026-04-13**: Ran ablation study: structural features, distance features, focal loss, model scaling. Best: structural features only.
- **2026-04-13**: Added evaluation script, pairwise structural features (CN, Jaccard), focal loss option.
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

### Prioritized Improvements (remaining)

1. ~~**Pairwise structural features (BUDDY-style)**~~ — **Done, kept.** +0.007 AUROC.

2. ~~**Distance-based node features**~~ — **Tested, discarded.** Hurt performance (sep/boundary disconnected in known-edge graph).

3. ~~**Focal loss**~~ — **Tested, kept as option (off by default).** No improvement at gamma=2.0.

4. **More training data** — Most likely to help. Train on a larger graph dataset or augment with more decomposition variants.

5. **Two-phase message passing** — Split each GATConv layer into intra-group (known edges) then cross-group (candidate edges) steps. May help but unlikely given the model isn't capacity-limited.

6. **Conditioning on generated leaf content** — Instead of just boundary node identity, include features from the generated leaf subgraphs (degree distribution, spectral features). This could give the model actual structural signal to work with.

### References

- SEAL: https://graph-neural-networks.github.io/static/file/chapter10.pdf
- BUDDY: https://arxiv.org/abs/2209.15486
- NBFNet: https://arxiv.org/abs/2106.06935
- BiGLP: Pattern Recognition 2024, DOI: 10.1016/j.patcog.2024.110728
- Bipartite GNN: CVPR 2021
