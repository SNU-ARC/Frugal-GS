"""View-graph scheduling helpers adapted from A LoD of Gaussians.

This keeps the LoD baseline close to the official implementation's
graph-view-select path while accepting camera centers from CLM-GS instead of
re-reading COLMAP files.

Reference:
https://github.com/FelixWindisch/LoDOfGaussians/blob/main/utils/view_graph_utils.py
"""

import random

import numpy as np

try:
    import networkx as nx
except Exception:
    nx = None

try:
    from sklearn.neighbors import NearestNeighbors
except Exception:
    NearestNeighbors = None

try:
    import torch
except Exception:
    torch = None


class _DistanceDiGraph:
    """Minimal graph API compatible with random_walk_node when networkx is absent."""

    def __init__(self):
        self._adjacency = {}

    def add_node(self, node, **_attrs):
        self._adjacency.setdefault(int(node), {})

    def add_edge(self, src, dst, **attrs):
        src = int(src)
        dst = int(dst)
        self.add_node(src)
        self.add_node(dst)
        self._adjacency[src][dst] = dict(attrs)

    def neighbors(self, node):
        return self._adjacency.get(int(node), {}).keys()

    def nodes(self):
        return self._adjacency.keys()

    def __getitem__(self, node):
        return self._adjacency[int(node)]


def _torch_knn(points, k, torch_device=None):
    if torch is None:
        raise ImportError(
            "Neither sklearn nor torch is available for LoD KNN graph construction"
        )

    device = torch_device or "cpu"
    points_t = torch.as_tensor(points, dtype=torch.float32, device=device)
    dist_chunks = []
    idx_chunks = []
    chunk = 512
    with torch.no_grad():
        for start in range(0, points_t.shape[0], chunk):
            stop = min(start + chunk, points_t.shape[0])
            dists = torch.cdist(points_t[start:stop], points_t)
            top_dists, top_idx = torch.topk(dists, k=k + 1, dim=1, largest=False)
            dist_chunks.append(top_dists.cpu())
            idx_chunks.append(top_idx.cpu())
    return (
        torch.cat(dist_chunks, dim=0).numpy(),
        torch.cat(idx_chunks, dim=0).numpy(),
    )


def construct_distance_graph_from_points(points, k=100, torch_device=None):
    """Construct the LoD KNN distance graph from camera positions.

    The official LoD implementation uses sklearn NearestNeighbors with
    algorithm="ball_tree", stores Euclidean distance as the edge weight, and
    skips the first neighbor because it is the source view itself.
    """

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [num_views, 3]")
    if points.shape[0] <= 1:
        raise ValueError("LoD view graph requires at least two views")

    k = max(1, min(int(k), points.shape[0] - 1))
    if NearestNeighbors is not None:
        nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree").fit(points)
        distances, indices = nbrs.kneighbors(points)
        backend = "sklearn_ball_tree"
    else:
        distances, indices = _torch_knn(points, k, torch_device=torch_device)
        backend = "torch_cdist"

    graph = nx.DiGraph() if nx is not None else _DistanceDiGraph()
    for i in range(points.shape[0]):
        graph.add_node(i, pos=tuple(points[i]))

    for i in range(points.shape[0]):
        for j in range(1, k + 1):
            neighbor_idx = int(indices[i][j])
            dist = float(distances[i][j])
            graph.add_edge(i, neighbor_idx, weight=dist)

    return graph, {"lod_graph_backend": backend, "lod_graph_k": int(k)}


def random_walk_node(G, node, node_count=None):
    neighbors = list(G.neighbors(node))
    if not neighbors:
        return None

    weights = [
        (1.0 / (G[node][neighbor].get("weight", 1) + 20))
        for neighbor in neighbors
    ]

    total_weight = sum(weights)
    probabilities = [w / total_weight for w in weights]

    chosen_node = random.choices(neighbors, weights=probabilities)[0]
    return chosen_node
