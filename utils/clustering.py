"""Clustering utilities."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.image import grid_to_graph


def agglomerative_clustering(X: torch.Tensor, tau: float) -> torch.Tensor:
    """Partition patches into clusters using cosine-distance agglomerative clustering.

    Args:
        X: (N, C) L2-normalized patch features.
        tau: similarity threshold (clusters are split below 1 - tau distance).

    Returns:
        (N,) integer cluster labels.
    """
    S = (X @ X.T).clamp(-1, 1)
    D = (1.0 - S).cpu().numpy()
    ac = AgglomerativeClustering(
        n_clusters=None, metric='precomputed',
        linkage='average', distance_threshold=float(1.0 - tau),
    )
    labels = ac.fit_predict(D)
    return torch.from_numpy(labels).long().to(X.device)


_GRID_CACHE = {}


def grid_agglomerative_clustering(X: torch.Tensor, tau: float, h: int, w: int) -> torch.Tensor:
    """[Ours] Spatially-constrained average-linkage clustering.

    Same criterion as `agglomerative_clustering` (average cosine distance,
    stop at 1 - tau), but only spatially adjacent regions (4-neighbourhood on
    the h x w patch grid) may be merged. This turns the O(N^2) dense linkage
    into a sparse graph problem and yields spatially contiguous clusters
    (semantic superpixels). Non-contiguous parts of an object are still joined
    later by the cluster aggregation step.
    """
    key = (h, w)
    if key not in _GRID_CACHE:
        _GRID_CACHE[key] = grid_to_graph(h, w)
    ac = AgglomerativeClustering(
        n_clusters=None, metric='cosine', linkage='average',
        distance_threshold=float(1.0 - tau), connectivity=_GRID_CACHE[key],
    )
    labels = ac.fit_predict(X.float().cpu().numpy())
    return torch.from_numpy(labels).long().to(X.device)


_TRIU_CACHE = {}


def scipy_agglomerative_clustering(X: torch.Tensor, tau: float) -> torch.Tensor:
    """[Ours] Exact same partition as `agglomerative_clustering`, but faster.

    sklearn's AgglomerativeClustering(precomputed, average) builds the full
    tree through extra validation/copies. Here we build the condensed distance
    vector on the GPU, call scipy's average linkage (NN-chain) directly and cut
    the dendrogram at 1 - tau. Labels may be permuted w.r.t. sklearn; the
    partition is identical (verified with ARI = 1).
    """
    from scipy.cluster.hierarchy import linkage, fcluster
    N = X.shape[0]
    if N not in _TRIU_CACHE or _TRIU_CACHE[N].device != X.device:
        _TRIU_CACHE[N] = torch.triu_indices(N, N, 1, device=X.device)
    iu = _TRIU_CACHE[N]
    S = (X.float() @ X.float().T).clamp(-1, 1)
    cond = (1.0 - S[iu[0], iu[1]]).double().cpu().numpy()
    Z = linkage(cond, method='average')
    labels = fcluster(Z, t=float(1.0 - tau), criterion='distance') - 1
    return torch.from_numpy(labels.astype(np.int64)).to(X.device)


def scipy_multi_cut(X: torch.Tensor, taus) -> list:
    """[Ours] Build the average-linkage dendrogram once and cut it at several
    thresholds (multi-granularity clustering at almost no extra cost)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    N = X.shape[0]
    if N not in _TRIU_CACHE or _TRIU_CACHE[N].device != X.device:
        _TRIU_CACHE[N] = torch.triu_indices(N, N, 1, device=X.device)
    iu = _TRIU_CACHE[N]
    S = (X.float() @ X.float().T).clamp(-1, 1)
    Z = linkage((1.0 - S[iu[0], iu[1]]).double().cpu().numpy(), method='average')
    return [torch.from_numpy((fcluster(Z, t=float(1.0 - t), criterion='distance') - 1)
                             .astype(np.int64)).to(X.device) for t in taus]


def pooled_agglomerative_clustering(X: torch.Tensor, tau: float, h: int, w: int,
                                    stride: int = 2) -> torch.Tensor:
    """[Ours] Cluster a (stride x stride)-pooled patch grid, then assign every
    full-resolution patch to the most similar cluster centroid.

    Pairwise work drops by stride^4 (16x for stride 2) while boundaries stay at
    the original patch resolution thanks to the re-assignment step.
    """
    C = X.shape[1]
    grid = X.T.reshape(1, C, h, w).float()
    pooled = F.avg_pool2d(grid, stride, stride)
    hp, wp = pooled.shape[-2:]
    Xp = F.normalize(pooled.reshape(C, -1).T, dim=1)
    lab_p = scipy_agglomerative_clustering(Xp, tau)
    K = int(lab_p.max().item()) + 1
    cent = compute_cluster_prototypes_fast(Xp, lab_p, K)            # (K, C)
    # Re-assign full-res patches, restricted to the clusters present in the
    # 3x3 pooled neighbourhood of each patch (keeps clusters spatially sane).
    lab_grid = lab_p.reshape(1, 1, hp, wp).float()
    sims = X.float() @ cent.T                                       # (N, K)
    allowed = torch.zeros(h * w, K, dtype=torch.bool, device=X.device)
    padded = F.pad(lab_grid, (1, 1, 1, 1), mode='replicate')
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            shifted = padded[..., dy:dy + hp, dx:dx + wp]
            up = F.interpolate(shifted, size=(h, w), mode='nearest').reshape(-1).long()
            allowed[torch.arange(h * w, device=X.device), up] = True
    sims = sims.masked_fill(~allowed, -2.0)
    labels = sims.argmax(dim=1)
    # Compact the label ids (some clusters may lose all their patches).
    _, labels = torch.unique(labels, return_inverse=True)
    return labels


def compute_cluster_prototypes(X: torch.Tensor, labels: torch.Tensor, K: int) -> torch.Tensor:
    """Compute an L2-normalized prototype for each cluster.

    Args:
        X: (N, C) patch features.
        labels: (N,) integer cluster assignments.
        K: number of clusters.

    Returns:
        (K, C) L2-normalized prototypes.
    """
    protos = []
    for k in range(K):
        idx = (labels == k)
        mu = X[idx].mean(dim=0) if idx.any() else torch.randn_like(X[0])
        protos.append(F.normalize(mu, p=2, dim=0).unsqueeze(0))
    return torch.cat(protos, dim=0)


def compute_cluster_prototypes_fast(X: torch.Tensor, labels: torch.Tensor, K: int) -> torch.Tensor:
    """[Ours] Vectorized `compute_cluster_prototypes` (one scatter instead of K launches).

    Clusters returned by agglomerative clustering are never empty, so the
    random fallback of the original is not needed.
    """
    sums = torch.zeros(K, X.shape[1], device=X.device, dtype=X.dtype).index_add_(0, labels, X)
    return F.normalize(sums, p=2, dim=1)


def cluster_mean(values: torch.Tensor, labels: torch.Tensor, K: int) -> torch.Tensor:
    """[Ours] Per-cluster mean of a scalar map, vectorized. values/labels: (N,)."""
    sums = torch.zeros(K, device=values.device, dtype=values.dtype).index_add_(0, labels, values)
    cnt = torch.bincount(labels, minlength=K).to(values.dtype)
    return sums / cnt.clamp(min=1)
