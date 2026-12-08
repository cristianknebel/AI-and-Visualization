"""Pure SpRAy math pipeline: normalize, k-NN graph, Laplacian, spectral clustering, t-SNE."""

import logging
from collections import Counter

import numpy as np
from scipy.sparse.csgraph import laplacian
from sklearn.cluster import SpectralClustering
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

HEATMAP_SHAPE = (7, 7)
RANDOM_SEED = 0

log = logging.getLogger("spray")


def normalize_maps(maps, label):
    """Drop all-zero maps and scale each 7x7 map so its values sum to 1."""
    maps = np.asarray(maps)
    if maps.ndim != 3 or maps.shape[1:] != HEATMAP_SHAPE:
        raise ValueError(f"{label}: expected maps shaped (n, {HEATMAP_SHAPE}), got {maps.shape}")
    if not np.all(np.isfinite(maps)) or not np.all(maps >= 0):
        raise ValueError(f"{label}: maps must contain only finite, non-negative values")
    nonempty = maps.sum(axis=(1, 2)) > 0
    empty_count = int((~nonempty).sum())
    if empty_count:
        log.warning(f"excluding {empty_count} all-zero {label} maps before normalization")
        maps = maps[nonempty]

    assert len(maps) > 0
    # Divide each 7x7 map by its own sum so values become shares totaling 1
    normalized_maps = maps / maps.sum(axis=(1, 2), keepdims=True)
    assert np.allclose(normalized_maps.sum(axis=(1, 2)), 1)
    log.info(f"{label}: normalized {len(normalized_maps)} maps to sum 1")
    return normalized_maps


def build_knn_network(normalized_maps, label, n_neighbors=10):
    """Build a symmetric k-nearest-neighbor similarity matrix over flattened maps."""
    # Flatten each 7x7 map to 49 numbers, link its k closest maps, then average to make links two-way
    flat_maps = normalized_maps.reshape(len(normalized_maps), -1)
    links = kneighbors_graph(flat_maps, n_neighbors=n_neighbors)
    network = (0.5 * (links + links.T)).toarray()
    assert np.all(network.sum(axis=1) > 0)
    log.info(f"{label}: network {network.shape}, symmetric")
    return network


def compute_laplacian_spectrum(network, label, spectrum_size=20):
    """Compute normalized Laplacian eigenvalues and infer cluster count from largest gap."""
    # Compute eigenvalues of the normalized graph Laplacian (sorted smallest to largest)
    eigenvalues = np.linalg.eigvalsh(laplacian(network, normed=True))
    assert np.all(eigenvalues >= -1e-10) and np.all(eigenvalues <= 2 + 1e-10)

    # Near-zero eigenvalues count separate graph pieces; biggest jump (eigengap) suggests cluster count
    near_zero_count = int((eigenvalues < 1e-8).sum())
    spectrum_values = eigenvalues[:spectrum_size]
    gaps = np.diff(spectrum_values)
    cluster_count = int(gaps.argmax()) + 1

    log.info(f"{label}: first {spectrum_size} eigenvalues: {spectrum_values.round(3)}")
    log.info(f"{label}: graph components (near-zero eigenvalues): {near_zero_count}")
    log.info(
        f"{label}: largest eigengap: {gaps[cluster_count - 1]:.3f}, "
        f"after eigenvalue {cluster_count}; inferred clusters: {cluster_count}"
    )
    return spectrum_values, near_zero_count, cluster_count


def cluster_maps(network, normalized_maps, cluster_count, label):
    """Run spectral clustering and compute per-cluster average heatmaps."""
    cluster_labels = SpectralClustering(
        n_clusters=cluster_count, affinity="precomputed", random_state=RANDOM_SEED
    ).fit_predict(network)

    cluster_sizes = {int(cid): size for cid, size in Counter(cluster_labels).items()}
    log.info(f"{label}: spectral cluster sizes: {cluster_sizes}")
    cluster_averages = {
        cid: normalized_maps[cluster_labels == cid].mean(axis=0)
        for cid in range(cluster_count)
    }
    return cluster_labels, cluster_sizes, cluster_averages


def embed_tsne(network, cluster_labels, label, eps=1e-8):
    """Embed graph distances in 2D with t-SNE and measure same-cluster neighbor share."""
    # Convert link strength to distance (strong link = short distance; eps prevents dividing by zero)
    distances = 1.0 / (network + eps)
    np.fill_diagonal(distances, 0.0)
    embedding = TSNE(
        n_components=2,
        metric="precomputed",
        init="random",
        random_state=RANDOM_SEED,
    ).fit_transform(distances)
    assert np.all(np.isfinite(embedding))

    # Check how often each point's 5 closest other 2D neighbors belong to the same cluster (skip self at col 0)
    neighbours = NearestNeighbors(n_neighbors=6).fit(embedding).kneighbors(return_distance=False)[:, 1:]
    same_cluster_share = (cluster_labels[neighbours] == cluster_labels[:, None]).mean()
    log.info(f"{label}: t-SNE same-cluster neighbours: {same_cluster_share:.3f}")
    return embedding, same_cluster_share


def make_synthetic_maps(
    spots=((0, 0), (2, 2), (4, 4)),
    maps_per_group=30,
    noise_max=0.1,
    spot_size=3,
):
    """Make synthetic heatmaps with one localized spot per true group."""
    rng = np.random.default_rng(RANDOM_SEED)
    synthetic_maps = []
    true_groups = []

    for true_group, (row, col) in enumerate(spots):
        for _ in range(maps_per_group):
            heatmap_grid = rng.uniform(0, noise_max, size=HEATMAP_SHAPE)
            heatmap_grid[row:row + spot_size, col:col + spot_size] += 1
            synthetic_maps.append(heatmap_grid)
            true_groups.append(true_group)

    return np.asarray(synthetic_maps), np.asarray(true_groups)


def analyze_maps(maps, label):
    """Run all 5 SpRAy math steps on one set of 7x7 heatmaps."""
    normalized_maps = normalize_maps(maps, label)
    network = build_knn_network(normalized_maps, label)
    spectrum_values, near_zero_count, cluster_count = compute_laplacian_spectrum(network, label)
    cluster_labels, cluster_sizes, cluster_averages = cluster_maps(
        network, normalized_maps, cluster_count, label
    )
    embedding, same_cluster_share = embed_tsne(network, cluster_labels, label)
    return {
        "label": label,
        "spectrum_values": spectrum_values,
        "near_zero_count": near_zero_count,
        "cluster_count": cluster_count,
        "cluster_labels": cluster_labels,
        "cluster_sizes": cluster_sizes,
        "cluster_averages": cluster_averages,
        "embedding": embedding,
        "same_cluster_share": same_cluster_share,
    }


def compare_heatmaps(maps_a, maps_b):
    """Compare paired 7x7 heatmaps by per-photo correlation and hottest-cell match."""
    maps_a = np.asarray(maps_a)
    maps_b = np.asarray(maps_b)
    assert maps_a.shape == maps_b.shape and maps_a.shape[1:] == HEATMAP_SHAPE

    flat_a = maps_a.reshape(len(maps_a), -1)
    flat_b = maps_b.reshape(len(maps_b), -1)
    if np.any(flat_a.std(axis=1) == 0) or np.any(flat_b.std(axis=1) == 0):
        raise ValueError("Cannot compute correlation for constant or all-zero heatmaps")

    # Per-photo correlation between the two 49-cell maps (1.0 = identical pattern)
    correlations = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(flat_a, flat_b)])
    assert np.all(np.isfinite(correlations))

    # Whether both maps put their single hottest cell in the exact same grid spot
    same_peak = flat_a.argmax(axis=1) == flat_b.argmax(axis=1)
    return correlations, same_peak
