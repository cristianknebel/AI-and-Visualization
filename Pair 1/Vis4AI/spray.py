"""SpRAy on Grad-CAM heatmaps."""

import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import laplacian
from sklearn.cluster import SpectralClustering
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

from spray_plots import (
    plot_cluster_maps,
    plot_sample_heatmaps,
    plot_spectrum,
    plot_tsne_map,
)

# =============================================================================
# Settings & logging
# =============================================================================
DEBUG = False  # Set to True to show debug messages.
SHOW_SAMPLE = False
SAVE_FIGURES = True
LANGUAGE = "EN"  # "EN" or "DE"
LABEL_INDEX = 0  # 0 = Austria/Österreich, 1 = Australia/Australien
LABEL_SETS = {
    "EN": ("Austria", "Australia"),
    "DE": ("Österreich", "Australien"),
}
HEATMAP_SHAPE = (7, 7)
RANDOM_SEED = 0
SAMPLE_FILENAME = "Australia_test_000.npy"

logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
log = logging.getLogger("spray")
log.setLevel(logging.DEBUG if DEBUG else logging.INFO)  # Only changes this logger.


# =============================================================================
# SpRAy math pipeline (5 small steps)
# =============================================================================
def normalize_maps(maps, label):
    """Drop all-zero maps and scale each 7x7 map so its values sum to 1."""
    maps = np.asarray(maps)
    if maps.ndim != 3 or maps.shape[1:] != HEATMAP_SHAPE:
        raise ValueError(f"{label}: expected maps shaped (n, {HEATMAP_SHAPE}), got {maps.shape}")
    nonempty = maps.sum(axis=(1, 2)) > 0
    empty_count = int((~nonempty).sum())
    if empty_count:
        log.warning(f"excluding {empty_count} all-zero {label} maps before normalization")
        maps = maps[nonempty]

    assert len(maps) > 0
    map_sums = maps.sum(axis=(1, 2), keepdims=True)
    assert np.all(map_sums > 0)
    normalized_maps = maps / map_sums
    assert np.all(np.isfinite(normalized_maps))
    assert np.allclose(normalized_maps.sum(axis=(1, 2)), 1)
    log.info(f"{label}: normalized {len(normalized_maps)} maps to sum 1")
    return normalized_maps


def build_knn_network(normalized_maps, label, n_neighbors=10):
    """Build a symmetric k-nearest-neighbor similarity graph over flattened maps."""
    flat_maps = normalized_maps.reshape(len(normalized_maps), -1)
    links = kneighbors_graph(flat_maps, n_neighbors=n_neighbors)
    network = 0.5 * (links + links.T)
    assert network.shape == (len(flat_maps), len(flat_maps))
    assert (network != network.T).nnz == 0
    assert np.all(np.asarray(network.sum(axis=1)).ravel() > 0)
    assert np.all(network.data >= 0)
    log.info(f"{label}: network {network.shape}, symmetric")
    return network


def compute_laplacian_spectrum(network, label, spectrum_size=10):
    """Compute normalized Laplacian eigenvalues and infer cluster count from largest gap."""
    laplacian_matrix = laplacian(network, normed=True).toarray()
    eigenvalues = np.linalg.eigvalsh(laplacian_matrix)
    assert laplacian_matrix.shape == network.shape
    assert np.allclose(laplacian_matrix, laplacian_matrix.T)
    assert np.all(np.isfinite(eigenvalues))
    assert np.all(eigenvalues >= -1e-10) and np.all(eigenvalues <= 2 + 1e-10)

    near_zero_count = int((eigenvalues < 1e-8).sum())
    spectrum_values = eigenvalues[:spectrum_size]
    assert len(spectrum_values) >= 2
    eigenvalue_gaps = np.diff(spectrum_values)
    largest_gap_index = int(eigenvalue_gaps.argmax())
    cluster_count = largest_gap_index + 1

    log.info(f"{label}: first {spectrum_size} eigenvalues: {spectrum_values.round(3)}")
    log.info(f"{label}: graph components (near-zero eigenvalues): {near_zero_count}")
    log.info(
        f"{label}: largest eigengap: {eigenvalue_gaps[largest_gap_index]:.3f}, "
        f"after eigenvalue {cluster_count}; inferred clusters: {cluster_count}"
    )
    return spectrum_values, eigenvalue_gaps, largest_gap_index, near_zero_count, cluster_count


def cluster_maps(network, normalized_maps, cluster_count, label):
    """Run spectral clustering and compute per-cluster average heatmaps."""
    cluster_model = SpectralClustering(
        n_clusters=cluster_count, affinity="precomputed", random_state=RANDOM_SEED
    )
    cluster_labels = cluster_model.fit_predict(network.toarray())
    assert cluster_labels.shape == (len(normalized_maps),)
    assert np.unique(cluster_labels).size == cluster_count

    cluster_sizes = {int(cid): size for cid, size in Counter(cluster_labels).items()}
    log.info(f"{label}: spectral cluster sizes: {cluster_sizes}")

    cluster_averages = {}
    for cid in range(cluster_count):
        average = normalized_maps[cluster_labels == cid].mean(axis=0)
        assert average.shape == HEATMAP_SHAPE
        cluster_averages[cid] = average
    return cluster_labels, cluster_sizes, cluster_averages


def embed_tsne(network, cluster_labels, label, eps=1e-8):
    """Embed graph distances in 2D with t-SNE and measure same-cluster neighbor share."""
    distances = 1.0 / (network.toarray() + eps)
    np.fill_diagonal(distances, 0.0)
    assert distances.shape == network.shape
    assert np.all(np.isfinite(distances)) and np.allclose(distances, distances.T)

    embedding = TSNE(
        n_components=2,
        metric="precomputed",
        init="random",
        random_state=RANDOM_SEED,
    ).fit_transform(distances)
    assert embedding.shape == (len(cluster_labels), 2) and np.all(np.isfinite(embedding))

    neighbours = NearestNeighbors(n_neighbors=6).fit(embedding).kneighbors(return_distance=False)
    same_cluster_share = (cluster_labels[neighbours] == cluster_labels[:, None]).mean()
    log.info(f"{label}: t-SNE same-cluster neighbours: {same_cluster_share:.3f}")
    return embedding, same_cluster_share


def analyze_maps(maps, label):
    """Run all 5 SpRAy math steps on one set of 7x7 heatmaps (used by test_spray.py)."""
    normalized_maps = normalize_maps(maps, label)
    network = build_knn_network(normalized_maps, label)
    spectrum_values, eigenvalue_gaps, largest_gap_index, near_zero_count, cluster_count = (
        compute_laplacian_spectrum(network, label)
    )
    cluster_labels, cluster_sizes, cluster_averages = cluster_maps(
        network, normalized_maps, cluster_count, label
    )
    embedding, same_cluster_share = embed_tsne(network, cluster_labels, label)
    return {
        "label": label,
        "spectrum_values": spectrum_values,
        "eigenvalue_gaps": eigenvalue_gaps,
        "largest_gap_index": largest_gap_index,
        "near_zero_count": near_zero_count,
        "cluster_count": cluster_count,
        "cluster_labels": cluster_labels,
        "cluster_sizes": cluster_sizes,
        "cluster_averages": cluster_averages,
        "embedding": embedding,
        "same_cluster_share": same_cluster_share,
    }


# =============================================================================
# Script run
# =============================================================================
if __name__ == "__main__":
    # --- 1. Paths & run label ---
    base_dir = Path(__file__).parent if "__file__" in globals() else Path.cwd()
    labels = LABEL_SETS[LANGUAGE]
    heatmap_dir = base_dir / "gradcam_output" / "_".join(labels)
    run_name = f"{LANGUAGE} – {labels[LABEL_INDEX]}"
    file_prefix = f"{LANGUAGE}_{labels[LABEL_INDEX]}"

    # --- 2. Load metadata & heatmaps ---
    sample_heatmaps = np.load(heatmap_dir / f"gradcam_{SAMPLE_FILENAME}")
    log.info(f"one photo: {sample_heatmaps.shape}, values {sample_heatmaps.min()}..{sample_heatmaps.max()}")
    if sample_heatmaps.shape != (2, *HEATMAP_SHAPE) or sample_heatmaps.min() < 0 or sample_heatmaps.max() > 1:
        log.warning(f"one photo: expected (2, {HEATMAP_SHAPE}) with values 0..1")

    if SHOW_SAMPLE:
        plot_sample_heatmaps(sample_heatmaps, labels)

    with open(base_dir / "../AI4Vis/cache_at_au/meta.json", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    countries = Counter(photo["country"] for photo in metadata)
    splits = Counter(photo["split"] for photo in metadata)
    log.info(f"meta: {len(metadata)} photos | countries: {dict(countries)}, splits: {dict(splits)}")

    heatmap_names = [photo["file"].replace(".jpg", ".npy") for photo in metadata]
    heatmaps = np.stack([np.load(heatmap_dir / f"gradcam_{name}") for name in heatmap_names])
    assert heatmaps.shape == (len(metadata), 2, *HEATMAP_SHAPE)
    if np.array_equal(heatmaps[heatmap_names.index(SAMPLE_FILENAME)], sample_heatmaps):
        log.info(f"loading order checked: {SAMPLE_FILENAME} matches the one photo")
    else:
        log.warning(f"loading order: {SAMPLE_FILENAME} does not match the one photo")

    # --- 3. Run SpRAy pipeline sequentially ---
    normalized_maps = normalize_maps(heatmaps[:, LABEL_INDEX], run_name)
    network = build_knn_network(normalized_maps, run_name)
    spectrum_values, eigenvalue_gaps, largest_gap_index, near_zero_count, cluster_count = (
        compute_laplacian_spectrum(network, run_name)
    )
    if near_zero_count > 1:
        log.warning(f"{run_name}: graph has {near_zero_count} components; check for isolated maps")
    cluster_labels, cluster_sizes, cluster_averages = cluster_maps(
        network, normalized_maps, cluster_count, run_name
    )
    embedding, same_cluster_share = embed_tsne(network, cluster_labels, run_name)

    # --- 4. Plot & save ---
    fig_spectrum = plot_spectrum(
        run_name, spectrum_values, eigenvalue_gaps, largest_gap_index, cluster_count
    )
    fig_maps = plot_cluster_maps(run_name, cluster_averages, cluster_sizes)
    fig_tsne = plot_tsne_map(run_name, embedding, cluster_labels)

    if SAVE_FIGURES:
        figures_dir = base_dir / "figures"
        figures_dir.mkdir(exist_ok=True)
        fig_spectrum.savefig(figures_dir / f"{file_prefix}_spectrum.png", dpi=150, bbox_inches="tight")
        fig_maps.savefig(figures_dir / f"{file_prefix}_cluster_maps.png", dpi=150, bbox_inches="tight")
        fig_tsne.savefig(figures_dir / f"{file_prefix}_tsne.png", dpi=150, bbox_inches="tight")
        log.info(f"saved figures to {figures_dir} with prefix {file_prefix}")

    plt.show()
