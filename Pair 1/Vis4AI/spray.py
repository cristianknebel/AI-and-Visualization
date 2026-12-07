"""
SpRAy on Grad-CAM heatmaps
"""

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

# Settings
DEBUG = False  # Set to True to show debug messages.
SHOW_SAMPLE = False
USE_FAKE_DATA = True
SAVE_FIGURES = True
HEATMAP_SHAPE = (7, 7)
RANDOM_SEED = 0
LANGUAGE = "EN"  # "EN" or "DE"
LABEL_INDEX = 0  # 0 = Austria/Österreich, 1 = Australia/Australien
LABEL_SETS = {
    "EN": ("Austria", "Australia"),
    "DE": ("Österreich", "Australien"),
}
HEATMAP_SHAPE = (7, 7)
RANDOM_SEED = 0

logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
log = logging.getLogger("spray")
log.setLevel(logging.DEBUG if DEBUG else logging.INFO)  # Only changes this logger.

base_dir = Path(__file__).parent if "__file__" in globals() else Path.cwd()
labels = LABEL_SETS[LANGUAGE]
heatmap_dir = base_dir / "gradcam_output" / "_".join(labels)
sample_heatmaps = np.load(heatmap_dir / "gradcam_Australia_test_000.npy")
sample_shape = sample_heatmaps.shape
min_value = sample_heatmaps.min()
max_value = sample_heatmaps.max()
log.info(f"one photo: {sample_shape}, values {min_value}..{max_value}")
if sample_shape != (2, 7, 7) or min_value < 0 or max_value > 1:
    log.warning(
        f"one photo: expected (2, 7, 7) with values 0..1, got {sample_shape}, "
        f"{min_value}..{max_value}"
    )

austria_map = sample_heatmaps[0]
australia_map = sample_heatmaps[1]

if SHOW_SAMPLE:
    fig, axes = plt.subplots(1, 2)
    axes[0].imshow(austria_map, cmap="jet")
    image = axes[1].imshow(australia_map, cmap="jet")
    axes[0].set_title(labels[0])
    axes[1].set_title(labels[1])
    fig.colorbar(image, ax=axes)
    plt.show()

with open(base_dir / "../AI4Vis/cache_at_au/meta.json", encoding="utf-8") as metadata_file:
    metadata = json.load(metadata_file)
log.info(f"meta: {len(metadata)} photos")
log.debug(f"first entry: {metadata[0]}")
countries = Counter(photo["country"] for photo in metadata)
splits = Counter(photo["split"] for photo in metadata)
log.info(f"countries: {dict(countries)}, splits: {dict(splits)}")
if (
    len(metadata) != 500
    or countries != {"Austria": 250, "Australia": 250}
    or splits != {"train": 300, "test": 200}
):
    log.warning("meta: expected 500 photos, 250 per country, 300 train / 200 test")


heatmap_names = [photo["file"].replace(".jpg", ".npy") for photo in metadata]
heatmaps = np.stack(
    [np.load(heatmap_dir / f"gradcam_{name}") for name in heatmap_names]
)
log.info(
    f"all maps: {heatmaps.shape}, "
    f"values {heatmaps.min():.2f}..{heatmaps.max():.2f}"
)
# There should be one heatmap file per photo.
assert heatmaps.shape[0] == len(metadata)
if heatmaps.shape[1:] != (2, 7, 7):
    log.warning(f"maps: expected (2, 7, 7) per photo, got {heatmaps.shape[1:]}")
empty = int((heatmaps.max(axis=(2, 3)) == 0).sum())
if empty:
    log.warning(f"{empty} maps are all zero: normalizing them would divide by 0")

sample_index = heatmap_names.index("Australia_test_000.npy")
if np.array_equal(heatmaps[sample_index], sample_heatmaps):
    log.info("loading order checked: Australia_test_000 matches the one photo")
else:
    log.warning("loading order: Australia_test_000 does not match the one photo")

austria_maps = heatmaps[:, 0]
australia_maps = heatmaps[:, 1]
log.info(
    f"austria_maps: {austria_maps.shape}, "
    f"australia_maps: {australia_maps.shape}"
)

# fake heatmaps
rng = np.random.default_rng(RANDOM_SEED)

spots = [(0, 0), (2, 2), (4, 4)]  # top-left corner of each spot
maps_per_group = 30
synthetic_maps, true_groups = [], []
for true_group, (row, col) in enumerate(spots):
    for _ in range(maps_per_group):
        true_groups.append(true_group)
        grid = rng.uniform(0, 0.1, size=HEATMAP_SHAPE)
        heat_grid = grid.copy()
        heat_grid[row:row + 3, col:col + 3] += 1
        log.debug(
            f"fake map {len(synthetic_maps):2d} | true group {true_group} | "
            f"spot at ({row}, {col}) | "
            f"values {heat_grid.min():.3f}..{heat_grid.max():.3f}"
        )
        # The chosen 3x3 spot should contain the added signal.
        assert np.all(heat_grid[row:row + 3, col:col + 3] >= 1)
        synthetic_maps.append(heat_grid)

synthetic_maps = np.array(synthetic_maps)
# The maps should match the expected count and grid size.
assert synthetic_maps.shape == (len(spots) * maps_per_group, *HEATMAP_SHAPE)
# There should be one label for every generated map.
assert len(true_groups) == len(synthetic_maps)
# Each true group should have the requested number of maps.
assert Counter(true_groups) == {true_group: maps_per_group for true_group in range(len(spots))}
# Generated map values should be finite.
assert np.all(np.isfinite(synthetic_maps))
log.info(
    f"fake maps: {synthetic_maps.shape}, "
    f"values {synthetic_maps.min():.2f}..{synthetic_maps.max():.2f}"
)
log.debug(f"first fake map:\n{synthetic_maps[0].round(2)}")

def analyze_maps(maps, label):
    """Run SpRAy (normalize, k-NN graph, Laplacian, spectral clustering, t-SNE) on one map set."""
    maps = np.asarray(maps)
    if maps.ndim != 3 or maps.shape[1:] != HEATMAP_SHAPE:
        raise ValueError(
            f"{label}: expected maps shaped (n, {HEATMAP_SHAPE}), got {maps.shape}"
        )
    nonempty_maps = maps.sum(axis=(1, 2)) > 0
    empty_map_count = int((~nonempty_maps).sum())
    if empty_map_count:
        log.warning(f"excluding {empty_map_count} all-zero {label} maps before normalization")
        maps = maps[nonempty_maps]

    # Maps should keep their original grid size and contain at least one entry.
    assert maps.shape[1:] == HEATMAP_SHAPE
    assert len(maps) > 0
    map_sums = maps.sum(axis=(1, 2), keepdims=True)
    # Normalizing should not divide by zero or produce invalid values.
    assert np.all(map_sums > 0)
    normalized_maps = maps / map_sums
    # Normalizing should not produce invalid values.
    assert np.all(np.isfinite(normalized_maps))
    # Every normalized map should have a total value of 1.
    assert np.allclose(normalized_maps.sum(axis=(1, 2)), 1)
    log.info(f"{label}: normalized maps sum to 1")
    log.debug(f"{label}: first 5 sums before: {map_sums.ravel()[:5].round(3)}")

    # flatten heatmaps
    flat_maps = normalized_maps.reshape(len(normalized_maps), -1)
    log.info(f"{label}: flat maps: {flat_maps.shape}")

    # k-nearest neighbors
    links = kneighbors_graph(flat_maps, n_neighbors=10)
    log.debug(
        f"{label}: links per row before two-way: "
        f"{sorted(set(np.asarray(links.sum(axis=1)).ravel()))}"
    )
    network = 0.5 * (links + links.T)
    network_array = network.toarray()
    # The graph should have one row and column per map.
    assert network.shape == (len(flat_maps), len(flat_maps))
    # Averaging with its transpose should make the graph symmetric.
    assert (network != network.T).nnz == 0
    log.info(f"{label}: network: {network.shape}, symmetric")
    log.debug(f"{label}: values in the network: {np.unique(network_array)}")

    # normalized Laplacian spectrum
    degrees = np.asarray(network.sum(axis=1)).ravel()
    # Every map should have at least one connection.
    assert np.all(degrees > 0)
    # Similarity weights should not be negative.
    assert np.all(network.data >= 0)

    normalized_laplacian = laplacian(network, normed=True)
    laplacian_matrix = normalized_laplacian.toarray()
    laplacian_eigenvalues = np.linalg.eigvalsh(laplacian_matrix)
    # The Laplacian should have the same size as the graph.
    assert laplacian_matrix.shape == network.shape
    # The Laplacian matrix should be symmetric.
    assert np.allclose(laplacian_matrix, laplacian_matrix.T)
    # There should be one eigenvalue per map.
    assert len(laplacian_eigenvalues) == len(flat_maps)
    # Eigenvalues should be finite numbers.
    assert np.all(np.isfinite(laplacian_eigenvalues))
    # Normalized Laplacian eigenvalues should not be meaningfully below zero.
    assert np.all(laplacian_eigenvalues >= -1e-10)
    # Normalized Laplacian eigenvalues should not be meaningfully above two.
    assert np.all(laplacian_eigenvalues <= 2 + 1e-10)
    log.info(
        f"{label}: first 10 normalized Laplacian eigenvalues: "
        f"{laplacian_eigenvalues[:10].round(3)}"
    )
    log.info(
        f"{label}: normalized Laplacian eigenvalue range: "
        f"{laplacian_eigenvalues.min():.3f}..{laplacian_eigenvalues.max():.3f}"
    )
    near_zero_count = int((laplacian_eigenvalues < 1e-8).sum())
    spectrum_values = laplacian_eigenvalues[:10]
    # At least two values are needed to measure an eigengap.
    assert len(spectrum_values) >= 2
    eigenvalue_gaps = np.diff(spectrum_values)
    largest_gap_index = int(eigenvalue_gaps.argmax())
    cluster_count = largest_gap_index + 1
    log.info(f"{label}: graph components (near-zero eigenvalues): {near_zero_count}")
    log.info(
        f"{label}: largest eigengap: {eigenvalue_gaps[largest_gap_index]:.3f}, "
        f"after eigenvalue {cluster_count}; inferred clusters: {cluster_count}"
    )

    # spectral clustering
    cluster_model = SpectralClustering(
        n_clusters=cluster_count, affinity="precomputed", random_state=RANDOM_SEED
    )
    cluster_labels = cluster_model.fit_predict(network_array)
    # Each map should receive one cluster label.
    assert cluster_labels.shape == (len(flat_maps),)
    # Clustering should produce all requested clusters.
    assert np.unique(cluster_labels).size == cluster_count
    cluster_sizes = {
        int(cluster_id): size for cluster_id, size in Counter(cluster_labels).items()
    }
    log.info(f"{label}: spectral cluster sizes: {cluster_sizes}")

    # average normalized maps by cluster
    cluster_averages = {}
    for cluster_id in range(cluster_count):
        cluster_maps = normalized_maps[cluster_labels == cluster_id]
        cluster_average = cluster_maps.mean(axis=0)
        # The average should keep the original heatmap dimensions.
        assert cluster_average.shape == HEATMAP_SHAPE
        log.info(
            f"{label}: cluster {cluster_id} average: shape {cluster_average.shape}, "
            f"max {cluster_average.max():.3f}"
        )
        cluster_averages[cluster_id] = cluster_average

    # t-SNE embedding on graph distances
    eps = 1e-8
    distances = 1.0 / (network_array + eps)
    np.fill_diagonal(distances, 0.0)
    # The distance table should have one finite, symmetric distance per map pair.
    assert distances.shape == (len(flat_maps), len(flat_maps))
    assert np.all(np.isfinite(distances))
    assert np.allclose(distances, distances.T)

    embedding = TSNE(
        n_components=2,
        metric="precomputed",
        init="random",
        random_state=RANDOM_SEED,
    ).fit_transform(distances)
    # t-SNE should return one finite 2D coordinate per map.
    assert embedding.shape == (len(flat_maps), 2)
    assert np.all(np.isfinite(embedding))

    neighbours = NearestNeighbors(n_neighbors=6).fit(embedding).kneighbors(
        return_distance=False
    )
    same_cluster_share = (cluster_labels[neighbours] == cluster_labels[:, None]).mean()
    log.info(f"{label}: t-SNE same-cluster neighbours: {same_cluster_share:.3f}")

    return {
        "label": label,
        "normalized_maps": normalized_maps,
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


# run SpRAy analysis
file_prefix = "fake" if USE_FAKE_DATA else f"{LANGUAGE}_{labels[LABEL_INDEX]}"
run_name = "Fake data" if USE_FAKE_DATA else f"{LANGUAGE} – {labels[LABEL_INDEX]}"
if USE_FAKE_DATA:
    maps_to_cluster = synthetic_maps
else:
    if heatmaps.shape[1:] != (2, *HEATMAP_SHAPE):
        raise ValueError(
            f"expected real maps shaped (photos, 2, {HEATMAP_SHAPE}), got {heatmaps.shape}"
        )
    maps_to_cluster = heatmaps[:, LABEL_INDEX]
    true_groups = None

result = analyze_maps(maps_to_cluster, run_name)
spectrum_values = result["spectrum_values"]
eigenvalue_gaps = result["eigenvalue_gaps"]
largest_gap_index = result["largest_gap_index"]
near_zero_count = result["near_zero_count"]
cluster_count = result["cluster_count"]
cluster_labels = result["cluster_labels"]
cluster_sizes = result["cluster_sizes"]
cluster_averages = result["cluster_averages"]
embedding = result["embedding"]
same_cluster_share = result["same_cluster_share"]

if USE_FAKE_DATA:
    # The fake maps have one connected component per hotspot group.
    assert near_zero_count == len(spots)
    true_cluster_counts = Counter(
        (int(true_group), int(cluster_id))
        for true_group, cluster_id in zip(true_groups, cluster_labels)
    )
    assert len(true_cluster_counts) == cluster_count
    assert all(size == maps_per_group for size in true_cluster_counts.values())
    assert same_cluster_share >= 0.95
    log.info(f"true-group/cluster counts: {dict(true_cluster_counts)}")
elif near_zero_count > 1:
    log.warning(
        f"real-map graph has {near_zero_count} connected components; check for isolated maps"
    )


# Spectrum
fig_spectrum, spectrum_ax = plt.subplots(figsize=(8, 4))
# The paper counts eigenvalues from 1, so use 1-based x positions here.
spectrum_indices = np.arange(1, len(spectrum_values) + 1)
# The plot should have one index for each finite eigenvalue.
assert spectrum_indices.shape == spectrum_values.shape
assert np.all(np.isfinite(spectrum_values))
# The selected gap should sit between two plotted eigenvalues.
assert 0 <= largest_gap_index < len(spectrum_values) - 1
spectrum_ax.plot(spectrum_indices, spectrum_values, "o-")
# Mark the two eigenvalues on either side of the largest gap in red.
before_gap_y = spectrum_values[largest_gap_index]
after_gap_y = spectrum_values[largest_gap_index + 1]
spectrum_ax.plot(
    [cluster_count, cluster_count + 1],
    [before_gap_y, after_gap_y],
    "o",
    color="tab:red",
    zorder=3,
)
# The label counts eigenvalues before the largest gap, not near-zero values.
spectrum_range = max(float(np.ptp(spectrum_values)), np.finfo(float).eps)
annotation_offset = spectrum_range * 0.16
before_gap_values = spectrum_values[:cluster_count]
annotation_arrow_y = float(before_gap_values.max()) + annotation_offset
eigenvalue_word = "eigenvalue" if cluster_count == 1 else "eigenvalues"
cluster_word = "cluster" if cluster_count == 1 else "clusters"
annotation_label = (
    f"{cluster_count} {eigenvalue_word}\n"
    f"before largest gap\n"
    f"→ {cluster_count} {cluster_word}"
)
if cluster_count > 1:
    spectrum_ax.annotate(
        "",
        xy=(cluster_count, annotation_arrow_y),
        xytext=(1, annotation_arrow_y),
        arrowprops={"arrowstyle": "<->", "color": "tab:blue"},
    )
    spectrum_ax.annotate(
        annotation_label,
        xy=((spectrum_indices[0] + cluster_count) / 2, annotation_arrow_y),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color="tab:blue",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
    )
else:
    spectrum_ax.text(
        0.02,
        0.97,
        annotation_label,
        transform=spectrum_ax.transAxes,
        ha="left",
        va="top",
        color="tab:blue",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
    )
# Show the largest gap between its two eigenvalues.
spectrum_ax.axvline(cluster_count + 0.5, color="gray", linestyle="--")
spectrum_ax.annotate(
    "",
    xy=(cluster_count + 1, after_gap_y),
    xytext=(cluster_count, before_gap_y),
    arrowprops={"arrowstyle": "<->", "color": "tab:red"},
)
spectrum_ax.text(
    cluster_count + 0.65,
    (before_gap_y + after_gap_y) / 2,
    f"gap = {eigenvalue_gaps[largest_gap_index]:.3f}",
    va="center",
    color="tab:red",
)
spectrum_ax.set_title(f"{run_name}: Normalized Laplacian spectrum")
# Label each eigenvalue position so the gap is easy to read.
spectrum_ax.set_xlabel("Eigenvalue index (1-based)")
spectrum_ax.set_ylabel("Eigenvalue")
spectrum_ax.set_xticks(spectrum_indices)
spectrum_ax.grid(alpha=0.25)
spectrum_ax.set_ylim(
    bottom=-annotation_offset / 2,
    top=max(
        float(spectrum_values.max()) + annotation_offset / 2,
        annotation_arrow_y + 2 * annotation_offset,
    ),
)
fig_spectrum.tight_layout()
log.info(
    f"Spectrum figure: {len(spectrum_values)} eigenvalues, "
    f"gap marked between {cluster_count} and {cluster_count + 1}"
)

# Cluster maps
fig_maps, map_axes = plt.subplots(
    1, cluster_count, squeeze=False, figsize=(3.3 * cluster_count, 3), layout="constrained"
)
shared_max = max(average.max() for average in cluster_averages.values())
assert np.isfinite(shared_max) and shared_max > 0
for axis, (cluster_id, cluster_average) in zip(map_axes[0], cluster_averages.items()):
    image = axis.imshow(cluster_average, cmap="jet", vmin=0, vmax=shared_max)
    axis.set_title(f"Cluster {cluster_id} (n={cluster_sizes[cluster_id]})")
    axis.set_xticks([])
    axis.set_yticks([])

colorbar = fig_maps.colorbar(image, ax=list(map_axes[0]))
colorbar.set_label("Share of the map's total heat")
fig_maps.suptitle(f"{run_name}: Cluster-average heatmaps")
log.info(
    f"Cluster maps figure: {cluster_count} clusters, shared color scale 0..{shared_max:.3f}"
)

# t-SNE map
fig_tsne, tsne_ax = plt.subplots(figsize=(7, 6))
points = tsne_ax.scatter(
    embedding[:, 0], embedding[:, 1], c=cluster_labels, cmap="tab10"
)
tsne_ax.set_title(f"{run_name}: t-SNE map")
tsne_ax.set_xlabel("t-SNE 1 (no units)")
tsne_ax.set_ylabel("t-SNE 2 (no units)")
handles, legend_labels = points.legend_elements()
tsne_ax.legend(handles, legend_labels, title="Cluster")
log.info(f"t-SNE figure: {embedding.shape}")

if SAVE_FIGURES:
    figures_dir = base_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    fig_spectrum.savefig(figures_dir / f"{file_prefix}_spectrum.png", dpi=150, bbox_inches="tight")
    fig_maps.savefig(figures_dir / f"{file_prefix}_cluster_maps.png", dpi=150, bbox_inches="tight")
    fig_tsne.savefig(figures_dir / f"{file_prefix}_tsne.png", dpi=150, bbox_inches="tight")
    log.info(f"saved figures to {figures_dir} with prefix {file_prefix}")

plt.show()