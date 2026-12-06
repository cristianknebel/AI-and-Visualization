"""
SpRAy on Grad-CAM heatmaps
"""

import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import laplacian
from sklearn.cluster import SpectralClustering

# Settings
DEBUG = True  # Set to False to hide debug messages.

logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
log = logging.getLogger("spray")
log.setLevel(logging.DEBUG if DEBUG else logging.INFO)  # Only changes this logger.

sample_heatmaps = np.load("gradcam_output/Austria_Australia/gradcam_Australia_test_000.npy")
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

fig, axes = plt.subplots(1, 2)
axes[0].imshow(austria_map, cmap="jet")
image = axes[1].imshow(australia_map, cmap="jet")
axes[0].set_title("Austria")
axes[1].set_title("Australia")
fig.colorbar(image, ax=axes)

plt.show()

with open("../AI4Vis/cache_at_au/meta.json", encoding="utf-8") as metadata_file:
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

heatmap_dir = Path("gradcam_output/Austria_Australia")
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
rng = np.random.default_rng(0)

spots = [(0, 0), (2, 2), (4, 4)]  # top-left corner of each spot
maps_per_group = 30
heatmap_shape = (7, 7)
synthetic_maps, group_labels = [], []
for group, (row, col) in enumerate(spots):
    for _ in range(maps_per_group):
        group_labels.append(group)
        grid = rng.uniform(0, 0.1, size=heatmap_shape)
        heat_grid = grid.copy()
        heat_grid[row:row + 3, col:col + 3] += 1
        log.debug(
            f"fake map {len(synthetic_maps):2d} | group {group} | spot at ({row}, {col}) | "
            f"values {heat_grid.min():.3f}..{heat_grid.max():.3f}"
        )
        # The chosen 3x3 spot should contain the added signal.
        assert np.all(heat_grid[row:row + 3, col:col + 3] >= 1)
        synthetic_maps.append(heat_grid)

synthetic_maps = np.array(synthetic_maps)
# The maps should match the expected count and grid size.
assert synthetic_maps.shape == (len(spots) * maps_per_group, *heatmap_shape)
# There should be one label for every generated map.
assert len(group_labels) == len(synthetic_maps)
# Each group should have the requested number of maps.
assert Counter(group_labels) == {group: maps_per_group for group in range(len(spots))}
# Generated map values should be finite.
assert np.all(np.isfinite(synthetic_maps))
log.info(
    f"fake maps: {synthetic_maps.shape}, "
    f"values {synthetic_maps.min():.2f}..{synthetic_maps.max():.2f}"
)
log.debug(f"first fake map:\n{synthetic_maps[0].round(2)}")

# normalize heatmaps
map_sums = synthetic_maps.sum(axis=(1, 2), keepdims=True)
normalized_maps = synthetic_maps / map_sums
# Normalizing should not produce invalid values.
assert np.all(np.isfinite(normalized_maps))
# Every normalized map should have a total value of 1.
assert np.allclose(normalized_maps.sum(axis=(1, 2)), 1)
log.info("normalized maps sum to 1")
log.debug(f"first 5 sums before: {map_sums.ravel()[:5].round(3)}")

# flatten heatmaps
flat_maps = normalized_maps.reshape(len(normalized_maps), -1)
log.info(f"flat maps: {flat_maps.shape}")

# k-nearest neighbors
links = kneighbors_graph(flat_maps, n_neighbors=10)
log.debug(
    f"links per row before two-way: "
    f"{sorted(set(np.asarray(links.sum(axis=1)).ravel()))}"
)
network = 0.5 * (links + links.T)
# The graph should have one row and column per map.
assert network.shape == (len(flat_maps), len(flat_maps))
# Averaging with its transpose should make the graph symmetric.
assert (network != network.T).nnz == 0
log.info(f"network: {network.shape}, symmetric")
log.debug(f"values in the network: {np.unique(network.toarray())}")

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
log.info(f"first 10 normalized Laplacian eigenvalues: {laplacian_eigenvalues[:10].round(3)}")
log.info(
    f"normalized Laplacian eigenvalue range: "
    f"{laplacian_eigenvalues.min():.3f}..{laplacian_eigenvalues.max():.3f}"
)
near_zero_count = int((laplacian_eigenvalues < 1e-8).sum())
spectrum_values = laplacian_eigenvalues[:10]
# At least two values are needed to measure an eigengap.
assert len(spectrum_values) >= 2
eigenvalue_gaps = np.diff(spectrum_values)
largest_gap_index = int(eigenvalue_gaps.argmax())
cluster_count = largest_gap_index + 1
before_gap_x = largest_gap_index + 1
after_gap_x = largest_gap_index + 2
gap_x = largest_gap_index + 1.5
log.info(f"graph components (near-zero eigenvalues): {near_zero_count}")
log.info(
    f"largest eigengap: {eigenvalue_gaps[largest_gap_index]:.3f}, "
    f"after eigenvalue {before_gap_x}; inferred groups: {cluster_count}"
)
if near_zero_count > 1:
    log.warning(
        f"graph has {near_zero_count} connected components; "
        f"fake data expects {len(spots)}, and real data should be checked for isolated maps"
    )
elif near_zero_count != len(spots):
    log.warning(
        f"fake data: expected {len(spots)} near-zero eigenvalues, got {near_zero_count}"
    )

# spectral clustering
cluster_model = SpectralClustering(
    n_clusters=cluster_count, affinity="precomputed", random_state=0
)
cluster_labels = cluster_model.fit_predict(network.toarray())
# Each map should receive one cluster label.
assert cluster_labels.shape == (len(flat_maps),)
# Clustering should produce all requested groups.
assert np.unique(cluster_labels).size == cluster_count
cluster_sizes = {int(group): size for group, size in Counter(cluster_labels).items()}
group_cluster_counts = Counter(
    (truth_group, int(cluster))
    for truth_group, cluster in zip(group_labels, cluster_labels)
)
# Each true group should map to exactly one predicted cluster.
assert len(group_cluster_counts) == cluster_count
# Each true-group/cluster pair should contain a full group's maps.
assert all(size == maps_per_group for size in group_cluster_counts.values())
log.info(f"spectral cluster sizes: {cluster_sizes}")
log.info(f"truth/cluster counts: {dict(group_cluster_counts)}")

# average normalized maps by cluster
cluster_averages = {}
for group in range(cluster_count):
    group_maps = normalized_maps[cluster_labels == group]
    cluster_average = group_maps.mean(axis=0)
    # The average should keep the original heatmap dimensions.
    assert cluster_average.shape == heatmap_shape
    log.info(
        f"cluster {group} average: shape {cluster_average.shape}, "
        f"max {cluster_average.max():.3f}"
    )
    cluster_averages[group] = cluster_average

# B6: spectrum
fig_spectrum, spectrum_ax = plt.subplots(figsize=(8, 4))
spectrum_indices = np.arange(1, len(spectrum_values) + 1)
# The plot should have one index for each finite eigenvalue.
assert spectrum_indices.shape == spectrum_values.shape
assert np.all(np.isfinite(spectrum_values))
# The selected gap should sit between two plotted eigenvalues.
assert 0 <= largest_gap_index < len(spectrum_values) - 1
assert cluster_count == largest_gap_index + 1
spectrum_ax.plot(spectrum_indices, spectrum_values, "o-")
before_gap_y = spectrum_values[largest_gap_index]
after_gap_y = spectrum_values[largest_gap_index + 1]
spectrum_ax.plot(
    [before_gap_x, after_gap_x],
    [before_gap_y, after_gap_y],
    "o",
    color="tab:red",
    zorder=3,
)
zero_count = largest_gap_index + 1
spectrum_ax.annotate(
    "",
    xy=(zero_count, 0.03),
    xytext=(1, 0.03),
    arrowprops={"arrowstyle": "<->", "color": "tab:blue"},
)
spectrum_ax.text(
    (zero_count + 1) / 2,
    0.06,
    f"{zero_count} eigenvalues ≈ 0\n"
    f"→ {zero_count} groups",
    ha="center",
    color="tab:blue",
)
spectrum_ax.axvline(gap_x, color="gray", linestyle="--")
spectrum_ax.annotate(
    "",
    xy=(after_gap_x, after_gap_y),
    xytext=(before_gap_x, before_gap_y),
    arrowprops={"arrowstyle": "<->", "color": "tab:red"},
)
spectrum_ax.text(
    gap_x + 0.15,
    (before_gap_y + after_gap_y) / 2,
    f"gap = {eigenvalue_gaps[largest_gap_index]:.3f}",
    va="center",
    color="tab:red",
)
spectrum_ax.set_title("B6. Normalized Laplacian spectrum")
spectrum_ax.set_xlabel("Eigenvalue index (1-based)")
spectrum_ax.set_ylabel("Eigenvalue")
spectrum_ax.set_xticks(spectrum_indices)
spectrum_ax.grid(alpha=0.25)
fig_spectrum.tight_layout()
log.info(
    f"B6 spectrum figure: {len(spectrum_values)} eigenvalues, "
    f"gap marked between {before_gap_x} and {after_gap_x}"
)

plt.show()