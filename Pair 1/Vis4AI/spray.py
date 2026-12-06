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
assert heatmaps.shape[0] == len(metadata)  # one heatmap file per photo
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
        assert np.all(heat_grid[row:row + 3, col:col + 3] >= 1)
        synthetic_maps.append(heat_grid)

synthetic_maps = np.array(synthetic_maps)
assert synthetic_maps.shape == (len(spots) * maps_per_group, *heatmap_shape)
assert len(group_labels) == len(synthetic_maps)
assert Counter(group_labels) == {group: maps_per_group for group in range(len(spots))}
assert np.all(np.isfinite(synthetic_maps))
log.info(
    f"fake maps: {synthetic_maps.shape}, "
    f"values {synthetic_maps.min():.2f}..{synthetic_maps.max():.2f}"
)
log.debug(f"first fake map:\n{synthetic_maps[0].round(2)}")

# normalize heatmaps
map_sums = synthetic_maps.sum(axis=(1, 2), keepdims=True)
normalized_maps = synthetic_maps / map_sums
assert np.all(np.isfinite(normalized_maps))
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
assert network.shape == (len(flat_maps), len(flat_maps))
assert (network != network.T).nnz == 0
log.info(f"network: {network.shape}, symmetric")
log.debug(f"values in the network: {np.unique(network.toarray())}")

# laplacian
degrees = np.asarray(network.sum(axis=1)).ravel()
assert np.all(degrees > 0)

normalized_laplacian = laplacian(network, normed=True)
laplacian_matrix = normalized_laplacian.toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)
assert laplacian_matrix.shape == network.shape
assert np.allclose(laplacian_matrix, laplacian_matrix.T)
assert np.all(np.isfinite(eigenvalues))
assert np.all(eigenvalues >= -1e-10)
assert np.all(eigenvalues <= 2 + 1e-10)
log.info(f"first 10 normalized Laplacian eigenvalues: {eigenvalues[:10].round(3)}")
log.info(f"normalized Laplacian eigenvalues: {eigenvalues.min():.3f}..{eigenvalues.max():.3f} (always within 0..2)")
zeros = int((eigenvalues < 1e-8).sum())   # one eigenvalue of ~0 per group with no links to the rest
gaps = np.diff(eigenvalues[:10])          # jumps between neighbouring eigenvalues
biggest = int(gaps.argmax())              # the biggest jump comes after this many eigenvalues - 1
log.info(f"eigenvalues of ~0: {zeros} -> {zeros} separate groups")
log.info(f"biggest jump (eigengap): {gaps[biggest]:.3f}, after eigenvalue {biggest + 1} -> {biggest + 1} groups")
if zeros != len(spots):
    log.warning(f"fake data: expected {len(spots)} eigenvalues of ~0, got {zeros}")