"""
SpRAy on Grad-CAM heatmaps
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from collections import Counter
from pathlib import Path
from sklearn.neighbors import kneighbors_graph
import logging

# Settings
DEBUG = True   # True = also show the step-by-step debug messages

logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
log = logging.getLogger("spray")
log.setLevel(logging.DEBUG if DEBUG else logging.INFO)   # debug only for this script, not for the libraries

one_photo = (np
             .load("gradcam_output/Austria_Australia/gradcam_Australia_test_000.npy"))
shape = (one_photo
         .shape)
lowest = (one_photo
          .min())
highest = (one_photo
           .max())
log.info(f"one photo: {shape}, values {lowest}..{highest}")
if shape != (2, 7, 7) or lowest < 0 or highest > 1:
    log.warning(f"one photo: expected (2, 7, 7) with values 0..1, got {shape}, {lowest}..{highest}")

austria_map = one_photo[0]
australia_map = one_photo[1]

fig, axes = plt.subplots(1, 2)
axes[0].imshow(austria_map, cmap="jet")
image = axes[1].imshow(australia_map, cmap="jet")
axes[0].set_title("Austria")
axes[1].set_title("Australia")
fig.colorbar(image, ax=axes)

plt.show()

meta = json.load(open("../AI4Vis/cache_at_au/meta.json"))
log.info(f"meta: {len(meta)} photos")
log.debug(f"first entry: {meta[0]}")
countries = Counter(photo["country"] for photo in meta)
splits = Counter(photo["split"] for photo in meta)
log.info(f"countries: {dict(countries)}, splits: {dict(splits)}")
if len(meta) != 500 or countries != {"Austria": 250, "Australia": 250} or splits != {"train": 300, "test": 200}:
    log.warning("meta: expected 500 photos, 250 per country, 300 train / 200 test")

heatmap_dir = Path("gradcam_output/Austria_Australia")
names = [photo['file'].replace('.jpg', '.npy') for photo in meta]
maps = np.stack([np.load(heatmap_dir / f"gradcam_{name}") for name in names])
log.info(f"all maps: {maps.shape}, values {maps.min():.2f}..{maps.max():.2f}")
assert maps.shape[0] == len(meta)   # one heatmap file per photo, or the order is broken
if maps.shape[1:] != (2, 7, 7):
    log.warning(f"maps: expected (2, 7, 7) per photo, got {maps.shape[1:]}")
empty = int((maps.max(axis=(2, 3)) == 0).sum())
if empty:
    log.warning(f"{empty} maps are all zero: normalizing them would divide by 0")

position = names.index("Australia_test_000.npy")
if np.array_equal(maps[position], one_photo):
    log.info("loading order checked: Australia_test_000 matches the one photo")
else:
    log.warning("loading order: Australia_test_000 does not match the one photo")

austria_maps = maps[:, 0]
australia_maps = maps[:, 1]
log.info(f"austria_maps: {austria_maps.shape}, australia_maps: {australia_maps.shape}")

# fake heatmaps
rng = np.random.default_rng(0)

spots = [(0, 0), (2, 2), (4, 4)]  # top-left corner of each spot
maps_per_group = 30
heatmap_shape = (7, 7)
fake, truth = [], []
for group, (row, col) in enumerate(spots):
    for _ in range(maps_per_group):
        truth.append(group)
        grid = rng.uniform(0, 0.1, size=heatmap_shape)
        heat_grid = grid.copy()
        heat_grid[row:row + 3, col:col + 3] += 1
        log.debug(f"fake map {len(fake):2d} | group {group} | spot at ({row}, {col}) | values {heat_grid.min():.3f}..{heat_grid.max():.3f}")
        assert np.all(heat_grid[row:row + 3, col:col + 3] >= 1)
        fake.append(heat_grid)

fake = np.array(fake)
assert fake.shape == (len(spots) * maps_per_group, *heatmap_shape)
assert len(truth) == len(fake)
assert Counter(truth) == {group: maps_per_group for group in range(len(spots))}
assert np.all(np.isfinite(fake))
log.info(f"fake maps: {fake.shape}, values {fake.min():.2f}..{fake.max():.2f}")
log.debug(f"first fake map:\n{fake[0].round(2)}")

# normalize heatmaps
fake_sum = fake.sum(axis=(1, 2), keepdims=True)
fake_norm = fake / fake_sum
assert np.all(np.isfinite(fake_norm))
assert np.allclose(fake_norm.sum(axis=(1, 2)), 1)
log.info("normalized maps sum to 1")
log.debug(f"first 5 sums before: {fake_sum.ravel()[:5].round(3)}")

# flatten heatmaps
fake_flat = fake_norm.reshape(len(fake_norm), -1)
log.info(f"flat maps: {fake_flat.shape}")

# k-nearest neighbors
links = kneighbors_graph(fake_flat, n_neighbors=10)
log.debug(f"links per row before two-way: {sorted(set(np.asarray(links.sum(axis=1)).ravel()))}")
network = 0.5 * (links + links.T)
assert network.shape == (len(fake_flat), len(fake_flat))
assert (network != network.T).nnz == 0
log.info(f"network: {network.shape}, symmetric")
log.debug(f"values in the network: {np.unique(network.toarray())}")
