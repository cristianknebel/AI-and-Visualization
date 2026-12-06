"""
SpRAy on Grad-CAM heatmaps
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from collections import Counter
from pathlib import Path
from sklearn.neighbors import kneighbors_graph

one_photo = (np
             .load("gradcam_output/Austria_Australia/gradcam_Australia_test_000.npy"))
shape = (one_photo
         .shape)
lowest = (one_photo
          .min())
highest = (one_photo
           .max())
print(shape, lowest, highest)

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
print(len(meta))
print(meta[0])
print(meta[0]["country"])
print(Counter([photo["country"] for photo in meta]))   # 250 each
print(Counter([photo["split"] for photo in meta]))     # 300 train, 200 test

heatmap_dir = Path("gradcam_output/Austria_Australia")
names = [photo['file'].replace('.jpg', '.npy') for photo in meta]
maps = np.stack([np.load(heatmap_dir / f"gradcam_{name}") for name in names])
print(maps.shape)

position = names.index("Australia_test_000.npy")
print(np.array_equal(maps[position], one_photo))

austria_maps = maps[:, 0]
australia_maps = maps[:, 1]
print(austria_maps.shape)
print(australia_maps.shape)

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
        assert np.all(heat_grid[row:row + 3, col:col + 3] >= 1)
        fake.append(heat_grid)

fake = np.array(fake)
assert fake.shape == (len(spots) * maps_per_group, *heatmap_shape)
assert len(truth) == len(fake)
assert Counter(truth) == {group: maps_per_group for group in range(len(spots))}
assert np.all(np.isfinite(fake))
print(f"fake maps: {fake.shape}, values {fake.min():.2f}..{fake.max():.2f}")

# normalize heatmaps
fake_sum = fake.sum(axis=(1, 2), keepdims=True)
fake_norm = fake / fake_sum
assert np.all(np.isfinite(fake_norm))
assert np.allclose(fake_norm.sum(axis=(1, 2)), 1)
print("normalized maps sum to 1")

# flatten heatmaps
fake_flat = fake_norm.reshape(len(fake_norm), -1)
print(f"flat maps: {fake_flat.shape}")

# k-nearest neighbors
links = kneighbors_graph(fake_flat, n_neighbors=10)
network = 0.5 * (links + links.T)
assert network.shape == (len(fake_flat), len(fake_flat))
assert (network != network.T).nnz == 0
print(f"network: {network.shape}, symmetric")
