"""
SpRAy on Grad-CAM heatmaps
"""
"""
toy commits
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from collections import Counter
from pathlib import Path

one_photo = (np
             .load("gradcam_output/Austria_Australia/gradcam_Australia_test_000.npy"))
shape = (one_photo
         .shape)
lowest = (one_photo
          .min())
highest = (one_photo
           .max())
print(shape, lowest, highest)
'''
gradcam_Australia_test_000
'''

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
print(Counter([photo["country"] for photo in meta]))   # Austria 250, Australia 250
print(Counter([photo["split"] for photo in meta]))     # train 300, test 200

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

'''
fake heatmaps
'''
rng = np.random.default_rng(0)
rng.uniform(0, 0.1, size=(7, 7))

spots = [(0, 0), (2, 2), (4, 4)]          # top-left corner of each group's 3 × 3 spot
fake, truth = [], []
for group, (row, col) in enumerate(spots):  # g = 0, 1, 2; (r, c) = that group's corner
    for _ in range(30): # 30 maps per group; _ = "counter not needed"
        # spot at [row:row+3, col:col+3]; truth gets `group`
        truth.append(group)
        grid =  rng.uniform(0, 0.1, size=(7, 7))
        print(f"map {len(truth) - 1:2d} | group {group} | corner ({row}, {col}) | noise {grid.min():.3f}..{grid.max():.3f}")   # DEBUG
        if len(truth) % 30 == 1:   # DEBUG: show the first map of each group in full
            print(grid.round(2))
        heat_grid = grid.copy()
        heat_grid[row:row + 3, col:col + 3] += 1
        fake.append(heat_grid)
        print("   heat_grid:", heat_grid.shape, f"{heat_grid.min():.3f}..{heat_grid.max():.3f}")   # DEBUG

fake = np.array(fake)
print(fake.shape)


fake_sum = fake.sum(axis= (1,2), keepdims=True)
fake_norm = fake / fake_sum
print(np.allclose(fake_norm.sum(axis=(1, 2)), 1))
print(fake_norm.shape)