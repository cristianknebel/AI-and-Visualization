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

heatmaps = (np
            .load("gradcam_output/Austria_Australia/gradcam_Australia_test_000.npy"))
shape = (heatmaps
         .shape)
min = (heatmaps
       .min())
max = (heatmaps
       .max())
print(shape, min, max)
'''
gradcam_Australia_test_000
'''

aut = heatmaps[0]
aus = heatmaps[1]

fig, axes = plt.subplots(1, 2)
axes[0].imshow(aut, cmap="jet")
im = axes[1].imshow(aus, cmap="jet")
axes[0].set_title("Austria")
axes[1].set_title("Australia")
fig.colorbar(im, ax=axes)

plt.show()

meta = json.load(open("../AI4Vis/cache_at_au/meta.json"))
print(len(meta))
print(meta[0])
print(meta[0]["country"])
print(Counter([m["country"] for m in meta]))   # Austria 250, Australia 250
print(Counter([m["split"] for m in meta]))     # train 300, test 200

base = Path("gradcam_output/Austria_Australia")
names = [m['file'].replace('.jpg', '.npy') for m in meta]
maps = np.stack([np.load(base / f"gradcam_{n}") for n in names])
print(maps.shape)

i = names.index("Australia_test_000.npy")
print(np.array_equal(maps[i], heatmaps))

aut_maps = maps[:, 0]
aus_maps = maps[:, 1]
print(aut_maps.shape)
print(aus_maps.shape)
