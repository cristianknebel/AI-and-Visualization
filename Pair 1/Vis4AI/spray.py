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
