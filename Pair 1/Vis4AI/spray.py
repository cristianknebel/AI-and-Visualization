"""
SpRAy on Grad-CAM heatmaps
"""
"""
toy commits
"""

import numpy as np
import matplotlib.pyplot as plt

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