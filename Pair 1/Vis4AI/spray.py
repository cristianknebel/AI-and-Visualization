"""
SpRAy on Grad-CAM heatmaps
"""
"""
toy commits
"""

import numpy as np

heatmaps = (np
            .load("gradcam_output/Austria_Australia/gradcam_Australia_test_000.npy"))
shape = (heatmaps
         .shape)
min = (heatmaps
       .min())
max = (heatmaps
       .max())
print(shape, min, max)
