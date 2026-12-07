"""SpRAy on Grad-CAM heatmaps — sequential runner script."""

import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from spray_math import (
    HEATMAP_SHAPE,
    RANDOM_SEED,
    analyze_maps,
    build_knn_network,
    cluster_maps,
    compute_laplacian_spectrum,
    embed_tsne,
    normalize_maps,
)
from spray_plots import (
    plot_cluster_maps,
    plot_sample_heatmaps,
    plot_spectrum,
    plot_tsne_map,
)

# =============================================================================
# Settings & logging
# =============================================================================
DEBUG = False
SHOW_SAMPLE = False
SAVE_FIGURES = True
LANGUAGE = "EN"  # "EN" or "DE"
LABEL_INDEX = 0  # 0 = Austria/Österreich, 1 = Australia/Australien
LABEL_SETS = {
    "EN": ("Austria", "Australia"),
    "DE": ("Österreich", "Australien"),
}

logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
log = logging.getLogger("spray")
log.setLevel(logging.DEBUG if DEBUG else logging.INFO)


# =============================================================================
# Script run
# =============================================================================
if __name__ == "__main__":
    # --- 1. Paths & run label ---
    base_dir = Path(__file__).parent if "__file__" in globals() else Path.cwd()
    labels = LABEL_SETS[LANGUAGE]
    heatmap_dir = base_dir / "gradcam_output" / "_".join(labels)
    run_name = f"{LANGUAGE} – {labels[LABEL_INDEX]}"
    file_prefix = f"{LANGUAGE}_{labels[LABEL_INDEX]}"

    # --- 2. Load metadata & heatmaps ---
    with open(base_dir / "../AI4Vis/cache_at_au/meta.json", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    countries = Counter(photo["country"] for photo in metadata)
    splits = Counter(photo["split"] for photo in metadata)
    log.info(f"meta: {len(metadata)} photos | countries: {dict(countries)}, splits: {dict(splits)}")

    heatmap_names = [photo["file"].replace(".jpg", ".npy") for photo in metadata]
    heatmaps = np.stack([np.load(heatmap_dir / f"gradcam_{name}") for name in heatmap_names])
    assert heatmaps.shape == (len(metadata), 2, *HEATMAP_SHAPE)

    if SHOW_SAMPLE:
        plot_sample_heatmaps(heatmaps[0], labels)

    # --- 3. Run SpRAy pipeline sequentially ---
    normalized_maps = normalize_maps(heatmaps[:, LABEL_INDEX], run_name)
    network = build_knn_network(normalized_maps, run_name)
    spectrum_values, near_zero_count, cluster_count = compute_laplacian_spectrum(network, run_name)
    if near_zero_count > 1:
        log.warning(f"{run_name}: graph has {near_zero_count} components; check for isolated maps")
    cluster_labels, cluster_sizes, cluster_averages = cluster_maps(
        network, normalized_maps, cluster_count, run_name
    )
    embedding, same_cluster_share = embed_tsne(network, cluster_labels, run_name)

    # --- 4. Plot & save ---
    fig_spectrum = plot_spectrum(run_name, spectrum_values, cluster_count)
    fig_maps = plot_cluster_maps(run_name, cluster_averages, cluster_sizes)
    fig_tsne = plot_tsne_map(run_name, embedding, cluster_labels)

    if SAVE_FIGURES:
        figures_dir = base_dir / "figures"
        figures_dir.mkdir(exist_ok=True)
        fig_spectrum.savefig(figures_dir / f"{file_prefix}_spectrum.png", dpi=150, bbox_inches="tight")
        fig_maps.savefig(figures_dir / f"{file_prefix}_cluster_maps.png", dpi=150, bbox_inches="tight")
        fig_tsne.savefig(figures_dir / f"{file_prefix}_tsne.png", dpi=150, bbox_inches="tight")
        log.info(f"saved figures to {figures_dir} with prefix {file_prefix}")

    plt.show()
