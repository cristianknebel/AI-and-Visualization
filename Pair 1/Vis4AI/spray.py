"""Run SpRAy on Grad-CAM heatmaps."""

import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from spray_math import (
    HEATMAP_SHAPE,
    analyze_maps,
    build_knn_network,
    cluster_maps,
    compute_laplacian_spectrum,
    embed_tsne,
    make_synthetic_maps,
    normalize_maps,
)
from spray_plots import plot_cluster_maps, plot_comparison, plot_spectrum, plot_tsne_map

# =============================================================================
# Settings & logging
# =============================================================================
SAVE_FIGURES = True
MAKE_EXPECTED_VS_ACTUAL = True
LANGUAGE = "EN"  # "EN" or "DE"
LABEL_INDEX = 0  # 0 = Austria/Österreich, 1 = Australia/Australien
LABEL_SETS = {
    "EN": ("Austria", "Australia"),
    "DE": ("Österreich", "Australien"),
}

logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
log = logging.getLogger("spray")
log.setLevel(logging.INFO)


# =============================================================================
# Script run
# =============================================================================
if __name__ == "__main__":
    # --- 1. Paths & run label ---
    base_dir = Path(__file__).parent
    figures_dir = base_dir / "figures"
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

    heatmaps = np.stack(
        [np.load(heatmap_dir / f"gradcam_{Path(photo['file']).stem}.npy") for photo in metadata]
    )
    assert heatmaps.shape == (len(metadata), 2, *HEATMAP_SHAPE)

    # --- 3. Run SpRAy pipeline sequentially ---
    normalized_maps = normalize_maps(heatmaps[:, LABEL_INDEX], run_name)
    network = build_knn_network(normalized_maps, run_name)
    spectrum_values, near_zero_count, cluster_count = compute_laplacian_spectrum(network, run_name)
    if near_zero_count > 1:
        log.warning(f"{run_name}: graph has {near_zero_count} components; check for isolated maps")
    cluster_labels, cluster_sizes, cluster_averages = cluster_maps(
        network, normalized_maps, cluster_count, run_name
    )
    embedding, _ = embed_tsne(network, cluster_labels, run_name)

    # --- 4. Plot & save ---
    fig_spectrum = plot_spectrum(run_name, spectrum_values, cluster_count)
    fig_maps = plot_cluster_maps(run_name, cluster_averages, cluster_sizes)
    fig_tsne = plot_tsne_map(run_name, embedding, cluster_labels)

    if SAVE_FIGURES:
        figures_dir.mkdir(exist_ok=True)
        fig_spectrum.savefig(figures_dir / f"{file_prefix}_spectrum.png", dpi=150, bbox_inches="tight")
        fig_maps.savefig(figures_dir / f"{file_prefix}_cluster_maps.png", dpi=150, bbox_inches="tight")
        fig_tsne.savefig(figures_dir / f"{file_prefix}_tsne.png", dpi=150, bbox_inches="tight")
        log.info(f"saved figures to {figures_dir} with prefix {file_prefix}")

    # --- 5. Expected vs. actual comparison ---
    if MAKE_EXPECTED_VS_ACTUAL:
        en_dir = base_dir / "gradcam_output" / "_".join(LABEL_SETS["EN"])
        de_dir = base_dir / "gradcam_output" / "_".join(LABEL_SETS["DE"])
        en_maps = np.stack([np.load(en_dir / f"gradcam_{Path(p['file']).stem}.npy") for p in metadata])
        de_maps = np.stack([np.load(de_dir / f"gradcam_{Path(p['file']).stem}.npy") for p in metadata])
        synthetic_maps, _ = make_synthetic_maps()
        fig_comparison = plot_comparison([
            analyze_maps(synthetic_maps, "Expected (Synthetic)"),
            analyze_maps(en_maps[:, 0], "EN – Austria"),
            analyze_maps(de_maps[:, 0], "DE – Österreich"),
        ])
        if SAVE_FIGURES:
            out_path = figures_dir / "spray_expected_vs_actual.png"
            fig_comparison.savefig(out_path, dpi=150, bbox_inches="tight")
            log.info(f"saved comparison figure to {out_path}")

    plt.show()
