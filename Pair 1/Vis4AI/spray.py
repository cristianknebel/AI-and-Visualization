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
    compare_heatmaps,
    compute_laplacian_spectrum,
    embed_tsne,
    make_synthetic_maps,
    normalize_maps,
)
from spray_plots import (
    plot_cluster_maps,
    plot_comparison,
    plot_flip_avg_maps,
    plot_flip_example,
    plot_spectrum,
    plot_tsne_map,
)

# =============================================================================
# Settings & logging
# =============================================================================
SAVE_FIGURES = True
MAKE_EXPECTED_VS_ACTUAL = True
MAKE_EN_VS_DE = True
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

    # --- 5. Expected vs. actual & EN vs. DE comparisons ---
    if MAKE_EXPECTED_VS_ACTUAL or MAKE_EN_VS_DE:
        en_dir = base_dir / "gradcam_output" / "_".join(LABEL_SETS["EN"])
        de_dir = base_dir / "gradcam_output" / "_".join(LABEL_SETS["DE"])
        en_maps = np.stack([np.load(en_dir / f"gradcam_{Path(p['file']).stem}.npy") for p in metadata])
        de_maps = np.stack([np.load(de_dir / f"gradcam_{Path(p['file']).stem}.npy") for p in metadata])

        if MAKE_EXPECTED_VS_ACTUAL:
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

        if MAKE_EN_VS_DE:
            with open(base_dir / "../AI4Vis/cache_at_au/predictions.json", encoding="utf-8") as pred_file:
                predictions = json.load(pred_file)
            en_probabilities = np.array([p["sets"]["EN: Austria / Australia"] for p in predictions])
            de_probabilities = np.array([p["sets"]["DE: Österreich / Australien"] for p in predictions])

            # Photos whose predicted country changed when switching from English to German
            flips = en_probabilities.argmax(axis=1) != de_probabilities.argmax(axis=1)
            is_austria = np.array([p["country"] == "Austria" for p in metadata])
            austria_flips = flips & is_austria
            australia_flips = flips & (~is_austria)

            austria_correlations, austria_same_peak = compare_heatmaps(en_maps[:, 0], de_maps[:, 0])
            australia_correlations, australia_same_peak = compare_heatmaps(en_maps[:, 1], de_maps[:, 1])
            log.info(
                f"EN->DE flips: {flips.sum()} total "
                f"({austria_flips.sum()} Austrian EN right->DE wrong, "
                f"{australia_flips.sum()} Australian EN wrong->DE right)"
            )
            log.info(
                f"Austria flips ↓ (n={austria_flips.sum()}): "
                f"median correlation={np.median(austria_correlations[austria_flips]):.3f}, "
                f"same peak={austria_same_peak[austria_flips].mean():.1%}"
            )
            log.info(
                f"Australia flips ↑ (n={australia_flips.sum()}): "
                f"median correlation={np.median(australia_correlations[australia_flips]):.3f}, "
                f"same peak={australia_same_peak[australia_flips].mean():.1%}"
            )

            # Pick the photo with the largest probability drop (Austria -> Österreich)
            austria_flip_indices = np.flatnonzero(austria_flips)
            austria_drops = en_probabilities[austria_flips, 0] - de_probabilities[austria_flips, 0]
            austria_example_index = int(austria_flip_indices[np.argmax(austria_drops)])

            # Pick the photo with the largest probability gain (Australia -> Australien)
            australia_flip_indices = np.flatnonzero(australia_flips)
            australia_gains = de_probabilities[australia_flips, 1] - en_probabilities[australia_flips, 1]
            australia_example_index = int(australia_flip_indices[np.argmax(australia_gains)])

            austria_stem = Path(metadata[austria_example_index]["file"]).stem
            australia_stem = Path(metadata[australia_example_index]["file"]).stem

            fig_austria_example = plot_flip_example(
                en_dir / f"gradcam_{austria_stem}.png",
                de_dir / f"gradcam_{austria_stem}.png",
                f"Austria flip ↓ (EN right → DE wrong): 1 of {austria_flips.sum()} photos",
            )
            fig_australia_example = plot_flip_example(
                en_dir / f"gradcam_{australia_stem}.png",
                de_dir / f"gradcam_{australia_stem}.png",
                f"Australia flip ↑ (EN wrong → DE right): 1 of {australia_flips.sum()} photos",
            )

            # Average normalized 7x7 heatmaps across all flips in each direction
            fig_austria_avg = plot_flip_avg_maps(
                normalize_maps(en_maps[austria_flips, 0], "EN – Austria flips").mean(axis=0),
                normalize_maps(de_maps[austria_flips, 0], "DE – Österreich flips").mean(axis=0),
                "EN – Austria (avg)",
                "DE – Österreich (avg)",
                f"Austria flips ↓ (EN right → DE wrong, n={austria_flips.sum()}): avg 7×7 heatmaps",
            )
            fig_australia_avg = plot_flip_avg_maps(
                normalize_maps(en_maps[australia_flips, 1], "EN – Australia flips").mean(axis=0),
                normalize_maps(de_maps[australia_flips, 1], "DE – Australien flips").mean(axis=0),
                "EN – Australia (avg)",
                "DE – Australien (avg)",
                f"Australia flips ↑ (EN wrong → DE right, n={australia_flips.sum()}): avg 7×7 heatmaps",
            )

            if SAVE_FIGURES:
                fig_austria_example.savefig(figures_dir / "en_vs_de_austria_flip_example.png", dpi=150, bbox_inches="tight")
                fig_australia_example.savefig(figures_dir / "en_vs_de_australia_flip_example.png", dpi=150, bbox_inches="tight")
                fig_austria_avg.savefig(figures_dir / "en_vs_de_austria_flips_avg.png", dpi=150, bbox_inches="tight")
                fig_australia_avg.savefig(figures_dir / "en_vs_de_australia_flips_avg.png", dpi=150, bbox_inches="tight")
                log.info(f"saved EN vs. DE flip figures to {figures_dir}")

    plt.show()
