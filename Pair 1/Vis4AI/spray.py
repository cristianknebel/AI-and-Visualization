"""Run SpRAy on Grad-CAM heatmaps and EN vs. DE flip checks."""

import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from spray_math import (
    HEATMAP_SHAPE,
    analyze_maps,
    compare_heatmaps,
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
LABEL_SETS = {"EN": ("Austria", "Australia"), "DE": ("Österreich", "Australien")}

logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")
log = logging.getLogger("spray")


def load_heatmaps(directory, metadata):
    """Load saved (2, 7, 7) Grad-CAM arrays in metadata order."""
    maps = np.stack([np.load(directory / f"gradcam_{Path(p['file']).stem}.npy") for p in metadata])
    assert maps.shape == (len(metadata), 2, *HEATMAP_SHAPE)
    return maps


def save_figure(fig, path):
    """Save a Matplotlib figure when SAVE_FIGURES is enabled."""
    if SAVE_FIGURES:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")


# =============================================================================
# Script run
# =============================================================================
if __name__ == "__main__":
    # --- 1. Paths & metadata ---
    base_dir = Path(__file__).parent
    cache_dir = base_dir / "../AI4Vis/cache_at_au"
    figures_dir = base_dir / "figures"
    label = LABEL_SETS[LANGUAGE][LABEL_INDEX]
    run_name = f"{LANGUAGE} – {label}"
    file_prefix = f"{LANGUAGE}_{label}"

    metadata = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    countries = Counter(photo["country"] for photo in metadata)
    splits = Counter(photo["split"] for photo in metadata)
    log.info(f"meta: {len(metadata)} photos | countries: {dict(countries)}, splits: {dict(splits)}")

    # --- 2. Run SpRAy on one language & label ---
    en_dir = base_dir / "gradcam_output" / "_".join(LABEL_SETS["EN"])
    de_dir = base_dir / "gradcam_output" / "_".join(LABEL_SETS["DE"])
    heatmaps = load_heatmaps(en_dir if LANGUAGE == "EN" else de_dir, metadata)
    result = analyze_maps(heatmaps[:, LABEL_INDEX], run_name)
    if result["near_zero_count"] > 1:
        log.warning(f"{run_name}: graph has {result['near_zero_count']} components; check for isolated maps")

    save_figure(plot_spectrum(run_name, result["spectrum_values"], result["cluster_count"]), figures_dir / f"{file_prefix}_spectrum.png")
    save_figure(plot_cluster_maps(run_name, result["cluster_averages"], result["cluster_sizes"]), figures_dir / f"{file_prefix}_cluster_maps.png")
    save_figure(plot_tsne_map(run_name, result["embedding"], result["cluster_labels"]), figures_dir / f"{file_prefix}_tsne.png")

    # --- 3. Expected vs. actual & EN vs. DE comparisons ---
    if MAKE_EXPECTED_VS_ACTUAL or MAKE_EN_VS_DE:
        # Reuse already-loaded heatmaps instead of reloading from disk
        en_maps = heatmaps if LANGUAGE == "EN" else load_heatmaps(en_dir, metadata)
        de_maps = heatmaps if LANGUAGE == "DE" else load_heatmaps(de_dir, metadata)

        if MAKE_EXPECTED_VS_ACTUAL:
            synthetic_maps, _ = make_synthetic_maps()
            en_result = result if run_name == "EN – Austria" else analyze_maps(en_maps[:, 0], "EN – Austria")
            de_result = result if run_name == "DE – Österreich" else analyze_maps(de_maps[:, 0], "DE – Österreich")
            fig_comparison = plot_comparison([
                analyze_maps(synthetic_maps, "Expected (Synthetic)"),
                en_result,
                de_result,
            ])
            save_figure(fig_comparison, figures_dir / "spray_expected_vs_actual.png")

        if MAKE_EN_VS_DE:
            predictions = json.loads((cache_dir / "predictions.json").read_text(encoding="utf-8"))
            en_probabilities = np.array([p["sets"]["EN: Austria / Australia"] for p in predictions])
            de_probabilities = np.array([p["sets"]["DE: Österreich / Australien"] for p in predictions])

            # Photos whose predicted class (0 vs. 1) changed from EN to DE
            flips = en_probabilities.argmax(axis=1) != de_probabilities.argmax(axis=1)
            # Check all flips go Austria -> Australia before labeling them ↓ / ↑
            assert (en_probabilities[flips, 0] > de_probabilities[flips, 0]).all()
            is_austria = np.array([p["country"] == "Austria" for p in metadata])
            austria_flips = flips & is_austria
            australia_flips = flips & ~is_austria
            log.info(f"EN->DE flips: {flips.sum()} total ({austria_flips.sum()} Austrian ↓, {australia_flips.sum()} Australian ↑)")

            flip_groups = [
                (0, austria_flips, "↓ (EN right → DE wrong)"),
                (1, australia_flips, "↑ (EN wrong → DE right)"),
            ]
            for channel, mask, direction in flip_groups:
                if not mask.any():
                    continue
                en_name, de_name = LABEL_SETS["EN"][channel], LABEL_SETS["DE"][channel]
                en_group, de_group = en_maps[mask, channel], de_maps[mask, channel]
                correlations, same_peak = compare_heatmaps(en_group, de_group)
                log.info(f"{en_name} flips {direction} (n={mask.sum()}): median corr={np.median(correlations):.3f}, same peak={same_peak.mean():.1%}")

                # Pick the flipped photo with the biggest EN -> DE probability swing
                swing = np.abs(en_probabilities[:, channel] - de_probabilities[:, channel])
                example_index = int(np.where(mask, swing, -1).argmax())
                stem = Path(metadata[example_index]["file"]).stem
                fig_example = plot_flip_example(
                    en_dir / f"gradcam_{stem}.png",
                    de_dir / f"gradcam_{stem}.png",
                    f"{en_name} flip {direction}: 1 of {mask.sum()} photos",
                )
                fig_avg = plot_flip_avg_maps(
                    normalize_maps(en_group, f"EN – {en_name} flips").mean(axis=0),
                    normalize_maps(de_group, f"DE – {de_name} flips").mean(axis=0),
                    f"EN – {en_name} (avg)",
                    f"DE – {de_name} (avg)",
                    f"{en_name} flips {direction}, n={mask.sum()}: avg 7×7 heatmaps",
                )
                save_figure(fig_example, figures_dir / f"en_vs_de_{en_name.lower()}_flip_example.png")
                save_figure(fig_avg, figures_dir / f"en_vs_de_{en_name.lower()}_flips_avg.png")

    plt.show()
