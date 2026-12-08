"""Run SpRAy across all EN/DE Grad-CAM sets, flip checks, and CLIP prompt analysis."""

import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.preprocessing import normalize
from transformers import CLIPModel, CLIPTokenizer

import spray_math
import spray_plots

# --- Settings & logging ---
SAVE_FIGURES = True
MAKE_EXPECTED_VS_ACTUAL = True
MAKE_EN_VS_DE = True
MAKE_TOKENIZER_CHECK = True
LABEL_SETS = {"EN": ("Austria", "Australia"), "DE": ("Österreich", "Australien")}
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
PROMPT_COLORS = {
    "Austria": "#c8102e", "Österreich": "#c8102e",
    "Australia": "#1f4e9e", "Australien": "#1f4e9e",
    "Germany": "#555555", "Deutschland": "#555555",
    "Japan": "#2e7d32",
}

log = logging.getLogger("spray")


def load_heatmaps(directory, metadata):
    """Load saved (2, 7, 7) Grad-CAM arrays in metadata order."""
    maps = np.stack([np.load(directory / f"gradcam_{Path(p['file']).stem}.npy") for p in metadata])
    assert maps.shape == (len(metadata), 2, *spray_math.HEATMAP_SHAPE)
    return maps


def save_figure(fig, path):
    """Save a Matplotlib figure when SAVE_FIGURES is enabled."""
    if SAVE_FIGURES:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")


def overall_average(result):
    """Compute the size-weighted mean heatmap across all clusters in a SpRAy result."""
    total = sum(result["cluster_sizes"].values())
    return sum(avg * result["cluster_sizes"][cid] for cid, avg in result["cluster_averages"].items()) / total


# --- Script run ---
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")

    # --- 1. Paths, metadata & Grad-CAM heatmaps ---
    base_dir = Path(__file__).resolve().parent
    cache_dir = base_dir.parent / "AI4Vis" / "cache_at_au"
    figures_dir = base_dir / "figures"
    en_dir = base_dir / "gradcam_output" / "_".join(LABEL_SETS["EN"])
    de_dir = base_dir / "gradcam_output" / "_".join(LABEL_SETS["DE"])

    metadata = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    countries = Counter(photo["country"] for photo in metadata)
    splits = Counter(photo["split"] for photo in metadata)
    log.info(f"meta: {len(metadata)} photos | countries: {dict(countries)}, splits: {dict(splits)}")

    en_maps = load_heatmaps(en_dir, metadata)
    de_maps = load_heatmaps(de_dir, metadata)

    # --- 2. SpRAy: Expected (Synthetic) vs. Actual (all 4 CLIP runs) ---
    if MAKE_EXPECTED_VS_ACTUAL:
        synthetic_maps, _ = spray_math.make_synthetic_maps()
        synthetic_result = spray_math.analyze_maps(synthetic_maps, "Expected (Synthetic)")
        synthetic_avgs = synthetic_result["cluster_averages"]
        results = [synthetic_result]
        synthetic_strip = [(f"Cluster {cid}", avg) for cid, avg in synthetic_avgs.items()]
        synthetic_strip.append(("All avg", overall_average(synthetic_result)))
        map_strips = [synthetic_strip]
        # Pick 3 reproducible random photos so all 4 CLIP columns show the exact same examples
        sample_ids = np.random.default_rng(spray_math.RANDOM_SEED).choice(len(metadata), size=3, replace=False)

        for channel in (0, 1):
            for lang, maps in (("EN", en_maps), ("DE", de_maps)):
                col_label = f"{lang} – {LABEL_SETS[lang][channel]}"
                col_res = spray_math.analyze_maps(maps[:, channel], col_label)
                if col_res["near_zero_count"] > 1:
                    log.warning(f"{col_label}: graph has {col_res['near_zero_count']} components; check for isolated maps")
                samples = spray_math.normalize_maps(maps[sample_ids, channel], f"{col_label} samples")
                results.append(col_res)
                strip = [(f"Photo {i + 1}", sample) for i, sample in enumerate(samples)]
                strip.append(("All avg", overall_average(col_res)))
                map_strips.append(strip)

        save_figure(spray_plots.plot_comparison(results, map_strips), figures_dir / "spray_expected_vs_actual.png")

    # --- 3. EN vs. DE heatmap comparison on flipped photos ---
    if MAKE_EN_VS_DE:
        predictions = json.loads((cache_dir / "predictions.json").read_text(encoding="utf-8"))
        assert len(predictions) == len(metadata)
        en_probabilities = np.array([p["sets"]["EN: Austria / Australia"] for p in predictions])
        de_probabilities = np.array([p["sets"]["DE: Österreich / Australien"] for p in predictions])

        # Photos whose predicted class (0 vs. 1) changed from EN to DE
        flips = en_probabilities.argmax(axis=1) != de_probabilities.argmax(axis=1)
        # Check all flips go Austria -> Australia before labeling them down / up
        assert (en_probabilities[flips, 0] > de_probabilities[flips, 0]).all()
        is_austria = np.array([p["country"] == "Austria" for p in metadata])
        austria_flips = flips & is_austria
        australia_flips = flips & ~is_austria
        log.info(f"EN->DE flips: {flips.sum()} total ({austria_flips.sum()} Austrian down, {australia_flips.sum()} Australian up)")

        flip_groups = [
            (0, austria_flips, "↓ (EN right → DE wrong)", "down (EN right -> DE wrong)"),
            (1, australia_flips, "↑ (EN wrong → DE right)", "up (EN wrong -> DE right)"),
        ]
        for channel, mask, plot_direction, log_direction in flip_groups:
            if not mask.any():
                continue
            en_name, de_name = LABEL_SETS["EN"][channel], LABEL_SETS["DE"][channel]
            en_group, de_group = en_maps[mask, channel], de_maps[mask, channel]
            correlations, same_peak = spray_math.compare_heatmaps(en_group, de_group)
            log.info(f"{en_name} flips {log_direction} (n={mask.sum()}): median corr={np.median(correlations):.3f}, same peak={same_peak.mean():.1%}")

            # Pick the flipped photo with the biggest EN -> DE probability swing
            swing = np.abs(en_probabilities[mask, channel] - de_probabilities[mask, channel])
            example_index = int(np.flatnonzero(mask)[swing.argmax()])
            stem = Path(metadata[example_index]["file"]).stem
            fig_example = spray_plots.plot_flip_example(
                en_dir / f"gradcam_{stem}.png",
                de_dir / f"gradcam_{stem}.png",
                f"{en_name} flip {plot_direction}: 1 of {mask.sum()} photos",
            )
            fig_avg = spray_plots.plot_flip_avg_maps(
                spray_math.normalize_maps(en_group, f"EN - {en_name} flips").mean(axis=0),
                spray_math.normalize_maps(de_group, f"DE - {de_name} flips").mean(axis=0),
                f"EN – {en_name} (avg)",
                f"DE – {de_name} (avg)",
                f"{en_name} flips {plot_direction}, n={mask.sum()}: avg 7×7 heatmaps",
            )
            save_figure(fig_example, figures_dir / f"en_vs_de_{en_name.lower()}_flip_example.png")
            save_figure(fig_avg, figures_dir / f"en_vs_de_{en_name.lower()}_flips_avg.png")

    # --- 4. CLIP tokenizer & prompt embedding check ---
    if MAKE_TOKENIZER_CHECK:
        pairs = list(zip(LABEL_SETS["EN"], LABEL_SETS["DE"])) + [("Germany", "Deutschland"), ("Japan", "Japan")]
        tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL_NAME)
        tokens_by_word = {word: tokenizer.tokenize(word) for pair in pairs for word in pair}
        for word, tokens in tokens_by_word.items():
            log.info(f"CLIP tokens {word:11s}: {tokens} ({len(tokens)} tok)")
        save_figure(spray_plots.plot_token_splits(pairs, tokens_by_word, PROMPT_COLORS), figures_dir / "clip_tokens.png")

        unique_words = list(tokens_by_word)
        model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).eval()
        inputs = tokenizer([f"a photo i took in {word}." for word in unique_words], return_tensors="pt", padding=True)
        with torch.no_grad():
            # No gradient tracking needed because we are only reading CLIP embeddings, not training
            output = model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            # Newer transformers versions wrap the tensor in an output object
            vectors = output if isinstance(output, torch.Tensor) else getattr(output, "pooler_output", None)
        assert isinstance(vectors, torch.Tensor)
        embeddings = normalize(vectors.detach().cpu().numpy())  # unit length, matching CLIP's cosine scoring

        coords, explained, similarities = spray_math.project_embeddings_pca(embeddings)
        log.info(f"CLIP prompt 2D PCA explained variance: {explained.sum():.0%}")
        word_to_xy = dict(zip(unique_words, coords))
        pair_distances = []
        for en_word, de_word in pairs:
            similarity = float(similarities[unique_words.index(en_word), unique_words.index(de_word)])
            distance = max(0.0, 1.0 - similarity)
            label = f"{en_word} → {de_word}\n({len(tokens_by_word[en_word])} → {len(tokens_by_word[de_word])} tok)"
            pair_distances.append((label, distance, PROMPT_COLORS[en_word]))
            log.info(f"CLIP prompt {en_word:9s} -> {de_word:11s}: similarity={similarity:.3f} (cosine dist={distance:.4f})")

        save_figure(
            spray_plots.plot_prompt_space(pair_distances, pairs, word_to_xy, explained, PROMPT_COLORS),
            figures_dir / "prompt_embedding_space.png",
        )

    plt.show()
