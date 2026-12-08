"""Matplotlib figure builders for SpRAy, EN/DE flip checks, and CLIP prompt analysis."""

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.ticker import MaxNLocator
import numpy as np

# Shared layout, title, and grid defaults for all plots
plt.rcParams.update({
    "axes.axisbelow": True,
    "figure.constrained_layout.use": True,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "grid.alpha": 0.25,
})


def _show_image(ax, data, title=None, title_size=None, frame=True, **imshow_kwargs):
    """Render a 2D heatmap or PNG with clean axes (no ticks)."""
    image = ax.imshow(data, **imshow_kwargs)
    if title:
        ax.set_title(title, fontsize=title_size or plt.rcParams["axes.titlesize"])
    ax.set(xticks=[], yticks=[], frame_on=frame)
    return image


def _plot_spectrum(ax, label, spectrum_values, cluster_count, y_max=None):
    """Plot the normalized Laplacian spectrum and highlight the largest eigengap."""
    spectrum_indices = np.arange(1, len(spectrum_values) + 1)
    assert np.all(np.isfinite(spectrum_values))
    assert 1 <= cluster_count < len(spectrum_values)

    ax.plot(spectrum_indices, spectrum_values, "o-")
    before_gap_y, after_gap_y = spectrum_values[cluster_count - 1], spectrum_values[cluster_count]
    ax.plot([cluster_count, cluster_count + 1], [before_gap_y, after_gap_y], "o", color="tab:red", zorder=3)

    # Vertical padding scaled to the shared curve height (floor avoids zero if all values match)
    top_value = float(spectrum_values.max()) if y_max is None else float(y_max)
    offset = max(top_value - float(spectrum_values.min()), 1e-12) * 0.14
    arrow_y = float(spectrum_values[:cluster_count].max()) + offset
    plural = "" if cluster_count == 1 else "s"
    annotation = f"{cluster_count} eigenvalue{plural}\nbefore largest gap\n→ {cluster_count} cluster{plural}"

    ax.axvline(cluster_count + 0.5, color="gray", linestyle="--", zorder=1.5)
    if cluster_count > 1:
        ax.annotate("", xy=(cluster_count, arrow_y), xytext=(1, arrow_y), arrowprops={"arrowstyle": "<->", "color": "tab:blue"})
    ax.text(
        0.03, 0.97, annotation, transform=ax.transAxes, va="top", color="tab:blue", zorder=4,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.95, "pad": 2.5},
    )

    ax.annotate("", xy=(cluster_count + 1, after_gap_y), xytext=(cluster_count, before_gap_y), arrowprops={"arrowstyle": "<->", "color": "tab:red"})
    ax.text(
        cluster_count + 0.8, (before_gap_y + after_gap_y) / 2, f"gap = {after_gap_y - before_gap_y:.3f}",
        va="center", color="tab:red", zorder=4,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
    )

    ax.set(
        title=f"{label}: Normalized Laplacian spectrum",
        xlabel="Eigenvalue index (1-based)",
        ylabel="Eigenvalue",
        xticks=spectrum_indices,
        ylim=(-offset / 2, max(top_value + offset * 0.8, arrow_y + 2 * offset)),
    )
    ax.tick_params(axis="x", labelsize=8)
    ax.grid()


def _plot_tsne_map(ax, label, embedding, cluster_labels):
    """Plot the 2D t-SNE embedding colored by spectral cluster."""
    # Pin tab10's 0–9 slots so clusters 0, 1, 2 keep colors 0, 1, 2
    points = ax.scatter(embedding[:, 0], embedding[:, 1], c=cluster_labels, cmap="tab10", vmin=0, vmax=9)
    ax.set(title=f"{label}: t-SNE map", xlabel="t-SNE 1 (no units)", ylabel="t-SNE 2 (no units)")
    ax.legend(*points.legend_elements(), title="Cluster")


def plot_comparison(results, map_strips, title="SpRAy: Expected (Synthetic) vs. Actual (CLIP Grad-CAMs)"):
    """Plot runs side by side: spectrum (top), heatmap strip (middle), t-SNE (bottom)."""
    n = len(results)
    shared_spectrum_max = max(float(result["spectrum_values"].max()) for result in results)
    shared_max = max(float(grid_map.max()) for strip in map_strips for _, grid_map in strip)
    assert np.isfinite(shared_max) and shared_max > 0
    fig = plt.figure(figsize=(5.8 * n, 10.4), layout=ConstrainedLayoutEngine(wspace=0.04))
    grid = fig.add_gridspec(3, n, height_ratios=[1.1, 0.58, 1.1])
    all_tile_axes = []
    tile_images = []
    for col, (result, strip) in enumerate(zip(results, map_strips)):
        _plot_spectrum(fig.add_subplot(grid[0, col]), result["label"], result["spectrum_values"], result["cluster_count"], y_max=shared_spectrum_max)
        tile_axes = grid[1, col].subgridspec(1, len(strip)).subplots(squeeze=False)[0]
        for ax_tile, (tile_title, grid_map) in zip(tile_axes, strip):
            tile_images.append(_show_image(ax_tile, grid_map, tile_title, title_size=9.5, cmap="jet", vmin=0, vmax=shared_max))
        all_tile_axes.extend(tile_axes)
        _plot_tsne_map(fig.add_subplot(grid[2, col]), result["label"], result["embedding"], result["cluster_labels"])
    cbar = fig.colorbar(tile_images[0], ax=all_tile_axes, location="left", fraction=0.015, aspect=12, pad=0.014, label="Heat share", ticks=MaxNLocator(4))
    cbar.ax.tick_params(labelsize=9)
    fig.suptitle(title)
    return fig


def plot_flip_example(en_png_path, de_png_path, title):
    """Stack one flipped photo's EN and DE Grad-CAM overlay PNGs."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.6), layout=ConstrainedLayoutEngine(h_pad=0.14))
    for ax, png_path, language in zip(axes, (en_png_path, de_png_path), ("EN", "DE")):
        _show_image(ax, plt.imread(png_path), frame=False)
        ax.set_ylabel(language, fontsize=12, fontweight="bold", rotation=0, labelpad=20, va="center")
    fig.suptitle(title)
    return fig


def plot_flip_avg_maps(en_average, de_average, en_label, de_label, title):
    """Plot average EN vs. DE 7x7 heatmaps and their difference on the same scale."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.0), layout=ConstrainedLayoutEngine(wspace=0.08, h_pad=0.14))
    shared_max = max(float(en_average.max()), float(de_average.max()))
    assert np.isfinite(shared_max) and shared_max > 0

    diff = de_average - en_average
    en_image = _show_image(axes[0], en_average, en_label, cmap="jet", vmin=0, vmax=shared_max)
    _show_image(axes[1], de_average, de_label, cmap="jet", vmin=0, vmax=shared_max)
    # Match the averages' scale so tiny differences stay pale
    diff_title = f"Difference (DE − EN)\nmax |Δ| = {np.abs(diff).max():.4f}"
    diff_image = _show_image(axes[2], diff, diff_title, cmap="RdBu_r", vmin=-shared_max, vmax=shared_max)

    heat_cbar = fig.colorbar(en_image, ax=list(axes[:2]))
    heat_cbar.set_label("Share of the map's total heat", labelpad=8)
    fig.colorbar(diff_image, ax=axes[2], label="DE − EN")
    fig.suptitle(title)
    return fig


def _plot_token_splits(ax, pairs, tokens_by_word, colors):
    """Draw EN/DE country pairs as colored boxes, one box per CLIP token."""
    y = 0.0
    for pair_idx, (en_word, de_word) in enumerate(pairs):
        if pair_idx == 2:
            # Visual divider between Austria/Australia and the other EN/DE country pairs
            ax.axhline(y + 0.55, color="lightgray", linestyle="--", linewidth=1)
            y -= 0.15
        for lang, word in (("EN", en_word), ("DE", de_word)):
            tokens, color = tokens_by_word[word], colors[word]
            # Fixed columns for language and word so EN/DE align cleanly
            ax.text(0.0, y, lang, va="center", fontsize=10, fontweight="bold", color=color)
            ax.text(0.55, y, word, va="center", fontsize=10, fontweight="bold", color=color)

            x = 2.45
            for raw_token in tokens:
                piece = raw_token.removesuffix("</w>")  # hide CLIP's end-of-word marker
                box = {"boxstyle": "round,pad=0.28", "facecolor": to_rgba(color, 0.15), "edgecolor": color, "lw": 1.3}
                ax.text(x, y, piece, va="center", fontsize=9.5, family="monospace", fontweight="bold", color=color, bbox=box)
                x += 0.145 * len(piece) + 0.34  # approximate monospace box width + gap

            ax.text(5.05, y, f"({len(tokens)} tok)", va="center", fontsize=9, color="dimgray")
            y -= 0.85
        y -= 0.35

    ax.text(0.0, y + 0.1, "Note: CLIP lowercases text and byte-encodes ö as Ã¶.", fontsize=8.5, color="dimgray", style="italic")
    ax.set(xlim=(-0.15, 6.0), ylim=(y - 0.25, 0.75), title="CLIP tokenizer splits")
    ax.axis("off")


def plot_prompt_space(pairs, tokens_by_word, pair_distances, word_to_xy, explained, colors):
    """3-panel CLIP text check: token splits (left), 512-D distance (middle), 2D PCA (right)."""
    fig, (ax_tokens, ax_bars, ax_map) = plt.subplots(
        1, 3, figsize=(17.2, 4.7), width_ratios=[1.15, 1.0, 1.05], layout=ConstrainedLayoutEngine(wspace=0.06)
    )

    # Left: how CLIP's tokenizer splits each country name
    _plot_token_splits(ax_tokens, pairs, tokens_by_word, colors)

    # Middle: exact 512-D cosine distance (1 - cos; 0 = identical) across all pairs
    labels, distances, bar_colors = zip(*pair_distances)
    bars = ax_bars.barh(labels, distances, color=bar_colors, alpha=0.9, height=0.55)
    ax_bars.bar_label(bars, fmt="%.3f", padding=5, fontsize=9.5)
    ax_bars.invert_yaxis()
    ax_bars.set(
        xlim=(0, max(max(distances), 0.01) * 1.25),
        xlabel="Cosine distance in 512-D space (0 = identical)",
        title="EN → DE prompt distance",
    )
    ax_bars.grid(axis="x")

    # Right: 2D PCA map of the unique prompts (EN -> DE arrows)
    offsets = {
        "Austria": (0, -16, "center"),
        "Österreich": (10, 0, "left"),
        "Australia": (10, 4, "left"),
        "Australien": (0, -16, "center"),
        "Germany": (-10, 6, "right"),
        "Deutschland": (0, 16, "center"),
    }
    for en_word, de_word in pairs:
        en_xy = word_to_xy[en_word]
        de_xy = word_to_xy[de_word]
        color = colors[en_word]
        if en_word == de_word:
            # Inner dot + outer ring mark an identical EN/DE prompt on the exact same spot
            ax_map.scatter(en_xy[0], en_xy[1], s=90, color=color, zorder=3)
            ax_map.scatter(en_xy[0], en_xy[1], s=220, facecolors="none", edgecolors=color, linewidths=1.5, zorder=2)
            ax_map.annotate(f"{en_word} = {de_word}", xy=en_xy, xytext=(0, 16), textcoords="offset points", ha="center", va="center", fontsize=9, color=color)
            continue
        for word, xy in ((en_word, en_xy), (de_word, de_xy)):
            ax_map.scatter(xy[0], xy[1], s=75, color=color, zorder=3)
            dx, dy, align = offsets.get(word, (0, 10, "center"))
            ax_map.annotate(word, xy=xy, xytext=(dx, dy), textcoords="offset points", ha=align, va="center", fontsize=9, color=color)
        ax_map.annotate("", xy=de_xy, xytext=en_xy, arrowprops={"arrowstyle": "->", "color": color, "lw": 1.4, "shrinkA": 6, "shrinkB": 6})

    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.margins(x=0.58, y=0.25)
    ax_map.set(
        xlabel="PCA 1 (no units)",
        ylabel="PCA 2 (no units)",
        title=f"All {len(pairs)} country pairs in 2D ({explained.sum():.0%} of prompt variance)",
    )
    ax_map.tick_params(labelbottom=False, labelleft=False, length=0)
    ax_map.grid()

    fig.suptitle("CLIP text prompts: tokenization & EN → DE embedding shift")
    return fig
