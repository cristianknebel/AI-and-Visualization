"""Matplotlib figure builders for SpRAy on Grad-CAM heatmaps."""

import matplotlib.pyplot as plt
from matplotlib.layout_engine import ConstrainedLayoutEngine
import numpy as np

# Shared layout, title, and grid defaults for all plots
plt.rcParams.update({
    "figure.constrained_layout.use": True,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "grid.alpha": 0.25,
})


def _ensure_ax(ax, figsize):
    """Return (fig, ax), creating a figure when ax is None."""
    return (ax.figure, ax) if ax is not None else plt.subplots(figsize=figsize)


def _show_image(ax, data, title=None, frame=True, **imshow_kwargs):
    """Render a 2D heatmap or PNG with clean axes (no ticks)."""
    image = ax.imshow(data, **imshow_kwargs)
    if title:
        ax.set_title(title)
    ax.set(xticks=[], yticks=[], frame_on=frame)
    return image


def plot_spectrum(label, spectrum_values, cluster_count, ax=None):
    """Plot the normalized Laplacian spectrum and highlight the largest eigengap."""
    spectrum_indices = np.arange(1, len(spectrum_values) + 1)
    assert np.all(np.isfinite(spectrum_values))
    assert 1 <= cluster_count < len(spectrum_values)

    fig, ax = _ensure_ax(ax, figsize=(8, 4))
    ax.plot(spectrum_indices, spectrum_values, "o-")

    before_gap_y, after_gap_y = spectrum_values[cluster_count - 1], spectrum_values[cluster_count]
    ax.plot([cluster_count, cluster_count + 1], [before_gap_y, after_gap_y], "o", color="tab:red", zorder=3)

    # Vertical padding scaled to the curve's height (floor avoids zero if all values match)
    offset = max(float(spectrum_values.max() - spectrum_values.min()), 1e-12) * 0.16
    arrow_y = float(spectrum_values[:cluster_count].max()) + offset
    plural = "" if cluster_count == 1 else "s"
    annotation = f"{cluster_count} eigenvalue{plural}\nbefore largest gap\n→ {cluster_count} cluster{plural}"

    if cluster_count > 1:
        ax.annotate("", xy=(cluster_count, arrow_y), xytext=(1, arrow_y), arrowprops={"arrowstyle": "<->", "color": "tab:blue"})
    ax.text(
        0.02, 0.97, annotation, transform=ax.transAxes, va="top",
        color="tab:blue", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
    )

    ax.axvline(cluster_count + 0.5, color="gray", linestyle="--")
    ax.annotate("", xy=(cluster_count + 1, after_gap_y), xytext=(cluster_count, before_gap_y), arrowprops={"arrowstyle": "<->", "color": "tab:red"})
    ax.text(cluster_count + 0.65, (before_gap_y + after_gap_y) / 2, f"gap = {after_gap_y - before_gap_y:.3f}", va="center", color="tab:red")

    ax.set(
        title=f"{label}: Normalized Laplacian spectrum",
        xlabel="Eigenvalue index (1-based)",
        ylabel="Eigenvalue",
        xticks=spectrum_indices,
        ylim=(-offset / 2, max(float(spectrum_values.max()) + offset / 2, arrow_y + 2 * offset)),
    )
    ax.grid()
    return fig


def plot_cluster_maps(label, cluster_averages, cluster_sizes):
    """Plot cluster-average heatmaps on a shared color scale."""
    cluster_count = len(cluster_averages)
    assert cluster_count > 0
    fig, axes = plt.subplots(1, cluster_count, squeeze=False, figsize=(3.3 * cluster_count, 3))
    shared_max = max(average.max() for average in cluster_averages.values())
    assert np.isfinite(shared_max) and shared_max > 0

    image = None
    for ax, (cid, average) in zip(axes[0], cluster_averages.items()):
        image = _show_image(ax, average, f"Cluster {cid} (n={cluster_sizes.get(cid, 0)})", cmap="jet", vmin=0, vmax=shared_max)

    fig.colorbar(image, ax=list(axes[0]), label="Share of the map's total heat")
    fig.suptitle(f"{label}: Cluster-average heatmaps")
    return fig


def plot_tsne_map(label, embedding, cluster_labels, ax=None):
    """Plot the 2D t-SNE embedding colored by spectral cluster."""
    fig, ax = _ensure_ax(ax, figsize=(7, 6))
    # Pin tab10's 0–9 slots so clusters 0, 1, 2 keep colors 0, 1, 2
    points = ax.scatter(embedding[:, 0], embedding[:, 1], c=cluster_labels, cmap="tab10", vmin=0, vmax=9)
    ax.set(title=f"{label}: t-SNE map", xlabel="t-SNE 1 (no units)", ylabel="t-SNE 2 (no units)")
    ax.legend(*points.legend_elements(), title="Cluster")
    return fig


def plot_spectrum_and_tsne(result, ax_spectrum=None, ax_tsne=None):
    """Plot one run's spectrum and t-SNE map as a vertical pair."""
    assert (ax_spectrum is None) == (ax_tsne is None)
    if ax_spectrum is None:
        _, (ax_spectrum, ax_tsne) = plt.subplots(2, 1, figsize=(6, 7.6))
    plot_spectrum(result["label"], result["spectrum_values"], result["cluster_count"], ax=ax_spectrum)
    plot_tsne_map(result["label"], result["embedding"], result["cluster_labels"], ax=ax_tsne)
    return ax_spectrum.figure


def plot_comparison(results, title="SpRAy: Expected (Synthetic) vs. Actual (CLIP Grad-CAMs)"):
    """Plot multiple runs' spectrum + t-SNE pairs side by side."""
    n = len(results)
    fig, axes = plt.subplots(2, n, squeeze=False, figsize=(5.8 * n, 7.6))
    for col, result in enumerate(results):
        plot_spectrum_and_tsne(result, axes[0, col], axes[1, col])
    fig.suptitle(title)
    return fig


def plot_flip_example(en_png_path, de_png_path, title):
    """Stack one flipped photo's EN and DE Grad-CAM overlay PNGs."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.2))
    for ax, png_path, language in zip(axes, (en_png_path, de_png_path), ("EN", "DE")):
        _show_image(ax, plt.imread(png_path), frame=False)
        ax.set_ylabel(language, fontsize=12, fontweight="bold", rotation=0, labelpad=20, va="center")
    fig.suptitle(title)
    return fig


def plot_flip_avg_maps(en_average, de_average, en_label, de_label, title):
    """Plot average EN vs. DE 7x7 heatmaps and their difference on the same scale."""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), layout=ConstrainedLayoutEngine(wspace=0.08))
    shared_max = max(float(en_average.max()), float(de_average.max()))
    assert np.isfinite(shared_max) and shared_max > 0

    diff = de_average - en_average
    en_image = _show_image(axes[0], en_average, en_label, cmap="jet", vmin=0, vmax=shared_max)
    _show_image(axes[1], de_average, de_label, cmap="jet", vmin=0, vmax=shared_max)
    # Match the averages' scale so tiny differences stay pale
    diff_title = f"Difference (DE − EN)\nmax |Δ| = {np.abs(diff).max():.4f}"
    diff_image = _show_image(axes[2], diff, diff_title, cmap="RdBu_r", vmin=-shared_max, vmax=shared_max)

    fig.colorbar(en_image, ax=list(axes[:2]), label="Share of the map's total heat")
    fig.colorbar(diff_image, ax=axes[2], label="DE − EN")
    fig.suptitle(title)
    return fig
