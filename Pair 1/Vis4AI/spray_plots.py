"""Matplotlib figure builders for SpRAy on Grad-CAM heatmaps."""

import matplotlib.pyplot as plt
from matplotlib.layout_engine import ConstrainedLayoutEngine
import numpy as np


def plot_spectrum(label, spectrum_values, cluster_count, ax=None):
    """Plot the normalized Laplacian spectrum and highlight the largest eigengap."""
    spectrum_indices = np.arange(1, len(spectrum_values) + 1)
    assert np.all(np.isfinite(spectrum_values))
    assert 1 <= cluster_count < len(spectrum_values)

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure
    ax.plot(spectrum_indices, spectrum_values, "o-")

    before_gap_y = spectrum_values[cluster_count - 1]
    after_gap_y = spectrum_values[cluster_count]
    gap = after_gap_y - before_gap_y
    ax.plot(
        [cluster_count, cluster_count + 1],
        [before_gap_y, after_gap_y],
        "o",
        color="tab:red",
        zorder=3,
    )

    # Total vertical height of the curve (max - min), avoiding zero if all values were equal
    spectrum_range = max(float(np.ptp(spectrum_values)), np.finfo(float).eps)
    offset = spectrum_range * 0.16
    arrow_y = float(spectrum_values[:cluster_count].max()) + offset
    ev_word = "eigenvalue" if cluster_count == 1 else "eigenvalues"
    cl_word = "cluster" if cluster_count == 1 else "clusters"
    annotation = f"{cluster_count} {ev_word}\nbefore largest gap\n→ {cluster_count} {cl_word}"

    if cluster_count > 1:
        ax.annotate(
            "",
            xy=(cluster_count, arrow_y),
            xytext=(1, arrow_y),
            arrowprops={"arrowstyle": "<->", "color": "tab:blue"},
        )
    ax.text(
        0.02,
        0.97,
        annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="tab:blue",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
    )

    ax.axvline(cluster_count + 0.5, color="gray", linestyle="--")
    ax.annotate(
        "",
        xy=(cluster_count + 1, after_gap_y),
        xytext=(cluster_count, before_gap_y),
        arrowprops={"arrowstyle": "<->", "color": "tab:red"},
    )
    ax.text(
        cluster_count + 0.65,
        (before_gap_y + after_gap_y) / 2,
        f"gap = {gap:.3f}",
        va="center",
        color="tab:red",
    )

    ax.set_title(f"{label}: Normalized Laplacian spectrum")
    ax.set_xlabel("Eigenvalue index (1-based)")
    ax.set_ylabel("Eigenvalue")
    ax.set_xticks(spectrum_indices)
    ax.grid(alpha=0.25)
    ax.set_ylim(
        bottom=-offset / 2,
        top=max(float(spectrum_values.max()) + offset / 2, arrow_y + 2 * offset),
    )
    if created_fig:
        fig.tight_layout()
    return fig


def plot_cluster_maps(label, cluster_averages, cluster_sizes):
    """Plot cluster-average heatmaps on one shared color scale."""
    cluster_count = len(cluster_averages)
    fig, axes = plt.subplots(
        1,
        cluster_count,
        squeeze=False,
        figsize=(3.3 * cluster_count, 3),
        layout="constrained",
    )
    shared_max = max(average.max() for average in cluster_averages.values())
    assert np.isfinite(shared_max) and shared_max > 0

    for axis, (cid, average) in zip(axes[0], cluster_averages.items()):
        image = axis.imshow(average, cmap="jet", vmin=0, vmax=shared_max)
        axis.set_title(f"Cluster {cid} (n={cluster_sizes[cid]})")
        axis.set_xticks([])
        axis.set_yticks([])

    colorbar = fig.colorbar(image, ax=list(axes[0]))
    colorbar.set_label("Share of the map's total heat")
    fig.suptitle(f"{label}: Cluster-average heatmaps")
    return fig


def plot_tsne_map(label, embedding, cluster_labels, ax=None):
    """Plot the 2D t-SNE embedding colored by spectral cluster."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    else:
        fig = ax.figure
    points = ax.scatter(embedding[:, 0], embedding[:, 1], c=cluster_labels, cmap="tab10")
    ax.set_title(f"{label}: t-SNE map")
    ax.set_xlabel("t-SNE 1 (no units)")
    ax.set_ylabel("t-SNE 2 (no units)")
    handles, legend_labels = points.legend_elements()
    ax.legend(handles, legend_labels, title="Cluster")
    return fig


def plot_spectrum_and_tsne(result, ax_spectrum=None, ax_tsne=None):
    """Plot one run's spectrum and t-SNE map as a vertical pair."""
    if ax_spectrum is None or ax_tsne is None:
        fig, (ax_spectrum, ax_tsne) = plt.subplots(2, 1, figsize=(6, 7.6), layout="constrained")
    else:
        fig = ax_spectrum.figure
    plot_spectrum(result["label"], result["spectrum_values"], result["cluster_count"], ax=ax_spectrum)
    plot_tsne_map(result["label"], result["embedding"], result["cluster_labels"], ax=ax_tsne)
    return fig


def plot_comparison(results, title="SpRAy: Expected (Synthetic) vs. Actual (CLIP Grad-CAMs)"):
    """Plot multiple runs' spectrum + t-SNE pairs side by side."""
    n = len(results)
    fig, axes = plt.subplots(2, n, squeeze=False, figsize=(5.8 * n, 7.6), layout="constrained")
    for col, result in enumerate(results):
        plot_spectrum_and_tsne(result, axes[0, col], axes[1, col])
    fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig


def plot_flip_example(en_png_path, de_png_path, title):
    """Stack one flipped photo's EN and DE Grad-CAM overlay PNGs vertically."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), layout="constrained")
    for ax, png_path, language in zip(axes, (en_png_path, de_png_path), ("EN", "DE")):
        ax.imshow(plt.imread(png_path))
        ax.set_ylabel(language, fontsize=12, fontweight="bold", rotation=0, labelpad=20, va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        # Hide frame borders around the embedded PNGs
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig


def plot_flip_avg_maps(en_average, de_average, en_label, de_label, title):
    """Plot average EN vs. DE 7x7 heatmaps and their difference on the same scale."""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    fig.set_layout_engine(ConstrainedLayoutEngine(wspace=0.08))
    shared_max = max(float(en_average.max()), float(de_average.max()))
    assert np.isfinite(shared_max) and shared_max > 0

    en_image = axes[0].imshow(en_average, cmap="jet", vmin=0, vmax=shared_max)
    axes[0].set_title(en_label)
    axes[1].imshow(de_average, cmap="jet", vmin=0, vmax=shared_max)
    axes[1].set_title(de_label)
    # Use the same magnitude scale as the averages so tiny differences stay pale
    diff_image = axes[2].imshow(de_average - en_average, cmap="RdBu_r", vmin=-shared_max, vmax=shared_max)
    axes[2].set_title("Difference (DE − EN)")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(en_image, ax=list(axes[:2]), label="Share of the map's total heat")
    fig.colorbar(diff_image, ax=axes[2], label="DE − EN")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    return fig
