"""Matplotlib figure builders for SpRAy on Grad-CAM heatmaps."""

import matplotlib.pyplot as plt
import numpy as np


def plot_sample_heatmaps(sample_heatmaps, labels):
    """Plot the two label maps for one sample photo."""
    fig, axes = plt.subplots(1, 2, layout="constrained")
    for axis, channel, label in zip(axes, sample_heatmaps, labels):
        image = axis.imshow(channel, cmap="jet")
        axis.set_title(label)
    fig.colorbar(image, ax=list(axes))
    return fig


def plot_spectrum(label, spectrum_values, eigenvalue_gaps, largest_gap_index, cluster_count):
    """Plot the normalized Laplacian spectrum and highlight the largest eigengap."""
    spectrum_indices = np.arange(1, len(spectrum_values) + 1)
    assert spectrum_indices.shape == spectrum_values.shape
    assert np.all(np.isfinite(spectrum_values))
    assert 0 <= largest_gap_index < len(spectrum_values) - 1

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(spectrum_indices, spectrum_values, "o-")

    before_gap_y = spectrum_values[largest_gap_index]
    after_gap_y = spectrum_values[largest_gap_index + 1]
    ax.plot(
        [cluster_count, cluster_count + 1],
        [before_gap_y, after_gap_y],
        "o",
        color="tab:red",
        zorder=3,
    )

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
        ax.annotate(
            annotation,
            xy=((spectrum_indices[0] + cluster_count) / 2, arrow_y),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="tab:blue",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )
    else:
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
        f"gap = {eigenvalue_gaps[largest_gap_index]:.3f}",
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


def plot_tsne_map(label, embedding, cluster_labels):
    """Plot the 2D t-SNE embedding colored by spectral cluster."""
    fig, ax = plt.subplots(figsize=(7, 6))
    points = ax.scatter(embedding[:, 0], embedding[:, 1], c=cluster_labels, cmap="tab10")
    ax.set_title(f"{label}: t-SNE map")
    ax.set_xlabel("t-SNE 1 (no units)")
    ax.set_ylabel("t-SNE 2 (no units)")
    handles, legend_labels = points.legend_elements()
    ax.legend(handles, legend_labels, title="Cluster")
    return fig
