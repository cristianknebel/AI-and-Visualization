"""Check spray.py's analysis on synthetic heatmaps with a known answer.

Three groups of maps, each hot in its own 3 x 3 spot. The analysis has to find
exactly these groups on its own. Run with pytest (right-click this file in PyCharm,
or `python -m pytest` from this folder).
"""

from collections import Counter

import numpy as np
import pytest

from spray_math import (
    HEATMAP_SHAPE,
    analyze_maps,
    compare_heatmaps,
    make_synthetic_maps,
    normalize_maps,
)

# Synthetic maps
SYNTHETIC_SPOTS = ((0, 0), (2, 2), (4, 4))  # Top-left corner of each spot.
MAPS_PER_GROUP = 30
SYNTHETIC_NOISE_MAX = 0.1
SPOT_SIZE = 3
SYNTHETIC_NEIGHBOR_SHARE = 0.95  # Minimum same-cluster neighbor share for synthetic maps.

# The synthetic groups share no links, so scikit-learn warns about a disconnected graph.
pytestmark = pytest.mark.filterwarnings("ignore:Graph is not fully connected")


@pytest.fixture(scope="module")
def synthetic():
    """Run the analysis once on the synthetic maps, shared by all tests below."""
    synthetic_maps, true_groups = make_synthetic_maps(
        spots=SYNTHETIC_SPOTS,
        maps_per_group=MAPS_PER_GROUP,
        noise_max=SYNTHETIC_NOISE_MAX,
        spot_size=SPOT_SIZE,
    )
    result = analyze_maps(synthetic_maps, "Synthetic")
    return synthetic_maps, true_groups, result


def test_synthetic_maps_match_the_settings(synthetic):
    synthetic_maps, true_groups, _ = synthetic
    # Generated maps should match the configured count and grid size.
    assert synthetic_maps.shape == (len(SYNTHETIC_SPOTS) * MAPS_PER_GROUP, *HEATMAP_SHAPE)
    # Each synthetic group should have the configured number of maps.
    assert Counter(true_groups.tolist()) == {
        true_group: MAPS_PER_GROUP for true_group in range(len(SYNTHETIC_SPOTS))
    }


def test_one_near_zero_eigenvalue_per_group(synthetic):
    _, _, result = synthetic
    # Disconnected synthetic groups should give one near-zero eigenvalue each.
    assert result["near_zero_count"] == len(SYNTHETIC_SPOTS)


def test_largest_gap_gives_the_group_count(synthetic):
    _, _, result = synthetic
    # The largest eigengap should come right after the last near-zero eigenvalue.
    assert result["cluster_count"] == len(SYNTHETIC_SPOTS)


def test_each_true_group_is_one_cluster(synthetic):
    _, true_groups, result = synthetic
    true_cluster_counts = Counter(
        (int(true_group), int(cluster_id))
        for true_group, cluster_id in zip(true_groups, result["cluster_labels"])
    )
    # Each true group should map to exactly one cluster, with all of its maps.
    assert len(true_cluster_counts) == len(SYNTHETIC_SPOTS)
    assert all(size == MAPS_PER_GROUP for size in true_cluster_counts.values())


def test_tsne_neighbours_share_their_cluster(synthetic):
    _, _, result = synthetic
    # Synthetic-map neighbors in the t-SNE map should share their cluster.
    assert result["same_cluster_share"] >= SYNTHETIC_NEIGHBOR_SHARE


def test_compare_heatmaps_identical_and_shifted(synthetic):
    synthetic_maps, _, _ = synthetic
    correlations, same_peak = compare_heatmaps(synthetic_maps, synthetic_maps)
    # Comparing any map with itself should give correlation 1.0 and the exact same hottest cell.
    assert np.allclose(correlations, 1.0)
    assert same_peak.all()

    # Comparing group 0 (top-left spot) against group 2 (bottom-right spot) should drop correlation and peak match.
    shifted_corr, shifted_peak = compare_heatmaps(synthetic_maps[:MAPS_PER_GROUP], synthetic_maps[-MAPS_PER_GROUP:])
    assert (shifted_corr < 0.5).all()
    assert not shifted_peak.any()

    # Constant/all-zero maps have undefined correlation and should raise a clear ValueError.
    with pytest.raises(ValueError):
        compare_heatmaps(np.zeros((1, *HEATMAP_SHAPE)), synthetic_maps[:1])


def test_normalize_maps_drops_all_zero_maps(synthetic):
    synthetic_maps, _, _ = synthetic
    with_empty = np.concatenate([synthetic_maps[:2], np.zeros((1, *HEATMAP_SHAPE))])
    cleaned = normalize_maps(with_empty, "ZeroCheck")
    assert len(cleaned) == 2
    assert np.allclose(cleaned.sum(axis=(1, 2)), 1.0)
