"""Check spray_math.py on synthetic heatmaps with known groups.

Three groups of maps, each hot in its own 3x3 spot; the analysis must find
those exact groups. Run with pytest (right-click in PyCharm or `python -m pytest`).
"""

from collections import Counter

import numpy as np
import pytest

import spray_math

SPOTS = ((0, 0), (2, 2), (4, 4))  # Top-left corner of each 3x3 hot spot.
NUM_GROUPS = len(SPOTS)
MAPS_PER_GROUP = 30

# Disconnected synthetic groups trigger an expected scikit-learn warning.
pytestmark = pytest.mark.filterwarnings("ignore:Graph is not fully connected")


@pytest.fixture(scope="module")
def synthetic():
    """Generate synthetic maps and analyze them once for all tests."""
    maps, true_groups = spray_math.make_synthetic_maps(
        spots=SPOTS, maps_per_group=MAPS_PER_GROUP, noise_max=0.1, spot_size=3
    )
    return maps, true_groups, spray_math.analyze_maps(maps, "Synthetic")


def test_synthetic_maps_match_settings(synthetic):
    maps, true_groups, _ = synthetic
    assert maps.shape == (NUM_GROUPS * MAPS_PER_GROUP, *spray_math.HEATMAP_SHAPE)
    assert Counter(true_groups) == {group: MAPS_PER_GROUP for group in range(NUM_GROUPS)}


def test_one_near_zero_eigenvalue_per_group(synthetic):
    _, _, result = synthetic
    assert result["near_zero_count"] == NUM_GROUPS


def test_largest_gap_gives_group_count(synthetic):
    _, _, result = synthetic
    # Largest eigengap sits right after the near-zero eigenvalues.
    assert result["cluster_count"] == NUM_GROUPS


def test_each_true_group_is_one_cluster(synthetic):
    _, true_groups, result = synthetic
    labels = result["cluster_labels"]
    # True groups and spectral clusters must match one-to-one.
    assert len(set(zip(true_groups, labels))) == NUM_GROUPS
    assert len(set(labels)) == NUM_GROUPS
    assert list(result["cluster_sizes"].values()) == [MAPS_PER_GROUP] * NUM_GROUPS


def test_tsne_neighbors_share_cluster(synthetic):
    _, _, result = synthetic
    assert result["embedding"].shape == (NUM_GROUPS * MAPS_PER_GROUP, 2)
    assert result["same_cluster_share"] >= 0.95


def test_compare_heatmaps_identical_and_shifted(synthetic):
    maps, _, _ = synthetic

    # Identical maps: correlation 1.0 and matching hottest cell.
    correlations, same_peak = spray_math.compare_heatmaps(maps, maps)
    assert np.allclose(correlations, 1.0)
    assert same_peak.all()

    # Shifted spots (group 0 vs. group 2): negative correlation and different peaks.
    shifted_correlations, shifted_same_peak = spray_math.compare_heatmaps(maps[:MAPS_PER_GROUP], maps[-MAPS_PER_GROUP:])
    assert (shifted_correlations < 0).all()
    assert not shifted_same_peak.any()

    # All-zero or constant maps (e.g. 0.3) have undefined correlation and must raise ValueError.
    with pytest.raises(ValueError):
        spray_math.compare_heatmaps(np.zeros((1, *spray_math.HEATMAP_SHAPE)), maps[:1])
    with pytest.raises(ValueError):
        spray_math.compare_heatmaps(maps[:1], np.full((1, *spray_math.HEATMAP_SHAPE), 0.3))


def test_normalize_maps_drops_all_zero_and_validates():
    first = np.ones(spray_math.HEATMAP_SHAPE)
    second = np.arange(49, dtype=float).reshape(spray_math.HEATMAP_SHAPE)
    with_empty = np.stack([first, np.zeros(spray_math.HEATMAP_SHAPE), second])
    cleaned = spray_math.normalize_maps(with_empty, "ZeroCheck")
    assert len(cleaned) == 2
    assert np.allclose(cleaned[0], first / first.sum())
    assert np.allclose(cleaned[1], second / second.sum())

    for bad in (np.ones((1, 5, 5)), np.full((1, *spray_math.HEATMAP_SHAPE), -1.0), np.full((1, *spray_math.HEATMAP_SHAPE), np.nan)):
        with pytest.raises(ValueError):
            spray_math.normalize_maps(bad, "BadCheck")


def test_project_embeddings_pca_shape_and_similarity():
    # Scaled duplicate ([2,0,0] vs [1,0,0]), opposite ([-1,0,0]), and orthogonal axes.
    vectors = np.array([[1, 0, 0], [2, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    coords, explained, similarities = spray_math.project_embeddings_pca(vectors)
    assert coords.shape == (5, 2)
    assert explained.shape == (2,)
    assert np.isclose(similarities[0, 1], 1.0)
    assert np.isclose(similarities[0, 2], -1.0)
    assert np.isclose(similarities[0, 3], 0.0)
    assert 0.0 < explained.sum() <= 1.0 + 1e-12
