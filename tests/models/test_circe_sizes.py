"""Tests for the CIRCE population sizes (dynvision/models/circe_sizes.py)."""

import dataclasses
import os
from pathlib import Path

import pytest

from dynvision.models.circe_sizes import (
    AREAS,
    LAYERS,
    NEURONS,
    PopulationSize,
    circe_channels,
)

SCRIPTS = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "development"
    / "planning"
    / "circe"
    / "scripts"
)

# architecture.md §Sizes: baseline alpha 0.6, c0 25, V1 L4 grid 56.
# area: (grid L4, grid L2/3 and L5/6, channels L2/3, L4, L5/6)
BASELINE = {
    "V1": (56, 28, 121, 25, 64),
    "V2": (28, 14, 144, 64, 121),
    "V4": (14, 7, 256, 81, 144),
    "IT": (7, 4, 441, 169, 441),
}


@pytest.fixture
def scripts(monkeypatch):
    """Import the planning scripts; `scale_estimates` imports its sibling."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import population_estimates
    import scale_estimates

    return population_estimates, scale_estimates


def test_baseline_matches_architecture_table():
    sizes = circe_channels(0.6, 25, 56)
    assert list(sizes) == [f"{a}_{l}" for a in AREAS for l in LAYERS]
    for area, (g4, g_half, c23, c4, c56) in BASELINE.items():
        assert sizes[f"{area}_L23"] == PopulationSize(c23, g_half)
        assert sizes[f"{area}_L4"] == PopulationSize(c4, g4)
        assert sizes[f"{area}_L56"] == PopulationSize(c56, g_half)


@pytest.mark.parametrize("alpha", [0.5, 0.75, 1.0])
def test_channels_match_scale_estimates(scripts, alpha):
    _, scale_estimates = scripts
    expected = scale_estimates.channels(NEURONS, scale_estimates.grids(56), alpha, 25)
    sizes = circe_channels(alpha, 25, 56)
    assert {name: size.channels for name, size in sizes.items()} == {
        f"{a}_{l}": c for (a, l), c in expected.items()
    }


@pytest.mark.parametrize("v1_grid", [16, 24, 25, 56])
def test_grids_match_scale_estimates(scripts, v1_grid):
    _, scale_estimates = scripts
    expected = scale_estimates.grids(v1_grid)
    sizes = circe_channels(0.6, 25, v1_grid)
    for area in AREAS:
        for layer in LAYERS:
            assert sizes[f"{area}_{layer}"].grid == expected[area][layer]


def test_channels_are_squares_of_at_least_4():
    for alpha in (0.1, 0.6, 1.0):
        for size in circe_channels(alpha, 4, 56).values():
            root = round(size.channels**0.5)
            assert root * root == size.channels
            assert size.channels >= 4


def test_population_size_is_frozen():
    size = PopulationSize(channels=25, grid=56)
    with pytest.raises(dataclasses.FrozenInstanceError):
        size.channels = 4


def test_neurons_layout():
    assert set(NEURONS) == set(AREAS)
    for area in AREAS:
        assert set(NEURONS[area]) == set(LAYERS)
        assert all(isinstance(v, float) and v > 0 for v in NEURONS[area].values())


def test_neurons_match_tables(scripts):
    data_dir = os.environ.get("CIRCE_MAM_DATA")
    if not data_dir:
        pytest.skip("CIRCE_MAM_DATA does not name a folder with the tables")
    population_estimates, scale_estimates = scripts
    expected = scale_estimates.v1_l4c(
        population_estimates.neuron_counts(Path(data_dir))
    )
    for area in AREAS:
        for layer in LAYERS:
            assert NEURONS[area][layer] == pytest.approx(
                expected[area][layer], rel=1e-12
            )
