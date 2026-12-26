"""Population sizes of CIRCE: neurons per area and layer, channels and grids.

`NEURONS` holds the macaque neuron counts per hemisphere, in millions, for the
12 populations `{area}_{layer}`. `circe_channels` turns them into channels and
spatial grids for the model. The reasoning is in
`docs/development/planning/circe/04-population-sizes.md`.

Sources of `NEURONS` (surface x laminar thickness x laminar neuron density):
- Surface areas: Caret atlas hemisphere, via the multi-area model
  (Schmidt et al. 2018, https://doi.org/10.1007/s00429-017-1554-4).
- Laminar neuron densities: NeuN counts of the Barbas lab (Hilgetag et al.
  2016, https://doi.org/10.1016/j.neuroimage.2016.04.017), laminar values via
  Schmidt et al. 2018.
- Laminar thicknesses: studies compiled by Schmidt et al. 2018; V1 includes
  O'Kusky & Colonnier (1982, https://doi.org/10.1002/cne.902100307).
- Source records are listed in `docs/development/planning/circe/references.md`,
  where each DOI was checked against Crossref or PubMed.
- The tables are those of the multi-area model, pinned to commit
  0a658be40bef3249cbe452f38809edf7d2f524ba
  (`population_estimates.COMMIT` in
  `docs/development/planning/circe/scripts/population_estimates.py`).

V1 layer 4 is layer 4C only. Layers 4A and 4B count toward V1 L2/3, and 4C is
taken as 247.5 of 586 um of layer 4 with uniform density
(`scale_estimates.v1_l4c`; O'Kusky & Colonnier 1982).

The values are the full-precision floats of
`scale_estimates.v1_l4c(population_estimates.neuron_counts(DATA_DIR))`, written
with `repr`. The printout of `population_estimates.py` is not the source: it
rounds to 0.1 M and does not apply `v1_l4c`.
`tests/models/test_circe_sizes.py::test_neurons_match_tables` checks them
against the tables when `CIRCE_MAM_DATA` names the folder that holds them.
"""

import math
from dataclasses import dataclass
from typing import Dict

AREAS = ("V1", "V2", "V4", "IT")
LAYERS = ("L23", "L4", "L56")

# Millions of neurons per hemisphere, NEURONS[area][layer].
NEURONS: Dict[str, Dict[str, float]] = {
    "V1": {
        "L23": 153.11240428723846,
        "L4": 51.42822882204655,
        "L56": 66.2771817523468,
    },
    "V2": {
        "L23": 67.20611079653231,
        "L4": 51.73292401049991,
        "L56": 46.73623571226103,
    },
    "V4": {
        "L23": 38.42894205963004,
        "L4": 22.51128599647735,
        "L56": 15.282944376364702,
    },
    "IT": {
        "L23": 29.985164448257123,
        "L4": 17.55964382608533,
        "L56": 29.480567076827658,
    },
}


@dataclass(frozen=True)
class PopulationSize:
    """Channels and spatial grid (grid x grid) of one population."""

    channels: int
    grid: int


def _nearest_square(n: float) -> int:
    """Nearest square number, at least 4, as `local` recurrences need."""
    return max(4, round(math.sqrt(n)) ** 2)


def _grids(v1_grid: int) -> Dict[str, Dict[str, int]]:
    """L4 at the area input; L2/3 and L5/6 after a 2x pool with ceil_mode."""
    sizes, grid = {}, v1_grid
    for area in AREAS:
        half = -(-grid // 2)
        sizes[area] = {"L4": grid, "L23": half, "L56": half}
        grid = half
    return sizes


def circe_channels(
    alpha: float, cbase: int, v1_grid: int
) -> Dict[str, PopulationSize]:
    """Channels and grid of every population, keyed by population name.

    Channels are proportional to the neurons per grid position, raised to the
    compression exponent `alpha`, with V1 L4 at `cbase` channels:

        C = cbase * ((N / grid^2) / (N_V1_L4 / grid_V1_L4^2)) ** alpha

    The result is rounded to the nearest square number (at least 4), because
    every population has a topographic recurrence (`local` or
    `localdepthwise`) that needs a square channel number.

    Args:
        alpha: Compression exponent. 1 keeps the cortical neuron ratios.
        cbase: Channels of V1 L4 before rounding.
        v1_grid: Grid size of V1 L4. The grid of every other population follows
            from one 2x pool (ceil) per area on the path L4 -> L2/3.

    Returns:
        `{"V1_L23": PopulationSize(...), ...}` for the 12 populations.
    """
    grids = _grids(v1_grid)
    per_position = {
        (a, l): NEURONS[a][l] / grids[a][l] ** 2 for a in AREAS for l in LAYERS
    }
    ref = per_position[("V1", "L4")]
    return {
        f"{a}_{l}": PopulationSize(
            channels=_nearest_square(cbase * (per_position[(a, l)] / ref) ** alpha),
            grid=grids[a][l],
        )
        for a in AREAS
        for l in LAYERS
    }
