"""Cortex-derived population sizes for CIRCE.

Estimates neurons per area and laminar population (L2/3, L4, L5/6) for macaque
V1, V2, V4 and IT, and translates them into channel counts for a given input
resolution. See ../04-population-sizes.md for the reasoning.

Data: raw tables of the multi-area model (Schmidt et al. 2018), pinned to
commit 0a658be of https://github.com/INM-6/multi-area-model.

Usage:
    python population_estimates.py --fetch DATA_DIR   # download tables once
    python population_estimates.py DATA_DIR [--alpha 0.5] [--dim 64] [--c0 16]
"""

import argparse
import csv
import statistics
import urllib.request
from pathlib import Path

COMMIT = "0a658be40bef3249cbe452f38809edf7d2f524ba"
BASE = (
    "https://raw.githubusercontent.com/INM-6/multi-area-model/"
    f"{COMMIT}/multiarea_model/data_multiarea/raw_data"
)
FILES = [
    "cortical_surface.csv",
    "NeuronalDensities_NeuN.csv",
    "laminar_thicknesses_macaque.csv",
]

# Total cortical thickness in mm (Hilgetag et al. 2016, Table 4; Nissl update).
TOTAL_THICKNESS = {"V1": 1.24, "V2": 1.46, "V4": 1.89, "TEO": 2.13, "TE": 2.63}
# Fraction of the thickness taken by L1, which holds few neurons (O'Kusky &
# Colonnier 1982 measure ~8% in V1); applied to all areas as an approximation.
L1_FRACTION = 0.08
# Model area -> (Felleman & Van Essen areas for surface, density key, thickness key).
# TE has no complete laminar thickness record; it uses the TEO profile.
AREAS = {
    "V1": (["V1"], "V1", "V1"),
    "V2": (["V2"], "V2", "V2"),
    "V4": (["V4"], "V4", "V4"),
    "TEO": (["PITd", "PITv", "VOT"], "TEO", "TEO"),
    "TE": (["CITd", "CITv", "AITd", "AITv"], "Te1", "TEO"),
}
LAYERS = ("L23", "L4", "L56")
MODEL_AREAS = ("V1", "V2", "V4", "IT")


def fetch(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        urllib.request.urlretrieve(f"{BASE}/{name}", data_dir / name)


def rows(path: Path):
    for row in csv.reader(open(path), delimiter="\t"):
        if row and not row[0].startswith("#"):
            yield row


def laminar_fractions(data_dir: Path) -> dict:
    """Mean thickness fractions (L2/3, L4, L5/6) per area, L1 excluded."""
    table = list(rows(data_dir / "laminar_thicknesses_macaque.csv"))
    header, table = table[0], table[1:]

    def value(row, key):
        i = header.index(key)
        return float(row[i]) if i < len(row) and row[i].strip() else None

    fractions = {}
    for row in table:
        l23 = value(row, "L2/3")
        if l23 is None and value(row, "L2") is not None:
            l23 = value(row, "L2") + (value(row, "L3") or 0)
        l4 = value(row, "L4")
        l56 = value(row, "L5/6")
        if l56 is None and None not in (value(row, "L5"), value(row, "L6")):
            l56 = value(row, "L5") + value(row, "L6")
        if None in (l23, l4, l56):
            continue
        total = l23 + l4 + l56
        fractions.setdefault(row[0], []).append((l23 / total, l4 / total, l56 / total))
    return {
        area: tuple(statistics.mean(f[i] for f in fs) for i in range(3))
        for area, fs in fractions.items()
    }


def neuron_counts(data_dir: Path) -> dict:
    """Neurons per area and laminar population, in millions."""
    surface = {r[0]: float(r[1]) for r in rows(data_dir / "cortical_surface.csv")}
    density = {
        r[0]: [float(r[i]) for i in (3, 5, 7)]  # L2/3, L4, L5/6 per mm^3
        for r in rows(data_dir / "NeuronalDensities_NeuN.csv")
        if len(r) > 7
    }
    thickness = laminar_fractions(data_dir)
    counts = {}
    for area, (fv_areas, density_key, thickness_key) in AREAS.items():
        area_mm2 = sum(surface[a] for a in fv_areas)
        depth_mm = TOTAL_THICKNESS[area] * (1 - L1_FRACTION)
        counts[area] = {
            layer: area_mm2 * depth_mm * thickness[thickness_key][i] * density[density_key][i] / 1e6
            for i, layer in enumerate(LAYERS)
        }
    counts["IT"] = {l: counts["TEO"][l] + counts["TE"][l] for l in LAYERS}
    return counts


def grid(dim: int) -> dict:
    """Spatial size per population: L4 at the area input, L2/3 and L5/6 after a 2x pool."""
    sizes, d = {}, dim
    for area in MODEL_AREAS:
        sizes[area] = {"L4": d, "L23": d // 2, "L56": d // 2}
        d //= 2
    return sizes


def channels(counts: dict, dim: int, alpha: float, c0: int) -> dict:
    """Channels proportional to (neurons per grid position)^alpha, V1 L4 = c0."""
    sizes = grid(dim)
    per_position = {
        (a, l): counts[a][l] / sizes[a][l] ** 2 for a in MODEL_AREAS for l in LAYERS
    }
    ref = per_position[("V1", "L4")]
    return {k: max(4, round(c0 * (v / ref) ** alpha)) for k, v in per_position.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--fetch", action="store_true", help="download the tables")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--c0", type=int, default=16)
    args = parser.parse_args()
    if args.fetch:
        fetch(args.data_dir)
        return

    counts = neuron_counts(args.data_dir)
    print("area    total[M]   L2/3   L4     L5/6   (fractions)")
    for area in ("V1", "V2", "V4", "TEO", "TE", "IT"):
        c = counts[area]
        total = sum(c.values())
        fr = " ".join(f"{c[l] / total:.2f}" for l in LAYERS)
        print(f"{area:5s} {total:9.1f}  " + "  ".join(f"{c[l]:5.1f}" for l in LAYERS) + f"   ({fr})")

    ch = channels(counts, args.dim, args.alpha, args.c0)
    sizes = grid(args.dim)
    print(f"\nchannels (alpha={args.alpha}, input {args.dim}px, V1 L4 = {args.c0})")
    for area in MODEL_AREAS:
        print(
            f"{area:3s} grid L4 {sizes[area]['L4']:3d}, L2/3+L5/6 {sizes[area]['L23']:3d}   "
            + "  ".join(f"{l}={ch[(area, l)]}" for l in LAYERS)
        )


if __name__ == "__main__":
    main()
