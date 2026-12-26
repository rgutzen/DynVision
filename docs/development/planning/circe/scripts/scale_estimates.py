"""Training-cost estimates for CIRCE sizes, calibrated against DyRCNNx8.

Counts multiply-accumulates (MACs) and stored activations per time step for a
CIRCE configuration, then converts them into time per training run and GPU
memory with factors measured on DyRCNNx8 (docs/reference/benchmarking.md).
See ../04-population-sizes.md §Training budget for the reasoning.

Usage:
    python scale_estimates.py DATA_DIR                    # scan of sizes
    python scale_estimates.py DATA_DIR --alpha 0.75 --c0 25 --v1-grid 112 --detail
DATA_DIR holds the tables fetched by population_estimates.py --fetch.
"""

import argparse
import math
from pathlib import Path

from population_estimates import LAYERS, MODEL_AREAS, neuron_counts

# --- Calibration (DyRCNNx8, recurrence "full", skip, 224 px, 20 steps) -------
# Measured by benchmarking.md: 1.00 min/epoch and 48 GB on an A100-80GB, FP32,
# batch 192, ImageNette train split (9,469 images).
# Counted by forward hooks on this branch (agent, 2026-11-12):
# 2.94 GMAC and 2.67 M conv-output elements per sample and time step.
N_TRAIN = 9469
REF_MACS, REF_ELEMS, REF_STEPS, REF_BATCH = 2.94e9, 2.67e6, 20, 192
MAC_PER_S = N_TRAIN * REF_STEPS * REF_MACS / 60.0  # ~9.3e12, fwd+bwd included
BYTES_PER_ELEM = 48e9 / (REF_BATCH * REF_STEPS * REF_ELEMS)  # ~4.7
# Topographic recurrences cost more than their MACs (gather/scatter on a
# "cortical sheet"). Relative to recurrence "none", benchmarking.md measures
# local +0.8 min and +17 GB, localdepthwise +1.1 min and +29 GB, over
# 0.94 M recurrent elements per sample and active step (17 of 20 steps).
_REC_ELEM_STEPS = N_TRAIN * 17 * 0.937e6
LOCAL_S_PER_ELEM = {"local": 48 / _REC_ELEM_STEPS, "localdepthwise": 66 / _REC_ELEM_STEPS}
LOCAL_B_PER_ELEM = {
    "local": 17e9 / (REF_BATCH * 17 * 0.937e6),
    "localdepthwise": 29e9 / (REF_BATCH * 17 * 0.937e6),
}

# --- CIRCE structure ----------------------------------------------------------
# Recurrence per population (05-missing-pathways.md, 04 §Recurrence).
RECURRENCE = {"L23": ("localdepthwise", 5), "L4": ("local", 3), "L56": ("localdepthwise", 5)}
# Kernel sizes per path (04-population-sizes.md §Kernel sizes).
K = {"ff": 3, "l4_l23": 3, "l23_l56": 1, "l56_l4": 1, "fb_l23": 3, "fb_l56": 5, "skip": 3}
SKIPS = [("V1", "V4"), ("V2", "IT")]


def v1_l4c(counts: dict) -> dict:
    """Reassign V1 layers 4A and 4B to L2/3, keeping 4C as the L4 population.

    4C is 247.5 of 586 um of V1's layer 4 (O'Kusky & Colonnier 1982, via the
    multi-area-model thickness table); the L4 density is taken as uniform.
    """
    c = dict(counts["V1"])
    share_4c = 247.5 / 586.0
    moved = c["L4"] * (1 - share_4c)
    counts = dict(counts)
    counts["V1"] = {"L23": c["L23"] + moved, "L4": c["L4"] - moved, "L56": c["L56"]}
    return counts


def grids(v1_grid: int) -> dict:
    """L4 at the area input; L2/3 and L5/6 after a 2x pool with ceil_mode."""
    sizes, d = {}, v1_grid
    for area in MODEL_AREAS:
        half = -(-d // 2)
        sizes[area] = {"L4": d, "L23": half, "L56": half}
        d = half
    return sizes


def nearest_square(n: float) -> int:
    """Topographic recurrences need square channel numbers (topographic_recurrence.py)."""
    return max(4, round(math.sqrt(n)) ** 2)


def channels(counts: dict, sizes: dict, alpha: float, c0: int) -> dict:
    per_pos = {(a, l): counts[a][l] / sizes[a][l] ** 2 for a in MODEL_AREAS for l in LAYERS}
    ref = per_pos[("V1", "L4")]
    ch = {}
    for key, v in per_pos.items():
        c = c0 * (v / ref) ** alpha
        rec = RECURRENCE[key[1]][0]
        ch[key] = nearest_square(c) if rec.startswith("local") else max(4, round(c))
    return ch


def cost(ch: dict, sizes: dict, in_res: int, stem_k: int = 7) -> dict:
    """MACs, conv-output elements and topographic elements per sample and step."""
    macs = elems = 0.0
    local_elems = {"local": 0.0, "localdepthwise": 0.0}

    def conv(cin, cout, k, out_hw):
        nonlocal macs, elems
        macs += cin * cout * k * k * out_hw**2
        elems += cout * out_hw**2

    for i, a in enumerate(MODEL_AREAS):
        g = sizes[a]
        src = (3, in_res) if i == 0 else (ch[(MODEL_AREAS[i - 1], "L23")], None)
        conv(src[0], ch[(a, "L4")], stem_k if i == 0 else K["ff"], g["L4"])       # path 1
        conv(ch[(a, "L4")], ch[(a, "L23")], K["l4_l23"], g["L4"])                # path 2 (pool after)
        conv(ch[(a, "L23")], ch[(a, "L56")], K["l23_l56"], g["L56"])             # path 3
        conv(ch[(a, "L56")], ch[(a, "L4")], K["l56_l4"], g["L56"])               # path 4 (upsample after)
        if i + 1 < len(MODEL_AREAS):
            b = MODEL_AREAS[i + 1]
            conv(ch[(b, "L56")], ch[(a, "L23")], K["fb_l23"], sizes[b]["L56"])   # path 5
            conv(ch[(b, "L56")], ch[(a, "L56")], K["fb_l56"], sizes[b]["L56"])   # path 6
        for layer in LAYERS:
            rtype, k = RECURRENCE[layer]
            c, hw = ch[(a, layer)], g[layer]
            if rtype == "full":
                conv(c, c, k, hw)
            elif rtype == "self":
                elems += c * hw**2
            elif rtype == "none":
                continue
            else:
                plane_k = max(3, (int(math.sqrt(c)) // 4) | 1)
                macs += plane_k**2 * c * hw**2
                if rtype == "localdepthwise":
                    conv(1, c, k, hw)  # depthwise: k*k MACs per output element
                local_elems[rtype] += c * hw**2
    for a, b in SKIPS:                                                            # path 7
        conv(ch[(a, "L23")], ch[(b, "L4")], K["skip"], sizes[b]["L4"])
    return {"macs": macs, "elems": elems, "local": local_elems}


def budget(c: dict, steps: int, epochs: int, batch: int) -> tuple:
    seconds = epochs * N_TRAIN * steps * (
        c["macs"] / MAC_PER_S
        + sum(c["local"][r] * LOCAL_S_PER_ELEM[r] for r in c["local"])
    )
    mem = batch * steps * (
        c["elems"] * BYTES_PER_ELEM
        + sum(c["local"][r] * LOCAL_B_PER_ELEM[r] for r in c["local"])
    )
    return seconds / 3600, mem / 1e9


def params(ch: dict) -> float:
    """Weights of all paths and recurrences, in millions (biases ignored)."""
    p = 3 * ch[("V1", "L4")] * 49
    for i, a in enumerate(MODEL_AREAS):
        if i:
            p += ch[(MODEL_AREAS[i - 1], "L23")] * ch[(a, "L4")] * K["ff"] ** 2
        p += ch[(a, "L4")] * ch[(a, "L23")] * K["l4_l23"] ** 2
        p += ch[(a, "L23")] * ch[(a, "L56")] + ch[(a, "L56")] * ch[(a, "L4")]
        if i + 1 < len(MODEL_AREAS):
            b = MODEL_AREAS[i + 1]
            p += ch[(b, "L56")] * (ch[(a, "L23")] * K["fb_l23"] ** 2 + ch[(a, "L56")] * K["fb_l56"] ** 2)
        for layer in LAYERS:
            rtype, k = RECURRENCE[layer]
            c = ch[(a, layer)]
            p += {"full": c * c * k * k, "localdepthwise": c * k * k}.get(rtype, 0)
    for a, b in SKIPS:
        p += ch[(a, "L23")] * ch[(b, "L4")] * K["skip"] ** 2
    return p / 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--c0", type=int)
    parser.add_argument("--v1-grid", type=int, default=112, help="V1 L4 grid (224 px input, stem stride 2)")
    parser.add_argument("--in-res", type=int, default=224)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()

    counts = v1_l4c(neuron_counts(args.data_dir))
    ref_h, ref_m = (REF_MACS / MAC_PER_S) * N_TRAIN * REF_STEPS * 300 / 3600, 48.0
    print(f"reference DyRCNNx8: {ref_h:.1f} h / 300 epochs, {ref_m:.0f} GB, 8.5 M params")
    alphas = [args.alpha] if args.alpha is not None else [0.5, 0.6, 0.75, 1.0]
    c0s = [args.c0] if args.c0 is not None else [16, 25, 36]
    grids_ = [args.v1_grid] if args.alpha is not None else [112, 56]
    print(f"{'alpha':>5} {'c0':>3} {'V1grid':>6} {'GMAC/step':>9} {'params[M]':>9} {'h/run':>6} {'GB@bs':>6}")
    for v1 in grids_:
        sizes = grids(v1)
        for alpha in alphas:
            for c0 in c0s:
                ch = channels(counts, sizes, alpha, c0)
                c = cost(ch, sizes, args.in_res)
                hours, gb = budget(c, args.steps, args.epochs, args.batch)
                print(f"{alpha:5.2f} {c0:3d} {v1:6d} {c['macs'] / 1e9:9.2f} {params(ch):9.2f} {hours:6.1f} {gb:6.0f}")
                if args.detail:
                    for a in MODEL_AREAS:
                        print(
                            f"    {a:3s} grid L4 {sizes[a]['L4']:3d} L23/L56 {sizes[a]['L23']:3d}  "
                            + "  ".join(f"{l}={ch[(a, l)]}" for l in LAYERS)
                        )


if __name__ == "__main__":
    main()
