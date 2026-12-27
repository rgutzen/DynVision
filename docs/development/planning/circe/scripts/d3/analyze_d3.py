"""Summarize D3: eimode=c (and c+s2+all) against N4's baseline runs.

Baseline runs: /tmp/circe-N4/runs/base-s{0,1,2} (same driver, seeds, budget).
E/I runs: /tmp/circe-D3/runs/<design>-s<seed>.
Prints markdown tables.
"""

import csv
import json
import math
import re
import statistics as st
from pathlib import Path

RUNS = {
    "base": Path("/tmp/circe-N4/runs"),
    "c": Path("/tmp/circe-D3/runs"),
    "cs2all": Path("/tmp/circe-D3/runs"),
}
LABEL = {
    "base": "baseline (eimode=none)",
    "c": "eimode=c",
    "cs2all": "eimode=c, supralin=2, taumode=all",
}
E_POPS = [f"{a}_{l}" for a in ("V1", "V2", "V4", "IT") for l in ("L4", "L23", "L56")]
I_POPS = [f"{p}I" for p in E_POPS]
TAIL = 0.7


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return st.mean(xs) if xs else float("nan")


def sd(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return st.stdev(xs) if len(xs) > 1 else float("nan")


def fmt(x, d=2):
    return "–" if x is None or not math.isfinite(x) else f"{x:.{d}f}"


def load(design, seed):
    stem = RUNS[design] / f"{design}-s{seed}"
    if not stem.with_suffix(".json").exists():
        return None
    rows = list(csv.DictReader(open(stem.with_suffix(".csv"))))
    out = dict(
        train=[r for r in rows if r["split"] == "train"],
        val=[r for r in rows if r["split"] == "val"],
        summary=json.load(open(stem.with_suffix(".json"))),
    )
    for key, suffix in (("size", ".size.json"), ("full", ".val.json")):
        path = stem.with_suffix(suffix)
        out[key] = json.load(open(path)) if path.exists() else None
    return out


def group(name):
    """Gradient group of a parameter name, with the E/I groups split out."""
    if name.startswith("addinhib_"):
        return "inhib (I->E)"
    if name.startswith("addfeedback_"):
        target = name.split(".")[0][len("addfeedback_") :]
        return "fb into I" if target.endswith("I") else "fb into E"
    if name.startswith("addskip_"):
        return "skip"
    if name.startswith("classifier"):
        return "classifier"
    if ".recurrence." in name:
        return "recurrence"
    head = name.split(".")[0]
    if head.endswith("I"):
        return "E->I"
    return "ff"


GROUPS = ["ff", "recurrence", "fb into E", "fb into I", "E->I", "inhib (I->E)", "skip", "classifier"]


def grad_shares(row):
    sq = {}
    for key, value in row.items():
        if key.startswith("gw.") and value not in ("", None):
            g = group(key[3:])
            sq[g] = sq.get(g, 0.0) + fnum(value) ** 2
    total = sum(v for v in sq.values() if math.isfinite(v))
    return {g: sq.get(g, 0.0) / total if total > 0 else float("nan") for g in GROUPS}


def ff_rms(row, pop):
    """Gradient L2 norm of a population's FF conv weight (original if constrained)."""
    for key in (f"gw.{pop}.conv.weight", f"gw.{pop}.conv.parametrizations.weight.original"):
        if key in row and row[key] != "":
            return fnum(row[key])
    return float("nan")


def tail(train):
    n = len(train)
    return train[int(TAIL * n) :]


def main():
    designs = [d for d in RUNS if any(load(d, s) for s in (0, 1, 2))]
    data = {d: {s: load(d, s) for s in (0, 1, 2)} for d in designs}
    done = {d: [s for s in (0, 1, 2) if data[d][s]] for d in designs}
    print("Runs:", {d: done[d] for d in designs}, "\n")

    print("| Model | val acc, whole split (seeds) | acc_last | train loss_ce, last row (seeds) | stopped | steps/h |")
    print("|---|---|---|---|---|---|")
    for d in designs:
        runs = [data[d][s] for s in done[d]]
        acc = [r["full"]["full"]["acc"] if r["full"] else float("nan") for r in runs]
        accl = [r["full"]["full"]["acc_last"] if r["full"] else float("nan") for r in runs]
        ce = [fnum(r["train"][-1]["loss_ce"]) for r in runs]
        stop = [r["summary"]["stopped_at"] for r in runs]
        sph = [r["summary"]["steps_per_hour"] for r in runs]
        print(
            f"| {LABEL[d]} | {fmt(mean(acc), 3)} ± {fmt(sd(acc), 3)} ({', '.join(fmt(a, 3) for a in acc)}) "
            f"| {fmt(mean(accl), 3)} | {', '.join(fmt(x) for x in ce)} | {sum(s is not None for s in stop)}/{len(runs)} "
            f"| {', '.join(str(x) for x in sph)} |"
        )
    print()

    print("Training loss_ce (seed mean) at steps 100/300/500/700:\n")
    for d in designs:
        vals = []
        for step in (100, 300, 500, 700):
            xs = []
            for s in done[d]:
                rows = [r for r in data[d][s]["train"] if abs(int(r["step"]) - step) <= 20]
                xs.append(mean([fnum(r["loss_ce"]) for r in rows]))
            vals.append(fmt(mean(xs)))
        print(f"- {LABEL[d]}: {' / '.join(vals)}")
    print()

    print("Gradient health (train rows; seed means):\n")
    print("| Model | non-finite g rows | median g.total, first 10% | median g.total, last 30% | V1_L23 / IT_L23 FF grad norm, last 30% |")
    print("|---|---|---|---|---|")
    for d in designs:
        nonfin, first, last, ratio = [], [], [], []
        for s in done[d]:
            tr = data[d][s]["train"]
            g = [fnum(r["g.total"]) for r in tr]
            nonfin.append(sum(not math.isfinite(x) for x in g))
            first.append(st.median(g[: max(1, len(g) // 10)]))
            last.append(st.median([fnum(r["g.total"]) for r in tail(tr)]))
            ratio.append(mean([ff_rms(r, "V1_L23") / ff_rms(r, "IT_L23") for r in tail(tr)]))
        print(f"| {LABEL[d]} | {sum(nonfin)} | {fmt(mean(first), 3)} | {fmt(mean(last), 3)} | {fmt(mean(ratio), 2)} |")
    print()

    print("Squared-gradient share per group, last 30% of the run (seed mean):\n")
    print("| Model | " + " | ".join(GROUPS) + " |")
    print("|---|" + "---|" * len(GROUPS))
    for d in designs:
        shares = {g: [] for g in GROUPS}
        for s in done[d]:
            rows = [grad_shares(r) for r in tail(data[d][s]["train"])]
            for g in GROUPS:
                shares[g].append(mean([r[g] for r in rows]))
        print(f"| {LABEL[d]} | " + " | ".join(fmt(mean(shares[g]), 3) for g in GROUPS) + " |")
    print()

    print("Silent / runaway fraction per population, whole val split at step 700 (seed mean):\n")
    pops = E_POPS
    print("| Model | " + " | ".join(pops) + " |")
    print("|---|" + "---|" * len(pops))
    for d in designs:
        cells = []
        for p in pops:
            si = [data[d][s]["full"]["full"].get(f"silent.{p}", float("nan")) for s in done[d] if data[d][s]["full"]]
            ru = [data[d][s]["full"]["full"].get(f"runaway.{p}", float("nan")) for s in done[d] if data[d][s]["full"]]
            cells.append(f"{fmt(mean(si))}/{fmt(mean(ru))}")
        print(f"| {LABEL[d]} | " + " | ".join(cells) + " |")
    for d in designs:
        if d == "base":
            continue
        cells = []
        for p in I_POPS:
            si = [data[d][s]["full"]["full"].get(f"silent.{p}", float("nan")) for s in done[d] if data[d][s]["full"]]
            ru = [data[d][s]["full"]["full"].get(f"runaway.{p}", float("nan")) for s in done[d] if data[d][s]["full"]]
            cells.append(f"{fmt(mean(si))}/{fmt(mean(ru))}")
        print(f"| {LABEL[d]}, I partners | " + " | ".join(cells) + " |")
    print()

    print("Silent share, train batch: step 1 and last step, E populations (seed mean):\n")
    for d in designs:
        first = {p: mean([fnum(data[d][s]["train"][0][f"silent.{p}"]) for s in done[d]]) for p in E_POPS}
        lastv = {p: mean([fnum(data[d][s]["train"][-1][f"silent.{p}"]) for s in done[d]]) for p in E_POPS}
        print(f"- {LABEL[d]}: step 1 " + ", ".join(f"{p} {fmt(first[p])}" for p in E_POPS))
        print(f"  last: " + ", ".join(f"{p} {fmt(lastv[p])}" for p in E_POPS))
    print()

    print("Surround suppression, SSI of the population curve (seed mean; FB on / FB off):\n")
    print("| Model | " + " | ".join(E_POPS) + " |")
    print("|---|" + "---|" * len(E_POPS))
    for d in designs:
        cells = []
        for p in E_POPS:
            on = [data[d][s]["size"]["fb"]["populations"][p]["ssi_pop"] for s in done[d] if data[d][s]["size"]]
            off = [data[d][s]["size"]["nofb"]["populations"][p]["ssi_pop"] for s in done[d] if data[d][s]["size"]]
            cells.append(f"{fmt(mean(on))}/{fmt(mean(off))}")
        print(f"| {LABEL[d]} | " + " | ".join(cells) + " |")
    print()
    print("Per-channel mean SSI (FB on), seed mean:\n")
    for d in designs:
        cells = []
        for p in E_POPS:
            on = [data[d][s]["size"]["fb"]["populations"][p]["ssi_channel_mean"] for s in done[d] if data[d][s]["size"]]
            cells.append(f"{p} {fmt(mean(on))}")
        print(f"- {LABEL[d]}: " + ", ".join(cells))


if __name__ == "__main__":
    main()
