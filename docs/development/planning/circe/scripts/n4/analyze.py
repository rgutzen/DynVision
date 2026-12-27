"""Summarize the N4 pilot runs in /tmp/circe-N4/runs (markdown tables to stdout)."""

import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

RUNS = Path("/tmp/circe-N4/runs")
DESIGNS = ["base", "path", "relay", "add", "slide", "s2"]
LABEL = {
    "base": "pop, mul, s1 (baseline)",
    "path": "nlmode=path",
    "relay": "nlmode=relay",
    "add": "fbint=add",
    "slide": "path + add (slide)",
    "s2": "supralin=2",
}
POPS = [f"{a}_{l}" for a in ("V1", "V2", "V4", "IT") for l in ("L4", "L23", "L56")]
TAIL = 0.7  # gradient shares: mean over train rows from 70% of the run on
CHANCE_MAX = 0.15
SILENT_MARGIN = 0.20


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(design, seed):
    stem = RUNS / f"{design}-s{seed}"
    if not stem.with_suffix(".json").exists():
        return None
    rows = list(csv.DictReader(open(stem.with_suffix(".csv"))))
    summary = json.load(open(stem.with_suffix(".json")))
    size = stem.with_suffix(".size.json")
    size = json.load(open(size)) if size.exists() else None
    full = stem.with_suffix(".val.json")
    full = json.load(open(full))["full"] if full.exists() else None
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    return dict(rows=rows, train=train, val=val[-1] if val else None, summary=summary, size=size, full=full)


def path_shares(row):
    """Squared-gradient-norm share of paths 4, 5, 6 and of the FF paths."""
    total = fnum(row["g.total"]) ** 2
    sq = {4: 0.0, 5: 0.0, 6: 0.0}
    for key, value in row.items():
        m = re.match(r"gw\.addfeedback_(V1|V2|V4|IT)_(L4|L23|L56)\.", key)
        if m and value != "":
            p = {"L4": 4, "L23": 5, "L56": 6}[m.group(2)]
            sq[p] += fnum(value) ** 2
    out = {p: sq[p] / total if total > 0 else float("nan") for p in sq}
    out["ff"] = fnum(row["g.ff"]) ** 2 / total if total > 0 else float("nan")
    return out


def mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return st.mean(xs) if xs else float("nan")


def sd(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return st.stdev(xs) if len(xs) > 1 else float("nan")


def fmt(x, d=2):
    return "–" if x is None or not math.isfinite(x) else f"{x:.{d}f}"


def silent_at(run, step):
    for r in run["train"]:
        if int(r["step"]) == step:
            return {p: fnum(r[f"silent.{p}"]) for p in POPS}
    return None


def main():
    data = {d: {s: load(d, s) for s in (0, 1, 2)} for d in DESIGNS}
    done = {d: [s for s in (0, 1, 2) if data[d][s]] for d in DESIGNS}
    print("## Runs done\n")
    for d in DESIGNS:
        print(f"- {d}: seeds {done[d]}")
    print()

    # Accuracy and divergence
    print("| Design | val acc (mean ± sd) | val acc, last step | seeds stopped (step) | max runaway, final train row | loss_ce final train | steps/h |")
    print("|---|---|---|---|---|---|---|")
    for d in DESIGNS:
        runs = [data[d][s] for s in done[d]]
        if not runs:
            continue
        acc = [fnum(r["val"]["acc"]) if r["val"] else float("nan") for r in runs]
        accl = [fnum(r["val"]["acc_last"]) if r["val"] else float("nan") for r in runs]
        stopped = [str(r["summary"]["stopped_at"]) for r in runs if r["summary"]["stopped_at"]]
        run_max = [max(fnum(r["train"][-1][f"runaway.{p}"]) for p in POPS) for r in runs]
        ce = [fnum(r["train"][-1]["loss_ce"]) for r in runs]
        sph = [r["summary"]["steps_per_hour"] for r in runs]
        print(
            f"| {LABEL[d]} | {fmt(mean(acc))} ± {fmt(sd(acc))} ({', '.join(fmt(a) for a in acc)}) "
            f"| {fmt(mean(accl))} | {len(stopped)}/{len(runs)} {('(' + ', '.join(stopped) + ')') if stopped else ''} "
            f"| {', '.join(fmt(x, 3) for x in run_max)} | {', '.join(fmt(x) for x in ce)} | {', '.join(str(x) for x in sph)} |"
        )
    print()

    # Full val split (reeval.py): accuracy, silent and runaway at step 700
    print("### Whole val split (3,925 images), end of training\n")
    print("| Design | acc (mean ± sd; seeds) | acc_last (mean) | max runaway over populations (seeds) | run's own 500-image acc (classes 0-1 only) |")
    print("|---|---|---|---|---|")
    for d in DESIGNS:
        runs = [data[d][s] for s in done[d] if data[d][s]["full"]]
        if not runs:
            continue
        acc = [r["full"]["acc"] for r in runs]
        accl = [r["full"]["acc_last"] for r in runs]
        ra = [max(r["full"][f"runaway.{p}"] for p in POPS) for r in runs]
        own = [fnum(r["val"]["acc"]) for r in runs]
        print(f"| {LABEL[d]} | {fmt(mean(acc))} ± {fmt(sd(acc))} ({', '.join(fmt(a) for a in acc)}) | {fmt(mean(accl))} "
              f"| {', '.join(fmt(x, 3) for x in ra)} | {', '.join(fmt(a) for a in own)} |")
    print()
    base_full = [data["base"][s]["full"] for s in done["base"] if data["base"][s]["full"]]
    print("### Silent share per population on the whole val split at step 700, seed mean\n")
    print("Each cell: share; (Δ own step 1, train batch; Δ baseline, val split), in points.\n")
    print("| Design | " + " | ".join(POPS) + " |")
    print("|---|" + "---|" * len(POPS))
    worst_full = {}
    for d in DESIGNS:
        runs = [data[d][s] for s in done[d] if data[d][s]["full"]]
        if not runs or not base_full:
            continue
        cells = []
        worst_full[d] = (-9, None)
        for p in POPS:
            last = mean([r["full"][f"silent.{p}"] for r in runs])
            first = mean([fnum(r["train"][0][f"silent.{p}"]) for r in runs])
            dbase = last - mean([b[f"silent.{p}"] for b in base_full])
            if dbase > worst_full[d][0]:
                worst_full[d] = (dbase, p)
            cells.append(f"{fmt(last)} ({100*(last-first):+.0f}; {100*dbase:+.0f})")
        print(f"| {LABEL[d]} | " + " | ".join(cells) + " |")
    print()
    print("Largest silent excess over the baseline, val split (points): " + "; ".join(
        f"{d} {100*w[0]:+.0f} ({w[1]})" for d, w in worst_full.items()))
    print()

    # Silent fractions: final train step, vs own step 1 and baseline same step
    base_runs = [data["base"][s] for s in done["base"]]
    print("### Silent fraction per population at the last step (train batch), seed mean\n")
    print("Rows: design. Each cell: silent share at the last step; (Δ own step 1; Δ baseline same step), in points.\n")
    print("| Design | " + " | ".join(POPS) + " |")
    print("|---|" + "---|" * len(POPS))
    worst = {}
    for d in DESIGNS:
        runs = [data[d][s] for s in done[d]]
        if not runs:
            continue
        cells = []
        worst[d] = (-1, None, None)
        for p in POPS:
            last = mean([fnum(r["train"][-1][f"silent.{p}"]) for r in runs])
            first = mean([fnum(r["train"][0][f"silent.{p}"]) for r in runs])
            # baseline at the same step as each run's last row
            bl = []
            for r in runs:
                step = int(r["train"][-1]["step"])
                for b in base_runs:
                    sb = silent_at(b, step)
                    if sb:
                        bl.append(sb[p])
            dbase = last - mean(bl)
            if math.isfinite(dbase) and dbase > worst[d][0]:
                worst[d] = (dbase, p, last)
            cells.append(f"{fmt(last)} ({100*(last-first):+.0f}; {100*dbase:+.0f})")
        print(f"| {LABEL[d]} | " + " | ".join(cells) + " |")
    print()
    print("Largest excess over the baseline at the same step (points): " + "; ".join(
        f"{d} {100*w[0]:+.0f} ({w[1]})" for d, w in worst.items()))
    print()

    # Silent trajectory: max over logged steps of (design - baseline) per pop
    print("### Largest seed-mean silent excess over the baseline at any logged step\n")
    for d in DESIGNS:
        runs = [data[d][s] for s in done[d]]
        if not runs or not base_runs or d == "base":
            continue
        steps = sorted({int(r["step"]) for r in runs[0]["train"]})
        best = (-1, None, None)
        for step in steps:
            for p in POPS:
                a = [silent_at(r, step) for r in runs]
                b = [silent_at(r, step) for r in base_runs]
                a = [x[p] for x in a if x]
                b = [x[p] for x in b if x]
                if a and b:
                    diff = mean(a) - mean(b)
                    if diff > best[0]:
                        best = (diff, p, step)
        print(f"- {d}: {100*best[0]:+.0f} points ({best[1]}, step {best[2]})")
    print()

    # Gradient shares
    print("### Gradient share (squared norm / total) of paths 4, 5, 6 and FF, late run mean\n")
    print("| Design | path 4 | path 5 | path 6 | paths 4–6 | FF (1–3) | paths 4–6 at step 1 |")
    print("|---|---|---|---|---|---|---|")
    for d in DESIGNS:
        runs = [data[d][s] for s in done[d]]
        if not runs:
            continue
        late = {k: [] for k in (4, 5, 6, "ff")}
        first = []
        for r in runs:
            last_step = int(r["train"][-1]["step"])
            rows = [x for x in r["train"] if int(x["step"]) >= TAIL * last_step]
            for k in late:
                late[k].append(mean([path_shares(x)[k] for x in rows]))
            s1 = path_shares(r["train"][0])
            first.append(s1[4] + s1[5] + s1[6])
        tot = [a + b + c for a, b, c in zip(late[4], late[5], late[6])]
        print(
            f"| {LABEL[d]} | {fmt(mean(late[4]), 4)} | {fmt(mean(late[5]), 4)} | {fmt(mean(late[6]), 4)} "
            f"| {fmt(mean(tot), 4)} ± {fmt(sd(tot), 4)} | {fmt(mean(late['ff']), 3)} | {fmt(mean(first), 4)} |"
        )
    print()

    # Surround suppression
    for key, title in (("fb", "with FB"), ("nofb", "FB off (paths 5, 6)")):
        print(f"### Surround suppression index of the center response, {title}, seed mean\n")
        print("| Design | " + " | ".join(POPS) + " |")
        print("|---|" + "---|" * len(POPS))
        for d in DESIGNS:
            runs = [data[d][s] for s in done[d] if data[d][s]["size"]]
            if not runs:
                continue
            cells = []
            for p in POPS:
                vals = [r["size"][key]["populations"][p]["ssi_pop"] for r in runs]
                cells.append(fmt(mean(vals)))
            print(f"| {LABEL[d]} | " + " | ".join(cells) + " |")
        print()
    print("### Channel-mean SSI (mean over channels of per-channel SSI), with FB\n")
    print("| Design | " + " | ".join(POPS) + " |")
    print("|---|" + "---|" * len(POPS))
    for d in DESIGNS:
        runs = [data[d][s] for s in done[d] if data[d][s]["size"]]
        if not runs:
            continue
        cells = [fmt(mean([r["size"]["fb"]["populations"][p]["ssi_channel_mean"] for r in runs])) for p in POPS]
        print(f"| {LABEL[d]} | " + " | ".join(cells) + " |")
    print()


if __name__ == "__main__":
    main()
