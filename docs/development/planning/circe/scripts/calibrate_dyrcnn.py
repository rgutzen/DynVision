"""Calibrate the temporal measures on DyRCNNx8's per-seed test data (B2).

C5's metrics (``onset_latency``, ``decay_time``, ``late_response``) and the
older ``peak_ratio``, ``summed_response`` and ``peak_time`` of
``dynvision.visualization.plot_dynamics`` are applied to the per-seed
``test_data.csv`` files of DyRCNNx8 in ``reports/{response,duration,contrast,
interval}``. For each measure and area the script gives the mean, the SD over
seeds and the SD over samples, and, for each ``rctype`` and ``rctarget``
variant, the difference from the baseline in units of seed SD.

Three **regimes** (training settings of the models) are available:

| Regime | Models | Folders |
|---|---|---|
| ``M`` | activity loss 1.0, presentation pattern 1011 | ``tsteps=20+dt=2``, March 2026 |
| ``D`` | activity loss 0.0002, pattern 1 (DyRCNN default) | ``tsteps=20+dt=2`` |
| ``N`` | activity loss 1.0, pattern 1, new time base | ``tsim=40+dt=2``, December 2026 |

``M`` is the regime the manuscript states for its dynamics figures
(``main.tex``, §Comparison to Neural Data). ``response`` has variant scans
only in ``D``; in ``M`` it has the activity-loss scan of ``rctype=full``,
``rctarget=output``.

The per-sample and per-seed values come from the same private helpers as
``calculate_metrics`` and ``metric_summary`` (``_trace_metrics``,
``_normalize_summed``), computed once per group for all four areas. ``check``
compares them with the public functions on a small file.

Scalars per measure (the definitions of ``predictions.md`` §Measures where it
has one):

| Scalar | Experiment | Definition |
|---|---|---|
| ``onset_latency`` | response | half-peak latency, 60 ms stimulus |
| ``decay_time`` | response | 1/e decay after the 60 ms stimulus |
| ``late_response`` | response | mean evoked response, second half of the stimulus |
| ``peak_time`` | response | time of the peak after onset |
| ``onset_latency@c1``, ``peak_time@c1`` | contrast | at contrast 1.0 |
| ``onset_latency_dc``, ``peak_time_dc`` | contrast | contrast 0.1 minus contrast 1.0 |
| ``peak_ratio@2-8ms`` | interval | mean over intervals 2–8 ms |
| ``summed_slope`` | duration | slope k of log summed evoked response vs. log duration |

Example:
    ```bash
    ~/.miniforge3/envs/dynvision/bin/python -I calibrate_dyrcnn.py run \\
        --regimes M D --output /tmp/circe-B2/out --jobs 4
    ~/.miniforge3/envs/dynvision/bin/python -I calibrate_dyrcnn.py report \\
        --input /tmp/circe-B2/out
    ~/.miniforge3/envs/dynvision/bin/python -I calibrate_dyrcnn.py check
    ```
"""

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# The worktree's dynvision, not an installed copy of another branch
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))

logger = logging.getLogger("calibrate_dyrcnn")

REPORTS = Path.home() / "01_PROJECTS" / "Modeling_Dynamical_Vision" / "reports"
AREAS = ("V1", "V2", "V4", "IT")
SEEDS = (7000, 7001, 7002)
STATUS = "imagenette:all_trained-best"

#: Training settings of the three regimes (see the module docstring)
REGIMES = {
    "M": dict(time="tsteps=20", alpha="1.0", pattern="1011"),
    "D": dict(time="tsteps=20", alpha="0.0002", pattern="1"),
    "N": dict(time="tsim=40", alpha="1.0", pattern="1"),
}

#: Value of each scan category that counts as the baseline
BASELINE = {"rctype": "full", "rctarget": "output", "activityloss": "1.0"}

#: Per experiment: legacy name of the parameter column, and the metrics applied
EXPERIMENTS = {
    "response": (
        "stim",
        ("onset_latency", "decay_time", "late_response", "peak_time"),
    ),
    "interval": ("interval", ("peak_ratio",)),
    "duration": ("stim", ("summed_response", "onset_latency")),
    "contrast": ("contrast", ("onset_latency", "peak_time")),
}

#: (regime, experiment, scan category) of every job
JOBS: List[Tuple[str, str, str]] = (
    [
        ("M", e, s)
        for e in ("interval", "duration", "contrast")
        for s in ("rctype", "rctarget")
    ]
    + [("M", "response", "activityloss")]
    + [("D", "response", s) for s in ("rctype", "rctarget")]
    + [("D", e, "rctype") for e in ("interval", "duration", "contrast")]
    + [
        ("N", e, s)
        for e in ("interval", "duration", "contrast")
        for s in ("rctype", "rctarget")
    ]
)

#: Scalars per experiment: (name, metric, kind, argument)
#: kinds: value (single parameter value), at (value at a parameter),
#: diff (value at the first parameter minus the second), mean_range (mean over
#: a closed range of parameter values), slope (log-log slope over all values)
SCALARS = {
    "response": [
        ("onset_latency", "onset_latency", "value", None),
        ("decay_time", "decay_time", "value", None),
        ("late_response", "late_response", "value", None),
        ("peak_time", "peak_time", "value", None),
    ],
    "contrast": [
        ("onset_latency@c1", "onset_latency", "at", 1.0),
        ("peak_time@c1", "peak_time", "at", 1.0),
        ("onset_latency_dc", "onset_latency", "diff", (0.1, 1.0)),
        ("peak_time_dc", "peak_time", "diff", (0.1, 1.0)),
    ],
    "interval": [("peak_ratio@2-8ms", "peak_ratio", "mean_range", (2.0, 8.0))],
    "duration": [("summed_slope", "summed_response", "slope", None)],
}

#: Report order, unit and the experiment a scalar comes from
SCALAR_INFO = [
    ("onset_latency", "ms", "response"),
    ("onset_latency@c1", "ms", "contrast"),
    ("onset_latency_dc", "ms", "contrast"),
    ("decay_time", "ms", "response"),
    ("late_response", "response units", "response"),
    ("peak_time", "ms", "response"),
    ("peak_time@c1", "ms", "contrast"),
    ("peak_time_dc", "ms", "contrast"),
    ("peak_ratio@2-8ms", "ratio", "interval"),
    ("summed_slope", "log-log slope", "duration"),
]

_DROP_COLUMNS = (
    "guess_index",
    "image_index",
    "first_label_confidence",
    "guess_confidence",
    "accuracy",
    "accuracy_top3",
    "accuracy_top5",
)


@dataclass(frozen=True)
class Job:
    """One scan of one experiment in one regime."""

    regime: str
    experiment: str
    scan: str
    seeds: Tuple[int, ...] = SEEDS

    def folder(self, seed: int) -> Path:
        """Folder of the models' test data for one seed."""
        r = REGIMES[self.regime]
        rctype = "*" if self.scan == "rctype" else "full"
        rctarget = "*" if self.scan == "rctarget" else "output"
        alpha = "*" if self.scan == "activityloss" else r["alpha"]
        name = (
            f"DyRCNNx8:{r['time']}+dt=2+tau=5+tff=0+trc=6+tsk=0+lossrt=4"
            f"+activityloss={alpha}+pattern={r['pattern']}+rctype={rctype}"
            f"+rctarget={rctarget}+skip=true+feedback=false_{seed}"
        )
        return REPORTS / self.experiment / name / STATUS / "test_data.csv"

    def files(self) -> List[Path]:
        """Existing test-data files; a missing one raises."""
        paths = [self.folder(s) for s in self.seeds]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing: {missing[0]}")
        return paths


def read_result(path) -> pd.DataFrame:
    """Read one ``test_data.csv`` without the ``*_std`` and classifier columns.

    The variant ``rctype=none`` is written as an empty field, which pandas
    reads as missing and ``groupby`` then drops. It becomes ``'none'`` here.
    """
    header = pd.read_csv(path, nrows=0).columns
    use = [c for c in header if not c.endswith("_std") and c not in _DROP_COLUMNS]
    converters = {
        c: (lambda s: s or "none") for c in ("rctype", "rctarget") if c in use
    }
    df = pd.read_csv(path, usecols=use, converters=converters, low_memory=False)
    for column in ("rctype", "rctarget", "activityloss"):
        if column in df.columns:
            df[column] = df[column].astype(str)
    return df


def parameter_column(df: pd.DataFrame, experiment: str) -> str:
    """Millisecond column of the experiment's parameter in a loaded table."""
    from dynvision.utils.visualization_utils import ms_parameter_key

    legacy = EXPERIMENTS[experiment][0]
    if legacy in df.columns:
        return ms_parameter_key(df, legacy)
    ms = f"t{legacy}"
    if ms in df.columns:
        return ms
    raise KeyError(f"no parameter column for {experiment}: {list(df.columns)}")


def iter_groups(df, layers, parameter, category):
    """Yield ``(key, times, traces, stimulus_on, dt)`` per (category, seed, parameter).

    ``traces[layer]`` is ``[n_samples, time]``; ``sample_index`` is the row
    index of the group's samples (returned as ``samples``).
    """
    from dynvision.processing.time_base import TIME_MS
    from dynvision.utils.visualization_utils import stimulus_on_by_time

    columns = [f"{layer}_response_avg" for layer in layers]
    for key, group in df.groupby([category, "seed", parameter], sort=False):
        wide = group.pivot_table(
            index="sample_index", columns=TIME_MS, values=columns, aggfunc="mean"
        )
        times = np.sort(group[TIME_MS].unique()).astype(float)
        traces = {
            layer: wide[f"{layer}_response_avg"].reindex(columns=times).values
            for layer in layers
        }
        stimulus_on = stimulus_on_by_time(group, TIME_MS).reindex(times).values
        dt = float(group["dt"].iloc[0])
        yield key, times, traces, stimulus_on, dt, wide.index.values


def compute_metrics(df, experiment, parameter, category, layers=AREAS):
    """Per-seed and per-sample values of the experiment's metrics.

    Returns:
        ``(seed_rows, samples)``: ``seed_rows`` has one row per (category,
        seed, parameter value, layer, metric) with the metric of the
        sample-averaged trace; ``samples`` maps that key to a Series of
        per-sample values (NaN where undefined), indexed by ``sample_index``.
        ``summed_response`` is normalized as in ``calculate_metrics`` and
        ``metric_summary``.
    """
    from dynvision.visualization.plot_dynamics import _trace_metrics

    metrics = EXPERIMENTS[experiment][1]
    rows, samples = [], {}
    for key, times, traces, on, dt, index in iter_groups(
        df, layers, parameter, category
    ):
        cat, seed, value = key
        for layer in layers:
            for metric in metrics:
                if metric == "peak_ratio" and value == 0:
                    continue
                try:
                    seed_value = _trace_metrics(
                        times, np.nanmean(traces[layer], axis=0), on, dt, metric
                    )[0]
                except ValueError:
                    seed_value = np.nan
                try:
                    per_sample = _trace_metrics(times, traces[layer], on, dt, metric)
                except ValueError:
                    per_sample = np.full(len(index), np.nan)
                rows.append((cat, seed, value, layer, metric, seed_value))
                samples[(cat, seed, value, layer, metric)] = pd.Series(
                    per_sample, index=index
                )
    seed_rows = pd.DataFrame(
        rows, columns=[category, "seed", parameter, "layer", "metric", "value"]
    )
    if "summed_response" in metrics:
        seed_rows, samples = _normalize_summed_all(
            seed_rows, samples, category, parameter
        )
    return seed_rows, samples


def _normalize_summed_all(seed_rows, samples, category, parameter):
    """Divide summed responses by their maximum over parameter values.

    Per seed value: the maximum within (category, seed, layer). Per sample
    value: the maximum within (category, seed, layer, sample). A maximum that
    is not positive gives 0, as in ``plot_dynamics._normalize_summed``.
    """
    from dynvision.visualization.plot_dynamics import _normalize_summed

    mask = seed_rows["metric"] == "summed_response"
    sub = seed_rows[mask]
    seed_rows.loc[mask, "value"] = _normalize_summed(
        sub["value"].values,
        [sub[category].values, sub["seed"].values, sub["layer"].values],
    ).values
    groups: Dict[tuple, list] = {}
    for key in samples:
        if key[4] == "summed_response":
            groups.setdefault((key[0], key[1], key[3]), []).append(key)
    for keys in groups.values():
        wide = pd.DataFrame({k[2]: samples[k] for k in keys})
        maxima = wide.max(axis=1)
        normalized = wide.div(maxima, axis=0).where(maxima > 0, 0.0)
        for k in keys:
            samples[k] = normalized[k[2]]
    return seed_rows, samples


def condition_table(seed_rows, samples, category, parameter, regime, experiment, scan):
    """Per (category, parameter value, layer, metric): the ``metric_summary`` columns."""
    out = []
    per_seed = seed_rows.groupby([category, parameter, "layer", "metric"], sort=False)[
        "value"
    ].agg(mean_over_seeds="mean", sd_over_seeds="std", n_seeds="count")
    pooled: Dict[tuple, list] = {}
    for (cat, seed, value, layer, metric), series in samples.items():
        pooled.setdefault((cat, value, layer, metric), []).append(series.values)
    for key, values in pooled.items():
        v = np.concatenate(values)
        finite = v[np.isfinite(v)]
        out.append(
            key
            + (
                finite.mean() if finite.size else np.nan,
                np.median(finite) if finite.size else np.nan,
                finite.std(ddof=1) if finite.size > 1 else np.nan,
                finite.size,
                v.size,
            )
        )
    sample_stats = pd.DataFrame(
        out,
        columns=[
            category,
            parameter,
            "layer",
            "metric",
            "mean_over_samples",
            "median_over_samples",
            "sd_over_samples",
            "n_valid",
            "n_samples",
        ],
    ).set_index([category, parameter, "layer", "metric"])
    table = per_seed.join(sample_stats).reset_index()
    table = table.rename(
        columns={category: "group_value", parameter: "parameter_value"}
    )
    table.insert(0, "regime", regime)
    table.insert(1, "experiment", experiment)
    table.insert(2, "scan", scan)
    return table


def _reduce(wide: pd.DataFrame, kind: str, arg) -> pd.Series:
    """Reduce a [rows, parameter values] frame to one value per row."""
    cols = [float(c) for c in wide.columns]
    wide = wide.set_axis(cols, axis=1)
    if kind == "value":
        if len(cols) != 1:
            raise ValueError(f"'value' needs one parameter value, found {cols}")
        return wide.iloc[:, 0]
    if kind == "at":
        return wide[arg] if arg in cols else wide.iloc[:, 0] * np.nan
    if kind == "diff":
        hi, lo = arg
        return wide[hi] - wide[lo]
    if kind == "mean_range":
        keep = [c for c in cols if arg[0] <= c <= arg[1]]
        return wide[keep].mean(axis=1)
    if kind == "slope":
        x = np.log(np.array(cols))
        y = np.log(wide.where(wide > 0)).values  # NaN unless every duration is > 0
        xc = x - x.mean()
        yc = y - y.mean(axis=1, keepdims=True)
        return pd.Series((yc * xc).sum(axis=1) / (xc**2).sum(), index=wide.index)
    raise ValueError(kind)


def scalar_tables(seed_rows, samples, category, parameter, regime, experiment, scan):
    """Scalars per seed, and their statistics over pooled samples."""
    seed_out, sample_out = [], []
    for name, metric, kind, arg in SCALARS[experiment]:
        for layer in AREAS:
            sub = seed_rows[
                (seed_rows["metric"] == metric) & (seed_rows["layer"] == layer)
            ]
            for (cat, seed), g in sub.groupby([category, "seed"], sort=False):
                wide = g.pivot(index="seed", columns=parameter, values="value")
                val = _reduce(wide, kind, arg).iloc[0]
                seed_out.append(
                    (regime, experiment, scan, cat, seed, layer, name, val)
                )
            for cat in sub[category].unique():
                pooled = []
                for seed in sub["seed"].unique():
                    keys = [
                        k
                        for k in samples
                        if k[0] == cat
                        and k[1] == seed
                        and k[3] == layer
                        and k[4] == metric
                    ]
                    if not keys:
                        continue
                    wide = pd.DataFrame({k[2]: samples[k] for k in keys})
                    pooled.append(_reduce(wide, kind, arg).values)
                v = np.concatenate(pooled)
                finite = v[np.isfinite(v)]
                sample_out.append(
                    (
                        regime,
                        experiment,
                        scan,
                        cat,
                        layer,
                        name,
                        finite.mean() if finite.size else np.nan,
                        np.median(finite) if finite.size else np.nan,
                        finite.std(ddof=1) if finite.size > 1 else np.nan,
                        finite.size,
                        v.size,
                    )
                )
    seeds = pd.DataFrame(
        seed_out,
        columns=[
            "regime",
            "experiment",
            "scan",
            "group_value",
            "seed",
            "layer",
            "scalar",
            "value",
        ],
    )
    stats = pd.DataFrame(
        sample_out,
        columns=[
            "regime",
            "experiment",
            "scan",
            "group_value",
            "layer",
            "scalar",
            "mean_over_samples",
            "median_over_samples",
            "sd_over_samples",
            "n_valid",
            "n_samples",
        ],
    )
    return seeds, stats


def run_job(job: Job) -> Dict[str, pd.DataFrame]:
    """Load one job's files and compute its tables."""
    import torch

    torch.set_num_threads(1)
    from dynvision.utils.visualization_utils import load_result_data

    logging.basicConfig(level=logging.WARNING)
    df = load_result_data(job.files(), read=read_result)
    category = job.scan
    parameter = parameter_column(df, job.experiment)
    # Values as strings, so that 'none', '1.0' and 'output' compare alike
    df[category] = df[category].astype(str)
    seed_rows, samples = compute_metrics(df, job.experiment, parameter, category)
    conditions = condition_table(
        seed_rows, samples, category, parameter, job.regime, job.experiment, job.scan
    )
    scalars_seed, scalars_sample = scalar_tables(
        seed_rows, samples, category, parameter, job.regime, job.experiment, job.scan
    )
    seed_rows = seed_rows.rename(
        columns={category: "group_value", parameter: "parameter_value"}
    )
    seed_rows.insert(0, "regime", job.regime)
    seed_rows.insert(1, "experiment", job.experiment)
    seed_rows.insert(2, "scan", job.scan)
    logger.warning(f"done {job.regime} {job.experiment} {job.scan}")
    return dict(
        per_seed=seed_rows,
        conditions=conditions,
        scalars_seed=scalars_seed,
        scalars_sample=scalars_sample,
    )


def command_run(args) -> None:
    """Run the jobs of the chosen regimes and write the four tables."""
    global REPORTS
    REPORTS = args.reports
    jobs = [
        Job(*j)
        for j in JOBS
        if j[0] in args.regimes and (not args.experiments or j[1] in args.experiments)
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    if args.jobs <= 1:
        results = [run_job(j) for j in jobs]
    else:
        import multiprocessing as mp

        with ProcessPoolExecutor(
            args.jobs,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(args.reports,),
        ) as pool:
            results = list(pool.map(run_job, jobs))
    for name in ("per_seed", "conditions", "scalars_seed", "scalars_sample"):
        table = pd.concat([r[name] for r in results], ignore_index=True)
        table.to_csv(args.output / f"{name}.csv", index=False)
        logger.warning(f"wrote {name}.csv: {len(table)} rows")


def _init_worker(reports: Path) -> None:
    global REPORTS
    REPORTS = reports


# ----------------------------------------------------------------- report


def read_table(directories, name: str) -> pd.DataFrame:
    """Concatenate one table (``name.csv``) of the ``run`` output directories.

    The scan values stay strings.
    """
    frames = [
        pd.read_csv(Path(d) / f"{name}.csv", dtype={"regime": str, "group_value": str})
        for d in directories
    ]
    return pd.concat(frames, ignore_index=True)


def seed_summary(scalars_seed: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over seeds per (regime, experiment, scan, group, layer, scalar)."""
    keys = ["regime", "experiment", "scan", "group_value", "layer", "scalar"]
    return (
        scalars_seed.groupby(keys, sort=False)["value"]
        .agg(mean="mean", sd_seeds="std", n_seeds="count")
        .reset_index()
    )


def full_summary(input_dirs) -> pd.DataFrame:
    """Seed summary joined with the sample statistics."""
    seeds = seed_summary(read_table(input_dirs, "scalars_seed"))
    samples = read_table(input_dirs, "scalars_sample")
    keys = ["regime", "experiment", "scan", "group_value", "layer", "scalar"]
    return seeds.merge(samples, on=keys, how="left")


def _fmt(x, digits=3) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:.{digits}g}"


def baseline_rows(summary: pd.DataFrame, scalar: str) -> pd.DataFrame:
    """Baseline row per (regime, area) for a scalar; first scan that has one."""
    s = summary[summary["scalar"] == scalar]
    rows = []
    for regime in REGIMES:
        for scan, base in BASELINE.items():
            part = s[
                (s["regime"] == regime)
                & (s["scan"] == scan)
                & (s["group_value"] == base)
            ]
            if not part.empty:
                rows.append(part.assign(source=f"{regime}/{scan}={base}"))
                break
    return pd.concat(rows) if rows else pd.DataFrame()


def table_baseline(summary: pd.DataFrame, scalar: str, unit: str) -> str:
    """Markdown table: mean, SD over seeds, SD over samples per regime and area."""
    rows = baseline_rows(summary, scalar)
    if rows.empty:
        return "_no data_\n"
    lines = [
        f"| Regime (scan = baseline) | Area | Mean ({unit}) | SD seeds | SD samples | SD seeds / SD samples | seeds | valid samples |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in rows.iterrows():
        ratio = (
            r["sd_seeds"] / r["sd_over_samples"] if r["sd_over_samples"] else np.nan
        )
        lines.append(
            f"| {r['source']} | {r['layer']} | {_fmt(r['mean'])} | {_fmt(r['sd_seeds'])} | "
            f"{_fmt(r['sd_over_samples'])} | {_fmt(ratio, 2)} | {int(r['n_seeds'])} | "
            f"{int(r['n_valid'])}/{int(r['n_samples'])} |"
        )
    return "\n".join(lines) + "\n"


def delta_in_sd(base: pd.Series, var: pd.Series) -> float:
    """(variant mean - baseline mean) / pooled seed SD of the two arms."""
    sd = np.sqrt((base["sd_seeds"] ** 2 + var["sd_seeds"] ** 2) / 2)
    if not np.isfinite(sd) or sd == 0:
        return np.nan
    return (var["mean"] - base["mean"]) / sd


def table_variants(
    summary: pd.DataFrame, scalar: str, unit: str, regime: str, scan: str
) -> Optional[str]:
    """Markdown table: variant minus baseline, in the unit and in pooled seed SD.

    A cell reads ``Δ (Δ/SD)``. The Δ/SD is ``–`` where a pooled SD is zero or
    undefined (an arm with fewer than two defined seeds, or a quantized
    value that is the same in every seed).
    """
    s = summary[
        (summary["scalar"] == scalar)
        & (summary["regime"] == regime)
        & (summary["scan"] == scan)
    ]
    if s.empty:
        return None
    base_value = BASELINE[scan]
    variants = [v for v in s["group_value"].unique() if v != base_value]
    lines = [
        f"| {scan} (Δ in {unit}, and in seed SD) | " + " | ".join(AREAS) + " |",
        "|---|" + "---|" * len(AREAS),
    ]
    for v in variants:
        cells = []
        for area in AREAS:
            b = s[(s["layer"] == area) & (s["group_value"] == base_value)]
            w = s[(s["layer"] == area) & (s["group_value"] == v)]
            if b.empty or w.empty or not np.isfinite(w.iloc[0]["mean"]):
                cells.append("–")
                continue
            raw = w.iloc[0]["mean"] - b.iloc[0]["mean"]
            d = delta_in_sd(b.iloc[0], w.iloc[0])
            if np.isfinite(d):
                mark = "*" if abs(d) >= T_CRIT_SD else ""
                cells.append(f"{raw:+.3g} ({d:+.1f}{mark})")
            else:
                cells.append(f"{raw:+.3g} (–)")
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    sds = []
    for area in AREAS:
        b = s[(s["layer"] == area) & (s["group_value"] == base_value)]
        sds.append(_fmt(b.iloc[0]["sd_seeds"]) if not b.empty else "–")
    lines.append(f"| _SD of baseline `{base_value}`_ | " + " | ".join(sds) + " |")
    return "\n".join(lines) + "\n"


def _critical_sd(n_seeds: int = 3, alpha: float = 0.05) -> float:
    """|difference| / pooled SD at which a two-sample t test (equal n) reaches alpha."""
    from scipy import stats

    return float(stats.t.ppf(1 - alpha / 2, 2 * n_seeds - 2) / np.sqrt(n_seeds / 2))


T_CRIT_SD = _critical_sd()


def ordering_table(scalars_seed: pd.DataFrame, scalar: str) -> str:
    """Seeds with V1 < V2 < V4 < IT, and mean latency per area, per regime and variant."""
    s = scalars_seed[scalars_seed["scalar"] == scalar]
    lines = [
        "| Regime / scan = value | V1 | V2 | V4 | IT | seeds with V1 < V2 < V4 < IT | smallest adjacent gap over seeds |",
        "|---|---|---|---|---|---|---|",
    ]
    for (regime, scan, value), g in s.groupby(
        ["regime", "scan", "group_value"], sort=False
    ):
        wide = g.pivot(index="seed", columns="layer", values="value")[list(AREAS)]
        strict = int(((wide.diff(axis=1).iloc[:, 1:] > 0).all(axis=1)).sum())
        gap = wide.diff(axis=1).iloc[:, 1:].min().min()
        means = wide.mean()
        lines.append(
            f"| {regime} / {scan} = {value} | "
            + " | ".join(_fmt(means[a]) for a in AREAS)
            + f" | {strict}/{len(wide)} | {_fmt(gap)} |"
        )
    return "\n".join(lines) + "\n"


#: Curves of the baseline per parameter value: (experiment, metric, parameter name)
CURVES = [
    ("interval", "peak_ratio", "interval (ms)"),
    ("duration", "summed_response", "duration (ms)"),
    ("contrast", "peak_time", "contrast"),
    ("contrast", "onset_latency", "contrast"),
]


def table_curve(
    conditions: pd.DataFrame, regime: str, experiment: str, metric: str, name: str
) -> Optional[str]:
    """Baseline metric per parameter value and area: mean over seeds ± seed SD."""
    base = conditions[
        (conditions["regime"] == regime)
        & (conditions["experiment"] == experiment)
        & (conditions["metric"] == metric)
        & (conditions["scan"] == "rctype")
        & (conditions["group_value"] == BASELINE["rctype"])
    ]
    if base.empty:
        return None
    lines = [f"| {name} | " + " | ".join(AREAS) + " |", "|---|" + "---|" * len(AREAS)]
    for value, g in base.groupby("parameter_value", sort=True):
        cells = []
        for area in AREAS:
            r = g[g["layer"] == area]
            cells.append(
                f"{r.iloc[0]['mean_over_seeds']:.3g} ± {r.iloc[0]['sd_over_seeds']:.2g}"
                if not r.empty
                else "–"
            )
        lines.append(f"| {value:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def step_table(scalars_seed: pd.DataFrame, scalar: str) -> str:
    """Latency steps between adjacent areas for the baseline: mean ± SD over seeds."""
    s = scalars_seed[scalars_seed["scalar"] == scalar]
    lines = [
        "| Regime (scan = baseline) | V2 − V1 | V4 − V2 | IT − V4 | IT − V1 |",
        "|---|---|---|---|---|",
    ]
    for regime in REGIMES:
        for scan, base in BASELINE.items():
            g = s[
                (s["regime"] == regime)
                & (s["scan"] == scan)
                & (s["group_value"] == base)
            ]
            if g.empty:
                continue
            w = g.pivot(index="seed", columns="layer", values="value")[list(AREAS)]
            steps = pd.DataFrame(
                {
                    "a": w["V2"] - w["V1"],
                    "b": w["V4"] - w["V2"],
                    "c": w["IT"] - w["V4"],
                    "d": w["IT"] - w["V1"],
                }
            )
            cells = [f"{steps[c].mean():.2f} ± {steps[c].std():.2f}" for c in "abcd"]
            lines.append(f"| {regime}/{scan}={base} | " + " | ".join(cells) + " |")
            break
    return "\n".join(lines) + "\n"


def consistency(scalars_seed: pd.DataFrame) -> str:
    """Largest difference between the baseline of the rctype and the rctarget scan."""
    d = scalars_seed
    a = d[(d.scan == "rctype") & (d.group_value == BASELINE["rctype"])]
    b = d[(d.scan == "rctarget") & (d.group_value == BASELINE["rctarget"])]
    m = a.merge(
        b,
        on=["regime", "experiment", "seed", "layer", "scalar"],
        suffixes=("_a", "_b"),
    )
    m["rel"] = (m.value_a - m.value_b).abs() / m.value_a.abs().clip(lower=1e-12)
    g = m.groupby(["regime", "experiment", "scalar"])["rel"].max()
    lines = [
        "| Regime | Experiment | Scalar | largest relative difference |",
        "|---|---|---|---|",
    ]
    for (r, e, sc), v in g.items():
        lines.append(f"| {r} | {e} | {sc} | {v:.1e} |")
    return "\n".join(lines) + "\n"


def command_report(args) -> None:
    """Write the markdown tables of the log entry."""
    summary = full_summary(args.input)
    scalars_seed = read_table(args.input, "scalars_seed")
    out = [
        f"Variant tables give (variant − baseline) / pooled seed SD; `*` marks "
        f"|Δ| ≥ {T_CRIT_SD:.2f} SD, where a two-sample t test with 3 seeds per arm "
        f"reaches p = 0.05 (computed).\n"
    ]
    for scalar, unit, experiment in SCALAR_INFO:
        out.append(f"### {scalar} ({experiment}, {unit})\n")
        out.append(table_baseline(summary, scalar, unit))
        for regime in REGIMES:
            for scan in ("rctype", "rctarget"):
                table = table_variants(summary, scalar, unit, regime, scan)
                if table:
                    out.append(f"Regime {regime}, variants of `{scan}`:\n")
                    out.append(table)
    conditions = read_table(args.input, "conditions")
    out.append("### Baseline curves (mean over seeds ± SD over seeds)\n")
    for regime in REGIMES:
        for experiment, metric, name in CURVES:
            table = table_curve(conditions, regime, experiment, metric, name)
            if table:
                out.append(f"Regime {regime}, `{metric}` in `{experiment}`:\n")
                out.append(table)
    out.append("### Latency ordering\n")
    for scalar in ("onset_latency", "onset_latency@c1"):
        out.append(
            f"Baseline steps of `{scalar}` between areas (ms, mean ± SD over seeds):\n"
        )
        out.append(step_table(scalars_seed, scalar))
    for scalar in ("onset_latency", "onset_latency@c1", "peak_time", "peak_time@c1"):
        out.append(f"`{scalar}` per seed (mean over seeds in the area columns, ms):\n")
        out.append(ordering_table(scalars_seed, scalar))
    out.append("### Baseline consistency (rctype=full vs. rctarget=output)\n")
    out.append(consistency(scalars_seed))
    text = "\n".join(out)
    if args.output:
        args.output.write_text(text)
    print(text)


# ------------------------------------------------------------------ check


def command_check(args) -> None:
    """Compare this script's values with ``calculate_metrics``/``metric_summary``."""
    from dynvision.utils.visualization_utils import load_result_data
    from dynvision.visualization.plot_dynamics import (
        calculate_metrics,
        metric_summary,
        metric_table,
    )

    global REPORTS
    REPORTS = args.reports
    cases = [("response", "rctype"), ("interval", "rctype"), ("contrast", "rctarget")]
    worst = 0.0
    for experiment, scan in cases:
        job = Job(
            "D" if experiment == "response" else "M", experiment, scan, seeds=SEEDS[:2]
        )
        df = load_result_data(job.files(), read=read_result)
        df[scan] = df[scan].astype(str)
        parameter = parameter_column(df, experiment)
        seed_rows, samples = compute_metrics(
            df, experiment, parameter, scan, layers=("V1", "IT")
        )
        cond = condition_table(
            seed_rows, samples, scan, parameter, "-", experiment, scan
        )
        for metric in EXPERIMENTS[experiment][1]:
            for layer in ("V1", "IT"):
                ref = metric_summary(df, layer, parameter, scan, metric)
                mine = cond[(cond["layer"] == layer) & (cond["metric"] == metric)]
                merged = ref.merge(
                    mine,
                    left_on=[scan, parameter],
                    right_on=["group_value", "parameter_value"],
                    suffixes=("_ref", ""),
                )
                for col in (
                    "mean_over_seeds",
                    "sd_over_seeds",
                    "mean_over_samples",
                    "sd_over_samples",
                ):
                    diff = np.nanmax(np.abs(merged[f"{col}_ref"] - merged[col]))
                    scale = max(np.nanmax(np.abs(merged[f"{col}_ref"])), 1e-12)
                    worst = max(worst, diff / scale)
                    status = "ok" if diff / scale < 1e-9 else "DIFFERS"
                    print(
                        f"{experiment:9s}{layer:3s}{metric:16s}{col:20s} rows={len(merged):3d} "
                        f"max rel diff {diff / scale:.2e} {status}"
                    )
                tab = metric_table(
                    calculate_metrics(df, layer, parameter, scan, metric),
                    f"{layer}_{metric}",
                    scan,
                    parameter,
                )
                tab[scan] = tab[scan].astype(str)
                mine_seed = seed_rows[
                    (seed_rows["layer"] == layer) & (seed_rows["metric"] == metric)
                ]
                joined = tab.merge(
                    mine_seed, on=[scan, "seed", parameter], suffixes=("_ref", "")
                )
                d = np.nanmax(np.abs(joined[f"{layer}_{metric}"] - joined["value"]))
                print(
                    f"{experiment:9s}{layer:3s}{metric:16s}{'per-seed value':20s} rows={len(joined):3d} "
                    f"max abs diff {d:.2e}"
                )
                worst = max(worst, d)
    print(f"worst relative or absolute difference: {worst:.2e}")
    if worst > 1e-9:
        raise SystemExit("check failed")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="compute the tables")
    run.add_argument("--reports", type=Path, default=REPORTS)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--regimes", nargs="+", default=["M", "D"], choices=list(REGIMES))
    run.add_argument("--experiments", nargs="*", default=[], choices=list(EXPERIMENTS))
    run.add_argument("--jobs", type=int, default=1, help="worker processes")
    run.set_defaults(func=command_run)
    rep = sub.add_parser("report", help="write the markdown tables")
    rep.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="output directories of `run`, concatenated",
    )
    rep.add_argument("--output", type=Path, help="also write the markdown here")
    rep.set_defaults(func=command_report)
    chk = sub.add_parser(
        "check", help="compare with calculate_metrics and metric_summary"
    )
    chk.add_argument("--reports", type=Path, default=REPORTS)
    chk.set_defaults(func=command_check)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
