"""Temporal response measures per population, and their comparison across arms.

The measures themselves (``onset_latency``, ``decay_time``, ``late_response``)
live in :mod:`dynvision.visualization.plot_dynamics`, beside the other
metrics: ``calculate_metrics`` gives one value per (category, seed, parameter
value) from the sample-averaged trace, and ``metric_summary`` reports the
spread over seeds and samples. This module adds what compares arms of a test:

- :func:`fb_effect`: the feedback effect on a metric, per category value and
  seed, from a test run with and without feedback (``fboff`` false and true;
  ``ffonly`` for models without ``fboff``).
- :func:`size_tuning_measures`: the preferred radius (the model's summation
  field) and the suppression index of each population, per category value and
  seed, from the ``sizetuning`` experiment; :func:`normalize_size` expresses
  the radii in units of that summation field.
- a command line that writes the summary tables of several populations and
  metrics to one CSV, and a second one (``sizetuning``) that writes the size
  tuning measures with and without feedback.

Example:
    ```bash
    python -m dynvision.processing.temporal_metrics \\
        --data seed7000/test_data.csv seed7001/test_data.csv \\
        --layers V1_L23 V4_L4 --parameter fboff --category model \\
        --metrics late_response decay_time --output summary.csv

    python -m dynvision.processing.temporal_metrics sizetuning \\
        --data sizetuning/seed7000/test_data.csv sizetuning/seed7001/test_data.csv \\
        --data-nofb sizetuningnofb/seed7000/test_data.csv \\
        --layers V1_L23 V1_L4 --category model --output size_tuning.csv
    ```
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from dynvision.utils.visualization_utils import load_result_data, ms_parameter_key
from dynvision.visualization.plot_dynamics import (
    calculate_metrics,
    metric_summary,
    metric_table,
    tidy_metric_summary,
)

logger = logging.getLogger(__name__)

#: Metrics the command line computes when ``--metrics`` is not given
DEFAULT_METRICS = ("onset_latency", "decay_time", "late_response")

FB_EFFECT = "fb_effect"

#: Metric that defines the size tuning curve: the sustained response
SIZE_TUNING_METRIC = "late_response"

#: Names of the feedback arms in the size tuning tables
FB_ARM, NOFB_ARM = "fb", "nofb"


def _arm(value) -> str:
    """``'true'`` or ``'false'`` for a boolean or a string of either."""
    return str(value).strip().lower()


def fb_effect(
    table: pd.DataFrame,
    metric_col: Optional[str] = None,
    category: Optional[str] = None,
    parameter: str = "fboff",
) -> pd.DataFrame:
    """Feedback effect of a metric: its value with minus without feedback.

    ``fboff`` true switches off CIRCE's feedback paths 5 and 6 and keeps the
    recurrences, so ``value(fboff=false) - value(fboff=true)`` is what
    feedback adds. ``ffonly`` (``parameter="ffonly"``) also removes every
    recurrence, so it does not isolate feedback. Use it
    with ``late_response``, which measures the sustained response where
    feedback arrives. The arms are paired per category value and seed, because
    each seed is one trained model.

    Args:
        table: A :func:`~dynvision.visualization.plot_dynamics.metric_table`:
            one row per (category, seed, parameter value). The parameter may
            hold booleans or the strings ``true`` and ``false``.
        metric_col: Column with the metric, e.g. ``V1_L23_late_response``. By
            default the last column, where ``metric_table`` puts it.
        category: Column that groups the table (e.g. ``model``). By default
            the only column left besides the metric, ``seed`` and the
            parameter; none if there is none.
        parameter: Column with the feedback arms.

    Returns:
        One row per (category value, seed) with both arms, with the columns
        ``category`` (if any), ``seed`` (if any) and ``fb_effect``. Groups
        that miss an arm or hold a missing value are dropped, with a warning.

    Raises:
        ValueError: If ``parameter`` lacks the values ``true`` or ``false``, or
            the metric or category column cannot be determined.
    """
    if parameter not in table.columns:
        raise ValueError(f"The table has no '{parameter}' column")
    arms = table[parameter].map(_arm)
    if not {"true", "false"} <= set(arms):
        raise ValueError(
            f"'{parameter}' needs the values true and false; found "
            f"{sorted(set(arms))}"
        )
    if metric_col is None:
        metric_col = table.columns[-1]  # metric_table puts the metric last
    if metric_col not in table.columns:
        raise ValueError(f"The table has no column '{metric_col}'")
    rest = [c for c in table.columns if c not in (parameter, "seed", metric_col)]
    if category is None and len(rest) > 1:
        raise ValueError(f"Name the category column; candidates: {rest}")
    if category is None and rest:
        category = rest[0]
    keys = ([category] if category else []) + (["seed"] if "seed" in table else [])

    # One row per group, one column per arm; a repeated (group, arm) raises
    grouped = table.assign(_arm=arms, _all=0)
    wide = grouped.set_index((keys or ["_all"]) + ["_arm"])[metric_col].unstack("_arm")
    wide = wide.reindex(columns=["false", "true"])
    complete = wide.dropna()
    if len(complete) < len(wide):
        logger.warning(
            f"{len(wide) - len(complete)} of {len(wide)} groups lack a value "
            f"for one arm of '{parameter}' and are dropped from {FB_EFFECT}"
        )
    effect = (complete["false"] - complete["true"]).rename(FB_EFFECT).reset_index()
    return effect.drop(columns="_all", errors="ignore")


def _group_keys(table: pd.DataFrame, category: Optional[str]) -> list:
    """Columns that identify one trained model: category and seed, if present."""
    return ([category] if category else []) + (["seed"] if "seed" in table else [])


def size_tuning_measures(
    table: pd.DataFrame,
    metric_col: Optional[str] = None,
    category: Optional[str] = None,
    parameter: str = "radius",
) -> pd.DataFrame:
    """Preferred radius and suppression index of each size tuning curve.

    A curve is the response of one population against the aperture radius,
    for one category value and seed (one trained model). Its measures:

    - ``preferred_radius``: the radius with the largest response. This is the
      model's summation field, the analog of the size at which Nurminen et al.
      (2018) normalize their stimuli. It is a value of the radius grid, so its
      resolution is the grid's. A tie goes to the smaller radius.
    - ``suppression_index``: ``1 - response at the largest radius / response at
      the preferred radius``. It is 0 if the response peaks at the largest
      radius, and 1 if the response vanishes there. Responses below zero are
      not clipped, so the index can exceed 1. It is undefined (NaN, with a
      warning) if the peak response is not positive, or the curve lacks the
      largest radius of the table.

    Use the sustained response (``late_response``), measured on center
    units (B3's ``response_resolution: center``).

    Args:
        table: A :func:`~dynvision.visualization.plot_dynamics.metric_table`:
            one row per (category, seed, radius).
        metric_col: Column with the response, e.g. ``V1_L23_late_response``.
            By default the last column, where ``metric_table`` puts it.
        category: Column that groups the table (e.g. ``model``). By default
            the only column left besides the metric, ``seed`` and the
            parameter; none if there is none.
        parameter: Column with the radius (numeric).

    Returns:
        One row per (category value, seed) with the columns ``category`` (if
        any), ``seed`` (if any), ``preferred_radius``, ``peak_response``,
        ``response_largest`` and ``suppression_index``. Curves without any
        value are left out.

    Raises:
        ValueError: If a column cannot be determined, or the radius is not
            numeric.
    """
    if parameter not in table.columns:
        raise ValueError(f"The table has no '{parameter}' column")
    if metric_col is None:
        metric_col = table.columns[-1]
    if metric_col not in table.columns:
        raise ValueError(f"The table has no column '{metric_col}'")
    rest = [c for c in table.columns if c not in (parameter, "seed", metric_col)]
    if category is None and len(rest) > 1:
        raise ValueError(f"Name the category column; candidates: {rest}")
    if category is None and rest:
        category = rest[0]
    keys = _group_keys(table, category)
    try:
        radius = pd.to_numeric(table[parameter])
    except (ValueError, TypeError) as error:
        raise ValueError(f"The radius column '{parameter}' is not numeric") from error

    data = table.assign(_radius=radius).dropna(subset=[metric_col, "_radius"])
    data = data.sort_values("_radius", kind="stable")
    largest = data["_radius"].max()

    rows, undefined = [], []
    for key, curve in data.groupby(keys or [lambda _: 0], sort=False, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        peak_row = curve.loc[curve[metric_col].idxmax()]  # first = smallest radius
        peak = float(peak_row[metric_col])
        at_largest = curve.loc[curve["_radius"] == largest, metric_col]
        response_largest = float(at_largest.iloc[0]) if len(at_largest) else np.nan
        index = np.nan
        if peak <= 0:
            undefined.append((key, "the peak response is not positive"))
        elif np.isnan(response_largest):
            undefined.append((key, f"no response at the largest radius {largest:g}"))
        else:
            index = 1.0 - response_largest / peak
        row = dict(zip(keys, key))
        row.update(
            preferred_radius=float(peak_row["_radius"]),
            peak_response=peak,
            response_largest=response_largest,
            suppression_index=index,
        )
        rows.append(row)
    if undefined:
        logger.warning(
            f"suppression_index is undefined for {len(undefined)} of {len(rows)} "
            f"curves; first: {undefined[0][0]}: {undefined[0][1]}"
        )
    columns = keys + [
        "preferred_radius",
        "peak_response",
        "response_largest",
        "suppression_index",
    ]
    return pd.DataFrame(rows, columns=columns)


def normalize_size(
    table: pd.DataFrame,
    field: pd.DataFrame,
    category: Optional[str] = None,
    parameter: str = "radius",
) -> pd.Series:
    """Radii in units of a summation field, per category value and seed.

    Args:
        table: A table with one row per (category, seed, radius), as for
            :func:`size_tuning_measures`.
        field: Output of :func:`size_tuning_measures`. Its ``preferred_radius``
            is the unit. Pass the measures of the same population with
            feedback to see how removing feedback shifts the peak; pass the
            arm's own measures to align the peaks.
        category: Category column, as for :func:`size_tuning_measures`.
        parameter: Radius column.

    Returns:
        A series on the index of ``table``: radius divided by the preferred
        radius of its (category, seed); NaN where ``field`` has no such group.
    """
    keys = _group_keys(table, category)
    unit = field[keys + ["preferred_radius"]]
    merged = table[keys + [parameter]].merge(unit, on=keys, how="left")
    relative = pd.to_numeric(merged[parameter]) / merged["preferred_radius"]
    return pd.Series(relative.to_numpy(), index=table.index, name="radius_rel")


def summarize_size_tuning(
    arms: Dict[str, pd.DataFrame],
    layers: Sequence[str],
    parameter: str,
    category: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Size tuning measures and normalized curves of every layer and arm.

    Args:
        arms: Result tables by arm name (:data:`FB_ARM` for ``sizetuning``,
            :data:`NOFB_ARM` for ``sizetuningnofb``).
        layers: Populations, each with a ``{layer}_response_avg`` column.
        parameter: Radius column.
        category: Category column.

    Returns:
        ``(measures, curves)``. ``measures`` has one row per (layer, arm,
        category value, seed): the output of :func:`size_tuning_measures` with
        the columns ``layer`` and ``fb`` first. ``curves`` has one row per
        (layer, arm, category value, seed, radius): the response
        (``late_response``) and the radius in units of the arm's own summation
        field (``radius_rel``) and of the field with feedback
        (``radius_rel_fb``, NaN without the feedback arm). A layer that cannot
        be computed is left out with a warning.
    """
    measures, curves = [], []
    for layer in layers:
        metric_col = f"{layer}_{SIZE_TUNING_METRIC}"
        tables, fields = {}, {}
        for arm, df in arms.items():
            if f"{layer}_response_avg" not in df.columns:
                logger.warning(f"No column {layer}_response_avg in the {arm} arm")
                continue
            table = metric_table(
                calculate_metrics(df, layer, parameter, category, SIZE_TUNING_METRIC),
                metric_col,
                category,
                parameter,
            )
            if table.empty:
                logger.warning(f"No size tuning for {layer} in the {arm} arm")
                continue
            tables[arm] = table
            fields[arm] = size_tuning_measures(table, metric_col, category, parameter)
        for arm, table in tables.items():
            own = normalize_size(table, fields[arm], category, parameter)
            if FB_ARM in fields:
                ref = normalize_size(table, fields[FB_ARM], category, parameter)
            else:
                ref = pd.Series(np.nan, index=table.index)
            curve = table.rename(columns={metric_col: SIZE_TUNING_METRIC})
            curve = curve.assign(radius_rel=own, radius_rel_fb=ref)
            curve.insert(0, "fb", arm)
            curve.insert(0, "layer", layer)
            curves.append(curve)
            measure = fields[arm].copy()
            measure.insert(0, "fb", arm)
            measure.insert(0, "layer", layer)
            measures.append(measure)
    empty = pd.DataFrame()
    return (
        pd.concat(measures, ignore_index=True) if measures else empty,
        pd.concat(curves, ignore_index=True) if curves else empty,
    )


def summarize(
    df: pd.DataFrame,
    layers: Sequence[str],
    parameter: str,
    category: str,
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> pd.DataFrame:
    """Concatenated :func:`tidy_metric_summary` tables of every layer and metric.

    A (layer, metric) pair that cannot be computed, e.g. for a missing
    response column, is left out; its reason is logged as a warning.
    """
    tables = []
    for layer in layers:
        for metric in metrics:
            summary = metric_summary(df, layer, parameter, category, metric)
            tidy = tidy_metric_summary(summary, category, parameter)
            if tidy.empty:
                logger.warning(f"No summary for {layer} {metric}")
                continue
            tables.append(tidy)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def size_tuning_main(argv: Optional[Sequence[str]] = None) -> None:
    """Command line: write the size tuning measures and curves to two CSVs.

    ``--output`` gets the measures (preferred radius and suppression index per
    layer, arm, category value and seed); the normalized curves go to
    ``--curves-output``, by default ``<output stem>_curves.csv``.
    """
    parser = argparse.ArgumentParser(
        prog="temporal_metrics sizetuning",
        description="Preferred radius and suppression index per population",
    )
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        required=True,
        help="test_data.csv file(s) of the sizetuning experiment (with feedback)",
    )
    parser.add_argument(
        "--data-nofb",
        type=Path,
        nargs="+",
        default=None,
        help="test_data.csv file(s) of sizetuningnofb (without feedback)",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        required=True,
        help="Populations, e.g. V1_L23; each needs a {layer}_response_avg column",
    )
    parser.add_argument(
        "--parameter", default="radius", help="Radius column (default: radius)"
    )
    parser.add_argument("--category", required=True, help="Category column")
    parser.add_argument("--output", type=Path, required=True, help="Measures CSV")
    parser.add_argument(
        "--curves-output",
        type=Path,
        default=None,
        help="Curves CSV (default: <output stem>_curves.csv beside --output)",
    )
    args = parser.parse_args(argv)

    arms = {FB_ARM: load_result_data(args.data, category=args.category)}
    if args.data_nofb:
        arms[NOFB_ARM] = load_result_data(args.data_nofb, category=args.category)
    measures, curves = summarize_size_tuning(
        arms, args.layers, args.parameter, args.category
    )
    if measures.empty:
        raise SystemExit("No size tuning could be computed; no file written")
    curves_output = args.curves_output or args.output.with_name(
        f"{args.output.stem}_curves{args.output.suffix}"
    )
    for frame, path in ((measures, args.output), (curves, curves_output)):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        logger.info(f"Wrote {len(frame)} rows to {path}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Command line: write the metric summaries of populations to one CSV.

    The first argument ``sizetuning`` selects :func:`size_tuning_main`.
    """
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "sizetuning":
        return size_tuning_main(argv[1:])
    parser = argparse.ArgumentParser(
        description="Temporal response measures per population"
    )
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        required=True,
        help="test_data.csv file(s); several files are concatenated",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        required=True,
        help="Populations, e.g. V1_L23; each needs a {layer}_response_avg column",
    )
    parser.add_argument(
        "--parameter", required=True, help="Parameter column, e.g. fboff or tstim"
    )
    parser.add_argument("--category", required=True, help="Category column")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEFAULT_METRICS),
        help=f"Metrics (default: {' '.join(DEFAULT_METRICS)})",
    )
    parser.add_argument("--output", type=Path, required=True, help="CSV to write")
    args = parser.parse_args(argv)

    df = load_result_data(args.data, category=args.category)
    logger.info(f"Loaded {len(df)} rows from {len(args.data)} file(s)")
    result = summarize(
        df,
        args.layers,
        ms_parameter_key(df, args.parameter),
        ms_parameter_key(df, args.category),
        args.metrics,
    )
    if result.empty:
        raise SystemExit("No metric could be computed; no file written")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    logger.info(f"Wrote {len(result)} rows to {args.output}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
