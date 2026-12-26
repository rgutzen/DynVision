"""Temporal response measures per population, and their comparison across arms.

The measures themselves (``onset_latency``, ``decay_time``, ``late_response``)
live in :mod:`dynvision.visualization.plot_dynamics`, beside the other
metrics: ``calculate_metrics`` gives one value per (category, seed, parameter
value) from the sample-averaged trace, and ``metric_summary`` reports the
spread over seeds and samples. This module adds what compares arms of a test:

- :func:`fb_effect`: the feedback effect on a metric, per category value and
  seed, from a test run with and without feedback (``fboff`` false and true;
  ``ffonly`` for models without ``fboff``).
- a command line that writes the summary tables of several populations and
  metrics to one CSV.

Example:
    ```bash
    python -m dynvision.processing.temporal_metrics \\
        --data seed7000/test_data.csv seed7001/test_data.csv \\
        --layers V1_L23 V4_L4 --parameter fboff --category model \\
        --metrics late_response decay_time --output summary.csv
    ```
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from dynvision.utils.visualization_utils import load_result_data, ms_parameter_key
from dynvision.visualization.plot_dynamics import (
    metric_summary,
    tidy_metric_summary,
)

logger = logging.getLogger(__name__)

#: Metrics the command line computes when ``--metrics`` is not given
DEFAULT_METRICS = ("onset_latency", "decay_time", "late_response")

FB_EFFECT = "fb_effect"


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


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Command line: write the metric summaries of populations to one CSV."""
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
