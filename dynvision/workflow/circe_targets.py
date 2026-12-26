"""Target paths of the CIRCE scans (rules in snake_circe.smk).

Pure functions of the ``circe`` block of ``configs/config_circe.yaml``, kept
out of the Snakefile so that tests can check every identifier the workflow
will request without running Snakemake.
"""

from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List

from dynvision.workflow.snake_utils import args_product


def baseline_args(circe: Dict) -> "OrderedDict[str, str]":
    """Baseline model args as strings, in config order."""
    return OrderedDict((k, str(v)) for k, v in circe["model_args"].items())


def _as_str(values: Iterable) -> List[str]:
    return [str(v) for v in values]


def wave_model_args(circe: Dict, wave: str) -> List[str]:
    """Model-args identifiers of every model trained in a wave, without duplicates."""
    base = baseline_args(circe)
    spec = circe["waves"][str(wave)]
    ids: List[str] = []
    for category, values in spec.get("categories", {}).items():
        ids += args_product(base | {category: _as_str(values)})
    for combo in spec.get("combos", []):
        ids += args_product(base | {k: str(v) for k, v in combo.items()})
    return list(dict.fromkeys(ids))


def category_values(circe: Dict) -> Dict[str, List[str]]:
    """Scan values per category over all waves (each category is in one wave)."""
    values: Dict[str, List[str]] = {}
    for spec in circe["waves"].values():
        for category, vals in spec.get("categories", {}).items():
            values.setdefault(category, [])
            values[category] += [v for v in _as_str(vals) if v not in values[category]]
    return values


def benchmark_model_args(circe: Dict) -> List[str]:
    base = baseline_args(circe)
    ids: List[str] = []
    for combo in circe["benchmark"]["combos"]:
        ids += args_product(base | {k: str(v) for k, v in combo.items()})
    return list(dict.fromkeys(ids))


def model_paths(models_dir: Path, circe: Dict, model_args: List[str], seeds: List[str], data_name: str) -> List[Path]:
    name = circe["model_name"]
    return [
        models_dir / name / f"{name}{args}_{seed}" / data_name / "trained.pt"
        for args in model_args
        for seed in seeds
    ]


def report_paths(
    reports_dir: Path,
    circe: Dict,
    wave: str,
    seeds: List[str],
    data_name: str,
    data_group: str,
    statuses: List[str],
) -> List[Path]:
    name = circe["model_name"]
    return [
        reports_dir / experiment / f"{name}{args}_{seed}" / f"{data_name}:{data_group}_{status}" / "test_data.csv"
        for experiment in circe["experiments"]
        for args in wave_model_args(circe, wave)
        for seed in seeds
        for status in statuses
    ]


def figure_paths(
    figures_dir: Path,
    circe: Dict,
    wave: str,
    seeds: List[str],
    data_name: str,
    data_group: str,
    statuses: List[str],
) -> List[Path]:
    """One figure per scan category, experiment and plot, over all seeds.

    Combos are single models and have no ``category=*`` figure; they appear in
    the training and test targets only.
    """
    name = circe["model_name"]
    base = baseline_args(circe)
    seed_str = ".".join(seeds)
    paths = []
    for category in circe["waves"][str(wave)].get("categories", {}):
        (args,) = args_product(base | {category: "*"})
        for experiment in circe["experiments"]:
            for plot in circe["plots"].get(experiment, []):
                for status in statuses:
                    paths.append(
                        figures_dir / experiment / f"{name}{args}_{seed_str}"
                        / f"{data_name}:{data_group}_{status}" / f"{plot}.png"
                    )
    return paths
