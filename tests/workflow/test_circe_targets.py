"""Targets of the CIRCE scans (workflow/snake_circe.smk, configs/config_circe.yaml)."""

import re
from pathlib import Path

import pytest
import yaml

from dynvision.workflow.circe_targets import (
    benchmark_model_args,
    category_values,
    figure_paths,
    model_paths,
    report_paths,
    wave_model_args,
)
from dynvision.workflow.snake_utils import args_product

ROOT = Path(__file__).resolve().parents[2] / "dynvision"
CIRCE = yaml.safe_load((ROOT / "configs" / "config_circe.yaml").read_text())["circe"]
EXPERIMENTS = yaml.safe_load((ROOT / "configs" / "config_experiments.yaml").read_text())["experiment_config"]
SNAKE_UTILS = (ROOT / "workflow" / "snake_utils.smk").read_text()
WAVES = sorted(CIRCE["waves"])


def constraint(name: str) -> re.Pattern:
    """A wildcard constraint of snake_utils.smk, compiled to match whole strings."""
    match = re.search(rf"^\s*{name} = r'(.*)',", SNAKE_UTILS, re.MULTILINE)
    assert match, f"no wildcard constraint {name}"
    return re.compile(rf"(?:{match.group(1)})\Z")


def test_category_names_match_the_wildcard():
    category = constraint("category")
    for wave in WAVES:
        for name in CIRCE["waves"][wave].get("categories", {}):
            assert category.match(name), name


@pytest.mark.parametrize("wave", WAVES)
def test_model_identifiers_match_the_wildcard(wave):
    model_args = constraint("model_args")
    for args in wave_model_args(CIRCE, wave):
        assert model_args.match(args), args


@pytest.mark.parametrize("wave", WAVES)
def test_model_directory_names_fit_the_filesystem(wave):
    for path in model_paths(Path("/m"), CIRCE, wave_model_args(CIRCE, wave), ["7000"], "imagenette"):
        assert len(path.parent.parent.name) <= 255


def test_each_category_lists_its_baseline_value():
    base = {k: str(v) for k, v in CIRCE["model_args"].items()}
    for wave in WAVES:
        for name, values in CIRCE["waves"][wave].get("categories", {}).items():
            assert name in base, f"{name} is not a model arg"
            assert base[name] in [str(v) for v in values], name


def test_each_category_is_scanned_in_one_wave_only():
    seen = []
    for wave in WAVES:
        seen += list(CIRCE["waves"][wave].get("categories", {}))
    assert len(seen) == len(set(seen))


def test_number_of_models_per_wave():
    # baseline + every non-baseline value + combos (06-variants.md)
    assert [len(wave_model_args(CIRCE, w)) for w in WAVES] == [13, 5, 3, 4, 7]


def test_full_recurrence_everywhere_is_trained_in_wave_one():
    assert any("+rctype=full+" in args for args in wave_model_args(CIRCE, "1"))


def test_laminar_ablations_do_not_wait_for_the_dynamics_decision():
    # Track S (decision 2026-12-26): each laminar recurrence off, and both
    # superficial and granular off together, all in wave 1
    wave1 = wave_model_args(CIRCE, "1")
    for key in ("rcsup", "rcgran", "rcinf"):
        assert any(f"+{key}=none+" in args for args in wave1)
    assert any("+rcsup=none+rcgran=none+" in args for args in wave1)


def test_the_slide_nonlinearity_runs_as_one_model():
    # 07-column-nonlinearities.md: slide 1/6 exactly is per-path ReLU, all additive
    assert any("+nlmode=path+fbint=add+" in args for args in wave_model_args(CIRCE, "2"))


def test_unstable_designs_leave_wave_two():
    # N4 (log/N4.md, decision 2026-12-27): supralin=2 diverges in training at
    # every seed; it returns only paired with a stabilizer
    for args in wave_model_args(CIRCE, "2"):
        assert "+supralin=1+" in args, args


def test_category_values_are_circe_specific():
    values = category_values(CIRCE)
    assert values["rctype"] == ["bio", "full"]
    assert values["activityloss"] == ["0.0002", "1.0"]


def test_experiments_and_plots_exist():
    for experiment in CIRCE["experiments"]:
        assert experiment in EXPERIMENTS, experiment
    focus_layer = constraint("focus_layer")
    for experiment, plots in CIRCE["plots"].items():
        assert experiment in CIRCE["experiments"]
        for plot in plots:
            if plot.startswith("dynamics_"):
                assert focus_layer.match(plot.removeprefix("dynamics_")), plot


def test_benchmark_models_use_their_own_seed():
    assert CIRCE["benchmark"]["seed"] not in ["7000", "7001", "7002"]
    assert len(benchmark_model_args(CIRCE)) == 3


def test_reports_and_figures_cover_every_wave():
    for wave in WAVES:
        reports = report_paths(Path("/r"), CIRCE, wave, ["7000"], "imagenette", "all", ["trained-best"])
        assert len(reports) == len(CIRCE["experiments"]) * len(wave_model_args(CIRCE, wave))
        figures = figure_paths(Path("/f"), CIRCE, wave, ["7000", "7001"], "imagenette", "all", ["trained-best"])
        n_plots = sum(len(p) for p in CIRCE["plots"].values())
        assert len(figures) == n_plots * len(CIRCE["waves"][wave].get("categories", {}))
        assert all("=*" in str(f) and "_7000.7001" in str(f) for f in figures)


def test_feedbackeffect_replaces_the_short_feedback_experiment():
    # responseffonly lasts 8 ms, shorter than the feedback delay tfb (B3)
    assert "responseffonly" not in CIRCE["experiments"]
    assert "responseffonly" not in CIRCE["plots"]
    for experiment in ("feedbackeffect", "sizetuning", "sizetuningnofb"):
        assert experiment in CIRCE["experiments"] and experiment in CIRCE["plots"]


def test_feedbackeffect_outlasts_the_feedback_delay():
    spec = EXPERIMENTS["feedbackeffect"]
    args = spec["data_args"]
    assert spec["data_loader"] == "StimulusDuration" and spec["parameter"] == "fboff"
    assert args["fboff"] == ["true", "false"]
    assert args["tstim"] > CIRCE["model_args"]["tfb"]
    assert args["tintro"] + args["tstim"] <= args["tseq"]


def test_sizetuning_scans_the_aperture_radius():
    for experiment in ("sizetuning", "sizetuningnofb"):
        spec = EXPERIMENTS[experiment]
        args = spec["data_args"]
        assert spec["data_loader"] == "StimulusAperture" and spec["parameter"] == "radius"
        radii = args["radius"]
        assert len(radii) == 8 and radii == sorted(radii)
        assert radii[0] == 0.05 and radii[-1] == 1.0
        assert (args["tintro"], args["tstim"], args["tidle"]) == (10, 60, 30)
        assert args["tintro"] + args["tstim"] <= args["tseq"]
        assert args["respres"] == "center"
    assert EXPERIMENTS["sizetuningnofb"]["data_args"]["fboff"] == "true"
    assert "fboff" not in EXPERIMENTS["sizetuning"]["data_args"]


def test_test_specs_of_the_new_experiments():
    # One test run per parameter value; keys and values fit the data_args wildcard
    data_args = constraint("data_args")
    counts = {}
    for experiment in ("feedbackeffect", "sizetuning", "sizetuningnofb"):
        specs = args_product(EXPERIMENTS[experiment]["data_args"])
        assert all(data_args.match(s) for s in specs), specs
        for key in EXPERIMENTS[experiment]["data_args"]:
            assert re.fullmatch(r"[a-z]+", key), key
        counts[experiment] = len(specs)
    assert counts == {"feedbackeffect": 2, "sizetuning": 8, "sizetuningnofb": 8}


def test_circe_target_counts():
    # 10 experiments on every model; 20 figures per scan category
    models = [len(wave_model_args(CIRCE, w)) for w in WAVES]
    categories = [len(CIRCE["waves"][w].get("categories", {})) for w in WAVES]
    assert len(CIRCE["experiments"]) == 10
    assert sum(len(p) for p in CIRCE["plots"].values()) == 20
    reports = [
        len(report_paths(Path("/r"), CIRCE, w, ["7000"], "imagenette", "all", ["trained-best"]))
        for w in WAVES
    ]
    figures = [
        len(figure_paths(Path("/f"), CIRCE, w, ["7000"], "imagenette", "all", ["trained-best"]))
        for w in WAVES
    ]
    assert reports == [10 * m for m in models] == [130, 50, 30, 40, 70]
    assert figures == [20 * c for c in categories] == [120, 40, 40, 20, 40]
