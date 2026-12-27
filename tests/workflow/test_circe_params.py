"""CIRCE's parameters resolve through the config system (SPECS C4).

The workflow turns a model identifier such as `CIRCE:sktarget=l23+...` into
command line arguments; `ModelParams` resolves them and `get_model_kwargs`
filters them for the model class. These tests run that path on the baseline of
configs/config_circe.yaml and check that every CIRCE parameter reaches the
constructor, and that the display names and the experiment switches exist.
"""

import random
from pathlib import Path

import pytest
import torch
import yaml

from dynvision.models.circe import CIRCE
from dynvision.params import ModelParams
from dynvision.utils import filter_kwargs
from dynvision.utils.visualization_utils import order_layers

ROOT = Path(__file__).resolve().parents[2] / "dynvision" / "configs"
CIRCE_CONFIG = yaml.safe_load((ROOT / "config_circe.yaml").read_text())["circe"]
VISUALIZATION = yaml.safe_load((ROOT / "config_visualization.yaml").read_text())
EXPERIMENTS = yaml.safe_load((ROOT / "config_experiments.yaml").read_text())[
    "experiment_config"
]

BASELINE = CIRCE_CONFIG["model_args"]
# The parameters that SPECS C4 names, short name -> long name of CIRCE.
CIRCE_KEYS = {
    "sktarget": "skip_target",
    "nlmode": "nonlinearity_mode",
    "fbint": "feedback_integration",
    "supralin": "supralinearity",
    "taumode": "tau_mode",
    "rctype": "recurrence_type",
    "rcsup": "recurrence_supragranular",
    "rcgran": "recurrence_granular",
    "rcinf": "recurrence_infragranular",
    "lgninf": "lgn_infragranular",
    "alpha": "alpha",
    "cbase": "cbase",
}
N_STEPS = 20
SIZE = 64  # px
N_CLASSES = 10


def non_baseline_values() -> dict:
    """One non-baseline value per CIRCE key, from the scans of the config."""
    values = {}
    scans = []
    for wave in CIRCE_CONFIG["waves"].values():
        scans += [{k: v} for k, vs in wave.get("categories", {}).items() for v in vs]
        scans += wave.get("combos", [])
    for scan in scans:
        for key, value in scan.items():
            if str(value) != str(BASELINE.get(key)):
                values.setdefault(key, value)
    return values


NON_BASELINE = non_baseline_values()
# supralin=2 left wave 2 (N4, decisions.md 2026-12-27); the key must still
# resolve, so it keeps a non-baseline value here.
NON_BASELINE.setdefault("supralin", "2")


def resolve(**overrides) -> ModelParams:
    """`ModelParams` as the workflow resolves them: baseline plus overrides, from
    command line arguments (`parse_arguments` of snake_utils.smk)."""
    args = {**BASELINE, **overrides}
    cli = ["--model_name", "CIRCE", "--seed", "0", "--log_level", "INFO"]
    for key, value in args.items():
        cli += [f"--{key}", str(value)]
    return ModelParams.from_cli_and_config(
        args=cli,
        override_kwargs={"n_classes": N_CLASSES, "input_dims": (N_STEPS, 3, SIZE, SIZE)},
    )


def build(overrides: dict) -> tuple:
    """(model, known, unknown) of `filter_kwargs(CIRCE, get_model_kwargs())`."""
    params = resolve(**overrides)
    known, unknown = filter_kwargs(CIRCE, params.get_model_kwargs())
    torch.manual_seed(0)
    return CIRCE(**known), known, unknown


def test_every_circe_key_has_a_non_baseline_value():
    assert set(CIRCE_KEYS) <= set(NON_BASELINE), set(CIRCE_KEYS) - set(NON_BASELINE)


def test_circe_is_a_valid_model(caplog):
    resolve()
    assert not any("Unknown model" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("key", sorted(CIRCE_KEYS))
def test_one_non_baseline_value_reaches_the_model(key):
    # The baseline of the config plus one non-baseline value of this key.
    value = NON_BASELINE[key]
    model, known, unknown = build({key: value})
    assert key not in unknown and CIRCE_KEYS[key] not in unknown
    assert key in known or CIRCE_KEYS[key] in known
    assert not set(CIRCE_KEYS) & set(unknown)
    assert not set(CIRCE_KEYS.values()) & set(unknown)


def test_all_non_baseline_values_together_build_the_model():
    overrides = {key: NON_BASELINE[key] for key in CIRCE_KEYS}
    model, known, unknown = build(overrides)
    assert not set(CIRCE_KEYS) & set(unknown)
    assert not set(CIRCE_KEYS.values()) & set(unknown)
    assert model.skip_target == str(overrides["sktarget"])
    assert model.nonlinearity_mode == str(overrides["nlmode"])
    assert model.feedback_integration == str(overrides["fbint"])
    assert model.tau_mode == str(overrides["taumode"])
    assert model.lgn_infragranular is (str(overrides["lgninf"]) == "true")
    assert model.alpha == float(overrides["alpha"])
    assert model.cbase == int(overrides["cbase"])
    assert model.supralinearity == float(overrides["supralin"])
    assert model.recurrence_type == str(overrides["rctype"])
    assert model.recurrence_supragranular == str(overrides["rcsup"])
    assert model.recurrence_granular == str(overrides["rcgran"])
    assert model.recurrence_infragranular == str(overrides["rcinf"])


@pytest.mark.parametrize("key", ["rcsup", "rcgran", "rcinf"])
def test_laminar_recurrence_none_is_a_value_not_a_missing_setting(key):
    # "none" is the laminar ablation of wave 1. An extra "none" would convert
    # to None and drop out, and the baseline recurrence would run instead.
    model, known, unknown = build({key: "none"})
    assert known[CIRCE_KEYS[key]] == "none"
    assert getattr(model, CIRCE_KEYS[key]) == "none"


def test_the_baseline_resolves_to_the_circe_defaults():
    model, known, unknown = build({})
    assert model.recurrence_supragranular == CIRCE.RECURRENCE_BIO["L23"]
    assert model.recurrence_granular == CIRCE.RECURRENCE_BIO["L4"]
    assert model.recurrence_infragranular == CIRCE.RECURRENCE_BIO["L56"]
    assert model.alpha == float(BASELINE["alpha"])
    assert model.cbase == int(BASELINE["cbase"])


# ---- display names and ordering --------------------------------------------

AREAS = ("V1", "V2", "V4", "IT")
LAYERS = ("L23", "L4", "L56")
DISPLAY = {"L23": "L2/3", "L4": "L4", "L56": "L5/6"}


def test_twelve_populations_have_display_names():
    naming = VISUALIZATION["naming"]
    for area in AREAS:
        for layer in LAYERS:
            assert naming[f"{area}_{layer}"] == f"{area} {DISPLAY[layer]}"


def test_populations_are_ordered_higher_area_first_and_l4_l23_l56_within_an_area():
    expected = [f"{a}_{l}" for a in reversed(AREAS) for l in ("L4", "L23", "L56")]
    names = ["classifier"] + expected
    random.Random(0).shuffle(names)
    assert order_layers(names, VISUALIZATION) == expected


def test_the_dyrcnn_layer_order_is_unchanged():
    names = ["layer1", "layer3", "layer2", "layer4"]
    assert order_layers(names, VISUALIZATION) == ["layer4", "layer3", "layer2", "layer1"]


def test_timing_measures_have_display_names():
    naming = VISUALIZATION["naming"]
    assert naming["onset_latency"] == "Onset Latency"
    assert naming["decay_time"] == "Decay Time"
    assert naming["late_response"] == "Late Response"


# ---- feedback experiments ---------------------------------------------------


def test_feedback_experiments_use_fboff():
    effect = EXPERIMENTS["feedbackeffect"]
    assert effect["parameter"] == "fboff"
    assert effect["data_args"]["fboff"] == ["true", "false"]
    assert "ffonly" not in effect["data_args"]
    nofb = EXPERIMENTS["sizetuningnofb"]
    assert nofb["data_args"]["fboff"] == "true"
    assert "ffonly" not in nofb["data_args"]
    assert "sizetuningffonly" not in CIRCE_CONFIG["experiments"]
    assert "sizetuningnofb" in CIRCE_CONFIG["experiments"]
    assert "sizetuningnofb" in CIRCE_CONFIG["plots"]
    assert "sizetuningffonly" not in CIRCE_CONFIG["plots"]
