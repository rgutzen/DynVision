"""Size tuning measures: preferred radius and suppression index.

Each measure is checked on synthetic size-tuning curves whose peak and
suppression are known:

- the preferred radius is the radius with the largest late response, also
  where an early transient grows with the radius;
- the suppression index is ``1 - response at the largest radius / response at
  the preferred radius``: 0 for a curve that saturates, 0.4 and 0.1 for the
  curves below, undefined without a positive peak;
- ``normalize_size`` puts the preferred radius at 1;
- the summaries and the command line cover both feedback arms.

The radii are those of the ``sizetuning`` experiment (``config_experiments.yaml``).
The stimulus is on from 10 to 50 ms and the spontaneous level is 0.3.
"""

import numpy as np
import pandas as pd
import pytest

from dynvision.processing import temporal_metrics
from dynvision.processing.time_base import ensure_time_base

RADII = [0.05, 0.08, 0.12, 0.18, 0.28, 0.43, 0.65, 1.0]
LAYER = "V1_L23"
COLUMN = f"{LAYER}_response_avg"
BASELINE = 0.3
ONSET, OFFSET, DURATION = 10.0, 50.0, 100.0
MIDDLE = (ONSET + OFFSET) / 2

#: Curves with a known peak (index into RADII) and suppression index
PEAK_AT_028_SI_04 = [0.2, 0.4, 0.7, 0.9, 1.0, 0.9, 0.7, 0.6]  # SI = 1 - 0.6 / 1.0
PEAK_AT_043_SI_01 = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 0.95, 0.9]  # SI = 1 - 0.9 / 1.0
SATURATING = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]  # peak at the largest


def _curve_table(curves, category="model"):
    """A ``metric_table``: one row per (category value, seed, radius).

    ``curves`` maps ``(category value, seed)`` to the responses at ``RADII``.
    """
    rows = [
        {category: model, "seed": seed, "radius": radius, f"{LAYER}_late_response": r}
        for (model, seed), responses in curves.items()
        for radius, r in zip(RADII, responses)
    ]
    return pd.DataFrame(rows)


def _measures(curves, **kwargs):
    table = _curve_table(curves)
    return temporal_metrics.size_tuning_measures(table, category="model", **kwargs)


# --- size_tuning_measures on curves --------------------------------------------


def test_preferred_radius_and_suppression_of_known_curves():
    result = _measures(
        {("m", 1): PEAK_AT_028_SI_04, ("m", 2): PEAK_AT_043_SI_01}
    ).set_index("seed")

    assert result.loc[1, "preferred_radius"] == 0.28
    assert result.loc[1, "suppression_index"] == pytest.approx(0.4)
    assert result.loc[1, "peak_response"] == pytest.approx(1.0)
    assert result.loc[1, "response_largest"] == pytest.approx(0.6)
    assert result.loc[2, "preferred_radius"] == 0.43
    assert result.loc[2, "suppression_index"] == pytest.approx(0.1)


def test_suppression_index_is_zero_if_the_response_peaks_at_the_largest_radius():
    result = _measures({("m", 1): SATURATING})
    assert result["preferred_radius"].iloc[0] == 1.0
    assert result["suppression_index"].iloc[0] == pytest.approx(0.0)


def test_suppression_index_does_not_depend_on_the_response_scale():
    unit = _measures({("m", 1): PEAK_AT_028_SI_04})
    scaled = _measures({("m", 1): [7.0 * r for r in PEAK_AT_028_SI_04]})
    assert scaled["suppression_index"].iloc[0] == pytest.approx(
        unit["suppression_index"].iloc[0]
    )
    assert scaled["preferred_radius"].iloc[0] == unit["preferred_radius"].iloc[0]


def test_suppression_index_is_one_if_the_response_vanishes_at_the_largest_radius():
    result = _measures({("m", 1): [0.2, 0.5, 1.0, 0.8, 0.5, 0.2, 0.1, 0.0]})
    assert result["suppression_index"].iloc[0] == pytest.approx(1.0)


def test_a_tie_goes_to_the_smaller_radius():
    result = _measures({("m", 1): [0.1, 0.2, 1.0, 0.5, 1.0, 0.5, 0.2, 0.1]})
    assert result["preferred_radius"].iloc[0] == 0.12


def test_the_order_of_the_rows_does_not_matter():
    table = _curve_table({("m", 1): PEAK_AT_028_SI_04}).iloc[::-1]
    result = temporal_metrics.size_tuning_measures(table, category="model")
    assert result["preferred_radius"].iloc[0] == 0.28
    assert result["suppression_index"].iloc[0] == pytest.approx(0.4)


def test_each_category_value_and_seed_has_its_own_curve():
    result = _measures(
        {
            ("a", 1): PEAK_AT_028_SI_04,
            ("a", 2): PEAK_AT_043_SI_01,
            ("b", 1): SATURATING,
        }
    )
    assert list(result.columns) == [
        "model",
        "seed",
        "preferred_radius",
        "peak_response",
        "response_largest",
        "suppression_index",
    ]
    by_group = result.set_index(["model", "seed"])["preferred_radius"].to_dict()
    assert by_group == {("a", 1): 0.28, ("a", 2): 0.43, ("b", 1): 1.0}


def test_a_curve_without_a_positive_peak_has_no_suppression_index(caplog):
    result = _measures(
        {
            ("m", 1): PEAK_AT_028_SI_04,
            ("m", 2): [-0.1, -0.2, -0.3, -0.2, -0.1, 0.0, -0.3, -0.4],
        }
    ).set_index("seed")
    assert result.loc[1, "suppression_index"] == pytest.approx(0.4)
    assert np.isnan(result.loc[2, "suppression_index"])
    assert "suppression_index is undefined for 1 of 2 curves" in caplog.text
    assert "peak response is not positive" in caplog.text


def test_a_curve_without_the_largest_radius_has_no_suppression_index(caplog):
    table = _curve_table({("m", 1): PEAK_AT_028_SI_04, ("m", 2): PEAK_AT_043_SI_01})
    table = table[~((table["seed"] == 2) & (table["radius"] == 1.0))]
    result = temporal_metrics.size_tuning_measures(table, category="model")
    result = result.set_index("seed")
    assert result.loc[1, "suppression_index"] == pytest.approx(0.4)
    assert np.isnan(result.loc[2, "suppression_index"])
    assert result.loc[2, "preferred_radius"] == 0.43
    assert "no response at the largest radius 1" in caplog.text


def test_the_index_exceeds_one_if_the_response_at_the_largest_radius_is_negative():
    result = _measures({("m", 1): [0.2, 0.5, 1.0, 0.8, 0.5, 0.2, 0.0, -0.5]})
    assert result["suppression_index"].iloc[0] == pytest.approx(1.5)


def test_measures_without_category_or_seed():
    table = _curve_table({("m", 1): PEAK_AT_028_SI_04})[
        ["radius", f"{LAYER}_late_response"]
    ]
    result = temporal_metrics.size_tuning_measures(table)
    assert list(result.columns)[:1] == ["preferred_radius"]
    assert result["preferred_radius"].iloc[0] == 0.28


def test_a_text_radius_raises():
    table = _curve_table({("m", 1): SATURATING}).assign(radius="big")
    with pytest.raises(ValueError, match="not numeric"):
        temporal_metrics.size_tuning_measures(table, category="model")


def test_a_table_without_the_radius_raises():
    table = _curve_table({("m", 1): SATURATING}).drop(columns="radius")
    with pytest.raises(ValueError, match="no 'radius' column"):
        temporal_metrics.size_tuning_measures(table, category="model")


# --- normalize_size ------------------------------------------------------------


def test_normalized_radius_is_one_at_the_summation_field():
    table = _curve_table({("m", 1): PEAK_AT_028_SI_04, ("m", 2): PEAK_AT_043_SI_01})
    field = temporal_metrics.size_tuning_measures(table, category="model")
    relative = temporal_metrics.normalize_size(table, field, category="model")

    assert relative.index.equals(table.index)
    at_peak = table[(table["seed"] == 1) & (table["radius"] == 0.28)].index[0]
    assert relative[at_peak] == pytest.approx(1.0)
    at_largest = table[(table["seed"] == 2) & (table["radius"] == 1.0)].index[0]
    assert relative[at_largest] == pytest.approx(1.0 / 0.43)


def test_normalizing_by_another_arms_field_shows_the_shift():
    """Without feedback the peak sits at 0.43; in units of the field with
    feedback (0.28) it is 0.43 / 0.28."""
    fb = _curve_table({("m", 1): PEAK_AT_028_SI_04})
    nofb = _curve_table({("m", 1): PEAK_AT_043_SI_01})
    field_fb = temporal_metrics.size_tuning_measures(fb, category="model")
    relative = temporal_metrics.normalize_size(nofb, field_fb, category="model")
    peak = nofb[nofb["radius"] == 0.43].index[0]
    assert relative[peak] == pytest.approx(0.43 / 0.28)


def test_normalized_radius_is_missing_for_a_group_without_a_field():
    table = _curve_table({("m", 1): SATURATING, ("m", 2): SATURATING})
    field = temporal_metrics.size_tuning_measures(
        table[table["seed"] == 1], category="model"
    )
    relative = temporal_metrics.normalize_size(table, field, category="model")
    assert relative[table["seed"] == 1].notna().all()
    assert relative[table["seed"] == 2].isna().all()


# --- from response traces ------------------------------------------------------


def _traces(curves, dt=2.0, fboff=None):
    """Result table: per (model, seed, radius) a trace whose late response is
    the curve value. The first half of the stimulus holds a transient that
    grows with the radius, so the maximum over time sits at the largest radius
    and only the late response follows the curve."""
    t = (np.arange(int(round(DURATION / dt))) + 1) * dt
    on = (t > ONSET) & (t <= OFFSET)
    frames = []
    for (model, seed), responses in curves.items():
        for radius, response in zip(RADII, responses):
            evoked = np.where(t <= MIDDLE, 3.0 * radius + response, response)
            frame = pd.DataFrame(
                {
                    "times_index": np.arange(len(t)),
                    "sample_index": 0,
                    "label_index": np.where(on, 3, -1),
                    COLUMN: BASELINE + np.where(t > ONSET, evoked, 0.0),
                    "model": model,
                    "seed": seed,
                    "radius": radius,
                }
            )
            frames.append(ensure_time_base(frame, dt=dt))
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("dt", [1.0, 2.0])
def test_summary_recovers_the_peak_and_suppression_from_traces(dt):
    arms = {
        "fb": _traces({("m", 1): PEAK_AT_028_SI_04}, dt),
        "nofb": _traces({("m", 1): PEAK_AT_043_SI_01}, dt),
    }
    measures, curves = temporal_metrics.summarize_size_tuning(
        arms, [LAYER], "radius", "model"
    )

    by_arm = measures.set_index("fb")
    assert by_arm.loc["fb", "preferred_radius"] == 0.28
    assert by_arm.loc["fb", "suppression_index"] == pytest.approx(0.4)
    assert by_arm.loc["nofb", "preferred_radius"] == 0.43
    assert by_arm.loc["nofb", "suppression_index"] == pytest.approx(0.1)
    assert set(measures["layer"]) == {LAYER}
    assert len(curves) == 2 * len(RADII)


def test_summary_normalizes_each_arm_by_its_own_and_by_the_fb_field():
    arms = {
        "fb": _traces({("m", 1): PEAK_AT_028_SI_04}),
        "nofb": _traces({("m", 1): PEAK_AT_043_SI_01}),
    }
    _, curves = temporal_metrics.summarize_size_tuning(
        arms, [LAYER], "radius", "model"
    )
    nofb_peak = curves[(curves["fb"] == "nofb") & (curves["radius"] == 0.43)].iloc[0]
    assert nofb_peak["radius_rel"] == pytest.approx(1.0)
    assert nofb_peak["radius_rel_fb"] == pytest.approx(0.43 / 0.28)
    fb_peak = curves[(curves["fb"] == "fb") & (curves["radius"] == 0.28)].iloc[0]
    assert fb_peak["radius_rel"] == pytest.approx(1.0)
    assert fb_peak["radius_rel_fb"] == pytest.approx(1.0)
    assert nofb_peak["late_response"] == pytest.approx(1.0)


def test_summary_without_the_fb_arm_leaves_the_fb_units_empty():
    arms = {"nofb": _traces({("m", 1): PEAK_AT_043_SI_01})}
    _, curves = temporal_metrics.summarize_size_tuning(
        arms, [LAYER], "radius", "model"
    )
    assert curves["radius_rel_fb"].isna().all()
    assert curves["radius_rel"].notna().all()


def test_summary_skips_a_layer_without_a_response_column(caplog):
    arms = {"fb": _traces({("m", 1): SATURATING})}
    measures, _ = temporal_metrics.summarize_size_tuning(
        arms, [LAYER, "V9_L23"], "radius", "model"
    )
    assert set(measures["layer"]) == {LAYER}
    assert "No column V9_L23_response_avg" in caplog.text


# --- command line --------------------------------------------------------------


def _write(tmp_path, name, curves_by_seed):
    paths = []
    for seed, curve in curves_by_seed.items():
        path = tmp_path / f"{name}{seed}.csv"
        _traces({("m", seed): curve}).drop(columns="time_ms").to_csv(path, index=False)
        paths.append(str(path))
    return paths


def _cli(tmp_path, *extra):
    fb = _write(tmp_path, "fb", {7000: PEAK_AT_028_SI_04, 7001: PEAK_AT_028_SI_04})
    nofb = _write(tmp_path, "nofb", {7000: PEAK_AT_043_SI_01, 7001: PEAK_AT_043_SI_01})
    output = tmp_path / "out" / "size_tuning.csv"
    temporal_metrics.main(
        [
            "sizetuning",
            "--data",
            *fb,
            "--data-nofb",
            *nofb,
            "--layers",
            LAYER,
            "--category",
            "model",
            "--output",
            str(output),
            *extra,
        ]
    )
    return output


def test_cli_writes_the_measures_and_the_curves_of_both_arms(tmp_path):
    output = _cli(tmp_path)

    measures = pd.read_csv(output)
    assert len(measures) == 4  # 2 arms × 2 seeds
    nofb = measures[measures["fb"] == "nofb"]
    assert (nofb["preferred_radius"] == 0.43).all()
    assert nofb["suppression_index"].tolist() == pytest.approx([0.1, 0.1])
    fb = measures[measures["fb"] == "fb"]
    assert fb["suppression_index"].tolist() == pytest.approx([0.4, 0.4])

    curves = pd.read_csv(output.with_name("size_tuning_curves.csv"))
    assert len(curves) == 2 * 2 * len(RADII)
    assert {"radius_rel", "radius_rel_fb", "late_response"} <= set(curves.columns)


def test_cli_takes_a_path_for_the_curves(tmp_path):
    curves_path = tmp_path / "elsewhere" / "curves.csv"
    output = _cli(tmp_path, "--curves-output", str(curves_path))
    assert output.exists()
    assert curves_path.exists()
    assert not output.with_name("size_tuning_curves.csv").exists()


def test_cli_works_without_the_nofb_arm(tmp_path):
    fb = _write(tmp_path, "fb", {7000: PEAK_AT_028_SI_04})
    output = tmp_path / "size_tuning.csv"
    temporal_metrics.main(
        [
            "sizetuning",
            "--data",
            *fb,
            "--layers",
            LAYER,
            "--category",
            "model",
            "--output",
            str(output),
        ]
    )
    assert set(pd.read_csv(output)["fb"]) == {"fb"}


def test_cli_fails_without_any_result(tmp_path):
    fb = _write(tmp_path, "fb", {7000: PEAK_AT_028_SI_04})
    output = tmp_path / "size_tuning.csv"
    with pytest.raises(SystemExit, match="No size tuning could be computed"):
        temporal_metrics.main(
            [
                "sizetuning",
                "--data",
                *fb,
                "--layers",
                "V9_L23",
                "--category",
                "model",
                "--output",
                str(output),
            ]
        )
    assert not output.exists()
