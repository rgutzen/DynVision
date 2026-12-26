"""Temporal response measures: onset latency, decay time, late response.

Each measure is checked on a synthetic trace whose value is known:

- ``onset_latency`` on a delayed rise, linear (exact under linear
  interpolation) and exponential (analytic value);
- ``decay_time`` on a fall after the offset, linear and exponential;
- ``late_response`` on a trace that steps up in the second half of the stimulus;
- an undefined decay stays empty and warns;
- ``fb_effect`` on two synthetic arms, and the command line.

Every trace runs at dt = 1 and dt = 2 ms; the stimulus is on from 10 to 50 ms
and the spontaneous level is 0.3.
"""

import numpy as np
import pandas as pd
import pytest

from dynvision.processing import temporal_metrics
from dynvision.processing.time_base import ensure_time_base
from dynvision.visualization import plot_dynamics as pd_mod

LAYER = "V1_L23"
COLUMN = f"{LAYER}_response_avg"
BASELINE = 0.3
ONSET, OFFSET, DURATION = 10.0, 50.0, 100.0


def _times(dt):
    return (np.arange(int(round(DURATION / dt))) + 1) * dt


def _table(dt, evoked, **columns):
    """One sample's trace ``baseline + evoked(t)`` with stimulus samples in
    (ONSET, OFFSET] ms; ``columns`` become constant columns. ``evoked`` is
    zero before the stimulus."""
    t = _times(dt)
    on = (t > ONSET) & (t <= OFFSET)
    frame = pd.DataFrame(
        {
            "times_index": np.arange(len(t)),
            "sample_index": columns.pop("sample_index", 0),
            "label_index": np.where(on, 3, -1),
            COLUMN: BASELINE + np.where(t > ONSET, evoked(t), 0.0),
            "model": "m",
            "arm": "a",
            **columns,
        }
    )
    return ensure_time_base(frame, dt=dt)


def _value(df, metric, parameter="arm", category="model"):
    result = pd_mod.calculate_metrics(df, LAYER, parameter, category, metric)
    return result[f"{LAYER}_{metric}"].iloc[0]


# --- onset_latency -------------------------------------------------------------


def _delayed_ramp(t):
    """Zero until 16 ms, then 0.1 per ms up to 1.0 at 26 ms, then flat."""
    return np.clip((t - 16.0) * 0.1, 0.0, 1.0)


@pytest.mark.parametrize("dt", [1.0, 2.0])
def test_onset_latency_of_a_delayed_ramp_is_exact(dt):
    """Half the peak (0.5) is reached at 21 ms: 11 ms after the 10 ms onset."""
    value = _value(_table(dt, _delayed_ramp), "onset_latency")
    assert value == pytest.approx(11.0, abs=1e-9)


@pytest.mark.parametrize("dt", [1.0, 2.0])
def test_onset_latency_of_a_delayed_exponential_rise(dt):
    """Rise 1 - exp(-(t - 20) / 8) after a 10 ms delay, to the peak at 100 ms."""
    tau, start = 8.0, ONSET + 10.0

    def rise(t):
        return np.where(t > start, 1 - np.exp(-(t - start) / tau), 0.0)

    peak = rise(_times(dt)).max()
    expected = (start - ONSET) - tau * np.log(1 - peak / 2)
    value = _value(_table(dt, rise), "onset_latency")
    assert value == pytest.approx(expected, abs=0.1)


def test_onset_latency_ignores_the_spontaneous_level():
    """The same ramp on a higher baseline gives the same latency."""
    low = _table(2.0, _delayed_ramp)
    high = low.assign(**{COLUMN: low[COLUMN] + 5.0})
    assert _value(high, "onset_latency") == pytest.approx(_value(low, "onset_latency"))


def test_onset_latency_is_undefined_without_an_evoked_response(caplog):
    df = _table(2.0, lambda t: np.zeros_like(t))
    result = pd_mod.calculate_metrics(df, LAYER, "arm", "model", "onset_latency")
    assert result[f"{LAYER}_onset_latency"].isna().all()
    assert "onset_latency is undefined" in caplog.text


# --- decay_time ----------------------------------------------------------------


def _linear_fall(t):
    """1 until offset, then a linear fall to 0 over 20 ms."""
    return np.clip(1.0 - (t - OFFSET) / 20.0, 0.0, 1.0)


@pytest.mark.parametrize("dt", [1.0, 2.0])
def test_decay_time_of_a_linear_fall_is_exact(dt):
    """The fall reaches 1/e after 20 (1 - 1/e) ms."""
    value = _value(_table(dt, _linear_fall), "decay_time")
    assert value == pytest.approx(20.0 * (1 - 1 / np.e), abs=1e-9)


@pytest.mark.parametrize("dt", [1.0, 2.0])
def test_decay_time_of_an_exponential_fall_is_its_time_constant(dt):
    tau = 10.0

    def fall(t):
        return np.where(t <= OFFSET, 1.0, np.exp(-(t - OFFSET) / tau))

    assert _value(_table(dt, fall), "decay_time") == pytest.approx(tau, abs=0.2)


def test_decay_time_does_not_depend_on_the_amplitude():
    unit = _table(2.0, _linear_fall)
    scaled = unit.assign(**{COLUMN: BASELINE + 7.0 * (unit[COLUMN] - BASELINE)})
    assert _value(scaled, "decay_time") == pytest.approx(_value(unit, "decay_time"))


def test_decay_time_is_undefined_if_the_response_does_not_fall(caplog):
    """A response that stays up until the trace ends stays empty and warns."""
    df = _table(2.0, lambda t: np.where(t <= OFFSET, 1.0, 0.8))
    result = pd_mod.calculate_metrics(df, LAYER, "arm", "model", "decay_time")
    assert result[f"{LAYER}_decay_time"].isna().all()
    assert "decay_time is undefined for 1 groups" in caplog.text
    assert "does not fall to 1/e" in caplog.text


def test_decay_time_is_undefined_if_the_response_at_offset_is_not_positive(caplog):
    df = _table(2.0, lambda t: np.where(t < OFFSET, 1.0, -0.2))
    result = pd_mod.calculate_metrics(df, LAYER, "arm", "model", "decay_time")
    assert result[f"{LAYER}_decay_time"].isna().all()
    assert "at offset is not positive" in caplog.text


def test_trace_metrics_raises_for_an_undefined_decay():
    t = _times(2.0)
    on = (t > ONSET) & (t <= OFFSET)
    with pytest.raises(ValueError, match="not positive"):
        pd_mod._trace_metrics(t, np.zeros_like(t), on, 2.0, "decay_time")


# --- late_response -------------------------------------------------------------


@pytest.mark.parametrize("dt", [1.0, 2.0])
def test_late_response_is_the_mean_over_the_second_half_of_the_stimulus(dt):
    """0.5 in the first half of (10, 50] ms, 2.0 in the second, 9.0 after."""

    def steps(t):
        return np.where(t <= 30.0, 0.5, np.where(t <= OFFSET, 2.0, 9.0))

    assert _value(_table(dt, steps), "late_response") == pytest.approx(2.0)


# --- spread over seeds and samples ---------------------------------------------


def _seeded(decays_per_sample):
    """Two seeds × one sample per entry of ``decays_per_sample`` (True: the
    sample's response falls after offset; False: it stays up)."""
    frames = []
    for seed in (7000, 7001):
        for sample, decays in enumerate(decays_per_sample):
            tau = 10.0 + (seed - 7000)  # seed 7001 decays 10% more slowly

            def trace(t, decays=decays, tau=tau):
                fall = np.exp(-(t - OFFSET) / tau) if decays else 1.0
                return np.where(t <= OFFSET, 1.0, fall)

            frames.append(_table(2.0, trace, seed=seed, sample_index=sample))
    return pd.concat(frames, ignore_index=True)


def test_metric_summary_reports_spread_over_seeds_and_samples():
    df = _seeded([True, True])
    summary = pd_mod.metric_summary(df, LAYER, "arm", "model", "decay_time")

    row = summary.iloc[0]
    assert row["n_seeds"] == 2
    assert row["n_samples"] == 4
    assert row["mean_over_seeds"] == pytest.approx(10.5, abs=0.2)
    assert row["sd_over_seeds"] == pytest.approx(0.7, abs=0.1)
    assert row["sd_over_samples"] > 0


def test_metric_summary_skips_samples_where_decay_is_undefined():
    """A sample that never falls leaves the other samples' values intact."""
    df = _seeded([True, True, False])
    summary = pd_mod.metric_summary(df, LAYER, "arm", "model", "decay_time")

    row = summary.iloc[0]
    assert row["n_samples"] == 4  # 2 seeds × the 2 samples that fall
    assert row["median_over_samples"] == pytest.approx(10.5, abs=0.2)


def test_metric_summary_is_empty_if_no_sample_has_a_decay():
    df = _seeded([False, False])
    assert pd_mod.metric_summary(df, LAYER, "arm", "model", "decay_time").empty


# --- fb_effect -----------------------------------------------------------------


def _arms(ffonly_values):
    """Two models × two seeds; late response is 1.0 + gain with feedback
    (ffonly false) and 1.0 without. Gain per (model, seed) is known."""
    gain = {
        ("short", 7000): 0.5,
        ("short", 7001): 0.7,
        ("long", 7000): 1.5,
        ("long", 7001): 1.1,
    }
    frames = []
    for (model, seed), g in gain.items():
        for arm, ffonly in zip(("true", "false"), ffonly_values):

            def trace(t, arm=arm, g=g):
                return np.where(t <= OFFSET, 1.0 + (g if arm == "false" else 0.0), 0.0)

            frames.append(_table(2.0, trace, model=model, seed=seed, ffonly=ffonly))
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("ffonly_values", [("true", "false"), (True, False)])
def test_fb_effect_is_false_minus_true_per_category_and_seed(ffonly_values):
    df = _arms(ffonly_values)
    table = pd_mod.metric_table(
        pd_mod.calculate_metrics(df, LAYER, "ffonly", "model", "late_response"),
        f"{LAYER}_late_response",
        "model",
        "ffonly",
    )

    effect = temporal_metrics.fb_effect(table)

    assert list(effect.columns) == ["model", "seed", "fb_effect"]
    by_group = effect.set_index(["model", "seed"])["fb_effect"]
    expected = {
        ("short", 7000): 0.5,
        ("short", 7001): 0.7,
        ("long", 7000): 1.5,
        ("long", 7001): 1.1,
    }
    assert by_group.to_dict() == pytest.approx(expected)


def test_fb_effect_drops_a_group_with_one_arm_and_warns(caplog):
    df = _arms(("true", "false"))
    df = df[
        ~((df["model"] == "long") & (df["seed"] == 7001) & (df["ffonly"] == "false"))
    ]
    table = pd_mod.metric_table(
        pd_mod.calculate_metrics(df, LAYER, "ffonly", "model", "late_response"),
        f"{LAYER}_late_response",
        "model",
        "ffonly",
    )

    effect = temporal_metrics.fb_effect(table)

    assert len(effect) == 3
    assert "1 of 4 groups lack a value" in caplog.text


def test_fb_effect_needs_both_arms():
    table = pd.DataFrame({"ffonly": ["true", "true"], "seed": [1, 2], "x": [1.0, 2.0]})
    with pytest.raises(ValueError, match="true and false"):
        temporal_metrics.fb_effect(table)


# --- command line --------------------------------------------------------------


def _write_runs(tmp_path):
    """One test_data.csv per seed, with ffonly as the parameter."""
    paths = []
    for seed in (7000, 7001):
        df = _arms(("true", "false"))
        df = df[df["seed"] == seed].drop(columns=["time_ms"])
        path = tmp_path / f"seed{seed}.csv"
        df.to_csv(path, index=False)
        paths.append(str(path))
    return paths


def test_cli_writes_the_tidy_summaries_of_all_layers_and_metrics(tmp_path):
    output = tmp_path / "out" / "summary.csv"
    temporal_metrics.main(
        [
            "--data",
            *_write_runs(tmp_path),
            "--layers",
            LAYER,
            "--parameter",
            "ffonly",
            "--category",
            "model",
            "--metrics",
            "late_response",
            "onset_latency",
            "--output",
            str(output),
        ]
    )

    result = pd.read_csv(output)
    assert set(result["metric"]) == {"late_response", "onset_latency"}
    assert set(result["layer"]) == {LAYER}
    assert {"grouping", "parameter", "group_value", "parameter_value"} <= set(
        result.columns
    )
    late = result[(result["metric"] == "late_response")]
    assert len(late) == 4  # 2 models × 2 arms
    row = late[
        (late["group_value"] == "short") & (late["parameter_value"] == False)
    ]  # noqa: E712
    assert row["mean_over_seeds"].iloc[0] == pytest.approx(1.0 + 0.6)
    assert row["n_seeds"].iloc[0] == 2


def test_cli_fails_without_any_result(tmp_path):
    output = tmp_path / "summary.csv"
    with pytest.raises(SystemExit, match="No metric could be computed"):
        temporal_metrics.main(
            [
                "--data",
                *_write_runs(tmp_path),
                "--layers",
                "V9_L23",
                "--parameter",
                "ffonly",
                "--category",
                "model",
                "--output",
                str(output),
            ]
        )
    assert not output.exists()
