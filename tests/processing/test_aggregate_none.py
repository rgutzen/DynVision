"""A category value ``none`` survives aggregation and loading.

``rctype=none`` (CIRCE's ``rcsup=none``) is written by the aggregation as an
empty field, because the resolved config turns the string into ``None``.
``pd.read_csv`` reads the empty field as missing and ``groupby`` drops those
rows, so a plot or table lost the variant without a warning.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dynvision.processing.aggregate_experiment_data import aggregate_test_data
from dynvision.utils.visualization_utils import (
    NONE_CATEGORY_VALUE,
    load_result_data,
)

CONFIG = {
    "model.dt": 2.0,
    "model.n_timesteps": 20,
    "model.idle_timesteps": 20,
    "data.contrast": 0.5,
    "seed": 7000,
}


def _run(tmp_path: Path, rctype: str, contrast: float = 0.5):
    """One run's Stage 1 file and config, laid out like reports/."""
    run_dir = (
        tmp_path
        / "reports"
        / "contrast"
        / f"DyRCNNx8:tsteps=20+dt=2+rctype={rctype}_7000"
        / "imagenette:all_trained-best"
        / "abcd1234"
    )
    run_dir.mkdir(parents=True)
    config_file = run_dir / "test_outputs.csv.config.yaml"
    with config_file.open("w") as handle:
        yaml.safe_dump({**CONFIG, "data.contrast": contrast}, handle)
    data_file = run_dir / "test_data.csv"
    pd.DataFrame(
        {
            "sample_index": np.repeat([0, 1], 3),
            "times_index": np.tile([0, 1, 2], 2),
            "label_index": 3,
            "first_label_index": 3,
            "accuracy": [0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        }
    ).to_csv(data_file, index=False)
    return data_file, config_file


def _aggregate(tmp_path: Path, rctypes) -> pd.DataFrame:
    runs = [_run(tmp_path, rctype) for rctype in rctypes]
    combined, _ = aggregate_test_data(
        test_data_files=[data for data, _ in runs],
        config_files=[config for _, config in runs],
        data_arg_key="contrast",
        category="rctype",
        extra_parameters=[],
    )
    return combined


def _mean_accuracy(df: pd.DataFrame) -> pd.Series:
    return df.groupby("rctype")["accuracy"].mean()


def test_aggregation_writes_none_as_text(tmp_path):
    combined = _aggregate(tmp_path, ["none", "full"])
    assert set(combined["rctype"]) == {NONE_CATEGORY_VALUE, "full"}


def test_none_round_trips_through_the_csv(tmp_path):
    """The aggregation writer and the loader keep rctype=none in the groupby."""
    combined = _aggregate(tmp_path, ["none", "full"])
    out = tmp_path / "aggregated.csv"
    combined.to_csv(out, index=False)

    # pd.read_csv alone keeps the string, because "none" is not a default NA value
    assert pd.read_csv(out)["rctype"].isna().sum() == 0

    df = load_result_data(out, category="rctype")
    assert set(_mean_accuracy(df).index) == {"none", "full"}
    assert len(df) == len(combined)


def test_old_file_with_an_empty_field_loads_as_none(tmp_path):
    """A file written before the fix holds '' where the value is none."""
    combined = _aggregate(tmp_path, ["none", "full"])
    old = combined.copy()
    old.loc[old["rctype"] == NONE_CATEGORY_VALUE, "rctype"] = ""
    out = tmp_path / "old_format.csv"
    old.to_csv(out, index=False)

    # Without the category, the variant is dropped silently: the bug
    assert set(_mean_accuracy(load_result_data(out)).index) == {"full"}

    df = load_result_data(out, category="rctype")
    assert set(_mean_accuracy(df).index) == {"none", "full"}
    assert df["rctype"].isna().sum() == 0


def test_only_the_named_category_is_filled(tmp_path):
    combined = _aggregate(tmp_path, ["full"])
    combined["note"] = [None] * len(combined)
    combined.loc[0, "rctype"] = ""
    out = tmp_path / "other_column.csv"
    combined.to_csv(out, index=False)

    df = load_result_data(out, category="rctype")
    assert df["note"].isna().all()
    assert df["rctype"].iloc[0] == "none"


def test_category_that_is_not_a_column_is_ignored(tmp_path):
    out = tmp_path / "plain.csv"
    _aggregate(tmp_path, ["full"]).to_csv(out, index=False)
    df = load_result_data(out, category="not_a_column")
    assert "not_a_column" not in df.columns


def test_numeric_category_is_left_alone(tmp_path):
    out = tmp_path / "numeric.csv"
    combined = _aggregate(tmp_path, ["full"])
    combined["tsteps"] = 20
    combined.to_csv(out, index=False)
    df = load_result_data(out, category="tsteps")
    assert df["tsteps"].dtype.kind == "i"


@pytest.mark.parametrize("category", [None, ""])
def test_no_category_changes_nothing(tmp_path, category):
    combined = _aggregate(tmp_path, ["full"])
    combined.loc[0, "rctype"] = ""
    out = tmp_path / "unchanged.csv"
    combined.to_csv(out, index=False)
    assert load_result_data(out, category=category)["rctype"].isna().sum() == 1
