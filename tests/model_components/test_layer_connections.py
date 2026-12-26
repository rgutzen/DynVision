"""Tests for the connection modules (dynvision/model_components/layer_connections.py).

`upsample_size` sets the target grid of a connection at construction. It is
needed where the target grid is not an integer multiple of the source grid,
as for CIRCE's FB from IT L5/6 (grid 4) to V4 L2/3 (grid 7).
"""

import pytest
import torch
import torch.nn as nn

from dynvision.model_components.layer_connections import Feedback, Skip

BATCH = 2
IN_CHANNELS = 3
OUT_CHANNELS = 5


def make_feedback(**overrides) -> Feedback:
    base = dict(
        delay_index=1,
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        kernel_size=3,
        force_conv=True,
    )
    return Feedback(**{**base, **overrides})


@pytest.mark.parametrize(
    "source_grid, target_grid",
    [(4, 7), (2, 4), (7, 14), (28, 56), (5, 5)],
)
def test_upsample_size_gives_target_grid(source_grid, target_grid):
    conn = make_feedback(upsample_size=(target_grid, target_grid))
    x = torch.randn(BATCH, OUT_CHANNELS, target_grid, target_grid)
    h = torch.randn(BATCH, IN_CHANNELS, source_grid, source_grid)

    out = conn(x, h)

    assert out.shape == (BATCH, OUT_CHANNELS, target_grid, target_grid)


def test_upsample_is_built_at_construction():
    conn = make_feedback(upsample_size=(4, 7))

    assert isinstance(conn.upsample, nn.Upsample)
    assert conn.upsample.size == (4, 7)
    assert conn.upsample_size == (4, 7)


def test_upsample_size_accepts_an_int():
    conn = make_feedback(upsample_size=7)

    out = conn(torch.zeros(BATCH, OUT_CHANNELS, 7, 7), torch.randn(BATCH, 3, 4, 4))

    assert conn.upsample.size == (7, 7)
    assert out.shape[-2:] == (7, 7)


def test_upsample_size_rejects_auto_adapt():
    with pytest.raises(ValueError, match="auto_adapt"):
        Feedback(delay_index=1, auto_adapt=True, upsample_size=(7, 7))


def test_without_upsample_size_nothing_is_upsampled():
    conn = make_feedback()
    h = torch.randn(BATCH, IN_CHANNELS, 6, 6)

    out = conn(torch.zeros(BATCH, OUT_CHANNELS, 6, 6), h)

    assert conn.upsample is False
    assert out.shape == (BATCH, OUT_CHANNELS, 6, 6)


@pytest.mark.parametrize(
    "source_grid, target_grid", [(28, 14), (14, 7), (8, 4), (7, 4)]
)
def test_skip_stride_two_halves_the_grid(source_grid, target_grid):
    conn = Skip(
        delay_index=1,
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        kernel_size=3,
        stride=2,
        scale_factor=1,
        force_conv=True,
    )
    h = torch.randn(BATCH, IN_CHANNELS, source_grid, source_grid)

    out = conn(torch.zeros(BATCH, OUT_CHANNELS, target_grid, target_grid), h)

    assert conn.upsample is False
    assert out.shape == (BATCH, OUT_CHANNELS, target_grid, target_grid)
