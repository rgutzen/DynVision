"""Tests for the connection modules (dynvision/model_components/layer_connections.py).

`upsample_size` sets the target grid of a connection at construction. It is
needed where the target grid is not an integer multiple of the source grid,
as for CIRCE's FB from IT L5/6 (grid 4) to V4 L2/3 (grid 7). `nonlinearity`
and `relay` carry CIRCE's path nonlinearities (`nlmode=path`, `nlmode=relay`).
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


# Path nonlinearity (SPECS C3): applied to h after the conv and the upsampling,
# before integrate_signal.


class _Recorder(nn.Module):
    """Identity that records the shape it sees."""

    def __init__(self):
        super().__init__()
        self.shapes = []

    def forward(self, h):
        self.shapes.append(tuple(h.shape))
        return h


def test_nonlinearity_defaults_to_none():
    assert make_feedback().nonlinearity is None


def test_nonlinearity_acts_after_conv_and_upsample():
    recorder = _Recorder()
    conn = make_feedback(upsample_size=(7, 7), nonlinearity=recorder)

    conn(torch.zeros(BATCH, OUT_CHANNELS, 7, 7), torch.randn(BATCH, 3, 4, 4))

    assert recorder.shapes == [(BATCH, OUT_CHANNELS, 7, 7)]


def test_relu_nonlinearity_rectifies_the_additive_term():
    torch.manual_seed(0)
    conn = make_feedback(nonlinearity=nn.ReLU())
    with torch.no_grad():
        conn.conv.weight.normal_(0.0, 1.0)
    x = torch.randn(BATCH, OUT_CHANNELS, 6, 6)
    h = torch.randn(BATCH, IN_CHANNELS, 6, 6)

    out = conn(x, h)

    expected = x + torch.relu(conn.conv(h))
    assert torch.allclose(out, expected)
    assert (out - x).min() >= 0
    assert (conn.conv(h) < 0).any()  # the ReLU had something to remove


def test_relu_nonlinearity_keeps_the_gain_at_least_one():
    torch.manual_seed(0)
    conn = make_feedback(integration_strategy="multiplicative", nonlinearity=nn.ReLU())
    with torch.no_grad():
        conn.conv.weight.normal_(0.0, 1.0)
    h = torch.randn(BATCH, IN_CHANNELS, 6, 6)

    gain = conn(torch.ones(BATCH, OUT_CHANNELS, 6, 6), h)

    # tanh saturates to exactly 1 in float32, so the bound 2 is reachable.
    assert gain.min() >= 1.0
    assert gain.max() <= 2.0
    assert gain.max() > 1.0


def test_nonlinearity_accepts_a_plain_function():
    conn = make_feedback(nonlinearity=torch.tanh)
    h = torch.randn(BATCH, IN_CHANNELS, 6, 6)

    out = conn(torch.zeros(BATCH, OUT_CHANNELS, 6, 6), h)

    assert torch.allclose(out, torch.tanh(conn.conv(h)))


@pytest.mark.parametrize("bad", ["relu", 1, 0.5, [nn.ReLU()]])
def test_nonlinearity_rejects_non_callables(bad):
    with pytest.raises(TypeError, match="nonlinearity"):
        make_feedback(nonlinearity=bad)


# Signed relay (SPECS C3): ReLU(W+ * h) - ReLU(W- * h).


class _Abs(nn.Module):
    def forward(self, w):
        return w.abs()


def _abs_parametrization(module: nn.Module) -> nn.Module:
    torch.nn.utils.parametrize.register_parametrization(module, "weight", _Abs())
    return module


def test_relay_defaults_to_off():
    conn = make_feedback()

    assert conn.relay is False
    assert not hasattr(conn, "conv_neg")


def test_relay_builds_a_second_conv_of_the_same_shape():
    conn = make_feedback(relay=True)
    plain = make_feedback()

    assert isinstance(conn.conv_neg, nn.Conv2d)
    assert conn.conv_neg.weight.shape == conn.conv.weight.shape
    assert conn.conv_neg.bias.shape == conn.conv.bias.shape
    n_relay = sum(p.numel() for p in conn.parameters())
    n_plain = sum(p.numel() for p in plain.parameters())
    assert n_relay == 2 * n_plain


def test_relay_forward_is_a_difference_of_rectified_convs():
    torch.manual_seed(0)
    conn = make_feedback(relay=True, upsample_size=(7, 7))
    with torch.no_grad():
        conn.conv.weight.normal_(0.0, 1.0)
        conn.conv_neg.weight.normal_(0.0, 1.0)
    x = torch.randn(BATCH, OUT_CHANNELS, 7, 7)
    h = torch.randn(BATCH, IN_CHANNELS, 4, 4)

    out = conn(x, h)

    relay = torch.relu(conn.conv(h)) - torch.relu(conn.conv_neg(h))
    assert torch.allclose(out, x + conn.upsample(relay))
    assert (out - x).min() < 0 < (out - x).max()  # signed


def test_relay_difference_is_the_h_of_the_gain():
    torch.manual_seed(0)
    conn = make_feedback(relay=True, integration_strategy="multiplicative")
    with torch.no_grad():
        conn.conv.weight.normal_(0.0, 1.0)
        conn.conv_neg.weight.normal_(0.0, 1.0)
    x = torch.randn(BATCH, OUT_CHANNELS, 6, 6)
    h = torch.randn(BATCH, IN_CHANNELS, 6, 6)

    out = conn(x, h)

    relay = torch.relu(conn.conv(h)) - torch.relu(conn.conv_neg(h))
    assert torch.allclose(out, x * (1 + torch.tanh(relay)))


def test_relay_convs_share_the_connection_init():
    torch.manual_seed(0)
    conn = Feedback(
        delay_index=1,
        in_channels=64,
        out_channels=64,
        kernel_size=3,
        force_conv=True,
        relay=True,
    )
    for conv in (conn.conv, conn.conv_neg):
        assert conv.weight.std().item() == pytest.approx(0.001, rel=0.1)
        assert torch.all(conv.bias == 0)
    assert not torch.equal(conn.conv.weight, conn.conv_neg.weight)


def test_relay_conv_neg_receives_the_parametrization():
    conn = make_feedback(relay=True, parametrization=_abs_parametrization)

    for conv in (conn.conv, conn.conv_neg):
        assert torch.nn.utils.parametrize.is_parametrized(conv, "weight")
        assert conv.weight.min() >= 0


def test_relay_builds_convs_without_force_conv():
    conn = Feedback(
        delay_index=1, in_channels=4, out_channels=4, force_conv=False, relay=True
    )

    assert isinstance(conn.conv, nn.Conv2d)
    assert isinstance(conn.conv_neg, nn.Conv2d)


def test_relay_with_auto_adapt_builds_both_convs_on_first_forward():
    conn = Feedback(delay_index=1, auto_adapt=True, relay=True)

    out = conn(torch.zeros(BATCH, OUT_CHANNELS, 6, 6), torch.randn(BATCH, 3, 6, 6))

    assert conn.conv_neg.weight.shape == conn.conv.weight.shape
    assert out.shape == (BATCH, OUT_CHANNELS, 6, 6)
