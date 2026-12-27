"""Tests for CIRCE's variants as constructor parameters (SPECS C3).

The categories and values are those of the variant table in
docs/development/planning/circe/06-variants.md, plus the test-time switch
`fboff`. Values are passed as strings under their short names, as the
workflow passes them; the baseline value comes first.
"""

import logging
import math

import pytest
import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from dynvision.model_components import EulerStep, SupraLinearity
from dynvision.model_components.recurrence import FullConnection, SelfConnection
from dynvision.model_components.topographic_recurrence import (
    LocalLateralConnection,
    LocalSeparableConnection,
)
from dynvision.models import CIRCE
from dynvision.models.circe import dale_scale

N_CLASSES = 10
SMALL = 64  # px
STEPS = 5
TFB = 4  # ms, so that FB acts from step 2 of STEPS

VALUES = {
    "sktarget": ["l4", "l23"],
    "nlmode": ["pop", "path", "relay"],
    "fbint": ["mul", "add"],
    "supralin": ["1", "2"],
    "taumode": ["l4", "all", "l4l56"],
    # 06 scans bio and full; self and none check "any DynVision type".
    "rctype": ["bio", "full", "self", "none"],
    "rcsup": ["localdepthwise", "full", "none"],
    "rcgran": ["local", "self", "none"],
    "rcinf": ["localdepthwise", "full", "none"],
    "lgninf": ["false", "true"],
    "alpha": ["0.6", "0.5", "0.75"],
    "cbase": ["25", "16"],
    "fboff": ["false", "true"],
    "eimode": ["none", "c"],
}
CASES = [
    pytest.param({category: value}, id=f"{category}={value}")
    for category, values in VALUES.items()
    for value in values
] + [pytest.param({"alpha": "1", "cbase": "16"}, id="alpha=1,cbase=16")]

LAYERS = ("L4", "L23", "L56")


def build(size: int = SMALL, n_timesteps: int = STEPS, **args) -> CIRCE:
    torch.manual_seed(0)
    return CIRCE(
        input_dims=(n_timesteps, 3, size, size),
        n_classes=N_CLASSES,
        tfb=TFB,
        **args,
    )


def amplify(model: CIRCE) -> None:
    """Give paths 4-7 weights and biases large enough to move the output.

    Their own init (std 0.001) makes their effect tiny; equal weights in two
    models then differ only by the variant.
    """
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not name.startswith(("addfeedback_", "addskip_")):
                continue
            std = 0.05 if name.endswith("weight") else 0.01
            p.copy_(torch.randn(p.shape, generator=generator) * std)


def structure(model: CIRCE) -> list:
    """Module names and types, and parameter names and shapes."""
    modules = [(n, type(m).__name__) for n, m in model.named_modules()]
    params = [(n, tuple(v.shape)) for n, v in model.state_dict().items()]
    return sorted(modules) + sorted(params)


def run_steps(model: CIRCE, x: torch.Tensor, n_steps: int = STEPS) -> list:
    """Responses per step, from the model's own per-step loop."""
    model.reset()
    steps = []
    with torch.no_grad():
        for t in range(n_steps):
            _, responses = model._forward(
                x, t=t, feedforward_only=model.feedforward_only, store_responses=True
            )
            steps.append(responses)
    return steps


def same_responses(a: list, b: list) -> bool:
    return all(
        torch.allclose(sa[k], sb[k], rtol=1e-5, atol=1e-7)
        for sa, sb in zip(a, b)
        for k in sa
    )


@pytest.fixture(scope="module")
def image() -> torch.Tensor:
    return torch.rand(2, 3, SMALL, SMALL, generator=torch.Generator().manual_seed(3))


@pytest.fixture(scope="module")
def baseline() -> CIRCE:
    model = build()
    amplify(model)
    return model


@pytest.fixture(scope="module")
def baseline_steps(baseline, image) -> list:
    return run_steps(baseline, image)


class TestEveryValue:
    @pytest.mark.parametrize("args", CASES)
    def test_builds_runs_and_changes_structure_or_output(
        self, args, baseline, baseline_steps, image
    ):
        model = build(**args)
        is_baseline = all(VALUES.get(k, [None])[0] == v for k, v in args.items())

        if structure(model) != structure(baseline):
            assert not is_baseline, "a baseline value changed the structure"
            out = model(torch.rand(2, STEPS, 3, SMALL, SMALL))
            assert out.shape == (2, STEPS, N_CLASSES)
            assert torch.isfinite(out).all()
            return

        # Same structure: the same weights must give a different output.
        model.load_state_dict(baseline.state_dict())
        steps = run_steps(model, image)
        assert all(torch.isfinite(r).all() for step in steps for r in step.values())
        if is_baseline:
            assert same_responses(steps, baseline_steps)
        else:
            assert not same_responses(steps, baseline_steps)

    @pytest.mark.parametrize(
        "args",
        [
            {"nlmode": "fire"},
            {"sktarget": "l56"},
            {"fbint": "sub"},
            {"taumode": "l23"},
            {"lgninf": "maybe"},
            {"fboff": "sometimes"},
            {"eimode": "d"},
        ],
    )
    def test_rejects_unknown_values(self, args):
        with pytest.raises(ValueError):
            build(**args)

    def test_long_names_equal_short_names(self):
        short = build(nlmode="path", fbint="add", taumode="all", sktarget="l23")
        long = build(
            nonlinearity_mode="path",
            feedback_integration="additive",
            tau_mode="all",
            skip_target="l23",
        )

        assert structure(short) == structure(long)
        assert long.feedback_integration == "add"


class TestRecurrence:
    TYPES = {
        "localdepthwise": LocalSeparableConnection,
        "local": LocalLateralConnection,
        "full": FullConnection,
        "self": SelfConnection,
    }

    @pytest.mark.parametrize(
        "args, expected",
        [
            ({}, {"L23": "localdepthwise", "L4": "local", "L56": "localdepthwise"}),
            (
                {"rcsup": "full", "rcgran": "self", "rcinf": "none"},
                {"L23": "full", "L4": "self", "L56": "none"},
            ),
            (
                {"rctype": "full", "rcsup": "none", "rcgran": "none"},
                {"L23": "full", "L4": "full", "L56": "full"},
            ),
            ({"rctype": "none"}, {"L23": "none", "L4": "none", "L56": "none"}),
        ],
    )
    def test_type_per_layer(self, args, expected):
        model = build(**args)
        for name, population in model.populations.items():
            layer = name.split("_")[1]
            recurrence = population.module.recurrence
            if expected[layer] == "none":
                assert recurrence is None, name
            else:
                assert type(recurrence) is self.TYPES[expected[layer]], name


class TestTauMode:
    @pytest.mark.parametrize("mode", ["l4", "all", "l4l56"])
    def test_euler_step_in_the_listed_populations(self, mode):
        model = build(taumode=mode)
        layers = {"l4": {"L4"}, "all": set(LAYERS), "l4l56": {"L4", "L56"}}[mode]
        for name, population in model.populations.items():
            has_step = name.split("_")[1] in layers
            assert (population.tstep is not None) == has_step, name
            if has_step:
                assert isinstance(population.tstep, EulerStep)


class TestNonlinearityMode:
    def test_path_mode_rectifies_every_path(self):
        model = build(nlmode="path", lgninf="true")
        for name, population in model.populations.items():
            mid = population.module.mid_modules
            last = mid[-1] if isinstance(mid, nn.Sequential) else mid
            assert isinstance(last, nn.ReLU), name
            if name in ("V1_L4",) or name.endswith("_L23"):
                assert isinstance(mid[0], nn.MaxPool2d), name
        for name in model.paths:
            conn = getattr(model, name)
            assert isinstance(conn.nonlinearity, nn.ReLU), name
            assert not conn.relay, name
        assert isinstance(model.addlgn_V1_L56[-1], nn.ReLU)

    def test_path_mode_changes_the_output(self, baseline, baseline_steps, image):
        model = build(nlmode="path")
        model.load_state_dict(baseline.state_dict())  # ReLUs hold no weights

        assert not same_responses(run_steps(model, image), baseline_steps)

    def test_pop_mode_has_no_path_nonlinearity(self):
        model = build(lgninf="true")
        for name, population in model.populations.items():
            mid = population.module.mid_modules
            assert mid is None or isinstance(mid, nn.MaxPool2d), name
        for name in model.paths:
            assert getattr(model, name).nonlinearity is None, name
        assert not any(isinstance(m, nn.ReLU) for m in model.addlgn_V1_L56)

    def test_path_mode_mul_gain_is_at_least_one(self, image):
        model = build(nlmode="path", fbint="mul")
        amplify(model)
        run_steps(model, image)
        gains = [n for n, e in model.paths.items() if e.path == 5]
        assert len(gains) == 3
        for name in gains:
            conn = getattr(model, name)
            target = model.populations[model.paths[name].target]
            assert target.gain == name
            grid = model.sizes[model.paths[name].target]
            ones = torch.ones(2, grid.channels, grid.grid, grid.grid)
            with torch.no_grad():
                gain = conn(ones)
                pre = conn.upsample(
                    conn.conv(conn.source.get_hidden_state(conn.delay_index))
                )
            assert (pre < 0).any(), name  # the ReLU had something to remove
            assert gain.min() >= 1.0, name
            assert gain.max() <= 2.0, name

    def test_pop_mode_gain_can_be_below_one(self, baseline, image):
        run_steps(baseline, image)
        below = []
        for name, entry in baseline.paths.items():
            if entry.path != 5:
                continue
            grid = baseline.sizes[entry.target]
            with torch.no_grad():
                gain = getattr(baseline, name)(
                    torch.ones(2, grid.channels, grid.grid, grid.grid)
                )
            below.append(gain.min().item() < 1.0)
        assert any(below)

    def test_relay_doubles_the_weights_of_paths_4_to_6(self):
        pop, relay = build(), build(nlmode="relay")
        added = 0
        for name, entry in pop.paths.items():
            plain = sum(p.numel() for p in getattr(pop, name).conv.parameters())
            conn = getattr(relay, name)
            if entry.path in (4, 5, 6):
                assert conn.relay, name
                assert conn.nonlinearity is None, name
                doubled = sum(
                    p.numel()
                    for c in (conn.conv, conn.conv_neg)
                    for p in c.parameters()
                )
                assert doubled == 2 * plain, name
                added += plain
            else:
                assert not conn.relay and not hasattr(conn, "conv_neg"), name
        n_pop = sum(p.numel() for p in pop.parameters())
        n_relay = sum(p.numel() for p in relay.parameters())
        assert n_relay - n_pop == added

    def test_relay_modules_keep_feedback_names(self):
        model = build(nlmode="relay")
        for name, _ in model.named_parameters():
            if ".conv_neg." in name:
                assert name.startswith("addfeedback_"), name

    def test_relay_conv_neg_keeps_connection_init(self):
        model = build(size=224, n_timesteps=1, nlmode="relay")
        for name, entry in model.paths.items():
            if entry.path == 7:
                continue
            conv = getattr(model, name).conv_neg
            assert torch.all(conv.bias == 0), name
            assert conv.weight.std().item() == pytest.approx(0.001, rel=0.2), name


class TestFeedbackIntegration:
    @pytest.mark.parametrize(
        "fbint, strategy", [("mul", "multiplicative"), ("add", "additive")]
    )
    def test_path_5_strategy(self, fbint, strategy):
        model = build(fbint=fbint)
        for name, entry in model.paths.items():
            conn = getattr(model, name)
            target = model.populations[entry.target]
            if entry.path == 5:
                assert conn.integration_strategy == strategy, name
                assert (target.gain == name) == (fbint == "mul"), name
                assert (name in target.inputs) == (fbint == "add"), name
            else:
                assert conn.integration_strategy == "additive", name


class TestSupralinearity:
    def test_supralin_2_follows_the_relu(self):
        model = build(supralin="2")
        assert isinstance(model.supralin, SupraLinearity)
        assert model.supralin.n.item() == 2.0
        assert model.supralin.k.item() == pytest.approx(0.8)  # default k
        assert not model.supralin.n.requires_grad

        x = torch.randn(2, 4, 5, 5)
        assert torch.allclose(
            model.supralin(model.nonlin(x)), 0.8 * torch.relu(x) ** 2
        )

    def test_supralin_1_is_the_relu_alone(self):
        assert build(supralin="1").supralin is None


@pytest.fixture(scope="module")
def model_224() -> CIRCE:
    return build(size=224, n_timesteps=1, sktarget="l23")


class TestSkipTarget:
    def test_l23_modules_and_inputs(self):
        model = build(sktarget="l23")
        skips = {
            n: (e.source, e.target) for n, e in model.paths.items() if e.path == 7
        }
        assert skips == {
            "addskip_V4_L23": ("V1_L23", "V4_L23"),
            "addskip_IT_L23": ("V2_L23", "IT_L23"),
        }
        for name, (_, target) in skips.items():
            assert name in model.populations[target].inputs
        assert "addskip_V4_L4" not in model.populations["V4_L4"].inputs

    @pytest.mark.parametrize(
        "name, source_grid, conv_grid, target_grid",
        [("addskip_V4_L23", 28, 14, 7), ("addskip_IT_L23", 14, 7, 4)],
    )
    def test_l23_grids_at_224(
        self, model_224, name, source_grid, conv_grid, target_grid
    ):
        conn = getattr(model_224, name)
        entry = model_224.paths[name]
        assert model_224.sizes[entry.source].grid == source_grid
        assert model_224.sizes[entry.target].grid == target_grid
        assert conn.conv.stride == (2, 2) and conn.conv.kernel_size == (3, 3)
        assert conn.scale_factor == 1
        assert conn.upsample.size == (target_grid, target_grid)
        assert conn.upsample.mode == "bilinear"
        h = torch.randn(1, conn.conv.in_channels, source_grid, source_grid)
        assert conn.conv(h).shape[-1] == conv_grid
        x = torch.zeros(1, conn.conv.out_channels, target_grid, target_grid)
        assert conn(x, h).shape == x.shape

    def test_l4_skip_is_not_resampled(self):
        model = build(size=224, n_timesteps=1)
        for name in ("addskip_V4_L4", "addskip_IT_L4"):
            assert getattr(model, name).upsample is False

    @pytest.mark.parametrize(
        "name, fraction", [("addskip_V4_L23", 1 / 30), ("addskip_IT_L23", 1 / 10)]
    )
    def test_l23_init_as_l4(self, model_224, name, fraction):
        area = name.split("_")[1]
        path1 = getattr(model_224, f"{area}_L4").conv
        conv = getattr(model_224, name).conv

        ratio = conv.weight.std().item() / path1.weight.std().item()

        assert ratio == pytest.approx(fraction, rel=0.2)
        assert torch.all(conv.bias == 0)


class TestLgnInput:
    @pytest.mark.parametrize("size", [64, 96, 224])
    def test_grid_matches_v1_l56(self, size):
        model = build(size=size, n_timesteps=1, lgninf="true")
        out = model.addlgn_V1_L56(torch.zeros(1, 3, size, size))
        grid = model.sizes["V1_L56"].grid
        assert grid == math.ceil(size / 8)
        assert out.shape == (1, model.sizes["V1_L56"].channels, grid, grid)

    def test_wiring_and_learning_rate_group(self):
        model = build(lgninf="true")
        assert model.populations["V1_L56"].image_inputs == ["addlgn_V1_L56"]
        assert all(
            not p.image_inputs for n, p in model.populations.items() if n != "V1_L56"
        )
        assert "addlgn_V1_L56" not in model.paths
        for name, _ in model.named_parameters():
            if name.startswith("addlgn_"):
                assert "feedback" not in name and "recurrence" not in name

    def test_init_like_path_1(self):
        model = build(size=224, n_timesteps=1, lgninf="true")
        conv = model.addlgn_V1_L56[0]
        fan_in = conv.in_channels * 7 * 7
        assert conv.weight.std().item() == pytest.approx(
            math.sqrt(2.0 / fan_in), rel=0.1
        )
        assert torch.all(conv.bias == 0)

    def test_acts_in_the_same_step(self, image):
        model = build(lgninf="true")
        (with_lgn,) = run_steps(model, image, 1)
        with torch.no_grad():
            for p in model.addlgn_V1_L56.parameters():
                p.zero_()
        (without,) = run_steps(model, image, 1)

        assert not torch.allclose(with_lgn["V1_L56"], without["V1_L56"])
        assert torch.allclose(with_lgn["V1_L23"], without["V1_L23"])


class TestFeedbackOff:
    def test_equals_zeroed_feedback_between_areas(self, image):
        reference = build()
        amplify(reference)
        fboff = build(fboff="true")
        assert fboff.feedback_off
        assert set(fboff.state_dict()) == set(reference.state_dict())
        fboff.load_state_dict(reference.state_dict())  # strict: modules stay
        x = torch.rand(
            2, STEPS, 3, SMALL, SMALL, generator=torch.Generator().manual_seed(4)
        )

        with torch.no_grad():
            with_fb = reference(x)
            for name, entry in reference.paths.items():
                if entry.path in (5, 6):
                    for p in getattr(reference, name).conv.parameters():
                        p.zero_()
            expected = reference(x)
            out = fboff(x)

        assert not torch.allclose(with_fb, expected)  # FB mattered
        assert torch.allclose(out, expected, atol=1e-6)

    def test_keeps_recurrence_and_path_4(self, image):
        fboff = build(fboff="true")
        amplify(fboff)
        steps_on = run_steps(fboff, image)
        with torch.no_grad():
            for name, entry in fboff.paths.items():
                if entry.path == 4:
                    for p in getattr(fboff, name).conv.parameters():
                        p.zero_()
        steps_off = run_steps(fboff, image)

        assert not same_responses(steps_on, steps_off)

    def test_switch_can_be_set_at_test_time(self, baseline, baseline_steps, image):
        baseline.feedback_off = True
        try:
            steps = run_steps(baseline, image)
        finally:
            baseline.feedback_off = False
        assert not same_responses(steps, baseline_steps)


@pytest.fixture(scope="module")
def ei_model() -> CIRCE:
    return build(eimode="c")


def mean_gain(conv: nn.Module) -> float:
    """Mean over output channels of the summed (computed) weights."""
    return float(conv.weight.detach().sum() / conv.weight.shape[0])


class TestEiMode:
    """`eimode=c`: a local inhibitory partner per population (D3)."""

    def test_every_population_has_an_inhibitory_partner(self, ei_model):
        names = list(ei_model.populations)
        assert len(names) == 24
        for e, i in zip(names[::2], names[1::2]):
            spec = ei_model.populations[i]
            assert i == f"{e}I"
            assert spec.source == e
            assert ei_model.sizes[i].grid == ei_model.sizes[e].grid
            assert ei_model.sizes[i].channels == max(
                4, round(ei_model.sizes[e].channels / 4)
            )
            assert spec.module.recurrence is None
            assert spec.record
            entry = ei_model.paths[f"addinhib_{e}"]
            assert (entry.path, entry.source, entry.target) == (9, i, e)
            assert f"addinhib_{e}" in ei_model.populations[e].inputs

    @pytest.mark.parametrize("mode", ["l4", "all"])
    def test_inhibition_always_integrates(self, mode):
        model = build(eimode="c", taumode=mode)
        for name, population in model.populations.items():
            if name.endswith("I"):
                assert isinstance(population.tstep, EulerStep), name

    def test_signs(self, ei_model):
        """Only the image path and the readout stay signed; I -> E is <= 0."""
        n_inhibitory = 0
        for name, module in ei_model.named_modules():
            if not isinstance(module, (nn.Conv2d, nn.Linear)):
                continue
            constrained = parametrize.is_parametrized(module, "weight")
            if name in ("V1_L4.conv", "classifier.2"):
                assert not constrained, name
                assert (module.weight < 0).any(), name
            elif name.startswith("addinhib_"):
                assert constrained, name
                assert (module.weight <= 0).all(), name
                n_inhibitory += 1
            else:
                assert constrained, name
                assert (module.weight >= 0).all(), name
        assert n_inhibitory == 12

    def test_feedback_enters_e_and_i(self, ei_model):
        into = {}
        for name, entry in ei_model.paths.items():
            if entry.path in (4, 5, 6):
                into.setdefault((entry.path, entry.source), []).append(entry.target)
        for (path, _), targets in into.items():
            e = min(targets, key=len)
            assert sorted(targets) == [e, f"{e}I"], path
            if path == 5:  # fbint=mul: a gain on E, a drive into I
                assert ei_model.populations[e].gain == f"addfeedback_{e}"
                assert f"addfeedback_{e}I" in ei_model.populations[f"{e}I"].inputs

    def test_paths_1_to_3_and_e_to_i_are_rms_matched(self, ei_model):
        for name, population in ei_model.populations.items():
            if population.source is None:
                continue
            conv = population.module.conv
            fan_in = conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1]
            original = conv.parametrizations.weight.original
            assert original.std().item() == pytest.approx(
                dale_scale(fan_in), rel=0.25
            ), name
            assert torch.all(conv.bias == 0), name

    def test_loop_gain_at_init(self, ei_model):
        for name, entry in ei_model.paths.items():
            if entry.path != 9:
                continue
            g_ei = mean_gain(getattr(ei_model, entry.source).conv)
            g_ie = mean_gain(getattr(ei_model, name).conv)
            assert g_ei * g_ie == pytest.approx(-ei_model.EI_LOOP_GAIN, rel=1e-4)
            assert torch.all(getattr(ei_model, name).conv.bias == 0)

    def test_recurrences_and_feedback_keep_their_scale(self, ei_model):
        for name, population in ei_model.populations.items():
            recurrence = population.module.recurrence
            if recurrence is None:
                continue
            for conv in recurrence.modules():
                if isinstance(conv, nn.Conv2d):
                    weight = conv.weight
                    assert weight.max() <= population.module.max_weight_init, name
                    assert weight.max() > 0, name
        for name, entry in ei_model.paths.items():
            if entry.path in (4, 5, 6):
                original = getattr(ei_model, name).conv.parametrizations.weight
                assert original.original.std().item() <= 0.0011, name

    def test_dale_scale_gives_a_kaiming_path_its_rms_drive(self):
        generator = torch.Generator().manual_seed(0)
        n, samples = 27, 20000
        x = torch.randn(samples, n, generator=generator).abs()
        w = dale_scale(n) * torch.randn(samples, n, generator=generator).abs()
        rms = (w * x).sum(1).pow(2).mean().sqrt().item()
        assert rms == pytest.approx(math.sqrt(2.0), rel=0.03)

    def test_inhibition_acts_one_step_late(self, image):
        model = build(eimode="c")
        with_inhibition = run_steps(model, image, 3)
        with torch.no_grad():
            for name, entry in model.paths.items():
                if entry.path == 9:
                    getattr(model, name).conv.parametrizations.weight.original.zero_()
        without = run_steps(model, image, 3)

        assert same_responses(with_inhibition[:1], without[:1])
        assert not torch.allclose(with_inhibition[1]["V1_L4"], without[1]["V1_L4"])

    def test_feedforward_only_skips_inhibition(self, image):
        model = build(eimode="c", ffonly="true")
        before = run_steps(model, image, 3)
        with torch.no_grad():
            for name, entry in model.paths.items():
                if entry.path == 9:
                    getattr(model, name).conv.parametrizations.weight.original.zero_()

        assert same_responses(before, run_steps(model, image, 3))

    def test_gradients_reach_the_originals(self):
        model = build(eimode="c", n_timesteps=12)
        x = torch.rand(
            2, 12, 3, SMALL, SMALL, generator=torch.Generator().manual_seed(5)
        )
        model(x).pow(2).sum().backward()
        names = [n for n, _ in model.named_parameters() if n.endswith(".original")]
        assert any(n.startswith("addinhib_") for n in names)
        for name, p in model.named_parameters():
            if not name.endswith(".original"):
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            if name.startswith(("addinhib_V1", "V1_L4I", "V1_L23I", "V1_L23.")):
                assert p.grad.abs().sum() > 0, name

    def test_state_dict_round_trip(self, ei_model, image):
        other = CIRCE(
            input_dims=(STEPS, 3, SMALL, SMALL),
            n_classes=N_CLASSES,
            tfb=TFB,
            eimode="c",
        )
        other.load_state_dict(ei_model.state_dict())

        assert same_responses(run_steps(other, image), run_steps(ei_model, image))

    def test_recurrence_with_its_own_weight_is_rejected(self):
        with pytest.raises(NotImplementedError):
            build(eimode="c", rcgran="self")

    def test_warns_on_supralin_without_integration(self, caplog):
        with caplog.at_level(logging.WARNING, logger="dynvision.models.circe"):
            build(eimode="c", supralin="2")
        assert "taumode=all" in caplog.text
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="dynvision.models.circe"):
            build(eimode="c", supralin="2", taumode="all")
        assert "taumode=all" not in caplog.text
