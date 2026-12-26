"""Tests for the CIRCE model, baseline wiring (dynvision/models/circe.py).

The expected wiring is written out here from the path table of
docs/development/planning/circe/architecture.md, independently of the model's
own tables.
"""

import pytest
import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from dynvision.model_components.topographic_recurrence import (
    LocalLateralConnection,
    LocalSeparableConnection,
)
from dynvision.models import CIRCE
from dynvision.models.circe_sizes import circe_channels

N_CLASSES = 10
SMALL = 64  # px, for forward passes
BASELINE = dict(alpha=0.6, cbase=25)

ORDER = [
    f"{area}_{layer}"
    for area in ("V1", "V2", "V4", "IT")
    for layer in ("L4", "L23", "L56")
]

# Path table of architecture.md: population -> (FF source of its RCC conv,
# additive paths, gain path). Paths 1-3 are the RCC's own convolution.
EXPECTED_INPUTS = {
    "V1_L4": (None, {"addfeedback_V1_L4"}, None),
    "V1_L23": ("V1_L4", set(), "addfeedback_V1_L23"),
    "V1_L56": ("V1_L23", {"addfeedback_V1_L56"}, None),
    "V2_L4": ("V1_L23", {"addfeedback_V2_L4"}, None),
    "V2_L23": ("V2_L4", set(), "addfeedback_V2_L23"),
    "V2_L56": ("V2_L23", {"addfeedback_V2_L56"}, None),
    "V4_L4": ("V2_L23", {"addfeedback_V4_L4", "addskip_V4_L4"}, None),
    "V4_L23": ("V4_L4", set(), "addfeedback_V4_L23"),
    "V4_L56": ("V4_L23", {"addfeedback_V4_L56"}, None),
    "IT_L4": ("V4_L23", {"addfeedback_IT_L4", "addskip_IT_L4"}, None),
    "IT_L23": ("IT_L4", set(), None),
    "IT_L56": ("IT_L23", set(), None),
}

# Module name -> (path number, source, target).
EXPECTED_PATHS = {
    **{
        f"addfeedback_{a}_L4": (4, f"{a}_L56", f"{a}_L4")
        for a in ("V1", "V2", "V4", "IT")
    },
    "addfeedback_V1_L23": (5, "V2_L56", "V1_L23"),
    "addfeedback_V2_L23": (5, "V4_L56", "V2_L23"),
    "addfeedback_V4_L23": (5, "IT_L56", "V4_L23"),
    "addfeedback_V1_L56": (6, "V2_L56", "V1_L56"),
    "addfeedback_V2_L56": (6, "V4_L56", "V2_L56"),
    "addfeedback_V4_L56": (6, "IT_L56", "V4_L56"),
    "addskip_V4_L4": (7, "V1_L23", "V4_L4"),
    "addskip_IT_L4": (7, "V2_L23", "IT_L4"),
}

SKIP_FRACTION = {"addskip_V4_L4": 1 / 30, "addskip_IT_L4": 1 / 10}


def make_model(size: int = SMALL, n_timesteps: int = 20, **overrides) -> CIRCE:
    base = dict(
        input_dims=(n_timesteps, 3, size, size),
        n_classes=N_CLASSES,
        **BASELINE,
    )
    return CIRCE(**{**base, **overrides})


def run_steps(model: CIRCE, x: torch.Tensor, n_steps: int) -> list:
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


def zero_(module: nn.Module) -> None:
    """Zero a module's weights and biases.

    Pass a path's `conv`, not the path: a connection registers its source
    population as a submodule, so its `parameters()` include the source's.
    """
    with torch.no_grad():
        for p in module.parameters():
            p.zero_()


@pytest.fixture(scope="module")
def model_224() -> CIRCE:
    torch.manual_seed(0)
    return make_model(size=224, n_timesteps=1)


@pytest.fixture(scope="module")
def model_small() -> CIRCE:
    torch.manual_seed(0)
    return make_model()


class TestStructure:
    def test_defaults(self, model_small):
        assert model_small.recurrence_type == "bio"
        assert model_small.feedback and model_small.skip
        assert model_small.shuffle_presentation_pattern

    def test_shapes_and_response_keys(self, model_small):
        sizes = circe_channels(0.6, 25, 16)  # 64 px -> 32 -> 16
        x = torch.randn(2, 3, SMALL, SMALL)

        (responses,) = run_steps(model_small, x, 1)

        assert list(responses) == ORDER + ["classifier"]
        for name in ORDER:
            grid = sizes[name].grid
            assert responses[name].shape == (2, sizes[name].channels, grid, grid)
        assert responses["classifier"].shape == (2, N_CLASSES)

    def test_forward_over_time(self, model_small):
        out = model_small(torch.randn(2, 5, 3, SMALL, SMALL))

        assert out.shape == (2, 5, N_CLASSES)
        assert torch.isfinite(out).all()

    def test_parameter_count(self, model_224):
        n_params = sum(p.numel() for p in model_224.parameters())

        assert n_params == pytest.approx(5.8e6, rel=0.15)

    @pytest.mark.parametrize("size", [64, 224])
    def test_recurrence_sheet_matches_grid(self, size, model_small, model_224):
        model = model_224 if size == 224 else model_small
        sizes = circe_channels(0.6, 25, CIRCE._v1_grid(size))
        for name, population in model.populations.items():
            recurrence = population.module.recurrence
            if name.endswith("_L4"):
                assert isinstance(recurrence, LocalLateralConnection)
                sheet = recurrence
            else:
                assert isinstance(recurrence, LocalSeparableConnection)
                assert recurrence.patchy_conv.kernel_size == (5, 5)
                sheet = recurrence.local_conv
            assert (sheet.dim_y, sheet.dim_x) == (sizes[name].grid,) * 2, name

    def test_population_table(self, model_small):
        assert list(model_small.populations) == ORDER
        for name, population in model_small.populations.items():
            source, inputs, gain = EXPECTED_INPUTS[name]
            assert population.source == source, name
            assert set(population.inputs) == inputs, name
            assert population.gain == gain, name
            assert population.module is getattr(model_small, name)
            assert population.record
            assert (population.tstep is not None) == name.endswith("_L4"), name

    def test_path_table(self, model_small):
        built = {
            name: (entry.path, entry.source, entry.target)
            for name, entry in model_small.paths.items()
        }
        assert built == EXPECTED_PATHS

    def test_gain_is_multiplicative(self, model_small):
        conn = model_small.addfeedback_V1_L23
        x = torch.full((1, 2, 3, 3), 2.0)
        h = torch.full((1, 2, 3, 3), 0.5)
        assert torch.allclose(conn.integrate_signal(x, h), x * (1 + torch.tanh(h)))

    def test_history_holds_the_feedback_delay(self, model_small):
        for population in model_small.populations.values():
            assert population.module.n_hidden_states >= (
                model_small.delay_index_feedback
            )

    def test_learning_rate_groups(self, model_small):
        for name, _ in model_small.named_parameters():
            module = name.split(".")[0]
            if module.startswith("addfeedback_"):
                assert "feedback" in name and "recurrence" not in name
            elif ".recurrence." in name:
                assert "feedback" not in name
            else:
                assert "feedback" not in name and "recurrence" not in name, name

    def test_rejects_non_square_input(self):
        with pytest.raises(ValueError, match="square"):
            CIRCE(input_dims=(1, 3, 64, 48), n_classes=N_CLASSES)


class _Abs(nn.Module):
    def forward(self, w):
        return w.abs()


class TestInitialization:
    def test_init_weight_reaches_parametrized_original(self):
        conv = nn.Conv2d(2, 2, 3)
        parametrize.register_parametrization(conv, "weight", _Abs())

        CIRCE._init_weight(conv, lambda w: nn.init.constant_(w, -0.5))

        assert torch.all(conv.parametrizations.weight.original == -0.5)
        assert torch.all(conv.weight == 0.5)

    def test_init_weight_plain_conv(self):
        conv = nn.Conv2d(2, 2, 3)

        CIRCE._init_weight(conv, lambda w: nn.init.constant_(w, 0.25))

        assert torch.all(conv.weight == 0.25)

    def test_recurrence_bounds_and_zero_biases(self, model_224):
        bound = model_224.max_weight_init
        assert bound == 0.001  # DyRCNN's default
        for name, population in model_224.populations.items():
            convs = [
                m
                for m in population.module.recurrence.modules()
                if isinstance(m, nn.Conv2d)
            ]
            assert convs, name
            for conv in convs:
                assert conv.weight.abs().max() <= bound, name
                assert conv.weight.abs().max() > bound / 2, name
                assert conv.bias is not None and torch.all(conv.bias == 0), name

    def test_feedback_paths_keep_connection_init(self, model_224):
        for name, entry in model_224.paths.items():
            if entry.path == 7:
                continue
            conv = getattr(model_224, name).conv
            assert torch.all(conv.bias == 0), name
            assert conv.weight.std().item() == pytest.approx(0.001, rel=0.2), name

    @pytest.mark.parametrize("skip", sorted(SKIP_FRACTION))
    def test_skip_std_relative_to_path1(self, model_224, skip):
        area = skip.split("_")[1]
        path1 = getattr(model_224, f"{area}_L4").conv
        conv = getattr(model_224, skip).conv

        ratio = conv.weight.std().item() / path1.weight.std().item()

        assert ratio == pytest.approx(SKIP_FRACTION[skip], rel=0.2)
        assert torch.all(conv.bias == 0)


class TestDynamics:
    def test_feedback_reaches_v1_from_t_feedback(self):
        torch.manual_seed(1)
        model = make_model()
        delay = model.delay_index_feedback
        assert delay == 15  # tfb 30 ms at dt 2 ms
        between_areas = [
            getattr(model, name)
            for name, entry in model.paths.items()
            if entry.path in (5, 6)
        ]
        x = torch.rand(2, 3, SMALL, SMALL)

        for conn in between_areas:
            zero_(conn.conv)
        without = run_steps(model, x, delay + 3)
        with torch.no_grad():
            for conn in between_areas:
                conn.conv.weight.fill_(0.05)
        with_fb = run_steps(model, x, delay + 3)

        for name in ("V1_L23", "V1_L56"):
            differs = [
                not torch.allclose(a[name], b[name]) for a, b in zip(without, with_fb)
            ]
            assert differs.index(True) == delay, name

    def test_feedforward_only_equals_zeroed_model(self):
        torch.manual_seed(2)
        full = make_model(n_timesteps=6)
        for name, entry in full.paths.items():
            if entry.path in (4, 5, 6):
                zero_(getattr(full, name).conv)
        for population in full.populations.values():
            zero_(population.module.recurrence)
        ffonly = make_model(n_timesteps=6, feedforward_only=True)
        assert all(p.module.recurrence is None for p in ffonly.populations.values())
        ffonly.load_state_dict(full.state_dict(), strict=False)
        x = torch.rand(2, 6, 3, SMALL, SMALL)

        with torch.no_grad():
            expected = full(x)
            out = ffonly(x)

        assert expected.abs().sum() > 0
        assert torch.allclose(out, expected, atol=1e-6)
