"""
CIRCE: a laminar recurrent convolutional model of the macaque ventral stream.

CIRCE resolves the area hierarchy V1 -> V2 -> V4 -> IT and, within each area,
three laminar populations: L2/3 (L1/2/3), L4 and L5/6. Every population is a
`RecurrentConnectedConv2d` (RCC) with its own history buffer and its own
recurrence. Populations are connected by seven paths:

| # | Source -> target | Module |
|---|---|---|
| 1 | L2/3 of area n-1 (V1: image) -> L4 | the L4 RCC's convolution |
| 2 | L4 -> L2/3 | the L2/3 RCC's convolution, then max pool 2 |
| 3 | L2/3 -> L5/6 | the L5/6 RCC's convolution (1x1) |
| 4 | L5/6 -> L4 | `addfeedback_{area}_L4` (additive) |
| 5 | L5/6 of area n+1 -> L2/3 | `addfeedback_{area}_L23` (gain) |
| 6 | L5/6 of area n+1 -> L5/6 | `addfeedback_{area}_L56` (additive) |
| 7 | L2/3 of V1 -> L4 of V4; L2/3 of V2 -> L4 of IT | `addskip_{area}_L4` |

The wiring, sizes and reasons are in
`docs/development/planning/circe/architecture.md`; the channel counts come
from `circe_sizes.circe_channels`. The scanned variants (`06-variants.md`,
variant table) are constructor parameters with short aliases: `sktarget`,
`nlmode`, `fbint`, `supralin`, `taumode`, `rctype`, `rcsup`, `rcgran`,
`rcinf`, `lgninf`, `alpha`, `cbase`; `fboff` is a test-time switch.

The execution graph is not a chain: the FF output of an area leaves L2/3,
while the FB leaves L5/6. CIRCE therefore runs its own per-step loop over a
population table (`self.populations`) instead of `TemporalBase._forward`.
"""

import logging
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from dynvision.model_components import (
    EulerStep,
    Feedback,
    RecurrentConnectedConv2d,
    Skip,
    SupraLinearity,
)
from dynvision.models.circe_sizes import AREAS, PopulationSize, circe_channels
from dynvision.models.dyrcnn import DyRCNN
from dynvision.utils import alias_kwargs, calculate_conv_out_dim, str_to_bool

__all__ = ["CIRCE"]

logger = logging.getLogger(__name__)


@dataclass
class PopulationSpec:
    """One row of CIRCE's population table.

    Attributes:
        module: The population's RCC (paths 1-3 and its recurrence).
        source: Name of the population whose output feeds the RCC's
            convolution, or None for the image.
        inputs: Names of the additive path modules into the population.
        image_inputs: Names of modules that read the current image, without
            delay, and add to the population's input (`lgninf`).
        gain: Name of the gain path module (path 5), or None.
        tstep: The population's `EulerStep`, or None (tau = dt).
        record: Whether the population's response is recorded.
    """

    module: RecurrentConnectedConv2d
    source: Optional[str]
    inputs: List[str] = field(default_factory=list)
    image_inputs: List[str] = field(default_factory=list)
    gain: Optional[str] = None
    tstep: Optional[EulerStep] = None
    record: bool = True


@dataclass(frozen=True)
class PathSpec:
    """Shape of one of the paths 4-7 (architecture.md, path table)."""

    connection: type
    kernel_size: int
    stride: int
    integration: str
    upsample: bool


@dataclass(frozen=True)
class PathEntry:
    """A built path: its number in the path table, source and target."""

    path: int
    source: str
    target: str


class CIRCE(DyRCNN):
    """
    Laminar ventral-stream model: 4 areas x 3 populations (architecture.md).

    Per time step, the populations run in the order L4, L2/3, L5/6 per area,
    V1 to IT. Each population integrates its inputs in one order: the RCC
    output (paths 1-3 and the recurrence), plus every additive path, times the
    gain of path 5 where there is one, $x(1 + \\tanh h)$; then the Euler step
    (the populations of `taumode`), then one rectification (ReLU, followed by
    the supralinearity when `supralin` != 1). Paths that run against this
    order (path 4, the FB paths 5 and 6, every recurrence) read their
    source's history with a delay of at least one step.

    Args:
        alpha: Channel compression exponent (`circe_channels`).
        cbase: Channels of V1 L4 before rounding (`circe_channels`).
        max_weight_init: Bound of the uniform recurrence init, U(+-value).
            0.001, DyRCNN's default, behind the manuscript's results.
        recurrence_type: "bio" gives each layer its own type
            (`recurrence_supragranular`, `recurrence_granular`,
            `recurrence_infragranular`); any other DynVision recurrence type
            applies to all 12 populations.
        recurrence_supragranular: L2/3 recurrence type under "bio" (`rcsup`).
        recurrence_granular: L4 recurrence type under "bio" (`rcgran`).
        recurrence_infragranular: L5/6 recurrence type under "bio" (`rcinf`).
        skip_target: Layer the skips V1 -> V4 and V2 -> IT enter, "l4" or
            "l23" (`sktarget`; 02-skip-connections.md).
        nonlinearity_mode: "pop" rectifies each population once; "path" adds
            a ReLU to every path (slide 1/6); "relay" makes paths 4-6 signed
            relays, ReLU(W+ * r) - ReLU(W- * r) (`nlmode`;
            07-column-nonlinearities.md).
        feedback_integration: How path 5 enters L2/3: "mul" as the gain
            x(1 + tanh h), "add" as an additive drive (`fbint`).
        tau_mode: Populations with an Euler step: "l4", "all" or "l4l56";
            the others use tau = dt (`taumode`; 01-dynamics.md).
        lgn_infragranular: Also feed the image into V1 L5/6 through
            `addlgn_V1_L56` (`lgninf`; 05-missing-pathways.md (c)).
        feedback_off: Skip the FB paths 5 and 6 between areas in the forward
            pass, keeping the recurrences and path 4 (`fboff`). The modules
            stay, so a trained state dict loads unchanged. A test-time
            switch: `ffonly` also removes the recurrences and path 4.
        feedback: Build the FB paths 4-6. CIRCE's FB paths are part of the
            architecture, so the default is True.
        skip: Build the skip paths (7).
        **kwargs: Passed to `DyRCNN` (dt, tau, t_recurrence, t_feedback,
            supralinearity, ...).
    """

    # Recurrence per layer (architecture.md; 05-missing-pathways.md): the
    # defaults of rcsup, rcgran and rcinf.
    RECURRENCE_BIO = {"L23": "localdepthwise", "L4": "local", "L56": "localdepthwise"}
    # Kernel of each recurrence type; `local` and `self` ignore it.
    RECURRENCE_KERNEL_SIZE = {
        "localdepthwise": 5,
        "full": 3,
        "depthpointwise": 3,
        "pointdepthwise": 3,
    }
    # Populations with an Euler step, by `taumode` (`l4` is the slide's).
    TAU_MODES = {
        "l4": ("L4",),
        "all": ("L4", "L23", "L56"),
        "l4l56": ("L4", "L56"),
    }
    # `nlmode` values (07-column-nonlinearities.md).
    NONLINEARITY_MODES = ("pop", "path", "relay")
    # Paths that become signed relays in `nlmode=relay`: the backward paths.
    RELAY_PATHS = (4, 5, 6)
    # `fbint` values -> integration strategy of path 5.
    FEEDBACK_INTEGRATION = {"mul": "multiplicative", "add": "additive"}
    # Paths 4-7 (architecture.md, path table). Path 5's integration is set by
    # `fbint`; the entry here is the baseline.
    PATHS = {
        4: PathSpec(Feedback, 1, 1, "additive", upsample=True),
        5: PathSpec(Feedback, 3, 1, "multiplicative", upsample=True),
        6: PathSpec(Feedback, 5, 1, "additive", upsample=True),
        7: PathSpec(Skip, 3, 2, "additive", upsample=False),
    }
    # Skip sources and targets by `sktarget` (02-skip-connections.md).
    SKIP_TARGETS = {
        "l4": (("V1_L23", "V4_L4"), ("V2_L23", "IT_L4")),
        "l23": (("V1_L23", "V4_L23"), ("V2_L23", "IT_L23")),
    }
    # FB paths between areas, skipped by `fboff`.
    FEEDBACK_BETWEEN_AREAS = (5, 6)
    # Skip init as a fraction of path 1's weight scale, by target area
    # (02-skip-connections.md).
    SKIP_INIT_FRACTION = {"V4": 1 / 30, "IT": 1 / 10}
    # Population that feeds the classifier (path 8).
    READOUT = "IT_L23"

    @alias_kwargs(
        rctype="recurrence_type",
        winit="max_weight_init",
        rcsup="recurrence_supragranular",
        rcgran="recurrence_granular",
        rcinf="recurrence_infragranular",
        sktarget="skip_target",
        nlmode="nonlinearity_mode",
        fbint="feedback_integration",
        taumode="tau_mode",
        lgninf="lgn_infragranular",
        fboff="feedback_off",
    )
    def __init__(
        self,
        alpha: float = 0.6,
        cbase: int = 25,
        max_weight_init: float = 0.001,
        recurrence_type: str = "bio",
        recurrence_supragranular: str = RECURRENCE_BIO["L23"],
        recurrence_granular: str = RECURRENCE_BIO["L4"],
        recurrence_infragranular: str = RECURRENCE_BIO["L56"],
        skip_target: str = "l4",
        nonlinearity_mode: str = "pop",
        feedback_integration: str = "mul",
        tau_mode: str = "l4",
        lgn_infragranular: bool = False,
        feedback_off: bool = False,
        feedback: bool = True,
        skip: bool = True,
        **kwargs: Any,
    ) -> None:
        # Set before super().__init__, which builds the architecture.
        self.alpha = float(alpha)
        self.cbase = int(cbase)
        self.recurrence_supragranular = str(recurrence_supragranular)
        self.recurrence_granular = str(recurrence_granular)
        self.recurrence_infragranular = str(recurrence_infragranular)
        self.skip_target = self._choice("skip_target", skip_target, self.SKIP_TARGETS)
        self.nonlinearity_mode = self._choice(
            "nonlinearity_mode", nonlinearity_mode, self.NONLINEARITY_MODES
        )
        # The strategy names ("multiplicative", "additive") are accepted too.
        fbint = str(feedback_integration).lower()
        fbint = {v: k for k, v in self.FEEDBACK_INTEGRATION.items()}.get(fbint, fbint)
        self.feedback_integration = self._choice(
            "feedback_integration", fbint, self.FEEDBACK_INTEGRATION
        )
        self.tau_mode = self._choice("tau_mode", tau_mode, self.TAU_MODES)
        self.lgn_infragranular = self._bool("lgn_infragranular", lgn_infragranular)
        self.feedback_off = self._bool("feedback_off", feedback_off)
        super().__init__(
            max_weight_init=max_weight_init,
            recurrence_type=recurrence_type,
            feedback=feedback,
            skip=skip,
            **kwargs,
        )

    @staticmethod
    def _choice(name: str, value: Any, allowed) -> str:
        """Lower-case `value` and check it against the allowed values."""
        value = str(value).lower()
        if value not in allowed:
            raise ValueError(
                f"{name} must be one of {sorted(allowed)}, got {value!r}."
            )
        return value

    @staticmethod
    def _bool(name: str, value: Any) -> bool:
        """Parse a flag that may arrive as a string from the workflow."""
        parsed = str_to_bool(value if isinstance(value, bool) else str(value))
        if parsed is None:
            raise ValueError(f"{name} must be a boolean, got {value!r}.")
        return parsed

    # The tables hold modules, so they are private attributes behind read-only
    # properties: BaseModel saves every public dict attribute as a
    # hyperparameter, which deep-copies it.
    @property
    def populations(self) -> "OrderedDict[str, PopulationSpec]":
        """Population table, in the per-step order L4, L2/3, L5/6 per area."""
        return self._populations

    @property
    def paths(self) -> "OrderedDict[str, PathEntry]":
        """Paths 4-7 by module name."""
        return self._paths

    @property
    def sizes(self) -> Dict[str, PopulationSize]:
        """Channels and grid per population (`circe_channels`)."""
        return self._sizes

    # Architecture
    ##############
    def _define_architecture(self) -> None:
        """Build the 12 populations, then paths 4-7, then the readout."""
        if self.dim_y != self.dim_x:
            raise ValueError(
                f"CIRCE needs a square input, got {self.dim_y}x{self.dim_x}: "
                "circe_channels sizes every population by one grid number."
            )
        if self.use_retina or self.input_adaption_weight:
            raise ValueError(
                "CIRCE has no retina or input adaption stage; set "
                "use_retina=False and input_adaption_weight=0."
            )

        self._set_connection_delay_indices()
        self.nonlin = nn.ReLU(inplace=False)
        # supralin = 2: k x^2 after each population's ReLU, as in DyRCNN.
        self.supralin = None
        if self.supralinearity != 1:
            self.supralin = SupraLinearity(n=self.supralinearity, requires_grad=False)

        self.v1_grid = self._v1_grid(self.dim_y)
        self._sizes = circe_channels(self.alpha, self.cbase, self.v1_grid)

        # Populations first: a path registers its source as a submodule, and
        # parameter names (hence learning-rate groups) follow the first
        # registration.
        self._populations: "OrderedDict[str, PopulationSpec]" = OrderedDict()
        for i, area in enumerate(AREAS):
            below = AREAS[i - 1] if i > 0 else None
            for layer in ("L4", "L23", "L56"):
                self._make_population(area, layer, below)

        self._paths: "OrderedDict[str, PathEntry]" = OrderedDict()
        if self.feedback:
            for i, area in enumerate(AREAS):
                self._make_path(4, f"{area}_L56", f"{area}_L4")
                if i + 1 < len(AREAS):
                    above = AREAS[i + 1]
                    self._make_path(5, f"{above}_L56", f"{area}_L23")
                    self._make_path(6, f"{above}_L56", f"{area}_L56")
        if self.skip:
            for source, target in self.SKIP_TARGETS[self.skip_target]:
                self._make_path(7, source, target)
        if self.lgn_infragranular:
            self._make_lgn_path()

        self.layer_names = list(self.populations)
        self.readout = self.READOUT
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.sizes[self.readout].channels, self.n_classes),
        )

    @staticmethod
    def _v1_grid(dim: int) -> int:
        """V1 L4 grid: stem conv stride 2, then max pool 2 with ceil_mode."""
        return math.ceil(math.ceil(dim / 2) / 2)

    def _recurrence_type(self, layer: str) -> str:
        if self.recurrence_type == "bio":
            return {
                "L23": self.recurrence_supragranular,
                "L4": self.recurrence_granular,
                "L56": self.recurrence_infragranular,
            }[layer]
        return self.recurrence_type

    def _path_nonlinearity(self) -> Optional[nn.Module]:
        """The ReLU every path gets in `nlmode=path`, else None."""
        return nn.ReLU(inplace=False) if self.nonlinearity_mode == "path" else None

    def _make_population(self, area: str, layer: str, below: Optional[str]) -> None:
        """Build one population's RCC (its paths 1-3) and register it.

        `dim_y`/`dim_x` are chosen so that the RCC's
        `_calculate_feedforward_output_dims`, which ignores `mid_modules`,
        returns the population's own grid: twice the grid for V1 L4 (conv
        stride 2), the own grid for L2/3 (conv stride 1, pool in mid_modules),
        and the conv input grid for the others.

        In `nlmode=path` a ReLU joins `mid_modules`, after the conv and the
        pool, so it rectifies the path before the recurrence is added.
        """
        name = f"{area}_{layer}"
        size = self.sizes[name]
        mid_modules = None
        if layer == "L4" and below is None:
            # Path 1 into V1: 7x7 stride 2 from the image, then pool 2.
            source = None
            in_channels = self.n_channels
            kernel_size, stride = 7, 2
            dim = 2 * size.grid
            mid_modules = nn.MaxPool2d(2, ceil_mode=True)
        elif layer == "L4":
            # Path 1: 3x3 from L2/3 of the area below.
            source = f"{below}_L23"
            in_channels = self.sizes[source].channels
            kernel_size, stride = 3, 1
            dim = self.sizes[source].grid
        elif layer == "L23":
            # Path 2: 3x3 on the L4 grid, then pool 2.
            source = f"{area}_L4"
            in_channels = self.sizes[source].channels
            kernel_size, stride = 3, 1
            dim = size.grid
            mid_modules = nn.MaxPool2d(2, ceil_mode=True)
        else:
            # Path 3: 1x1 from L2/3.
            source = f"{area}_L23"
            in_channels = self.sizes[source].channels
            kernel_size, stride = 1, 1
            dim = self.sizes[source].grid

        relu = self._path_nonlinearity()
        if relu is not None:
            mid_modules = (
                relu if mid_modules is None else nn.Sequential(mid_modules, relu)
            )

        recurrence_type = self._recurrence_type(layer)
        module = RecurrentConnectedConv2d(
            in_channels=in_channels,
            out_channels=size.channels,
            kernel_size=kernel_size,
            stride=stride,
            mid_modules=mid_modules,
            dim_y=dim,
            dim_x=dim,
            bias=self.bias,
            dt=self.dt,
            tau=self.tau,
            recurrence_target="output",
            recurrence_type=recurrence_type,
            recurrence_kernel_size=self.RECURRENCE_KERNEL_SIZE.get(recurrence_type),
            t_recurrence=self.t_recurrence,
            t_feedforward=self.t_feedforward,
            history_length=self.history_length,
            max_weight_init=self.max_weight_init,
            feedforward_only=self.feedforward_only,
        )
        setattr(self, name, module)

        tstep = None
        if layer in self.TAU_MODES[self.tau_mode]:
            tau = nn.Parameter(torch.tensor(self.tau), requires_grad=self.train_tau)
            setattr(self, f"tau_{name}", tau)
            tstep = EulerStep(dt=self.dt, tau=tau)
            setattr(self, f"tstep_{name}", tstep)

        self._populations[name] = PopulationSpec(
            module=module, source=source, tstep=tstep
        )

    def _path_delay_index(self, path: int) -> int:
        """Buffer index each path reads: index k is k steps back from the newest
        stored state (`DyRCNN._set_connection_delay_indices`)."""
        if path == 4:
            # L5/6 runs after L4 in the step, so index 1 is the previous step.
            return 1
        if path in (5, 6):
            return self.delay_index_feedback
        return self.delay_index_skip

    def _make_path(
        self,
        path: int,
        source: str,
        target: str,
        parametrization: Optional[Callable[[nn.Module], nn.Module]] = None,
    ) -> str:
        """Build one of the paths 4-7, register it, and wire it into the table.

        Paths 4-6 are named `addfeedback_{target}`, the skip `addskip_{target}`.
        A gain path (multiplicative) becomes the target's `gain`, any other
        path joins its `inputs`. Path 5's integration follows `fbint`. In
        `nlmode=path` every path gets a ReLU after its conv and upsampling;
        in `nlmode=relay` paths 4-6 become signed relays.

        Returns:
            The module name.
        """
        spec = self.PATHS[path]
        prefix = "addskip" if spec.connection is Skip else "addfeedback"
        name = f"{prefix}_{target}"
        if hasattr(self, name):
            raise ValueError(f"{target} already receives a path named {name}.")

        integration = spec.integration
        if path == 5:
            integration = self.FEEDBACK_INTEGRATION[self.feedback_integration]

        grid = self.sizes[target].grid
        upsample_size, upsample_mode = None, "nearest"
        if spec.upsample:
            upsample_size = (grid, grid)
        else:
            # The skip's stride-2 conv halves the source grid. Where that is
            # not the target grid (sktarget=l23: 14 -> 7 in V4, 7 -> 4 in IT),
            # it is resampled bilinearly, which averages 2x2 blocks for an
            # exact half, so every source unit contributes.
            conv_grid = calculate_conv_out_dim(
                self.sizes[source].grid,
                spec.kernel_size,
                spec.kernel_size // 2,
                spec.stride,
            )
            if conv_grid != grid:
                upsample_size, upsample_mode = (grid, grid), "bilinear"
        module = spec.connection(
            source=getattr(self, source),
            delay_index=self._path_delay_index(path),
            in_channels=self.sizes[source].channels,
            out_channels=self.sizes[target].channels,
            kernel_size=spec.kernel_size,
            stride=spec.stride,
            scale_factor=1,
            bias=self.bias,
            integration_strategy=integration,
            parametrization=parametrization,
            upsample_mode=upsample_mode,
            upsample_size=upsample_size,
            force_conv=True,
            nonlinearity=self._path_nonlinearity(),
            relay=self.nonlinearity_mode == "relay" and path in self.RELAY_PATHS,
        )
        setattr(self, name, module)
        self._paths[name] = PathEntry(path=path, source=source, target=target)

        population = self.populations[target]
        if integration == "multiplicative":
            if population.gain is not None:
                raise ValueError(f"{target} already has the gain {population.gain}.")
            population.gain = name
        else:
            population.inputs.append(name)
        return name

    def _make_lgn_path(self) -> str:
        """Image input into V1 L5/6 (`lgninf`; 05-missing-pathways.md (c)).

        A 7x7 stride-2 conv, then max pool 4 with ceil_mode, gives
        ceil(H/8), the V1 L5/6 grid at every input size (28 at 224 px). Its
        output is added to V1 L5/6's input from the current image, with no
        delay. The name holds neither "feedback" nor "recurrence", so it gets
        the base learning rate; `_init_parameters` initializes it like path 1.
        """
        name, target = "addlgn_V1_L56", "V1_L56"
        layers = [
            nn.Conv2d(
                self.n_channels,
                self.sizes[target].channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=self.bias,
            ),
            nn.MaxPool2d(4, ceil_mode=True),
        ]
        relu = self._path_nonlinearity()
        if relu is not None:
            layers.append(relu)
        setattr(self, name, nn.Sequential(*layers))
        self.populations[target].image_inputs.append(name)
        return name

    # Initialization
    ################
    @staticmethod
    def _init_weight(conv: nn.Module, init_fn: Callable[[torch.Tensor], Any]) -> None:
        """Apply `init_fn` in place to the weight that `conv` trains.

        For a parametrized weight this is the stored original: an in-place
        init of `conv.weight` writes to a recomputed tensor and is lost
        without an error (D1).
        """
        if parametrize.is_parametrized(conv, "weight"):
            originals = conv.parametrizations.weight
            if not hasattr(originals, "original"):
                raise NotImplementedError(
                    "Parametrizations with several originals (e.g. weight norm) "
                    "are not supported by CIRCE._init_weight."
                )
            weight = originals.original
        else:
            weight = conv.weight
        with torch.no_grad():
            init_fn(weight)

    @staticmethod
    def _zero_bias(conv: nn.Module) -> None:
        if getattr(conv, "bias", None) is not None:
            with torch.no_grad():
                conv.bias.zero_()

    def _init_parameters(self) -> None:
        """Initialize what the children's own init leaves open.

        `TemporalBase._init_parameters` gives paths 1-3 the RCC init (kaiming
        normal, bias 0) and paths 4-6 the `ConnectionBase` init (truncated
        normal, std 0.001, bias 0). CIRCE then initializes every recurrence
        and the skips. Doing it in `_define_architecture` would be undone,
        because `TemporalBase` re-initializes every child afterwards.
        """
        super()._init_parameters()

        # Recurrences: U(+-max_weight_init), bias 0. LocalSeparableConnection
        # has no _init_parameters, and the RCC swallows the error, so without
        # this its convolutions keep PyTorch's default init.
        for population in self.populations.values():
            module = population.module
            recurrence = getattr(module, "recurrence", None)
            if recurrence is None:
                continue
            bound = module.max_weight_init
            for conv in recurrence.modules():
                if isinstance(conv, nn.Conv2d):
                    self._init_weight(
                        conv, lambda w, b=bound: nn.init.uniform_(w, -b, b)
                    )
                    self._zero_bias(conv)

        # Skips: normal(0, f * sqrt(2 / fan_in)), with fan_in of path 1 into
        # the area the skip enters, so they start at the fraction f of path
        # 1's weight scale.
        for name, entry in self.paths.items():
            if entry.path != 7:
                continue
            area = entry.target.split("_")[0]
            path1 = getattr(self, f"{area}_L4").conv
            fan_in = path1.in_channels * path1.kernel_size[0] * path1.kernel_size[1]
            std = self.SKIP_INIT_FRACTION[area] * math.sqrt(2.0 / fan_in)
            conv = getattr(self, name).conv
            self._init_weight(conv, lambda w, s=std: nn.init.normal_(w, 0.0, s))
            self._zero_bias(conv)

        # Image input into V1 L5/6: like path 1 (kaiming normal, bias 0).
        # nn.Sequential has no _init_parameters of its own.
        for population in self.populations.values():
            for name in population.image_inputs:
                for conv in getattr(self, name).modules():
                    if isinstance(conv, nn.Conv2d):
                        self._init_weight(
                            conv,
                            lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"),
                        )
                        self._zero_bias(conv)

        # Readout: truncated normal, std 0.004, bias 0, as in DyRCNN.
        readout = self.classifier[-1]
        nn.init.trunc_normal_(readout.weight, mean=0.0, std=0.004)
        nn.init.constant_(readout.bias, 0)

    def reset(self, input_shape: Optional[Tuple[int, ...]] = None) -> None:
        """Reset each population's history and each Euler step."""
        for population in getattr(self, "_populations", {}).values():
            population.module.reset()
            if population.tstep is not None:
                population.tstep.reset()

    # Forward
    #########
    def _skipped_paths(self, feedforward_only: bool) -> Tuple[int, ...]:
        """Path numbers left out of this forward pass.

        `feedforward_only` skips the FB paths 4-6 (and, in `_integrate`, the
        recurrences); `feedback_off` skips only the FB paths 5 and 6 between
        areas. The skip and the image input are part of the FF sweep and stay.
        """
        if feedforward_only:
            return (4, 5, 6)
        if self.feedback_off:
            return self.FEEDBACK_BETWEEN_AREAS
        return ()

    def _integrate(
        self,
        population: PopulationSpec,
        x: Optional[torch.Tensor],
        feedforward_only: bool,
        image: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """One population's step: RCC, additive paths, gain, Euler, ReLU.

        Args:
            population: The population's row of the table.
            x: Output of the population's FF source (or the image).
            feedforward_only: Skip the recurrence and the FB paths 4-6.
            image: The current image, for the image inputs (`lgninf`).
        """
        module = population.module
        if feedforward_only:
            x = module.forward_feedforward(x)
        else:
            x = module(x)

        skipped = self._skipped_paths(feedforward_only)
        for name in population.inputs:
            if self.paths[name].path in skipped:
                continue
            x = getattr(self, name)(x)

        for name in population.image_inputs:
            if image is None:
                continue
            drive = getattr(self, name)(image)
            x = drive if x is None else x + drive

        if population.gain is not None and x is not None:
            if self.paths[population.gain].path not in skipped:
                x = getattr(self, population.gain)(x)

        if population.tstep is not None and x is not None:
            h = module.get_newest_hidden_state()
            if h is not None and h.device != x.device:
                h = h.to(x.device)
            x = population.tstep(x, h)

        if x is not None:
            x = self.nonlin(x)
            if self.supralin is not None:
                x = self.supralin(x)
        return x

    def _forward(
        self,
        x: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        feedforward_only: bool = False,
        store_responses: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """One time step over the population table.

        Args:
            x: Image at this step, (batch, channels, height, width).
            t: Step index (unused; kept for the `TemporalBase` interface).
            feedforward_only: Skip recurrences and the FB paths 4-6.
            store_responses: Record each population's response by name.

        Returns:
            Classifier output and the responses of this step.
        """
        responses = {}
        batch_size = x.shape[0]

        # Output passed on to FF consumers, by population; None is the image.
        outputs: Dict[Optional[str], Optional[torch.Tensor]] = {None: x}
        for name, population in self.populations.items():
            h = self._integrate(
                population, outputs[population.source], feedforward_only, image=x
            )
            if store_responses and population.record:
                responses[name] = h
            outputs[name] = population.module.delay(
                h, delay_feedforward=self._delay_feedforward_override
            )

        x = outputs[self.readout]
        if x is None:
            x = torch.zeros(
                (batch_size, self.n_classes), device=self.device, requires_grad=True
            )
        else:
            x = getattr(self, self.classifier_name)(x)

        if store_responses:
            responses[self.classifier_name] = x

        return x, responses


if __name__ == "__main__":
    model = CIRCE(input_dims=(20, 3, 224, 224), n_classes=10)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")
    for name, population in model.populations.items():
        print(name, population.source, population.inputs, population.gain)
