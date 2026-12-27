"""Gradient probe of CIRCE's paths (F2, Track F; hypothesis H2).

The script builds the baseline CIRCE (``config_circe.yaml``) and measures the
gradient of the training loss on every weight, for each path of
``architecture.md`` (1-7), each recurrence and the readout. The loss is the
one the workflow trains with: cross-entropy over the steps after the loss
reaction window, plus the activity loss, both taken from the model's own
criteria. The optimizer, its weight decay and the learning-rate groups come
from ``config_defaults.yaml``.

Under Adam with coupled weight decay the size of a gradient alone says little
(``feedback-learning.md`` §Mechanisms (c)). A weight stalls if the
batch-mean task gradient stays below the decay term ``wd * |w|`` (the L2 term
is added to the gradient before Adam's scaling), if the gradient is below
Adam's ``eps``, or if its sign changes from batch to batch. So each stage
reports, per pool of weights (a path, a recurrence type, FF = paths 1-2,
FB = paths 4-6), over the weights of the pool. Path 3 is feedforward in
wiring, but L5/6 has no feedforward output, so its gradient arrives through
the FB loops only (the loss window shows it); it is therefore not part of the
FF reference:

| Quantity | Definition |
|---|---|
| ``g_rms`` | root mean square of the gradient over weights and batches |
| ``mean_abs`` | per weight, ``abs(mean over batches of g)`` |
| ``sd`` | per weight, SD over batches of ``g`` (ddof 1) |
| ``snr`` | per weight, ``mean_abs / sd``: sign consistency across batches |
| ``ratio_decay`` | per weight, ``mean_abs / (wd * abs(w))`` |
| ``ratio_eps`` | per weight, ``mean_abs / eps`` |
| ``sd_over_decay`` | per weight, ``sd / (wd * abs(w))`` |
| ``frac_above_decay`` | share of weights with ``mean_abs > wd * abs(w)`` |
| ``frac_sig`` | share of weights whose batch mean differs from 0 (two-sided t test, 5%) |
| ``frac_sig_above_decay`` | share that is both significant and above decay |
| ``frac_rms_below_eps`` | share of weights whose RMS over batches is below ``eps`` |

Per-weight quantities are summarized by their 10th, 50th and 90th
percentile over the weights of the pool. A pool's FB-to-FF ratio is its
``g_rms`` divided by that of the FF pool.

A **stage** is one measurement:

| Stage | Input | Weights |
|---|---|---|
| ``init_noise`` | Gaussian noise, random labels (the SPECS measurement) | at initialization |
| ``init_data`` | ImageNette images (``--data``) | at initialization |
| ``trained_data`` | the same images | after ``--train-steps`` Adam steps |

Random labels make the expected task gradient small by construction, so the
``init_noise`` batch-mean is mostly sampling noise (its ``snr`` is near the
null value printed in the header). The ``data`` stages carry the label
structure. A **batch** is ``--batch-size * --accumulate`` images (default
16 * 12 = 192, the config's ``batch_size``); gradients of the micro-batches
are averaged. A micro-batch of 16 at 224 px needs about 8 GB; 32 needs 11 GB
or more (measured, 2026-12-26).

At the first micro-batch of each stage the script also reports the
gradient of each loss term separately, and the **loss window**: the gradient
of each step's cross-entropy with respect to each pool's weights. It shows
which steps carry the loss for each path. The first step with a nonzero
gradient is set by causality (a path's source must have reached the loss);
the steps above 10% of the pool's peak show how much of the window carries
signal.

Decision rule for H2 as reworded (``progress.md``, set before the first
run): H2 holds for a FB path at a stage if the median ``ratio_decay`` is
below 1, or its median ``snr`` is below half that of the FF pool. The first
condition is conservative: with n batches the sample mean of a pure-noise
weight is inflated (median ``snr`` null in the header), so it favors
refuting H2.

Usage::

    python gradient_probe.py --smoke
    python gradient_probe.py --out /tmp/circe-F2/run224          # init_noise, 5 configs
    python gradient_probe.py --out /tmp/circe-F2/run224d --configs tfb30_mul \\
        --data data/raw/imagenette2-160 --stages init_data trained_data
    python gradient_probe.py --out /tmp/circe-F2/run224s --fb-scale 37    # FB weights x 37
    python gradient_probe.py --report /tmp/circe-F2/run224 /tmp/circe-F2/run224d \\
        [--compact] [--csv tensors.csv]

Result files of the same configuration in several folders merge in
``--report``. The report ends with a summary of the median ratio to decay and
SNR per pool, and, where both data stages exist, the change of each pool's
median weight size over the training steps. Each stage is written to its JSON file as soon as it is done.
"""

import argparse
import copy
import gc
import itertools
import json
import logging
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml

# The worktree's dynvision, not an installed copy of another branch
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))

logger = logging.getLogger("gradient_probe")

CONFIG_DIR = REPO / "dynvision" / "configs"
N_CLASSES = 10
NULL_LABEL = -1  # `non_label_index`
# FF is the chain that carries the readout. Path 3 (L2/3 -> L5/6) is FF in
# wiring, but L5/6 has no FF output: its gradient arrives through the FB loops
# only (the loss window shows it), so it is listed apart.
FF_PATHS = (1, 2)
FB_PATHS = (4, 5, 6)
PATH_POOLS = tuple(f"path{i}" for i in range(1, 8))
RECURRENCE_POOLS = ("rec_L23", "rec_L4", "rec_L56")
POOLS = PATH_POOLS + RECURRENCE_POOLS + ("readout", "FF", "FB")
STAGES = ("init_noise", "init_data", "trained_data")
# The loss window is reported for these pools, in this order.
WINDOW_POOLS = ("path2", "path3", "path4", "path5", "path6", "path7", "FF", "FB")

#: Configurations of the SPECS item: tfb x fbint, and taumode=all at tfb=30.
#: Keys are CIRCE's short names (config_circe.yaml).
CONFIGS: Dict[str, Dict[str, Any]] = {
    "tfb30_mul": dict(tfb=30, fbint="mul"),
    "tfb30_add": dict(tfb=30, fbint="add"),
    "tfb4_mul": dict(tfb=4, fbint="mul"),
    "tfb4_add": dict(tfb=4, fbint="add"),
    "tfb30_mul_all": dict(tfb=30, fbint="mul", taumode="all"),
}


# Configuration
###############
def load_configs() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (config_defaults.yaml, the `circe` entry of config_circe.yaml)."""
    with open(CONFIG_DIR / "config_defaults.yaml") as f:
        defaults = yaml.safe_load(f)
    with open(CONFIG_DIR / "config_circe.yaml") as f:
        circe = yaml.safe_load(f)["circe"]
    return defaults, circe


def scaled_learning_rate(base: float, batch_size: int) -> float:
    """Learning rate for a batch size, by the rule of ``TrainingParams``.

    Linear up to an effective batch of 128, square root above, relative to 64
    (``dynvision/params/training_params.py``, ``effective_learning_rate``).
    """
    reference = 64
    factor = batch_size / reference
    if batch_size > 128:
        factor = math.sqrt(batch_size / reference)
    return base * factor


def build_model(
    overrides: Dict[str, Any],
    size: int,
    seed: int,
    learning_rate: float,
    fb_scale: float = 1.0,
):
    """Build the baseline CIRCE with `overrides`, set up for training.

    Args:
        overrides: Short-name model arguments that replace the baseline's.
        size: Input side in px.
        seed: Seed of the weight initialization.
        learning_rate: Base learning rate of the optimizer.
        fb_scale: Factor on the initial weights of the FB paths 4-6 (1: as
            initialized).
    """
    from dynvision.models import CIRCE
    from dynvision.utils.timing import to_timesteps

    defaults, circe = load_configs()
    args = {**circe["model_args"], **overrides}
    n_steps = to_timesteps(args.pop("tsim"), args["dt"], "tsim")

    torch.manual_seed(seed)
    model = CIRCE(
        input_dims=(n_steps, 3, size, size),
        n_classes=N_CLASSES,
        optimizer=defaults["optimizer"],
        optimizer_kwargs=copy.deepcopy(defaults["optimizer_kwargs"]),
        lr_parameter_groups=copy.deepcopy(defaults["lr_parameter_groups"]),
        learning_rate=learning_rate,
        **args,
    )
    model.setup("fit")  # builds the criteria and hooks, as Lightning does
    if fb_scale != 1.0:
        with torch.no_grad():
            for _, p, pool in probe_weights(model):
                if pool in [f"path{i}" for i in FB_PATHS]:
                    p.mul_(fb_scale)
    # compute_loss logs through the Trainer, which does not exist here.
    model.log_dict = lambda *a, **k: None
    model.train()
    return model


# Inputs
########
class NoiseSource:
    """Gaussian noise images with random labels, from a seeded generator."""

    def __init__(self, size: int, batch_size: int, seed: int) -> None:
        self.size, self.batch_size = size, batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def draw(self) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(
            self.batch_size, 3, self.size, self.size, generator=self.generator
        )
        y = torch.randint(0, N_CLASSES, (self.batch_size,), generator=self.generator)
        return x, y


class DataSource:
    """Batches of ImageNette images, cycling through a fixed index list."""

    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(
        self,
        dataset: Any,
        indices: Sequence[int],
        batch_size: int,
        workers: int = 2,
    ) -> None:
        subset = torch.utils.data.Subset(dataset, list(indices))
        loader = torch.utils.data.DataLoader(
            subset, batch_size=batch_size, shuffle=False, drop_last=True,
            num_workers=workers,
        )
        self.batch_size = batch_size
        self.batches: Iterator = itertools.cycle(loader)

    def draw(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return next(self.batches)

    @classmethod
    def load(cls, root: Path, size: int):
        """The training split of an ImageNette folder, resized to `size`."""
        from torchvision import datasets, transforms

        transform = transforms.Compose(
            [
                transforms.Resize(size),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                transforms.Normalize(cls.MEAN, cls.STD),
            ]
        )
        return datasets.ImageFolder(str(root / "train"), transform=transform)


# Loss
######
def loss_terms(model, outputs: torch.Tensor, labels: torch.Tensor) -> Dict[str, Any]:
    """Weighted terms of `model.compute_loss`, by criterion name.

    `compute_loss` returns only their sum. Hook-based terms (the activity
    loss) clear their accumulator when evaluated, so call this once per
    forward pass.
    """
    n_classes = outputs.shape[-1]
    flat, target = outputs.reshape(-1, n_classes), labels.reshape(-1)
    return {
        type(fn).__name__: weight * fn(flat, target) for fn, weight in model.criterion
    }


def process(model, x: torch.Tensor, y: torch.Tensor):
    """Expand a static batch over time and mask the loss reaction window."""
    return model._process_batch((x, y), 0)[:2]


def check_loss_terms(model, size: int) -> bool:
    """The terms of `loss_terms` sum to `model.compute_loss` (two passes)."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, size, size, generator=g)
    y = torch.randint(0, N_CLASSES, (2,), generator=g)
    x, y = process(model, x, y)
    with torch.no_grad():
        reference = model.compute_loss(model.forward(x), y)
        terms = sum(loss_terms(model, model.forward(x), y).values())
    return bool(torch.allclose(reference, terms, rtol=1e-5))


# Pools
#######
def pool_of(model, name: str) -> Optional[str]:
    """Pool of a parameter, by its name; None if it belongs to no pool."""
    module, _, rest = name.partition(".")
    if module in model.paths:
        return f"path{model.paths[module].path}"
    if module in model.populations:
        layer = module.split("_")[1]
        if rest.startswith("recurrence"):
            return f"rec_{layer}"
        if rest.startswith("conv"):
            return {"L4": "path1", "L23": "path2", "L56": "path3"}[layer]
    if module == "classifier":
        return "readout"
    return None


def probe_weights(model) -> List[Tuple[str, torch.nn.Parameter, str]]:
    """(name, parameter, pool) of every trainable weight tensor in a pool."""
    found = []
    for name, p in model.named_parameters():
        pool = pool_of(model, name)
        if p.requires_grad and name.endswith("weight") and pool is not None:
            found.append((name, p, pool))
    return found


def pool_members(pool: str) -> List[str]:
    """The base pools that make up a pool (FF and FB are unions)."""
    if pool == "FF":
        return [f"path{i}" for i in FF_PATHS]
    if pool == "FB":
        return [f"path{i}" for i in FB_PATHS]
    return [pool]


# Statistics
############
def t_critical(n_batches: int, level: float = 0.975) -> float:
    from scipy import stats

    return float(stats.t.ppf(level, n_batches - 1))


def noise_null(n_batches: int, n_draws: int = 200_000, seed: int = 0) -> Dict[str, float]:
    """Median ``mean_abs / sd`` and significant share of pure-noise weights."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n_batches, n_draws, generator=g, dtype=torch.float64)
    mean, sd = z.mean(0), z.std(0)
    snr = mean.abs() / sd
    crit = t_critical(n_batches)
    sig = (mean.abs() > crit * sd / math.sqrt(n_batches)).double().mean()
    return {"snr_median": float(snr.median()), "frac_sig": float(sig)}


def _q(x: torch.Tensor) -> List[float]:
    """10th, 50th and 90th percentile."""
    return [float(v) for v in torch.quantile(x, torch.tensor([0.1, 0.5, 0.9], dtype=x.dtype))]


def weight_stats(
    G: torch.Tensor, w: torch.Tensor, weight_decay: float, eps: float
) -> Dict[str, Any]:
    """Statistics of one pool's gradients (see the module docstring).

    Args:
        G: Gradients, shape (n_batches, n_weights).
        w: The weights, shape (n_weights,).
        weight_decay: Coupled L2 coefficient of the optimizer.
        eps: Adam's epsilon.
    """
    G, w = G.double(), w.double()
    n_batches, n = G.shape
    mean = G.mean(0)
    sd = G.std(0, correction=1)
    rms = G.pow(2).mean(0).sqrt()
    mean_abs = mean.abs()
    decay = weight_decay * w.abs()
    tiny = 1e-300
    snr = torch.where(sd > 0, mean_abs / sd.clamp_min(tiny), torch.zeros_like(sd))
    significant = mean_abs > t_critical(n_batches) * sd / math.sqrt(n_batches)
    above = mean_abs > decay
    return {
        "n": n,
        "n_batches": n_batches,
        "w_abs_median": float(w.abs().median()),
        "decay_median": float(decay.median()),
        "g_rms": float(G.pow(2).mean().sqrt()),
        "mean_abs": _q(mean_abs),
        "sd": _q(sd),
        "snr": _q(snr),
        "ratio_decay": _q(mean_abs / decay.clamp_min(tiny)),
        "sd_over_decay": _q(sd / decay.clamp_min(tiny)),
        "ratio_eps": _q(mean_abs / eps),
        "frac_above_decay": float(above.double().mean()),
        "frac_sig": float(significant.double().mean()),
        "frac_sig_above_decay": float((significant & above).double().mean()),
        "frac_rms_below_eps": float((rms < eps).double().mean()),
        "frac_zero": float((rms == 0).double().mean()),
    }


def summarize_stage(
    names: List[str],
    pools: List[str],
    grads: Dict[str, torch.Tensor],
    weights: Dict[str, torch.Tensor],
    weight_decay: float,
    eps: float,
) -> Dict[str, Any]:
    """Statistics per tensor and per pool (including the unions FF and FB)."""
    tensors = {
        n: {"pool": p, **weight_stats(grads[n], weights[n], weight_decay, eps)}
        for n, p in zip(names, pools)
    }
    pooled = {}
    for pool in POOLS:
        members = set(pool_members(pool))
        chosen = [n for n, p in zip(names, pools) if p in members]
        if not chosen:
            continue
        G = torch.cat([grads[n] for n in chosen], dim=1)
        w = torch.cat([weights[n] for n in chosen])
        pooled[pool] = weight_stats(G, w, weight_decay, eps)
    return {"tensors": tensors, "pools": pooled}


# Measurements
##############
def pool_rms(
    grads: Sequence[Optional[torch.Tensor]],
    params: Sequence[torch.nn.Parameter],
    pools: List[str],
) -> Dict[str, float]:
    """RMS of per-parameter gradients over each pool's weights.

    A gradient of None (parameter not reached by the graph) counts as zero.
    """
    sumsq: Dict[str, float] = {}
    count: Dict[str, int] = {}
    for g, p, pool in zip(grads, params, pools):
        sq = 0.0 if g is None else float(g.double().pow(2).sum())
        for key in POOLS:
            if pool in pool_members(key):
                sumsq[key] = sumsq.get(key, 0.0) + sq
                count[key] = count.get(key, 0) + p.numel()
    return {k: math.sqrt(sumsq[k] / count[k]) for k in sumsq}


def loss_window(
    model, x: torch.Tensor, y: torch.Tensor, params, pools: List[str]
) -> Dict[str, Any]:
    """Gradient RMS of each step's cross-entropy, per pool.

    The step terms sum to the CE of the training loss (mean over the labeled
    steps). A step masked by the loss reaction window has no term.
    """
    model.zero_grad(set_to_none=True)
    outputs = model.forward(x)
    valid = y >= 0
    n_valid = valid.sum()
    per_step: List[Optional[Dict[str, float]]] = []
    for t in range(y.shape[1]):
        if not bool(valid[:, t].any()):
            per_step.append(None)
            continue
        term = F.cross_entropy(
            outputs[:, t], y[:, t], ignore_index=NULL_LABEL, reduction="sum"
        ) / n_valid
        grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        per_step.append(pool_rms(grads, params, pools))
    del outputs
    model.zero_grad(set_to_none=True)
    return {
        "loss_steps": [t for t, s in enumerate(per_step) if s is not None],
        "rms": {
            pool: [None if s is None else s.get(pool, 0.0) for s in per_step]
            for pool in WINDOW_POOLS
        },
    }


def measure(
    model,
    source,
    n_batches: int,
    accumulate: int,
    weight_decay: float,
    eps: float,
    window_samples: int,
) -> Dict[str, Any]:
    """Gradients of the training loss over `n_batches` batches.

    Each batch averages the gradients of `accumulate` micro-batches. On the
    first micro-batch it also measures the gradient of each loss term and the
    loss window.
    """
    entries = probe_weights(model)
    names = [n for n, _, _ in entries]
    params = [p for _, p, _ in entries]
    pools = [pool for _, _, pool in entries]
    weights = {n: p.detach().flatten().clone() for n, p in zip(names, params)}
    grads = {n: [] for n in names}
    batch_losses: List[Dict[str, float]] = []
    extra: Dict[str, Any] = {}

    for b in range(n_batches):
        model.zero_grad(set_to_none=True)
        totals: Dict[str, float] = {}
        for k in range(accumulate):
            x, y = process(model, *source.draw())
            if b == 0 and k == 0:
                extra["window"] = loss_window(
                    model, x[:window_samples], y[:window_samples], params, pools
                )
            outputs = model.forward(x)
            terms = loss_terms(model, outputs, y)
            if b == 0 and k == 0:
                split = {}
                for term_name, term in terms.items():
                    g = torch.autograd.grad(
                        term, params, retain_graph=True, allow_unused=True
                    )
                    split[term_name] = pool_rms(g, params, pools)
                extra["split"] = split
            (sum(terms.values()) / accumulate).backward()
            for term_name, term in terms.items():
                totals[term_name] = totals.get(term_name, 0.0) + float(term.detach()) / accumulate
            del outputs, terms
        batch_losses.append(totals)
        for n, p in zip(names, params):
            g = p.grad
            grads[n].append(
                torch.zeros(p.numel()) if g is None else g.detach().flatten().clone()
            )
    model.zero_grad(set_to_none=True)

    stacked = {n: torch.stack(g) for n, g in grads.items()}
    out = summarize_stage(names, pools, stacked, weights, weight_decay, eps)
    out["loss"] = {
        term: [bl[term] for bl in batch_losses] for term in batch_losses[0]
    }
    out.update(extra)
    return out


def train(
    model, source, steps: int, accumulate: int = 1, log_every: int = 20
) -> Dict[str, Any]:
    """Adam steps with the model's own optimizer and parameter groups.

    Each step averages the gradients of `accumulate` micro-batches.
    """
    optimizer = model._create_optimizer(model._get_base_learning_rate())
    model.train()
    curve = []
    start = time.time()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        totals: Dict[str, float] = {}
        for _ in range(accumulate):
            x, y = process(model, *source.draw())
            terms = loss_terms(model, model.forward(x), y)
            (sum(terms.values()) / accumulate).backward()
            for name, term in terms.items():
                totals[name] = totals.get(name, 0.0) + float(term.detach()) / accumulate
        optimizer.step()
        curve.append(totals)
        if (step + 1) % log_every == 0:
            logger.info(
                "step %d/%d loss %.4f (%.1f s/step)",
                step + 1, steps, sum(totals.values()),
                (time.time() - start) / (step + 1),
            )
    optimizer.zero_grad(set_to_none=True)
    return {
        "steps": steps,
        "batch": accumulate * source.batch_size,
        "lr_groups": {g["name"]: g["lr"] for g in optimizer.param_groups},
        "loss_curve": curve,
    }


def optimizer_groups(model, learning_rate: float) -> Dict[str, List[Dict[str, Any]]]:
    """Optimizer group, learning rate and weight decay of each pool's weights."""
    optimizer = model._create_optimizer(learning_rate)
    by_param = {
        id(p): g for g in optimizer.param_groups for p in g["params"]
    }
    found: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for _, p, pool in probe_weights(model):
        g = by_param[id(p)]
        found.setdefault(pool, {})[g["name"]] = {
            "group": g["name"], "lr": g["lr"], "weight_decay": g["weight_decay"],
            "eps": g["eps"],
        }
    return {pool: list(v.values()) for pool, v in found.items()}


def run_config(
    name: str, args: argparse.Namespace, save: Optional[Any] = None
) -> Dict[str, Any]:
    """The stages of one configuration; `save(result)` runs after each stage."""
    defaults, _ = load_configs()
    base_lr = defaults["learning_rate"]
    weight_decay = float(defaults["optimizer_kwargs"]["weight_decay"])
    eps = float(defaults["optimizer_kwargs"].get("eps", 1e-8))
    batch = args.batch_size * args.accumulate
    train_accumulate = max(1, args.train_batch // args.batch_size)
    train_lr = scaled_learning_rate(base_lr, train_accumulate * args.batch_size)

    model = build_model(
        CONFIGS[name], args.size, args.seed, train_lr, args.fb_scale
    )
    result: Dict[str, Any] = {
        "config": name,
        "overrides": CONFIGS[name],
        "size": args.size,
        "seed": args.seed,
        "fb_scale": args.fb_scale,
        "batch_size": args.batch_size,
        "accumulate": args.accumulate,
        "n_batches": args.n_batches,
        "weight_decay": weight_decay,
        "eps": eps,
        "n_timesteps": model.n_timesteps,
        "dt": model.dt,
        "delay_index_feedback": model.delay_index_feedback,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "loss_terms_match": check_loss_terms(model, args.size),
        "optimizer_groups": optimizer_groups(model, train_lr),
        "stages": {},
    }
    logger.info("%s: %d parameters, batch %d", name, result["n_parameters"], batch)

    def stage(label: str, source) -> None:
        start = time.time()
        result["stages"][label] = measure(
            model, source, args.n_batches, args.accumulate, weight_decay, eps,
            args.window_samples,
        )
        if save is not None:
            save(result)
        logger.info(
            "%s %s: %.0f s, peak memory %.1f GB", name, label, time.time() - start,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        )

    if "init_noise" in args.stages:
        stage("init_noise", NoiseSource(args.size, args.batch_size, args.seed + 1))
    data_stages = [s for s in args.stages if s != "init_noise"]
    if data_stages and args.data is None:
        raise ValueError(f"The stages {data_stages} need --data.")
    if data_stages:
        dataset = DataSource.load(args.data, args.size)
        order = torch.randperm(
            len(dataset), generator=torch.Generator().manual_seed(args.seed + 2)
        ).tolist()
        n_measure = args.n_batches * args.accumulate * args.batch_size
        measure_idx, train_idx = order[:n_measure], order[n_measure:]
        if len(train_idx) < args.train_steps * train_accumulate * args.batch_size:
            raise ValueError("The dataset is too small for the training steps.")

        def data_source(idx):
            return DataSource(dataset, idx, args.batch_size, args.workers)

        if "init_data" in data_stages:
            stage("init_data", data_source(measure_idx))
        if "trained_data" in data_stages:
            result["training"] = train(
                model, data_source(train_idx), args.train_steps, train_accumulate
            )
            stage("trained_data", data_source(measure_idx))
    return result


# Report
########
def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    if abs(v) >= 1e3 or abs(v) < 1e-2:
        return f"{v:.2e}"
    return f"{v:.3g}"


def _pct(v: float) -> str:
    return f"{100 * v:.0f}%"


def pool_table(stage: Dict[str, Any]) -> List[str]:
    """Rows of the per-pool table of one stage."""
    pools = stage["pools"]
    ff = pools["FF"]["g_rms"]
    lines = [
        "| pool | n | median abs(w) | wd·abs(w) | g_rms | ratio to FF (g_rms) | "
        "median abs(mean g) | median SD | median SNR | median ratio to decay | "
        "90th pct. ratio to decay | above decay | significant | "
        "sig. and above decay | median ratio to ε | RMS < ε | zero |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for pool in POOLS:
        if pool not in pools:
            continue
        s = pools[pool]
        lines.append(
            f"| {pool} | {s['n']} | {_fmt(s['w_abs_median'])} | "
            f"{_fmt(s['decay_median'])} | {_fmt(s['g_rms'])} | "
            f"{_fmt(s['g_rms'] / ff) if ff > 0 else 'n/a'} | "
            f"{_fmt(s['mean_abs'][1])} | {_fmt(s['sd'][1])} | "
            f"{_fmt(s['snr'][1])} | {_fmt(s['ratio_decay'][1])} | "
            f"{_fmt(s['ratio_decay'][2])} | {_pct(s['frac_above_decay'])} | {_pct(s['frac_sig'])} | "
            f"{_pct(s['frac_sig_above_decay'])} | {_fmt(s['ratio_eps'][1])} | "
            f"{_pct(s['frac_rms_below_eps'])} | {_pct(s['frac_zero'])} |"
        )
    return lines


def compact_pool_table(stage: Dict[str, Any]) -> List[str]:
    """Short per-pool table: the quantities that decide H2."""
    pools = stage["pools"]
    ff = pools["FF"]["g_rms"]
    lines = [
        "| pool | n | median abs(w) | wd·abs(w) | g_rms / FF | median abs(mean g) | "
        "median SD | median SNR | median ratio to decay | median ratio to ε | "
        "sig. and above decay |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for pool in POOLS:
        if pool not in pools:
            continue
        s = pools[pool]
        lines.append(
            f"| {pool} | {s['n']} | {_fmt(s['w_abs_median'])} | {_fmt(s['decay_median'])} | "
            f"{_fmt(s['g_rms'] / ff) if ff > 0 else 'n/a'} | {_fmt(s['mean_abs'][1])} | "
            f"{_fmt(s['sd'][1])} | {_fmt(s['snr'][1])} | {_fmt(s['ratio_decay'][1])} | "
            f"{_fmt(s['ratio_eps'][1])} | {_pct(s['frac_sig_above_decay'])} |"
        )
    return lines


def window_summary(window: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """First nonzero step, and steps above 10% of the pool's peak."""
    out = {}
    steps = window["loss_steps"]
    for pool, series in window["rms"].items():
        values = [series[t] for t in steps]
        peak = max(values) if values else 0.0
        nonzero = [t for t in steps if series[t] > 0]
        strong = [t for t in steps if peak > 0 and series[t] >= 0.1 * peak]
        out[pool] = {
            "first_nonzero": nonzero[0] if nonzero else None,
            "n_nonzero": len(nonzero),
            "n_strong": len(strong),
            "last_rms": series[steps[-1]] if steps else 0.0,
        }
    return out


def window_table(results: List[Dict[str, Any]], stage: str) -> List[str]:
    """First nonzero step and steps above 10% of peak, per config and pool."""
    header = "| config | loss steps | " + " | ".join(
        f"{p}: first / ≥10% peak / of" for p in WINDOW_POOLS
    ) + " |"
    lines = [header, "|---|---|" + "---|" * len(WINDOW_POOLS)]
    for r in results:
        if stage not in r["stages"]:
            continue
        w = r["stages"][stage]["window"]
        summary = window_summary(w)
        n = len(w["loss_steps"])
        cells = []
        for p in WINDOW_POOLS:
            s = summary[p]
            first = "–" if s["first_nonzero"] is None else str(s["first_nonzero"])
            cells.append(f"{first} / {s['n_strong']} / {s['n_nonzero']}")
        steps = w["loss_steps"]
        lines.append(
            f"| {r['config']} | {steps[0]}–{steps[-1]} ({n}) | "
            + " | ".join(cells) + " |"
        )
    return lines


def step_table(result: Dict[str, Any], stage: str) -> List[str]:
    """Gradient RMS per step for the window pools, relative to FF's last step."""
    w = result["stages"][stage]["window"]
    steps = w["loss_steps"]
    ref = w["rms"]["FF"][steps[-1]] or 1.0
    lines = [
        "| pool | " + " | ".join(str(t) for t in steps) + " |",
        "|---|" + "---|" * len(steps),
    ]
    for pool in WINDOW_POOLS:
        row = [_fmt(w["rms"][pool][t] / ref) for t in steps]
        lines.append(f"| {pool} | " + " | ".join(row) + " |")
    return lines


def compare_table(results: List[Dict[str, Any]], stage: str) -> List[str]:
    """FB pools against FF, for each configuration."""
    lines = [
        "| config | pool | g_rms | ratio to FF | median SNR | median ratio to decay "
        "| sig. and above decay | RMS < ε | H2 holds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if stage not in r["stages"]:
            continue
        pools = r["stages"][stage]["pools"]
        ff = pools["FF"]
        for pool in ("path4", "path5", "path6", "FB", "FF"):
            s = pools[pool]
            holds = (
                s["ratio_decay"][1] < 1 or s["snr"][1] < 0.5 * ff["snr"][1]
                if pool != "FF" else None
            )
            lines.append(
                f"| {r['config']} | {pool} | {_fmt(s['g_rms'])} | "
                f"{_fmt(s['g_rms'] / ff['g_rms'])} | {_fmt(s['snr'][1])} | "
                f"{_fmt(s['ratio_decay'][1])} | {_pct(s['frac_sig_above_decay'])} | "
                f"{_pct(s['frac_rms_below_eps'])} | "
                f"{'n/a' if holds is None else ('yes' if holds else 'no')} |"
            )
    return lines


def split_table(result: Dict[str, Any], stage: str) -> List[str]:
    """Gradient RMS of each loss term, per pool (first micro-batch)."""
    split = result["stages"][stage]["split"]
    terms = list(split)
    lines = [
        "| pool | " + " | ".join(f"g_rms {t}" for t in terms) + " |",
        "|---|" + "---|" * len(terms),
    ]
    for pool in POOLS:
        if pool in split[terms[0]]:
            lines.append(
                f"| {pool} | " + " | ".join(_fmt(split[t][pool]) for t in terms) + " |"
            )
    return lines


def summary_tables(results: List[Dict[str, Any]]) -> List[str]:
    """Median ratio to decay and median SNR: pools in rows, config × stage in columns."""
    short = {"init_noise": "noise", "init_data": "data", "trained_data": "trained"}
    cols = [
        (r, st) for st in STAGES for r in results if st in r["stages"]
    ]
    pools = ["path4", "path5", "path6", "path3", "rec_L23", "rec_L56", "FF"]
    lines: List[str] = []
    for title, key in (("median ratio to decay", "ratio_decay"), ("median SNR", "snr")):
        lines += [f"### {title}", ""]
        lines.append(
            "| pool | " + " | ".join(f"{r['config']} {short[st]}" for r, st in cols) + " |"
        )
        lines.append("|---|" + "---|" * len(cols))
        for pool in pools:
            cells = [_fmt(r["stages"][st]["pools"][pool][key][1]) for r, st in cols]
            lines.append(f"| {pool} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def weight_change_table(result: Dict[str, Any]) -> List[str]:
    """Median abs(w) per pool before and after training, with the gradient
    ratio to decay that the weights had at initialization (`init_data`)."""
    before = result["stages"]["init_data"]["pools"]
    after = result["stages"]["trained_data"]["pools"]
    lines = [
        "| pool | median abs(w) at init | after training | change | "
        "ratio to decay at init | after training |",
        "|---|---|---|---|---|---|",
    ]
    for pool in POOLS:
        if pool not in before:
            continue
        w0, w1 = before[pool]["w_abs_median"], after[pool]["w_abs_median"]
        lines.append(
            f"| {pool} | {_fmt(w0)} | {_fmt(w1)} | ×{_fmt(w1 / w0)} | "
            f"{_fmt(before[pool]['ratio_decay'][1])} | "
            f"{_fmt(after[pool]['ratio_decay'][1])} |"
        )
    return lines


def render(results: List[Dict[str, Any]], compact: bool = False) -> str:
    """Markdown report of the result files (`compact`: the tables for a log)."""
    out: List[str] = []
    first = results[0]
    n_batches = first["n_batches"]
    null = noise_null(n_batches)
    out += [
        "# Gradient probe (F2)",
        "",
        f"{first['size']} px, {first['n_timesteps']} steps of {first['dt']:g} ms, "
        f"batch {first['batch_size']} × {first['accumulate']} = "
        f"{first['batch_size'] * first['accumulate']}, {n_batches} batches per stage, "
        f"seed {first['seed']}. wd = {first['weight_decay']:g}, ε = {first['eps']:g}.",
        f"Pure-noise null with {n_batches} batches: median SNR "
        f"{null['snr_median']:.3f}, significant share {_pct(null['frac_sig'])}.",
        "",
    ]
    if first.get("fb_scale", 1.0) != 1.0:
        out[-1:] = [f"**FB weights (paths 4-6) scaled by {first['fb_scale']:g} at initialization.**", ""]
    groups = first.get("optimizer_groups")
    if groups:
        out += ["Optimizer group of each pool (learning rate for the training batch):", ""]
        out += ["| pool | group | lr | weight decay | ε |", "|---|---|---|---|---|"]
        for pool in PATH_POOLS + RECURRENCE_POOLS + ("readout",):
            for g in groups.get(pool, []):
                out.append(
                    f"| {pool} | {g['group']} | {_fmt(g['lr'])} | "
                    f"{_fmt(g['weight_decay'])} | {_fmt(g['eps'])} |"
                )
        out.append("")
    stages = [s for s in STAGES if any(s in r["stages"] for r in results)]
    for stage in stages:
        out += [f"## Stage {stage}", "", "### Window (first step / steps ≥ 10% of peak / nonzero steps)", ""]
        out += window_table(results, stage) + [""]
        out += ["### FB paths against FF", ""] + compare_table(results, stage) + [""]
        for r in results:
            if stage not in r["stages"]:
                continue
            out += [f"### {r['config']}, per pool", ""]
            if compact:
                out += compact_pool_table(r["stages"][stage]) + [""]
                continue
            out += pool_table(r["stages"][stage]) + [""]
            out += ["Loss terms, first micro-batch:", ""] + split_table(r, stage) + [""]
            out += ["Window, gradient RMS per step relative to FF at the last step:", ""]
            out += step_table(r, stage) + [""]
    out += ["## Stage summary", ""] + summary_tables(results)
    changed = [
        r for r in results
        if "init_data" in r["stages"] and "trained_data" in r["stages"]
    ]
    if changed:
        out += ["## Stage weight_change", ""]
        for r in changed:
            out += [f"### {r['config']}, per pool", ""] + weight_change_table(r) + [""]
    for r in results:
        if "training" in r:
            t = r["training"]
            curve = t["loss_curve"]
            total = [sum(c.values()) for c in curve]
            k = max(1, len(total) // 5)
            out.append(
                f"Training {r['config']}: {t['steps']} steps of {t['batch']} images, lr groups "
                f"{ {k_: _fmt(v) for k_, v in t['lr_groups'].items()} }, loss "
                f"{np.mean(total[:k]):.3f} (first {k}) → {np.mean(total[-k:]):.3f} "
                f"(last {k})."
            )
        out.append(
            f"Loss terms match compute_loss ({r['config']}): {r['loss_terms_match']}."
        )
    return "\n".join(out) + "\n"


def write_csv(results: List[Dict[str, Any]], path: Path) -> None:
    """One row per (config, stage, weight tensor)."""
    import pandas as pd

    rows = []
    for r in results:
        for stage, data in r["stages"].items():
            for name, s in data["tensors"].items():
                row = {"config": r["config"], "stage": stage, "tensor": name}
                for k, v in s.items():
                    if isinstance(v, list):
                        for q, x in zip(("p10", "p50", "p90"), v):
                            row[f"{k}_{q}"] = x
                    else:
                        row[k] = v
                rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def load_results(folders: Sequence[Path]) -> List[Dict[str, Any]]:
    """Result files of the folders, in the order of CONFIGS.

    Files of the same configuration (e.g. a noise run and a data run) merge:
    their stages join, and later files fill in the other keys.
    """
    merged: Dict[str, Dict[str, Any]] = {}
    for folder in folders:
        for f in sorted(folder.glob("*.json")):
            with open(f) as fh:
                r = json.load(fh)
            entry = merged.setdefault(r["config"], {"stages": {}})
            entry["stages"].update(r.pop("stages"))
            entry.update(r)
    order = {name: i for i, name in enumerate(CONFIGS)}
    return sorted(merged.values(), key=lambda r: order.get(r["config"], len(order)))


# Command line
##############
def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true",
                        help="one configuration, 64 px, 3 batches of 4, no data")
    parser.add_argument("--report", type=Path, nargs="+",
                        help="render the result files of these folders and exit")
    parser.add_argument("--csv", type=Path, help="with --report: per-tensor CSV")
    parser.add_argument("--compact", action="store_true",
                        help="with --report: short tables")
    parser.add_argument("--out", type=Path, default=Path("/tmp/circe-F2/run"))
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS),
                        choices=list(CONFIGS))
    parser.add_argument("--size", type=int, default=224, help="input side, px")
    parser.add_argument("--n-batches", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16, help="micro-batch")
    parser.add_argument("--accumulate", type=int, default=12,
                        help="micro-batches per batch")
    parser.add_argument("--window-samples", type=int, default=8,
                        help="images of the loss-window measurement")
    parser.add_argument("--data", type=Path,
                        help="ImageNette folder with train/: enables the data stages")
    parser.add_argument("--stages", nargs="+", choices=list(STAGES),
                        help="stages to run (default: init_noise, plus the data "
                        "stages if --data is given)")
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--train-batch", type=int, default=32,
                        help="images per training step (micro-batches accumulate)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fb-scale", type=float, default=1.0,
                        help="factor on the initial FB weights (paths 4-6); "
                        "use a separate --out folder, the report merges by name")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2, help="data loader workers")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logger.setLevel(logging.INFO)

    if args.report:
        results = load_results(args.report)
        if not results:
            raise SystemExit(f"No result files in {args.report}.")
        print(render(results, args.compact))
        if args.csv:
            write_csv(results, args.csv)
        return

    if args.smoke:
        args.configs = ["tfb30_mul"]
        args.size, args.n_batches = 64, 3
        args.batch_size, args.accumulate, args.window_samples = 4, 1, 2
        if args.out == parser.get_default("out"):
            args.out = Path("/tmp/circe-F2/smoke")
        if args.data is not None:
            args.train_steps = min(args.train_steps, 2)
    if args.stages is None:
        args.stages = list(STAGES) if args.data is not None else ["init_noise"]
    if args.n_batches < 3:
        raise SystemExit("--n-batches must be at least 3 for a spread across batches.")

    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for name in args.configs:
        path = args.out / f"{name}.json"

        def save(result: Dict[str, Any], path: Path = path) -> None:
            with open(path, "w") as f:
                json.dump(result, f, indent=1)

        result = run_config(name, args, save)
        save(result)
        results.append(result)
        del result
        gc.collect()
    print(render(results))


if __name__ == "__main__":
    main()
