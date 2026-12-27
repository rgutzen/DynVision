"""CPU pilot harness: train a small CIRCE for a fixed number of steps (P1).

The harness trains CIRCE (``dynvision/models/circe.py``) on 96 px ImageNette
with ``alpha = 0.5`` and ``cbase = 9`` and writes one CSV row per logged step.
Track F (F3) and Track N (N4) use it to compare interventions and designs.
It is a scale model: the 224 px baseline (``alpha = 0.6``, ``cbase = 25``)
is too slow for a CPU. The architecture, the time base and the loss are the
workflow's; only size, input resolution and run length differ.

Columns of the CSV (names in the first row):

| Column | Content |
|---|---|
| ``split`` | ``train`` (a training step) or ``val`` (an evaluation, no gradients) |
| ``step``, ``samples`` | optimizer steps done, training samples seen |
| ``loss`` | training objective: cross entropy plus the activity loss |
| ``loss_ce`` | cross entropy alone |
| ``acc`` | accuracy over all labeled time steps (the model's own measure) |
| ``acc_last`` | accuracy at the last time step |
| ``sec_step`` | seconds of forward, backward and optimizer step (train rows) |
| ``sec_data`` | seconds spent waiting for the batch (train rows) |
| ``g.total``, ``g.<group>`` | gradient L2 norm, overall and per parameter group |
| ``gr.<group>`` | gradient root mean square per parameter element |
| ``wr.<group>`` | weight root mean square |
| ``gw.<name>`` | gradient L2 norm of one parameter tensor |
| ``rate.<pop>`` | mean response of a population over trial and units |
| ``silent.<pop>`` | fraction of units that are zero over the whole trial |
| ``runaway.<pop>`` | fraction of units non-finite or above 1e3 at any step |

Parameter groups (by parameter name): ``ff`` (paths 1-3: the convolution of
each population), ``recurrence``, ``addfeedback`` (paths 4-6), ``addskip``
(path 7), ``addlgn`` (``lgninf``), ``classifier`` and ``other``. The group
names follow the optimizer's ``lr_parameter_groups`` keys where those exist
(``recurrence``, ``feedback``).

A *unit* is one (channel, y, x) position of one sample. Gradients are read
after ``backward`` and before the optimizer step, with no clipping. The mean
rate averages the finite responses only; ``runaway`` counts the rest.

Run length and cost. The first row (step 1) is a cold start, and a run stops
at the first non-finite loss or gradient (the row of that step is written, and
``<out stem>.json`` records the step). ``<out stem>.json`` also holds the
configuration and the median seconds per step, from which F3 and N4 set
their step budgets: ``steps = 3600 / (sec_step + sec_data)`` fits one hour.

Any CIRCE constructor keyword (long name or alias) is a command-line option:
``--alpha 0.5``, ``--nlmode=relay`` or ``taumode=all``. Options that the
harness does not know go to ``CIRCE(...)``, after a check against the
constructor signatures and aliases of the model class chain: an unknown name
(a typo, or an abbreviation of a harness option) stops the run before it
starts. ``--set`` is not needed.
Dict values use Python or JSON syntax:
``--lr_parameter_groups '{"regular": {"lr_factor": 1}}'``.

Defaults of the pilot: the baseline of ``config_circe.yaml`` for dynamics
(``tsim=40`` ms, ``dt=2``, ``tau=5``, ``trc=6``, ``tfb=30``, ``lossrt=4``,
``activityloss=0.0002``), ``lr=0.001``, Adam with weight decay 0.0005 and the
learning-rate factors of ``config_defaults.yaml`` (recurrence 0.2, feedback
0.5), batch size 32, constant learning rate (no scheduler).

Example:
    ```bash
    ~/.miniforge3/envs/dynvision/bin/python pilot.py --smoke --out /tmp/p.csv
    ~/.miniforge3/envs/dynvision/bin/python pilot.py --steps 300 --seed 1 \\
        --nlmode relay --out /tmp/circe-pilot/relay-s1.csv
    ```
"""

import argparse
import ast
import csv
import difflib
import inspect
import json
import logging
import math
import random
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# The worktree's dynvision, not an installed copy of another branch
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))

from dynvision.models import CIRCE  # noqa: E402
from dynvision.utils.timing import to_timesteps  # noqa: E402

logger = logging.getLogger("pilot")

N_CLASSES = 10
RUNAWAY = 1e3
GROUPS = ("ff", "recurrence", "addfeedback", "addskip", "addlgn", "classifier")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

#: Pilot defaults for CIRCE keywords. A command-line value (long name or
#: alias) replaces them: aliases take precedence in the model's constructors.
MODEL_DEFAULTS: Dict[str, Any] = dict(
    alpha=0.5,
    cbase=9,
    dt=2,
    tau=5,
    t_recurrence=6,
    t_feedback=30,
    loss_reaction_time=4,
    activity_loss_weight=0.0002,
    data_presentation_pattern="1",
    learning_rate=0.001,
    lr_parameter_groups={
        "regular": {"lr_factor": 1.0},
        "recurrence": {"lr_factor": 0.2},
        "feedback": {"lr_factor": 0.5},
    },
)


# Command line
##############
#: Keywords the harness sets itself; a command-line value would clash.
RESERVED = {"input_dims", "n_classes"}


def known_model_keywords(cls: type = CIRCE) -> set:
    """Constructor keywords of a model class and its bases, aliases included.

    Walks the method resolution order and reads the signature of each class's
    own ``__init__``. ``alias_kwargs`` records its aliases on the wrapper.
    A keyword that no class names would reach ``nn.Module`` or be dropped.
    """
    names: set = set()
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None or klass is object:
            continue
        aliases = getattr(init, "__annotations__", {}).get("aliases") or {}
        names.update(aliases)
        try:
            parameters = inspect.signature(init).parameters.values()
        except (TypeError, ValueError):
            continue
        names.update(
            p.name
            for p in parameters
            if p.name != "self" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        )
    return names - RESERVED


def check_model_options(options: Dict[str, Any], cls: type = CIRCE) -> None:
    """Reject keywords that no constructor of the class chain accepts.

    Raises:
        SystemExit: Naming each unknown keyword and the closest known one.
    """
    known = known_model_keywords(cls)
    unknown = sorted(set(options) - known)
    if not unknown:
        return
    lines = []
    for key in unknown:
        close = difflib.get_close_matches(key, sorted(known), n=3, cutoff=0.6)
        hint = f" (did you mean {', '.join(close)}?)" if close else ""
        lines.append(f"  --{key}{hint}")
    raise SystemExit(
        "Unknown option(s); neither a pilot option nor a "
        f"{cls.__name__} constructor keyword or alias:\n" + "\n".join(lines)
    )


def parse_value(text: str) -> Any:
    """Read a command-line value as a Python literal, JSON or a string."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        pass
    try:
        return json.loads(text)
    except ValueError:
        return text


def parse_model_options(tokens: Sequence[str]) -> Dict[str, Any]:
    """Turn leftover tokens into CIRCE keywords.

    Accepts ``--key value``, ``--key=value`` and ``key=value``.

    Raises:
        SystemExit: On a token that fits none of these forms.
    """
    options: Dict[str, Any] = {}
    tokens = list(tokens)
    while tokens:
        token = tokens.pop(0)
        stripped = token[2:] if token.startswith("--") else token
        if "=" in stripped:
            key, value = stripped.split("=", 1)
        elif token.startswith("--") and tokens:
            key, value = stripped, tokens.pop(0)
        else:
            raise SystemExit(f"Cannot read model option {token!r}.")
        options[key.replace("-", "_")] = parse_value(value)
    return options


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        allow_abbrev=False,
        epilog="Other options (CIRCE keywords such as --alpha, --nlmode) go "
        "to the model; see the module docstring.",
    )
    parser.add_argument("--out", type=Path, required=True, help="CSV file to write")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/raw/imagenette2-160"),
        help="folder with train/ and val/ (ImageFolder layout); "
        "relative paths are read from the repository root",
    )
    parser.add_argument("--steps", type=int, default=300, help="optimizer steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--size", type=int, default=96, help="input px (square)")
    parser.add_argument("--tsim", type=float, default=40.0, help="ms per trial")
    parser.add_argument(
        "--log-every", type=int, default=10, help="log a training row every n steps"
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=500,
        help="validation images at the end (and at --eval-every); 0 skips",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="also evaluate every n steps; 0 = end",
    )
    parser.add_argument("--workers", type=int, default=2, help="data loader workers")
    parser.add_argument(
        "--threads", type=int, default=8, help="torch CPU threads (default 8)"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="3 steps on random input, no dataset (also 16 random val samples)",
    )
    return parser


# Data
######
def make_loader(
    folder: Path, split: str, size: int, batch_size: int, workers: int, seed: int
) -> torch.utils.data.DataLoader:
    """ImageFolder loader: random crop and flip for train, center crop for val."""
    from torchvision import datasets, transforms

    normalize = transforms.Normalize(MEAN, STD)
    if split == "train":
        transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(size, scale=(0.35, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )
    else:
        transform = transforms.Compose(
            [
                transforms.Resize(round(size / 0.875)),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                normalize,
            ]
        )
    path = folder / split
    if not path.is_dir():
        raise SystemExit(f"No {split} folder at {path}; pass --data.")
    dataset = datasets.ImageFolder(str(path), transform=transform)
    if len(dataset.classes) != N_CLASSES:
        raise SystemExit(
            f"{path} has {len(dataset.classes)} classes, not {N_CLASSES}."
        )
    if split == "val":
        # ImageFolder is sorted by class, so the first --eval-samples images
        # held one or two classes (N4). A fixed permutation, the same for every
        # run and seed, makes any prefix a mix of all classes.
        order = torch.randperm(
            len(dataset), generator=torch.Generator().manual_seed(0)
        )
        dataset = torch.utils.data.Subset(dataset, order.tolist())
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        drop_last=split == "train",
        num_workers=workers,
        persistent_workers=workers > 0,
        generator=generator,
    )


def random_batches(
    size: int, batch_size: int, seed: int
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Endless random images and labels, for `--smoke`."""
    generator = torch.Generator().manual_seed(seed)
    while True:
        x = torch.randn(batch_size, 3, size, size, generator=generator)
        y = torch.randint(0, N_CLASSES, (batch_size,), generator=generator)
        yield x, y


def cycle(loader: Iterable) -> Iterator:
    """Iterate a data loader without end, one epoch after the other."""
    while True:
        yield from loader


# Measurements
##############
class PopulationStats:
    """Accumulate per-population statistics over the steps of one trial batch.

    The model's ``_forward`` is wrapped, so the harness sees every
    population's response at every time step without a second forward pass.
    """

    def __init__(self, model: CIRCE) -> None:
        self.model = model
        self.active = False
        self._original = model._forward
        model._forward = self._wrapped
        self.reset()

    def reset(self) -> None:
        self.total: Dict[str, float] = {}
        self.count: Dict[str, int] = {}
        self.nonzero: Dict[str, torch.Tensor] = {}
        self.runaway: Dict[str, torch.Tensor] = {}

    def _wrapped(self, x=None, t=None, feedforward_only=False, store_responses=True):
        # Responses are always requested; the model's forward ignores them
        # when it does not store.
        out, responses = self._original(
            x, t=t, feedforward_only=feedforward_only, store_responses=True
        )
        if self.active and not getattr(self.model, "_in_idle_period", False):
            self._add(responses)
        return out, responses

    @torch.no_grad()
    def _add(self, responses: Dict[str, Optional[torch.Tensor]]) -> None:
        for name in self.model.populations:
            h = responses.get(name)
            if h is None:
                continue
            h = h.detach()
            finite = torch.isfinite(h)
            bad = ~finite | (h.abs() > RUNAWAY)
            self.total[name] = self.total.get(name, 0.0) + float(
                torch.where(finite, h, torch.zeros_like(h)).sum()
            )
            self.count[name] = self.count.get(name, 0) + int(finite.sum())
            seen = (h != 0) | ~finite
            if name in self.nonzero:
                self.nonzero[name] |= seen
                self.runaway[name] |= bad
            else:
                self.nonzero[name], self.runaway[name] = seen, bad

    def row(self) -> Dict[str, float]:
        """Mean rate, silent fraction and runaway fraction per population.

        A population with no response in the trial counts as fully silent.
        """
        row: Dict[str, float] = {}
        for name in self.model.populations:
            if name in self.nonzero:
                row[f"rate.{name}"] = self.total[name] / max(self.count[name], 1)
                row[f"silent.{name}"] = float((~self.nonzero[name]).float().mean())
                row[f"runaway.{name}"] = float(self.runaway[name].float().mean())
            else:
                row[f"rate.{name}"] = 0.0
                row[f"silent.{name}"] = 1.0
                row[f"runaway.{name}"] = 0.0
        return row


def parameter_group(name: str) -> str:
    """Parameter group of a parameter name (see the module docstring)."""
    if name.startswith("addfeedback_"):
        return "addfeedback"
    if name.startswith("addskip_"):
        return "addskip"
    if name.startswith("addlgn_"):
        return "addlgn"
    if name.startswith("classifier"):
        return "classifier"
    if ".recurrence." in name:
        return "recurrence"
    parts = name.split(".")
    if len(parts) > 1 and parts[0][:2] in ("V1", "V2", "V4", "IT"):
        return "ff"
    return "other"


def gradient_row(model: CIRCE) -> Dict[str, float]:
    """Gradient norms per group and per parameter, weight rms per group."""
    sq: Dict[str, float] = {}
    n_el: Dict[str, int] = {}
    w_sq: Dict[str, float] = {}
    row: Dict[str, float] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        group = parameter_group(name)
        g = p.grad
        g2 = float((g.detach().double() ** 2).sum()) if g is not None else 0.0
        row[f"gw.{name}"] = math.sqrt(g2) if math.isfinite(g2) else float("nan")
        sq[group] = sq.get(group, 0.0) + g2
        n_el[group] = n_el.get(group, 0) + p.numel()
        w_sq[group] = w_sq.get(group, 0.0) + float((p.detach().double() ** 2).sum())
    groups = [*GROUPS, *sorted(set(sq) - set(GROUPS))]
    row["g.total"] = math.sqrt(sum(sq.values()))
    for group in groups:
        n = n_el.get(group, 0)
        row[f"g.{group}"] = math.sqrt(sq.get(group, 0.0))
        row[f"gr.{group}"] = math.sqrt(sq.get(group, 0.0) / n) if n else float("nan")
        row[f"wr.{group}"] = math.sqrt(w_sq.get(group, 0.0) / n) if n else float("nan")
    return row


# Model and training
####################
def build_model(args: argparse.Namespace, options: Dict[str, Any]) -> CIRCE:
    """Build CIRCE with the pilot defaults, then the command-line keywords."""
    kwargs = {
        k: (v.copy() if isinstance(v, dict) else v) for k, v in MODEL_DEFAULTS.items()
    }
    kwargs.update(options)
    if "n_timesteps" not in kwargs:
        dt = kwargs.get("dt", MODEL_DEFAULTS["dt"])
        kwargs["n_timesteps"] = to_timesteps(args.tsim, float(dt), "tsim")
    model = CIRCE(
        input_dims=(1, 3, args.size, args.size), n_classes=N_CLASSES, **kwargs
    )
    # What `train_model.py` does before the first batch.
    model.setup("fit")
    model.set_residual_timesteps()
    return model


def make_optimizer(model: CIRCE) -> torch.optim.Optimizer:
    """The workflow's optimizer: parameter groups of `lr_parameter_groups`."""
    return model._create_optimizer(model._get_base_learning_rate())


def forward_loss(
    model: CIRCE, x: torch.Tensor, y: torch.Tensor
) -> Tuple[torch.Tensor, float, float, float]:
    """One trial batch: loss, cross entropy, accuracy, last-step accuracy.

    The model expands the image over the trial and masks the labels of the
    reaction time (`_process_batch`), exactly as in training.
    """
    inputs, labels = model._process_batch((x.unsqueeze(1), y), 0)[:2]
    outputs = model.forward(inputs)
    loss = model.compute_loss(outputs, label_index=labels)
    with torch.no_grad():
        ce = F.cross_entropy(
            outputs.reshape(-1, outputs.shape[-1]).float(),
            labels.reshape(-1),
            ignore_index=model.non_label_index,
        )
        guess = model.predictor(outputs)
        acc = model.calculate_accuracy(guess, labels)
        acc_last = model.calculate_accuracy(guess[:, -1], labels[:, -1])
    return loss, float(ce), acc, acc_last


@torch.no_grad()
def evaluate(
    model: CIRCE,
    stats: PopulationStats,
    batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    n_samples: int,
) -> Dict[str, float]:
    """Mean loss, accuracy and population statistics over `n_samples` images."""
    was_training = model.training
    model.eval()
    totals = dict(loss=0.0, loss_ce=0.0, acc=0.0, acc_last=0.0)
    pops: List[Dict[str, float]] = []
    seen = 0
    start = time.perf_counter()
    for x, y in batches:
        x, y = x[: n_samples - seen], y[: n_samples - seen]
        stats.reset()
        stats.active = True
        loss, ce, acc, acc_last = forward_loss(model, x, y)
        stats.active = False
        n = len(y)
        for key, value in zip(totals, (loss.item(), ce, acc, acc_last)):
            totals[key] += value * n
        pops.append({k: v * n for k, v in stats.row().items()})
        seen += n
        if seen >= n_samples:
            break
    model.train(was_training)
    row = {k: v / seen for k, v in totals.items()}
    row.update({k: sum(p[k] for p in pops) / seen for k in pops[0]})
    logger.info("evaluation: %d samples, %.1f s", seen, time.perf_counter() - start)
    return row


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write all rows; a row lacks the columns it does not measure."""
    columns: List[str] = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace, options: Dict[str, Any]) -> Dict[str, Any]:
    """Train, log and write the CSV and the JSON; return the summary."""
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    model = build_model(args, options)
    stats = PopulationStats(model)
    optimizer = make_optimizer(model)
    model.train()

    if args.smoke:
        args.steps, args.log_every, args.eval_samples = 3, 1, 16
        args.eval_every = 0
        train_batches = random_batches(args.size, args.batch_size, args.seed)
        val_batches = random_batches(args.size, args.batch_size, args.seed + 1)
    else:
        data = args.data if args.data.is_absolute() else REPO / args.data
        train_batches = cycle(
            make_loader(
                data, "train", args.size, args.batch_size, args.workers, args.seed
            )
        )
        val_batches = None
        if args.eval_samples:
            val_loader = make_loader(
                data, "val", args.size, args.batch_size, args.workers, args.seed
            )
            val_batches = val_loader

    def evaluation() -> Dict[str, Any]:
        row = evaluate(model, stats, val_batches, args.eval_samples)
        return dict(split="val", step=step, samples=samples, **row)

    rows: List[Dict[str, Any]] = []
    sec_step: List[float] = []
    sec_data: List[float] = []
    stopped: Optional[int] = None
    step = samples = 0
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "CIRCE: %d trainable parameters, %d time steps per trial, %d px",
        n_params,
        model.n_timesteps,
        args.size,
    )
    started = time.perf_counter()
    while step < args.steps:
        t0 = time.perf_counter()
        x, y = next(train_batches)
        t1 = time.perf_counter()
        step += 1
        samples += len(y)
        log = step % args.log_every == 0 or step in (1, args.steps)

        stats.reset()
        stats.active = log
        optimizer.zero_grad(set_to_none=True)
        loss, ce, acc, acc_last = forward_loss(model, x, y)
        loss.backward()
        stats.active = False
        row: Dict[str, Any] = {}
        grads: Dict[str, float] = {}
        if log or not torch.isfinite(loss):
            grads = gradient_row(model)
        finite = bool(torch.isfinite(loss)) and math.isfinite(
            grads.get("g.total", 0.0)
        )
        if finite:
            optimizer.step()
        t2 = time.perf_counter()
        sec_step.append(t2 - t1)
        sec_data.append(t1 - t0)

        if log or not finite:
            row = dict(
                split="train",
                step=step,
                samples=samples,
                loss=loss.item(),
                loss_ce=ce,
                acc=acc,
                acc_last=acc_last,
                sec_step=t2 - t1,
                sec_data=t1 - t0,
                **grads,
                **stats.row(),
            )
            rows.append(row)
            logger.info(
                "step %d loss %.4f acc %.3f %.2f s/step",
                step,
                loss.item(),
                acc,
                t2 - t1,
            )
        if not finite:
            stopped = step
            logger.warning("Non-finite loss or gradient at step %d; stopping.", step)
            break
        if args.eval_every and val_batches is not None and step % args.eval_every == 0:
            if step != args.steps:
                rows.append(evaluation())
    if val_batches is not None and args.eval_samples and stopped is None:
        rows.append(evaluation())

    write_rows(args.out, rows)
    summary = dict(
        steps_done=step,
        stopped_at=stopped,
        n_parameters=n_params,
        n_timesteps=int(model.n_timesteps),
        batch_size=args.batch_size,
        size=args.size,
        seed=args.seed,
        model_options=options,
        seconds_total=time.perf_counter() - started,
        # Step 1 includes one-time costs; the median excludes it when it can.
        sec_step_median=statistics.median(sec_step[1:] or sec_step),
        sec_data_median=statistics.median(sec_data[1:] or sec_data),
    )
    per_step = summary["sec_step_median"] + summary["sec_data_median"]
    summary["steps_per_hour"] = int(3600 / per_step)
    with open(args.out.with_suffix(".json"), "w") as handle:
        json.dump(summary, handle, indent=2, default=str)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    args, rest = build_parser().parse_known_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # The package and Lightning log far more than a pilot needs.
    logging.getLogger("dynvision").setLevel(logging.WARNING)
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", module="pytorch_lightning")
    warnings.filterwarnings("ignore", message=".*self.log\\(\\).*")

    options = parse_model_options(rest)
    check_model_options(options)
    summary = run(args, options)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "model_options"}, indent=2
        )
    )
    print(f"CSV: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
