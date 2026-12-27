"""N4 driver: one P1 pilot run, then surround suppression on the trained model.

Runs ``pilot.py``'s ``run`` unchanged (same CSV and JSON), keeps the model it
builds, and afterwards measures size tuning as B3's ``sizetuning`` and
``sizetuningnofb`` define it: ImageNette val images (pilot val transform,
96 px) behind a centered circular aperture with mean gray (0 after
normalization) outside; radii 0.05-1.0 of the half-width; tintro 10, tstim 60,
tidle 30 ms (tseq 100 ms = 50 steps at dt 2); response = mean over the
central ceil(g/4) x ceil(g/4) grid positions (``center_window``) and over the
stimulus window. FB on and FB off (``feedback_off``, paths 5 and 6 skipped).

Usage: python n4_driver.py <pilot options ...>   (same options as pilot.py)
Writes <out stem>.size.json and <out stem>.pt (state dict).
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import torch

REPO = Path.home() / "01_PROJECTS/DynVision-circe"
spec = importlib.util.spec_from_file_location(
    "pilot", REPO / "docs/development/planning/circe/scripts/pilot.py"
)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

from dynvision.base.storage import center_window  # noqa: E402

RADII = [0.05, 0.08, 0.12, 0.18, 0.28, 0.43, 0.65, 1.0]
N_IMAGES = 64
T_INTRO, T_STIM, T_SEQ = 5, 30, 50  # steps at dt = 2 ms

captured = {}
_build = pilot.build_model


def build_and_keep(args, options):
    model = _build(args, options)
    captured["model"] = model
    return model


pilot.build_model = build_and_keep


@torch.no_grad()
def size_tuning(model, images, feedback_off):
    """Center response per population and radius: (radius, channel) arrays."""
    model.eval()
    model.feedback_off = feedback_off
    inner = model._forward  # PopulationStats wrapper; returns all responses
    trace = []

    def collect(x=None, t=None, feedforward_only=False, store_responses=True):
        out, responses = inner(x, t=t, feedforward_only=feedforward_only)
        if not getattr(model, "_in_idle_period", False):
            trace.append(
                {
                    name: center_window(responses[name].unsqueeze(1))
                    .mean(dim=(-1, -2))
                    .squeeze(1)
                    for name in model.populations
                    if responses.get(name) is not None
                }
            )
        return out, responses

    model._forward = collect
    curves = {name: [] for name in model.populations}
    finite = True
    try:
        for radius in RADII:
            mask = pilot_mask(images.shape[-2], images.shape[-1], radius)
            stim = images * mask
            seq = torch.zeros(len(images), T_SEQ, *images.shape[1:])
            seq[:, T_INTRO : T_INTRO + T_STIM] = stim.unsqueeze(1)
            trace.clear()
            model.forward(seq)
            for name in model.populations:
                steps = [trace[t][name] for t in range(T_INTRO, T_INTRO + T_STIM)]
                r = torch.stack(steps).mean(0).mean(0)  # time, then images
                finite &= bool(torch.isfinite(r).all())
                curves[name].append(r.double())
    finally:
        model._forward = inner
        model.feedback_off = False
    return {k: torch.stack(v) for k, v in curves.items()}, finite


def pilot_mask(height, width, radius):
    from dynvision.data.dataloader import aperture_mask

    return aperture_mask(height, width, radius)


def ssi(curve):
    """(peak - response at the largest radius) / peak; nan if the peak is 0."""
    peak = float(curve.max())
    if not math.isfinite(peak) or peak <= 0:
        return float("nan")
    return (peak - float(curve[-1])) / peak


def summarize(curves):
    out = {}
    for name, c in curves.items():
        mean_curve = c.mean(dim=1)  # over channels
        per_channel = [ssi(c[:, k]) for k in range(c.shape[1])]
        valid = [s for s in per_channel if math.isfinite(s)]
        out[name] = dict(
            curve=[float(v) for v in mean_curve],
            ssi_pop=ssi(mean_curve),
            ssi_channel_mean=sum(valid) / len(valid) if valid else float("nan"),
            n_channels_responsive=len(valid),
            n_channels=int(c.shape[1]),
            peak_radius=RADII[int(mean_curve.argmax())],
        )
    return out


def main(argv):
    args, rest = pilot.build_parser().parse_known_args(argv)
    import logging
    import warnings

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("dynvision").setLevel(logging.WARNING)
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    options = pilot.parse_model_options(rest)
    pilot.check_model_options(options)
    summary = pilot.run(args, options)
    print(json.dumps({k: v for k, v in summary.items() if k != "model_options"}))
    model = captured["model"]
    stem = args.out.with_suffix("")
    torch.save(model.state_dict(), stem.with_suffix(".pt"))
    if summary["stopped_at"] is not None:
        print("stopped; no size tuning")
        return 0
    torch.manual_seed(1234)
    data = args.data if args.data.is_absolute() else REPO / args.data
    # A fixed random subset of val, so every class appears (the loader is sorted)
    dataset = pilot.make_loader(data, "val", args.size, N_IMAGES, 0, 1234).dataset
    pick = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(1234))
    images = torch.stack([dataset[int(i)][0] for i in pick[:N_IMAGES]])
    result = dict(radii=RADII, n_images=len(images))
    for key, fb_off in (("fb", False), ("nofb", True)):
        curves, finite = size_tuning(model, images, fb_off)
        result[key] = dict(finite=finite, populations=summarize(curves))
    with open(stem.with_suffix(".size.json"), "w") as handle:
        json.dump(result, handle, indent=1)
    for key in ("fb", "nofb"):
        print(
            key,
            {
                n: round(v["ssi_pop"], 3)
                for n, v in result[key]["populations"].items()
            },
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
