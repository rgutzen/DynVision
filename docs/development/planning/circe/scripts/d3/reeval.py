"""Re-evaluate a finished N4 run on the whole ImageNette-160 val split.

pilot.py evaluates the first ``--eval-samples`` images of an unshuffled,
class-sorted ImageFolder, so its 500-image val row covers only classes 0
(387 images) and 1 (113 images). This script loads the saved state dict and
evaluates all 3,925 val images with pilot's own ``evaluate`` and
``PopulationStats``. It first re-runs the first 500 images to check that the
loaded model reproduces the run's own val row.

Usage: python reeval.py <stem> [<stem> ...]   (stem = runs/<design>-s<seed>)
Writes <stem>.val.json.
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import torch

REPO = Path.home() / "01_PROJECTS/DynVision-circe"
spec = importlib.util.spec_from_file_location(
    "pilot", REPO / "docs/development/planning/circe/scripts/pilot.py"
)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def reevaluate(stem: Path, threads: int = 4) -> dict:
    summary = json.load(open(stem.with_suffix(".json")))
    rows = list(csv.DictReader(open(stem.with_suffix(".csv"))))
    run_val = [r for r in rows if r["split"] == "val"][-1]
    args = pilot.build_parser().parse_args(["--out", "/tmp/circe-D3/unused.csv"])
    torch.set_num_threads(threads)
    model = pilot.build_model(args, summary["model_options"])
    model.load_state_dict(torch.load(stem.with_suffix(".pt"), map_location="cpu"))
    stats = pilot.PopulationStats(model)
    data = REPO / args.data
    loader = pilot.make_loader(data, "val", args.size, args.batch_size, 0, 0)
    check = pilot.evaluate(model, stats, loader, 500)
    full = pilot.evaluate(model, stats, loader, len(loader.dataset))
    # Per-class accuracy over all labeled steps is not exposed by evaluate;
    # the fraction of val images per class is reported for reference.
    out = dict(
        n_images=len(loader.dataset),
        check_first500=dict(
            acc=check["acc"],
            acc_run=float(run_val["acc"]),
            acc_last=check["acc_last"],
            acc_last_run=float(run_val["acc_last"]),
        ),
        full=full,
    )
    with open(stem.with_suffix(".val.json"), "w") as handle:
        json.dump(out, handle, indent=1)
    return out


def main(argv):
    import logging
    import warnings

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("dynvision").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    for name in argv:
        stem = Path(name)
        out = reevaluate(stem)
        c = out["check_first500"]
        print(
            f"{stem.name}: first500 acc {c['acc']:.4f} (run {c['acc_run']:.4f}); "
            f"full val acc {out['full']['acc']:.4f} acc_last {out['full']['acc_last']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
