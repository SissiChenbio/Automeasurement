"""Command-line entry point for aorta-seg."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .registry import (
    AUTO,
    MODALITIES,
    SUBSYSTEM_DATASETS,
    TASK_ALIASES,
    TASK_CHOICES,
    ModelLayout,
    RegistryError,
    resolve_layout,
    resolve_models_root,
    resolve_tasks,
)
from .runner import RunConfig, RunnerError, collect_inputs, run

logger = logging.getLogger("aorta_seg")


def _task_help() -> str:
    lines = ["all: run all 3 subsystems for the chosen modality"]
    alias_of = {v: k for k, v in TASK_ALIASES.items()}
    for name, datasets in SUBSYSTEM_DATASETS.items():
        lines.append(f"{name} (alias {alias_of[name]}): cta={datasets['cta']}, ncct={datasets['ncct']}")
    return "; ".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aorta-seg",
        description="Aortic multi-label segmentation with the pretrained nnU-Net v2 models (CTA / non-contrast CT).",
    )
    parser.add_argument("-i", "--input",
                        help="Input .nii.gz/.nii file or a directory of such files.")
    parser.add_argument("-o", "--output",
                        help="Output directory, or output file when one input + one subsystem and path ends with .nii.gz/.nii.")
    parser.add_argument("--modality", type=str.lower, choices=MODALITIES,
                        help="Image modality: cta or ncct. Required for inference; --check without it reports both.")
    parser.add_argument("-t", "--task", nargs="+", default=["all"], type=str.lower, choices=TASK_CHOICES,
                        metavar="TASK", help=_task_help())
    parser.add_argument("--models-root", default=None,
                        help="Folder holding the Dataset*_* model folders. Defaults to $AORTA_SEG_MODELS, "
                             "$nnUNet_results, $nnUNet_trained_models (if they hold these models), then segmentation/.")
    parser.add_argument("--folds", nargs="+", default=[AUTO],
                        help="Folds to ensemble, e.g. '0' or '0 1 2 3 4'; 'all' means fold_all. "
                             "Default: every fold_N found.")
    parser.add_argument("--checkpoint", default=AUTO,
                        help="Checkpoint file in each fold. Default: checkpoint_best.pth, then checkpoint_final.pth.")
    parser.add_argument("--gpus", default=None,
                        help='GPU ids, e.g. "0,1,2" or "1". Default: auto (up to 3 for multiple subsystems, 1 otherwise).')
    parser.add_argument("--step-size", type=float, default=0.5,
                        help="Sliding-window step size passed to nnUNetv2_predict (default: 0.5).")
    parser.add_argument("--disable-tta", action="store_true",
                        help="Disable test-time mirroring (faster, slightly less accurate).")
    parser.add_argument("--workers", type=int, default=3,
                        help="Preprocessing / export processes per subsystem (default: 3).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing outputs (default: skip).")
    parser.add_argument("--keep-tmp", action="store_true",
                        help="Keep the temporary working directory (nnU-Net logs).")
    parser.add_argument("--check", action="store_true",
                        help="Only report which models are ready; exit code 2 if any is missing.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def validate_folds(folds: Sequence[str]) -> list[str]:
    folds = [f.strip().lower() for f in folds if f.strip()]
    if folds in ([AUTO], ["all"]):
        return folds
    if not folds or not all(f.isdigit() for f in folds):
        raise RegistryError(f"--folds must be integers, 'all' or 'auto', got: {' '.join(folds)}")
    return list(dict.fromkeys(folds))


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def print_status(layouts: Sequence[ModelLayout]) -> None:
    header = f"{'subsystem':<19}{'modality':<9}{'dataset':<30}{'labels':>7}  weights"
    print(header)
    print("-" * len(header))
    for layout in layouts:
        state = (
            f"ready  fold {','.join(layout.folds)}  {layout.checkpoint}"
            if layout.ready else "MISSING"
        )
        labels = "" if layout.num_labels is None else str(layout.num_labels)
        print(f"{layout.subsystem:<19}{layout.modality:<9}{layout.dataset:<30}{labels:>7}  {state}")

    broken = [layout for layout in layouts if not layout.ready]
    if broken:
        print()
        for layout in broken:
            print(f"{layout.subsystem} / {layout.modality} ({layout.dataset})")
            for problem in layout.problems:
                print(f"  - {problem}")
        print("\nThe checkpoints are not part of this repository; see segmentation/README.md -> 'Weights from Zenodo'.")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)

    try:
        subsystems = resolve_tasks(args.task)
        folds = validate_folds(args.folds)
        models_root = resolve_models_root(args.models_root)
        modalities = [args.modality] if args.modality else list(MODALITIES)

        if args.check:
            layouts = [
                resolve_layout(s, m, models_root, folds, args.checkpoint)
                for m in modalities for s in subsystems
            ]
            print_status(layouts)
            return 0 if all(layout.ready for layout in layouts) else 2

        missing_args = [flag for flag, value in (("--input", args.input), ("--output", args.output),
                                                  ("--modality", args.modality)) if not value]
        if missing_args:
            raise RegistryError(f"{', '.join(missing_args)} required for inference (or use --check)")
        if args.workers < 1:
            raise RegistryError("--workers must be >= 1")

        layouts = [resolve_layout(s, args.modality, models_root, folds, args.checkpoint) for s in subsystems]
        broken = [layout for layout in layouts if not layout.ready]
        if broken:
            print_status(layouts)
            raise RegistryError(f"{len(broken)} model(s) not ready, nothing to run")

        inputs = collect_inputs(Path(args.input))
        logger.info("Input: %s (%d file(s))", Path(args.input).resolve(), len(inputs))

        cfg = RunConfig(
            inputs=inputs,
            output=Path(args.output),
            layouts=layouts,
            gpus=args.gpus,
            step_size=args.step_size,
            disable_tta=args.disable_tta,
            workers=args.workers,
            overwrite=args.overwrite,
            keep_tmp=args.keep_tmp,
        )
        return run(cfg)
    except (RegistryError, RunnerError) as exc:
        logger.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
