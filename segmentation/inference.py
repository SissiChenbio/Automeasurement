"""inference.py

Run the nnU-Net v2 aortic segmentation models shipped in this folder on chest CT
volumes.

The models are organised by the **modality** (contrast) of the CT they were
trained on.  Each modality ships the same three prediction targets, so asking
for a modality runs (or reports) exactly those three models:

    modality  alias              dataset folder                  labels  target
    cta       cta-landingzone    Dataset630_CTAAnno                 23   landing zones + branches
    cta       cta-structure      Dataset640_CTAMytotalseg            8   aorta + 7 supra-aortic/iliac branches
    cta       cta-anatomical     Dataset650_CTAAnatmical             5   root/ascending/arch/descending/abdominal
    ncct      ncct-landingzone   Dataset730_CTplainAnno             23   (same, trained on non-contrast CT)
    ncct      ncct-structure     Dataset740_CTplainMytotalseg        8
    ncct      ncct-anatomical    Dataset750_CTplainAnatmical         5

Every model is a complete nnU-Net *dataset folder* (``dataset.json``,
``plans.json``) plus a ``weights/`` folder that is filled from Zenodo -- the
checkpoints are not stored in this repository (see ``README.md``).  All models
were trained on 124 cases and inference uses the ``checkpoint_best`` weights.

The script is a thin, explicit layer over ``nnUNetPredictor``: it finds the
checkpoints, stages the ``dataset.json``/``plans.json`` pair where nnU-Net
expects it and runs the sliding-window prediction.

Usage
-----
    python segmentation/inference.py                     # status of the default modality (cta)
    python segmentation/inference.py --modality ncct     # status of the non-contrast models
    python segmentation/inference.py --check             # all six, exit code 2 if incomplete

    python segmentation/inference.py --modality cta \
        --input scan.nii.gz --output preds/

    python segmentation/inference.py --modality ncct \
        --input dicom_series_dir/ --output preds/

    python segmentation/inference.py --model ncct-anatomical \
        --input scan.nii.gz --output preds/

Requirements: ``nnunetv2`` (v2.5 or newer, the plans files use the 2.5 schema),
``torch`` and ``SimpleITK``; see ``requirements.txt``.  ``--check`` and
``--help`` work without any of them installed.

Caveats
-------
Match the model to the input: the ``--modality cta`` models were trained on
contrast-enhanced chest CT, the ``--modality ncct`` models on non-contrast chest
CT.  The output is a label map only -- diameters and the ``Region`` table of the
measurement pipeline are computed downstream of the segmentation.
"""

import argparse
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

MODELS_DIR = Path(__file__).resolve().parent

# 'weigths' was the spelling used in the first release of this folder.
WEIGHTS_DIRNAMES = ("weights", "weigths")
DEFAULT_CONFIG = "3d_fullres"
# ``checkpoint_best`` is what the published weights ship with; ``checkpoint_final``
# is only the fallback for an older archive that has no best checkpoint.
CHECKPOINT_STEMS = ("checkpoint_best", "checkpoint_final")
CHECKPOINT_SUFFIXES = (".pth", ".pt", ".safetensors")
NIFTI_SUFFIX = ".nii.gz"
METADATA_FILES = ("dataset.json", "plans.json")


# ---------------------------------------------------------------------------
# model registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    """One nnU-Net dataset folder of this repository."""

    alias: str
    dataset: str
    modality: str
    target: str

    @property
    def root(self) -> Path:
        return MODELS_DIR / self.dataset

    @property
    def dataset_id(self) -> str:
        """``Dataset630_CTAAnno`` -> ``630``."""
        return self.dataset.split("_")[0].replace("Dataset", "")


MODELS: Tuple[ModelSpec, ...] = (
    ModelSpec("cta-landingzone", "Dataset630_CTAAnno", "cta", "landing zones + branches"),
    ModelSpec("cta-structure", "Dataset640_CTAMytotalseg", "cta", "aorta + branches"),
    ModelSpec("cta-anatomical", "Dataset650_CTAAnatmical", "cta", "aortic segments"),
    ModelSpec("ncct-landingzone", "Dataset730_CTplainAnno", "ncct", "landing zones + branches"),
    ModelSpec("ncct-structure", "Dataset740_CTplainMytotalseg", "ncct", "aorta + branches"),
    ModelSpec("ncct-anatomical", "Dataset750_CTplainAnatmical", "ncct", "aortic segments"),
)

# Each modality runs the same three targets, in this order.
MODALITY_DATASETS: Dict[str, Tuple[str, ...]] = {
    "cta": ("Dataset630_CTAAnno", "Dataset640_CTAMytotalseg", "Dataset650_CTAAnatmical"),
    "ncct": ("Dataset730_CTplainAnno", "Dataset740_CTplainMytotalseg", "Dataset750_CTplainAnatmical"),
}
MODALITY_CHOICES = ("cta", "ncct", "all")
DEFAULT_MODALITY = "cta"

MODALITY_ALIASES = {
    "cta": "cta",
    "contrast": "cta",
    "contrast-enhanced": "cta",
    "ncct": "ncct",
    "ct": "ncct",
    "plain": "ncct",
    "non-contrast": "ncct",
    "noncontrast": "ncct",
    "all": "all",
    "both": "all",
}


def normalize_modality(name: str) -> str:
    """Map ``cta`` / ``ncct`` (and a few synonyms) to the registry key."""
    key = (name or "").strip().lower().replace("_", "-")
    if key not in MODALITY_ALIASES:
        raise SystemExit(
            f"unknown modality {name!r}\nmodalities: cta, ncct (or 'all')")
    return MODALITY_ALIASES[key]


def specs_for_modality(modality: str) -> List[ModelSpec]:
    """The three models of one modality (or all six for ``--modality all``)."""
    modality = normalize_modality(modality)
    if modality == "all":
        return list(MODELS)
    wanted = MODALITY_DATASETS[modality]
    return [spec for spec in MODELS if spec.dataset in wanted]


def find_model(name: str) -> ModelSpec:
    """Resolve a model by alias, dataset folder name, 'Dataset630' or '630'."""
    key = name.strip().lower().replace("_", "-")
    # 'ct-anatomical' was the alias of 'ncct-anatomical' in the first release.
    if key.startswith("ct-"):
        key = "ncct-" + key[len("ct-"):]
    for spec in MODELS:
        accepted = {
            spec.alias,
            spec.dataset.lower(),
            spec.dataset.lower().split("_")[0],
            spec.dataset_id,
        }
        if key in accepted:
            return spec
    known = ", ".join(spec.alias for spec in MODELS)
    raise SystemExit(f"unknown model {name!r}\navailable models: {known}")


# ---------------------------------------------------------------------------
# layout: find the checkpoints, decide what nnU-Net has to be given
# ---------------------------------------------------------------------------

@dataclass
class ModelLayout:
    spec: ModelSpec
    config_dir: Optional[Path] = None
    folds: Tuple[str, ...] = ()
    checkpoint_name: Optional[str] = None
    labels: Dict[int, str] = field(default_factory=dict)
    num_training: Optional[int] = None
    problems: List[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.problems

    @property
    def weights_dir(self) -> Path:
        return self.spec.root / WEIGHTS_DIRNAMES[0]


def _rel(path: Path) -> str:
    for base in (MODELS_DIR.parent, MODELS_DIR):
        try:
            return path.relative_to(base).as_posix()
        except ValueError:
            continue
    return str(path)


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _labels_of(dataset_json: dict) -> Dict[int, str]:
    """``{'Zone 1': 3, 'background': 0}`` -> ``{3: 'Zone 1'}``."""
    labels = {}
    for name, value in (dataset_json.get("labels") or {}).items():
        try:
            label_id = int(value)
        except (TypeError, ValueError):
            continue
        if label_id != 0:
            labels[label_id] = name
    return labels


def _fold_dirs(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_dir() and p.name.startswith("fold_"))


def _checkpoints(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir()
                  if p.is_file() and p.name.endswith(CHECKPOINT_SUFFIXES))


def _find_config_dir(weights_dir: Path, config: str) -> Tuple[Optional[Path], List[str]]:
    """Locate the ``<trainer>__<plans>__<configuration>`` folder holding the folds.

    Accepts the native nnU-Net layout (``weights/<trainer>__<plans>__<config>/fold_*``)
    and the flat one (``weights/fold_*``), so a Zenodo archive can be unpacked
    either way.
    """
    nested = [d for d in weights_dir.iterdir() if d.is_dir() and _fold_dirs(d)]
    if nested:
        exact = [d for d in nested if d.name.endswith(f"__{config}")]
        if exact:
            return exact[0], []
        if len(nested) == 1:
            return nested[0], []
        found = ", ".join(d.name for d in nested)
        return None, [f"{len(nested)} configurations in {_rel(weights_dir)} ({found}) "
                      f"but none is '--config {config}'"]
    if _fold_dirs(weights_dir):
        return weights_dir, []
    return None, []


def _shared_checkpoint(fold_dirs: Sequence[Path], requested: Optional[str]) -> Optional[str]:
    """Return one checkpoint file name that exists in every fold folder."""
    if not fold_dirs:
        return None

    def present(name: str) -> bool:
        return all(any(p.name == name for p in _checkpoints(f)) for f in fold_dirs)

    if requested:
        return requested if present(requested) else None
    for stem in CHECKPOINT_STEMS:
        for suffix in CHECKPOINT_SUFFIXES:
            if present(stem + suffix):
                return stem + suffix
    for name in sorted({p.name for p in _checkpoints(fold_dirs[0])}):
        if present(name):
            return name
    return None


def resolve_layout(spec: ModelSpec, config: str = DEFAULT_CONFIG,
                   checkpoint: Optional[str] = None) -> ModelLayout:
    """Inspect one model folder and report everything that is missing."""
    layout = ModelLayout(spec=spec)
    root = spec.root
    if not root.is_dir():
        layout.problems.append(f"model folder {_rel(root)} does not exist")
        return layout

    dataset_json = root / "dataset.json"
    if dataset_json.is_file():
        info = _read_json(dataset_json)
        layout.labels = _labels_of(info)
        layout.num_training = info.get("numTraining")

    weights_dir = next((root / name for name in WEIGHTS_DIRNAMES if (root / name).is_dir()), None)
    if weights_dir is None:
        layout.problems.append(f"missing folder {_rel(root / WEIGHTS_DIRNAMES[0])}")
        return layout

    config_dir, problems = _find_config_dir(weights_dir, config)
    if config_dir is None:
        layout.problems.extend(problems)
        if not problems:
            layout.problems.append(
                f"no checkpoint under {_rel(weights_dir)} -- download the weights from Zenodo "
                f"(segmentation/README.md, section 2) and unpack them into {_rel(weights_dir)}/")
        return layout

    layout.config_dir = config_dir
    fold_dirs = _fold_dirs(config_dir)
    layout.folds = tuple(d.name[len("fold_"):] for d in fold_dirs)
    layout.checkpoint_name = _shared_checkpoint(fold_dirs, checkpoint)
    if layout.checkpoint_name is None:
        wanted = checkpoint or "/".join(stem + suffix for stem in CHECKPOINT_STEMS
                                        for suffix in (".pth", ".safetensors"))
        layout.problems.append(
            f"no common checkpoint ({wanted}) in every fold folder of {_rel(config_dir)}")
        return layout

    for name in METADATA_FILES:
        if not (root / name).is_file():
            layout.problems.append(f"missing {_rel(root / name)}")
    return layout


def stage_metadata(layout: ModelLayout) -> None:
    """nnU-Net reads dataset.json/plans.json from the config folder itself."""
    assert layout.config_dir is not None
    for name in METADATA_FILES:
        target = layout.config_dir / name
        if target.is_file():
            continue
        source = layout.spec.root / name
        shutil.copyfile(source, target)
        print(f"  prepared {_rel(target)} (copy of {_rel(source)})")


# ---------------------------------------------------------------------------
# status report
# ---------------------------------------------------------------------------

def print_status(layouts: Sequence[ModelLayout]) -> None:
    header = f"{'model':<18}{'dataset':<30}{'modality':<9}{'labels':>7}{'n':>6}  weights"
    print(header)
    print("-" * len(header))
    for layout in layouts:
        spec = layout.spec
        if layout.ready:
            folds = ",".join(layout.folds)
            state = f"ready  fold {folds}  {layout.checkpoint_name}"
        else:
            state = "MISSING"
        num = "" if layout.num_training is None else str(layout.num_training)
        print(f"{spec.alias:<18}{spec.dataset:<30}{spec.modality:<9}"
              f"{len(layout.labels):>7}{num:>6}  {state}")

    broken = [layout for layout in layouts if not layout.ready]
    if not broken:
        return
    print()
    for layout in broken:
        print(f"{layout.spec.alias} ({layout.spec.dataset})")
        for problem in layout.problems:
            print(f"  - {problem}")
    print()
    print("The checkpoints are not part of this repository. Download them from Zenodo and")
    print(f"unpack them into {_rel(MODELS_DIR)}/<dataset>/weights/"
          f"<trainer>__<plans>__{DEFAULT_CONFIG}/fold_*/")
    print("See segmentation/README.md -> 'Weights from Zenodo'.")


# ---------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------

def _import_runtime():
    try:
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise SystemExit(
            f"{error}\n\nnnU-Net is not installed. Inference needs\n"
            "    pip install -r segmentation/requirements.txt\n"
            "(nnunetv2 >= 2.5, torch, SimpleITK). '--check' works without it.") from error
    return torch, nnUNetPredictor


def _resolve_device(torch, name: str):
    name = (name or "auto").lower()
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _parse_folds(requested: Optional[Sequence[str]], available: Sequence[str]) -> tuple:
    if not requested:
        return ("all",) if "all" in available else tuple(int(f) for f in available if f.isdigit())
    if len(requested) == 1 and requested[0] == "all":
        return ("all",)
    missing = [f for f in requested if f not in available]
    if missing:
        raise SystemExit(f"fold(s) {missing} not found; available folds: {list(available) or 'none'}")
    return tuple(int(f) for f in requested if f.isdigit()) or ("all",)


def collect_inputs(path: Path, file_ending: str = NIFTI_SUFFIX) -> List[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise SystemExit(f"--input {path} does not exist")
    files = sorted(p for p in path.iterdir() if p.is_file() and p.name.endswith(file_ending))
    if not files:
        raise SystemExit(f"no {file_ending} files in {path}")
    return files


def output_name(name: str, file_ending: str = NIFTI_SUFFIX) -> str:
    """Drop the nnU-Net ``_0000`` channel suffix so predictions keep the case id."""
    stem = name[: -len(file_ending)] if name.endswith(file_ending) else name
    if len(stem) >= 5 and stem[-5] == "_" and stem[-4:].isdigit():
        stem = stem[:-5]
    return stem + file_ending


def run_prediction(layout: ModelLayout, inputs: Sequence[Path], output_dir: Path,
                   args: argparse.Namespace) -> List[Path]:
    torch, nnunet_predictor = _import_runtime()
    device = _resolve_device(torch, args.device)
    folds = _parse_folds(args.folds, layout.folds)

    stage_metadata(layout)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / output_name(path.name) for path in inputs]
    if any(out.resolve() == src.resolve() for out, src in zip(outputs, inputs)):
        raise SystemExit("--output must not be the --input folder (it would overwrite the CTs)")

    print(f"\n{layout.spec.alias}: {layout.spec.dataset} | folds {list(folds)} | "
          f"{layout.checkpoint_name} | {device.type}")
    print(f"  {len(inputs)} input case(s) -> {_rel(output_dir)}")

    predictor = nnunet_predictor(
        tile_step_size=args.tile_step_size,
        use_gaussian=not args.no_gaussian,
        use_mirroring=not args.no_mirroring,
        perform_everything_on_device=device.type == "cuda",
        device=device,
        verbose=args.verbose,
        verbose_preprocessing=args.verbose,
        allow_tqdm=not args.no_progress,
    )
    predictor.initialize_from_trained_model_folder(
        str(layout.config_dir),
        use_folds=folds,
        checkpoint_name=layout.checkpoint_name,
    )
    predictor.predict_from_files(
        [[str(path)] for path in inputs],
        [str(path) for path in outputs],
        save_probabilities=args.save_probabilities,
        overwrite=args.overwrite,
        num_processes_preprocessing=args.workers,
        num_processes_segmentation_export=args.workers,
        folder_with_segs_from_prev_stage=None,
        num_parts=1,
        part_id=0,
    )
    return outputs


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the nnU-Net aortic segmentation models of this folder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Model aliases: " + ", ".join(spec.alias for spec in MODELS),
    )
    parser.add_argument("--model", action="append",
                        help="model alias, dataset folder name or dataset id (repeatable); "
                             "overrides --modality")
    parser.add_argument("--modality", default=DEFAULT_MODALITY,
                        choices=MODALITY_CHOICES,
                        help="which contrast to use: cta (default), ncct or all")
    parser.add_argument("--input", help="a .nii.gz volume or a folder of them")
    parser.add_argument("--output", default="segmentation_predictions",
                        help="output folder (default: %(default)s)")
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="nnU-Net configuration to run (default: %(default)s)")
    parser.add_argument("--folds", nargs="+",
                        help="folds to ensemble, e.g. '0 1' or 'all' (default: all available)")
    parser.add_argument("--checkpoint", default=None,
                        help="checkpoint file name (default: checkpoint_best, then checkpoint_final)")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1 (default: %(default)s)")
    parser.add_argument("--tile-step-size", type=float, default=0.5,
                        help="sliding-window overlap (default: %(default)s)")
    parser.add_argument("--no-mirroring", action="store_true", help="disable test-time mirroring (TTA)")
    parser.add_argument("--no-gaussian", action="store_true", help="unweighted sliding window")
    parser.add_argument("--save-probabilities", action="store_true",
                        help="also write softmax probabilities (.npz)")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing predictions")
    parser.add_argument("--workers", type=int, default=2,
                        help="preprocessing/export worker processes (default: %(default)s)")
    parser.add_argument("--check", action="store_true", help="only report the model status")
    parser.add_argument("--no-progress", action="store_true", help="hide the nnU-Net progress bar")
    parser.add_argument("--verbose", action="store_true", help="verbose nnU-Net logging")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.model:
        specs = [find_model(name) for name in args.model]
    else:
        specs = specs_for_modality(args.modality)

    layouts = [resolve_layout(spec, args.config, args.checkpoint) for spec in specs]
    print_status(layouts)

    if args.check or not args.input:
        if args.check and not all(layout.ready for layout in layouts):
            return 2
        return 0

    broken = [layout for layout in layouts if not layout.ready]
    if broken:
        raise SystemExit(f"{len(broken)} model(s) without weights, nothing to run")

    input_path = Path(args.input).expanduser()
    output_dir = Path(args.output).expanduser()
    for layout in layouts:
        file_ending = ".nii.gz"
        dataset_json = layout.spec.root / "dataset.json"
        if dataset_json.is_file():
            file_ending = _read_json(dataset_json).get("file_ending", file_ending)
        inputs = collect_inputs(input_path, file_ending)
        run_prediction(layout, inputs, output_dir, args)

    print("\ndone")
    return 0


if __name__ == "__main__":
    sys.exit(main())
