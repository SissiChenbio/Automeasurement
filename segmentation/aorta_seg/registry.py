"""Model registry: subsystem/modality -> nnU-Net dataset, and discovery of the Zenodo weights."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

TRAINER = "nnUNetTrainer"
PLANS = "nnUNetResEncUNetLPlans"
CONFIGURATION = "3d_fullres"
MODEL_SUBDIR = f"{TRAINER}__{PLANS}__{CONFIGURATION}"

MODALITIES: tuple[str, ...] = ("cta", "ncct")
AUTO = "auto"
# The Zenodo record ships checkpoint_best; checkpoint_final is the fallback for other archives.
CHECKPOINT_PREFERENCE: tuple[str, ...] = ("checkpoint_best.pth", "checkpoint_final.pth")
METADATA_FILES: tuple[str, ...] = ("dataset.json", "plans.json")
# 'weigths' was the spelling used in the first release of this folder.
WEIGHTS_DIRNAMES: tuple[str, ...] = ("weights", "weigths")
MODELS_ROOT_ENV_VARS: tuple[str, ...] = ("AORTA_SEG_MODELS", "nnUNet_results", "nnUNet_trained_models")

ALL_TASK = "all"

SUBSYSTEM_DATASETS: dict[str, dict[str, str]] = {
    "whole_aorta": {
        "cta": "Dataset630_CTAAnno",
        "ncct": "Dataset730_CTplainAnno",
    },
    "landingzone_aorta": {
        "cta": "Dataset640_CTAMytotalseg",
        "ncct": "Dataset740_CTplainMytotalseg",
    },
    "anatomical_aorta": {
        "cta": "Dataset650_CTAAnatmical",
        "ncct": "Dataset750_CTplainAnatmical",
    },
}

TASK_ALIASES: dict[str, str] = {
    "anno": "whole_aorta",
    "mytotalseg": "landingzone_aorta",
    "anatmical": "anatomical_aorta",
}

TASK_CHOICES: tuple[str, ...] = (ALL_TASK, *SUBSYSTEM_DATASETS, *TASK_ALIASES)

# segmentation/aorta_seg/registry.py -> segmentation/ (requires an editable install).
DEFAULT_MODELS_ROOT = Path(__file__).resolve().parents[1]


class RegistryError(Exception):
    """Raised for invalid tasks, missing model roots or incomplete model folders."""


@dataclass
class ModelLayout:
    """Where the files of one model live, and what is missing."""

    subsystem: str
    modality: str
    dataset: str
    dataset_dir: Path
    config_dir: Path | None = None
    metadata: dict[str, Path] = field(default_factory=dict)
    folds: tuple[str, ...] = ()
    checkpoint: str | None = None
    num_labels: int | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.problems


def resolve_tasks(tasks: Sequence[str]) -> list[str]:
    """Expand `all` and aliases into canonical subsystem names, preserving registry order."""
    selected: set[str] = set()
    for raw in tasks:
        token = raw.strip().lower()
        if token == ALL_TASK:
            selected.update(SUBSYSTEM_DATASETS)
        elif token in SUBSYSTEM_DATASETS:
            selected.add(token)
        elif token in TASK_ALIASES:
            selected.add(TASK_ALIASES[token])
        else:
            raise RegistryError(f"Unknown task '{raw}'. Valid choices: {', '.join(TASK_CHOICES)}")
    return [name for name in SUBSYSTEM_DATASETS if name in selected]


def _holds_models(root: Path) -> bool:
    datasets = {d for per_modality in SUBSYSTEM_DATASETS.values() for d in per_modality.values()}
    return any((root / name).is_dir() for name in datasets)


def resolve_models_root(cli_value: str | None) -> Path:
    """--models-root, then $AORTA_SEG_MODELS / $nnUNet_results / $nnUNet_trained_models, then segmentation/."""
    if cli_value:
        root = Path(cli_value).expanduser().resolve()
        if not root.is_dir():
            raise RegistryError(f"--models-root does not exist or is not a directory: {root}")
        logger.info("Model root (--models-root): %s", root)
        return root

    # A global nnUNet_results often points at unrelated datasets, so only accept roots holding ours.
    for env_key in MODELS_ROOT_ENV_VARS:
        value = os.environ.get(env_key, "").strip()
        if not value:
            continue
        root = Path(value).expanduser().resolve()
        if root.is_dir() and _holds_models(root):
            logger.info("Model root ($%s): %s", env_key, root)
            return root
        logger.debug("Ignoring $%s=%s (no aorta model folders)", env_key, root)

    if DEFAULT_MODELS_ROOT.is_dir() and _holds_models(DEFAULT_MODELS_ROOT):
        logger.info("Model root (repository): %s", DEFAULT_MODELS_ROOT)
        return DEFAULT_MODELS_ROOT

    raise RegistryError(
        "No model root found. Install with 'pip install -e segmentation/' from the repository, "
        f"or pass --models-root / set one of {', '.join(MODELS_ROOT_ENV_VARS)}."
    )


def _fold_dirs(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_dir() and p.name.startswith("fold_"))


def _find_config_dir(dataset_dir: Path) -> Path | None:
    """Locate the folder holding fold_*: nnU-Net results layout, or the repository's weights/ layout."""
    native = dataset_dir / MODEL_SUBDIR
    if _fold_dirs(native):
        return native

    for name in WEIGHTS_DIRNAMES:
        weights_dir = dataset_dir / name
        if not weights_dir.is_dir():
            continue
        nested = [d for d in sorted(weights_dir.iterdir()) if d.is_dir() and _fold_dirs(d)]
        exact = [d for d in nested if d.name.endswith(f"__{CONFIGURATION}")]
        if exact:
            return exact[0]
        if len(nested) == 1:
            return nested[0]
        if _fold_dirs(weights_dir):
            return weights_dir
    return None


def _select_folds(config_dir: Path, requested: Sequence[str]) -> tuple[tuple[str, ...], list[str]]:
    available = [d.name[len("fold_"):] for d in _fold_dirs(config_dir)]
    tokens = list(requested)
    if tokens == [AUTO]:
        numeric = sorted((f for f in available if f.isdigit()), key=int)
        if numeric:
            return tuple(numeric), []
        if "all" in available:
            return ("all",), []
        return (), [f"no fold_* folder in {config_dir}"]
    missing = [f for f in tokens if f not in available]
    if missing:
        return (), [f"fold(s) {', '.join(missing)} not in {config_dir} (available: {', '.join(available) or 'none'})"]
    return tuple(tokens), []


def _select_checkpoint(config_dir: Path, folds: Sequence[str], requested: str) -> str | None:
    def in_every_fold(name: str) -> bool:
        return all((config_dir / f"fold_{fold}" / name).is_file() for fold in folds)

    if requested != AUTO:
        return requested if in_every_fold(requested) else None
    return next((name for name in CHECKPOINT_PREFERENCE if in_every_fold(name)), None)


def resolve_layout(
    subsystem: str,
    modality: str,
    models_root: Path,
    folds: Sequence[str] = (AUTO,),
    checkpoint: str = AUTO,
) -> ModelLayout:
    """Inspect one model folder and record everything that is missing."""
    if modality not in MODALITIES:
        raise RegistryError(f"Unknown modality '{modality}'. Valid choices: {', '.join(MODALITIES)}")
    if subsystem not in SUBSYSTEM_DATASETS:
        raise RegistryError(f"Unknown subsystem '{subsystem}'")

    dataset = SUBSYSTEM_DATASETS[subsystem][modality]
    layout = ModelLayout(subsystem, modality, dataset, models_root / dataset)
    if not layout.dataset_dir.is_dir():
        layout.problems.append(f"model folder {layout.dataset_dir} does not exist")
        return layout

    config_dir = _find_config_dir(layout.dataset_dir)
    if config_dir is None:
        layout.problems.append(
            f"no checkpoints under {layout.dataset_dir} -- download the weights from Zenodo "
            f"and unpack them into {layout.dataset_dir / WEIGHTS_DIRNAMES[0]}/"
        )
        return layout
    layout.config_dir = config_dir

    for name in METADATA_FILES:
        found = next((d / name for d in (config_dir, layout.dataset_dir) if (d / name).is_file()), None)
        if found is None:
            layout.problems.append(f"missing {name} in {layout.dataset_dir}")
        else:
            layout.metadata[name] = found

    if "dataset.json" in layout.metadata:
        labels = json.loads(layout.metadata["dataset.json"].read_text(encoding="utf-8")).get("labels") or {}
        layout.num_labels = sum(1 for value in labels.values() if str(value) != "0")

    layout.folds, problems = _select_folds(config_dir, folds)
    layout.problems.extend(problems)
    if not layout.folds:
        return layout

    layout.checkpoint = _select_checkpoint(config_dir, layout.folds, checkpoint)
    if layout.checkpoint is None:
        wanted = " or ".join(CHECKPOINT_PREFERENCE) if checkpoint == AUTO else checkpoint
        layout.problems.append(
            f"{wanted} not present in every selected fold of {config_dir} (folds: {', '.join(layout.folds)})"
        )
    return layout
