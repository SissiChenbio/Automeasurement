"""Input staging, GPU scheduling, nnUNetv2_predict execution and output restoration."""

from __future__ import annotations

import gzip
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .registry import CONFIGURATION, MODEL_SUBDIR, PLANS, TRAINER, ModelLayout

logger = logging.getLogger(__name__)

NII_SUFFIXES: tuple[str, ...] = (".nii.gz", ".nii")
CHANNEL_SUFFIX = re.compile(r"_\d{4}$")
PREDICT_ENV_OVERRIDE = "AORTA_SEG_NNUNET_PREDICT"


class RunnerError(Exception):
    """Raised for invalid inputs/outputs, GPU selection or missing executables."""


@dataclass
class RunConfig:
    inputs: list[Path]
    output: Path
    layouts: list[ModelLayout]
    gpus: str | None = None
    step_size: float = 0.5
    disable_tta: bool = False
    workers: int = 3
    overwrite: bool = False
    keep_tmp: bool = False


@dataclass
class CaseTarget:
    case_id: str
    source: Path
    destination: Path


@dataclass
class SubsystemJob:
    layout: ModelLayout
    cases: list[CaseTarget] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.layout.subsystem


@dataclass
class SubsystemResult:
    subsystem: str
    ok: bool
    message: str
    outputs: list[Path] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Inputs / outputs
# ---------------------------------------------------------------------------

def is_nifti(path: Path) -> bool:
    return path.name.lower().endswith(NII_SUFFIXES)


def nii_stem(path: Path) -> str:
    name = path.name
    for suffix in NII_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def case_name(path: Path) -> str:
    """``scan97_image_0000.nii.gz`` -> ``scan97_image`` (drops the nnU-Net channel suffix)."""
    return CHANNEL_SUFFIX.sub("", nii_stem(path))


def collect_inputs(input_path: Path) -> list[Path]:
    """Return a single NIfTI file or all NIfTI files directly inside a directory."""
    input_path = input_path.expanduser().resolve()
    if input_path.is_file():
        if not is_nifti(input_path):
            raise RunnerError(f"Input file must be .nii.gz or .nii: {input_path}")
        return [input_path]
    if input_path.is_dir():
        files = sorted(p for p in input_path.iterdir() if p.is_file() and is_nifti(p))
        if not files:
            raise RunnerError(f"No .nii.gz/.nii files found in directory: {input_path}")
        names = [case_name(p) for p in files]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise RunnerError(f"Several inputs map to the same case name: {', '.join(duplicates)}")
        return files
    raise RunnerError(f"Input path does not exist: {input_path}")


def plan_outputs(inputs: list[Path], subsystems: list[str], output: Path) -> dict[tuple[str, Path], Path]:
    """Map every (subsystem, input) pair to its destination file."""
    output = output.expanduser().resolve()
    if len(inputs) == 1 and len(subsystems) == 1 and output.name.lower().endswith(NII_SUFFIXES):
        logger.info("Output mode: single file -> %s", output)
        return {(subsystems[0], inputs[0]): output}

    if output.exists() and not output.is_dir():
        raise RunnerError(f"--output must be a directory for this run, but a file exists: {output}")
    sources = {src.parent.resolve() for src in inputs}
    if output in sources:
        raise RunnerError("--output must not be the input folder")
    logger.info("Output mode: directory -> %s", output)
    return {
        (subsystem, src): output / f"{case_name(src)}_{subsystem}.nii.gz"
        for subsystem in subsystems
        for src in inputs
    }


# ---------------------------------------------------------------------------
# GPU scheduling
# ---------------------------------------------------------------------------

def detect_available_gpus() -> list[str]:
    """List usable GPU ids, honouring an existing CUDA_VISIBLE_DEVICES."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        ids = [x.strip() for x in visible.split(",") if x.strip()]
        ids = [] if ids in ([], ["-1"]) else ids
        logger.info("GPUs from CUDA_VISIBLE_DEVICES: %s", ids or "none")
        return ids

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True,
        )
        ids = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        logger.info("GPUs from nvidia-smi: %s", ids or "none")
        return ids
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi unavailable: %s", exc)

    try:
        import torch  # type: ignore

        ids = [str(i) for i in range(torch.cuda.device_count())]
        logger.info("GPUs from torch: %s", ids or "none")
        return ids
    except Exception as exc:  # noqa: BLE001
        logger.debug("torch GPU detection failed: %s", exc)

    logger.info("No GPU detected")
    return []


def assign_gpus(requested: str | None, num_tasks: int, available: list[str]) -> list[str]:
    """Return GPU ids to use; an empty list means CPU."""
    if requested:
        ids = list(dict.fromkeys(x.strip() for x in requested.split(",") if x.strip()))
        if not ids:
            raise RunnerError(f"Invalid --gpus value: '{requested}'")
        if not available:
            raise RunnerError(f"--gpus {requested} requested but no GPU is available")
        invalid = [x for x in ids if x not in available]
        if invalid:
            raise RunnerError(f"Invalid GPU id(s) {invalid}; available: {available}")
        return ids

    if not available:
        return []
    if num_tasks > 1:
        return available[: min(3, len(available), num_tasks)]
    return [available[0]]


# ---------------------------------------------------------------------------
# Staging
# ---------------------------------------------------------------------------

def _link_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.symlink_to(src)
        return
    except OSError:
        pass
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_inputs(inputs: list[Path], staged_dir: Path) -> dict[Path, str]:
    """Write inputs as <case_id>_0000.nii.gz and return source -> case_id."""
    staged_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[Path, str] = {}
    for idx, src in enumerate(inputs):
        case_id = f"case_{idx:04d}"
        dst = staged_dir / f"{case_id}_0000.nii.gz"
        if src.name.lower().endswith(".nii.gz"):
            _link_file(src, dst)
        else:
            with src.open("rb") as fin, gzip.open(dst, "wb", compresslevel=1) as fout:
                shutil.copyfileobj(fin, fout)
        mapping[src] = case_id
        logger.debug("Staged %s -> %s", src, dst.name)
    logger.info("Staged %d input(s) in %s", len(mapping), staged_dir)
    return mapping


def stage_model(layout: ModelLayout, results_root: Path) -> Path:
    """Expose one model in the nnU-Net results layout without touching the unpacked weights."""
    assert layout.config_dir is not None and layout.checkpoint is not None
    model_dir = results_root / layout.dataset / MODEL_SUBDIR
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, src in layout.metadata.items():
        _link_file(src, model_dir / name)
    for fold in layout.folds:
        src = layout.config_dir / f"fold_{fold}" / layout.checkpoint
        _link_file(src, model_dir / f"fold_{fold}" / layout.checkpoint)
    logger.debug("[%s] staged model %s -> %s", layout.subsystem, layout.config_dir, model_dir)
    return model_dir


# ---------------------------------------------------------------------------
# Output restoration
# ---------------------------------------------------------------------------

def write_output(prediction: Path, reference: Path, destination: Path) -> None:
    """Save the label map with the reference image's affine/header, keeping original labels."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        import nibabel as nib
        import numpy as np
    except ImportError:
        logger.warning("nibabel not installed; copying nnUNet output without header restoration")
        _copy_prediction(prediction, destination)
        return

    ref = nib.load(str(reference))
    seg = nib.load(str(prediction))
    data = np.asanyarray(seg.dataobj)
    if data.shape != ref.shape[:3]:
        logger.warning(
            "Shape mismatch for %s (pred %s vs ref %s); writing nnUNet geometry as-is",
            reference.name, data.shape, ref.shape,
        )
        _copy_prediction(prediction, destination)
        return

    dtype = np.uint8 if data.size == 0 or int(data.max()) < 256 else np.uint16
    header = ref.header.copy()
    header.set_data_dtype(dtype)
    header.set_slope_inter(1, 0)
    img = ref.__class__(data.astype(dtype), ref.affine, header)
    nib.save(img, str(destination))


def _copy_prediction(prediction: Path, destination: Path) -> None:
    if destination.name.lower().endswith(".nii.gz"):
        shutil.copy2(prediction, destination)
    else:
        with gzip.open(prediction, "rb") as fin, destination.open("wb") as fout:
            shutil.copyfileobj(fin, fout)


# ---------------------------------------------------------------------------
# nnUNet execution
# ---------------------------------------------------------------------------

def find_predict_command() -> list[str]:
    override = os.environ.get(PREDICT_ENV_OVERRIDE)
    if override:
        return [override]
    sibling = Path(sys.executable).parent / "nnUNetv2_predict"
    if sibling.is_file():
        return [str(sibling)]
    found = shutil.which("nnUNetv2_predict")
    if found:
        return [found]
    try:
        import nnunetv2.inference.predict_from_raw_data  # noqa: F401
    except ImportError as exc:
        raise RunnerError(
            "nnUNetv2_predict not found. Install nnunetv2 in this environment "
            f"or set ${PREDICT_ENV_OVERRIDE} to its path."
        ) from exc
    return [
        sys.executable, "-c",
        "from nnunetv2.inference.predict_from_raw_data import predict_entry_point; predict_entry_point()",
    ]


def build_predict_command(
    predict_cmd: list[str], layout: ModelLayout, in_dir: Path, out_dir: Path, device: str, cfg: RunConfig,
) -> list[str]:
    cmd = [
        *predict_cmd,
        "-i", str(in_dir),
        "-o", str(out_dir),
        "-d", layout.dataset,
        "-tr", TRAINER,
        "-c", CONFIGURATION,
        "-p", PLANS,
        "-f", *layout.folds,
        "-chk", str(layout.checkpoint),
        "-step_size", str(cfg.step_size),
        "-npp", str(cfg.workers),
        "-nps", str(cfg.workers),
        "-device", device,
    ]
    if cfg.disable_tta:
        cmd.append("--disable_tta")
    return cmd


def run_subsystem(
    job: SubsystemJob, gpu: str | None, cfg: RunConfig,
    staged_dir: Path, tmp_root: Path, predict_cmd: list[str],
) -> SubsystemResult:
    name = job.name
    work = tmp_root / name
    in_dir, out_dir = work / "input", work / "output"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    for case in job.cases:
        _link_file(staged_dir / f"{case.case_id}_0000.nii.gz", in_dir / f"{case.case_id}_0000.nii.gz")

    results_root = tmp_root / "nnUNet_results"
    env = os.environ.copy()
    env["nnUNet_results"] = str(results_root)
    env.setdefault("nnUNet_raw", str(tmp_root / "nnUNet_raw"))
    env.setdefault("nnUNet_preprocessed", str(tmp_root / "nnUNet_preprocessed"))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
        device = "cuda"
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        device = "cpu"

    cmd = build_predict_command(predict_cmd, job.layout, in_dir, out_dir, device, cfg)
    log_file = work / "predict.log"
    logger.info(
        "[%s] start on %s (%d case(s)); log: %s",
        name, f"GPU {gpu}" if gpu is not None else "CPU", len(job.cases), log_file,
    )
    logger.info("[%s] CUDA_VISIBLE_DEVICES=%s nnUNet_results=%s", name, env["CUDA_VISIBLE_DEVICES"], results_root)
    logger.info("[%s] cmd: %s", name, " ".join(cmd))

    try:
        with log_file.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                text = line.rstrip()
                if text:
                    logger.info("[%s] %s", name, text)
            returncode = proc.wait()
    except OSError as exc:
        return SubsystemResult(name, False, f"failed to launch nnUNetv2_predict: {exc}")

    if returncode != 0:
        return SubsystemResult(name, False, f"nnUNetv2_predict exited with code {returncode}; see {log_file}")

    outputs: list[Path] = []
    missing: list[str] = []
    for case in job.cases:
        pred = out_dir / f"{case.case_id}.nii.gz"
        if not pred.is_file():
            missing.append(case.source.name)
            continue
        try:
            write_output(pred, case.source, case.destination)
        except Exception as exc:  # noqa: BLE001
            logger.error("[%s] failed to write %s: %s", name, case.destination, exc)
            missing.append(case.source.name)
            continue
        outputs.append(case.destination)
        logger.info("[%s] saved %s", name, case.destination)

    if missing:
        return SubsystemResult(name, False, f"no output for: {', '.join(missing)}; see {log_file}", outputs)
    return SubsystemResult(name, True, f"{len(outputs)} file(s) written", outputs)


def execute_jobs(
    jobs: list[SubsystemJob], gpus: list[str], cfg: RunConfig,
    staged_dir: Path, tmp_root: Path, predict_cmd: list[str],
) -> list[SubsystemResult]:
    """Run each subsystem in its own nnUNetv2_predict process, one process per GPU at a time."""
    if not gpus:
        return [run_subsystem(job, None, cfg, staged_dir, tmp_root, predict_cmd) for job in jobs]

    gpu_pool: queue.Queue[str] = queue.Queue()
    for gpu in gpus:
        gpu_pool.put(gpu)

    def worker(job: SubsystemJob) -> SubsystemResult:
        gpu = gpu_pool.get()
        try:
            return run_subsystem(job, gpu, cfg, staged_dir, tmp_root, predict_cmd)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s] unexpected error", job.name)
            return SubsystemResult(job.name, False, f"unexpected error: {exc}")
        finally:
            gpu_pool.put(gpu)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        return list(pool.map(worker, jobs))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run(cfg: RunConfig) -> int:
    subsystems = [layout.subsystem for layout in cfg.layouts]
    logger.info("Subsystems: %s | inputs: %d", ", ".join(subsystems), len(cfg.inputs))
    for layout in cfg.layouts:
        logger.info(
            "[%s] %s | %s | folds %s | %s",
            layout.subsystem, layout.dataset, layout.config_dir, " ".join(layout.folds), layout.checkpoint,
        )

    plan = plan_outputs(cfg.inputs, subsystems, cfg.output)

    pending: dict[str, list[tuple[Path, Path]]] = {s: [] for s in subsystems}
    for (subsystem, src), dst in plan.items():
        if dst.exists() and not cfg.overwrite:
            logger.info("[%s] skip existing %s (use --overwrite to replace)", subsystem, dst)
            continue
        pending[subsystem].append((src, dst))

    active = [layout for layout in cfg.layouts if pending[layout.subsystem]]
    if not active:
        logger.info("All outputs already exist; nothing to do")
        return 0

    predict_cmd = find_predict_command()
    logger.info("nnUNetv2_predict: %s", " ".join(predict_cmd))

    gpus = assign_gpus(cfg.gpus, len(active), detect_available_gpus())
    logger.info("Device assignment: %s", f"GPU {', '.join(gpus)}" if gpus else "CPU")

    tmp_root = Path(tempfile.mkdtemp(prefix="aorta_seg_"))
    logger.info("Temporary directory: %s", tmp_root)
    try:
        for layout in active:
            stage_model(layout, tmp_root / "nnUNet_results")
        needed = sorted({src for layout in active for src, _ in pending[layout.subsystem]})
        case_ids = stage_inputs(needed, tmp_root / "staged")

        jobs = [
            SubsystemJob(
                layout=layout,
                cases=[CaseTarget(case_ids[src], src, dst) for src, dst in pending[layout.subsystem]],
            )
            for layout in active
        ]
        for job in jobs:
            logger.info("[%s] queued %d case(s) with %s", job.name, len(job.cases), job.layout.dataset)

        results = execute_jobs(jobs, gpus, cfg, tmp_root / "staged", tmp_root, predict_cmd)
    finally:
        if cfg.keep_tmp:
            logger.info("Keeping temporary directory: %s", tmp_root)
        else:
            shutil.rmtree(tmp_root, ignore_errors=True)
            logger.debug("Removed temporary directory %s", tmp_root)

    failed = [r for r in results if not r.ok]
    for r in results:
        log = logger.info if r.ok else logger.error
        log("[%s] %s: %s", r.subsystem, "OK" if r.ok else "FAILED", r.message)
    if failed and not cfg.keep_tmp:
        logger.error("Re-run with --keep-tmp to keep nnUNet logs for debugging")
    return 1 if failed else 0
