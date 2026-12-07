# Segmentation models

Six nnU-Net v2 models that turn a chest CT into the aortic regions the measurement
pipeline of this repository expects (`root`, `ascending`, `arch`, `descending`,
`abdominal`, `Zone 1`…`Zone 9`, …). Three prediction targets, each trained on
contrast-enhanced CT (CTA) and on non-contrast CT:

| `aorta-seg` task (alias) | `--modality` | dataset folder | target | labels | training cases |
|---|---|---|---|---|---|
| `whole_aorta` (`anno`) | `cta` | `Dataset630_CTAAnno` | landing zones + branches | 23 | 124 |
| `landingzone_aorta` (`mytotalseg`) | `cta` | `Dataset640_CTAMytotalseg` | aorta + 7 branches | 8 | 124 |
| `anatomical_aorta` (`anatmical`) | `cta` | `Dataset650_CTAAnatmical` | aortic segments | 5 | 124 |
| `whole_aorta` (`anno`) | `ncct` | `Dataset730_CTplainAnno` | landing zones + branches | 23 | 124 |
| `landingzone_aorta` (`mytotalseg`) | `ncct` | `Dataset740_CTplainMytotalseg` | aorta + 7 branches | 8 | 124 |
| `anatomical_aorta` (`anatmical`) | `ncct` | `Dataset750_CTplainAnatmical` | aortic segments | 5 | 124 |

`Dataset630_*` and `Dataset730_*` (resp. `…640`/`…740`, `…650`/`…750`) share the same
label definition and differ only in the contrast of the CTs they were trained on. All
six use the nnU-Net `nnUNetResEncUNetLPlans` (ResEnc-L) configuration `3d_fullres`
with 1 mm isotropic resampling.

The `*Anno` models carry the manually annotated Zone/branch labels, the `*Mytotalseg`
models the vessel-structure labels and the `*Anatmical` models the five aortic
segments. Zone/branch labels and aortic segments together cover the `Region` values of
`samples_exceeding_thresholds_INSPECT.csv` (see the repository README, §3.1).

---

## 1. Folder layout

```
segmentation/
  pyproject.toml                  `pip install -e segmentation/` -> the `aorta-seg` command (see §4)
  aorta_seg/                      the inference wrapper (registry, GPU scheduling, nnUNetv2_predict)
  inference.py                    same CLI without installing: `python segmentation/inference.py ...`
  requirements.txt                inference dependencies (nnU-Net, torch, SimpleITK, nibabel)
  assets/label_overview.png       the three label sets (see §3)
  Dataset630_CTAAnno/
    dataset.json                  label names, channel names, file ending
    plans.json                    nnU-Net plans (patch size, spacing, architecture)
    weights/README.md             pointer to Zenodo (§2)
    nnUNetTrainer__…__3d_fullres/ <- unpack the Zenodo archive here (see §2)
  Dataset640_CTAMytotalseg/  Dataset650_CTAAnatmical/
  Dataset730_CTplainAnno/    Dataset740_CTplainMytotalseg/    Dataset750_CTplainAnatmical/
```

Only metadata is stored in git. The checkpoints (≈ 0.2–1 GB each) are published on
Zenodo and discovered automatically by `aorta-seg` once unpacked under `segmentation/`.

---

## 2. Weights from Zenodo

All six models are published as one Zenodo record
([DOI `10.5281/zenodo.24916910`](https://doi.org/10.5281/zenodo.24916910),
CC BY 4.0). This is the only section of the repository that carries the id; the six
`weights/README.md` files just link here.

```
https://zenodo.org/records/24916910
https://doi.org/10.5281/zenodo.24916910
```

### 2.1 Access

The record is under **embargo until 2027-05-01** while the manuscript is under review:
the landing page, the DOI and the license are public; the checkpoints themselves are not
downloadable yet. Until then, open the record and use **Request access**, saying who you
are and what you intend to use the models for; approved requests receive a personal,
time-limited download link. Peer reviewers can use the same request form, or the
anonymous share link carried in the submitted manuscript if one was provided.

On 2027-05-01 the embargo lifts automatically and the files become open access. The DOI
does not change.

### 2.2 Download and unpack

After the embargo, fetch everything from the command line:

```bash
pip install zenodo_get
mkdir -p /tmp/aorta_weights
zenodo_get 24916910 -o /tmp/aorta_weights        # lists + downloads the files
```

While the embargo is still in force, `zenodo_get` and plain `wget` get an HTTP 403 —
use the links from your approved request (or the reviewer share link) in a browser and
save the archives into `/tmp/aorta_weights` instead.

Either way, unpack the per-model archives into `segmentation/`. The Zenodo record ships
one `.tar` per dataset in the native nnU-Net results layout:

```bash
# one archive per model -> Dataset*/nnUNetTrainer__…__3d_fullres/fold_*/…
tar -xf /tmp/aorta_weights/Dataset630_CTAAnno.tar        -C segmentation/
tar -xf /tmp/aorta_weights/Dataset640_CTAMytotalseg.tar  -C segmentation/
tar -xf /tmp/aorta_weights/Dataset650_CTAAnatmical.tar   -C segmentation/
tar -xf /tmp/aorta_weights/Dataset730_CTplainAnno.tar    -C segmentation/
tar -xf /tmp/aorta_weights/Dataset740_CTplainMytotalseg.tar -C segmentation/
tar -xf /tmp/aorta_weights/Dataset750_CTplainAnatmical.tar  -C segmentation/
```

(If your download is `.zip` instead of `.tar`, use `unzip -o ARCHIVE -d segmentation/`.)
The archives land next to the `dataset.json` / `plans.json` already in git:

```
Dataset630_CTAAnno/
├── dataset.json                    (already in the repository)
├── plans.json                      (already in the repository)
├── weights/README.md               (already in the repository)
└── nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/
    ├── dataset.json
    ├── plans.json
    └── fold_0/
        └── checkpoint_final.pth
```

`aorta-seg` also accepts the older layout with the trainer folder under `weights/`, or a
flat `weights/fold_0/…`. The Zenodo archives ship `checkpoint_final.pth` (five folds);
if an archive instead has `checkpoint_best.pth`, that is preferred. The unpacked folders
are never modified: at run time `aorta-seg` links the configs and checkpoints into a
temporary nnU-Net results folder.

Check the result:

```bash
aorta-seg --check      # all six models, exit code 2 while something is missing
```

```
subsystem          modality dataset                        labels  weights
--------------------------------------------------------------------------
whole_aorta        cta      Dataset630_CTAAnno                 23  ready  fold 0  checkpoint_final.pth
...
```

---

## 3. Labels

![The three label sets: vessel structure (left), landing zones and branches (middle), aortic segments (right)](assets/label_overview.png)

The three panels are the three prediction targets: the whole-aorta vessel structure
(`*Mytotalseg`), the landing zones with their branch vessels (`*Anno`) and the five
anatomical aortic segments (`*Anatmical`). The figure shows the annotation names; the
tables below give the integer ids the models emit.

### `*Anno` — landing zones, 23 labels (`whole_aorta`)

| id | label | id | label |
|---|---|---|---|
| 1 | Zone 0 | 13 | SMA |
| 2 | Innominate | 14 | Zone 8 |
| 3 | Zone 1 | 15 | Right Renal Artery |
| 4 | Left Common Carotid | 16 | Left Renal Artery |
| 5 | Zone 2 | 17 | Zone 9 |
| 6 | Left Subclavian Artery | 18 | Zone 10 R (Right Common Iliac Artery) |
| 7 | Zone 3 | 19 | Zone 10 L (Left Common Iliac Artery) |
| 8 | Zone 4 | 20 | Right Internal Iliac Artery |
| 9 | Zone 5 | 21 | Left Internal Iliac Artery |
| 10 | Zone 6 | 22 | Zone 11 R (Right External Iliac Artery) |
| 11 | Celiac Artery | 23 | Zone 11 L (Left External Iliac Artery) |
| 12 | Zone 7 | | |

### `*Mytotalseg` — vessel structure, 8 labels (`landingzone_aorta`)

| id | label | id | label |
|---|---|---|---|
| 1 | Aorta | 5 | Common Carotid Artery Right |
| 2 | Brachiocephalic Trunk | 6 | Common Carotid Artery Left |
| 3 | Subclavian Artery Right | 7 | Iliac Artery Left |
| 4 | Subclavian Artery Left | 8 | Iliac Artery Right |

### `*Anatmical` — aortic segments, 5 labels (`anatomical_aorta`)

| id | label |
|---|---|
| 1 | root |
| 2 | ascending |
| 3 | arch |
| 4 | descending |
| 5 | abdominal |

The `dataset.json` of each folder is the authoritative source; `aorta-seg --check`
reports the label count from there.

---

## 4. Running inference

Inference goes through **`aorta-seg`**, a small command-line wrapper around
`nnUNetv2_predict` that lives in this folder (`aorta_seg/`). It finds the unpacked
Zenodo weights, runs every requested model in its own process (one GPU each), and writes
one label map per model.

### 4.1 Environment

nnU-Net v2 does not support Python 3.13, so use a dedicated environment with Python
3.10–3.12 for the segmentation step (the tabular analysis in the repository root only
needs `requirements.txt`). Install this folder in editable mode — that pulls in
nnU-Net, torch, SimpleITK and nibabel and registers the `aorta-seg` command:

```bash
python -m venv .venv-seg && . .venv-seg/bin/activate      # Windows: .venv-seg\Scripts\activate
pip install --upgrade pip                                 # editable installs need pip >= 21.3
pip install -e segmentation/
```

Keep it editable (`-e`): `aorta-seg` looks for the weights in this `segmentation/`
folder. Without installing, `python segmentation/inference.py` takes the same options.

### 4.2 Commands

```bash
# which models have weights (all six; or one contrast with --modality)
aorta-seg --check
aorta-seg --check --modality ncct

# all three models of one contrast on one CT
aorta-seg -i scan97_image_0000.nii.gz -o /tmp/aorta_seg_ncct_test \
  --modality ncct -t all

# expected outputs:
#   /tmp/aorta_seg_ncct_test/scan97_image_0000_whole_aorta.nii.gz
#   /tmp/aorta_seg_ncct_test/scan97_image_0000_landingzone_aorta.nii.gz
#   /tmp/aorta_seg_ncct_test/scan97_image_0000_anatomical_aorta.nii.gz

# same for CTA
aorta-seg -i scan.nii.gz -o preds/ --modality cta -t all

# a folder of CTs, two of the three models
aorta-seg -i ct_folder/ -o preds/ --modality ncct -t whole_aorta anatomical_aorta

# one CT, one model, written to an explicit file
aorta-seg -i scan.nii.gz -o preds/scan_segments.nii.gz \
  --modality cta -t anatomical_aorta

# quick look: one fold only, GPU 0
aorta-seg -i scan97_image_0000.nii.gz -o /tmp/aorta_seg_ncct_test \
  --modality ncct -t all --folds 0 --gpus 0
```

Weights are found automatically under `segmentation/` (or `$AORTA_SEG_MODELS` /
`$nnUNet_results` / `$nnUNet_trained_models` if set). Override with `--models-root`.

| flag | meaning |
|---|---|
| `-i`, `--input` | a `.nii.gz` / `.nii` volume or a folder of them |
| `-o`, `--output` | output folder (never the input folder); a `.nii.gz` path is taken as the output file when there is exactly one input and one task |
| `--modality` | `cta` or `ncct`; required for inference |
| `-t`, `--task` | `all` (default), `whole_aorta` / `anno`, `landingzone_aorta` / `mytotalseg`, `anatomical_aorta` / `anatmical`; several allowed |
| `--folds` | default: every `fold_N` found; or `0`, `0 1 2 3 4`; `all` means a `fold_all` folder |
| `--checkpoint` | default: `checkpoint_best.pth`, then `checkpoint_final.pth` (Zenodo ships `final`) |
| `--gpus` | e.g. `0` or `0,1,2`; default: up to 3 GPUs when several tasks run, 1 GPU for a single task, CPU if none |
| `--step-size` | sliding-window step size, default `0.5` |
| `--disable-tta` | disable test-time mirroring (faster, slightly less accurate) |
| `--workers` | preprocessing / export processes per model, default `3` |
| `--overwrite` | recompute outputs that already exist (default: skip them) |
| `--keep-tmp` | keep the temporary folder with the nnU-Net logs |
| `--models-root` | folder holding the `Dataset*_*` folders; default: `$AORTA_SEG_MODELS`, `$nnUNet_results`, `$nnUNet_trained_models` (only if they contain these models), then `segmentation/` |
| `--check` | only print the status table; exit code 2 if weights are missing |

### 4.3 Outputs

Every model writes its own label map; the three label sets are **not** merged, so their
overlapping voxels never conflict. Each file keeps the model's label ids (§3) and the
input's affine and header. The name is the input stem (including an nnU-Net `_0000`
channel suffix if present) plus the task:

```
/tmp/aorta_seg_ncct_test/
  scan97_image_0000_whole_aorta.nii.gz          23 landing-zone / branch labels
  scan97_image_0000_landingzone_aorta.nii.gz     8 vessel-structure labels
  scan97_image_0000_anatomical_aorta.nii.gz      5 aortic segments
```

These label maps are the input of the measurement pipeline that produces
`samples_exceeding_thresholds_INSPECT.csv` (repository README, §3.1).

### 4.4 GPU scheduling

With `-t all` the three models run in parallel, one `nnUNetv2_predict` process per GPU
(`CUDA_VISIBLE_DEVICES` is set per process, so each model's GPU memory is released when
its process ends). With fewer GPUs than models, the models queue for the free GPUs.
Inputs are staged once as `<case_id>_0000.nii.gz` in a temporary folder, which is
removed at the end unless `--keep-tmp` is given.

---

## 5. Notes and limitations

* **Match the contrast.** Use `--modality cta` for contrast-enhanced chest CT and
  `--modality ncct` for non-contrast chest CT. Running a model on the wrong contrast
  degrades the result silently — check the first few cases.
* **Field of view.** The training data are chest CTs; the landing-zone models reach into
  the abdomen and pelvis (Zone 6–11), so a scan cropped above the aortic bifurcation
  yields no labels below the crop.
* **Configurations.** Only `3d_fullres` was trained per model. `2d` / `3d_lowres` /
  `3d_cascade_fullres` are in `plans.json` but have no checkpoints; the cascade
  configuration would additionally require the low-resolution stage.
* **Preprocessing is not a choice.** Spacing, normalization and resampling come from
  `plans.json`; do not hand-crop or resample the input CTs first beyond normal
  head-first/feet-first reorientation.
