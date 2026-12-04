# Segmentation models

Six nnU-Net v2 models that turn a chest CT into the aortic regions the measurement
pipeline of this repository expects (`root`, `ascending`, `arch`, `descending`,
`abdominal`, `Zone 1`…`Zone 9`, …). Three prediction targets, each trained on
contrast-enhanced CT (CTA) and on non-contrast CT:

| alias | dataset folder | contrast | target | labels | training cases |
|---|---|---|---|---|---|
| `cta-landingzone` | `Dataset630_CTAAnno` | CTA | landing zones + branches | 23 | 124 |
| `cta-structure` | `Dataset640_CTAMytotalseg` | CTA | aorta + 7 branches | 8 | 124 |
| `cta-anatomical` | `Dataset650_CTAAnatmical` | CTA | aortic segments | 5 | 124 |
| `ncct-landingzone` | `Dataset730_CTplainAnno` | non-contrast | landing zones + branches | 23 | 124 |
| `ncct-structure` | `Dataset740_CTplainMytotalseg` | non-contrast | aorta + 7 branches | 8 | 124 |
| `ncct-anatomical` | `Dataset750_CTplainAnatmical` | non-contrast | aortic segments | 5 | 124 |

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
  inference.py                    run the models (see §4)
  requirements.txt                inference dependencies (nnU-Net, torch, SimpleITK)
  assets/label_overview.png       the three label sets (see §3)
  Dataset630_CTAAnno/
    dataset.json                  label names, channel names, file ending
    plans.json                    nnU-Net plans (patch size, spacing, architecture)
    weights/                      <- checkpoints from Zenodo go here (see §2)
      README.md
  Dataset640_CTAMytotalseg/  Dataset650_CTAAnatmical/
  Dataset730_CTplainAnno/    Dataset740_CTplainMytotalseg/    Dataset750_CTplainAnatmical/
```

Only metadata is stored in git. The checkpoints (≈ 0.2–1 GB each) are published on
Zenodo.

---

## 2. Weights from Zenodo

> **TODO** — insert the record id once the deposit is published and replace every
> `<RECORD_ID>` below. This is the only section of the repository that carries the id;
> the six `weights/README.md` files just link here.

All six models are published as one Zenodo record:

```
https://zenodo.org/records/<RECORD_ID>
```

### 2.1 Access

While the manuscript is under review the record is **restricted**: the landing page,
the DOI, the license and this file list are public, the checkpoints themselves are not
downloadable without approval. Open the record and use **Request access**, saying who
you are and what you intend to use the models for; approved requests receive a personal,
time-limited download link. Peer reviewers do not have to request anything — the
submitted manuscript carries an anonymous share link to the same record.

The files are switched to **open access** once the paper is published. From then on the
`zenodo_get` command below works without any request, and the DOI stays the same.

### 2.2 Download and unpack

With open access, fetch everything from the command line:

```bash
pip install zenodo_get
mkdir -p /tmp/aorta_weights
zenodo_get <RECORD_ID> -o /tmp/aorta_weights        # lists + downloads the files
```

While access is still restricted, `zenodo_get` and plain `wget` get an HTTP 403 — use
the links from your approved request (or the reviewer share link) in a browser and save
the archives into `/tmp/aorta_weights` instead.

Either way, unpack them into the model folders:

```bash
# one archive per model -> unpack into that model's weights/ folder
unzip -o /tmp/aorta_weights/Dataset630_CTAAnno.zip -d segmentation/Dataset630_CTAAnno/weights/
unzip -o /tmp/aorta_weights/Dataset640_CTAMytotalseg.zip -d segmentation/Dataset640_CTAMytotalseg/weights/
unzip -o /tmp/aorta_weights/Dataset650_CTAAnatmical.zip -d segmentation/Dataset650_CTAAnatmical/weights/
unzip -o /tmp/aorta_weights/Dataset730_CTplainAnno.zip -d segmentation/Dataset730_CTplainAnno/weights/
unzip -o /tmp/aorta_weights/Dataset740_CTplainMytotalseg.zip -d segmentation/Dataset740_CTplainMytotalseg/weights/
unzip -o /tmp/aorta_weights/Dataset750_CTplainAnatmical.zip -d segmentation/Dataset750_CTplainAnatmical/weights/
```

If the record instead ships a single archive, unpack it so that the `Dataset*_*`
folders land inside `segmentation/`:

```bash
unzip -o /tmp/aorta_weights/nnunet_aorta_models.zip -d segmentation/
```

Whatever the archive is called, the result must look like this inside a model folder:

```
Dataset630_CTAAnno/
├── dataset.json                    (already in the repository)
├── plans.json                      (already in the repository)
└── weights/
    └── <trainer>__nnUNetResEncUNetLPlans__3d_fullres/
        ├── dataset.json            (copied here by inference.py, nnU-Net needs it)
        ├── plans.json              (copied here by inference.py)
        └── fold_0/
            └── checkpoint_best.pth
```

`inference.py` discovers the `<trainer>__…__3d_fullres` folder by looking for
`fold_*/checkpoint_*` anywhere below `weights/`, so the trainer name does not have to
match exactly. A flat `weights/fold_0/checkpoint_best.pth` also works. The best
checkpoint (`checkpoint_best.pth`) is used; `checkpoint_final.pth` is only a fallback
for an archive that has no best weights.

Check the result:

```bash
python segmentation/inference.py --check      # all six models, exit code 2 while something is missing
```

```
model             dataset                       modality  labels     n  weights
---------------------------------------------------------------------------------
cta-landingzone   Dataset630_CTAAnno            cta           23   124  ready  fold 0  checkpoint_best.pth
...
```

---

## 3. Labels

![The three label sets: vessel structure (left), landing zones and branches (middle), aortic segments (right)](assets/label_overview.png)

The three panels are the three prediction targets: the whole-aorta vessel structure
(`*Mytotalseg`), the landing zones with their branch vessels (`*Anno`) and the five
anatomical aortic segments (`*Anatmical`). The figure shows the annotation names; the
tables below give the integer ids the models emit.

### `*Anno` — landing zones, 23 labels (`cta-landingzone`, `ncct-landingzone`)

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

### `*Mytotalseg` — vessel structure, 8 labels (`cta-structure`, `ncct-structure`)

| id | label | id | label |
|---|---|---|---|
| 1 | Aorta | 5 | Common Carotid Artery Right |
| 2 | Brachiocephalic Trunk | 6 | Common Carotid Artery Left |
| 3 | Subclavian Artery Right | 7 | Iliac Artery Left |
| 4 | Subclavian Artery Left | 8 | Iliac Artery Right |

### `*Anatmical` — aortic segments, 5 labels (`cta-anatomical`, `ncct-anatomical`)

| id | label |
|---|---|
| 1 | root |
| 2 | ascending |
| 3 | arch |
| 4 | descending |
| 5 | abdominal |

The `dataset.json` of each folder is the authoritative source; `inference.py` reads the
names from there.

---

## 4. Running inference

### 4.1 Environment

nnU-Net v2 does not support Python 3.13, so use a dedicated environment with Python
3.10–3.12 for the segmentation step (the tabular analysis in the repository root only
needs `requirements.txt`):

```bash
python -m venv .venv-seg && . .venv-seg/bin/activate      # Windows: .venv-seg\Scripts\activate
pip install -r segmentation/requirements.txt
```

`inference.py --help` and `inference.py --check` work without nnU-Net installed.

### 4.2 Commands

```bash
# what is installed, what is missing (default modality: cta)
python segmentation/inference.py

# status of the non-contrast models
python segmentation/inference.py --modality ncct

# run all three CTA models on one CT
python segmentation/inference.py --modality cta --input scan.nii.gz --output preds/

# run all three non-contrast models on a folder of CTs
python segmentation/inference.py --modality ncct --input ct_folder/ --output preds/

# one CT, one model
python segmentation/inference.py --model ncct-anatomical --input scan.nii.gz --output preds/

# ensemble all folds that were shipped, no test-time mirroring, on CPU
python segmentation/inference.py --model ncct-structure --input scan.nii.gz \
    --output preds/ --folds all --no-mirroring --device cpu
```

| flag | meaning |
|---|---|
| `--model` | model alias, dataset folder (`Dataset630_CTAAnno`) or dataset id (`630`); repeatable; overrides `--modality` |
| `--modality` | `cta` (default), `ncct` or `all`: run the three models of that contrast |
| `--input` | a `.nii.gz` volume or a folder of them |
| `--output` | output folder, default `segmentation_predictions` (never the input folder) |
| `--config` | nnU-Net configuration, default `3d_fullres` |
| `--folds` | `0`, `0 1`, `all`; default: every fold found, `fold_all` preferred |
| `--checkpoint` | `checkpoint_best.pth` (default) or `checkpoint_final.pth` / `.safetensors` |
| `--device` | `auto` (default), `cpu`, `cuda`, `cuda:1` |
| `--tile-step-size` | sliding-window overlap, default `0.5` |
| `--no-mirroring` | disable test-time mirroring augmentation (faster, slightly less accurate) |
| `--no-gaussian` | unweighted sliding window |
| `--save-probabilities` | additionally write `*.npz` softmax probabilities |
| `--overwrite` | recompute predictions that already exist |
| `--workers` | preprocessing / export worker processes, default `2` |
| `--check` | only print the status table; exit code 2 if weights are missing |

Inputs are read with SimpleITK and must be 3D `.nii.gz` (the `file_ending` of the model).
Predictions are written with the input file name; an nnU-Net channel suffix
(`case_0000.nii.gz`) is stripped (`case.nii.gz`).

### 4.3 Using it from Python

```python
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
import torch

predictor = nnUNetPredictor(device=torch.device("cuda"))
predictor.initialize_from_trained_model_folder(
    "segmentation/Dataset650_CTAAnatmical/weights/<trainer>__nnUNetResEncUNetLPlans__3d_fullres",
    use_folds=(0,), checkpoint_name="checkpoint_best.pth")
predictor.predict_from_files("imagesTs/", "preds/", save_probabilities=False, overwrite=True)
```

`inference.py` is a thin wrapper around exactly this; use it unless you need to plug the
models into your own pipeline.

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
