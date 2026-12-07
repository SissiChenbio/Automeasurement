# weights — `Dataset640_CTAMytotalseg` (`aorta-seg --modality cta -t landingzone_aorta`)

Empty on purpose: the trained network is **not** stored in this repository. Download it
from Zenodo (see [`../../README.md`](../../README.md#2-weights-from-zenodo)) and unpack
the archive into `segmentation/` so that the dataset folder becomes

```
Dataset640_CTAMytotalseg/
├── dataset.json                    (already in the repository)
├── plans.json                      (already in the repository)
├── weights/README.md               (this file)
└── nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/
    └── fold_0/
        └── checkpoint_final.pth
```

8 labels (aorta + 7 branches), `3d_fullres`, 124 training cases, CTA.

```bash
aorta-seg --check --modality cta -t landingzone_aorta
```

A `weights/nnUNetTrainer__…__3d_fullres/` layout also works; the trainer folder name is
discovered at run time.
