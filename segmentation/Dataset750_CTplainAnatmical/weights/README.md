# weights — `Dataset750_CTplainAnatmical` (`ncct-anatomical`)

Empty on purpose: the trained network is **not** stored in this repository. Download it
from Zenodo (see [`../../README.md`](../../README.md#2-weights-from-zenodo)) and unpack
it here so that the folder becomes

```
weights/
└── nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/
    ├── dataset.json          copied here automatically by inference.py
    ├── plans.json            copied here automatically by inference.py
    └── fold_0/
        └── checkpoint_best.pth
```

5 labels (root / ascending / arch / descending / abdominal), `3d_fullres`, 124 training
cases, non-contrast CT.

```bash
python segmentation/inference.py --check --model ncct-anatomical
```

The trainer folder name is discovered at run time, so an archive that unpacks to a
different `<trainer>__<plans>__3d_fullres` name works as well.
