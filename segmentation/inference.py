"""Run the aortic segmentation models without installing the package.

Equivalent to the ``aorta-seg`` command (``pip install -e segmentation/``); see
``segmentation/README.md`` section 4 for the options.

    python segmentation/inference.py --check
    python segmentation/inference.py --modality ncct -t all -i scan.nii.gz -o preds/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aorta_seg.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
