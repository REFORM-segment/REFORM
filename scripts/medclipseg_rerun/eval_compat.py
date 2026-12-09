"""Run MedCLIPSeg's official ``utils/eval.py`` unchanged under NumPy 2.

MedCLIPSeg's ``utils/SurfaceDice.py`` uses ``np.Inf``, an alias that NumPy 2.0 removed (the other pinned
packages need NumPy 2). ``np.Inf`` and ``np.inf`` are the same float, so restoring the alias changes no
number; it is reached only for masks without a border (e.g. an empty prediction).

Usage (from the MedCLIPSeg repository root):
    python eval_compat.py --config-file configs/X.yaml --output-dir outputs_medclipseg --seed 666
"""

import runpy
import sys

import numpy as np

np.Inf = np.inf
sys.path.insert(0, "utils")
sys.argv = ["utils/eval.py", *sys.argv[1:]]
runpy.run_path("utils/eval.py", run_name="__main__")
