"""REFORM: read-only error-weighted fusion of regional maps for medical vision-language segmentation.

A frozen medical vision-language model (VLM) is read, never modified. A small trained plug-in
turns the VLM's features of one image patch into a probability map and a predicted-error map;
a segmentator fuses many patches into one relevance map by reliability-weighted inverse
reconstruction; a label-free decision layer turns the map into a mask.
"""

import os as _os

# cuBLAS needs a fixed workspace configuration before CUDA is initialised to run deterministic
# kernels; ``setdefault`` keeps any value the user has set.
_os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

__version__ = "1.0.0"
