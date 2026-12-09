"""Exposure-aware uplift targeting and randomization audit on Criteo Uplift v2.1."""

import os as _os

# Default thread caps (5, leaving the other cores free). They must be set before numpy or
# LightGBM load their thread pools, so they live here; scripts import ceu first.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    _os.environ.setdefault(_var, "5")

__version__ = "0.1.0"
