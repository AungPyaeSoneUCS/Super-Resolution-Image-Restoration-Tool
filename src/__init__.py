"""LDM-SR super-resolution & image restoration library."""

import os

# On Windows/conda installs, torch's OpenMP runtime and NumPy's MKL runtime can
# both load libiomp5md.dll. Allow coexistence to avoid "OMP: Error #15" crashes
# during FID / NumPy BLAS computations.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
