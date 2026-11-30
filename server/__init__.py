import os

# Anaconda's numpy (MKL) and PyTorch each ship Intel's OpenMP runtime on Windows; without this the
# process aborts with "OMP: Error #15" when FinBERT loads. Must be set before numpy/torch import.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
