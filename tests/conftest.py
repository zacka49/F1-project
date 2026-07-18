"""Keep optional ML framework smoke tests reliable on developer laptops."""

import os

# TensorFlow and PyTorch otherwise create large CPU thread pools in the same pytest
# process. Production execution remains configurable by the host environment.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
