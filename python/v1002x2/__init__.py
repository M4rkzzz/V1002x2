"""V1002x2: Volta sm_70 kernels and non-invasive vLLM overlay for 4x Tesla V100-SXM2 (2+2 NVLink2)."""

import sys
from ._loader import resolve_build_dir

__version__ = "0.5.0"

# CPython loads the native collective as a top-level extension.
_build = str(resolve_build_dir())
if _build not in sys.path:
    sys.path.append(_build)
