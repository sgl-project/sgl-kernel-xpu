# Helpers for ops whose only implementation today is deepklox
# (applications.ai.gpu.deepklox). Such ops keep deepklox's own API as the
# sgl-kernel-xpu API, and `deepklox` is imported on first call so that
# importing sgl_kernel never requires it.

from types import ModuleType
from typing import Optional


def import_deepklox(*, optional: bool = False) -> Optional[ModuleType]:
    try:
        import deepklox
    except ImportError as e:
        if optional:
            if isinstance(e, ModuleNotFoundError) and e.name == "deepklox":
                return None
            raise
        raise ImportError(
            "This sgl_kernel op is implemented only by the `deepklox` package "
            "(applications.ai.gpu.deepklox), which is not installed. Build and "
            "install deepklox with the matching kernel group enabled "
            "(DEEPKLOX_ENABLED_KERNELS)."
        ) from e
    return deepklox
