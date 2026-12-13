import os

# Single flag controlling every deepklox-ported kernel family in this package
# (flash_attn, MLA, mhc, ...). Previously each family had its own env var
# (SGL_KERNEL_FLASH_ATTN_USE_DEEPKLOX_API, SGL_KERNEL_MLA_USE_DEEPKLOX_API,
# SGL_KERNEL_MHC_USE_DEEPKLOX_API) -- consolidated into one since there was
# no real use case for enabling deepklox for one kernel family but not
# another, and three near-identical flags was just noise.
DEEPKLOX_API_ENV_VAR = "USE_DEEPKLOX"
DEEPKLOX_FA_DISABLE_ENV_VAR = "DEEPKLOX_FA_DISABLE"
_use_deepklox_api = os.environ.get(DEEPKLOX_API_ENV_VAR, "0") not in (
    "0",
    "",
    "false",
    "False",
)

_disable_deepklox_fa = os.environ.get(DEEPKLOX_FA_DISABLE_ENV_VAR, "0") not in (
    "0",
    "",
    "false",
    "False",
)


def use_deepklox_api() -> bool:
    """Whether sgl-kernel-xpu's deepklox-ported kernels (flash_attn, MLA,
    mhc) currently dispatch to applications.ai.gpu.deepklox's own compiled
    kernels instead of sgl-kernel-xpu's native ones. See `set_deepklox_api`.
    """
    return _use_deepklox_api


def set_deepklox_api(enabled: bool) -> None:
    """Toggle the deepklox-ported kernels at runtime, for every kernel
    family sgl-kernel-xpu has ported (flash_attn, MLA, mhc).

    Can also be set at import time via the `USE_DEEPKLOX` environment
    variable (any of "1"/"true"/"True" enables it).
    """
    global _use_deepklox_api
    _use_deepklox_api = enabled


def disable_deepklox_fa() -> bool:
    return _disable_deepklox_fa
