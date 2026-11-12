from typing import Optional, Tuple, Union

import torch
from sgl_kernel.deepklox_utils import import_deepklox

# Thin wrappers over deepklox, which validates the arguments (tensor_layout,
# shapes, head_dim, valid_kv_len, hmt) and the device (CRI / Xe3P only, checked
# on the input's device). The one difference from deepklox's API is the
# tensor_layout default: "NHD" ([B, S, H, D], SGLang's layout) instead of "HND".


def sageattn_v3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "NHD",
    return_lse: bool = False,
    hmt: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """SageAttention V3, pure MXFP4. See ``deepklox.sageattn_v3`` for the full
    contract."""
    return import_deepklox().sageattn_v3(
        q=q,
        k=k,
        v=v,
        tensor_layout=tensor_layout,
        return_lse=return_lse,
        hmt=hmt,
    )


def sageattn_v3_hybrid(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "NHD",
    return_lse: bool = False,
    valid_kv_len: Optional[int] = None,
    hmt: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """SageAttention V3, MXFP4 QK and MXFP8 PV. See ``deepklox.sageattn_v3_hybrid``
    for the full contract."""
    return import_deepklox().sageattn_v3_hybrid(
        q=q,
        k=k,
        v=v,
        tensor_layout=tensor_layout,
        return_lse=return_lse,
        valid_kv_len=valid_kv_len,
        hmt=hmt,
    )
