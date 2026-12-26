from typing import List, Optional

import torch


def embedding_lora_a_fwd(
    input_ids: torch.Tensor,
    weights: torch.Tensor,
    vocab_size: int,
    seg_indptr: torch.Tensor,
    weight_indices: torch.Tensor,
    lora_ranks: torch.Tensor,
    extra_embeddings: Optional[torch.Tensor] = None,
    seg_lens: Optional[torch.Tensor] = None,
    *,
    max_len: Optional[int] = None,
) -> torch.Tensor:
    r"""LoRA embedding forward pass.

    This kernel computes the forward pass for the LoRA embedding layer. Each token
    is processed independently, and the output is computed based on the LoRA adapter
    for the corresponding segment.

    Each token `tok = input_ids[i]` belongs to a segment identified by the `seg_indptr` tensor.
    Corresponding to each segment, there is a LoRA adapter defined by the `weight_indices` tensor.
    Once the LoRA adapter `l` is identified for a token, the output is computed as follows:

    - The rank of the adapter is determined by `lora_ranks[l]`.
    - The embedding is zero-padded to match the maximum rank.
    - If `extra_embeddings` is provided, tokens beyond the vocabulary size are mapped to the extra embeddings.

    Parameters
    ----------
    input_ids : torch.Tensor
        Input tensor containing token IDs, shape ``(num_tokens,)``.
    weights : torch.Tensor
        Weight tensor for embeddings, shape ``(num_loras, max_rank, vocab_size)``.
    vocab_size : int
        Vocabulary size.
    seg_indptr : torch.Tensor
        Segment index pointer tensor, shape ``(num_segments + 1,)``.
    weight_indices : torch.Tensor
        Weight indices tensor, shape ``(num_segments,)``.
    lora_ranks : torch.Tensor
        LoRA ranks tensor, shape ``(num_loras,)``.
    extra_embeddings : Optional[torch.Tensor], optional
        Optional extra embeddings tensor, shape ``(num_loras, num_extra_tokens, max_rank)``.
    seg_lens : Optional[torch.Tensor], optional
        Optional segment lengths tensor, shape ``(num_segments,)``.
    max_len : Optional[int], optional, keyword-only
        Upper bound on the segment length (``max(seg_indptr[s + 1] - seg_indptr[s])``).
        It sizes the kernel launch. When omitted, the longest segment is read from
        ``seg_indptr`` with one device-to-host sync; pass it when known (for example
        from the LoRA batch info) to avoid that sync. Rows past ``max_len`` in a
        longer segment are not computed.

    Returns
    -------
    output : torch.Tensor
        Output tensor containing the computed embeddings, shape ``(num_tokens, max_rank)``.

    Notes
    -----
    - The output tensor is created with zeros in torch and is allocated by the C++ kernel
    - The output tensor is zero-padded for ranks smaller than `max_rank`.
    - Tokens with IDs beyond the vocabulary size are mapped to `extra_embeddings` if provided else zero-padded.
    - Tokens with negative IDs are treated as invalid and their output embeddings are zeroed out.
    """
    # Create zero output tensor
    output = torch.zeros(
        (input_ids.size(0), weights.size(1)), dtype=weights.dtype, device=weights.device
    )
    # Call the kernel
    torch.ops.sgl_kernel.embedding_lora_a_fwd(
        output,
        input_ids,
        weights,
        vocab_size,
        seg_indptr,
        weight_indices,
        lora_ranks,
        extra_embeddings,
        seg_lens,
        max_len,
    )

    return output


def sgemm_lora_a_fwd(
    input_x: torch.Tensor,
    weights: torch.Tensor,
    stack_num: int,
    seg_indptr: torch.Tensor,
    weight_indices: torch.Tensor,
    lora_ranks: torch.Tensor,
    seg_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""LoRA A-matrix SGEMM forward pass.

    This kernel computes the forward pass through the LoRA ``A`` matrices as a
    grouped (segmented) matrix multiplication. The input tokens are partitioned
    into contiguous segments by ``seg_indptr``, and each segment is multiplied by
    the LoRA adapter selected via ``weight_indices``.

    For each segment ``s``, the token rows ``input_x[seg_indptr[s]:seg_indptr[s+1]]``
    are matrix-multiplied by the transpose of the adapter weights
    ``weights[weight_indices[s]]``:

    .. math::

        output[i] = input\_x[i] \; @ \; weights[l]^{T}

    where ``l = weight_indices[s]`` is the adapter for the segment containing token ``i``.

    - ``stack_num`` accounts for adapters that stack multiple projections (e.g. the
      fused ``qkv`` projection), so the output column dimension is ``stack_num * max_rank``.
    - For FP16/BF16 weights a single grouped GEMM is issued on the XMX DPAS path.
    - For FP32 weights there is no native XMX path, so a 3xTF32 emulation (three
      chained TF32 grouped GEMMs) is used to recover near-FP32 accuracy.

    Parameters
    ----------
    input_x : torch.Tensor
        Input activation tensor, shape ``(num_tokens, input_dim)``.
    weights : torch.Tensor
        LoRA A-matrix weight tensor, shape ``(num_loras, stack_num * max_rank, input_dim)``.
    stack_num : int
        Number of stacked projections packed along the weight rank dimension; must be > 0
        and must divide ``weights.size(1)``.
    seg_indptr : torch.Tensor
        Segment index pointer tensor, shape ``(num_segments + 1,)``. Must start at 0,
        end at ``num_tokens``, and be non-decreasing.
    weight_indices : torch.Tensor
        Per-segment adapter indices into ``weights``, shape ``(num_segments,)``. Values
        must be in ``[0, num_loras)``.
    lora_ranks : torch.Tensor
        LoRA ranks tensor, shape ``(num_loras,)``. Values must be in ``[0, max_rank]``.
        Note that ``lora_ranks`` is only range-validated: it does **not** shrink the
        per-segment GEMM, which always computes the full ``stack_num * max_rank`` output
        columns. The caller is therefore expected to pre-zero the weight rows beyond
        each adapter's rank ``R_l`` (rows ``j >= R_l`` within every stacked block) so
        that the extra output columns come out zero-padded.
    seg_lens : Optional[torch.Tensor], optional
        Optional segment lengths tensor, shape ``(num_segments,)``. Currently unused,
        reserved for future per-segment optimizations.

    Returns
    -------
    output : torch.Tensor
        Output tensor containing the LoRA A projection, shape ``(num_tokens, stack_num * max_rank)``.

    Notes
    -----
    - The output tensor is created with ``torch.empty`` and populated by the C++ kernel.
    - ``output`` and ``input_x`` must share the same dtype as ``weights``.
    - Supported weight dtypes are FP16, BF16 and FP32.
    """
    # Create empty output tensor
    output = torch.empty(
        (input_x.size(0), weights.size(1)), dtype=weights.dtype, device=weights.device
    )
    # Call the kernel
    torch.ops.sgl_kernel.sgemm_lora_a_fwd(
        output,
        input_x,
        weights,
        stack_num,
        seg_indptr,
        weight_indices,
        lora_ranks,
        seg_lens,
    )

    return output


def sgemm_lora_b_fwd(
    input_x: torch.Tensor,
    weights: torch.Tensor,
    seg_indptr: torch.Tensor,
    weight_indices: torch.Tensor,
    lora_ranks: torch.Tensor,
    scalings: torch.Tensor,
    seg_lens: Optional[torch.Tensor] = None,
    base_output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""LoRA B-matrix SGEMM forward pass.

    This kernel computes the forward pass through the LoRA ``B`` matrices as a
    grouped (segmented) matrix multiplication, applying the per-adapter scaling
    and (optionally) adding a residual base-model output in a single fused pass.

    The input tokens are partitioned into contiguous segments by ``seg_indptr``,
    and each segment is multiplied by the transpose of the LoRA adapter selected
    via ``weight_indices``. For each segment ``s`` (adapter ``l = weight_indices[s]``):

    .. math::

        output[i] = scalings[l] \; \cdot \; \left( input\_x[i] \; @ \; weights[l]^{T} \right)
                    \; + \; base\_output[i]

    where the ``base_output`` term is only added when it is supplied.

    - Unlike LoRA-A, the epilogue scaling is **per segment**: each adapter carries
      its own ``scalings[l]`` (typically ``lora_alpha / rank``), broadcast over the
      segment's rows via the grouped-GEMM epilogue.
    - The reduction dimension ``K`` is ``max_rank`` (``input_x.size(1)``), so the
      caller is expected to have zero-padded the rank columns beyond each adapter's
      ``R_l`` in ``weights`` (i.e. weight columns ``R_l:`` are zero).

    Parameters
    ----------
    input_x : torch.Tensor
        Input activation tensor (the LoRA-A projection), shape ``(num_tokens, max_rank)``.
    weights : torch.Tensor
        LoRA B-matrix weight tensor, shape ``(num_loras, output_dim, max_rank)``.
    seg_indptr : torch.Tensor
        Segment index pointer tensor, shape ``(num_segments + 1,)``. Must start at 0,
        end at ``num_tokens``, and be non-decreasing.
    weight_indices : torch.Tensor
        Per-segment adapter indices into ``weights``, shape ``(num_segments,)``. Values
        must be in ``[0, num_loras)``.
    lora_ranks : torch.Tensor
        LoRA ranks tensor, shape ``(num_loras,)``. Values must be in ``[0, max_rank]``.
        Range-validated only; it does not shrink the per-segment GEMM.
    scalings : torch.Tensor
        Per-adapter scaling factors (e.g. ``lora_alpha / rank``), shape ``(num_loras,)``.
    seg_lens : Optional[torch.Tensor], optional
        Optional segment lengths tensor, shape ``(num_segments,)``. Currently unused,
        reserved for future per-segment optimizations.
    base_output : Optional[torch.Tensor], optional
        Optional base-model output added as a residual, shape ``(num_tokens, output_dim)``.
        When provided, the kernel computes ``scalings[l] * (input_x @ weights[l]^T) + base_output``
        in a single fused pass; otherwise only the scaled LoRA projection is returned.

    Returns
    -------
    output : torch.Tensor
        Output tensor, shape ``(num_tokens, output_dim)``.

    Notes
    -----
    - The output tensor is created with ``torch.empty`` and populated by the C++ kernel.
    - ``output`` and ``input_x`` must share the same dtype as ``weights``.
    - Supported weight dtypes are FP16 and BF16.
    """
    # Create empty output tensor
    output = torch.empty(
        (input_x.size(0), weights.size(1)), dtype=weights.dtype, device=weights.device
    )
    # Call the kernel
    torch.ops.sgl_kernel.sgemm_lora_b_fwd(
        output,
        input_x,
        weights,
        seg_indptr,
        weight_indices,
        lora_ranks,
        scalings,
        seg_lens,
        base_output,
    )

    return output


def qkv_lora_b_fwd(
    input_x: torch.Tensor,
    qkv_lora_b: torch.Tensor,
    output_offset: torch.Tensor,
    max_qkv_out_dim: int,
    seg_indptr: torch.Tensor,
    weight_indices: torch.Tensor,
    lora_ranks: torch.Tensor,
    scalings: torch.Tensor,
    seg_lens: Optional[torch.Tensor] = None,
    base_output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Fused QKV LoRA B-matrix SGEMM forward pass.

    This kernel performs the LoRA ``B`` projection for the packed ``q``, ``k`` and
    ``v`` outputs in a single fused grouped (segmented) matrix multiplication. It
    packs three SGEMMs (q / k / v) into one kernel: for each input segment it emits
    three groups, one per projection, accumulating each product into its column band
    of the output. When a segment's adapter rank is 0 the group is a genuine
    all-zero LoRA term (empty reduction), following the PyTorch convention that the
    product of matrices of shape ``(m, 0)`` and ``(0, n)`` is the zero matrix of
    shape ``(m, n)``.

    The input ``input_x`` is the result of the LoRA ``A`` projection, shape
    ``(s, 3 * K)`` where ``s`` is the total number of tokens and ``K`` is the
    maximum LoRA rank. Its second dimension is partitioned into three contiguous
    ``K``-wide bands for q, k and v. The weight tensor ``qkv_lora_b`` has shape
    ``(num_loras, N_Q + 2 * N_KV, K)``, and ``output_offset`` gives the boundaries
    of the q/k/v bands along the output dimension:
    ``[0, N_Q, N_Q + N_KV, N_Q + 2 * N_KV]``.

    For each segment ``s`` (adapter ``l = weight_indices[s]``) and projection
    ``p in {q, k, v}``:

    .. math::

        output[i, \, band_p] = scalings[l] \; \cdot \; \left( input\_x[i, \, band_p]
                    \; @ \; qkv\_lora\_b[l, \, band_p]^{T} \right) \; + \; base\_output[i, \, band_p]

    where the ``base_output`` term is only added when it is supplied.

    Parameters
    ----------
    input_x : torch.Tensor
        Input activation tensor (the LoRA-A projection), shape ``(num_tokens, 3 * max_rank)``.
        The second dimension is partitioned into three ``max_rank``-wide q/k/v bands.
    qkv_lora_b : torch.Tensor
        Packed LoRA B-matrix weight tensor, shape ``(num_loras, N_Q + 2 * N_KV, max_rank)``.
    output_offset : torch.Tensor
        Output-column boundaries of the q/k/v bands, shape ``(4,)``:
        ``[0, N_Q, N_Q + N_KV, N_Q + 2 * N_KV]``. Must start at 0, end at
        ``qkv_lora_b.size(1)``, and be non-decreasing.
    max_qkv_out_dim : int
        ``max(output_q_dim, output_kv_dim)`` implied by ``output_offset``.
    seg_indptr : torch.Tensor
        Segment index pointer tensor, shape ``(num_segments + 1,)``. Must start at 0,
        end at ``num_tokens``, and be non-decreasing.
    weight_indices : torch.Tensor
        Per-segment adapter indices into ``qkv_lora_b``, shape ``(num_segments,)``.
        Values must be in ``[0, num_loras)``.
    lora_ranks : torch.Tensor
        LoRA ranks tensor, shape ``(num_loras,)``. Values must be in ``[0, max_rank]``.
        Range-validated only; it does not shrink the per-segment GEMM, so the caller
        is expected to have zero-padded the rank columns beyond each adapter's
        ``R_l`` in ``qkv_lora_b``.
    scalings : torch.Tensor
        Per-adapter scaling factors (e.g. ``lora_alpha / rank``), shape ``(num_loras,)``.
    seg_lens : Optional[torch.Tensor], optional
        Optional segment lengths tensor, shape ``(num_segments,)``. Currently unused,
        reserved for future per-segment optimizations.
    base_output : Optional[torch.Tensor], optional
        Optional base-model output added as a residual, shape ``(num_tokens, N_Q + 2 * N_KV)``.
        When provided, the kernel computes the scaled LoRA projection plus this
        residual in a single fused pass; otherwise only the scaled LoRA projection
        is returned.

    Returns
    -------
    output : torch.Tensor
        Output tensor, shape ``(num_tokens, N_Q + 2 * N_KV)``.

    Notes
    -----
    - The output tensor is created with ``torch.empty`` and populated by the C++ kernel.
    - ``output`` and ``input_x`` must share the same dtype as ``qkv_lora_b``.
    - Supported weight dtypes are FP16 and BF16.
    """
    # Create empty output tensor
    output = torch.empty(
        (input_x.size(0), qkv_lora_b.size(1)),
        dtype=qkv_lora_b.dtype,
        device=qkv_lora_b.device,
    )
    # Call the kernel
    torch.ops.sgl_kernel.qkv_lora_b_fwd(
        output,
        input_x,
        qkv_lora_b,
        output_offset,
        max_qkv_out_dim,
        seg_indptr,
        weight_indices,
        lora_ranks,
        scalings,
        seg_lens,
        base_output,
    )

    return output


def gate_up_lora_b_fwd(
    input_x: torch.Tensor,
    gate_up_lora_b: torch.Tensor,
    output_dim: int,
    seg_indptr: torch.Tensor,
    weight_indices: torch.Tensor,
    lora_ranks: torch.Tensor,
    scalings: torch.Tensor,
    seg_lens: Optional[torch.Tensor] = None,
    base_output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Fused gate/up LoRA B-matrix SGEMM forward pass.

    This kernel performs the LoRA ``B`` projection for the packed ``gate`` and
    ``up`` MLP outputs in a single fused grouped (segmented) matrix multiplication.
    It packs two SGEMMs (gate / up) into one kernel: for each input segment it emits
    two groups, one per projection, accumulating each product into its column band
    of the output. When a segment's adapter rank is 0 the group is a genuine
    all-zero LoRA term (empty reduction), following the PyTorch convention that the
    product of matrices of shape ``(m, 0)`` and ``(0, n)`` is the zero matrix of
    shape ``(m, n)``.

    Unlike the QKV variant, gate and up share the same output width ``N`` and the
    same rank ``K``, so the projection column bands are the uniform partition
    ``[0, N, 2N]`` (no ``output_offset`` argument is required).

    The input ``input_x`` is the result of the LoRA ``A`` projection packed for
    gate/up, shape ``(s, 2 * K)`` where ``s`` is the total number of tokens and
    ``K`` is the maximum LoRA rank. Its second dimension is partitioned into two
    contiguous ``K``-wide bands for gate and up. The weight tensor
    ``gate_up_lora_b`` has shape ``(num_loras, 2 * N, K)``.

    For each segment ``s`` (adapter ``l = weight_indices[s]``) and projection
    ``p in {gate, up}``:

    .. math::

        output[i, \, band_p] = scalings[l] \; \cdot \; \left( input\_x[i, \, band_p]
                    \; @ \; gate\_up\_lora\_b[l, \, band_p]^{T} \right) \; + \; base\_output[i, \, band_p]

    where the ``base_output`` term is only added when it is supplied.

    Parameters
    ----------
    input_x : torch.Tensor
        Input activation tensor (the LoRA-A projection), shape ``(num_tokens, 2 * max_rank)``.
        The second dimension is partitioned into two ``max_rank``-wide gate/up bands.
    gate_up_lora_b : torch.Tensor
        Packed LoRA B-matrix weight tensor, shape ``(num_loras, 2 * N, max_rank)``.
    output_dim : int
        Per-projection output width ``N``. ``gate_up_lora_b.size(1)`` must equal ``2 * N``.
    seg_indptr : torch.Tensor
        Segment index pointer tensor, shape ``(num_segments + 1,)``. Must start at 0,
        end at ``num_tokens``, and be non-decreasing.
    weight_indices : torch.Tensor
        Per-segment adapter indices into ``gate_up_lora_b``, shape ``(num_segments,)``.
        Values must be in ``[0, num_loras)``.
    lora_ranks : torch.Tensor
        LoRA ranks tensor, shape ``(num_loras,)``. Values must be in ``[0, max_rank]``.
        Range-validated only; it does not shrink the per-segment GEMM, so the caller
        is expected to have zero-padded the rank columns beyond each adapter's
        ``R_l`` in ``gate_up_lora_b``.
    scalings : torch.Tensor
        Per-adapter scaling factors (e.g. ``lora_alpha / rank``), shape ``(num_loras,)``.
    seg_lens : Optional[torch.Tensor], optional
        Optional segment lengths tensor, shape ``(num_segments,)``. Currently unused,
        reserved for future per-segment optimizations.
    base_output : Optional[torch.Tensor], optional
        Optional base-model output added as a residual, shape ``(num_tokens, 2 * N)``.
        When provided, the kernel computes the scaled LoRA projection plus this
        residual in a single fused pass; otherwise only the scaled LoRA projection
        is returned.

    Returns
    -------
    output : torch.Tensor
        Output tensor, shape ``(num_tokens, 2 * N)``.

    Notes
    -----
    - The output tensor is created with ``torch.empty`` and populated by the C++ kernel.
    - ``output`` and ``input_x`` must share the same dtype as ``gate_up_lora_b``.
    - Supported weight dtypes are FP16 and BF16.
    """
    # Create empty output tensor
    output = torch.empty(
        (input_x.size(0), gate_up_lora_b.size(1)),
        dtype=gate_up_lora_b.dtype,
        device=gate_up_lora_b.device,
    )
    # Call the kernel
    torch.ops.sgl_kernel.gate_up_lora_b_fwd(
        output,
        input_x,
        gate_up_lora_b,
        output_dim,
        seg_indptr,
        weight_indices,
        lora_ranks,
        scalings,
        seg_lens,
        base_output,
    )

    return output


def chunked_sgmv_lora_shrink_fwd(
    input_x: torch.Tensor,
    weights: torch.Tensor,
    stack_num: int,
    num_segments: int,
    seg_indptr: torch.Tensor,
    weight_indices: torch.Tensor,
    lora_ranks: torch.Tensor,
    permutation: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Chunked-SGMV LoRA "shrink" (A-matrix) forward pass.

    Computes the LoRA ``A`` projection ``output = input_x @ weights[l]^T`` as a
    segmented grouped GEMM, where each segment ``s`` uses the adapter
    ``l = weight_indices[s]``.

    Rows of ``input_x`` are read through ``permutation`` and output rows are
    written back through it inside a single gather-fused DPAS kernel (no sorted
    copies are materialized). Pass one coalesced segment per adapter: the kernel
    tiles M itself, so fixed-size chunking only adds partially filled tiles.

    ``seg_indptr`` / ``weight_indices`` describe the *logical* (adapter-grouped)
    layout; ``permutation`` (``logical -> physical``, a bijection over the token
    rows) converts that into the physical token order of ``input_x`` / ``output``.

    When ``permutation`` is ``None``, the gather/scatter are skipped and the GEMM runs in place.

    Parameters
    ----------
    input_x : torch.Tensor
        Input activation tensor in physical token order, shape ``(num_tokens, input_dim)``.
    weights : torch.Tensor
        LoRA A-matrix weights, shape ``(num_loras, stack_num * max_rank, input_dim)``.
        The caller must pre-zero weight rows beyond each adapter's rank so the
        output columns beyond the rank come out zero-padded (see
        :func:`sgemm_lora_a_fwd`).
    stack_num : int
        Number of stacked projections packed along the weight rank dimension
        (``num_slices``: 3 for QKV, 2 for gate_up, 1 otherwise).
    num_segments : int
        Number of segments
    seg_indptr : torch.Tensor
        Segment index pointer over the *logical* row order, shape ``(num_segments + 1,)``.
    weight_indices : torch.Tensor
        Per-segment adapter indices into ``weights``, shape ``(num_segments,)``.
    lora_ranks : torch.Tensor
        LoRA ranks tensor, shape ``(num_loras,)``.
    permutation : Optional[torch.Tensor], optional
        1D ``logical -> physical`` token index tensor, shape ``(num_tokens,)``.
        ``None`` selects the contiguous (prefill) fast path.

    Returns
    -------
    output : torch.Tensor
        LoRA A projection in physical token order, shape ``(num_tokens, stack_num * max_rank)``.
    """
    # Create empty output tensor
    output = torch.empty(
        (input_x.size(0), weights.size(1)), dtype=weights.dtype, device=weights.device
    )
    # Call the kernel (void op: writes into `output` in place)
    torch.ops.sgl_kernel.chunked_sgmv_lora_shrink_fwd(
        output,
        input_x,
        weights,
        stack_num,
        num_segments,
        seg_indptr,
        weight_indices,
        lora_ranks,
        permutation,
    )

    return output


def chunked_sgmv_lora_expand_fwd(
    input_x: torch.Tensor,
    weights: torch.Tensor,
    slice_offsets: torch.Tensor,
    max_slice_size: int,
    num_slices: int,
    num_segments: int,
    seg_indptr: torch.Tensor,
    weight_indices: torch.Tensor,
    lora_ranks: torch.Tensor,
    scalings: torch.Tensor,
    permutation: Optional[torch.Tensor] = None,
    base_output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Chunked-SGMV LoRA "expand" (B-matrix) forward pass.

    Computes the scaled LoRA ``B`` projection
    ``output = scalings[l] * (input_x @ weights[l]^T) (+ base_output)`` as a
    segmented, per-slice grouped GEMM, where each segment ``s`` uses the adapter
    ``l = weight_indices[s]``. It is the "expand" counterpart of
    :func:`chunked_sgmv_lora_shrink_fwd`, and the generic ``num_slices`` sibling
    of :func:`qkv_lora_b_fwd` / :func:`gate_up_lora_b_fwd`.

    Rows of ``input_x`` (and ``base_output``) are read through ``permutation``
    and the scaled (+ residual) result is written back through it inside a
    single gather-fused DPAS kernel (no sorted copies are materialized). Pass one
    coalesced segment per adapter: the kernel tiles M itself, so fixed-size
    chunking only adds partially filled tiles.

    ``seg_indptr`` / ``weight_indices`` describe the *logical* (adapter-grouped)
    layout; ``permutation`` (``logical -> physical``, a bijection over the token
    rows) converts that into the physical token order of ``input_x`` / ``output``.

    When ``permutation`` is ``None``, the gather/scatter are skipped and the GEMM
    runs in place (prefill fast path).

    Parameters
    ----------
    input_x : torch.Tensor
        The LoRA ``A`` (shrink) projection in physical token order, shape
        ``(num_tokens, num_slices * max_rank)``. The second dimension is
        partitioned into ``num_slices`` contiguous ``max_rank``-wide bands.
    weights : torch.Tensor
        LoRA B-matrix weights, shape ``(num_loras, N_total, max_rank)`` where
        ``N_total`` is the sum of the per-slice output widths. The caller must
        pre-zero weight columns beyond each adapter's rank (see
        :func:`sgemm_lora_b_fwd`).
    slice_offsets : torch.Tensor
        Output-column boundaries of the per-slice bands, shape ``(num_slices + 1,)``.
        Must start at 0, end at ``weights.size(1)`` (``N_total``), and be
        non-decreasing. For a single slice this is ``[0, N_total]``.
    max_slice_size : int
        Widest per-slice output width implied by ``slice_offsets``.
    num_slices : int
        Number of stacked projections (3 for QKV, 2 for gate_up, 1 otherwise).
    num_segments : int
        Number of segments.
    seg_indptr : torch.Tensor
        Segment index pointer over the *logical* row order, shape ``(num_segments + 1,)``.
    weight_indices : torch.Tensor
        Per-segment adapter indices into ``weights``, shape ``(num_segments,)``.
    lora_ranks : torch.Tensor
        LoRA ranks tensor, shape ``(num_loras,)``. Range-validated only.
    scalings : torch.Tensor
        Per-adapter scaling factors (e.g. ``lora_alpha / rank``), shape ``(num_loras,)``.
    permutation : Optional[torch.Tensor], optional
        1D ``logical -> physical`` token index tensor, shape ``(num_tokens,)``.
        ``None`` selects the contiguous (prefill) fast path.
    base_output : Optional[torch.Tensor], optional
        Optional base-model output added as a residual, shape ``(num_tokens, N_total)``.
        When provided, the kernel computes the scaled LoRA projection plus this
        residual in a single fused pass; otherwise only the scaled LoRA projection
        is returned.

    Returns
    -------
    output : torch.Tensor
        LoRA B projection in physical token order, shape ``(num_tokens, N_total)``.
    """
    # Create empty output tensor
    output = torch.empty(
        (input_x.size(0), weights.size(1)), dtype=weights.dtype, device=weights.device
    )
    # Call the kernel (void op: writes into `output` in place)
    torch.ops.sgl_kernel.chunked_sgmv_lora_expand_fwd(
        output,
        input_x,
        weights,
        slice_offsets,
        max_slice_size,
        num_slices,
        num_segments,
        seg_indptr,
        weight_indices,
        lora_ranks,
        scalings,
        permutation,
        base_output,
    )

    return output


def fused_moe_lora(
    output: torch.Tensor,
    qcurr_hidden_states: torch.Tensor,
    lora_a_stacked: List[torch.Tensor],
    lora_b_stacked: List[torch.Tensor],
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    max_lora_rank: int,
    top_k_num: int,
    lora_ids: torch.Tensor,
    adapter_enabled: torch.Tensor,
    shrink_block_size_m: int = 64,
    shrink_block_size_n: int = 64,
    shrink_block_size_k: int = 64,
    shrink_group_size_m: int = 8,
    shrink_num_warps: int = 4,
    shrink_num_stages: int = 2,
    shrink_split_k: int = 1,
    expand_block_size_m: int = 64,
    expand_block_size_n: int = 64,
    expand_block_size_k: int = 64,
    expand_group_size_m: int = 8,
    expand_num_warps: int = 4,
    expand_num_stages: int = 2,
    expand_split_k: int = 1,
    mul_routed_weight: bool = False,
    offset: int = 0,
) -> None:
    r"""Per-expert MoE LoRA forward: add the LoRA delta into an MoE intermediate buffer in place.

    Drop-in replacement for sglang's Triton ``fused_moe_lora``
    (``sglang/kernels/ops/lora/moe/fused_moe_lora_kernel.py``): the same positional signature,
    the same inputs and the same in-place result, computed by one fused XPU kernel (gather,
    shrink, expand and the add in one launch).

    For every route ``p = t * top_k + k`` that ``sorted_token_ids[l]`` lists (adapter ``l``,
    expert ``e = expert_ids[l, p_block]``) and every slice ``s``::

        h = A_s[l, e] @ x                      # x = qcurr_hidden_states[p // top_k] (gate_up)
                                               #   or qcurr_hidden_states[p] (down)
        d = B_s[l, e] @ h  (* topk_weights[t, k] if mul_routed_weight)
        output[t, k, offset + s*N : offset + (s+1)*N] += d

    with fp32 accumulation; ``h`` and ``d`` are rounded to the output dtype where the Triton
    kernel rounds them. LoRA scaling is expected to be folded into ``B`` (as sglang's memory
    pool does) and weights beyond an adapter's rank to be zero.

    Skipped (``output`` untouched): ``lora_ids == -1``, ``adapter_enabled[l] == 0``,
    ``expert_ids == -1``, padding entries (``>= M * top_k``) and blocks at or past
    ``num_tokens_post_padded[l]``.

    Parameters
    ----------
    output : torch.Tensor
        ``(>= M, top_k, W)`` float16 / bfloat16, unit last stride. Updated in place.
    qcurr_hidden_states : torch.Tensor
        ``(M, K)`` (one row per token, gate_up launch) or ``(M * top_k, K)`` (one row per
        route, down launch), same dtype as ``output``.
    lora_a_stacked : list of torch.Tensor
        1 or 2 slices of ``(max_loras, num_experts, max_lora_rank, K)``. Strided views are
        accepted (unit last stride); an expert stride of 0 (``expand``-ed shared-outer weights)
        is supported.
    lora_b_stacked : list of torch.Tensor
        Same number of slices, ``(max_loras, num_experts, N, max_lora_rank)``.
    topk_weights : torch.Tensor
        ``(M, top_k)`` router weights on XPU, float32 (any strides). Read only when
        ``mul_routed_weight``.
    sorted_token_ids, expert_ids, num_tokens_post_padded : torch.Tensor
        int32 LoRA alignment tensors (``moe_lora_align_block_size`` layout), shapes
        ``(max_loras, EM)``, ``(max_loras, EM // 64)`` and ``(max_loras,)``, with ``max_loras``
        at most the adapter dim of the weights. Their values are trusted as produced by
        ``moe_lora_align_block_size`` (expert ids in ``[-1, num_experts)``, route ids
        ``>= 0`` with ``M * top_k`` or more marking padding); they are not read back to the host.
    max_lora_rank : int
        Rank of the weight buffers (at most 128).
    top_k_num : int
        Experts per token (``topk_weights.shape[1]``).
    lora_ids : torch.Tensor
        int32 adapter ids to process, ``-1`` entries are skipped.
    adapter_enabled : torch.Tensor
        int32 or int64 with at least ``max_loras`` entries, nonzero for adapters with MoE LoRA
        weights.
    shrink_block_size_m, expand_block_size_m : int
        The alignment block size of ``sorted_token_ids`` / ``expert_ids``; must be 64.
    shrink_block_size_n ... expand_split_k : int
        Triton tuning knobs, accepted for signature compatibility and ignored.
    mul_routed_weight : bool
        Multiply the delta by ``topk_weights`` (down launch).
    offset : int
        First output column of slice 0.
    """
    if shrink_block_size_m != expand_block_size_m:
        raise ValueError(
            "fused_moe_lora: shrink_block_size_m and expand_block_size_m must both equal the "
            f"alignment block size, got {shrink_block_size_m} and {expand_block_size_m}"
        )
    torch.ops.sgl_kernel.fused_moe_lora_fwd(
        output,
        qcurr_hidden_states,
        list(lora_a_stacked),
        list(lora_b_stacked),
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        lora_ids,
        adapter_enabled,
        max_lora_rank,
        top_k_num,
        shrink_block_size_m,
        mul_routed_weight,
        offset,
    )
