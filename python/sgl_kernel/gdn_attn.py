from typing import Dict, Optional

import torch
from sgl_kernel.deepklox_flag import use_deepklox_api
from sgl_kernel.deepklox_utils import import_deepklox

# Headroom applied when (re)growing the cached workspace buffer, so a call
# that needs slightly more than the previous largest call doesn't force a
# reallocation on every subsequent call of a similar size.
_GDN_WS_HEADROOM = 1.25

# Persistent, grow-only workspace buffers for the fused GDN op, keyed by
# device and shared process-wide across every caller/layer that goes through
# this wrapper.
_gdn_ws_cache: Dict[torch.device, torch.Tensor] = {}


def _stream_key(device: torch.device) -> tuple[torch.device, int]:
    stream = torch.xpu.current_stream(device)
    return device, stream.sycl_queue


def _gdn_workspace_bytes_needed(
    num_prefills: int,
    num_decodes: int,
    non_spec_token: int,
    batch_size: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    tp_size: int,
    dtype: torch.dtype,
) -> int:
    """Compute the exact number of bytes `gdn_attention`'s C++ implementation
    will carve out of the workspace buffer for this call's shapes."""
    return torch.ops.sgl_kernel.gdn_attention_workspace_bytes_needed.default(
        num_prefills,
        num_decodes,
        non_spec_token,
        batch_size,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        tp_size,
        dtype,
    )


def _get_gdn_workspace(nbytes: int, device: torch.device) -> torch.Tensor:
    """Return a flat 1-D `torch.uint8` buffer with >= `nbytes` capacity on
    `device`, cached/grown (grow-only, with headroom) across calls."""
    key = _stream_key(device)
    cur = _gdn_ws_cache.get(key)
    if cur is None or cur.numel() < nbytes:
        new_numel = max(nbytes, int(nbytes * _GDN_WS_HEADROOM))
        cur = torch.empty(new_numel, dtype=torch.uint8, device=device)
        _gdn_ws_cache[key] = cur
    return cur


def gdn_attention(
    core_attn_out: torch.Tensor,
    z: torch.Tensor,
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    activation: str,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_prefills: int,
    num_decodes: int,
    num_spec_decodes: int,
    has_initial_state: Optional[torch.Tensor],
    non_spec_query_start_loc: Optional[torch.Tensor],
    non_spec_token_indx: Optional[torch.Tensor],
    non_spec_state_indices_tensor: Optional[torch.Tensor],
    spec_query_start_loc: Optional[torch.Tensor],
    spec_token_indx: Optional[torch.Tensor],
    spec_state_indices_tensor: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    num_actual_tokens: int,
    tp_size: int,
    reorder_input: bool,
) -> None:
    """Fused Gated-DeltaNet (GDN) attention for Intel Xe2 (BMG).

    Writes results in place into ``core_attn_out`` (and ``z``), and updates
    ``conv_state`` / ``ssm_state`` in place.
    """
    # todo: use split version in the sglang front end rather than 'gdn_attention'.
    # Currently we can use this part of code for testing.
    if (
        use_deepklox_api()
        and num_spec_decodes == 0
        and projected_states_qkvz.dtype == torch.bfloat16
    ):
        return _gdn_attention_deepklox(
            core_attn_out,
            z,
            projected_states_qkvz,
            projected_states_ba,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_state,
            ssm_state,
            conv_weights,
            conv_bias,
            activation,
            A_log,
            dt_bias,
            num_prefills,
            num_decodes,
            has_initial_state,
            non_spec_query_start_loc,
            non_spec_token_indx,
            non_spec_state_indices_tensor,
            num_actual_tokens,
            tp_size,
            reorder_input,
        )
    non_spec_token = (
        non_spec_token_indx.numel()
        if non_spec_token_indx is not None
        else num_actual_tokens
    )
    batch_size = (
        (non_spec_query_start_loc.numel() - 1)
        if non_spec_query_start_loc is not None
        else 0
    )
    nbytes = _gdn_workspace_bytes_needed(
        num_prefills,
        num_decodes,
        non_spec_token,
        batch_size,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        tp_size,
        projected_states_qkvz.dtype,
    )
    workspace: Optional[torch.Tensor] = None
    if nbytes > 0:
        workspace = _get_gdn_workspace(nbytes, projected_states_qkvz.device)
    torch.ops.sgl_kernel.gdn_attention.default(
        core_attn_out,
        z,
        projected_states_qkvz,
        projected_states_ba,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        conv_state,
        ssm_state,
        conv_weights,
        conv_bias,
        activation,
        A_log,
        dt_bias,
        num_prefills,
        num_decodes,
        num_spec_decodes,
        has_initial_state,
        non_spec_query_start_loc,
        non_spec_token_indx,
        non_spec_state_indices_tensor,
        spec_query_start_loc,
        spec_token_indx,
        spec_state_indices_tensor,
        num_accepted_tokens,
        num_actual_tokens,
        tp_size,
        reorder_input,
        workspace,
    )


def _gdn_attention_deepklox(
    core_attn_out: torch.Tensor,
    z: torch.Tensor,
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    activation: str,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_prefills: int,
    num_decodes: int,
    has_initial_state: Optional[torch.Tensor],
    query_start_loc: Optional[torch.Tensor],
    token_indx: Optional[torch.Tensor],
    cache_indices: Optional[torch.Tensor],
    num_actual_tokens: int,
    tp_size: int,
    reorder_input: bool,
) -> None:
    """Compose DeepKLOX convolution and delta-rule ops for non-spec batches."""
    if num_prefills + num_decodes == 0:
        return
    if query_start_loc is None or cache_indices is None:
        raise ValueError("GDN requires query_start_loc and cache_indices")
    if activation not in ("silu", "swish"):
        raise ValueError("GDN activation must be 'silu' or 'swish'")
    deepklox = import_deepklox()
    # tp_size is always 1 in the DeepKLOX GDN path.
    key_heads = num_k_heads
    value_heads = num_v_heads
    value_width = head_v_dim * value_heads // key_heads
    mixed = projected_states_qkvz[:num_actual_tokens]
    gates = projected_states_ba[:num_actual_tokens]
    if token_indx is not None:
        mixed = mixed.index_select(0, token_indx.long())
        gates = gates.index_select(0, token_indx.long())
    num_tokens = mixed.shape[0]
    if reorder_input:
        # Flat layout: qkvz is [q | k | v | z] and ba is [b | a], each over all heads.
        qkv_dim = 2 * key_heads * head_k_dim + value_heads * head_v_dim
        # causal_conv1d_update needs a contiguous x.
        mixed_qkv = mixed[:, :qkv_dim].contiguous()
        output_gate = mixed[:, qkv_dim:].reshape(num_tokens, value_heads, head_v_dim)
        beta, alpha = gates.split((value_heads, value_heads), dim=-1)
    else:
        # Head-interleaved layout: per k-head [q, k, v, z] and [b, a].
        query, key, value, output_gate = mixed.reshape(num_tokens, key_heads, -1).split(
            (head_k_dim, head_k_dim, value_width, value_width), dim=-1
        )
        mixed_qkv = torch.cat(
            [part.reshape(num_tokens, -1) for part in (query, key, value)], dim=-1
        )
        output_gate = output_gate.reshape(num_tokens, value_heads, head_v_dim)
        beta, alpha = gates.reshape(num_tokens, key_heads, 2, -1).unbind(2)
        beta = beta.reshape(num_tokens, value_heads)
        alpha = alpha.reshape(num_tokens, value_heads)
    history = has_initial_state
    if history is None:
        history = torch.ones_like(cache_indices, dtype=torch.bool)
    conv_args = dict(
        weight=conv_weights,
        bias=conv_bias,
        activation=activation,
        apply_qkv_split=True,
        num_q_heads=key_heads,
        num_k_heads=key_heads,
        num_v_heads=value_heads,
        head_q_dim=head_k_dim,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        apply_l2norm=False,
    )
    slots = cache_indices.long()
    # Xe3p needs channel-contiguous conv states; stage the used slots of a
    # dim-major pool (e.g. SGLang's [cache, dim, taps]) and scatter them back.
    staged = conv_state.stride(2) != 1
    if staged:
        conv_local = conv_state.index_select(0, slots).contiguous()
        conv_slots = torch.arange(slots.numel(), dtype=torch.int32, device=slots.device)
    else:
        conv_local = conv_state
        conv_slots = cache_indices
    if num_prefills:
        query, key, value = deepklox.causal_conv1d_fn(
            x=mixed_qkv.transpose(0, 1),
            conv_states=conv_local.transpose(1, 2),
            cache_indices=conv_slots,
            has_initial_state=history,
            query_start_loc=query_start_loc,
            **conv_args,
        )
    else:
        if staged:
            conv_local.masked_fill_(~history.view(-1, 1, 1), 0)
        else:
            initial = conv_state.index_select(0, slots)
            initial.masked_fill_(~history.view(-1, 1, 1), 0)
            conv_state.index_copy_(0, slots, initial)
        query, key, value = deepklox.causal_conv1d_update(
            x=mixed_qkv,
            conv_state=conv_local.transpose(1, 2),
            conv_state_indices=conv_slots,
            **conv_args,
        )
        # 2D x gives [batch, 1, heads, dim]; the delta rule takes token-major.
        query, key, value = (t.flatten(0, 1) for t in (query, key, value))
    if staged:
        conv_state.index_copy_(0, slots, conv_local)
    _gated_delta_rule_deepklox(
        core_attn_out[:num_actual_tokens],
        query,
        key,
        value,
        beta,
        alpha,
        A_log,
        dt_bias,
        ssm_state,
        query_start_loc,
        cache_indices,
        num_prefills,
        num_decodes,
        token_indx=token_indx,
        has_initial_state=history,
    )
    if token_indx is None:
        z[:num_tokens].copy_(output_gate)
    else:
        z.index_copy_(0, token_indx.long(), output_gate)


def _gated_delta_rule_legacy(
    core_attn_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    num_prefills: int,
    num_decodes: int,
    token_indx: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
) -> None:
    """Standalone GDN (Gated DeltaNet) recurrent op for plain (non-spec)
    prefill/decode -- the SSM-only half of what the fused ``gdn_attention``
    op does internally after conv1d. Exposed separately so callers can drive
    prefill/decode via ``causal_conv1d_fwd``/``causal_conv1d_update`` +
    this op, matching the same two-call convention CUDA/Triton/NPU/CPU
    already use for GDN, instead of the fused monolithic op.

    Writes the result in place into ``core_attn_out``, and updates
    ``ssm_state`` (the committed recurrent-state pool) in place -- unlike
    ``gated_delta_rule_verify``, there is no separate scratch pool here.

    Args:
        core_attn_out: ``[total_seqlen, num_v_heads, head_v_dim]``.
        q/k: ``[total_seqlen, num_k_heads, head_k_dim]``.
        v: ``[total_seqlen, num_v_heads, head_v_dim]``.
        b/a: ``[total_seqlen, num_v_heads]``.
        ssm_state: committed pool, ``[cache_batch_size, num_v_heads,
            head_v_dim, head_k_dim]``, updated in place at the rows named by
            ``cache_indices``.
        query_start_loc: ``[num_prefills + num_decodes + 1]`` int32, cu_seqlen
            boundaries (same convention as the standalone conv1d ops).
        cache_indices: ``[num_prefills + num_decodes]`` int32, row into
            ``ssm_state`` per sequence.
        num_prefills/num_decodes: sequence-count split of ``query_start_loc``;
            every prefill sequence may have length > 1, every decode sequence
            has length exactly 1.
        token_indx: optional ``[total_seqlen]`` remap from local to global
            token position for ``core_attn_out``.
        has_initial_state: optional ``[num_prefills + num_decodes]`` bool; if
            provided, sequences with ``False`` start from a zero state
            instead of seeding from ``ssm_state[cache_indices[i]]``.
    """
    torch.ops.sgl_kernel.gated_delta_rule.default(
        core_attn_out,
        q,
        k,
        v,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        query_start_loc,
        token_indx,
        cache_indices,
        has_initial_state,
        num_prefills,
        num_decodes,
    )


def _gated_delta_rule_verify_legacy(
    core_attn_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    intermediate_states_buffer: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    cache_steps: int,
    token_indx: Optional[torch.Tensor] = None,
    retrieve_parent_token: Optional[torch.Tensor] = None,
) -> None:
    """Standalone GDN (Gated DeltaNet) recurrent ``target_verify`` op for
    speculative decoding, using SGLang's native verify convention (matches
    the Triton/KDA recurrent verify kernels): seeds this round's initial
    state from the COMMITTED ``ssm_state`` pool via a plain 1D
    ``cache_indices`` (same convention as decode/extend), and snapshots every
    draft position's post-update state into ``intermediate_states_buffer``
    (indexed by ``intermediate_state_indices`` + ``cache_steps``) instead of
    writing into the committed pool. ``ssm_state`` is never mutated by this
    op -- the caller commits the accepted-length snapshot into it afterwards,
    once acceptance is known (mirrors SGLang's
    ``update_mamba_state_after_mtp_verify``).

    Writes results in place into ``core_attn_out`` and
    ``intermediate_states_buffer``.

    Args:
        core_attn_out: ``[num_spec_decodes * num_spec_tokens, num_v_heads,
            head_v_dim]``.
        q/k: ``[num_spec_decodes * num_spec_tokens, num_k_heads, head_k_dim]``.
        v: ``[num_spec_decodes * num_spec_tokens, num_v_heads, head_v_dim]``.
        b/a: ``[num_spec_decodes * num_spec_tokens, num_v_heads]``.
        ssm_state: committed pool, ``[cache_batch_size, num_v_heads,
            head_v_dim, head_k_dim]``.
        cache_indices: ``[num_spec_decodes]`` int32, row into ``ssm_state``
            used to seed this round's initial state.
        intermediate_states_buffer: ``[scratch_rows, cache_steps,
            num_v_heads, head_v_dim, head_k_dim]``, contiguous.
        intermediate_state_indices: ``[num_spec_decodes]`` int32, row into
            ``intermediate_states_buffer``.
        cache_steps: capacity (in steps) of each scratch row; must be
            ``>= num_spec_tokens``.
        token_indx: optional ``[num_spec_decodes * num_spec_tokens]`` remap
            from local to global token position for ``core_attn_out``.
        retrieve_parent_token: optional ``[num_spec_decodes,
            num_spec_tokens]`` int32 or int64 EAGLE-tree parent-step index per draft
            position; ``None`` selects the (faster) linear-chain path.
    """
    torch.ops.sgl_kernel.gated_delta_rule_verify.default(
        core_attn_out,
        q,
        k,
        v,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        cache_indices,
        intermediate_states_buffer,
        intermediate_state_indices,
        cache_steps,
        token_indx,
        retrieve_parent_token,
    )


# ---------------------------------------------------------------------------
# deepklox backends of gated_delta_rule / gated_delta_rule_verify, selected
# with USE_DEEPKLOX. Same parameters and in-place results as the native ops;
# both normalize q/k per head and use scale 1/sqrt(head_k_dim), as deepklox's
# kernels do with use_qk_l2norm and the default scale.
# ---------------------------------------------------------------------------


def _copy_result(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Put a deepklox op's returned output into `dst`. The ops take a
    pre-allocated `output`, but some deepklox versions return a tensor of
    their own instead of writing into it."""
    if src.data_ptr() != dst.data_ptr():
        dst.copy_(src.view_as(dst))


def _gated_delta_rule_deepklox(
    core_attn_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    num_prefills: int,
    num_decodes: int,
    token_indx: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
) -> None:
    """Same contract as `_gated_delta_rule_legacy`. Prefill sequences run
    deepklox's chunk_gated_delta_rule and decode sequences its
    gated_delta_rule_decode, both with the gating fused in-kernel.

    Decode sequences follow the prefill sequences and hold one token each, so
    the decode tokens are the last `num_decodes` rows; no offsets are read
    back to the host.
    """
    deepklox = import_deepklox()
    # deepklox reads contiguous inputs; q/k/v/a/b may be views of a projection.
    q, k, v, a, b = (t.contiguous() for t in (q, k, v, a, b))
    num_tokens = q.shape[0]
    num_prefill_tokens = num_tokens - num_decodes
    out = core_attn_out if token_indx is None else torch.empty_like(core_attn_out)

    if num_prefills:
        tokens = slice(0, num_prefill_tokens)
        slots = cache_indices[:num_prefills].long()
        # The prefill kernel reads a contiguous float32 state and writes the
        # end state per sequence, so gather the slots here and scatter after.
        initial = ssm_state.index_select(0, slots).float()
        if has_initial_state is not None:
            fresh = ~has_initial_state[:num_prefills]
            initial.masked_fill_(fresh.view(-1, 1, 1, 1), 0.0)
        final = torch.empty_like(initial)
        prefill_out, final = deepklox.chunk_gated_delta_rule(
            q[tokens],
            k[tokens],
            v[tokens],
            g=a[tokens],
            beta=b[tokens],
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=query_start_loc[: num_prefills + 1].long(),
            use_qk_l2norm_in_kernel=True,
            output=out[tokens],
            output_state=final,
            use_fused_gdn_gating=True,
            A_log=A_log,
            dt_bias=dt_bias,
        )
        _copy_result(out[tokens], prefill_out)
        ssm_state.index_copy_(0, slots, final.to(ssm_state.dtype))

    if num_decodes:
        tokens = slice(num_prefill_tokens, num_tokens)
        slots = cache_indices[num_prefills:]
        if has_initial_state is not None:
            # deepklox's decode takes a negative read slot as padding (zero
            # output, no write), not as "no history", so zero the slots of the
            # sequences that start without a state instead.
            keep = has_initial_state[num_prefills:].view(-1, 1, 1, 1)
            decode_slots = slots.long()
            ssm_state.index_copy_(
                0,
                decode_slots,
                ssm_state.index_select(0, decode_slots) * keep.to(ssm_state.dtype),
            )
        decode_out, _ = deepklox.gated_delta_rule_decode(
            q=q[tokens].unsqueeze(1),
            k=k[tokens].unsqueeze(1),
            v=v[tokens].unsqueeze(1),
            state=None,
            A_log=A_log,
            a=a[tokens].unsqueeze(1),
            dt_bias=dt_bias,
            b=b[tokens].unsqueeze(1),
            output=out[tokens].unsqueeze(1),
            use_qk_l2norm=True,
            initial_state=ssm_state,
            initial_state_indices=slots,
            output_state_indices=slots,
        )
        _copy_result(out[tokens], decode_out)

    if token_indx is not None:
        core_attn_out.index_copy_(0, token_indx.long(), out)


def _gated_delta_rule_verify_deepklox(
    core_attn_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    intermediate_states_buffer: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    cache_steps: int,
    token_indx: Optional[torch.Tensor] = None,
    retrieve_parent_token: Optional[torch.Tensor] = None,
) -> None:
    """Same contract as `_gated_delta_rule_verify_legacy`, for a linear draft
    chain, on deepklox's gated_delta_rule_mtp. deepklox has no EAGLE-tree
    verify, so `retrieve_parent_token` raises NotImplementedError.
    """
    if retrieve_parent_token is not None:
        raise NotImplementedError(
            "gated_delta_rule_verify: tree verify (retrieve_parent_token) is "
            "not supported by deepklox"
        )
    q, k, v, a, b = (t.contiguous() for t in (q, k, v, a, b))
    num_seqs = cache_indices.shape[0]
    num_steps = q.shape[0] // num_seqs
    num_v_heads, head_v_dim, head_k_dim = ssm_state.shape[1:]
    # deepklox captures every step's state per sequence; the native op writes
    # them to intermediate_state_indices rows of the scratch buffer.
    steps = torch.empty(
        (num_seqs, num_steps, num_v_heads, head_v_dim, head_k_dim),
        dtype=ssm_state.dtype,
        device=ssm_state.device,
    )
    out = torch.empty_like(core_attn_out)
    mtp_out, _ = import_deepklox().gated_delta_rule_mtp(
        q=q.view(num_seqs, num_steps, *q.shape[1:]),
        k=k.view(num_seqs, num_steps, *k.shape[1:]),
        v=v.view(num_seqs, num_steps, *v.shape[1:]),
        initial_state=ssm_state,
        initial_state_indices=cache_indices,
        A_log=A_log,
        a=a.view(num_seqs, num_steps, -1),
        dt_bias=dt_bias,
        b=b.view(num_seqs, num_steps, -1),
        output=out.view(num_seqs, num_steps, *out.shape[1:]),
        intermediate_states_buffer=steps,
        disable_state_update=True,
        use_qk_l2norm=True,
    )
    _copy_result(out, mtp_out)
    intermediate_states_buffer[intermediate_state_indices.long(), :num_steps] = (
        steps.to(intermediate_states_buffer.dtype)
    )
    if token_indx is None:
        core_attn_out.copy_(out)
    else:
        core_attn_out.index_copy_(0, token_indx.long(), out)


def gated_delta_rule(*args, **kwargs) -> None:
    """GDN recurrent op over mixed prefill and decode sequences; see
    `_gated_delta_rule_legacy`. Native kernel by default, deepklox's with
    `use_deepklox_api()`."""
    impl = (
        _gated_delta_rule_deepklox if use_deepklox_api() else _gated_delta_rule_legacy
    )
    return impl(*args, **kwargs)


def gated_delta_rule_verify(*args, **kwargs) -> None:
    """GDN target-verify op for speculative decoding; see
    `_gated_delta_rule_verify_legacy`. Native kernel by default, deepklox's
    with `use_deepklox_api()` (linear draft chains only)."""
    impl = (
        _gated_delta_rule_verify_deepklox
        if use_deepklox_api()
        else _gated_delta_rule_verify_legacy
    )
    return impl(*args, **kwargs)
