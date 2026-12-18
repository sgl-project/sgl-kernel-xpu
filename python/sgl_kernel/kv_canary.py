# KV-cache canary kernels for Intel XPU, used by SGLang's kv-canary
# (python/sglang/kernels/ops/kv_canary). Each op takes the same arguments, in
# the same order, as the matching SGLang CUDA JIT wrapper, so SGLang calls them
# with one shared argument list. None of them reads device memory on the host,
# so they can be captured in an XPU graph.

from typing import Optional

import torch


def kv_canary_plan_entries(
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    full_to_swa_index_mapping: Optional[torch.Tensor],
    verify_offsets_scratch: torch.Tensor,
    verify_enable: torch.Tensor,
    req_to_verify_expected_tokens: Optional[torch.Tensor],
    req_to_verify_expected_tokens_valid_lens: Optional[torch.Tensor],
    out_verify_slot_indices: torch.Tensor,
    out_verify_expected_tokens: torch.Tensor,
    out_verify_expected_positions: torch.Tensor,
    out_verify_prev_slot_indices: torch.Tensor,
    kv_token_id_vs_position_offset: int,
    swa_window_size: int,
) -> None:
    """Scatter one verify entry per (req, prefix position) into the verify plan.

    Matches SGLang's ``PlanEntriesKernel``: ``verify_offsets_scratch`` is the
    per-request prefix sum written by the plan offsets kernel, and nothing is
    written when ``verify_enable[0] == 0``.
    """
    torch.ops.sgl_kernel.kv_canary_plan_entries.default(
        req_pool_indices,
        prefix_lens,
        req_to_token,
        full_to_swa_index_mapping,
        verify_offsets_scratch,
        verify_enable,
        req_to_verify_expected_tokens,
        req_to_verify_expected_tokens_valid_lens,
        out_verify_slot_indices,
        out_verify_expected_tokens,
        out_verify_expected_positions,
        out_verify_prev_slot_indices,
        int(kv_token_id_vs_position_offset),
        int(swa_window_size),
    )


def kv_canary_verify(
    canary_buf: torch.Tensor,
    verify_slot_indices: torch.Tensor,
    verify_expected_tokens: torch.Tensor,
    verify_expected_positions: torch.Tensor,
    verify_prev_slot_indices: torch.Tensor,
    verify_num_valid: torch.Tensor,
    verify_enable: torch.Tensor,
    kernel_kind: int,
    violation_ring: torch.Tensor,
    violation_write_index: torch.Tensor,
    slot_run_counter: torch.Tensor,
    kernel_run_counter: torch.Tensor,
    real_kv_buf_0: torch.Tensor,
    real_kv_buf_1: torch.Tensor,
    real_kv_buf_2: torch.Tensor,
    real_kv_buf_3: torch.Tensor,
    real_kv_source_params: torch.Tensor,
    num_sources: int,
    real_kv_hash_mode: int,
    check_verify_expected_token: bool,
) -> None:
    """Check each planned slot's chain hash, position, token and real-KV hash.

    Matches SGLang's ``CanaryVerifyKernel<check_verify_expected_token>``.
    ``real_kv_source_params`` is the CPU int32 ``[4, 3]`` table of
    ``(page_size, num_bytes_per_token, read_bytes)``; unused buffer slots can be
    any 2-D uint8 XPU tensor since only the first ``num_sources`` are read.
    """
    torch.ops.sgl_kernel.kv_canary_verify.default(
        canary_buf,
        verify_slot_indices,
        verify_expected_tokens,
        verify_expected_positions,
        verify_prev_slot_indices,
        verify_num_valid,
        verify_enable,
        int(kernel_kind),
        violation_ring,
        violation_write_index,
        slot_run_counter,
        kernel_run_counter,
        real_kv_buf_0,
        real_kv_buf_1,
        real_kv_buf_2,
        real_kv_buf_3,
        real_kv_source_params,
        int(num_sources),
        int(real_kv_hash_mode),
        bool(check_verify_expected_token),
    )


def kv_canary_write(
    canary_buf: torch.Tensor,
    write_offsets: torch.Tensor,
    write_seed_slot_indices: torch.Tensor,
    write_num_valid_reqs: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    kernel_kind: int,
    enable_write_input_assert: bool,
    expected_input_tokens: Optional[torch.Tensor],
    expected_input_positions: Optional[torch.Tensor],
    violation_ring: torch.Tensor,
    violation_write_index: torch.Tensor,
    slot_run_counter: torch.Tensor,
    kernel_run_counter: torch.Tensor,
    enable_chain_position_assert: torch.Tensor,
    real_kv_buf_0: torch.Tensor,
    real_kv_buf_1: torch.Tensor,
    real_kv_buf_2: torch.Tensor,
    real_kv_buf_3: torch.Tensor,
    real_kv_source_params: torch.Tensor,
    num_sources: int,
    real_kv_hash_mode: int,
) -> None:
    """Advance each request's chain hash and store its canary slots.

    Matches SGLang's ``canary_write_step_cuda``: requests run in parallel, so
    requests must not seed from or write to each other's slots in one launch.
    """
    torch.ops.sgl_kernel.kv_canary_write.default(
        canary_buf,
        write_offsets,
        write_seed_slot_indices,
        write_num_valid_reqs,
        input_ids,
        positions,
        out_cache_loc,
        int(kernel_kind),
        bool(enable_write_input_assert),
        expected_input_tokens,
        expected_input_positions,
        violation_ring,
        violation_write_index,
        slot_run_counter,
        kernel_run_counter,
        enable_chain_position_assert,
        real_kv_buf_0,
        real_kv_buf_1,
        real_kv_buf_2,
        real_kv_buf_3,
        real_kv_source_params,
        int(num_sources),
        int(real_kv_hash_mode),
    )


def kv_canary_info(
    canary_buf: torch.Tensor,
    out_cache_loc: torch.Tensor,
    next_token_ids: torch.Tensor,
    accept_lens: torch.Tensor,
    has_accept_lens: int,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    min_ps: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Hash each sampled token with its slot's chain hash and sampling params.

    Matches SGLang's ``canary_info_cuda``: ``out`` is 0 where the slot is
    negative or the column is past ``accept_lens[row]`` (when
    ``has_accept_lens``). ``accept_lens`` is ignored, so any int32 tensor can be
    passed, when ``has_accept_lens == 0``.
    """
    torch.ops.sgl_kernel.kv_canary_info.default(
        canary_buf,
        out_cache_loc,
        next_token_ids,
        accept_lens,
        int(has_accept_lens),
        temperatures,
        top_ps,
        top_ks,
        min_ps,
        out,
    )
