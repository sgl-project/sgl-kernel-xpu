#!/usr/bin/env bash
# Run the deepklox integration tests against the installed sgl_kernel and
# deepklox, on an Xe3P (CRI) device. See README.md in this directory.
#
# Usage (from anywhere):
#   bash tests/deepklox/run_deepklox_tests.sh
#
# Environment:
#   RUNS="numerics moe_deepklox"   only these runs (default: all, see below)
#   PYTEST_EXTRA="-x"              extra pytest arguments
#   LOG_DIR=/some/dir              logs (default: tests/deepklox/logs/<time>)
#   MOE_FULL=1                     native run: all of test_moe_gemm.py, not the sample

set -uo pipefail

DEEPKLOX_TESTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TESTS_DIR=$(dirname "$DEEPKLOX_TESTS")
RUNS=${RUNS:-}
PYTEST_EXTRA=${PYTEST_EXTRA:-}
LOG_DIR=${LOG_DIR:-"$DEEPKLOX_TESTS/logs/$(date +%Y%m%d_%H%M%S)"}
SUMMARY="$LOG_DIR/SUMMARY.txt"

cd "$TESTS_DIR" || exit 1
mkdir -p "$LOG_DIR"
: > "$SUMMARY"

# ---------------------------------------------------------------------------
# Environment report
# ---------------------------------------------------------------------------

{
    echo "date:            $(date -Iseconds)"
    echo "host:            $(hostname)"
    echo "checkout:        $(git -C "$TESTS_DIR" log -1 --format='%h %s' 2>/dev/null)"
    python - << 'EOF'
import importlib.metadata as md
import os

import torch

print(f"torch:           {torch.__version__}")
print(f"xpu available:   {torch.xpu.is_available()}")
if torch.xpu.is_available():
    print(f"device:          {torch.xpu.get_device_name(0)}")
for dist in ("sgl-kernel", "deepklox"):
    try:
        print(f"{dist + ':':16} {md.version(dist)}")
    except md.PackageNotFoundError:
        print(f"{dist + ':':16} NOT INSTALLED")
os.chdir("/")  # report the installed packages, not a source tree
for module in ("sgl_kernel", "deepklox"):
    try:
        print(f"{module + ' path:':16} {os.path.dirname(__import__(module).__file__)}")
    except Exception as e:  # report only; the runs below show the impact
        print(f"{module + ' import:':16} FAILED ({e})")
EOF
} | tee "$LOG_DIR/ENV.txt"

# ---------------------------------------------------------------------------
# Test sets
# ---------------------------------------------------------------------------

FA_MLA_TESTS=(
    test_flash_attention.py
    test_flash_mla_sparse_fwd.py
    test_flash_mla_with_kvcache.py
)
MHC_TESTS=(
    test_mhc_pre.py
    test_hc_post.py
    test_hc_head.py
    test_mhc_fused_post_pre.py
    test_hc_pre_fuse.py
    test_hc_split_sinkhorn.py
    test_hc_pre_gemm_sqr_sum.py
)
GDN_TESTS=(
    test_causal_conv1d.py
    test_gated_delta_rule.py
    test_gated_delta_rule_verify.py
    test_gdn_attention.py
    test_gdn_attention_wrapper.py
    test_gdn_attention_workspace.py
)
# A sample of test_moe_gemm.py: fused bf16 with each activation and bias
# dtype, small and large routing, and native MXFP4. Its act ids number every
# case; id % 4 is the activation: 0 silu, 1 gelu, 3 relu2.
MOE_GEMM_SAMPLE=(
    "test_moe_gemm.py::test_moe_gemm[1-1-8-1024-512-False-act0-2.5]"
    "test_moe_gemm.py::test_moe_gemm[33-2-8-1024-512-False-act1008-2.5]"
    "test_moe_gemm.py::test_moe_gemm[33-2-8-1024-512-False-act1009-2.5]"
    "test_moe_gemm.py::test_moe_gemm[33-2-8-1024-512-False-act1011-2.5]"
    "test_moe_gemm.py::test_moe_gemm[33-2-8-1024-512-bfloat16-act1012-2.5]"
    "test_moe_gemm.py::test_moe_gemm[33-2-8-1024-512-float32-act1017-2.5]"
    "test_moe_gemm.py::test_moe_gemm[222-6-64-4096-1024-False-act2136-2.5]"
    "test_moe_gemm.py::test_moe_gemm[64-6-64-1024-4096-bfloat16-act1684-2.5]"
    "test_moe_gemm.py::test_moe_gemm_mxfp4_weights[33-2-8-1024-512]"
    "test_moe_gemm.py::test_moe_gemm_mxfp4_weights[222-6-64-1024-512]"
)
if [[ "${MOE_FULL:-0}" == 1 ]]; then
    MOE_GEMM_SAMPLE=(test_moe_gemm.py)
fi

# run_tests <name> <USE_DEEPKLOX> <test files or node ids...>
run_tests() {
    local name=$1 flag=$2
    shift 2
    if [[ -n "$RUNS" && " $RUNS " != *" $name "* ]]; then
        return
    fi
    echo
    echo "=== $name (USE_DEEPKLOX=$flag) ==="
    # shellcheck disable=SC2086
    USE_DEEPKLOX=$flag SGL_RUN_DSV4_SHAPE_TEST=1 python -m pytest \
        -v -rfEs -p no:cacheprovider --continue-on-collection-errors \
        --junitxml="$LOG_DIR/$name.xml" $PYTEST_EXTRA "$@" \
        > "$LOG_DIR/$name.log" 2>&1
    local rc=$?
    local result
    result=$(grep -E '^=+ .*(passed|failed|error|skipped|no tests ran).* =+$' "$LOG_DIR/$name.log" | tail -1)
    printf '%-22s USE_DEEPKLOX=%s  rc=%-3s %s\n' \
        "$name" "$flag" "$rc" "${result:-<no pytest summary, see $name.log>}" | tee -a "$SUMMARY"
}

# API contract: flag routing, argument guards, native/deepklox signature
# parity, how the backends map native calls onto deepklox, and the
# deepklox-only APIs. Most of these need no XPU.
run_tests deepklox_api 0 deepklox/test_flash_attn_deepklox_api.py \
    deepklox/test_deepklox_api_parity.py deepklox/test_deepklox_backends.py \
    deepklox/test_mhc_deepklox.py
run_tests contract 0 deepklox/test_deepklox_hc_ops.py deepklox/test_sage_attn_api.py
# Results through sgl_kernel against torch references (GDN, QSA, mHC, HC).
run_tests numerics 0 deepklox/test_deepklox_gdn_numerics.py \
    deepklox/test_deepklox_qsa_numerics.py deepklox/test_deepklox_mhc_numerics.py \
    deepklox/test_deepklox_hc_numerics.py deepklox/test_deepklox_sage_attn_numerics.py \
    deepklox/test_dsv41_kv_insert_deepklox.py
run_tests moe_deepklox 1 deepklox/test_moe_deepklox.py
# Native UTs of every file the integration touches, flag off.
run_tests native 0 "${FA_MLA_TESTS[@]}" "${MHC_TESTS[@]}" "${GDN_TESTS[@]}" \
    "${MOE_GEMM_SAMPLE[@]}" test_fused_experts_mxfp4_dsv4_shapes.py \
    test_cutlass_moe.py test_mxfp8_blockwise_moe.py::TestCutlassFusedExpertsMXFP8
# Native UTs of the ops with a deepklox backend, flag on. (The native GDN
# and QSA MQA tests call torch.ops directly, so they never reach deepklox;
# test_deepklox_gdn_numerics.py and test_deepklox_qsa_numerics.py cover it.)
run_tests existing_on_deepklox 1 "${FA_MLA_TESTS[@]}" \
    test_mhc_pre.py test_hc_head.py test_mhc_fused_post_pre.py \
    test_causal_conv1d.py test_qsa_sparse_attention.py \
    test_moe_gemm.py::test_moe_gemm_mxfp4_weights \
    test_moe_gemm.py::test_moe_gemm_fp8_w8a16_block_weights \
    test_fused_experts_mxfp4_dsv4_shapes.py

echo
echo "========== SUMMARY ($LOG_DIR) =========="
cat "$SUMMARY"
