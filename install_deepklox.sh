#!/usr/bin/env bash
# Build and install deepklox (applications.ai.gpu.deepklox) for the
# sgl-kernel-xpu deepklox integration (USE_DEEPKLOX=1). Xe3P (CRI) only.
#
# deepklox is built into the active Python environment against the torch that
# is already installed there, so sgl-kernel-xpu and deepklox share one torch.
# An already installed deepklox is uninstalled before the build.
#
# Usage:
#   bash install_deepklox.sh                                  # clone if needed
#   DEEPKLOX_DIR=/path/to/applications.ai.gpu.deepklox bash install_deepklox.sh
#
# Environment:
#   DEEPKLOX_DIR=/abs/path   deepklox checkout (default: ../applications.ai.gpu.deepklox
#                            next to this sgl-kernel-xpu checkout); cloned from
#                            DEEPKLOX_REPO when the directory does not exist
#   DEEPKLOX_REPO=<url>      repository to clone (default: intel-innersource
#                            applications.ai.gpu.deepklox; needs access rights)
#   DEEPKLOX_REF=<ref>       commit/branch to check out first (default: keep HEAD,
#                            the default branch for a fresh clone)
#   ONEAPI_SETVARS=/path     oneAPI setvars.sh, sourced when icpx is not on PATH
#                            (default: /opt/intel/oneapi/setvars.sh)
#   DEEPKLOX_KERNELS="..."   deepklox kernel groups to build (default: the ones
#                            sgl-kernel-xpu calls, see below)
#   DEEPKLOX_SAGEATTN_V1=1 / DEEPKLOX_SAGEATTN_V2=1
#                            also build SageAttention V1 / V2 (default: off; only
#                            V3 is called)
#   CLEAN=0                  keep deepklox's build/ directory (default: remove it,
#                            so a change of build flags takes effect)
#   MAX_JOBS / SYCL_THREADS  compile parallelism; about 5 GB per job, so use
#                            e.g. MAX_JOBS=4 SYCL_THREADS=2 on a small host
#   PIP_TOOL=auto|pip|uv     installer (default auto: `python -m pip` when the
#                            environment has pip, else `uv pip`, as in a uv venv)

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEEPKLOX_DIR=${DEEPKLOX_DIR:-"$SCRIPT_DIR/../applications.ai.gpu.deepklox"}
DEEPKLOX_REPO=${DEEPKLOX_REPO:-https://github.com/intel-innersource/applications.ai.gpu.deepklox}
DEEPKLOX_REF=${DEEPKLOX_REF:-}
ONEAPI_SETVARS=${ONEAPI_SETVARS:-/opt/intel/oneapi/setvars.sh}
CLEAN=${CLEAN:-1}
PIP_TOOL=${PIP_TOOL:-auto}
# The groups behind sgl-kernel-xpu's deepklox paths: FA (mha_*), sparse MLA,
# the indexer's paged MQA logits (mqa_logits), mHC, GDN (gdn + causal_conv1d),
# QSA, HC, the MoE grouped GEMM, SageAttention V3 (sageattn) and norm (the
# DeepSeek-V4.1 v41_new KV insert).
DEEPKLOX_KERNELS=${DEEPKLOX_KERNELS:-"mha_prefill,mha_decode,sparse_mla_prefill,sparse_mla_decode,mqa_logits,mhc,gdn,causal_conv1d,qsa,hc,moe_gemm,sageattn,norm"}
# sgl-kernel-xpu calls only SageAttention V3 (pure and hybrid, on by default in
# deepklox), so skip the V1/V2 families of the sageattn group unless asked for.
DEEPKLOX_SAGEATTN_V1=${DEEPKLOX_SAGEATTN_V1:-0}
DEEPKLOX_SAGEATTN_V2=${DEEPKLOX_SAGEATTN_V2:-0}

log() { echo "[install_deepklox] $*"; }
die() {
    echo "[install_deepklox] error: $*" >&2
    exit 1
}

if [[ ! -e "$DEEPKLOX_DIR" ]]; then
    log "cloning $DEEPKLOX_REPO into $DEEPKLOX_DIR"
    git clone "$DEEPKLOX_REPO" "$DEEPKLOX_DIR" ||
        die "clone of $DEEPKLOX_REPO failed (access rights? set DEEPKLOX_REPO or DEEPKLOX_DIR)"
fi
[[ -d "$DEEPKLOX_DIR/.git" || -f "$DEEPKLOX_DIR/.git" ]] ||
    die "$DEEPKLOX_DIR exists but is not a deepklox checkout; set DEEPKLOX_DIR"
DEEPKLOX_DIR=$(cd "$DEEPKLOX_DIR" && pwd)

# 1. Toolchain and Python environment -----------------------------------------
if ! command -v icpx > /dev/null; then
    [[ -f "$ONEAPI_SETVARS" ]] ||
        die "icpx is not on PATH and $ONEAPI_SETVARS does not exist; set ONEAPI_SETVARS"
    log "sourcing $ONEAPI_SETVARS"
    # setvars.sh reads unset variables, so relax -u while it runs.
    set +u
    # shellcheck disable=SC1090
    source "$ONEAPI_SETVARS" > /dev/null
    set -u
fi
PYTHON=$(command -v python) || die "python is not on PATH; activate the environment first"
"$PYTHON" - << 'EOF' || die "torch with XPU support is not importable from $PYTHON"
import torch

assert torch.xpu.is_available(), "torch.xpu is not available"
print(
    f"[install_deepklox] torch {torch.__version__} at {torch.__file__}, "
    f"device {torch.xpu.get_device_name(0)}"
)
EOF

# Every install goes to $PYTHON's environment. A uv venv has no pip by
# default, and a `pip` on PATH may belong to another interpreter, so pip runs
# as `$PYTHON -m pip`, and uv is pointed at $PYTHON explicitly.
if [[ "$PIP_TOOL" == auto ]]; then
    if "$PYTHON" -m pip --version > /dev/null 2>&1; then
        PIP_TOOL=pip
    elif command -v uv > /dev/null; then
        PIP_TOOL=uv
    else
        die "$PYTHON has no pip and uv is not on PATH"
    fi
fi
case $PIP_TOOL in
    pip) ;;
    uv) command -v uv > /dev/null || die "PIP_TOOL=uv but uv is not on PATH" ;;
    *) die "PIP_TOOL must be auto, pip or uv, got $PIP_TOOL" ;;
esac
log "installing into $PYTHON with $PIP_TOOL"

# pip_cmd <subcommand> [args...]: run a pip subcommand for $PYTHON, from / so
# a deepklox source tree in the current directory is never mistaken for the
# installed package.
pip_cmd() {
    local subcommand=$1
    shift
    if [[ "$PIP_TOOL" == uv ]]; then
        (cd / && uv pip "$subcommand" --python "$PYTHON" "$@")
    else
        (cd / && "$PYTHON" -m pip "$subcommand" "$@")
    fi
}

# 2. Source --------------------------------------------------------------------
cd "$DEEPKLOX_DIR"
if [[ -n "$DEEPKLOX_REF" ]]; then
    log "checking out $DEEPKLOX_REF"
    git checkout -q "$DEEPKLOX_REF"
fi
# internal-sycl-tla is an Intel-internal repository; it needs access rights.
git submodule update --init third-party/internal-sycl-tla
# A dirty tree gives a `.d<date>` version suffix, which hides what was built.
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    die "$DEEPKLOX_DIR has uncommitted changes; commit or stash them first"
fi
COMMIT=$(git rev-parse --short=7 HEAD)
log "deepklox $COMMIT: $(git log -1 --format='%ad %s' --date=short)"

# 3. Build dependencies ----------------------------------------------------------
# Not `pip install -r requirements.txt`: it pins torch==2.12.0+xpu and would
# replace the environment's torch.
pip_cmd install -q cmake ninja wheel build packaging setuptools psutil typing_extensions pytest

# 4. Build and install -----------------------------------------------------------
# Remove any installed deepklox first, so a failed build cannot leave an old
# one behind for the tests to pick up.
if pip_cmd show deepklox > /dev/null 2>&1; then
    log "uninstalling deepklox $(pip_cmd show deepklox | awk '/^Version:/ {print $2}')"
    if [[ "$PIP_TOOL" == uv ]]; then
        pip_cmd uninstall deepklox # uv does not prompt
    else
        pip_cmd uninstall -y deepklox
    fi
else
    log "no deepklox installed"
fi
if [[ "$CLEAN" == 1 ]]; then
    # DEEPKLOX_FORCE_BUILD only skips prebuilt wheels; it does not clear build/.
    log "removing $DEEPKLOX_DIR/build"
    rm -rf build
fi
# DEEPKLOX_MHA_SYCL_TLA=0: the default SYCL-TLA MHA backend rejects varlen,
# local attention and attention sinks, and sgl-kernel-xpu's FA path calls the
# varlen API, so it needs the in-tree MHA backend.
log "building kernel groups: $DEEPKLOX_KERNELS"
DEEPKLOX_ENABLED_KERNELS="$DEEPKLOX_KERNELS" \
    GPU_ARCHS=native \
    DEEPKLOX_MHA_SYCL_TLA=0 \
    DEEPKLOX_SAGEATTN_V1="$DEEPKLOX_SAGEATTN_V1" \
    DEEPKLOX_SAGEATTN_V2="$DEEPKLOX_SAGEATTN_V2" \
    pip_cmd install --no-build-isolation -v "$DEEPKLOX_DIR"

# 5. Verify ----------------------------------------------------------------------
cd / # import the installed package, not the source tree
EXPECTED_COMMIT=$COMMIT "$PYTHON" - << 'EOF'
import importlib.metadata as md
import os

import deepklox
from deepklox import _C

version = md.version("deepklox")
commit = os.environ["EXPECTED_COMMIT"]
print(f"[install_deepklox] deepklox {version} at {os.path.dirname(deepklox.__file__)}")
assert f"+g{commit}" in version, f"installed version {version} is not commit {commit}"
assert ".d" not in version.split("+g", 1)[1], f"{version} was built from a dirty tree"
assert _C.is_xe3p(), "deepklox was not built for Xe3P"

# One compiled entry point per kernel group sgl-kernel-xpu uses.
ops = {
    "mha_prefill/mha_decode": "fwd",
    "sparse_mla_*": "sparse_decode_fwd",
    "mhc": "mhc_pre",
    "gdn": "chunk_gated_delta_rule",
    "qsa": "qsa_sparse_paged_attention",
    "hc": "hc_silu",
    "moe_gemm": "moe_gemm",
    "sageattn (V3 pure)": "sageattn_v3",
    "sageattn (V3 hybrid)": "sageattn_v3_hybrid",
}
missing = [f"{group} ({op})" for group, op in ops.items() if not hasattr(_C, op)]
assert not missing, f"kernel groups not built: {', '.join(missing)}"
# sgl_kernel.sageattn_v3 passes hmt, which deepklox's pure V3 takes since PR #450.
import inspect

assert "hmt" in inspect.signature(deepklox.sageattn_v3).parameters, (
    "deepklox.sageattn_v3 has no hmt argument; use a deepklox with PR #450"
)
print("[install_deepklox] every kernel group sgl-kernel-xpu uses is built")
EOF
log "done"
