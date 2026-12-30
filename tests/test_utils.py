"""Common utilities for testing and benchmarking"""

import os
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, List, Optional


class TestFile:
    name: str
    estimated_time: float = 60
    isolated: bool = False


# Retry a signal-killed (likely GPU-faulted) test file this many times.
MAX_INFRA_RETRIES = int(os.environ.get("SGL_KERNEL_INFRA_RETRIES", "1"))

# Fast test files (estimated_time <= FAST_TEST_THRESHOLD, not marked isolated)
# are batched into a single pytest process to amortize Python/PyTorch/XPU
# startup (~2s/file). Set SGL_KERNEL_TEST_BATCH_SIZE=1 to disable batching.
FAST_TEST_THRESHOLD = float(os.environ.get("SGL_KERNEL_FAST_TEST_THRESHOLD", "10"))
FAST_TEST_BATCH_SIZE = int(os.environ.get("SGL_KERNEL_TEST_BATCH_SIZE", "16"))

# Wait for the GPU engine reset / L0 teardown to settle before retrying.
_XPU_RECOVER_WAIT = float(os.environ.get("SGL_KERNEL_XPU_RECOVER_WAIT", "20"))

# Longer wait after a hard timeout: a hung kernel leaves the L0 context and
# engine in a worse state than a plain segfault, so give the driver more time
# to tear it down before the retry starts allocating again.
_XPU_TIMEOUT_RECOVER_WAIT = float(
    os.environ.get("SGL_KERNEL_XPU_TIMEOUT_RECOVER_WAIT", "60")
)


def _recover_xpu(wait: float = _XPU_RECOVER_WAIT) -> None:
    """Wait for the XPU to reset; log health via xpu-smi if available."""
    time.sleep(wait)
    try:
        subprocess.run(
            ["xpu-smi", "health", "-d", "0"],
            timeout=30,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass


def _terminate_process_tree(process: Optional[subprocess.Popen]) -> None:
    # SIGKILL the whole PGID: the child owns an L0 context that wedges
    # the XPU for later CI jobs if left alive.
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            process.kill()
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def run_with_timeout(
    func: Callable,
    args: tuple = (),
    kwargs: Optional[dict] = None,
    timeout: float = None,
):
    """Run a function with timeout."""
    ret_value = []

    def _target_func():
        ret_value.append(func(*args, **(kwargs or {})))

    t = threading.Thread(target=_target_func)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        raise TimeoutError()

    if not ret_value:
        raise RuntimeError()

    return ret_value[0]


def _run_single_file(file: TestFile, index_label: str, timeout_per_file: float) -> bool:
    filename, estimated_time = file.name, file.estimated_time
    process = None

    def run_one_file(filename):
        nonlocal process

        filename = os.path.join(os.getcwd(), filename)
        print(
            f".\n.\nBegin ({index_label}):\npython3 {filename}\n.\n.\n",
            flush=True,
        )
        tic = time.perf_counter()

        # -x stops at first failure so an XPU-wedging case does not
        # cascade into thousands of downstream failures / a saferepr SIGSEGV.
        process = subprocess.Popen(
            [sys.executable, "-m", "pytest", "-x", "--tb=short", filename],
            stdout=None,
            stderr=None,
            env=os.environ,
            start_new_session=True,
        )
        process.wait()
        elapsed = time.perf_counter() - tic

        print(
            f".\n.\nEnd ({index_label}):\n{filename=}, {elapsed=:.0f}, {estimated_time=}\n.\n.\n",
            flush=True,
        )
        return process.returncode

    # Negative return code = killed by signal (GPU fault); retry.
    # TimeoutError = watchdog fired (likely XPU wedge); retry after a
    # longer recovery wait.
    # Positive return code = real test failure; do not retry.
    crashed = False
    ret_code = -1
    for attempt in range(MAX_INFRA_RETRIES + 1):
        try:
            ret_code = run_with_timeout(
                run_one_file, args=(filename,), timeout=timeout_per_file
            )
        except TimeoutError:
            _terminate_process_tree(process)
            time.sleep(5)
            print(
                f"\nTimeout after {timeout_per_file} seconds when running {filename}\n",
                flush=True,
            )
            if attempt < MAX_INFRA_RETRIES:
                print(
                    f"\n{filename} hit timeout (likely an XPU wedge). "
                    f"Waiting {_XPU_TIMEOUT_RECOVER_WAIT:.0f}s for device "
                    f"recovery, then retrying "
                    f"(attempt {attempt + 1}/{MAX_INFRA_RETRIES}).\n",
                    flush=True,
                )
                _recover_xpu(wait=_XPU_TIMEOUT_RECOVER_WAIT)
                continue
            crashed = True
            break

        if ret_code >= 0:
            break

        if attempt < MAX_INFRA_RETRIES:
            print(
                f"\n{filename} was killed by signal {-ret_code} "
                f"(likely a GPU/driver fault, not a test failure). "
                f"Recovering device and retrying "
                f"(attempt {attempt + 1}/{MAX_INFRA_RETRIES}).\n",
                flush=True,
            )
            _recover_xpu()
        else:
            print(
                f"\n{filename} still crashing with signal {-ret_code} after "
                f"{MAX_INFRA_RETRIES} retry(ies); treating as failure.\n",
                flush=True,
            )

    if crashed:
        return False

    try:
        assert (
            ret_code == 0
        ), f"expected return code 0, but {filename} returned {ret_code}"
    except AssertionError as e:
        print(f"\n{e}\n", flush=True)
        return False

    return True


def _run_batch(
    batch: List[TestFile], batch_label: str, timeout_per_file: float
) -> bool:
    filenames = [os.path.join(os.getcwd(), f.name) for f in batch]
    batch_timeout = min(
        timeout_per_file,
        max(180.0, sum(f.estimated_time for f in batch) * 6.0),
    )
    process = None

    def run_files():
        nonlocal process
        print(
            f".\n.\nBegin batch ({batch_label}, {len(batch)} files):\n"
            + "\n".join(f"  {f.name}" for f in batch)
            + "\n.\n.\n",
            flush=True,
        )
        tic = time.perf_counter()
        process = subprocess.Popen(
            [sys.executable, "-m", "pytest", "-x", "--tb=short", *filenames],
            stdout=None,
            stderr=None,
            env=os.environ,
            start_new_session=True,
        )
        process.wait()
        elapsed = time.perf_counter() - tic
        print(
            f".\n.\nEnd batch ({batch_label}, {len(batch)} files): "
            f"{elapsed=:.0f}s, returncode={process.returncode}\n.\n.\n",
            flush=True,
        )
        return process.returncode

    try:
        ret_code = run_with_timeout(run_files, timeout=batch_timeout)
    except TimeoutError:
        _terminate_process_tree(process)
        time.sleep(5)
        print(
            f"\nBatch ({batch_label}) timed out after {batch_timeout:.0f}s; "
            f"recovering XPU and falling back to per-file isolation.\n",
            flush=True,
        )
        _recover_xpu(wait=_XPU_TIMEOUT_RECOVER_WAIT)
        ret_code = None

    if ret_code == 0:
        return True

    if ret_code is not None:
        if ret_code < 0:
            print(
                f"\nBatch ({batch_label}) killed by signal {-ret_code}; "
                f"recovering XPU and falling back to per-file isolation.\n",
                flush=True,
            )
            _recover_xpu()
        else:
            print(
                f"\nBatch ({batch_label}) returned {ret_code}; "
                f"falling back to per-file isolation to pinpoint failure.\n",
                flush=True,
            )

    for j, f in enumerate(batch):
        if not _run_single_file(
            f, f"{batch_label} fallback {j}/{len(batch) - 1}", timeout_per_file
        ):
            return False

    reason = "timed out" if ret_code is None else f"returncode={ret_code}"
    file_list = ", ".join(f.name for f in batch)
    print(
        f"::warning::Batch ({batch_label}) failed ({reason}) but all files "
        f"passed in per-file isolation; possible cross-file state leak "
        f"(consider marking the offending file isolated=True): {file_list}",
        flush=True,
    )
    return True


def run_unittest_files(files: List[TestFile], timeout_per_file: float):
    tic = time.perf_counter()
    success = True

    if FAST_TEST_BATCH_SIZE > 1:
        fast_files = [
            f
            for f in files
            if f.estimated_time <= FAST_TEST_THRESHOLD
            and not getattr(f, "isolated", False)
        ]
        solo_files = [
            f
            for f in files
            if f.estimated_time > FAST_TEST_THRESHOLD or getattr(f, "isolated", False)
        ]
        batches = [
            fast_files[i : i + FAST_TEST_BATCH_SIZE]
            for i in range(0, len(fast_files), FAST_TEST_BATCH_SIZE)
        ]
    else:
        batches = []
        solo_files = list(files)

    for b_idx, batch in enumerate(batches):
        if len(batch) == 1:
            ok = _run_single_file(
                batch[0], f"fast {b_idx}/{len(batches) - 1}", timeout_per_file
            )
        else:
            ok = _run_batch(batch, f"{b_idx}/{len(batches) - 1}", timeout_per_file)
        if not ok:
            success = False
            break

    if success:
        for i, file in enumerate(solo_files):
            if not _run_single_file(
                file, f"{i}/{len(solo_files) - 1}", timeout_per_file
            ):
                success = False
                break

    if success:
        print(f"Success. Time elapsed: {time.perf_counter() - tic:.2f}s", flush=True)
    else:
        print(f"Fail. Time elapsed: {time.perf_counter() - tic:.2f}s", flush=True)

    return 0 if success else -1
