"""Compare direct implementation and registered API host overhead (or native XPU decode)."""

import argparse
import json
import statistics
import sys
import time
from types import SimpleNamespace

import torch
from sgl_kernel import megamoe
from sgl_kernel.deepklox_flag import set_deepklox_api


def measure(fn, iterations, synchronize):
    for _ in range(20):
        fn()
    synchronize()
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        synchronize()
        samples.append((time.perf_counter() - start) * 1e6 / iterations)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    set_deepklox_api(True)
    device = torch.device("xpu:0" if args.native else "cpu")
    if args.native:
        ok, reason = megamoe.megamoe_supported(
            512, 10, 256, 64, router=True, device=device
        )
        if not ok:
            print(json.dumps({"native_blocked": reason}))
            return
        implementation = megamoe._require_implementation()
        workspace = megamoe.megamoe_workspace(device, 256)
        synchronize = torch.xpu.synchronize
    else:
        implementation = SimpleNamespace(
            _C=SimpleNamespace(megamoe_decode=object()),
            megamoe_supported=lambda *a, **k: (True, ""),
            megamoe_workspace=lambda *a: None,
            megamoe_decode=lambda *a, **k: k["out"],
        )
        sys.modules["deepklox"] = implementation
        workspace = megamoe.MegaMoeWorkspace(
            torch.empty(1), torch.zeros(1), torch.zeros(1, dtype=torch.int32)
        )
        synchronize = lambda: None
    for tokens in (1, 8):
        x = torch.zeros(tokens, 256, device=device, dtype=torch.bfloat16)
        w13 = torch.zeros(512, 128, 128, device=device, dtype=torch.uint8)
        w2 = torch.zeros(512, 256, 32, device=device, dtype=torch.uint8)
        s13 = torch.full((512, 128, 8), 127, device=device, dtype=torch.uint8)
        s2 = torch.full((512, 256, 2), 127, device=device, dtype=torch.uint8)
        kwargs = dict(
            router_weight=torch.zeros(512, 256, device=device, dtype=torch.bfloat16),
            out=torch.empty_like(x),
            logits=torch.empty(tokens, 512, device=device, dtype=torch.bfloat16),
        )
        operands = (x, w13, s13, w2, s2, workspace)
        direct = measure(
            lambda: implementation.megamoe_decode(*operands, **kwargs),
            args.iterations,
            synchronize,
        )
        api = measure(
            lambda: megamoe.megamoe_decode(*operands, **kwargs),
            args.iterations,
            synchronize,
        )
        print(
            json.dumps(
                dict(
                    mode="native_xpu" if args.native else "synthetic_cpu_noop",
                    tokens=tokens,
                    hidden=256,
                    intermediate=64,
                    experts=512,
                    direct_us=direct,
                    api_us=api,
                    boundary_us=api - direct,
                )
            )
        )


if __name__ == "__main__":
    main()
