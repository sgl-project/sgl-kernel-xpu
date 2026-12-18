"""Benchmark the HiCache page_unified transfer kernels.

All providers move the same KV bytes between device layer-first rows and a
pinned host pool, so the interesting number is achieved bandwidth:

  copy         : one contiguous copy_ of the same bytes, the roofline
  torch        : a plain torch implementation of the same transfers, for scale
  page_unified : sgl_kernel.transfer_kv_*page_unified*  (this kernel)
  page_first   : sgl_kernel.transfer_kv_*_pf_lf / *_lf_pf on a page_first pool,
                 the bar page_unified should land near

  load       : every layer of the given pages, one call per layer (as HiCache loads)
  write_back : every layer of the given pages, one call

--host-memory device puts the "host" pool in device memory. That removes the
PCIe ceiling, under which every provider runs at link speed, so the kernels'
own cost shows. The torch provider is pinned-only.
"""

import argparse
import itertools

import pandas as pd
import torch
import triton

try:
    from sgl_kernel import (
        transfer_kv_all_layer_lf_page_unified,
        transfer_kv_all_layer_lf_pf,
        transfer_kv_all_layer_mla_lf_page_unified,
        transfer_kv_all_layer_mla_lf_pf,
        transfer_kv_per_layer_mla_page_unified_lf,
        transfer_kv_per_layer_mla_pf_lf,
        transfer_kv_per_layer_page_unified_lf,
        transfer_kv_per_layer_pf_lf,
    )

    HAS_SYCL = True
except ImportError:
    HAS_SYCL = False

all_results = []

# name: (head_num, head_group_num, head_dim, num_layers, is_mla)
SHAPES = {
    "llama3-8b": (8, 1, 128, 32, False),
    "llama3-8b-g8": (8, 8, 128, 32, False),
    "deepseek-mla": (1, 1, 576, 61, True),
}
PAGE_SIZE = 128
DTYPE = torch.bfloat16


# --- Plain torch implementation of the same transfers ---
_CHUNK_BYTES = 128 * 1024 * 1024


def _rows(buffer, groups):
    rows = buffer.view(buffer.shape[0], -1).view(torch.uint8)
    return rows.view(rows.shape[0], groups, -1)


def torch_load_mha(k_dst, v_dst, host, host_idx, dev_idx, layer_id):
    _, groups, _, _, page_size, _, _ = host.shape
    src = host_idx.to(device="cpu", dtype=torch.int64)
    layer = host.view(torch.uint8)[:, :, layer_id].flatten(-2).permute(0, 3, 1, 2, 4)
    rows = layer[src // page_size, src % page_size].to(k_dst.device)
    dst = dev_idx.to(device=k_dst.device, dtype=torch.int64)
    _rows(k_dst, groups)[dst] = rows[:, :, 0]
    _rows(v_dst, groups)[dst] = rows[:, :, 1]


def torch_backup_mha(k_layers, v_layers, host, dev_pages, host_pages):
    _, groups, layers, _, page_size, _, _ = host.shape
    host_u8 = host.view(torch.uint8).flatten(-2)
    device = k_layers[0].device
    src_pages = dev_pages.to(device=device, dtype=torch.int64)
    dst_pages = host_pages.to(device="cpu", dtype=torch.int64)
    offsets = torch.arange(page_size, device=device)
    k_rows = [_rows(t, groups) for t in k_layers]
    v_rows = [_rows(t, groups) for t in v_layers]
    step = max(1, _CHUNK_BYTES // host_u8[0].numel())
    for start in range(0, dst_pages.numel(), step):
        pages = src_pages[start : start + step]
        tokens = (pages[:, None] * page_size + offsets).reshape(-1)
        block = torch.stack(
            [torch.stack((k[tokens], v[tokens])) for k, v in zip(k_rows, v_rows)]
        ).view(layers, 2, pages.numel(), page_size, groups, -1)
        block = block.permute(2, 4, 0, 1, 3, 5).contiguous().cpu()
        host_u8.index_copy_(0, dst_pages[start : start + step], block)


def torch_load_mla(dst, host, host_idx, dev_idx, layer_id):
    page_size = host.shape[2]
    src = host_idx.to(device="cpu", dtype=torch.int64)
    rows = host.view(torch.uint8)[:, layer_id][src // page_size, src % page_size]
    _rows(dst, 1)[dev_idx.to(dst.device)] = rows.to(dst.device)[:, None]


def torch_backup_mla(layers_, host, dev_pages, host_pages):
    _, layers, page_size, _ = host.shape
    host_u8 = host.view(torch.uint8)
    device = layers_[0].device
    src_pages = dev_pages.to(device=device, dtype=torch.int64)
    dst_pages = host_pages.to(device="cpu", dtype=torch.int64)
    offsets = torch.arange(page_size, device=device)
    rows = [_rows(t, 1)[:, 0] for t in layers_]
    step = max(1, _CHUNK_BYTES // host_u8[0].numel())
    for start in range(0, dst_pages.numel(), step):
        pages = src_pages[start : start + step]
        tokens = (pages[:, None] * page_size + offsets).reshape(-1)
        block = torch.stack([r[tokens] for r in rows]).view(
            layers, pages.numel(), page_size, -1
        )
        host_u8.index_copy_(
            0,
            dst_pages[start : start + step],
            block.permute(1, 0, 2, 3).contiguous().cpu(),
        )


# --- benchmark ---


def _ptr_table(layers):
    return torch.tensor(
        [t.data_ptr() for t in layers], dtype=torch.uint64, device="xpu"
    )


def _host_alloc(t, host_memory):
    return t.pin_memory() if host_memory == "pinned" else t.to("xpu")


class Setup:
    """Device layers, a host pool for the provider's layout, and indices."""

    def __init__(self, shape, num_pages, provider, dtype, host_memory="pinned"):
        heads, groups, dim, layers, is_mla = SHAPES[shape]
        self.is_mla, self.layers, self.groups = is_mla, layers, groups
        tokens = num_pages * PAGE_SIZE
        comps = 1 if is_mla else 2
        self.comps = comps
        self.row_bytes = heads * dim * dtype.itemsize
        self.group_bytes = self.row_bytes // groups
        if provider == "copy":
            # The roofline needs only the bytes, not the per-layer device buffers.
            nbytes = tokens * self.row_bytes * layers * comps
            self.copy_dev = torch.empty(nbytes, dtype=torch.uint8, device="xpu")
            self.host = _host_alloc(torch.zeros(nbytes, dtype=torch.uint8), host_memory)
            return
        self.dev = [
            [
                torch.randn(tokens, heads, dim, dtype=dtype, device="xpu")
                for _ in range(layers)
            ]
            for _ in range(comps)
        ]
        if provider == "page_first":
            self.host = [
                _host_alloc(
                    torch.zeros(tokens, layers, heads, dim, dtype=dtype), host_memory
                )
                for _ in range(comps)
            ]
        elif is_mla:
            self.host = _host_alloc(
                torch.zeros(num_pages, layers, PAGE_SIZE, dim, dtype=dtype),
                host_memory,
            )
        else:
            self.host = torch.zeros(
                num_pages,
                groups,
                layers,
                2,
                PAGE_SIZE,
                heads // groups,
                dim,
                dtype=dtype,
            )
            self.host = _host_alloc(self.host, host_memory)
        # Host pages in reverse, so host and device ids differ.
        self.dev_pages = torch.randperm(num_pages, device="xpu")
        self.host_pages = self.dev_pages.flip(0).contiguous()
        offsets = torch.arange(PAGE_SIZE, device="xpu")
        self.dev_tokens = (self.dev_pages[:, None] * PAGE_SIZE + offsets).reshape(-1)
        self.host_tokens = (self.host_pages[:, None] * PAGE_SIZE + offsets).reshape(-1)
        self.tables = [_ptr_table(c) for c in self.dev]


def _fns(s, provider):
    L, PS = s.layers, PAGE_SIZE
    if provider == "copy":
        load = lambda: s.copy_dev.copy_(s.host, non_blocking=True)
        wb = lambda: s.host.copy_(s.copy_dev, non_blocking=True)
        return load, wb
    if provider == "torch":
        if s.is_mla:
            load = lambda l: torch_load_mla(
                s.dev[0][l], s.host, s.host_tokens, s.dev_tokens, l
            )
            wb = lambda: torch_backup_mla(s.dev[0], s.host, s.dev_pages, s.host_pages)
        else:
            load = lambda l: torch_load_mha(
                s.dev[0][l], s.dev[1][l], s.host, s.host_tokens, s.dev_tokens, l
            )
            wb = lambda: torch_backup_mha(
                s.dev[0], s.dev[1], s.host, s.dev_pages, s.host_pages
            )
    elif provider == "page_unified":
        if s.is_mla:
            load = lambda l: transfer_kv_per_layer_mla_page_unified_lf(
                s.host, s.dev[0][l], s.host_tokens, s.dev_tokens, l, L, PS, s.row_bytes
            )
            wb = lambda: transfer_kv_all_layer_mla_lf_page_unified(
                s.tables[0], s.host, s.dev_pages, s.host_pages, L, PS, s.row_bytes
            )
        else:
            load = lambda l: transfer_kv_per_layer_page_unified_lf(
                s.host,
                s.dev[0][l],
                s.dev[1][l],
                s.host_tokens,
                s.dev_tokens,
                l,
                L,
                s.groups,
                PS,
                s.group_bytes,
            )
            wb = lambda: transfer_kv_all_layer_lf_page_unified(
                s.tables[0],
                s.tables[1],
                s.host,
                s.dev_pages,
                s.host_pages,
                L,
                s.groups,
                PS,
                s.group_bytes,
            )
    else:
        layout_dim = s.row_bytes * L
        if s.is_mla:
            load = lambda l: transfer_kv_per_layer_mla_pf_lf(
                s.host[0],
                s.dev[0][l],
                s.host_tokens,
                s.dev_tokens,
                l,
                s.row_bytes,
                layout_dim,
            )
            wb = lambda: transfer_kv_all_layer_mla_lf_pf(
                s.tables[0],
                s.host[0],
                s.dev_tokens,
                s.host_tokens,
                s.row_bytes,
                layout_dim,
                L,
            )
        else:
            load = lambda l: transfer_kv_per_layer_pf_lf(
                s.host[0],
                s.dev[0][l],
                s.host[1],
                s.dev[1][l],
                s.host_tokens,
                s.dev_tokens,
                l,
                s.row_bytes,
                layout_dim,
            )
            wb = lambda: transfer_kv_all_layer_lf_pf(
                s.tables[0],
                s.host[0],
                s.tables[1],
                s.host[1],
                s.dev_tokens,
                s.host_tokens,
                s.row_bytes,
                layout_dim,
                L,
            )
    return (lambda: [load(l) for l in range(L)]), wb


def benchmark(shape, num_pages, op, provider, dtype=DTYPE, host_memory="pinned"):
    if provider not in ("torch", "copy") and not HAS_SYCL:
        return 0, 0, 0
    s = Setup(shape, num_pages, provider, dtype, host_memory)
    load, wb = _fns(s, provider)
    fn = load if op == "load" else wb
    fn()
    torch.xpu.synchronize()
    ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=[0.5, 0.2, 0.8])

    payload = num_pages * PAGE_SIZE * s.row_bytes * s.layers * s.comps
    all_results.append(
        {
            "shape": shape,
            "num_pages": num_pages,
            "op": op,
            "host": host_memory,
            "provider": provider,
            "time_us": 1000 * ms,
            "payload_gbs": (payload / 1e9) / (ms / 1e3),
        }
    )
    del s
    torch.xpu.empty_cache()
    return 1000 * ms, 1000 * max_ms, 1000 * min_ms


PROVIDERS = ["copy", "torch", "page_unified", "page_first"]


def get_benchmark(configs, providers, dtype, host_memory):
    return triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=["shape", "num_pages", "op"],
            x_vals=configs,
            line_arg="provider",
            line_vals=providers,
            line_names=providers,
            styles=[("black", "-"), ("blue", "-"), ("red", "-"), ("green", "-")][
                : len(providers)
            ],
            ylabel="us",
            plot_name=f"page-unified-transfer-performance-{host_memory}",
            args={"dtype": dtype, "host_memory": host_memory},
        )
    )(benchmark)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shapes", nargs="+", choices=list(SHAPES), default=list(SHAPES)
    )
    parser.add_argument(
        "--num-pages",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8, 16, 64, 256],
        help="Pages of page_size 128 per transfer",
    )
    parser.add_argument(
        "--ops",
        nargs="+",
        choices=["load", "write_back"],
        default=["load", "write_back"],
    )
    parser.add_argument("--providers", nargs="+", choices=PROVIDERS, default=PROVIDERS)
    parser.add_argument(
        "--host-memory",
        choices=["pinned", "device"],
        default="pinned",
        help="Where the host pool lives. device removes the PCIe ceiling, but it "
        "holds the pool and the device layers in device memory together: on a "
        "24 GB card keep it to 256 pages",
    )
    args = parser.parse_args()
    providers = args.providers
    if args.host_memory == "device" and "torch" in providers:
        providers = [p for p in providers if p != "torch"]
        print("note: the torch provider is pinned-only; skipped")

    if not torch.xpu.is_available():
        print("ERROR: Intel XPU not available.")
        exit(1)
    if not HAS_SYCL:
        print("ERROR: sgl_kernel page_unified transfer kernels not available.")
        exit(1)

    configs = list(itertools.product(args.shapes, args.num_pages, args.ops))
    get_benchmark(configs, providers, DTYPE, args.host_memory).run(print_data=True)

    df = pd.DataFrame(all_results)
    df["time_us"] = df["time_us"].round(1)
    df["payload_gbs"] = df["payload_gbs"].round(1)
    print(df.to_markdown(index=False))
