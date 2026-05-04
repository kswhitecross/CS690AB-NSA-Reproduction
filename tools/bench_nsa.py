"""Speed-sweep benchmark for NSA Triton kernels and the full TritonNSAttention layer.

Runs three benchmarks against our 366M GQA shapes (H_q=16, H_kv=4, D=64) at
context lengths {1k, 2k, 4k, 8k, 16k}:

1. **Per-kernel forward + backward** for B-alpha (compression), B-gamma
   (selection), and FA2 (window) — vs the naive PyTorch reference where
   meaningful.
2. **Full-layer forward + backward** — TritonNSAttention vs FullAttention
   vs NaiveNSAttention.
3. (Optional) FA2 forward as a "dense baseline" reference time per context.

Usage:
    python tools/bench_nsa.py --output reports/bench_nsa.json

Each timing is the median of 5 runs after 3 warmup runs (autotune cache
warm). The script keeps tensors in pinned memory and uses
`torch.cuda.Event`-based timing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from typing import Any, Callable

import torch
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding


def _benchmark(fn: Callable[[], Any], warmup: int = 3, iters: int = 5) -> float:
    """Median wallclock of `fn` in milliseconds across `iters` runs after `warmup`."""
    for _ in range(warmup):
        fn()
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def _bench_compression_kernel(B: int, T: int, H_q: int, H_kv: int, D: int, l: int, d: int, dtype):
    """Forward + backward time for B-alpha vs naive."""
    from nsa.modeling.attention.kernels.compressed_attention import compressed_attention
    from nsa.modeling.attention.naive_nsa import naive_compression_branch

    device = "cuda"
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=device).repeat(B + 1)[: B + 1]
    cu_q = torch.arange(B + 1, device=device, dtype=torch.int32) * T
    Tc = (T - l) // d + 1
    cu_k = torch.arange(B + 1, device=device, dtype=torch.int32) * Tc
    Tc_total = B * Tc
    sm_scale = 1.0 / math.sqrt(D)

    q = torch.randn(B * T, H_q, D, dtype=dtype, device=device, requires_grad=True)
    k = torch.randn(Tc_total, H_kv, D, dtype=dtype, device=device, requires_grad=True)
    v = torch.randn(Tc_total, H_kv, D, dtype=dtype, device=device, requires_grad=True)
    g = torch.randn_like(q)

    def kernel_fwd():
        return compressed_attention(q, k, v, cu_q, cu_k, T, Tc, l, d, sm_scale)

    def kernel_fwdbwd():
        o, _ = compressed_attention(q, k, v, cu_q, cu_k, T, Tc, l, d, sm_scale)
        o.backward(g)
        q.grad = None
        k.grad = None
        v.grad = None

    def naive_fwd():
        return naive_compression_branch(
            q.view(B, T, H_q, D), k, v, cu_q, cu_k, l, d,
        )

    def naive_fwdbwd():
        o, _ = naive_compression_branch(
            q.view(B, T, H_q, D), k, v, cu_q, cu_k, l, d,
        )
        o.sum().backward(retain_graph=False)
        q.grad = None
        k.grad = None
        v.grad = None

    return {
        "kernel_fwd_ms": _benchmark(kernel_fwd),
        "kernel_fwdbwd_ms": _benchmark(kernel_fwdbwd),
        "naive_fwd_ms": _benchmark(naive_fwd) if T <= 4096 else None,
        "naive_fwdbwd_ms": _benchmark(naive_fwdbwd) if T <= 2048 else None,
    }


def _bench_selection_kernel(B: int, T: int, H_q: int, H_kv: int, D: int, l_prime: int, n: int, dtype):
    """Forward + backward time for B-gamma."""
    from nsa.modeling.attention.kernels.selection import selection_attention

    device = "cuda"
    cu_q = torch.arange(B + 1, device=device, dtype=torch.int32) * T

    q = torch.randn(B * T, H_q, D, dtype=dtype, device=device, requires_grad=True)
    k = torch.randn(B * T, H_kv, D, dtype=dtype, device=device, requires_grad=True)
    v = torch.randn(B * T, H_kv, D, dtype=dtype, device=device, requires_grad=True)
    g = torch.randn_like(q)
    sm_scale = 1.0 / math.sqrt(D)

    # Plausible block_indices: every q gets `n` admissible blocks centered around block_of_t.
    # Build deterministically: init [0, init_blocks), local trailing, fill rest with random valid.
    Ts = (T + l_prime - 1) // l_prime
    init_blocks, local_blocks = 1, 2
    idx = torch.full((H_kv, B * T, n), -1, dtype=torch.int32, device=device)
    rng = torch.Generator(device=device).manual_seed(0)
    for b in range(B):
        for t in range(T):
            block_of_t = t // l_prime
            forced = sorted(
                set(range(min(init_blocks, block_of_t + 1)))
                | set(range(max(0, block_of_t - local_blocks + 1), block_of_t + 1))
            )
            free_pool = [j for j in range(block_of_t + 1) if j not in forced]
            free_count = max(0, n - len(forced))
            if free_pool:
                perm = torch.randperm(len(free_pool), generator=rng, device=device).tolist()
                free = [free_pool[p] for p in perm[:free_count]]
            else:
                free = []
            picks = sorted(forced + free)
            row = picks + [-1] * (n - len(picks))
            idx[:, b * T + t, :] = torch.tensor(row, dtype=torch.int32, device=device)

    def kernel_fwd():
        return selection_attention(q, k, v, idx, cu_q, T, l_prime, sm_scale)

    def kernel_fwdbwd():
        o = selection_attention(q, k, v, idx, cu_q, T, l_prime, sm_scale)
        o.backward(g)
        q.grad = None
        k.grad = None
        v.grad = None

    return {
        "kernel_fwd_ms": _benchmark(kernel_fwd),
        "kernel_fwdbwd_ms": _benchmark(kernel_fwdbwd),
    }


def _bench_full_attention(B: int, T: int, H_q: int, H_kv: int, D: int, dtype):
    """Reference: standard FA2 forward + backward at the same shapes."""
    from flash_attn import flash_attn_varlen_func

    device = "cuda"
    cu_q = torch.arange(B + 1, device=device, dtype=torch.int32) * T

    q = torch.randn(B * T, H_q, D, dtype=dtype, device=device, requires_grad=True)
    k = torch.randn(B * T, H_kv, D, dtype=dtype, device=device, requires_grad=True)
    v = torch.randn(B * T, H_kv, D, dtype=dtype, device=device, requires_grad=True)
    g = torch.randn_like(q)

    def fa2_fwd():
        return flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_q, cu_seqlens_k=cu_q,
            max_seqlen_q=T, max_seqlen_k=T,
            causal=True,
        )

    def fa2_fwdbwd():
        o = flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_q, cu_seqlens_k=cu_q,
            max_seqlen_q=T, max_seqlen_k=T,
            causal=True,
        )
        o.backward(g)
        q.grad = None
        k.grad = None
        v.grad = None

    return {
        "fwd_ms": _benchmark(fa2_fwd),
        "fwdbwd_ms": _benchmark(fa2_fwdbwd),
    }


def _bench_layer(B: int, T: int, hidden: int, H_q: int, H_kv: int, D: int, dtype):
    """Forward + backward for the full TritonNSAttention layer vs FullAttention."""
    from nsa.modeling.attention.full import FullAttention
    from nsa.modeling.attention.triton_nsa import TritonNSAttention
    from nsa.modeling.config import NSAConfig

    device = "cuda"
    cfg_kwargs = dict(
        hidden_size=hidden,
        num_hidden_layers=1,
        num_attention_heads=H_q,
        num_key_value_heads=H_kv,
        head_dim=D,
        intermediate_size=hidden * 2,
        vocab_size=1024,
        nsa_compression_block_size=32,
        nsa_compression_stride=16,
        nsa_selection_block_size=64,
        nsa_selection_top_k=8,
        nsa_window_size=256,
        nsa_init_blocks=1,
        nsa_local_blocks=2,
        max_position_embeddings=max(4096, T),
    )
    cfg_full = NSAConfig(**cfg_kwargs, attn_impl="full")
    cfg_triton = NSAConfig(**cfg_kwargs, attn_impl="triton_nsa")

    full = FullAttention(hidden, H_q, H_kv, D).to(device).to(dtype)
    triton_layer = TritonNSAttention(cfg_triton).to(device).to(dtype)

    h = torch.randn(B, T, hidden, dtype=dtype, device=device, requires_grad=True)
    rope = LlamaRotaryEmbedding(config=cfg_full).to(device)
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    cos, sin = rope(torch.zeros_like(h), pos)
    cos, sin = cos.to(dtype), sin.to(dtype)
    g = torch.randn_like(h)

    def full_fwd():
        return full(h, (cos, sin))

    def full_fwdbwd():
        o = full(h, (cos, sin))
        o.backward(g)
        h.grad = None
        for p in full.parameters():
            p.grad = None

    def triton_fwd():
        return triton_layer(h, (cos, sin))

    def triton_fwdbwd():
        o = triton_layer(h, (cos, sin))
        o.backward(g)
        h.grad = None
        for p in triton_layer.parameters():
            p.grad = None

    return {
        "full_fwd_ms": _benchmark(full_fwd),
        "full_fwdbwd_ms": _benchmark(full_fwdbwd),
        "triton_fwd_ms": _benchmark(triton_fwd),
        "triton_fwdbwd_ms": _benchmark(triton_fwdbwd),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=None, help="JSON output path; prints to stdout if omitted")
    parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384])
    parser.add_argument("--skip-layer", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA required for benchmarking")

    H_q, H_kv, D = 16, 4, 64
    hidden = H_q * D
    dtype = torch.bfloat16
    B = 1

    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "cap": torch.cuda.get_device_capability(0),
        "torch": torch.__version__,
        "shapes": {"B": B, "H_q": H_q, "H_kv": H_kv, "D": D, "hidden": hidden},
        "contexts": {},
    }

    for T in args.contexts:
        ctx_results: dict[str, Any] = {}
        print(f"=== T={T} ===", flush=True)

        # Compression kernel.
        cmp = _bench_compression_kernel(B, T, H_q, H_kv, D, l=32, d=16, dtype=dtype)
        ctx_results["compression_kernel"] = cmp
        print(f"  compression : kernel fwd {cmp['kernel_fwd_ms']:.2f}ms  fwdbwd {cmp['kernel_fwdbwd_ms']:.2f}ms", flush=True)

        # Selection kernel.
        sel = _bench_selection_kernel(B, T, H_q, H_kv, D, l_prime=64, n=8, dtype=dtype)
        ctx_results["selection_kernel"] = sel
        print(f"  selection   : kernel fwd {sel['kernel_fwd_ms']:.2f}ms  fwdbwd {sel['kernel_fwdbwd_ms']:.2f}ms", flush=True)

        # FA2 dense baseline.
        try:
            fa2 = _bench_full_attention(B, T, H_q, H_kv, D, dtype)
            ctx_results["fa2_dense"] = fa2
            print(f"  FA2 dense   : fwd {fa2['fwd_ms']:.2f}ms  fwdbwd {fa2['fwdbwd_ms']:.2f}ms", flush=True)
        except Exception as e:
            ctx_results["fa2_dense"] = {"error": str(e)}
            print(f"  FA2 dense   : skipped ({e})", flush=True)

        # Full layer (only at smaller contexts to keep runtime reasonable).
        if not args.skip_layer and T <= 8192:
            layer = _bench_layer(B, T, hidden, H_q, H_kv, D, dtype)
            ctx_results["layer"] = layer
            print(
                f"  layer       : full fwd {layer['full_fwd_ms']:.2f}ms  triton fwd {layer['triton_fwd_ms']:.2f}ms  "
                f"full fwdbwd {layer['full_fwdbwd_ms']:.2f}ms  triton fwdbwd {layer['triton_fwdbwd_ms']:.2f}ms",
                flush=True,
            )
        results["contexts"][T] = ctx_results

    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nWrote {args.output}")
    else:
        print("\n" + json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
