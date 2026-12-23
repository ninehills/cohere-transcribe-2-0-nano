"""Apple Silicon M5 hardware microbenchmark for Cohere Transcribe 2.0 Nano.

Measures achievable memory bandwidth, BF16/FP16/FP32 GEMM TFLOP/s,
model-specific encoder/decoder GEMM/GEMV effective bandwidth, and
kernel dispatch overhead across MLX (Metal) and PyTorch (MPS).
"""

import json
import platform
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import torch


def _sysctl(key: str) -> str:
    return subprocess.check_output(["sysctl", "-n", key], text=True).strip()


def bench_mlx_bandwidth(size_mb: int = 512, warmup: int = 5, iters: int = 30) -> dict:
    n = (size_mb * 1024 * 1024) // 4  # float32 elements
    a = mx.ones((n,), dtype=mx.float32)
    b = mx.ones((n,), dtype=mx.float32)
    mx.eval(a, b)

    # Copy: read a (size_mb) + write out (size_mb) = 2 * size_mb
    def copy_fn(x):
        return x + 0.0

    # Triad-like: read a, b + write out = 3 * size_mb
    def triad_fn(x, y):
        return x + y

    # Pure read reduction: read a (size_mb)
    def read_fn(x):
        return mx.sum(x)

    results = {}
    for name, fn, args, bytes_moved in [
        ("read_sum", read_fn, (a,), size_mb * 1024 * 1024),
        ("copy", copy_fn, (a,), 2 * size_mb * 1024 * 1024),
        ("add_triad", triad_fn, (a, b), 3 * size_mb * 1024 * 1024),
    ]:
        for _ in range(warmup):
            out = fn(*args)
            mx.eval(out)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn(*args)
            mx.eval(out)
            times.append(time.perf_counter() - t0)
        times.sort()
        med = times[len(times) // 2]
        bw_gbps = (bytes_moved / med) / 1e9
        results[name] = {"median_ms": round(med * 1e3, 3), "bw_GBps": round(bw_gbps, 2)}
    return results


def bench_mlx_gemm(m: int, n: int, k: int, dtype_name: str, warmup: int = 5, iters: int = 30) -> dict:
    dtype_map = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}
    dtype = dtype_map[dtype_name]
    bpe = 2 if dtype_name in ("bf16", "fp16") else 4
    a = mx.random.normal((m, k)).astype(dtype)
    b = mx.random.normal((k, n)).astype(dtype)
    mx.eval(a, b)

    for _ in range(warmup):
        c = a @ b
        mx.eval(c)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        c = a @ b
        mx.eval(c)
        times.append(time.perf_counter() - t0)
    times.sort()
    med = times[len(times) // 2]
    flops = 2.0 * m * n * k
    bytes_rw = (m * k + k * n + m * n) * bpe
    return {
        "shape": [m, n, k],
        "dtype": dtype_name,
        "median_ms": round(med * 1e3, 4),
        "tflops": round((flops / med) / 1e12, 3),
        "eff_bw_GBps": round((bytes_rw / med) / 1e9, 2),
    }


def bench_mps_gemm(m: int, n: int, k: int, dtype_name: str, warmup: int = 5, iters: int = 30) -> dict:
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[dtype_name]
    bpe = 2 if dtype_name in ("bf16", "fp16") else 4
    a = torch.randn((m, k), device="mps", dtype=dtype)
    b = torch.randn((k, n), device="mps", dtype=dtype)
    torch.mps.synchronize()

    for _ in range(warmup):
        c = a @ b
        torch.mps.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        c = a @ b
        torch.mps.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    med = times[len(times) // 2]
    flops = 2.0 * m * n * k
    bytes_rw = (m * k + k * n + m * n) * bpe
    return {
        "shape": [m, n, k],
        "dtype": dtype_name,
        "median_ms": round(med * 1e3, 4),
        "tflops": round((flops / med) / 1e12, 3),
        "eff_bw_GBps": round((bytes_rw / med) / 1e9, 2),
    }


def bench_dispatch_overhead(n_ops: int = 200, warmup: int = 3, iters: int = 15) -> dict:
    # MLX eager vs compiled chain of tiny ops
    x_mx = mx.ones((1, 1024), dtype=mx.bfloat16)
    mx.eval(x_mx)

    def chain_mx(x):
        for _ in range(n_ops):
            x = x + 1.0
        return x

    chain_mx_compiled = mx.compile(chain_mx)

    res = {}
    for name, fn in [("mlx_eager", chain_mx), ("mlx_compiled", chain_mx_compiled)]:
        for _ in range(warmup):
            y = fn(x_mx)
            mx.eval(y)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            y = fn(x_mx)
            mx.eval(y)
            times.append(time.perf_counter() - t0)
        times.sort()
        med_us = (times[len(times) // 2] * 1e6) / n_ops
        res[name + "_us_per_op"] = round(med_us, 3)

    # PyTorch MPS eager chain
    x_pt = torch.ones((1, 1024), device="mps", dtype=torch.bfloat16)
    torch.mps.synchronize()
    for _ in range(warmup):
        y = x_pt
        for _ in range(n_ops):
            y = y + 1.0
        torch.mps.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        y = x_pt
        for _ in range(n_ops):
            y = y + 1.0
        torch.mps.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    res["mps_eager_us_per_op"] = round((times[len(times) // 2] * 1e6) / n_ops, 3)
    return res


def main():
    dev_info = mx.device_info()
    bw = bench_mlx_bandwidth(size_mb=512)

    gemm_peak_mlx = {
        dt: bench_mlx_gemm(4096, 4096, 4096, dt) for dt in ("bf16", "fp16", "fp32")
    }
    gemm_peak_mps = {
        dt: bench_mps_gemm(4096, 4096, 4096, dt) for dt in ("bf16", "fp16", "fp32")
    }

    # Exact model shapes (BF16)
    model_shapes = [
        ("dec_lm_head_b1", 1, 16384, 1024),
        ("dec_mlp_up_b1", 1, 3072, 1024),
        ("dec_mlp_down_b1", 1, 1024, 3072),
        ("dec_attn_q_b1", 1, 1024, 1024),
        ("enc_ffn_up_t125", 125, 2304, 768),
        ("enc_ffn_down_t125", 125, 768, 2304),
        ("enc_ffn_up_t250", 250, 2304, 768),
    ]
    mlx_shapes = {name: bench_mlx_gemm(m, n, k, "bf16") for name, m, n, k in model_shapes}
    mps_shapes = {name: bench_mps_gemm(m, n, k, "bf16") for name, m, n, k in model_shapes}

    dispatch = bench_dispatch_overhead()

    peak_bw_gbps = max(v["bw_GBps"] for v in bw.values())
    out = {
        "gpu": dev_info.get("device_name", "Apple M5"),
        "architecture": dev_info.get("architecture", "unknown"),
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "memory_bytes": int(_sysctl("hw.memsize")),
        "macos_version": platform.mac_ver()[0],
        "mlx_version": mx.__version__,
        "torch_version": torch.__version__,
        "hbm_bw_Bps": round(peak_bw_gbps * 1e9),
        "tensor_flops": {
            "bf16": round(max(gemm_peak_mlx["bf16"]["tflops"], gemm_peak_mps["bf16"]["tflops"]) * 1e12),
            "fp16": round(max(gemm_peak_mlx["fp16"]["tflops"], gemm_peak_mps["fp16"]["tflops"]) * 1e12),
            "fp32": round(max(gemm_peak_mlx["fp32"]["tflops"], gemm_peak_mps["fp32"]["tflops"]) * 1e12),
        },
        "launch_us": dispatch["mlx_eager_us_per_op"],
        "graph_replay_us_per_kernel": dispatch["mlx_compiled_us_per_op"],
        "bandwidth_details": bw,
        "gemm_peak_mlx": gemm_peak_mlx,
        "gemm_peak_mps": gemm_peak_mps,
        "model_shapes_mlx_bf16": mlx_shapes,
        "model_shapes_mps_bf16": mps_shapes,
        "dispatch_overhead": dispatch,
    }
    Path("sre").mkdir(exist_ok=True)
    Path("sre/hardware_measured.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
