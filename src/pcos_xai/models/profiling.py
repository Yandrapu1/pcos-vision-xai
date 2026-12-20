"""Model parameter, MAC/FLOP, disk footprint, and inference latency profiler."""

from __future__ import annotations

import io
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ModelProfile:
    backbone: str
    total_params: int
    trainable_params: int
    param_memory_mb: float
    serialized_size_mb: float
    macs: int
    flops: int
    gflops: float
    latency_mean_ms: float
    latency_p95_ms: float
    throughput_fps: float
    device: str

    def to_dict(self) -> dict:
        return asdict(self)


def count_macs_and_flops(model: nn.Module, input_size: tuple[int, int, int, int] = (1, 3, 224, 224), device: torch.device | None = None) -> tuple[int, int]:
    """Compute exact Conv2d & Linear MACs/FLOPs via temporary forward hooks."""
    was_training = model.training
    model.eval()
    target_device = device or next(model.parameters()).device

    mac_totals = [0]
    handles = []

    def conv_hook(module: nn.Conv2d, _inp: tuple, out: torch.Tensor) -> None:
        # out shape: (B, out_c, out_h, out_w)
        batch, out_c, out_h, out_w = out.shape
        k_h, k_w = module.kernel_size
        in_per_group = module.in_channels // module.groups
        macs = batch * out_c * out_h * out_w * in_per_group * k_h * k_w
        mac_totals[0] += int(macs)

    def linear_hook(module: nn.Linear, inp: tuple, out: torch.Tensor) -> None:
        batch = inp[0].shape[0]
        macs = batch * module.in_features * module.out_features
        mac_totals[0] += int(macs)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    try:
        dummy = torch.zeros(input_size, device=target_device)
        with torch.no_grad():
            model(dummy)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    macs = mac_totals[0]
    flops = macs * 2
    return macs, flops


def benchmark_inference_latency(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
    device: torch.device | None = None,
    warmup_runs: int = 10,
    timed_runs: int = 40,
) -> tuple[float, float, float]:
    """Measure mean latency (ms), p95 latency (ms), and throughput (FPS)."""
    was_training = model.training
    model.eval()
    target_device = device or next(model.parameters()).device
    dummy = torch.randn(input_size, device=target_device)

    with torch.no_grad():
        for _ in range(warmup_runs):
            model(dummy)
        if target_device.type == "cuda":
            torch.cuda.synchronize()

        times_ms: list[float] = []
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            model(dummy)
            if target_device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    if was_training:
        model.train()

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / max(mean_ms, 1e-6)
    return mean_ms, p95_ms, fps


def profile_model(
    model: nn.Module,
    image_size: int = 224,
    device: torch.device | None = None,
    warmup_runs: int = 10,
    timed_runs: int = 40,
) -> ModelProfile:
    """Collect full parameter, memory, FLOPs, and latency profile."""
    target_device = device or next(model.parameters()).device
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    serialized_size_mb = buf.tell() / (1024.0 * 1024.0)

    macs, flops = count_macs_and_flops(model, (1, 3, image_size, image_size), device=target_device)
    mean_ms, p95_ms, fps = benchmark_inference_latency(
        model,
        (1, 3, image_size, image_size),
        device=target_device,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )

    return ModelProfile(
        backbone=getattr(model, "backbone_name", model.__class__.__name__),
        total_params=total_params,
        trainable_params=trainable_params,
        param_memory_mb=round(param_bytes / (1024.0 * 1024.0), 3),
        serialized_size_mb=round(serialized_size_mb, 3),
        macs=macs,
        flops=flops,
        gflops=round(flops / 1e9, 4),
        latency_mean_ms=round(mean_ms, 3),
        latency_p95_ms=round(p95_ms, 3),
        throughput_fps=round(fps, 2),
        device=str(target_device),
    )
