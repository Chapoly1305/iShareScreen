"""GPU interpolation baselines for GPU-only live sessions.

The OpenCV baselines in `models.Upscaler` run on the CPU, which GPU-only mode
forbids. These are the same kernels as PyTorch GPU ops, kept out of the frozen
training adapter (`models.py`), whose hash the epoch campaigns pin:

- bilinear / bicubic: half-pixel centers like cv2.INTER_LINEAR / INTER_CUBIC
  (bicubic a = -0.75 in both);
- sharpen: the CPU unsharp mask 1.5·x − 0.5·GaussianBlur(x, σ=1), whose 8-bit
  kernel is 7×7, with reflect-101 borders.

Output matches OpenCV within ±2 levels (float rounding only).
"""
from __future__ import annotations

import time

import numpy as np

from .models import LABELS

KEYS = ("bilinear", "bicubic", "sharpen")


def _module(key: str):
    import torch
    import torch.nn.functional as F

    class Interpolation(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mode = "bilinear" if key == "bilinear" else "bicubic"
            self.sharpen = key == "sharpen"
            taps = torch.exp(-torch.arange(-3, 4, dtype=torch.float64) ** 2 / 2)
            taps = (taps / taps.sum()).float()
            self.register_buffer("blur", (taps[:, None] * taps[None, :]).expand(3, 1, 7, 7).clone())

        def forward(self, x):
            out = F.interpolate(x, scale_factor=2, mode=self.mode, align_corners=False)
            if self.sharpen:
                out = out.clamp(0, 1)  # The CPU path sharpens the saturated uint8 resize.
                blurred = F.conv2d(F.pad(out, (3, 3, 3, 3), mode="reflect"), self.blur, groups=3)
                out = 1.5 * out - 0.5 * blurred
            return out

    return Interpolation()


class GpuInterpolation:
    def __init__(self, key: str, device: str):
        import torch
        if key not in KEYS:
            raise ValueError(f"Not an interpolation baseline: {key}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps"
        self.key, self.device = key, device
        self.model = _module(key).eval().requires_grad_(False).to(device=device, dtype=torch.float32)
        self.provenance = {"id": key, "label": LABELS[key], "parameters": 0, "device": device,
                           "dtype": "float32", "precision": "fp32", "implementation": "torch-gpu"}

    def sync(self):
        import torch
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        elif self.device == "mps":
            torch.mps.synchronize()

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, dict]:
        import torch
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected H×W×3 RGB uint8")
        self.sync()
        t0 = time.perf_counter()
        source = torch.from_numpy(np.ascontiguousarray(rgb))
        t1 = time.perf_counter()
        tensor = source.to(self.device).permute(2, 0, 1).unsqueeze(0).float().div_(255)
        self.sync()
        t2 = time.perf_counter()
        with torch.inference_mode():
            output = self.model(tensor)
        self.sync()
        t3 = time.perf_counter()
        out = (output[0] * 255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
        t4 = time.perf_counter()
        return out, {"prepare_ms": (t1-t0)*1000, "upload_ms": (t2-t1)*1000,
                     "inference_ms": (t3-t2)*1000, "download_ms": (t4-t3)*1000,
                     "total_ms": (t4-t0)*1000}
