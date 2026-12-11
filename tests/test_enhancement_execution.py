"""GPU-only selection must fail closed, without importing optional ML eagerly."""
from types import SimpleNamespace

import pytest

from isharescreen.enhancement import execution, variants


@pytest.mark.parametrize("key", ["quicksrnet", "plainusr-coreml", "rt4ksr-coreml", "efrlfn-coreml"])
def test_gpu_only_disables_cpu_capable_choices(monkeypatch, tmp_path, key):
    monkeypatch.setenv("ISS_SR_GPU_ONLY", "1")
    # Core ML choices are only listed on macOS; the GPU-only rule applies there.
    monkeypatch.setattr(variants.sys, "platform", "darwin")
    option = next(x for x in variants.availability(tmp_path) if x["id"] == key)
    assert not option["available"] and "CPU" in option["reason"]
    with pytest.raises(ValueError, match="CPU"):
        variants.load(key, home=tmp_path)


def test_cpu_and_enabled_mps_fallback_are_rejected(monkeypatch):
    monkeypatch.setenv("ISS_SR_GPU_ONLY", "1")
    with pytest.raises(ValueError, match="CPU inference"):
        execution.resolve_device("plainusr", "cpu")
    pytest.importorskip("torch")
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(ValueError, match="fallback disabled"):
        execution.resolve_device("plainusr", "mps")


def test_non_gpu_adapter_or_parameters_are_rejected(monkeypatch):
    monkeypatch.setenv("ISS_SR_GPU_ONLY", "1")
    with pytest.raises(ValueError, match="non-GPU"):
        execution.validate_adapter(SimpleNamespace(device="cpu"))
    torch = pytest.importorskip("torch")
    adapter = SimpleNamespace(device="mps", model=torch.nn.Conv2d(3,3,1), provenance={})
    with pytest.raises(ValueError, match="parameters"):
        execution.validate_adapter(adapter)


def test_non_strict_mode_is_unchanged(monkeypatch):
    monkeypatch.delenv("ISS_SR_GPU_ONLY", raising=False)
    assert execution.resolve_device("quicksrnet", "auto") == "auto"


@pytest.mark.parametrize("key", ["bilinear", "bicubic", "sharpen"])
def test_gpu_only_runs_interpolation_baselines_on_gpu(monkeypatch, key):
    torch = pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    import numpy as np
    monkeypatch.setenv("ISS_SR_GPU_ONLY", "1")
    assert not execution.disabled_reason(key)
    adapter = variants.load(key)
    assert adapter.device.startswith("cuda") and adapter.provenance["gpu_only"]
    rng = np.random.default_rng(0)
    rgb = cv2.GaussianBlur(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8), (0, 0), 2)
    rgb[10:20, 10:40] = 255
    out, _ = adapter(rgb)
    ref = cv2.resize(rgb, (192, 128), interpolation=cv2.INTER_LINEAR if key == "bilinear" else cv2.INTER_CUBIC)
    if key == "sharpen":
        ref = cv2.addWeighted(ref, 1.5, cv2.GaussianBlur(ref, (0, 0), 1.0), -0.5, 0)
    # Same kernels as the OpenCV baselines; only float rounding differs.
    assert out.shape == ref.shape and np.abs(out.astype(int) - ref).max() <= 2
