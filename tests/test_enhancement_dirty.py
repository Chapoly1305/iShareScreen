"""Dirty-tile refinement re-enhances only changed rows and matches full frames.

Real-model equivalence was measured on 2026-12-11 (RTX 4090, 720p CodeSCAN
frames): EDSR/SAFMN within ±2 levels of full-frame output; IMDN/EfRLFN not
crop-invariant, hence excluded from DIRTY_FAMILIES.
"""
import time

import numpy as np
import pytest

from isharescreen.enhancement import live
from isharescreen.enhancement.live import CanvasSnapshot, dirty_capable, dirty_rows, refine_rows
from isharescreen.proxy.media.tiles import TileFrame

W, SLOT, H, N = 16, 48, 176, 4  # last tile shorter, like 720 = 3×192 + 144


def tile(value):
    return TileFrame(bytes([value]) * W * SLOT, bytes([128]) * W * SLOT, bytes([128]) * W * SLOT,
                     W, SLOT, W, W, W, SLOT)


def snapshot(values):
    return CanvasSnapshot(W, H, tuple((tile(v), SLOT) for v in values))


class LocalModel:
    """×2 nearest upscale of a 5-row vertical box blur: receptive field ±2 rows."""

    def __init__(self):
        self.rows = []

    def __call__(self, rgb):
        self.rows.append(rgb.shape[0])
        x = rgb.astype(np.float32)
        padded = np.pad(x, ((2, 2), (0, 0), (0, 0)), mode="edge")
        blurred = sum(padded[i : i + rgb.shape[0]] for i in range(5)) / 5
        out = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
        return out.repeat(2, axis=0).repeat(2, axis=1), {"inference_ms": 1.0, "total_ms": 1.0}


def compose(frame):
    out = np.zeros((frame.height, frame.width, 3), np.uint8)
    for i, (t, slot) in enumerate(frame.tiles):
        out[i * slot : min((i + 1) * slot, frame.height)] = t.y[0] + np.arange(slot)[: min(slot, frame.height - i * slot), None, None] % 7
    return out


def test_dirty_rows_finds_and_merges_changed_tiles():
    a = snapshot([10, 20, 30, 40])
    assert dirty_rows(a, a) == []
    assert dirty_rows(a, snapshot([10, 20, 30, 40])) == []  # equal bytes, new objects
    assert dirty_rows(a, snapshot([10, 99, 30, 40])) == [(48, 96)]
    assert dirty_rows(a, snapshot([10, 99, 98, 40])) == [(48, 144)]
    assert dirty_rows(a, snapshot([99, 20, 30, 98])) == [(0, 48), (144, 176)]
    assert dirty_rows(a, CanvasSnapshot(W, H + 2, a.tiles)) is None


@pytest.mark.parametrize("values", [[10, 99, 30, 40], [99, 20, 30, 40], [10, 20, 30, 99], [99, 20, 30, 98]])
def test_refined_rows_equal_full_frame(values):
    model = LocalModel()
    before, after = compose(snapshot([10, 20, 30, 40])), compose(snapshot(values))
    previous, _ = model(before)
    full, _ = model(after)
    spans = dirty_rows(snapshot([10, 20, 30, 40]), snapshot(values))
    out, timing = refine_rows(model, after, previous, spans, halo=8)
    np.testing.assert_array_equal(out, full)
    assert timing["input_rows"] < H


def test_capability_excludes_whole_image_models():
    assert dirty_capable("edsr") and dirty_capable("ft-safmn-codescan-epoch-85")
    assert dirty_capable("ft-edsr-fold-0-epoch-1500-current")
    for key in ("imdn", "ft-imdn-codescan-epoch-85", "ft-efrlfn-codescan-epoch-100",
                "quicksrnet-torch", "quicksrnet-mps-fp16", "bicubic", "off"):
        assert not dirty_capable(key), key


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(live, "availability", lambda: [
        dict(id="off", available=True), dict(id="edsr", available=True), dict(id="imdn", available=True)])
    monkeypatch.setattr(live, "compose", compose)
    monkeypatch.setattr(live, "DIRTY_HALO", 8)
    monkeypatch.setattr(live.refine_rows, "__defaults__", (8,))
    model = LocalModel()
    w = live.EnhancementWorker(factory=lambda *a, **k: model)
    yield w, model
    w.close()


def run(worker, frame, count):
    worker.submit(frame)
    deadline = time.monotonic() + 4
    while worker.snapshot()["processed"] < count:
        assert time.monotonic() < deadline, worker.snapshot()
        time.sleep(0.002)
    return worker.snapshot()["timing_ms"], worker.poll()


def test_worker_refines_changed_tile_and_can_be_switched_off(worker):
    w, model = worker
    w.select("edsr")
    timing, _ = run(w, snapshot([10, 20, 30, 40]), 1)
    assert timing["mode"] == "full" and model.rows[-1] == H
    timing, result = run(w, snapshot([10, 99, 30, 40]), 2)
    assert timing["mode"] == "dirty" and model.rows[-1] < H
    np.testing.assert_array_equal(result.rgb, LocalModel()(compose(snapshot([10, 99, 30, 40])))[0])
    w.set_dirty_tiles(False)
    assert w.snapshot()["dirty_tiles"] is False
    timing, _ = run(w, snapshot([10, 98, 30, 40]), 3)
    assert timing["mode"] == "full" and model.rows[-1] == H


def test_worker_never_refines_whole_image_models(worker):
    w, model = worker
    w.select("imdn")
    run(w, snapshot([10, 20, 30, 40]), 1)
    timing, _ = run(w, snapshot([10, 99, 30, 40]), 2)
    assert timing["mode"] == "full" and model.rows[-1] == H
    assert w.snapshot()["dirty_supported"] is False
