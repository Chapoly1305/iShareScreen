"""Bounded latest-canvas inference; all Torch work lives off the render thread."""

from __future__ import annotations

from collections import deque
import logging
import os
import threading
import time
from typing import NamedTuple

import numpy as np

from .variants import availability, load
from ..proxy.media.tiles import TileFrame

log = logging.getLogger(__name__)


class CanvasSnapshot(NamedTuple):
    """Immutable tile references captured on the render thread."""

    width: int
    height: int
    tiles: tuple[tuple[TileFrame, int], ...]


# Dirty-tile refinement: when only some tiles changed, re-run the model on the
# changed rows only and paste them into the previous enhanced frame. Output
# rows within HALO of a change are recomputed too (their receptive field sees
# it), from input extended by another HALO.
# Measured 2026-12-11 on an RTX 4090 at 720p (tests/test_enhancement_dirty.py):
# - EDSR, SAFMN: within ±2 levels of full-frame output; one changed tile
#   takes 22–45 ms instead of ~98 ms.
# - QuickSRNet, PlainUSR, RT4KSR: exact, but ~2–7 ms either way: no gain.
# - IMDN, EfRLFN: attention/statistics over the whole image, so a crop
#   changes ~5–17 % of pixels by up to 33 levels: never refine these.
DIRTY_HALO = 32
DIRTY_FAMILIES = frozenset({"edsr", "safmn"})
DIRTY_MAX_FRACTION = 0.6  # above this a full frame is no slower


def dirty_capable(key: str) -> bool:
    if "coreml" in key or "mps-fp16" in key:  # fixed-shape deployments
        return False
    return key.removeprefix("ft-").split("-")[0] in DIRTY_FAMILIES


def dirty_rows(previous, current):
    """Changed canvas row spans between two snapshots, merged; None if the
    geometry differs (then the whole frame must be processed)."""
    if (previous.width, previous.height, len(previous.tiles)) != (
        current.width, current.height, len(current.tiles)
    ):
        return None
    spans = []
    for i, ((old, old_slot), (new, slot)) in enumerate(zip(previous.tiles, current.tiles)):
        if old_slot != slot:
            return None
        if new is old or new == old:
            continue
        y0, y1 = i * slot, min((i + 1) * slot, current.height)
        if y1 <= y0:
            continue
        if spans and spans[-1][1] >= y0:
            spans[-1] = (spans[-1][0], max(spans[-1][1], y1))
        else:
            spans.append((y0, y1))
    return spans


def refine_rows(model, rgb, previous, spans, halo=DIRTY_HALO):
    """Re-enhance only `spans` of `rgb`, pasted into a copy of `previous`."""
    height = rgb.shape[0]
    regions = []  # (out0, out1, in0, in1), merged where inputs overlap
    for y0, y1 in spans:
        o0, o1 = max(0, y0 - halo), min(height, y1 + halo)
        i0, i1 = max(0, o0 - halo), min(height, o1 + halo)
        if regions and regions[-1][3] >= i0:
            p = regions[-1]
            o0, i0 = p[0], p[2]
            regions[-1] = (o0, o1, i0, i1)
        else:
            regions.append((o0, o1, i0, i1))
    out = previous.copy()
    total = {}
    for o0, o1, i0, i1 in regions:
        part, timing = model(np.ascontiguousarray(rgb[i0:i1]))
        out[2 * o0 : 2 * o1] = part[2 * (o0 - i0) : 2 * (o1 - i0)]
        for name, value in timing.items():
            if isinstance(value, (int, float)):
                total[name] = total.get(name, 0.0) + value
    total["input_rows"] = sum(i1 - i0 for _, _, i0, i1 in regions)
    return out, total


class FrameRequest(NamedTuple):
    """One replaceable request, owned by a control/geometry generation."""

    generation: int
    submitted_at: float
    frame: CanvasSnapshot | np.ndarray
    revision: int


class EnhancedFrame(NamedTuple):
    """CPU RGB result; only the render thread may upload it to a texture."""

    generation: int
    model: str
    rgb: np.ndarray
    timing: dict[str, float]
    revision: int


def tile_rgb(tile):
    """Match the viewer's full-range BT.709 shader, including row padding."""
    import cv2

    y = np.frombuffer(tile.y, np.uint8).reshape(tile.height, tile.y_stride)[
        :, : tile.width
    ]
    ch, cw = tile.chroma_height, tile.chroma_width
    u = np.frombuffer(tile.u, np.uint8).reshape(ch, tile.uv_stride)
    if tile.v is None:
        u, v = u[:, : 2 * cw : 2], u[:, 1 : 2 * cw : 2]
    else:
        u = u[:, :cw]
        v = np.frombuffer(tile.v, np.uint8).reshape(ch, tile.uv_stride)[:, :cw]
    if (cw, ch) != (tile.width, tile.height):
        u = cv2.resize(u, (tile.width, tile.height), interpolation=cv2.INTER_LINEAR)
        v = cv2.resize(v, (tile.width, tile.height), interpolation=cv2.INTER_LINEAR)
    yf, cb, cr = (
        y.astype(np.float32) / 255,
        u.astype(np.float32) / 255 - 0.5,
        v.astype(np.float32) / 255 - 0.5,
    )
    # Keep contiguous planes through quantization, then interleave bytes.
    # Interleaving FP32 first creates several full RGB temporaries per tile.
    # Preserve the shader's FP32 operation order and round-to-even convention.
    rgb = np.empty((3, tile.height, tile.width), np.float32)
    np.multiply(cr, 1.5748, out=rgb[0])
    np.add(yf, rgb[0], out=rgb[0])
    np.multiply(cb, 0.187324, out=rgb[1])
    np.subtract(yf, rgb[1], out=rgb[1])
    np.subtract(rgb[1], 0.468124 * cr, out=rgb[1])
    np.multiply(cb, 1.8556, out=rgb[2])
    np.add(yf, rgb[2], out=rgb[2])
    np.multiply(rgb, 255, out=rgb)
    # Saturating conversion rounds and clips in one pass. Keep the multiply
    # above in FP32: folding its scale into OpenCV changes half-way rounding.
    packed = cv2.add(rgb.reshape(-1, tile.width), 0, dtype=cv2.CV_8U)
    return cv2.merge(tuple(packed.reshape(rgb.shape)))


class TileCanvas:
    """Snapshot latest state of every tile, clipping encoder CTU padding.

    Tiles have no common frame timestamp in TileFrame. This composes a fully
    populated latest-state canvas, not an atomic cross-tile video frame.
    """

    def __init__(self, width, height, num_tiles):
        self.width, self.height, self.num_tiles = width, height, num_tiles
        self.tiles = {}

    def update(self, index, tile, slot_height):
        previous = self.tiles.get(index)
        # Decoders may publish the same still image repeatedly. Byte equality
        # avoids invalidating a useful refinement for an identical picture.
        if previous is not None and previous == (tile, slot_height):
            return False
        self.tiles[index] = (tile, slot_height)
        return True

    def snapshot(self):
        if len(self.tiles) != self.num_tiles:
            return None
        return CanvasSnapshot(
            self.width, self.height, tuple(self.tiles[i] for i in range(self.num_tiles))
        )


def compose(snapshot):
    width, height, tiles = snapshot
    out = np.zeros((height, width, 3), dtype=np.uint8)
    for i, (tile, slot) in enumerate(tiles):
        y = i * slot
        rows, cols = min(tile.height, slot, height - y), min(tile.width, width)
        if rows > 0 and cols > 0:
            out[y : y + rows, :cols] = tile_rgb(tile)[:rows, :cols]
    return out


class EnhancementWorker:
    """Single inference thread with one pending request and one consumable result.

    Model selection, canvas replacement and shutdown invalidate generations.
    Neither late results nor late errors may affect a newer generation. Model
    construction and inference never hold the control condition lock.
    """

    def __init__(self, device="auto", factory=load, wakeup=None):
        self.device, self.factory = device, factory
        self._wakeup = wakeup
        self._cv = threading.Condition()
        self._selected, self._generation, self._pending, self._result = (
            "off",
            0,
            None,
            None,
        )
        self._revision = 0
        self._closed = False
        # Runtime toggle (Diagnostics); ISS_SR_DIRTY_TILES=0 starts disabled.
        self.dirty_tiles = os.environ.get("ISS_SR_DIRTY_TILES", "1") != "0"
        self._options = availability()
        self._stats = {
            "selected": "off",
            "active": "off",
            "displayed": "off",
            "state": "bypass",
            "error": "",
            "submitted": 0,
            "processed": 0,
            "dropped": 0,
            "device": device,
            "provenance": {},
            "timing_ms": {},
            "display_upload_ms": None,
            "discarded_stale": 0,
        }
        self._latencies = deque(maxlen=120)
        self._thread = threading.Thread(
            target=self._run, name="iss-super-resolution", daemon=True
        )
        self._thread.start()

    def select(self, key):
        if not any(x["id"] == key and x["available"] for x in self._options):
            raise ValueError(f"Model unavailable: {key}")
        with self._cv:
            if self._closed:
                raise ValueError("Enhancement worker is closed")
            if key == self._selected:
                return
            self._selected = key
            self._generation += 1
            self._pending = self._result = None
            self._latencies.clear()
            self._stats.update(
                selected=key,
                active="off",
                displayed="off",
                state="bypass" if key == "off" else "loading",
                error="",
                last_ms=None,
                age_ms=None,
                provenance={},
                timing_ms={},
                display_upload_ms=None,
            )
            self._cv.notify_all()

    def set_dirty_tiles(self, enabled: bool) -> None:
        """Toggle dirty-tile refinement; takes effect on the next frame."""
        with self._cv:
            self.dirty_tiles = bool(enabled)
        log.info("enhancement: dirty-tile refinement %s", "on" if enabled else "off")

    def invalidate(self):
        """Discard in-flight old-geometry output after a canvas rebuild."""
        with self._cv:
            self._generation += 1
            self._pending = self._result = None
            self._latencies.clear()
            self._stats.update(
                displayed="off",
                last_ms=None,
                age_ms=None,
                timing_ms={},
                display_upload_ms=None,
            )
            self._cv.notify_all()

    def submit(self, frame):
        with self._cv:
            if (
                self._selected == "off"
                or self._closed
                or self._stats["state"] == "error"
            ):
                return
            if self._pending is not None:
                self._stats["dropped"] += 1
            self._revision += 1
            self._result = None
            # TileFrames own immutable byte buffers; retaining a snapshot is cheap.
            self._pending = FrameRequest(
                self._generation, time.monotonic(), frame, self._revision
            )
            self._stats["submitted"] += 1
            self._cv.notify_all()

    def content_changed(self):
        """Note newer content without discarding the displayed enhancement.

        The last enhanced frame stays on screen until a newer one is ready
        (bounded by one inference, reported as age_ms). Only a model or
        geometry change (generation) invalidates enhanced output; clearing on
        every content change alternated enhanced and native pictures whenever
        content changed faster than inference.
        """
        with self._cv:
            self._revision += 1
            if self._pending is not None:
                self._stats["dropped"] += 1
            self._pending = None

    def poll(self):
        with self._cv:
            result, self._result = self._result, None
            if result is None or result.generation != self._generation:
                return None
            return result

    def displayed(self, generation, key, upload_ms=None, revision=None):
        """Confirm presentation only if the control state still owns this output."""
        with self._cv:
            if (
                not self._closed
                and generation == self._generation
                and key == self._selected
                and self._stats["state"] != "error"
            ):
                self._stats["displayed"] = key
                self._stats["display_upload_ms"] = upload_ms
                return True
            return False

    def fail(self, error, generation=None, revision=None):
        """Fail only the generation that owns a render-thread upload error."""
        with self._cv:
            if (
                self._closed
                or (generation is not None and generation != self._generation)
                or (revision is not None and revision != self._revision)
            ):
                return False
            self._generation += 1
            self._pending = self._result = None
            self._stats.update(
                state="error", active="off", displayed="off", error=str(error)
            )
            return True

    def snapshot(self):
        with self._cv:
            return dict(
                self._stats,
                provenance=dict(self._stats["provenance"]),
                timing_ms=dict(self._stats["timing_ms"]),
                options=[dict(option) for option in self._options],
                pending=int(self._pending is not None),
                generation=self._generation,
                content_revision=self._revision,
                dirty_tiles=self.dirty_tiles,
                dirty_supported=dirty_capable(self._selected),
                p50_ms=float(np.median(self._latencies)) if self._latencies else None,
            )

    def close(self):
        with self._cv:
            self._closed = True
            self._generation += 1
            self._pending = self._result = None
            self._stats.update(state="closed", active="off", displayed="off")
            self._cv.notify_all()
        self._thread.join(timeout=2)

    def _wake_renderer(self):
        if self._wakeup is not None:
            try:
                self._wakeup()
            except Exception:
                log.exception("enhancement renderer wakeup failed")

    def _run(self):
        model, loaded = None, "off"
        # Last result this thread produced, for dirty-tile refinement:
        # (generation, key, snapshot, enhanced rgb).
        previous = None
        while True:
            with self._cv:
                self._cv.wait_for(
                    lambda: (
                        self._closed
                        or self._pending is not None
                        or self._selected != loaded
                    )
                )
                if self._closed:
                    return
                generation, key = self._generation, self._selected
                item, self._pending = self._pending, None
            try:
                if key != loaded:
                    model = None  # release previous model before loading the next
                    if key != "off":
                        options = {"device": self.device}
                        if os.environ.get("ISS_SR_PRECISION", "fp32") != "fp32":
                            options["precision"] = os.environ["ISS_SR_PRECISION"]
                        model = self.factory(key, **options)
                    loaded = key
                    with self._cv:
                        if self._closed:
                            return
                        if generation == self._generation:
                            self._stats.update(
                                active=key,
                                state="bypass" if key == "off" else "ready",
                                provenance=dict(getattr(model, "provenance", {})),
                            )
                            # Loading may take seconds. Start with the latest
                            # canvas that arrived during loading, rather than
                            # briefly displaying a cold, obsolete first frame.
                            if self._pending is not None:
                                if item is not None:
                                    self._stats["dropped"] += 1
                                item, self._pending = self._pending, None
                if item is None or key == "off" or item.generation != generation:
                    continue
                with self._cv:
                    if self._closed:
                        return
                    if generation != self._generation:
                        continue  # Selection/geometry changed during cold loading.
                started = time.monotonic()
                frame = item.frame
                rgb = compose(frame) if isinstance(frame, tuple) else frame
                assembly_ms = (time.monotonic() - started) * 1000
                with self._cv:
                    if self._closed:
                        return
                    if generation != self._generation:
                        continue  # Canvas assembly also runs outside the control lock.
                spans = None
                if (
                    previous is not None
                    and previous[:2] == (generation, key)
                    and isinstance(frame, CanvasSnapshot)
                    and self.dirty_tiles
                    and dirty_capable(key)
                ):
                    spans = dirty_rows(previous[2], frame)
                changed = sum(y1 - y0 for y0, y1 in spans) if spans is not None else None
                if spans is not None and changed == 0:
                    out, timing = previous[3], {"total_ms": 0.0}
                    mode = "unchanged"
                elif spans is not None and changed <= DIRTY_MAX_FRACTION * rgb.shape[0]:
                    out, timing = refine_rows(model, rgb, previous[3], spans)
                    mode = "dirty"
                else:
                    out, timing = model(rgb)
                    timing["input_rows"] = rgb.shape[0]
                    mode = "full"
                previous = (generation, key, frame, out) if isinstance(frame, CanvasSnapshot) else None
                timing["mode"] = mode
                timing["changed_rows"] = changed if changed is not None else rgb.shape[0]
                timing["assembly_ms"] = assembly_ms
                timing["assembly_and_processing_ms"] = (
                    time.monotonic() - started
                ) * 1000
                timing["age_ms"] = (time.monotonic() - item.submitted_at) * 1000
                published = False
                with self._cv:
                    if (
                        not self._closed
                        and generation == self._generation
                        and self._stats["state"] != "error"
                    ):
                        # Content may have moved on during inference; a
                        # one-inference-old enhancement beats reverting to native.
                        self._result = EnhancedFrame(
                            generation, key, out, timing, item.revision
                        )
                        self._stats.update(
                            active=key,
                            state="ready",
                            last_ms=timing["assembly_and_processing_ms"],
                            age_ms=timing["age_ms"],
                            device=getattr(model, "device", self.device),
                            timing_ms=dict(timing),
                        )
                        self._stats["processed"] += 1
                        self._latencies.append(timing["assembly_and_processing_ms"])
                        published = True
                    elif not self._closed and generation == self._generation:
                        self._stats["discarded_stale"] += 1
                if published:
                    self._wake_renderer()
            except Exception as exc:
                log.exception("enhancement %s failed", key)
                failed = False
                with self._cv:
                    if (
                        not self._closed
                        and generation == self._generation
                        and (
                            model is None
                            or item is None
                            or item.revision == self._revision
                        )
                    ):
                        # Do not spin/retry a broken model on every render iteration.
                        self._stats.update(
                            state="error", active="off", displayed="off", error=str(exc)
                        )
                        self._pending = self._result = None
                        loaded = key
                        failed = True
                    elif not self._closed and generation == self._generation:
                        self._stats["discarded_stale"] += 1
                if failed:
                    self._wake_renderer()


class EnhancementDisplay:
    """Render-thread bridge between decoded tiles, inference and presentation."""

    def __init__(self, worker, renderer, width, height, num_tiles):
        self.worker, self.renderer = worker, renderer
        self.canvas = TileCanvas(width, height, num_tiles)
        self._selected, self._state, self._dirty = "off", "bypass", False
        self._generation = worker.snapshot()["generation"]

    def reconfigure(self, renderer, width, height, num_tiles):
        self.worker.invalidate()
        self.renderer = renderer
        self.canvas = TileCanvas(width, height, num_tiles)
        self._dirty = False

    def update_tile(self, index, tile, slot_height):
        # Keep presenting the last enhanced frame; step() submits the new
        # canvas and swaps in its result when ready.
        if self.canvas.update(index, tile, slot_height):
            self.worker.content_changed()
            self._dirty = True

    def step(self):
        """Return whether a model switch/result/error requires repainting."""
        status = self.worker.snapshot()
        # A→Original→A can fit between render iterations. Model names alone
        # cannot distinguish those requests or a same-model canvas rebuild.
        selection_changed = status["generation"] != self._generation
        self._generation = status["generation"]
        error_changed = status["state"] == "error" and self._state != "error"
        self._state = status["state"]
        if selection_changed or status["state"] == "error":
            self.renderer.clear_enhancement()
            self._selected = status["selected"]
        if (self._dirty or selection_changed) and self._selected != "off":
            frame = self.canvas.snapshot()
            if frame is not None:
                self.worker.submit(frame)
        self._dirty = False
        result = self.worker.poll()
        if result is None:
            return selection_changed or error_changed
        generation, key, rgb, timing, revision = result
        current = self.worker.snapshot()
        if current["generation"] != generation:
            self.renderer.clear_enhancement()
            return True
        started = time.perf_counter()
        try:
            self.renderer.upload_enhanced(rgb)
            # Controls stay responsive during potentially slow GPU allocation.
            # If selection/geometry changed during upload, bypass before draw.
            if not self.worker.displayed(
                generation,
                key,
                (time.perf_counter() - started) * 1000,
                revision=revision,
            ):
                self.renderer.clear_enhancement()
        except Exception as exc:
            log.exception("enhancement output upload failed")
            self.renderer.clear_enhancement()
            self.worker.fail(exc, generation=generation, revision=revision)
        log.debug(
            "enhancement %s processing %.2fms, display upload enqueue %.2fms",
            key,
            timing["assembly_and_processing_ms"],
            (time.perf_counter() - started) * 1000,
        )
        return True
