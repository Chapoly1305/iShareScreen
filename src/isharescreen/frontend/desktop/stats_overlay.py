"""On-video statistics overlay for the native desktop viewer.

Draws, over the video, the decoder tile boundaries (with per-tile update
rates) and a panel of live numbers plus short history curves: GPU usage,
present rate, super-resolution processing latency and output age.

The overlay is a single RGBA image at window resolution, redrawn a few times
per second on the render thread and composited by `Renderer` with the same
alpha-blended quad pipeline as the cursor. Toggle it from Diagnostics
("Statistics overlay") or start with ISS_STATS_OVERLAY=1.
"""
from __future__ import annotations

from collections import deque
import ctypes
import ctypes.util
import logging
import threading
import time

import numpy as np

log = logging.getLogger(__name__)

HISTORY = 120          # samples per curve
INTERVAL_S = 0.25      # redraw/sample period → 30 s of history


class GpuMonitor:
    """GPU utilisation and memory through NVML (driver library, no pip deps).

    Polls once per second on a daemon thread; `sample()` returns the latest
    reading or None where NVML is unavailable (non-NVIDIA, macOS).
    """

    class _Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class _Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                    ("used", ctypes.c_ulonglong)]

    def __init__(self, index: int = 0):
        self._latest = None
        self._stop = threading.Event()
        try:
            name = ctypes.util.find_library("nvidia-ml") or "libnvidia-ml.so.1"
            self._nvml = ctypes.CDLL(name)
            if self._nvml.nvmlInit_v2() != 0:
                raise OSError("nvmlInit failed")
            self._handle = ctypes.c_void_p()
            if self._nvml.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self._handle)) != 0:
                raise OSError("no NVML device")
            buf = ctypes.create_string_buffer(96)
            self._nvml.nvmlDeviceGetName(self._handle, buf, 96)
            self.name = buf.value.decode(errors="replace")
        except OSError as error:
            log.info("stats overlay: GPU usage unavailable (%s)", error)
            self._nvml = None
            return
        threading.Thread(target=self._poll, name="iss-gpu-monitor", daemon=True).start()

    def _poll(self):
        while not self._stop.is_set():
            util, mem = self._Util(), self._Mem()
            if (self._nvml.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util)) == 0
                    and self._nvml.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0):
                self._latest = (util.gpu, mem.used / 2**30, mem.total / 2**30)
            self._stop.wait(1.0)

    def sample(self):
        return self._latest

    def close(self):
        self._stop.set()


class StatsOverlay:
    def __init__(self, num_tiles: int, gpu: GpuMonitor | None = None):
        self.gpu = gpu if gpu is not None else GpuMonitor()
        self.reset(num_tiles)
        self._next = 0.0
        self._font = self._small = None
        # Drawing a window-sized image takes ~15 ms: keep it off the render
        # thread. One pending request, one finished image.
        self._cv = threading.Condition()
        self._job = self._done = None
        self._closed = False
        threading.Thread(target=self._render_loop, name="iss-stats-overlay", daemon=True).start()

    def request(self, width: int, height: int, crop: tuple, slot_h: int) -> None:
        """Queue a redraw of the latest sample; replaces any queued request."""
        with self._cv:
            self._job = (width, height, tuple(crop), slot_h)
            self._cv.notify()

    def take(self):
        """The most recently finished overlay image, once, or None."""
        with self._cv:
            done, self._done = self._done, None
            return done

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify()
        self.gpu.close()

    def _render_loop(self):
        while True:
            with self._cv:
                while self._job is None and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                job, self._job = self._job, None
            try:
                image = self.render(*job)
            except Exception:
                log.exception("statistics overlay drawing failed")
                continue
            with self._cv:
                self._done = image

    def reset(self, num_tiles: int) -> None:
        """Start counting for a (re)configured canvas."""
        self.num_tiles = num_tiles
        self._tile_counts = [0] * num_tiles
        self._tile_fps = [0.0] * num_tiles
        self._tile_last = [0.0] * num_tiles
        # Decoded frames are not content changes: compare each with the
        # previous one, and size the change (sampled luma rows).
        self._tile_prev = [None] * num_tiles
        self._tile_changes = [0] * num_tiles
        self._tile_frac = [0.0] * num_tiles   # sum of changed-pixel fractions
        self._tile_peak = [0] * num_tiles     # max |Δ luma| in the interval
        self._tile_change = [None] * num_tiles
        self._presents = 0
        self._mark = time.monotonic()
        self._prev_processed = None
        self.series = {name: deque(maxlen=HISTORY) for name in
                       ("gpu", "present_fps", "sr_ms", "sr_age_ms", "sr_fps")}
        self.latest = {}

    # -- counters fed by the render loop ------------------------------------

    def note_tile(self, index: int, tile=None) -> None:
        """Count a decoded frame; with `tile`, also measure whether and how
        much its pixels differ from the previous frame of that tile."""
        if not 0 <= index < self.num_tiles:
            return
        self._tile_counts[index] += 1
        self._tile_last[index] = time.monotonic()
        if tile is None:
            return
        previous, self._tile_prev[index] = self._tile_prev[index], tile
        if previous is None or tile is previous:
            return
        if (previous.width, previous.height, previous.y_stride) != (tile.width, tile.height, tile.y_stride):
            self._tile_changes[index] += 1
            self._tile_frac[index] += 1.0
            return
        if tile.y == previous.y and tile.u == previous.u and tile.v == previous.v:
            return
        self._tile_changes[index] += 1
        rows = slice(None, None, 4)
        new = np.frombuffer(tile.y, np.uint8).reshape(tile.height, tile.y_stride)[rows, : tile.width]
        old = np.frombuffer(previous.y, np.uint8).reshape(tile.height, tile.y_stride)[rows, : tile.width]
        delta = np.abs(new.astype(np.int16) - old)
        self._tile_frac[index] += float(np.count_nonzero(delta)) / delta.size
        self._tile_peak[index] = max(self._tile_peak[index], int(delta.max()))

    def note_present(self) -> None:
        self._presents += 1

    # -- sampling ---------------------------------------------------------

    def due(self, now: float | None = None) -> bool:
        return (now or time.monotonic()) >= self._next

    def sample(self, enhancement: dict | None, decoder: str = "") -> None:
        now = time.monotonic()
        self._next = now + INTERVAL_S
        dt = max(1e-3, now - self._mark)
        self._mark = now
        self._tile_fps = [c / dt for c in self._tile_counts]
        self._tile_change = [
            (n / dt, (f / n) if n else 0.0, p)
            for n, f, p in zip(self._tile_changes, self._tile_frac, self._tile_peak)
        ]
        self._tile_counts = [0] * self.num_tiles
        self._tile_changes = [0] * self.num_tiles
        self._tile_frac = [0.0] * self.num_tiles
        self._tile_peak = [0] * self.num_tiles
        present_fps, self._presents = self._presents / dt, 0
        gpu = self.gpu.sample()
        sr = enhancement or {}
        active = sr.get("displayed") not in (None, "off") or sr.get("active") not in (None, "off")
        processed = sr.get("processed")
        sr_fps = None
        if processed is not None and self._prev_processed is not None:
            sr_fps = max(0, processed - self._prev_processed) / dt
        self._prev_processed = processed
        timing = sr.get("timing_ms") or {}
        self.latest = dict(
            decoder=decoder, gpu=gpu, present_fps=present_fps,
            model=(sr.get("provenance") or {}).get("label") if active else None,
            sr_state=sr.get("state"), sr_ms=sr.get("last_ms") if active else None,
            sr_age_ms=sr.get("age_ms") if active else None,
            inference_ms=timing.get("inference_ms") if active else None,
            sr_mode=timing.get("mode") if active else None,
            sr_rows=timing.get("input_rows") if active else None,
            dirty_on=sr.get("dirty_tiles"), dirty_ok=sr.get("dirty_supported"),
            sr_fps=sr_fps if active else None, p50_ms=sr.get("p50_ms") if active else None,
            submitted=sr.get("submitted"), processed=processed,
            dropped=sr.get("dropped"), stale=sr.get("discarded_stale"),
            tile_age=[now - t if t else None for t in self._tile_last],
        )
        self.series["gpu"].append(gpu[0] if gpu else None)
        self.series["present_fps"].append(present_fps)
        self.series["sr_ms"].append(self.latest["sr_ms"])
        self.series["sr_age_ms"].append(self.latest["sr_age_ms"])
        self.series["sr_fps"].append(self.latest["sr_fps"])
        self.latest["tile_fps"] = list(self._tile_fps)
        self.latest["tile_change"] = list(self._tile_change)

    # -- drawing ----------------------------------------------------------

    def _fonts(self):
        if self._font is None:
            from PIL import ImageFont
            try:
                self._font = ImageFont.load_default(size=15)
                self._small = ImageFont.load_default(size=12)
            except TypeError:  # Pillow < 10.1 has no sized default font
                self._font = self._small = ImageFont.load_default()
        return self._font, self._small

    def render(self, width: int, height: int, crop: tuple, slot_h: int) -> np.ndarray:
        """RGBA overlay for a `width`×`height` window showing canvas `crop`."""
        from PIL import Image, ImageDraw
        font, small = self._fonts()
        image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        self._draw_tiles(draw, width, height, crop, slot_h, small)
        self._draw_panel(draw, font, small, (width, height), crop)
        return np.asarray(image)

    def _draw_tiles(self, draw, width, height, crop, slot_h, font):
        rx, ry, cw, ch = crop
        if cw <= 0 or ch <= 0 or slot_h <= 0:
            return
        scale_y = height / ch
        for i in range(self.num_tiles):
            top = (i * slot_h - ry) * scale_y
            if i:
                y = round(top)
                if 0 < y < height:
                    for x in range(0, width, 12):  # dashed boundary
                        draw.line([(x, y), (min(x + 7, width), y)], fill=(255, 210, 0, 230), width=2)
            fps = self.latest.get("tile_fps") or self._tile_fps
            label = f"tile {i} · decoded {fps[i] if i < len(fps) else 0:4.1f}/s"
            change = (self.latest.get("tile_change") or [None] * self.num_tiles)[i]
            if change is not None:
                rate, frac, peak = change
                label += f" · changed {rate:4.1f}/s"
                if rate:
                    label += f" ({frac * 100:4.1f}% px, max {peak} lv)"
            tx, ty = width - 8, max(2, round(top) + 4)
            if ty < height - 14:
                box = draw.textbbox((0, 0), label, font=font)
                w = box[2] - box[0]
                draw.rectangle([tx - w - 6, ty - 2, tx + 2, ty + 15], fill=(0, 0, 0, 150))
                draw.text((tx - w - 2, ty), label, font=font, fill=(255, 220, 80, 255))

    def _draw_panel(self, draw, font, small, window=(0, 0), crop=(0, 0, 0, 0)):
        s = self.latest
        x0, y0, w = 10, 10, 420
        lines = []
        win_w, win_h = window
        in_w, in_h = crop[2], crop[3]
        if in_w and in_h:
            lines.append(f"input {in_w}x{in_h} -> window {win_w}x{win_h} "
                         f"(x{win_w / in_w:.2f}, x{win_h / in_h:.2f})")
            if s.get("model"):
                sr_w, sr_h = 2 * in_w, 2 * in_h
                lines.append(f"SR output {sr_w}x{sr_h} -> window "
                             f"(x{win_w / sr_w:.2f}, x{win_h / sr_h:.2f})")
        gpu = s.get("gpu")
        lines.append(f"GPU {gpu[0]:3d}%   VRAM {gpu[1]:.1f}/{gpu[2]:.0f} GiB" if gpu else "GPU usage n/a")
        tile_fps = self.latest.get("tile_fps") or self._tile_fps
        video = max(tile_fps) if tile_fps else 0.0
        lines.append(f"video {video:4.1f} fps/tile   window redraws {s.get('present_fps', 0):5.1f}/s")
        lines.append(f"decoder {s.get('decoder') or '?'}")
        if s.get("model"):
            lines.append("SR " + s["model"].replace("×", "x")[:46])
            lines.append(_fmt("SR latency", s.get("sr_ms"), "ms") + "  " + _fmt("p50", s.get("p50_ms"), "ms"))
            lines.append(_fmt("inference", s.get("inference_ms"), "ms") + "  " + _fmt("age", s.get("sr_age_ms"), "ms"))
            lines.append(_fmt("SR output", s.get("sr_fps"), "fps")
                         + f"   shown {s.get('processed', 0)} of {s.get('submitted', 0)} changes")
            mode = s.get("sr_mode") or "–"
            rows = f", {s['sr_rows']} rows" if s.get("sr_rows") is not None else ""
            if not s.get("dirty_ok"):
                policy = "full frame (model needs whole image)"
            elif s.get("dirty_on"):
                policy = "changed tiles only"
            else:
                policy = "full frame (dirty tiles off)"
            lines.append(f"SR input: {policy}")
            lines.append(f"last pass: {mode}{rows}")
        else:
            lines.append("SR off (native scaling)")
        charts = [("GPU %", "gpu", (120, 200, 255), 100.0),
                  ("window redraws/s", "present_fps", (140, 230, 140), None)]
        if s.get("model"):
            charts += [("SR latency ms", "sr_ms", (255, 150, 90), None),
                       ("SR age ms", "sr_age_ms", (230, 120, 230), None)]
        chart_h, gap = 46, 6
        h = 10 + 19 * len(lines) + len(charts) * (chart_h + gap) + 8
        draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(10, 12, 16, 228), outline=(90, 100, 120, 240))
        y = y0 + 8
        for text in lines:
            draw.text((x0 + 10, y), text, font=font, fill=(235, 240, 248, 255))
            y += 19
        for title, key, color, fixed_max in charts:
            self._chart(draw, small, (x0 + 10, y + 2, x0 + w - 10, y + chart_h), title,
                        list(self.series[key]), color, fixed_max)
            y += chart_h + gap

    @staticmethod
    def _chart(draw, font, box, title, values, color, fixed_max):
        left, top, right, bottom = box
        # ImageDraw replaces pixels (no blending): use an opaque-ish fill.
        draw.rectangle(box, fill=(28, 32, 40, 240))
        known = [v for v in values if v is not None]
        peak = fixed_max or max(known + [1.0]) * 1.15
        last = f"{known[-1]:.1f}" if known else "–"
        draw.text((left + 4, top + 1), f"{title}  {last}  (max {max(known):.1f})" if known else title,
                  font=font, fill=(200, 206, 216, 255))
        if len(values) < 2:
            return
        step = (right - left) / (HISTORY - 1)
        start = left + (HISTORY - len(values)) * step
        points = []
        for i, v in enumerate(values):
            if v is None:
                if len(points) > 1:
                    draw.line(points, fill=color + (255,), width=2)
                points = []
                continue
            y = bottom - 2 - (bottom - top - 16) * min(v, peak) / peak
            points.append((start + i * step, y))
        if len(points) > 1:
            draw.line(points, fill=color + (255,), width=2)


def _fmt(name, value, unit):
    return f"{name} {value:6.1f} {unit}" if value is not None else f"{name}    – {unit}"
