"""Lossless continuous GPU-output recording, not a physical-monitor capture.

Encoding runs off the presentation thread. Overflow fails instead of silently
dropping frames. Recorded runs include capture overhead and are not benchmarks.
"""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import queue
import threading
import time

import av
import numpy as np


class DisplayRecording:
    def __init__(self, output: Path, width=1920, height=1080):
        self.output = Path(output)
        self.width, self.height = width, height
        self.pending = queue.Queue(maxsize=64)
        self.rows = []
        self.error = None
        self.first_ns = self.last_ns = self.last_rgb = None
        self.closed = False
        self.submission_ms = []
        if self.output.exists():
            raise FileExistsError(self.output)
        self.thread = threading.Thread(target=self._encode, daemon=True)
        self.thread.start()

    def submit(self, rgb, presented_ns):
        if self.closed:
            raise RuntimeError("Recording already closed")
        if self.error:
            raise RuntimeError("Recording encoder failed") from self.error
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected native RGB uint8 image")
        if self.last_ns is not None and presented_ns <= self.last_ns:
            raise ValueError("Presentation times must increase")
        started = time.perf_counter_ns()
        picture = rgb.copy()
        self.pending.put_nowait((presented_ns, picture))
        if self.first_ns is None:
            self.first_ns = presented_ns
        self.last_ns, self.last_rgb = presented_ns, picture
        self.submission_ms.append((time.perf_counter_ns() - started) / 1e6)

    def _encode(self):
        try:
            with av.open(str(self.output), "w", format="matroska") as container:
                stream = container.add_stream("ffv1", rate=30)
                stream.width, stream.height = self.width, self.height
                stream.pix_fmt = "bgr0"
                stream.time_base = Fraction(1, 1000000)
                stream.codec_context.time_base = stream.time_base
                stream.codec_context.thread_count = 2
                origin = None
                previous_pts = -1
                while True:
                    item = self.pending.get()
                    if item is None:
                        break
                    stamp, rgb = item
                    if origin is None:
                        origin = stamp
                    pts = max(previous_pts + 1, (stamp - origin) // 1000)
                    previous_pts = pts
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    frame.pts, frame.time_base = pts, Fraction(1, 1000000)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                    self.rows.append(
                        {
                            "presented_ns": stamp,
                            "pts_us": pts,
                            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                        }
                    )
                for packet in stream.encode():
                    container.mux(packet)
        except BaseException as error:
            self.error = error

    def close(self, ended_ns=None):
        if self.closed:
            return
        if (
            ended_ns is not None
            and self.last_rgb is not None
            and ended_ns > self.last_ns
        ):
            self.submit(self.last_rgb, ended_ns)
        self.closed = True
        while self.thread.is_alive():
            try:
                self.pending.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.thread.join(timeout=60)
        if self.thread.is_alive():
            raise RuntimeError("Recording encoder did not finish")
        if self.error:
            raise RuntimeError("Recording encoder failed") from self.error
        metadata = {
            "complete": True,
            "scope": __doc__,
            "frames": self.rows,
            "first_ns": self.first_ns,
            "last_ns": self.last_ns,
            "submission_ms": self.submission_ms,
            "dropped_frames": 0,
            "timing_note": "VFR preserves holds; Matroska timestamps have millisecond granularity.",
        }
        self.output.with_suffix(".json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
