"""On-video statistics overlay: sampling, drawing and GPU composition."""
import time

import numpy as np
import pytest

from isharescreen.frontend.desktop import stats_overlay
from isharescreen.frontend.desktop.stats_overlay import StatsOverlay


class NoGpu:
    def sample(self):
        return (42, 1.5, 24.0)

    def close(self):
        pass


SR = dict(active="edsr", displayed="edsr", state="ready", last_ms=60.0, age_ms=80.0, p50_ms=61.0,
          processed=10, submitted=30, provenance=dict(label="EDSR - Fine-tuned ×2"),
          timing_ms=dict(inference_ms=55.0))


def test_samples_rates_and_sr_numbers():
    overlay = StatsOverlay(2, gpu=NoGpu())
    try:
        overlay.sample(SR, "cuda")
        for _ in range(6):
            overlay.note_tile(0)
        overlay.note_tile(1)
        overlay.note_present()
        overlay._mark -= 1.0  # one second since the previous sample
        overlay.sample(dict(SR, processed=14), "cuda")
        s = overlay.latest
        assert s["tile_fps"][0] == pytest.approx(6, rel=0.05)
        assert s["tile_fps"][1] == pytest.approx(1, rel=0.05)
        assert s["sr_fps"] == pytest.approx(4, rel=0.05)
        assert s["sr_ms"] == 60.0 and s["gpu"] == (42, 1.5, 24.0)
        overlay.sample(dict(SR, active="off", displayed="off"), "cuda")
        assert overlay.latest["sr_ms"] is None and overlay.series["sr_ms"][-1] is None
    finally:
        overlay.close()


def test_draws_tile_boundaries_where_tiles_meet_off_thread():
    overlay = StatsOverlay(4, gpu=NoGpu())
    try:
        for _ in range(3):
            overlay.sample(SR, "cuda")
        overlay.request(640, 360, (0, 0, 1280, 720), 192)
        deadline = time.monotonic() + 5
        while (image := overlay.take()) is None:
            assert time.monotonic() < deadline
            time.sleep(0.005)
        assert image.shape == (360, 640, 4) and image.dtype == np.uint8
        # 720-row canvas in a 360-row window: boundaries at 192/384/576 → 96/192/288.
        for row in (96, 192, 288):
            band = image[row - 1 : row + 2, 440:520, :3]
            assert (band[..., 0] > 200).any() and (band[..., 2] < 60).any(), row
        assert image[340:350, 440:520, 3].max() == 0  # transparent away from marks
        assert image[20, 20, 3] > 200  # opaque statistics panel
    finally:
        overlay.close()


def test_renderer_composites_overlay_over_video():
    wgpu = pytest.importorskip("wgpu")
    from isharescreen.frontend.desktop.gpu import Renderer
    from isharescreen.proxy.media.tiles import TileFrame
    try:
        device = wgpu.gpu.request_adapter_sync(power_preference="high-performance").request_device_sync()
    except Exception as error:  # no GPU adapter on this machine
        pytest.skip(str(error))
    renderer = Renderer(device, "rgba8unorm", 64, 32)
    y, uv = np.full((32, 64), 90, np.uint8).tobytes(), np.full((32, 64), 128, np.uint8).tobytes()
    renderer.upload_tile(0, TileFrame(y, uv, uv, 64, 32, 64, 64, 64, 32), 32)
    target = device.create_texture(size=(64, 32, 1), format="rgba8unorm",
                                   usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)

    def read():
        renderer.draw(target.create_view(), 64, 32)
        return np.frombuffer(device.queue.read_texture(
            {"texture": target}, {"bytes_per_row": 64 * 4}, (64, 32, 1)), np.uint8).reshape(32, 64, 4).copy()

    base = read()
    overlay = np.zeros((32, 64, 4), np.uint8)
    overlay[:, :32] = (255, 0, 0, 255)  # opaque red on the left half only
    renderer.set_overlay_image(overlay)
    shown = read()
    assert (shown[:, :24, 0] > 240).all() and (shown[:, :24, 1] < 15).all()
    np.testing.assert_array_equal(shown[:, 40:], base[:, 40:])
    renderer.set_overlay_image(None)
    np.testing.assert_array_equal(read(), base)


def test_counts_real_content_changes_separately_from_decoded_frames():
    from isharescreen.proxy.media.tiles import TileFrame

    def frame(value, row=None):
        y = bytearray([value]) * (16 * 8)
        if row is not None:
            y[row * 16 : row * 16 + 16] = bytes([value + 10]) * 16
        return TileFrame(bytes(y), bytes([128]) * 128, bytes([128]) * 128, 16, 8, 16, 16, 16, 8)

    overlay = StatsOverlay(1, gpu=NoGpu())
    try:
        overlay.sample(None, "cuda")
        overlay.note_tile(0, frame(50))
        for _ in range(4):
            overlay.note_tile(0, frame(50))   # decoded again, identical pixels
        overlay.note_tile(0, frame(50, row=4))  # one row (sampled) brighter by 10
        overlay._mark -= 1.0
        overlay.sample(None, "cuda")
        rate, fraction, peak = overlay.latest["tile_change"][0]
        assert overlay.latest["tile_fps"][0] == pytest.approx(6, rel=0.05)
        assert rate == pytest.approx(1, rel=0.05) and peak == 10
        assert fraction == pytest.approx(0.5)  # rows 0 and 4 sampled; row 4 changed
    finally:
        overlay.close()


def test_panel_reports_input_sr_and_window_resolution(monkeypatch):
    overlay = StatsOverlay(4, gpu=NoGpu())
    texts = []
    try:
        overlay.sample(SR, "cuda")
        from PIL import ImageDraw
        original = ImageDraw.ImageDraw.text
        monkeypatch.setattr(ImageDraw.ImageDraw, "text",
                            lambda self, xy, text, *a, **k: (texts.append(text), original(self, xy, text, *a, **k)))
        overlay.render(1685, 947, (0, 0, 1280, 720), 192)
        assert "input 1280x720 -> window 1685x947 (x1.32, x1.32)" in texts
        assert "SR output 2560x1440 -> window (x0.66, x0.66)" in texts
    finally:
        overlay.close()
