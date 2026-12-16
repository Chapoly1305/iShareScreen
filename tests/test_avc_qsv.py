"""Intel Quick Sync H.264 on Linux, and its first-picture software fallback."""
from __future__ import annotations

import types

import pytest

from isharescreen.proxy.media import avc
from isharescreen.proxy.media.avc import AvcDecoder

KEY = b"\x21\x88\x80"    # non-IDR slice: first_mb_in_slice 0, slice_type 7 (I)
DELTA = b"\x21\x9a\x00"  # non-IDR slice: first_mb_in_slice 0, slice_type 5 (P)
PARAMS = b"\x00\x00\x00\x01\x67sps\x00\x00\x00\x01\x68pps"
START = b"\x00\x00\x00\x01"
SEI = avc._SHOW_NOW_SEI


class FakeContext:
    def __init__(self, result):
        self.result = result
        self.packets: list[bytes] = []

    def decode(self, pkt):
        self.packets.append(bytes(pkt))
        if isinstance(self.result, Exception):
            raise self.result
        return [types.SimpleNamespace(pts=pkt.pts, format=types.SimpleNamespace(name="nv12"))
                for _ in range(self.result)]

    def close(self):
        pass


def _decoder(monkeypatch, qsv, software):
    decoder = AvcDecoder(1)
    decoder._sps, decoder._pps = b"\x67sps", b"\x68pps"
    monkeypatch.setattr(avc, "_h264_hwaccels", lambda: ("qsv",))

    def make_qsv():
        decoder._qsv_params, decoder._qsv_sei = PARAMS, SEI
        return qsv

    monkeypatch.setattr(decoder, "_make_qsv_context", make_qsv)
    monkeypatch.setattr(decoder, "_make_sw_context", lambda _extra: software)
    published: list[int] = []
    monkeypatch.setattr(
        decoder, "_prepare_frame_locked", lambda _frame, ti: published.append(ti) or True)
    return decoder, published


def test_parameter_sets_go_in_band_with_the_first_picture_only(monkeypatch):
    qsv = FakeContext(1)
    decoder, published = _decoder(monkeypatch, qsv, None)

    decoder.feed_nalu(KEY, 0)
    decoder.feed_nalu(DELTA, 0)

    assert qsv.packets == [PARAMS + SEI + START + KEY, SEI + START + DELTA]
    assert published == [0, 0]
    assert decoder.hw_accel == "qsv"


@pytest.mark.parametrize("result", [OSError("Error creating a MFX session"), 0])
def test_unusable_quick_sync_redoes_the_first_picture_in_software(monkeypatch, result):
    qsv, software = FakeContext(result), FakeContext(1)
    decoder, published = _decoder(monkeypatch, qsv, software)

    decoder.feed_nalu(KEY, 0)
    decoder.feed_nalu(DELTA, 0)

    assert len(qsv.packets) == 1
    assert software.packets == [START + KEY, START + DELTA]
    assert published == [0, 0]
    assert decoder.hw_accel is None
    assert decoder._hw_failed is True


def test_linux_tries_quick_sync_after_vaapi_and_cuda():
    assert avc._H264_HWACCELS["linux"] == ("vaapi", "cuda", "qsv")


# Apple SPS captured live (also in test_avc_vt_ref_limit): 3072x1920, 2608x1480.
@pytest.mark.parametrize("sps", [
    "27640034ac13142403000f1a6e181a0204", "27640033ac131434028c0bbf966e181a0204"])
def test_apple_sps_gains_hrd_parameters_for_the_timing_sei(sps):
    sps = avc._patch_avc_sps_dpb(bytes.fromhex(sps))
    out = avc._declare_pic_timing(sps)

    before, after = (f"{int.from_bytes(b, 'big'):b}".rstrip("0") for b in (sps, out))
    assert before.endswith("00001")  # no HRDs, pic_struct or restriction, then stop bit
    assert after == before[:-5] + "1" "100000000110" "10111000000000011000" "00001"
    assert b"\0\0" not in out  # nothing that needs emulation prevention


def test_unexpected_sps_is_refused():
    for sps in (b"\x67sps", bytes.fromhex("6742c01e95a0280f64"), b"\x67"):
        assert avc._declare_pic_timing(sps) is None
