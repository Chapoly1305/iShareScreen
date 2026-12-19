"""The rtcp-muxed ctrl socket must route SRTCP to the SR parser, not to audio."""
from __future__ import annotations

import queue
import struct
import threading

from isharescreen.proxy.session import Session, _is_rtcp_packet


def _sr(ssrc: int, ntp_sec: int, ntp_frac: int) -> bytes:
    # V=2, RC=0, PT=200, length=6 (28 bytes)
    return struct.pack(">BBHIIIIII", 0x80, 200, 6, ssrc, ntp_sec, ntp_frac, 0, 0, 0)


def test_classifier_splits_rtcp_from_audio_rtp():
    for pt in range(200, 208):
        assert _is_rtcp_packet(bytes([0x80, pt]) + bytes(10))
    assert not _is_rtcp_packet(bytes([0x80, 101]) + bytes(10))          # AAC-ELD
    assert not _is_rtcp_packet(bytes([0x80, 0x80 | 101]) + bytes(10))   # marker set
    assert not _is_rtcp_packet(b"\x80")


def test_process_loop_parses_sender_reports():
    s = Session.__new__(Session)
    sr = _sr(0xABCD, 0x00011234, 0x56780000)
    s._stop_evt = threading.Event()
    s._ctrl_q = queue.Queue()
    s._server_sr = {}
    audio = []
    s._handle_audio_rtp = audio.append

    class _Dec:
        def unprotect(self, pkt):
            s._stop_evt.set()          # one packet is enough
            return pkt                 # pretend the SRTCP layer is a no-op

    s._srtcp_dec = _Dec()
    s._ctrl_q.put((sr, 1234.5))
    s._ctrl_process_loop()
    assert audio == []
    # Arrival is the drain-time receive stamp, not the processing time.
    assert s._server_sr[0xABCD] == (0x12345678, 1234.5)
