"""The inbound control stream keeps split frames, detects desyncs, and stays alive."""
from __future__ import annotations

import socket
import struct
import threading
import types
import zlib

import pytest

from isharescreen.proxy.protocol.clipboard import ClipboardReassembler, MSG_CLIPBOARD_SEND
from isharescreen.proxy.protocol.enc1103 import StreamCipher, StreamDesync
from isharescreen.proxy.protocol.negotiation import _read_video_answer
from isharescreen.proxy.session import Session


def _pair():
    return StreamCipher(bytes(36), ecb_key=bytes(16)), StreamCipher(bytes(36), ecb_key=bytes(16))


def test_feed_keeps_a_frame_split_across_reads():
    enc, dec = _pair()
    first = enc.encrypt_message(b"\x00first")
    first_frame_len = len(first)
    wire = first + enc.encrypt_message(b"\x00second")
    cut = len(wire) - 7
    assert dec.feed(wire[:cut]) == [b"\x00first"]
    assert dec.rx_pending == cut - first_frame_len
    assert dec.feed(wire[cut:]) == [b"\x00second"]
    assert dec.rx_pending == 0


@pytest.mark.parametrize("bad_len", [0, 17, 16])
def test_feed_raises_on_invalid_frame_length_after_good_messages(bad_len):
    enc, dec = _pair()
    wire = enc.encrypt_message(b"\x00ok") + struct.pack(">H", bad_len) + bytes(64)
    with pytest.raises(StreamDesync) as info:
        dec.feed(wire)
    assert info.value.messages == [b"\x00ok"]
    assert dec.rx_pending == 0


def test_feed_raises_after_repeated_mac_failures():
    enc, _ = _pair()
    dec = StreamCipher(bytes(range(36)), ecb_key=bytes(16))  # wrong keys
    wire = b"".join(enc.encrypt_message(b"\x00msg") for _ in range(8))
    with pytest.raises(StreamDesync):
        dec.feed(wire)


def test_short_ciphertext_is_never_returned_without_a_mac():
    _, dec = _pair()
    assert dec.decrypt_message(bytes(16)) is None


class _ChunkSock:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def settimeout(self, _t):
        pass

    def recv(self, _n):
        if not self.chunks:
            raise socket.timeout()
        return self.chunks.pop(0)


def test_video_answer_read_does_not_stop_on_a_small_heartbeat(monkeypatch):
    from isharescreen.proxy.protocol import negotiation
    enc, dec = _pair()
    heartbeat = enc.encrypt_message(b"\x14\x00\x00\x04\x00\x01\x00\x0c")
    answer = enc.encrypt_message(b"\x00answer-with-canvas")
    monkeypatch.setattr(negotiation, "extract_canvas_dims",
                        lambda m: (1920, 1080, 4) if b"canvas" in m else (0, 0, 0))
    assert _read_video_answer(_ChunkSock([heartbeat, answer]), dec, []) == (1920, 1080, 4)


def test_video_answer_read_keeps_split_tail_for_the_session():
    enc, dec = _pair()
    first = enc.encrypt_message(b"\x00answer")
    second = enc.encrypt_message(b"\x00cursor")
    leftover: list[bytes] = []
    # The second message is split across two recv() calls.
    _read_video_answer(_ChunkSock([first + second[:10], second[10:]]), dec, leftover)
    assert leftover == [b"\x00answer", b"\x00cursor"]
    # A tail that never completed stays in the cipher for the receive loop.
    third = enc.encrypt_message(b"\x00later")
    _read_video_answer(_ChunkSock([third[:5]]), dec, [])
    assert dec.feed(third[5:]) == [b"\x00later"]


def _rx_session(chunks, cipher):
    s = Session.__new__(Session)
    s._negotiation = types.SimpleNamespace(
        sock=_ChunkSock(chunks), cipher=cipher, leftover_msgs=[])
    s._stop_evt = threading.Event()
    s._fresh_evt = threading.Event()
    s._connected = True
    s._clipboard_reassembler = ClipboardReassembler()
    return s


def test_rx_loop_survives_a_failing_handler_and_dies_on_desync():
    enc, dec = _pair()
    wire = enc.encrypt_message(b"\x01boom") + enc.encrypt_message(b"\x02ok")
    bad = struct.pack(">H", 17) + bytes(32)
    s = _rx_session([wire, bad], dec)
    handled = []

    def handle(msg):
        handled.append(msg)
        if msg[0] == 1:
            raise ValueError("malformed")

    s._handle_tcp_msg = handle
    s._tcp_rx_loop()
    assert handled == [b"\x01boom", b"\x02ok"]
    assert s._connected is False and s._fresh_evt.is_set()


def test_rx_loop_clean_stop_keeps_connected_state():
    _, dec = _pair()
    s = _rx_session([], dec)
    s._handle_tcp_msg = lambda _m: None
    s._stop_evt.set()
    s._tcp_rx_loop()
    assert s._connected is True


def _clip_header(compressed: int) -> bytes:
    return (bytes([MSG_CLIPBOARD_SEND, 0, 0, 0]) + struct.pack(">I", 0)
            + struct.pack(">I", 10) + struct.pack(">I", compressed))


def test_oversized_clipboard_is_consumed_without_buffering():
    r = ClipboardReassembler(max_compressed=1000)
    assert r.feed(_clip_header(5000)) is None
    assert r.in_progress                     # its continuation frames are swallowed
    assert r.feed(bytes(3000)) is None and r.in_progress
    assert r.feed(bytes(2000)) is None       # complete, but discarded
    assert not r.in_progress and len(r._buf) == 0


def test_received_bytes_keep_a_slow_paste_alive():
    now = [0.0]
    r = ClipboardReassembler(timeout_s=2.0, clock=lambda: now[0])
    payload = zlib.compress(b"z" * 10)
    r.feed(_clip_header(len(payload)) + payload[:3])
    now[0] = 1.9
    r.touch()                                # part of a large record arrived
    now[0] = 3.5
    assert r.in_progress


def test_clipboard_reassembly_is_abandoned_after_silence():
    now = [0.0]
    r = ClipboardReassembler(timeout_s=2.0, clock=lambda: now[0])
    payload = zlib.compress(b"x" * 10)
    r.feed(_clip_header(len(payload)) + payload[:3])
    assert r.in_progress
    now[0] = 1.0
    assert r.in_progress
    now[0] = 3.5
    assert not r.in_progress   # stale: later messages dispatch normally


def test_clipboard_reassembly_completes_across_frames():
    r = ClipboardReassembler()
    payload = zlib.compress(b"y" * 10)
    hdr = _clip_header(len(payload))
    assert r.feed(hdr + payload[:2]) is None
    assert r.feed(payload[2:]) == hdr + payload
    assert r.last_frame_count == 2
