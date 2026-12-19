"""Oversized control records must not kill the input writer or desync enc1103."""
from __future__ import annotations

import base64
import os
import threading
import time

import pytest

from isharescreen.proxy.input import AsyncInputController
from isharescreen.proxy.protocol.enc1103 import (
    MAX_RECORD_PLAINTEXT,
    RecordTooLarge,
    StreamCipher,
)


def _pair():
    return StreamCipher(bytes(36), ecb_key=bytes(16)), StreamCipher(bytes(36), ecb_key=bytes(16))


class _Sock:
    def __init__(self) -> None:
        self.data = bytearray()
        self.lock = threading.Lock()

    def sendall(self, data):
        with self.lock:
            self.data += data

    def shutdown(self, how):
        pass


def _wait_for(pred, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def test_largest_record_fits_one_frame():
    enc, dec = _pair()
    record = b"\x1f" + bytes(MAX_RECORD_PLAINTEXT - 1)
    wire = enc.encrypt_message(record)
    assert len(wire) - 2 <= 0xFFFF
    msgs, consumed = dec.decrypt_stream(wire)
    assert msgs == [record] and consumed == len(wire)


def test_oversized_record_raises_without_touching_cipher_state():
    enc, dec = _pair()
    with pytest.raises(RecordTooLarge):
        enc.encrypt_message(bytes(MAX_RECORD_PLAINTEXT + 1))
    # A failed batch must not advance the CBC chain for the records before it.
    with pytest.raises(RecordTooLarge):
        enc.encrypt_and_send_many(_Sock(), [b"\x04ok", bytes(MAX_RECORD_PLAINTEXT + 1)])
    wire = enc.encrypt_message(b"\x04after")
    msgs, _ = dec.decrypt_stream(wire)
    assert msgs == [b"\x04after"]


def test_huge_clipboard_is_skipped_and_input_keeps_flowing():
    enc, dec = _pair()
    sock = _Sock()
    ctl = AsyncInputController(sock, enc, server_width=100, server_height=100)
    try:
        # Random bytes do not compress, so this exceeds one frame.
        ctl.cut_text(base64.b64encode(os.urandom(90_000)).decode())
        ctl.key_event(True, 0x61)
        assert _wait_for(lambda: len(sock.data) > 0)
        assert ctl._writer.is_alive()
        msgs, _ = dec.decrypt_stream(bytes(sock.data))
        assert len(msgs) == 1 and msgs[0][0] == 0x04  # only the KeyEvent
    finally:
        ctl.close()


def test_writer_survives_oversized_raw_record():
    enc, dec = _pair()
    sock = _Sock()
    ctl = AsyncInputController(sock, enc, server_width=100, server_height=100)
    try:
        ctl.send_record(b"\x1f" + bytes(MAX_RECORD_PLAINTEXT + 10))
        ctl.key_event(True, 0x61)
        assert _wait_for(lambda: len(sock.data) > 0)
        assert ctl._writer.is_alive()
        msgs, _ = dec.decrypt_stream(bytes(sock.data))
        assert [m[0] for m in msgs] == [0x04]
    finally:
        ctl.close()
