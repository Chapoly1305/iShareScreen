"""Password login against a local server that does the real SRP math."""
from __future__ import annotations

import hashlib
import os
import socket
import struct
import threading

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from isharescreen.proxy.protocol import auth as A
from isharescreen.proxy.protocol import negotiation as N
from isharescreen.proxy.protocol.rfb import recv_exact

RSA_KEY = rsa.generate_private_key(65537, 2048)
PRIME = int.from_bytes(A._SRP_N, "big")


def _sha(*parts: bytes) -> bytes:
    return hashlib.sha512(b"".join(parts)).digest()


def _pad(value: int) -> bytes:
    return value.to_bytes(512, "big")


def _read(conn) -> bytes:
    return recv_exact(conn, struct.unpack(">I", recv_exact(conn, 4))[0])


def _send(conn, body: bytes) -> None:
    conn.sendall(struct.pack(">I", len(body)) + body)


class Mac:
    """Each behavior in `script` handles one connection."""

    def __init__(self, *script, password="right"):
        self.script, self.password, self.methods, self.keys = script, password, [], []
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        for behavior in self.script:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            with conn:
                try:
                    self._serve(conn, behavior)
                except (ConnectionError, OSError):
                    pass  # the client hung up, as it should on a bad server

    def _serve(self, conn, behavior):
        conn.sendall(b"RFB 003.889\n")
        recv_exact(conn, 12)
        conn.sendall(b"\x01\x21")
        recv_exact(conn, 15)
        der = RSA_KEY.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
        _send(conn, b"\x00\x01" + struct.pack(">I", len(der)) + der)
        hello = _read(conn)
        self.methods.append("srp" if len(hello) == 650 else "nonsrp")
        if behavior == "no-srp":
            _send(conn, bytes(8))
            return

        salt, b = os.urandom(32), int.from_bytes(os.urandom(64), "big")
        verifier = pow(5, A._derive_x(salt, 1000, self.password), PRIME)
        k = int.from_bytes(_sha(A._SRP_N, _pad(5)), "big")
        modulus, g = A._SRP_N, 5
        B = _pad((k * verifier + pow(5, b, PRIME)) % PRIME)
        if behavior == "own-modulus":
            modulus = _pad(PRIME - 2)
        elif behavior == "own-generator":
            g = 1
        elif behavior == "zero-B":
            B = bytes(512)
        elif behavior == "B-is-N":
            B = A._SRP_N
        options = b"mda=SHA-512"
        _send(conn, bytes(13) + modulus + struct.pack(">HB", 1, g) + b"\x20" + salt
              + struct.pack(">H", 512) + B + struct.pack(">QH", 1000, len(options)) + options)
        inner = _read(conn)[14:]
        client_a, m1 = inner[2:514], inner[515:579]
        u = int.from_bytes(_sha(client_a, B), "big")
        K = _sha(_pad(pow(int.from_bytes(client_a, "big") * pow(verifier, u, PRIME), b, PRIME)))
        self.keys.append(hashlib.sha256(K).digest()[:16])
        m2 = bytes(64) if behavior == "bad-proof" else _sha(client_a, m1, K)
        _send(conn, bytes(9) + b"\x40" + m2 + b"\x10" + os.urandom(16) + bytes(5))
        conn.sendall(struct.pack(">I", behavior == "reject"))


def _login(mac, mode="srp", password="right"):
    try:
        sock, key = N._phase_auth("127.0.0.1", mac.port, "alice", password, mode)
        sock.close()
        return key
    finally:
        mac.listener.close()


def test_verified_login_returns_the_shared_key():
    mac = Mac("ok")
    assert _login(mac) == mac.keys[0]


def test_one_rejection_is_retried_with_srp():
    mac = Mac("reject", "ok")
    assert _login(mac) == mac.keys[1]
    assert mac.methods == ["srp", "srp"]


@pytest.mark.parametrize("behavior, message", [
    ("reject", "rejected"),
    ("no-srp", "--auth nonsrp"),
    ("bad-proof", "could not verify the Mac"),
    ("own-modulus", "SRP group"),
    ("own-generator", "SRP group"),
    ("zero-B", "invalid SRP public value"),
    ("B-is-N", "invalid SRP public value"),
])
def test_failure_never_uses_the_older_login(behavior, message):
    mac = Mac(*[behavior] * 3)
    with pytest.raises(A.AuthError, match=message):
        _login(mac)
    assert mac.methods == ["srp", "srp"]


def test_server_that_does_not_know_the_password_is_refused():
    with pytest.raises(A.AuthError, match="could not verify the Mac"):
        _login(Mac("ok", "ok", password="a guess"))


def test_older_login_is_used_when_asked_for(monkeypatch):
    class Sock:
        def close(self): pass
    monkeypatch.setattr(N, "_open_socket_and_handshake", lambda *a, **kw: Sock())
    monkeypatch.setattr(N, "do_nonsrp_auth", lambda *a: b"k" * 16)
    monkeypatch.setattr(N, "do_srp_auth", lambda *a: pytest.fail("used SRP"))
    assert N._phase_auth("127.0.0.1", 5900, "alice", "pw", "nonsrp")[1] == b"k" * 16
