"""A second iss session on this machine must not share the media ports."""
from __future__ import annotations

import socket
import sys

import pytest

from isharescreen.proxy.session import Session


def test_second_bind_on_same_media_port_fails_clearly():
    first = Session._bind_udp("127.0.0.1", 0)
    port = first.getsockname()[1]
    try:
        with pytest.raises(RuntimeError, match="already in use"):
            Session._bind_udp("127.0.0.1", port)
    finally:
        first.close()


def test_port_rebinds_after_previous_session_closes():
    first = Session._bind_udp("127.0.0.1", 0)
    port = first.getsockname()[1]
    first.close()

    second = Session._bind_udp("127.0.0.1", port)
    second.close()


@pytest.mark.skipif(sys.platform != "linux", reason="--share-ports is Linux-only")
def test_shared_ports_keep_each_macs_packets_apart():
    macs = ["127.0.0.2", "127.0.0.3"]
    first = Session._bind_udp("", 0, macs[0])
    port = first.getsockname()[1]
    second = Session._bind_udp("", port, macs[1])
    senders = []
    try:
        for mac in macs:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind((mac, 0))  # a source port other than the media port
            senders.append(s)
        for i in range(20):
            for mac, s in zip(macs, senders):
                s.sendto(f"{mac} {i}".encode(), ("127.0.0.1", port))
        for mac, sock in zip(macs, (first, second)):
            sock.settimeout(1)
            got = [sock.recvfrom(100)[0].decode() for _ in range(20)]
            assert got == [f"{mac} {i}" for i in range(20)]
            sock.settimeout(0.05)
            with pytest.raises(socket.timeout):
                sock.recvfrom(100)
        with pytest.raises(RuntimeError, match="already in use"):
            Session._bind_udp("", port)
    finally:
        for s in (first, second, *senders):
            s.close()


@pytest.mark.skipif(sys.platform != "linux", reason="--share-ports is Linux-only")
def test_shared_port_survives_punches_to_a_closed_port():
    sock = Session._bind_udp("", 0, "127.0.0.2")
    port = sock.getsockname()[1]
    mac = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        mac.bind(("127.0.0.2", 0))
        closed = mac.getsockname()[1]
        mac.close()
        sock.settimeout(1)
        sock.sendto(b"\0", ("127.0.0.2", closed))  # answered with ICMP unreachable
        sock.sendto(b"\0", ("127.0.0.2", closed))
        mac = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        mac.bind(("127.0.0.2", closed))
        mac.sendto(b"video", ("127.0.0.1", port))
        assert sock.recvfrom(100)[0] == b"video"
    finally:
        sock.close()
        mac.close()
