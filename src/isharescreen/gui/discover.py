"""Find computers on the local network that offer Screen Sharing."""
from __future__ import annotations

import logging
import socket
import time

log = logging.getLogger("iss.gui.discover")

_SERVICE = "_rfb._tcp.local."  # what macOS Screen Sharing advertises


def find_macs(seconds: float = 2.0) -> list[dict]:
    """Listen for `seconds` and return
    ``[{"name", "host", "addresses", "port"}]``.

    Best effort: returns an empty list when multicast DNS is unavailable.
    """
    try:
        from zeroconf import IPVersion, ServiceBrowser, Zeroconf

        found: set[str] = set()
        macs = []
        with Zeroconf(ip_version=IPVersion.V4Only) as zc:
            ServiceBrowser(zc, _SERVICE, handlers=[
                lambda name, **_: found.add(name)])
            time.sleep(seconds)
            for name in sorted(found, key=str.lower):
                info = zc.get_service_info(_SERVICE, name, timeout=1000)
                addresses = info.parsed_addresses(IPVersion.V4Only) if info else []
                if addresses:
                    macs.append({
                        "name": name.removesuffix("." + _SERVICE),
                        "host": _stable_host(info.server, addresses),
                        "addresses": addresses,  # one per network interface
                        "port": info.port,
                    })
        return macs
    except Exception as e:
        log.info("network discovery unavailable: %s", e)
        return []


def _stable_host(server: str, addresses: list[str]) -> str:
    """The Mac's .local name if this computer can look it up, because it
    outlives address changes. Otherwise its current IPv4 address."""
    name = server.rstrip(".")
    try:
        if socket.gethostbyname(name) in addresses:
            return name
    except OSError:
        pass
    return addresses[0]
