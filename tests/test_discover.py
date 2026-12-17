"""The connect form's list of Macs on the local network."""
from __future__ import annotations

import sys
import types

import pytest

from isharescreen.gui import discover


def _fake_zeroconf(services):
    class Zeroconf:
        def __init__(self, **_kw): pass
        def __enter__(self): return self
        def __exit__(self, *_exc): pass
        def get_service_info(self, _type, name, timeout):
            if services[name] is None:
                return None  # announced, but went away before it was looked up
            server, addresses, port = services[name]
            return types.SimpleNamespace(
                server=server, port=port, parsed_addresses=lambda _v: addresses)

    def browse(_zc, _type, handlers):
        for name in services:
            handlers[0](zeroconf=_zc, service_type=_type, name=name, state_change=None)

    return types.SimpleNamespace(
        IPVersion=types.SimpleNamespace(V4Only=4), ServiceBrowser=browse, Zeroconf=Zeroconf)


def test_lists_macs_with_every_address(monkeypatch):
    monkeypatch.setitem(sys.modules, "zeroconf", _fake_zeroconf({
        "Studio._rfb._tcp.local.": ("studio.local.", ["192.0.2.5", "192.0.2.6"], 5900),
        "Air._rfb._tcp.local.": ("air.local.", ["192.0.2.7"], 5901),
        "Gone._rfb._tcp.local.": None,
    }))
    monkeypatch.setattr(discover.socket, "gethostbyname", {
        "studio.local": "192.0.2.6", "air.local": "198.51.100.1"}.__getitem__)

    assert discover.find_macs(0) == [
        # air.local resolves to some other computer, so use the address
        {"name": "Air", "host": "192.0.2.7", "addresses": ["192.0.2.7"], "port": 5901},
        {"name": "Studio", "host": "studio.local",
         "addresses": ["192.0.2.5", "192.0.2.6"], "port": 5900},
    ]


def test_uses_the_address_when_local_names_do_not_resolve(monkeypatch):
    def fail(_name):
        raise OSError("Name or service not known")
    monkeypatch.setattr(discover.socket, "gethostbyname", fail)
    assert discover._stable_host("air.local.", ["192.0.2.7"]) == "192.0.2.7"


@pytest.mark.parametrize("module", [None, types.SimpleNamespace()])
def test_no_discovery_is_an_empty_list(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "zeroconf", module)
    assert discover.find_macs(0) == []


def test_mac_names_are_not_served_as_a_web_page(monkeypatch):
    import http.server
    import threading
    import urllib.request
    from isharescreen.gui import connect, discover

    monkeypatch.setattr(discover, "find_macs", lambda: [{"name": "<script>1</script>"}])
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), connect._Handler)
    monkeypatch.setattr(connect, "_GUI_PORT", server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/macs") as reply:
            assert reply.headers["Content-Type"] == "application/json"
            assert reply.headers["X-Content-Type-Options"] == "nosniff"
    finally:
        server.shutdown()
        server.server_close()
