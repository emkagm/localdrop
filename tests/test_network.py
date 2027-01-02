"""Network classification and QR endpoint regression tests."""

from __future__ import annotations

from localdrop import network


def test_lan_ip_classification_includes_shared_address_space():
    # RFC 6598 shared/CGNAT addresses behave like LAN addresses for pairing.
    assert network.is_lan_ip("100.64.0.1") is True
    assert network.is_lan_ip("100.82.253.40") is True
    assert network.is_lan_ip("100.127.255.254") is True
    assert network.is_lan_ip("192.168.1.20") is True
    assert network.is_lan_ip("10.0.0.5") is True
    assert network.is_lan_ip("169.254.1.2") is True
    assert network.is_lan_ip("127.0.0.1") is True
    assert network.is_lan_ip("8.8.8.8") is False
    assert network.is_lan_ip("not-an-ip") is False


def test_shared_address_is_recommended_for_qr(monkeypatch):
    monkeypatch.setattr(network, "psutil", None)
    monkeypatch.setattr(network.socket, "gethostname", lambda: "test")
    monkeypatch.setattr(
        network.socket,
        "getaddrinfo",
        lambda *a, **k: [(None, None, None, None, ("100.82.253.40", 0))],
    )
    interfaces = network.list_interfaces()
    assert interfaces[0]["ip"] == "100.82.253.40"
    assert interfaces[0]["is_private"] is True
    assert interfaces[0]["recommended"] is True
    assert network.primary_ip(interfaces) == "100.82.253.40"


def test_qr_svg_endpoint_accepts_shared_address(env):
    env.store.interfaces = [{
        "ip": "100.82.253.40",
        "name": "Wi-Fi",
        "interface": "Wi-Fi",
        "kind": "Wi-Fi",
        "is_private": True,
        "is_link_local": False,
        "is_virtual": False,
        "recommended": True,
    }]
    env.store.primary_ip = "100.82.253.40"

    r = env.host.get("/api/host/qr.svg", headers=env.headers)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("image/svg+xml")
    assert r.content.lstrip().startswith(b"<svg")
