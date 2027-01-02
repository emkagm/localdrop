"""Local network interface detection (Windows friendly, pure psutil + stdlib)."""

from __future__ import annotations

import ipaddress
import socket

try:
    import psutil
except Exception:  # pragma: no cover - psutil is bundled, fallback is defensive
    psutil = None

_VIRTUAL_HINTS = (
    "virtual", "vethernet", "wsl", "hyper-v", "vmware", "virtualbox", "vbox",
    "docker", "loopback", "bluetooth", "tailscale", "zerotier", "tap", "tun",
    "teredo", "isatap", "npcap", "openvpn", "wireguard", "hamachi", "npf",
    "kernel debug", "pseudo", "wan miniport", "sstp", "l2tp", "pptp",
)


def _is_virtual(name: str) -> bool:
    lowered = name.lower()
    return any(hint in lowered for hint in _VIRTUAL_HINTS)


def _kind_for(name: str) -> str:
    lowered = name.lower()
    if any(k in lowered for k in ("wi-fi", "wifi", "wlan", "wireless", "wlp")):
        return "Wi-Fi"
    if any(k in lowered for k in ("ethernet", "eth", "lan", "ndis", "usb")):
        return "Ethernet"
    if "local area connection" in lowered:
        return "Ethernet"
    return "Network"


# RFC 6598 shared address space (100.64.0.0/10) is used by carrier-grade NAT,
# Tailscale and some routers. ipaddress reports is_private=False for it even
# though it is not globally routable and behaves like a LAN address, so treat
# it as local to keep QR pairing and local-only checks working on those nets.
_SHARED_ADDRESS_SPACE = ipaddress.ip_network("100.64.0.0/10")


def _is_local_addr(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or (addr.version == 4 and addr in _SHARED_ADDRESS_SPACE)
    )


def is_lan_ip(ip: str) -> bool:
    """Return True if *ip* is reachable on a local/home/VPN network."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return _is_local_addr(addr)


def _classify(ip: str) -> tuple[bool, bool, bool]:
    try:
        addr = ipaddress.ip_address(ip)
        return _is_local_addr(addr), bool(addr.is_loopback), bool(addr.is_link_local)
    except ValueError:
        return False, False, False


def list_interfaces() -> list[dict]:
    """Return active non-loopback IPv4 interface addresses with recommendations.

    The first entry marked ``recommended`` is the best address for the QR code.
    """
    results: list[dict] = []
    if psutil is not None:
        try:
            addrs = psutil.net_if_addrs()
            stats = psutil.net_if_stats()
        except Exception:
            addrs, stats = {}, {}
        for name, entries in addrs.items():
            stat = stats.get(name)
            if stat is not None and not stat.isup:
                continue
            seen_ips: set[str] = set()
            for entry in entries:
                if entry.family != socket.AF_INET or not entry.address:
                    continue
                ip = entry.address
                if ip in seen_ips:
                    continue
                seen_ips.add(ip)
                private, loopback, link_local = _classify(ip)
                if loopback:
                    continue  # loopback is always available, not a LAN address
                virtual = _is_virtual(name)
                recommended = private and not link_local and not virtual
                results.append({
                    "ip": ip,
                    "name": name,
                    "interface": name,
                    "kind": _kind_for(name),
                    "is_private": private,
                    "is_link_local": link_local,
                    "is_virtual": virtual,
                    "recommended": recommended,
                })
    if not results:
        # Minimal fallback: resolve hostname (may miss some adapters).
        try:
            host = socket.gethostname()
            for info in socket.getaddrinfo(host, None, socket.AF_INET):
                ip = info[4][0]
                private, loopback, link_local = _classify(ip)
                if loopback:
                    continue
                results.append({
                    "ip": ip,
                    "name": host,
                    "interface": host,
                    "kind": "Network",
                    "is_private": private,
                    "is_link_local": link_local,
                    "is_virtual": False,
                    "recommended": private and not link_local,
                })
        except Exception:
            pass

    def sort_key(item: dict):
        return (
            0 if item["recommended"] else 1,
            0 if not item["is_virtual"] else 1,
            0 if item["is_private"] else 1,
            0 if item["kind"] in ("Wi-Fi", "Ethernet") else 1,
            item["name"].lower(),
            item["ip"],
        )

    # De-duplicate identical (interface, ip) pairs, keep first.
    unique: dict[tuple[str, str], dict] = {}
    for item in results:
        unique.setdefault((item["name"], item["ip"]), item)
    ordered = sorted(unique.values(), key=sort_key)
    # Exactly one address is recommended: the best private, physical, active adapter.
    for item in ordered:
        item["recommended"] = False
    if ordered:
        chosen = next(
            (i for i in ordered if i["is_private"] and not i["is_link_local"] and not i["is_virtual"]),
            ordered[0],
        )
        chosen["recommended"] = True
    return ordered


def signature(interfaces: list[dict]) -> tuple:
    return tuple(sorted((i["name"], i["ip"]) for i in interfaces))


def primary_ip(interfaces: list[dict]) -> str | None:
    for item in interfaces:
        if item.get("recommended"):
            return item["ip"]
    for item in interfaces:
        if item.get("is_private") and not item.get("is_link_local"):
            return item["ip"]
    return interfaces[0]["ip"] if interfaces else None
