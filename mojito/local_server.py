"""The checks every server in this repository applies: they listen on 127.0.0.1 only and refuse requests whose Host is not a
loopback name (a defence against DNS rebinding) or whose Origin is another site. Standard library only."""
from __future__ import annotations

from urllib.parse import urlparse

LOOPBACK = ("127.0.0.1", "localhost", "[::1]")


def host_is_local(host_header):
    """True if a Host header names this machine: 127.0.0.1, localhost or [::1], with or without a port."""
    host = (host_header or "").strip().lower()
    name = host.rsplit(":", 1)[0] if not host.endswith("]") and ":" in host else host
    return name in LOOPBACK


def origin_is_local(origin_header):
    """True if there is no Origin (a non-browser client) or it is a loopback page."""
    if not origin_header:
        return True
    return host_is_local(urlparse(origin_header).netloc)
