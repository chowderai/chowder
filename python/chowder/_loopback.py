"""Stdlib-only loopback classification for transport security.

Keep the accepted hosts (``localhost``, ``127.0.0.0/8``, ``::1``) aligned with
``endpoint_is_loopback`` in ``src/flight/mod.rs``. The native transport runs without
Python calls; neither implementation may broaden the security boundary independently.
"""

from __future__ import annotations

import ipaddress


def is_loopback(host: str) -> bool:
    """True if ``host`` is loopback (``localhost`` / 127.0.0.0/8 / ``::1``). A
    non-loopback, external, or empty/unknown host returns ``False`` (the
    security-conservative default — an ambiguous host is treated as remote)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
