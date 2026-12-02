# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The one check every outgoing request passes: http or https, nothing else.

Every URL this pipeline opens comes from its own configuration (the receiver, the
station, a model endpoint), never from a document it received. urllib would still
open ``file:`` or a custom scheme if a setting named one, so each call site asks here
first, and a URL that is not http(s) fails like a peer that does not answer.
"""
from __future__ import annotations

import urllib.error
import urllib.parse

SCHEMES = ("http", "https")


def require_http(url: str) -> str:
    """``url`` itself, or URLError when its scheme is not http(s)."""
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme not in SCHEMES:
        raise urllib.error.URLError(f"not an http(s) URL: {url!r}")
    return url
