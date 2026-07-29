#!/usr/bin/env python3
"""Container health check without curl or third-party dependencies."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def main() -> None:
    url = os.getenv(
        "HEALTHCHECK_URL", "http://127.0.0.1:8080/health/ready"
    )
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            payload = json.load(response)
        if response.status != 200 or payload.get("ready") is not True:
            raise RuntimeError(f"unhealthy response: {payload!r}")
    except (OSError, ValueError, urllib.error.URLError, RuntimeError) as exc:
        print(f"health check failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
