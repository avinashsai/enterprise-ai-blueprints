#!/usr/bin/env python3
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""PTP Sync RCA, vDU half — example client of the station and its tool server.

Run it ON THE BASE STATION after `deploy.sh`: both listen on loopback only.

  1. the station's /health — what it runs, and which contract it speaks
  2. the tool server over MCP: initialize, tools/list (the read-only diagnostics
     and the devices this station's profile allows them to touch)
  3. one measurement, tools/call host_load — whether the CPUs let the PTP daemons
     run — exactly as the evidence agent asks for it

Usage:
    python3 example_client.py [--station URL] [--tools URL] [--tool NAME]

Standard library only, like the pipeline. No proxy is used: everything is loopback.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get(url):
    with OPENER.open(url, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


class Mcp:
    """The two JSON-RPC calls the station makes, nothing more."""

    def __init__(self, url):
        self.url = url
        self.next_id = 0

    def call(self, method, params, timeout=60):
        self.next_id += 1
        body = json.dumps({"jsonrpc": "2.0", "id": self.next_id, "method": method,
                           "params": params}).encode()
        req = urllib.request.Request(self.url, data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        with OPENER.open(req, timeout=timeout) as resp:
            answer = json.loads(resp.read().decode("utf-8", "replace"))
        if "error" in answer:
            sys.exit(f"{method} refused: {answer['error']}")
        return answer.get("result") or {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--station", default="http://127.0.0.1:8081")
    ap.add_argument("--tools", default="http://127.0.0.1:8083")
    ap.add_argument("--tool", default="host_load",
                    help="a tool without required arguments (default host_load)")
    args = ap.parse_args()

    print("=== 1. Station health ===")
    try:
        print(json.dumps(get(f"{args.station.rstrip('/')}/health"), indent=2))
    except (urllib.error.URLError, OSError) as exc:
        print(f"no station at {args.station}: {exc}")

    print("\n=== 2. Tool server: initialize + tools/list ===")
    mcp = Mcp(f"{args.tools.rstrip('/')}/mcp")
    info = mcp.call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                   "clientInfo": {"name": "example", "version": "1"}})
    print(f"server: {info.get('serverInfo')}")
    for tool in mcp.call("tools/list", {}).get("tools") or []:
        props = tool.get("inputSchema", {}).get("properties", {})
        devices = {k: v.get("enum") for k, v in props.items() if v.get("enum")}
        print(f"  {tool['name']:<26} {', '.join(f'{k}={v}' for k, v in devices.items())}")

    print(f"\n=== 3. One measurement: tools/call {args.tool} (read-only) ===")
    result = mcp.call("tools/call", {
        "name": args.tool, "arguments": {},
        # Who asked and why — recorded on the measurement, as the station records it.
        "_meta": {"np/incident": {"requested_by": "example_client",
                                  "reason": "show what one measurement looks like"}}})
    body = result.get("structuredContent") or {}
    item = body.get("item") or {}
    print(f"status:   {item.get('status')}  ({item.get('duration_s')} s)")
    print(f"summary:  {item.get('summary')}")
    print(f"asked by: {item.get('requested_by')} — {item.get('reason')}")
    detail = body.get("detail") or ""
    if detail:
        print(f"\nfull output ({len(detail)} chars), first lines:")
        print("\n".join(detail.splitlines()[:12]))


if __name__ == "__main__":
    main()
