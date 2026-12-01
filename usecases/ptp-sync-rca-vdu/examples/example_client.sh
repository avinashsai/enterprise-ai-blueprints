#!/usr/bin/env bash
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# example_client.sh — curl examples for the vDU half of PTP Sync RCA.
#
# Run it ON THE BASE STATION: the station and the tool server listen on
# loopback only.
#
# Usage:
#   ./example_client.sh [STATION_URL] [TOOLS_URL]
#
# Defaults: STATION_URL=http://127.0.0.1:8081, TOOLS_URL=http://127.0.0.1:8083
# =============================================================================
set -uo pipefail

STATION="${1:-http://127.0.0.1:8081}"
TOOLS="${2:-http://127.0.0.1:8083}"
CURL=(curl -sS -m 60 --noproxy '*')

pretty() { python3 -m json.tool 2>/dev/null || cat; }
mcp() {   # mcp <method> <params-json>
  "${CURL[@]}" -X POST -H 'Content-Type: application/json' "${TOOLS}/mcp" \
    --data "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"$1\",\"params\":$2}"
}

echo "=== 1. Station health ==="
"${CURL[@]}" "${STATION}/health" | pretty || echo "(no station at ${STATION})"
echo

echo "=== 2. Tool server health ==="
"${CURL[@]}" "${TOOLS}/health" | pretty || echo "(no tool server at ${TOOLS})"
echo

echo "=== 3. The tools, as the evidence agent sees them (MCP tools/list) ==="
mcp tools/list '{}' | python3 -c '
import json, sys
for t in json.load(sys.stdin)["result"]["tools"]:
    print(" ", t["name"], "-", t["description"][:90])'
echo

echo "=== 4. One read-only measurement (MCP tools/call host_load) ==="
mcp tools/call '{"name":"host_load","arguments":{},"_meta":{"np/incident":{"requested_by":"example_client.sh"}}}' \
  | python3 -c '
import json, sys
item = json.load(sys.stdin)["result"]["structuredContent"]["item"]
print("  status: ", item.get("status"))
print("  summary:", item.get("summary"))'
