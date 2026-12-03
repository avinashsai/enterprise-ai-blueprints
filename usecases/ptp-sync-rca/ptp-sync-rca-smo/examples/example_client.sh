#!/usr/bin/env bash
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# example_client.sh — curl examples for the SMO half of PTP Sync RCA.
#
# Usage:
#   ./example_client.sh [RECEIVER_URL]
#
# Default: RECEIVER_URL=http://127.0.0.1:8090 — forward it first:
#   kubectl -n ptp-sync-rca-smo port-forward svc/ptp-sync-rca-smo-receiver 8090:8090
# =============================================================================
set -uo pipefail

RECEIVER="${1:-http://127.0.0.1:8090}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CURL=(curl -sS -m 30 --noproxy '*')

pretty() { python3 -m json.tool 2>/dev/null || cat; }

echo "=== 1. Receiver health ==="
"${CURL[@]}" "${RECEIVER}/health" | pretty || echo "(no receiver at ${RECEIVER})"
echo

echo "=== 2. Incidents the receiver holds ==="
"${CURL[@]}" "${RECEIVER}/incidents" | pretty | head -40
echo

echo "=== 3. Ship the sample observation (what a station POSTs to /ingest) ==="
ID="inc-example-$(date +%s)"
python3 - "${SCRIPT_DIR}/sample_incident/observation.json" "$ID" > /tmp/ptp_rca_obs.json <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
doc["incident_id"] = sys.argv[2]
print(json.dumps({"kind": "observation", "schema_version": doc["schema_version"], "doc": doc}))
PY
"${CURL[@]}" -X POST -H 'Content-Type: application/json' \
  --data @/tmp/ptp_rca_obs.json "${RECEIVER}/ingest"
echo
echo "   The report appears under ${RECEIVER}/incident/${ID} once the model has"
echo "   answered (minutes on CPU); example_client.py also ships the evidence and waits."
echo
