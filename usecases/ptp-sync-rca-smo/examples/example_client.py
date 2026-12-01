#!/usr/bin/env python3
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""PTP Sync RCA, SMO half — example client of the receiver.

Sends a recorded incident to the receiver the way a station does (POST /ingest),
waits for the RCA report and prints it. The incident in sample_incident/ was
recorded on the reference station: ptp4l restarted on PTP domain 37 while the
grandmaster and phc2sys stay on 24, so ptp4l never locks and phc2sys has nothing
to follow. Each run sends it under a fresh incident id, so it is analysed again.

Usage:
    python3 example_client.py [RECEIVER_URL] [--wait SECONDS]

RECEIVER_URL defaults to http://127.0.0.1:8090 — after
`./deploy-usecase.sh ptp-sync-rca-smo --mode kubernetes`, forward it first:
    kubectl -n ptp-sync-rca-smo port-forward svc/ptp-sync-rca-smo-receiver 8090:8090

Standard library only, like the pipeline. No proxy is used: the receiver is on
loopback or in the cluster.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "sample_incident")
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(method, url, body=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


def load(name, incident_id):
    with open(os.path.join(SAMPLE, name)) as fh:
        doc = json.load(fh)
    doc["incident_id"] = incident_id
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base_url", nargs="?", default="http://127.0.0.1:8090")
    ap.add_argument("--wait", type=float, default=900.0,
                    help="seconds to wait for the report (a CPU-served model "
                         "takes minutes; default 900)")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    print("=== 1. Health ===")
    status, text = call("GET", f"{base}/health")
    print(status, text)
    if status != 200:
        sys.exit("the receiver does not answer — is it deployed and forwarded?")

    incident_id = f"inc-example-{uuid.uuid4().hex[:8]}"
    observation = load("observation.json", incident_id)
    bundle = load("bundle.json", incident_id)
    schema = observation.get("schema_version", "")

    print(f"\n=== 2. Ship the record and its evidence (incident {incident_id}) ===")
    print(f"    headline: {observation['headline']}")
    for kind, doc in (("observation", observation), ("bundle", bundle)):
        status, text = call("POST", f"{base}/ingest",
                            {"kind": kind, "schema_version": schema, "doc": doc})
        print(f"    {kind}: {status} {text.strip()}")
        if status != 200:
            sys.exit(f"the receiver refused the {kind}")

    print(f"\n=== 3. Wait for the report (up to {args.wait:.0f} s) ===")
    deadline = time.monotonic() + args.wait
    reports = []
    while time.monotonic() < deadline:
        status, text = call("GET", f"{base}/incident/{incident_id}")
        if status == 200:
            reports = json.loads(text).get("reports") or []
            if reports:
                break
        time.sleep(10)
        print("    ...")
    if not reports:
        sys.exit("no report yet — kubectl -n ptp-sync-rca-smo logs deploy/ptp-sync-rca-smo-receiver says why "
                 "(a slow model, or no model configured)")

    report = reports[-1]
    print(f"\n=== 4. Report (by {report.get('analyst')}) ===")
    print(f"severity: detector {report.get('detector_severity')}, "
          f"analyst {report.get('analyst_severity')}")
    print(f"summary:  {report.get('summary')}")
    for cause in report.get("causes") or []:
        print(f"cause ({cause.get('confidence')}): {cause.get('statement')}")
    for check in report.get("checks_next") or []:
        print(f"check next: {check if isinstance(check, str) else json.dumps(check)}")
    print("\nThe expected cause: ptp4l runs on domain 37, the grandmaster on 24.")


if __name__ == "__main__":
    main()
