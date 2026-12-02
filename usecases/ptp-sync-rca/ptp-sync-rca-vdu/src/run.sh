#!/bin/sh
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# run.sh <role> — one process of PTP Sync RCA, configured from the environment.
#
# docker-compose.yml starts every container through this file, so that every
# setting is an environment variable (config/ptp-sync-rca-vdu.env) and an
# optional flag is simply left out when its variable is empty.
# `python3 -m pipeline <command> --help` documents each flag.
#
#   init      (root, one-shot) create $NP_WORK for uid 10001, rotate the merged feed
#   feed      tail -F of the daemons' logs into one merged feed (what --log reads)
#   dpll      (root) the station's DPLL lock and input changes, as a log the feed tails
#   tools     the read-only evidence tools, spoken to over MCP
#   station   detect -> evidence agent -> ship to the SMO's receiver
#   sim       a SIMULATED station (NP_SIMULATE=true): its daemons' logs in
#             $NP_WORK/sim, and the answers to the tool server's commands
# =============================================================================
set -eu

ROLE=${1:-}
[ $# -gt 0 ] && shift

WORK=${NP_WORK:-/var/lib/ptp-sync-rca}
MERGED=${NP_MERGED:-$WORK/np_merged.log}
DPLL_LOG=${NP_DPLL_LOG:-$WORK/dpll.log}
PROFILE=${NP_PROFILE:-/etc/ptp-sync-rca/profile.json}
VERBOSE=${NP_VERBOSE--v}
UID_GID=${NP_UID:-10001}:${NP_UID:-10001}

py() { exec python3 -u -m pipeline "$@"; }

case $ROLE in
  init)
    install -d -o "${NP_UID:-10001}" -g "${NP_UID:-10001}" "$WORK" "$WORK/tools-state"
    # A new feed per deployment: the station reads the merged feed --from-start,
    # and an old one would replay a previous run's incidents.
    if [ -s "$MERGED" ]; then mv -f "$MERGED" "$MERGED.prev"; echo "[init] rotated $MERGED -> .prev"; fi
    : > "$MERGED"
    chown "$UID_GID" "$MERGED"
    : > "$DPLL_LOG"
    echo "[init] $WORK ready for uid ${NP_UID:-10001}"
    ;;
  feed)
    : "${NP_PTP4L_LOG:?NP_PTP4L_LOG is not set}" "${NP_PHC2SYS_LOG:?NP_PHC2SYS_LOG is not set}"
    # -n0 for the daemons (their history is --seed-config's), all of the DPLL log:
    # its first lines are the DPLLs' state when np-dpll started.
    tail -q -n+1 -F "$DPLL_LOG" >> "$MERGED" &
    # A simulated station's start and stop lines, in the same tail as the daemons' so
    # they land in the feed in order with them (NP_SIMULATE=true only).
    # shellcheck disable=SC2086 # NP_SIM_CONTROL_LOG is a path or nothing
    exec tail -q -n0 -F "$NP_PTP4L_LOG" "$NP_PHC2SYS_LOG" ${NP_SIM_CONTROL_LOG:-} >> "$MERGED"
    ;;
  dpll)
    py dpll-feed --out "$DPLL_LOG" --profile "$PROFILE" "$@"
    ;;
  tools)
    # A simulated station's commands are answered by np-sim, not run on this box.
    [ -n "${NP_SIM_URL:-}" ] && set -- "$@" --sim "$NP_SIM_URL"
    # shellcheck disable=SC2086 # NP_VERBOSE is a flag or nothing
    py tools --profile "$PROFILE" --bind "${NP_TOOLS_BIND:-127.0.0.1}" \
      --port "${NP_TOOLS_PORT:-8083}" --state-dir "$WORK/tools-state" $VERBOSE "$@"
    ;;
  sim)
    mkdir -p "$WORK/sim"
    [ "${NP_SIM_AUTOSTART:-false}" = "true" ] && set -- "$@" --autostart
    py sim --profile "$PROFILE" --out "$WORK/sim" --bind "${NP_SIM_BIND:-127.0.0.1}" \
      --port "${NP_SIM_PORT:-8085}" "$@"
    ;;
  station)
    : "${NP_PTP4L_LOG:?NP_PTP4L_LOG is not set}" "${NP_PHC2SYS_LOG:?NP_PHC2SYS_LOG is not set}"
    set -- --log "$MERGED" --profile "$PROFILE" \
      --seed-config "$NP_PTP4L_LOG" --seed-config "$NP_PHC2SYS_LOG" \
      --to "${NP_TO:-http://127.0.0.1:8090}" \
      --serve "${NP_SERVE_PORT:-8081}" --serve-bind "${NP_SERVE_BIND:-127.0.0.1}" \
      --send-timeout "${NP_SEND_TIMEOUT:-10}" \
      --tools "${NP_TOOLS_URL:-http://127.0.0.1:${NP_TOOLS_PORT:-8083}/mcp}" \
      --store "$WORK/station" --spool "$WORK/spool" \
      --limit "${NP_LIMIT:-8}" --from-start "$@"
    [ -n "$VERBOSE" ] && set -- "$@" "$VERBOSE"
    [ "${NP_FLOW:-false}" = "true" ] && set -- "$@" --flow
    # A simulated station is graded only while its daemons run (pipeline.sim).
    [ "${NP_SIMULATE:-false}" = "true" ] && set -- "$@" --sim-control
    # Empty = deterministic evidence only; the station still ships every record.
    [ -n "${NP_EVIDENCE_LLM:-}" ] && set -- "$@" --evidence-llm "$NP_EVIDENCE_LLM" --llm-plain-json
    py station "$@"
    ;;
  *)
    echo "usage: run.sh init|feed|dpll|tools|station|sim [extra flags]" >&2
    exit 2
    ;;
esac
