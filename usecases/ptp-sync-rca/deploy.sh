#!/usr/bin/env bash
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# deploy.sh — PTP Sync RCA, one use case in two halves. Each half has the one mode
# it runs in, and --mode picks it:
#
#   --mode kubernetes  ptp-sync-rca-smo/  the SMO half: receiver + RCA analyst,
#                                         incident wall, ssh tunnel, lab (Helm)
#   --mode docker      ptp-sync-rca-vdu/  the vDU half: detector, read-only tools,
#                                         evidence model, ON the base station (or a
#                                         simulated one, the default)
#
# Every other option goes to that half's deploy.sh: --status, --down, and for the
# SMO --namespace and --release. Their settings are in each half's config/*.env.
#
# Usage:
#   ./deploy.sh --mode kubernetes [--status|--down] [--namespace <ns>]
#   ./deploy.sh --mode docker     [--status|--down]
#
# deploy-modes: docker kubernetes
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USECASE="$(basename "${SCRIPT_DIR}")"
#: The SMO's namespace, as it has always been.
SMO_NAMESPACE="ptp-sync-rca-smo"

RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
die()     { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

MODE=""
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            [[ $# -ge 2 ]] || die "--mode needs a value: kubernetes or docker."
            MODE="$2"; shift 2 ;;
        --help|-h)
            sed -n '4,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            echo "Each half's own options: ${SCRIPT_DIR}/ptp-sync-rca-smo/deploy.sh --help"
            echo "                         ${SCRIPT_DIR}/ptp-sync-rca-vdu/deploy.sh --help"
            exit 0 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done

case "${MODE}" in
    kubernetes|k8s)
        # deploy-usecase.sh names a namespace after the directory, which here would be
        # this one's name rather than the SMO's. So that default means the SMO's own
        # namespace. --namespace, or NAMESPACE set to anything else, still wins.
        if [[ -z "${NAMESPACE:-}" || "${NAMESPACE}" == "${USECASE}" ]]; then
            export NAMESPACE="${SMO_NAMESPACE}"
        fi
        info "PTP Sync RCA: the SMO half (ptp-sync-rca-smo), namespace ${NAMESPACE}."
        exec "${SCRIPT_DIR}/ptp-sync-rca-smo/deploy.sh" --mode kubernetes "${ARGS[@]}"
        ;;
    docker)
        info "PTP Sync RCA: the vDU half (ptp-sync-rca-vdu), on this box."
        exec "${SCRIPT_DIR}/ptp-sync-rca-vdu/deploy.sh" --mode docker "${ARGS[@]}"
        ;;
    "") die "Say which half: --mode kubernetes (the SMO, in the cluster) or --mode docker (the vDU, on the station)." ;;
    *)  die "Invalid mode '${MODE}'. Use 'kubernetes' (the SMO half) or 'docker' (the vDU half)." ;;
esac
