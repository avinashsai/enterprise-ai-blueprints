#!/usr/bin/env bash
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# deploy.sh — Deploy the vDU half of PTP Sync RCA (ptp-sync-rca-vdu), as Docker
# containers. Run it ON THE BASE STATION, where ptp4l and phc2sys write their logs:
#
#   np-feed        the daemons' logs merged into one feed
#   np-dpll        the station's DPLL lock and input changes, as a log np-feed merges
#   np-tools       the read-only evidence tools (MCP, 127.0.0.1:8083)
#   np-station     detect -> evidence agent -> ship to the SMO's receiver
#   vllm-evidence  the evidence model (vLLM on CPU), unless NP_LOCAL_MODEL=false
#
# With NP_SIMULATE=true, THE DEFAULT, for a box with no PTP: np-sim (a SIMULATED station)
# stands in for the daemons and np-dpll, and np-tools answers from it.
#
# The SMO half is ptp-sync-rca-smo, the other half of the ptp-sync-rca use case
# (Kubernetes: ./deploy-usecase.sh ptp-sync-rca --mode kubernetes); its ssh tunnel
# carries this station's records to the receiver.
#
# Usage:
#   ./deploy.sh [--mode docker]
#   ./deploy.sh --status | --down
#
# Settings: config/ptp-sync-rca-vdu.env holds every one with its default and what
# it means; a value already in the environment wins over the file.
#   SKIP_BUILD   "true" to use a pre-built image (NP_IMAGE)
#
# deploy-modes: docker
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
CONFIG_FILE="${SCRIPT_DIR}/config/ptp-sync-rca-vdu.env"
GENERATED_ENV="${SCRIPT_DIR}/config/ptp-sync-rca-vdu.generated.env"
HOST_BIN_OVERRIDE="${SCRIPT_DIR}/config/host-bin.generated.yml"

MODE="docker"
ACTION="up"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
die()     { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)      MODE="$2"; shift 2 ;;
        --status)    ACTION="status"; shift ;;
        --down)      ACTION="down"; shift ;;
        --help|-h)
            cat <<EOF
Usage: $0 [OPTIONS]

The vDU half of PTP Sync RCA, on THIS box (the base station), with Docker.

  --mode docker   the only mode (the SMO half is ptp-sync-rca-smo, on Kubernetes)
  --status        what runs, and what each health check answers
  --down          remove the pipeline containers (the evidence model and \$NP_WORK stay)
  -h, --help      this help

Simulation is the default (NP_SIMULATE=true). On a real base station:  NP_SIMULATE=false $0

Settings and their defaults: ${CONFIG_FILE}
EOF
            exit 0
            ;;
        *) die "Unknown option: $1. Use --help for usage." ;;
    esac
done

# Read config/ptp-sync-rca.env as *defaults* — a value already in the environment
# always wins (sourcing would let the committed defaults clobber the caller).
# A variable that is SET but empty also wins, so NP_EVIDENCE_LLM= means "none".
load_env_file() {
    local file="$1"
    [[ -f "$file" ]] || return 0
    info "Loading defaults from ${file} (environment values take precedence)..."
    local line key value
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
        [[ "$line" == *=* ]] || continue
        key="${line%%=*}"; value="${line#*=}"
        key="${key//[[:space:]]/}"
        [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
        if [[ "$value" == \"*\" || "$value" == \'*\' ]]; then
            value="${value:1:${#value}-2}"
        fi
        if [[ -z "${!key+set}" ]]; then
            printf -v "$key" '%s' "$value"; export "${key?}"
        fi
    done < "$file"
}

# http_ok <url> — quiet, 6 s, never through a proxy (every address checked here is
# loopback or cluster-internal, and a global http_proxy breaks even loopback).
http_ok()  { no_proxy="*" NO_PROXY="*" curl -sS -m 6 -o /dev/null -f "$1" 2>/dev/null; }
http_get() { no_proxy="*" NO_PROXY="*" curl -sS -m 6 "$1" 2>&1 | head -c 160 | tr '\n' ' '; }
wait_ok() {
    local url=$1 left=${2:-30}
    while [[ "$left" -gt 0 ]]; do http_ok "$url" && return 0; left=$((left - 2)); sleep 2; done
    return 1
}

# The pipeline's own code hash (what /health reports), so an image tag changes
# exactly when the code does.
code_hash() {
    (cd "$SRC_DIR" && python3 -c 'from pipeline.transport.http import code_hash; print(code_hash())' 2>/dev/null) \
      || (cd "$SRC_DIR" && find pipeline -name '*.py' -not -path '*/__pycache__/*' | sort \
            | xargs sha256sum | sha256sum | cut -c1-12)
}

# --status and --down describe what the last deploy started, so what it resolved
# comes first; the template fills in the rest.
[[ "$ACTION" == "up" ]] || load_env_file "$GENERATED_ENV"
load_env_file "$CONFIG_FILE"

case "$MODE" in
    docker) ;;
    kubernetes|k8s) die "ptp-sync-rca-vdu runs as Docker containers on the base station only (--mode docker). The Kubernetes half is ptp-sync-rca-smo." ;;
    *) die "Invalid mode '${MODE}'. Use 'docker'." ;;
esac

compose() {
    local files=(-f "${SCRIPT_DIR}/docker-compose.yml")
    [[ -f "$HOST_BIN_OVERRIDE" ]] && files+=(-f "$HOST_BIN_OVERRIDE")
    local envf="$GENERATED_ENV"; [[ -f "$envf" ]] || envf="$CONFIG_FILE"
    docker compose --project-directory "$SCRIPT_DIR" "${files[@]}" --env-file "$envf" "$@"
}

vdu_status() {
    echo "-- containers"
    compose --profile local-model --profile simulate ps --format '  {{.Service}}\t{{.Status}}' 2>/dev/null || true
    echo "-- from this box"
    echo "  tools:    $(http_get "http://127.0.0.1:${NP_TOOLS_PORT}/health")"
    if [[ "${NP_SIMULATE:-false}" == "true" ]]; then
        echo "  sim:      $(http_get "http://127.0.0.1:${NP_SIM_PORT}/health")"
    fi
    echo "  station:  $(http_get "http://127.0.0.1:${NP_SERVE_PORT}/health")"
    if [[ -n "${NP_EVIDENCE_LLM:-}" ]]; then
        echo "  model:    $(http_get "${NP_EVIDENCE_LLM#*@}/v1/models")"
    else
        echo "  model:    none (deterministic evidence only)"
    fi
    echo "  receiver: $(http_get "${NP_TO}/health")"
    local n
    n=$(ls -1 "${NP_WORK}/spool" 2>/dev/null | grep -vc '^dead$' || true)
    echo "  spool:    ${n} document(s) waiting in ${NP_WORK}/spool (non-empty = the receiver is not taking them)"
}

deploy_vdu() {
    command -v docker &>/dev/null || die "docker not found."
    docker compose version &>/dev/null || die "Docker Compose (v2) is required."
    docker info &>/dev/null || die "docker is not answering (is the daemon up, are you root?)"

    case "$ACTION" in
        status) vdu_status; return ;;
        down)
            compose --profile simulate rm -sf np-init np-feed np-dpll np-sim np-tools np-station
            info "Kept: the evidence model (docker compose --profile local-model down removes it) and ${NP_WORK}."
            return ;;
    esac

    echo ""
    echo "============================================================"
    echo "  PTP Sync RCA — vDU half (Docker), on $(hostname)"
    echo "============================================================"
    echo ""

    local simulate=false services=(np-init np-feed np-dpll np-tools np-station)
    [[ "${NP_SIMULATE:-false}" == "true" ]] && simulate=true
    # Every NP_* set below reaches compose through the generated env file, which reads
    # them by name (${!v}); ShellCheck cannot see that use.
    # shellcheck disable=SC2034
    if [[ "$simulate" == true ]]; then
        # -- a SIMULATED station: np-sim writes the daemons' logs and answers np-tools --
        warn "NP_SIMULATE=true: this deploys a SIMULATED station (np-sim). Nothing on this box is read or changed, and every record says SIMULATED."
        NP_LOG_DIR="${NP_WORK}/sim"
        NP_PTP4L_LOG="${NP_LOG_DIR}/ptp4l.log"
        NP_PHC2SYS_LOG="${NP_LOG_DIR}/phc2sys.log"
        NP_DPLL_LOG="${NP_LOG_DIR}/dpll.log"
        NP_SIM_CONTROL_LOG="${NP_LOG_DIR}/control.log"
        NP_PROFILE_FILE="${NP_SIM_PROFILE_FILE}"
        NP_SIM_URL="http://127.0.0.1:${NP_SIM_PORT}"
        # The SMO's lab draws the run from the station's beats; a demo without them is
        # a page with nothing on it.
        NP_FLOW=true
        NP_HOST_BIN=""
        # Made here, as its own user, before docker would make the nested mount as root.
        install -d -o 10001 -g 10001 "$NP_WORK" "$NP_LOG_DIR"
        services=(np-init np-feed np-sim np-tools np-station)
    else
        # On `deploy-usecase.sh --all`, a box that is not a base station is not a
        # failure: there is simply no PTP daemon here to watch.
        if [[ "${DEPLOY_ALL:-false}" == "true" && ! -f "$NP_PTP4L_LOG" ]]; then
            warn "Skipping ptp-sync-rca-vdu: no ptp4l log at ${NP_PTP4L_LOG}, so this box is not a base station."
            warn "  Run './deploy-usecase.sh ptp-sync-rca --mode docker' on the station (NP_PTP4L_LOG names its log),"
            warn "  or 'NP_SIMULATE=true ./deploy-usecase.sh ptp-sync-rca --mode docker' for a simulated one."
            return 0
        fi
        # -- the daemons' logs: they are yours, this only checks they are written ----
        local f
        for f in "$NP_PTP4L_LOG" "$NP_PHC2SYS_LOG"; do
            [[ -f "$f" ]] || die "No daemon log at $f — start ptp4l/phc2sys first (they are yours), or set NP_PTP4L_LOG / NP_PHC2SYS_LOG. No PTP on this box? NP_SIMULATE=true deploys a simulated station."
            [[ -z "$(find "$f" -mmin +2 2>/dev/null)" ]] \
                || warn "$f has not been written to for over 2 minutes; is that daemon running?"
        done
        [[ "$(dirname "$NP_PTP4L_LOG")" == "$(dirname "$NP_PHC2SYS_LOG")" ]] \
            || die "The two daemon logs are in different directories; NP_PTP4L_LOG and NP_PHC2SYS_LOG must share one."
        NP_LOG_DIR="$(dirname "$NP_PTP4L_LOG")"
        NP_DPLL_LOG=""
        NP_SIM_URL=""
        NP_SIM_CONTROL_LOG=""
        NP_SIMULATE=false
    fi
    [[ "$(id -u)" == 0 ]] || warn "Not root: the tool server's view of the host and ${NP_WORK} may fail."

    # -- the profile: a host file, mounted in --------------------------------------
    case "$NP_PROFILE_FILE" in /*) ;; *) NP_PROFILE_FILE="${SCRIPT_DIR}/${NP_PROFILE_FILE#./}" ;; esac
    [[ -f "$NP_PROFILE_FILE" ]] || die "No station profile at ${NP_PROFILE_FILE} (NP_PROFILE_FILE)."
    python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "$NP_PROFILE_FILE" 2>/dev/null \
        || die "${NP_PROFILE_FILE} is not valid JSON."

    # -- the evidence model ------------------------------------------------------
    local profiles=() model_local=false
    if [[ "${NP_LOCAL_MODEL}" == "true" ]]; then
        NP_EVIDENCE_LLM="${NP_EVIDENCE_LLM:-${NP_MODEL_ID}@http://127.0.0.1:${NP_MODEL_PORT}}"
        local ours
        ours=$(compose --profile local-model ps -q vllm-evidence 2>/dev/null || true)
        if [[ -z "$ours" ]] && http_ok "http://127.0.0.1:${NP_MODEL_PORT}/v1/models"; then
            # A model this script did not start already holds the port (an earlier
            # hand-started `docker run`): use it rather than fight it for memory.
            warn "Something already serves /v1/models on :${NP_MODEL_PORT} — using it as the evidence model, not starting vllm-evidence."
        else
            profiles+=(--profile local-model); model_local=true
            [[ -d "${NP_HF_CACHE}/hub/models--${NP_MODEL_ID//\//--}" ]] \
                || warn "${NP_HF_CACHE} has no ${NP_MODEL_ID} — vLLM will download it through ${NP_MODEL_PROXY:-no proxy} (HF_TOKEN if gated)."
        fi
    elif [[ -n "${NP_EVIDENCE_LLM:-}" ]]; then
        # Another endpoint — typically the platform's LiteLLM through the SMO tunnel
        # (ptp-sync-rca-smo with PTP_TUNNEL_GATEWAY=true). Any HTTP answer counts:
        # a gateway answers 401 to a request without its key.
        local evurl="${NP_EVIDENCE_LLM#*@}"
        if no_proxy="*" NO_PROXY="*" curl -sS -m 6 -o /dev/null "${evurl%/}/models" 2>/dev/null \
            || no_proxy="*" NO_PROXY="*" curl -sS -m 6 -o /dev/null "${evurl%/}/v1/models" 2>/dev/null; then
            success "The evidence model's endpoint answers: ${evurl}."
        else
            warn "Nothing answers at ${evurl} yet (the SMO tunnel's gateway forward?) — the station gathers deterministic evidence until it does."
        fi
    fi

    # -- station-built binaries for the tool server ----------------------------------
    local b mounts=()
    for b in ${NP_HOST_BIN:-}; do
        if [[ -x "$b" ]]; then
            mounts+=("      - \"${b}:/usr/sbin/$(basename "$b"):ro\"")
        else
            warn "Host binary $b is not there — the image's own $(basename "$b") (if any) is used."
        fi
    done
    if [[ ${#mounts[@]} -gt 0 ]]; then
        { echo "# Auto-generated by deploy.sh: station-built binaries for the tool server."
          echo "services:"
          for svc in np-tools np-dpll; do
              echo "  ${svc}:"; echo "    volumes:"; printf '%s\n' "${mounts[@]}"
          done; } > "$HOST_BIN_OVERRIDE"
    else
        rm -f "$HOST_BIN_OVERRIDE"
    fi

    # -- ports this deployment needs, held by something it did not start -----------
    local p running
    running=$(compose ps -q 2>/dev/null || true)
    if [[ -z "$running" ]]; then
        for p in "$NP_SERVE_PORT" "$NP_TOOLS_PORT" $([[ "$simulate" == true ]] && echo "$NP_SIM_PORT"); do
            if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then
                die "Port $p is in use by something this deployment did not start (an earlier up_vdu_docker.sh? its 'down' stops it)."
            fi
        done
    fi

    # -- what compose is given -------------------------------------------------------------
    ( umask 077
      { echo "# Auto-generated by deploy.sh — do not commit. Defaults: config/ptp-sync-rca-vdu.env"
        for v in NP_SIMULATE NP_SIM_PORT NP_SIM_URL NP_SIM_AUTOSTART NP_DPLL_LOG NP_SIM_CONTROL_LOG \
                 NP_LOG_DIR NP_PTP4L_LOG NP_PHC2SYS_LOG NP_WORK NP_PROFILE_FILE NP_TO \
                 NP_SERVE_PORT NP_SERVE_BIND NP_TOOLS_PORT NP_SEND_TIMEOUT NP_LIMIT NP_VERBOSE \
                 NP_FLOW NP_EVIDENCE_LLM NP_EVIDENCE_LLM_KEY NP_MODEL_ID NP_MODEL_PORT \
                 NP_VLLM_IMAGE NP_MODEL_CPUS NP_MODEL_KV_GB NP_MODEL_SHM NP_MODEL_MAX_LEN \
                 NP_MODEL_MAX_SEQS NP_HF_CACHE NP_MODEL_PROXY NP_NO_PROXY NP_LOG_MAX \
                 NP_IMAGE HF_TOKEN; do
            if [[ -n "${!v+set}" ]]; then printf '%s=%s\n' "$v" "${!v}"; fi
        done; } > "$GENERATED_ENV" )

    info "Configuration:"
    [[ "$simulate" == true ]] && echo "  station         = SIMULATED (np-sim on 127.0.0.1:${NP_SIM_PORT}; the SMO's lab starts its daemons)"
    echo "  daemon logs     = ${NP_PTP4L_LOG}, ${NP_PHC2SYS_LOG}"
    echo "  profile         = ${NP_PROFILE_FILE}"
    echo "  work dir        = ${NP_WORK}"
    echo "  ships to        = ${NP_TO}"
    echo "  evidence model  = ${NP_EVIDENCE_LLM:-none (deterministic evidence only)}$([[ $model_local == true ]] && echo "  [vllm-evidence on this box]")"
    echo ""

    if http_ok "${NP_TO}/health"; then
        success "The receiver answers on ${NP_TO}."
    else
        warn "No answer from ${NP_TO} — the SMO's tunnel does not hold that port here yet; records spool in ${NP_WORK}/spool until it does."
    fi

    # -- up: the model first (it loads while the rest comes up), then the pipeline,
    # recreated together so the feed is rotated under none of them.
    local build=(--build); [[ "${SKIP_BUILD:-false}" == "true" ]] && build=(--no-build)
    if [[ "$model_local" == true ]]; then
        info "Starting the evidence model (vllm-evidence: ${NP_MODEL_ID} on ${NP_VLLM_IMAGE})..."
        compose "${profiles[@]}" up -d vllm-evidence
    fi
    info "Building and starting the pipeline containers..."
    [[ "$simulate" == true ]] && profiles+=(--profile simulate)
    compose "${profiles[@]}" up -d "${build[@]}" --force-recreate "${services[@]}"
    if [[ "$simulate" == true ]]; then
        # A real station's np-dpll would write into the feed beside the simulator's.
        compose rm -sf np-dpll >/dev/null 2>&1 || true
        if wait_ok "http://127.0.0.1:${NP_SIM_PORT}/health" 30; then
            success "The simulated station answers on 127.0.0.1:${NP_SIM_PORT}; its daemons start on the lab's press."
        else
            warn "np-sim is not answering yet — docker compose logs np-sim"
        fi
    fi

    wait_ok "http://127.0.0.1:${NP_TOOLS_PORT}/health" 40 \
        && success "Tool server answers on 127.0.0.1:${NP_TOOLS_PORT}." \
        || warn "The tool server is not answering yet — docker compose logs np-tools"
    wait_ok "http://127.0.0.1:${NP_SERVE_PORT}/health" 60 \
        && success "Station answers on ${NP_SERVE_BIND}:${NP_SERVE_PORT}, ships to ${NP_TO}." \
        || warn "The station is not answering yet — docker compose logs np-station"
    if [[ "$model_local" == true ]]; then
        info "The evidence model loads on CPU (minutes); records ship with deterministic evidence until it answers."
    fi

    echo ""
    vdu_status
    echo ""
    echo "=== vDU half deployed$([[ "$simulate" == true ]] && echo " — SIMULATED station") ==="
    [[ "$simulate" == true ]] && echo "  Demo:    deploy the SMO half (./deploy-usecase.sh ptp-sync-rca --mode kubernetes; simulation is its default), open its lab, press 'start the simulated daemons', then m05"
    echo "  Reports: on the SMO (ptp-sync-rca-smo), once its tunnel holds ${NP_TO#http://} here"
    echo "  Logs:    cd ${SCRIPT_DIR} && docker compose --env-file config/ptp-sync-rca-vdu.generated.env logs -f np-station"
    echo "  Status:  $0 --mode docker --status"
    echo "  Stop:    $0 --mode docker --down"
    return 0
}

deploy_vdu
