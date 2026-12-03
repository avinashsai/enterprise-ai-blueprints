#!/usr/bin/env bash
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# deploy.sh — Deploy the SMO half of PTP Sync RCA (ptp-sync-rca-smo), as a Helm
# release, from a box whose kubectl reaches the cluster:
#
#   receiver  records and read-only evidence in from the base stations; the RCA
#             analyst writes a report over the platform's LiteLLM, the team's
#             notes and, optionally, Enterprise RAG. Deploys no models.
#   wall      the incident wall over the same store
#   tunnel    ssh -R (station -> receiver) and -L (pods -> station loopback); with
#             PTP_TUNNEL_GATEWAY=true also -R (station -> gateway) for the
#             station's evidence agent
#   lab       the watch-only flow visualiser (PTP_LAB=true)
#
# PTP_SIMULATION=true, THE DEFAULT, is the demo without PTP: the station is ptp-sync-rca-vdu
# with NP_SIMULATE=true, the lab is deployed, and its trigger drives that
# SIMULATED station through a second -L of the tunnel (127.0.0.1:8085 there).
#
# The base station half is ptp-sync-rca-vdu, the other half of the ptp-sync-rca use case
# (Docker, on the station: ./deploy-usecase.sh ptp-sync-rca --mode docker).
#
# Usage:
#   ./deploy.sh [--mode kubernetes] [--namespace <ns>] [--release <name>]
#   ./deploy.sh --status | --down
#
# Settings: config/ptp-sync-rca-smo.env holds every one with its default and what
# it means; a value already in the environment wins over the file. The ones
# shared with the other use cases:
#   OPENAI_BASE_URL   the gateway the RCA model is called through
#                     (default: in-cluster LiteLLM, litellm.litellm:4000)
#   OPENAI_API_KEY    its key, sent as a Bearer token (default: the LiteLLM
#                     master key from litellm/litellm-master-key; prefer a virtual key)
#   MODEL_NAME        the RCA model, unless PTP_ANALYST_MODEL names another
#   CLUSTER_URL       Toolkit Manager base_domain_name (from eg-gateway; only used
#                     when PTP_INGRESS=true, for the HTTPRoute host)
#   INGRESS_HOST      that HTTPRoute's host (default: ptp-sync-rca-smo.<CLUSTER_URL>)
#   PATCH_LITELLM_AUTHZ  true = add NAMESPACE to LiteLLM's AuthorizationPolicy
#   SKIP_BUILD        "true" to use a pre-built image (SMO_IMAGE)
#   CONTAINER_TOOL    force the builder: "nerdctl" or "docker"
#   REGISTRY          push the image there (needed on a multi-node cluster)
#
# deploy-modes: kubernetes
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHART_DIR="${SCRIPT_DIR}/helm-chart"
SRC_DIR="${SCRIPT_DIR}/src"
# The pipeline itself lives once, in the vDU use case; this half builds its own
# image from that same package, so station and receiver run the same code.
PIPELINE_SRC="${PIPELINE_SRC:-${SCRIPT_DIR}/../ptp-sync-rca-vdu/src}"
CONFIG_FILE="${SCRIPT_DIR}/config/ptp-sync-rca-smo.env"

MODE="kubernetes"
ACTION="up"
NAMESPACE="${NAMESPACE:-ptp-sync-rca-smo}"
RELEASE_NAME="ptp-sync-rca-smo"
# The RCA model this pipeline's prompts were tuned and scored with; another one
# works, and is warned about.
TESTED_ANALYST_MODEL="gemma-4-26b-a4b-it"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
die()     { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

# shellcheck source=scripts/toolkit-manager-lib.sh
source "${SCRIPT_DIR}/../../../scripts/toolkit-manager-lib.sh"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)      MODE="$2"; shift 2 ;;
        --namespace) NAMESPACE="$2"; shift 2 ;;
        --release)   RELEASE_NAME="$2"; shift 2 ;;
        --status)    ACTION="status"; shift ;;
        --down)      ACTION="down"; shift ;;
        --help|-h)
            cat <<EOF
Usage: $0 [OPTIONS]

The SMO half of PTP Sync RCA, in the cluster kubectl points at, with Helm.

  --mode kubernetes   the only mode (the base station half is ptp-sync-rca-vdu)
  --namespace <ns>    Kubernetes namespace (default: ptp-sync-rca-smo)
  --release <name>    Helm release name (default: ptp-sync-rca-smo)
  --status            the pods, and what each health check answers from inside
  --down              helm uninstall (the namespace, Secrets and store volume stay)
  -h, --help          this help

Simulation is the default: PTP_STATION_SSH=<vdu box> $0 pairs this half with
  ptp-sync-rca-vdu deployed there with NP_SIMULATE=true (also its default).
A real base station:  PTP_SIMULATION=false PTP_STATION_SSH=<station> $0

Settings and their defaults: ${CONFIG_FILE}
EOF
            exit 0
            ;;
        *) die "Unknown option: $1. Use --help for usage." ;;
    esac
done

# Escape a value for `helm --set`/`--set-string`: helm treats unescaped commas
# as list separators, and the knowledge-base spec is a comma-separated list.
helm_escape() {
    local v="$1"
    v="${v//\\/\\\\}"
    v="${v//,/\\,}"
    printf '%s' "$v"
}

prompt_if_empty() {
    local var_name="$1" prompt_text="$2" default="${3:-}"
    if [[ -z "${!var_name:-}" ]]; then
        if [[ -n "$default" ]]; then
            read -rp "  ${prompt_text} [${default}]: " input
            input="${input:-$default}"
        else
            read -rp "  ${prompt_text}: " input
        fi
        printf -v "$var_name" '%s' "$input"
    fi
}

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

# The pipeline's own code hash (what /health reports), so an image tag changes
# exactly when the code does.
code_hash() {
    (cd "$PIPELINE_SRC" && python3 -c 'from pipeline.transport.http import code_hash; print(code_hash())' 2>/dev/null) \
      || (cd "$PIPELINE_SRC" && find pipeline -name '*.py' -not -path '*/__pycache__/*' | sort \
            | xargs sha256sum | sha256sum | cut -c1-12)
}

load_env_file "$CONFIG_FILE"

case "$MODE" in
    kubernetes|k8s) ;;
    docker) die "ptp-sync-rca-smo runs on Kubernetes only (--mode kubernetes). The Docker half is the base station's: ptp-sync-rca-vdu, deployed ON the station." ;;
    *) die "Invalid mode '${MODE}'. Use 'kubernetes'." ;;
esac

kc() { kubectl -n "$NAMESPACE" "$@"; }

# probe <deployment> <url> — GET the URL from inside a pod, with the pod's own
# network and no proxy: what the pipeline itself sees.
probe() {
    kc exec "deploy/$1" -- python3 -c '
import sys, urllib.request
try:
    with urllib.request.urlopen(urllib.request.Request(sys.argv[1]), timeout=8) as r:
        print(r.status, r.read(120).decode("utf-8", "replace").replace("\n", " "))
except Exception as e:
    print("FAIL", type(e).__name__, e)' "$2" 2>&1 | head -c 200
}

smo_status() {
    echo "-- pods in ${NAMESPACE}"
    kc get pods -l "app.kubernetes.io/instance=${RELEASE_NAME}" -o wide 2>&1 | sed 's/^/  /'
    kc get deploy "${RELEASE_NAME}-receiver" &>/dev/null || return 0
    echo "-- from inside ${RELEASE_NAME}-receiver"
    echo "  receiver: $(probe "${RELEASE_NAME}-receiver" http://127.0.0.1:8090/health)"
    local args llm station
    args=$(kc get deploy "${RELEASE_NAME}-receiver" -o jsonpath='{.spec.template.spec.containers[0].args}' | tr ',' '\n')
    llm=$(sed -n 's/.*--analyst-llm=\([^"]*\).*/\1/p' <<<"$args")
    station=$(sed -n 's/.*--station=\([^"]*\).*/\1/p' <<<"$args")
    if [[ -n "$llm" ]]; then
        echo "  model:    ${llm%%@*} — $(probe "${RELEASE_NAME}-receiver" "${llm#*@}/v1/models" | cut -c1-100)"
    else
        echo "  model:    none (reports say they had no model)"
    fi
    [[ -n "$station" ]] && echo "  station:  $(probe "${RELEASE_NAME}-receiver" "${station}/health")"
    return 0
}

build_smo_image() {
    if [[ "${SKIP_BUILD:-false}" == "true" ]]; then
        info "SKIP_BUILD=true — using ${SMO_IMAGE} as is."; return
    fi
    local tool="${CONTAINER_TOOL:-}"
    if [[ -z "${tool}" ]]; then
        if command -v nerdctl &>/dev/null; then tool="nerdctl"
        elif command -v docker &>/dev/null; then tool="docker"
        else die "No container builder found. Install nerdctl (or docker), or set SKIP_BUILD=true and SMO_IMAGE."
        fi
    fi
    local build_cmd=("${tool}") ns_args=()
    if [[ "${tool}" == "nerdctl" ]]; then
        # Straight into the namespace the kubelet reads images from.
        ns_args=(--namespace k8s.io)
        [[ "$(id -u)" -ne 0 ]] && build_cmd=(sudo nerdctl)
        # Install/start buildkitd + pre-stage the base image if needed.
        CONTAINER_TOOL="${tool}" "${SCRIPT_DIR}/../../../scripts/ensure-image-builder.sh" "${SRC_DIR}/Dockerfile"
    fi
    local proxy_args=() v
    for v in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
        [[ -n "${!v:-}" ]] && proxy_args+=(--build-arg "$v=${!v}")
    done
    # The context is this Dockerfile and the pipeline package, nothing else: no
    # store, no config with a secret in it can end up in a layer.
    local ctx
    ctx=$(mktemp -d)
    cp "${SRC_DIR}/Dockerfile" "${SRC_DIR}/.dockerignore" "$ctx/"
    tar -C "${PIPELINE_SRC}" --exclude=__pycache__ -cf - pipeline | tar -C "$ctx" -xf -
    info "Building image '${SMO_IMAGE}' with ${build_cmd[*]}..."
    "${build_cmd[@]}" "${ns_args[@]}" build "${proxy_args[@]}" \
        -t "${SMO_IMAGE}" -f "$ctx/Dockerfile" "$ctx" || { rm -rf "$ctx"; die "Image build failed."; }
    rm -rf "$ctx"
    if [[ -n "${REGISTRY:-}" ]]; then
        "${build_cmd[@]}" "${ns_args[@]}" push "${SMO_IMAGE}" || die "Push of ${SMO_IMAGE} failed."
        success "Pushed ${SMO_IMAGE}."
    elif [[ "${tool}" == "docker" ]]; then
        # docker builds into its own store, which the kubelet does not read.
        if command -v ctr &>/dev/null; then
            docker save "${SMO_IMAGE}" | ctr -n k8s.io images import - >/dev/null \
                || die "Could not import ${SMO_IMAGE} into containerd."
            success "Loaded ${SMO_IMAGE} into this node's containerd."
        else
            warn "Built with docker and no ctr to load it into containerd: set REGISTRY, or the pods stay in ErrImageNeverPull/ImagePullBackOff."
        fi
    fi
    [[ -n "${REGISTRY:-}" || "$(kubectl get nodes --no-headers 2>/dev/null | wc -l)" -le 1 ]] \
        || warn "The cluster has more than one node and the image is on THIS one only — set REGISTRY, or pin the pods (nodeSelector)."
}

deploy_smo() {
    for cmd in kubectl helm; do
        command -v "$cmd" &>/dev/null || die "Required tool '${cmd}' not found."
    done
    if [[ -z "${KUBECONFIG:-}" ]]; then
        [[ -f "$HOME/.kube/config" ]] || die "No kubeconfig found. Set KUBECONFIG or place config at ~/.kube/config"
        export KUBECONFIG="$HOME/.kube/config"
    fi
    kubectl cluster-info &>/dev/null || die "Cannot connect to the Kubernetes cluster. Check your kubeconfig."

    case "$ACTION" in
        status) smo_status; return ;;
        down)
            helm uninstall "${RELEASE_NAME}" -n "${NAMESPACE}" || true
            info "Kept: namespace ${NAMESPACE}, its Secrets and the store volume (kubectl -n ${NAMESPACE} delete pvc ${RELEASE_NAME}-store)."
            return ;;
    esac

    echo ""
    echo "============================================================"
    echo "  PTP Sync RCA — SMO half (Kubernetes, namespace ${NAMESPACE})"
    echo "============================================================"
    echo ""

    # -- the RCA model -----------------------------------------------------------
    # LiteLLM of Intel(R) Agent Toolkit by default, and its master key when no key
    # is given — only for LiteLLM itself, never sent to a PTP_ANALYST_URL elsewhere.
    ANALYST_URL="${PTP_ANALYST_URL:-${OPENAI_BASE_URL:-${TM_LITELLM_URL}}}"
    if [[ -z "${PTP_ANALYST_KEY:-}" && "${ANALYST_URL}" == *litellm* ]]; then
        tm_discover_litellm_key
    fi
    ANALYST_MODEL="${PTP_ANALYST_MODEL:-${MODEL_NAME:-}}"
    ANALYST_KEY="${PTP_ANALYST_KEY:-${OPENAI_API_KEY:-}}"
    prompt_if_empty ANALYST_MODEL "RCA model name (registered on the gateway)" "${TESTED_ANALYST_MODEL}"
    [[ -n "${ANALYST_MODEL}" ]] || die "Set PTP_ANALYST_MODEL or MODEL_NAME to the RCA model."
    if [[ "${ANALYST_MODEL##*/}" != "${TESTED_ANALYST_MODEL}" ]]; then
        warn "The RCA model is '${ANALYST_MODEL}'. The prompts were tuned and scored with"
        warn "  '${TESTED_ANALYST_MODEL}'; another model works, but its reports are unscored."
        warn "  PTP_ANALYST_MODEL overrides MODEL_NAME for this use case alone."
    fi

    # -- the link to the station ---------------------------------------------------
    local tunnel="${PTP_TUNNEL:-true}" station_url="${PTP_STATION_URL:-}"
    local ssh_host="" ssh_user="" ssh_port="" key="" hosts=""
    if [[ "$tunnel" == "true" ]]; then
        prompt_if_empty PTP_STATION_SSH "ssh target of the station (host or ~/.ssh/config alias; empty = no tunnel)" ""
        if [[ -z "${PTP_STATION_SSH:-}" ]]; then
            tunnel=false
            warn "No PTP_STATION_SSH — no tunnel. Stations must reach the receiver some other way, and"
            warn "  PTP_STATION_URL must name the station's loopback, or the analyst cannot ask it back."
        else
            command -v ssh &>/dev/null || die "ssh is needed to resolve ${PTP_STATION_SSH}."
            # Everything about the target comes from ssh's own resolution of it, so an
            # alias means here what it means at your prompt; PTP_SSH_CONFIG names
            # another config file than ~/.ssh/config.
            local ssh_opts=() sshcfg
            [[ -n "${PTP_SSH_CONFIG:-}" ]] && ssh_opts=(-F "${PTP_SSH_CONFIG}")
            sshcfg=$(ssh "${ssh_opts[@]}" -G "${PTP_STATION_SSH}" 2>/dev/null) || die "ssh -G ${PTP_STATION_SSH} failed."
            ssh_host=$(awk '$1=="hostname"{print $2; exit}' <<<"$sshcfg")
            ssh_user=$(awk '$1=="user"{print $2; exit}' <<<"$sshcfg")
            ssh_port=$(awk '$1=="port"{print $2; exit}' <<<"$sshcfg")
            key="${PTP_SSH_KEY:-$(awk '$1=="identityfile"{print $2; exit}' <<<"$sshcfg")}"
            key="${key/#\~/$HOME}"
            [[ -r "$key" ]] || die "No readable ssh key at ${key} (PTP_SSH_KEY). A key made for the tunnel alone is better than your own: it ends up in a Secret."
            # Authentication only, no command: a key made for the tunnel alone should be
            # restricted to its forwards (command="/usr/sbin/nologin", permitlisten=...).
            # `ssh -N` runs until the timeout ends it, so its output is read afterwards
            # rather than through a pipe (whose status, under pipefail, would be the 124).
            local auth_log
            auth_log=$(timeout 15 ssh "${ssh_opts[@]}" -v -N -o BatchMode=yes -o ConnectTimeout=8 \
                -i "$key" "${PTP_STATION_SSH}" 2>&1 || true)
            grep -q "^Authenticated to" <<<"$auth_log" \
                || warn "This box cannot authenticate to ${PTP_STATION_SSH} with ${key} — the tunnel pod will not either."
            # The host key, from the known_hosts files ssh itself would read.
            hosts=$(mktemp)
            local khf
            for khf in $(awk '$1=="userknownhostsfile"{$1=""; print}' <<<"$sshcfg"); do
                khf="${khf/#\~/$HOME}"
                [[ -f "$khf" ]] || continue
                ssh-keygen -F "$ssh_host" -f "$khf" 2>/dev/null | grep -v '^#' >> "$hosts" || true
                [[ "$ssh_port" == "22" ]] || ssh-keygen -F "[$ssh_host]:$ssh_port" -f "$khf" 2>/dev/null | grep -v '^#' >> "$hosts" || true
            done
            [[ -s "$hosts" ]] || { rm -f "$hosts"; die "No known_hosts entry for ${ssh_host} — ssh to it once from this box first."; }
        fi
    fi
    local gw_forward="${PTP_TUNNEL_GATEWAY:-false}" gw_target="${PTP_TUNNEL_GATEWAY_TARGET:-}"
    if [[ "$gw_forward" == "true" ]]; then
        if [[ "$tunnel" != "true" ]]; then
            warn "PTP_TUNNEL_GATEWAY=true needs the tunnel — the station's evidence agent gets no gateway."
            gw_forward=false
        elif [[ -z "$gw_target" ]]; then
            # host:port of the gateway URL; the station calls it as http://127.0.0.1:<port>/v1.
            local gw_url="${OPENAI_BASE_URL:-${TM_LITELLM_URL}}"
            [[ "$gw_url" == http://* ]] || die "PTP_TUNNEL_GATEWAY forwards plain HTTP only, and the gateway is ${gw_url} — set PTP_TUNNEL_GATEWAY_TARGET=host:port of an HTTP endpoint."
            gw_target="${gw_url#http://}"; gw_target="${gw_target%%/*}"
            [[ "$gw_target" == *:* ]] || gw_target="${gw_target}:80"
        fi
    fi
    [[ "$tunnel" == "true" || -n "$station_url" ]] \
        || warn "No tunnel and no PTP_STATION_URL: reports are written from what the station sent, never asking it back."
    local simulation="${PTP_SIMULATION:-false}"
    if [[ "$simulation" == "true" ]]; then
        # The lab is what drives a simulated station: there is no demo without it.
        PTP_LAB=true
        if [[ "${PTP_LAB_INJECT:-false}" == "true" ]]; then
            warn "PTP_SIMULATION=true: the lab drives the simulated station, not a fault menu — PTP_LAB_INJECT is ignored."
        fi
        PTP_LAB_INJECT=false
        [[ "$tunnel" == "true" || -n "${PTP_SIM_URL:-}" ]] \
            || die "PTP_SIMULATION=true needs the tunnel (it reaches the simulator on the station's loopback) or PTP_SIM_URL."
    fi

    # -- image ---------------------------------------------------------------------
    command -v python3 &>/dev/null || die "python3 is needed (it reads the pipeline's code hash)."
    [[ -d "${PIPELINE_SRC}/pipeline" ]] || die "No pipeline package at ${PIPELINE_SRC}/pipeline — it ships with the vDU half, ../ptp-sync-rca-vdu (PIPELINE_SRC names another)."
    local hash
    hash="$(code_hash)-$(sha256sum "${SRC_DIR}/Dockerfile" | cut -c1-6)"
    SMO_IMAGE="${SMO_IMAGE:-${REGISTRY:+${REGISTRY%/}/}ptp-sync-rca-smo:${hash}}"

    info "Configuration:"
    echo "  RCA model       = ${ANALYST_MODEL} @ ${ANALYST_URL}"
    echo "  knowledge base  = ${PTP_KB}"
    echo "  station         = $([[ $tunnel == true ]] && echo "ssh tunnel to ${ssh_user}@${ssh_host}:${ssh_port}, -R ${PTP_TUNNEL_REMOTE_PORT:-8090}" || echo "${station_url:-none}")"
    [[ "$gw_forward" == "true" ]] && echo "  gateway forward = station 127.0.0.1:${PTP_TUNNEL_GATEWAY_PORT:-4000} -> ${gw_target} (for its evidence agent)"
    [[ "$simulation" == "true" ]] && echo "  station kind    = SIMULATED (ptp-sync-rca-vdu with NP_SIMULATE=true); the lab drives it on the station's 127.0.0.1:${PTP_SIM_PORT:-8085}"
    echo "  store           = ${PTP_STORE} (volume ${RELEASE_NAME}-store)"
    echo "  image           = ${SMO_IMAGE}"
    echo ""

    build_smo_image

    # PSS restricted + Istio ambient (LiteLLM sits under STRICT mTLS: a caller
    # outside the mesh is refused), and the namespace in LiteLLM's allow-list.
    tm_prepare_namespace "${NAMESPACE}"
    if [[ -n "${PTP_MESH_MODE:-}" && "${PTP_MESH_MODE}" != "ambient" ]]; then
        kubectl label namespace "${NAMESPACE}" "istio.io/dataplane-mode=${PTP_MESH_MODE}" --overwrite >/dev/null
    fi
    [[ "${ANALYST_URL}" == *litellm* ]] && tm_check_litellm_access "${NAMESPACE}"

    # -- Secrets made from files on this box -----------------------------------------
    local erag_secret=""
    if [[ -n "${ERAG_CONFIG:-}" ]]; then
        [[ -f "${ERAG_CONFIG}" ]] || die "ERAG_CONFIG '${ERAG_CONFIG}' not found."
        local ca extra=()
        ca=$(python3 -c 'import json,sys; print((json.load(open(sys.argv[1])).get("rag") or {}).get("ca_cert") or "")' "${ERAG_CONFIG}")
        if [[ -n "$ca" ]]; then
            # A ca_cert the config names is resolved next to the config, so it travels beside it.
            case $ca in
                /*|*/*) warn "rag.ca_cert '${ca}' is a path; in the pod only a file name next to the config resolves." ;;
                *) extra=(--from-file="${ca}=$(dirname "${ERAG_CONFIG}")/${ca}") ;;
            esac
        fi
        erag_secret="${RELEASE_NAME}-erag"
        kc create secret generic "$erag_secret" --from-file=cluster_config.json="${ERAG_CONFIG}" \
            "${extra[@]}" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
        success "Secret ${erag_secret}: from ${ERAG_CONFIG}."
        [[ "${PTP_KB}" == *erag:* ]] || warn "ERAG_CONFIG is set but PTP_KB (${PTP_KB}) has no 'erag:' — the corpus is not asked."
    elif [[ "${PTP_KB}" == *erag:* ]]; then
        warn "PTP_KB has 'erag:' and no ERAG_CONFIG — it fails soft: reports carry no corpus precedent."
    fi
    if [[ "$tunnel" == "true" ]]; then
        kc create secret generic "${RELEASE_NAME}-ssh" --from-file=id="$key" --from-file=known_hosts="$hosts" \
            --dry-run=client -o yaml | kubectl apply -f - >/dev/null
        rm -f "$hosts"
        success "Secret ${RELEASE_NAME}-ssh: key + known_hosts for ${ssh_host}."
    fi

    # -- the optional HTTPRoute on the platform gateway (TLS terminated there) ------
    local ingress_host=""
    if [[ "${PTP_INGRESS:-false}" == "true" ]]; then
        tm_discover_base_domain
        [[ -n "${INGRESS_HOST:-}" || -n "${CLUSTER_URL:-}" ]] \
            || die "PTP_INGRESS=true needs CLUSTER_URL (Toolkit Manager base_domain_name) or INGRESS_HOST."
        ingress_host="${INGRESS_HOST:-ptp-sync-rca-smo.${CLUSTER_URL}}"
    fi

    # -- helm ------------------------------------------------------------------------
    local helm_args=(
        upgrade --install "${RELEASE_NAME}" "${CHART_DIR}"
        --namespace "${NAMESPACE}"
        --set "image.repository=${SMO_IMAGE%:*}"
        --set-string "image.tag=${SMO_IMAGE##*:}"
        --set "analyst.baseUrl=$(helm_escape "${ANALYST_URL}")"
        --set-string "analyst.apiKey=$(helm_escape "${ANALYST_KEY}")"
        --set "analyst.model=$(helm_escape "${ANALYST_MODEL}")"
        --set "analyst.kb=$(helm_escape "${PTP_KB}")"
        --set "erag.secretName=${erag_secret}"
        --set "store.dir=${PTP_STORE}"
        --set "store.size=${PTP_STORE_SIZE}"
        --set "store.storageClass=${PTP_STORAGE_CLASS:-}"
        --set "lab.enabled=${PTP_LAB:-false}"
        --set-string "wall.labUrl=${PTP_WALL_LAB_URL:-:8084}"
        --set-string "lab.wallUrl=${PTP_LAB_WALL_URL:-:8092}"
        --set "lab.inject.enabled=${PTP_LAB_INJECT:-false}"
        --set-string "lab.inject.perturbScript=${PTP_LAB_PERTURB:-}"
        --set "simulation.enabled=${simulation}"
        --set "simulation.stationPort=${PTP_SIM_PORT:-8085}"
        --set "simulation.url=${PTP_SIM_URL:-}"
        --set "tunnel.enabled=${tunnel}"
        --set "station.url=${station_url}"
        --set "noProxy=$(helm_escape "${NO_PROXY:-localhost,127.0.0.1,.svc,.svc.cluster.local,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16}")"
        --set "httpRoute.enabled=${PTP_INGRESS:-false}"
        --set "httpRoute.host=${ingress_host}"
    )
    if [[ "$tunnel" == "true" ]]; then
        helm_args+=(--set "tunnel.sshSecret=${RELEASE_NAME}-ssh" --set "tunnel.host=${ssh_host}"
                    --set "tunnel.user=${ssh_user}" --set "tunnel.port=${ssh_port}"
                    --set "tunnel.remotePort=${PTP_TUNNEL_REMOTE_PORT:-8090}"
                    --set "tunnel.stationPort=${PTP_STATION_PORT:-8081}"
                    --set "tunnel.gateway.enabled=${gw_forward}")
        if [[ "$gw_forward" == "true" ]]; then
            helm_args+=(--set "tunnel.gateway.target=${gw_target}"
                        --set "tunnel.gateway.remotePort=${PTP_TUNNEL_GATEWAY_PORT:-4000}")
        fi
    fi
    # No --wait: the tunnel is only Ready while the station is up, and a station
    # that is down must not fail the SMO's deploy. The rollouts are checked below.
    helm "${helm_args[@]}"

    local d
    for d in receiver wall $([[ "${PTP_LAB:-false}" == "true" ]] && echo lab); do
        kc rollout status "deploy/${RELEASE_NAME}-${d}" --timeout=5m \
            || die "${RELEASE_NAME}-${d} did not become ready — kubectl -n ${NAMESPACE} logs deploy/${RELEASE_NAME}-${d}"
    done
    if [[ "$tunnel" == "true" ]]; then
        kc rollout status "deploy/${RELEASE_NAME}-tunnel" --timeout=60s \
            || warn "The tunnel is not ready (is the station up, and sshd accepting the key?) — kubectl -n ${NAMESPACE} logs deploy/${RELEASE_NAME}-tunnel"
    fi

    echo ""
    smo_status
    echo ""
    echo "=== SMO half deployed ==="
    echo "  Release:  ${RELEASE_NAME}   Namespace: ${NAMESPACE}"
    echo "  Wall:     kubectl -n ${NAMESPACE} port-forward svc/${RELEASE_NAME}-wall 8092:8092  → http://127.0.0.1:8092"
    [[ "${PTP_LAB:-false}" == "true" ]] && \
    echo "  Lab:      kubectl -n ${NAMESPACE} port-forward svc/${RELEASE_NAME}-lab 8084:8084   → http://127.0.0.1:8084"
    echo "  Receiver: kubectl -n ${NAMESPACE} logs -f deploy/${RELEASE_NAME}-receiver"
    if [[ "${PTP_INGRESS:-false}" == "true" ]]; then
        echo "  Ingest:   https://${ingress_host}/ingest  (unauthenticated — trusted network only)"
        tm_print_gateway_hint "${ingress_host}"
    fi
    if [[ "$simulation" == "true" ]]; then
        echo "  Next:     on the vDU box, NP_SIMULATE=true ./deploy-usecase.sh ptp-sync-rca --mode docker"
        echo "            then open the lab, press 'start the simulated daemons', wait for 'synchronised', press m05"
    else
        echo "  Next:     on the station, NP_SIMULATE=false ./deploy-usecase.sh ptp-sync-rca --mode docker"
    fi
    if [[ "$gw_forward" == "true" ]]; then
        echo "            with NP_LOCAL_MODEL=false NP_EVIDENCE_LLM='<model>@http://127.0.0.1:${PTP_TUNNEL_GATEWAY_PORT:-4000}/v1' NP_EVIDENCE_LLM_KEY=<key>"
    fi
    return 0
}

deploy_smo
