# PTP Sync RCA — SMO half (`ptp-sync-rca-smo`)

Root-cause reports for PTP-synchronised RAN base stations. A base station's PTP logs go in;
a report an engineer can act on comes out: what broke, when, what was measured about it,
what to check next — and, explicitly, what could **not** be measured.

The pipeline has two halves, two directories of the one use case [`ptp-sync-rca`](../), each
deployed where it has to run. `./deploy-usecase.sh ptp-sync-rca --mode <mode>` picks the half:

| Directory | Half | Mode | Where |
|---|---|---|---|
| **`ptp-sync-rca-smo`** (this one) | SMO | `--mode kubernetes` only | the Intel® Agent Toolkit cluster (Toolkit Manager 1.2) |
| [`ptp-sync-rca-vdu`](../ptp-sync-rca-vdu/) | vDU / base station | `--mode docker` only | on the station, next to `ptp4l` / `phc2sys` |

> **Simulation is the default.** As shipped, this half deploys with `PTP_SIMULATION=true`
> and the vDU half with `NP_SIMULATE=true`, on any Linux box with Docker. The station is
> simulated, and the lab gets buttons to start it and inject a fault. Everything else runs
> as it does against a real station. See [Demo without a PTP station](#demo-without-a-ptp-station).
> For a **real** base station, set `PTP_SIMULATION=false` here and `NP_SIMULATE=false`
> on the station, as in [Quick Start](#quick-start).

---

## Overview

```
 vDU / BASE STATION  (ptp-sync-rca-vdu, docker)       SMO  (ptp-sync-rca-smo, Kubernetes)
┌───────────────────────────────────┐               ┌──────────────────────────────────┐
│ ptp4l / phc2sys logs              │               │ receiver     store + RCA analyst │
│   │                               │  Observation  │      │  ▲                          │
│   ▼                               │  + Evidence   │      │  │ team notes + Enterprise  │
│ np-station   detect → plan        │ ────────────> │      │  │ RAG (precedent, optional)│
│                 → evidence agent  │   (ssh -R)    │      ▼                             │
│ np-tools     read-only checks     │               │ RCA model via LiteLLM             │
│ vllm-evidence gemma-4-E4B-it      │ <──────────── │   (or a model Service directly)   │
│   (or the gateway, ssh -R)        │  loopback:    │ wall         incident wall         │
│                                   │  ask / detail │ lab          flow visualiser (opt.)│
│                                   │   (ssh -L)    │ tunnel       the one ssh session   │
└───────────────────────────────────┘               └──────────────────────────────────┘
```

This half deploys, as one Helm release:

- **receiver** — accepts the station's records and evidence on `:8090`, keeps them in a
  store on a volume, and runs the **RCA analyst**: a model reads the record, the evidence,
  the team's notes ([`anomaly_notes/`](../ptp-sync-rca-vdu/src/pipeline/anomaly_notes/)) and,
  optionally, the support-case corpus in Enterprise RAG, and writes the report. It may ask
  the station for two more measurements. With no model reachable it still writes a report,
  and says it had no model.
- **wall** — the incident wall over the same store.
- **tunnel** — one ssh session to the station, because in a RAN deployment the station often
  accepts nothing but ssh: `-R` carries its records to the receiver, `-L` carries the
  analyst's follow-up questions back. With `PTP_TUNNEL_GATEWAY=true`, a second `-R` gives the
  station's evidence agent LiteLLM (see [The evidence model](#the-evidence-model)).
- **lab** (optional) — the watch-only flow visualiser.

It deploys **no models**. The pipeline package is not copied here: the image is built
from the one in [ptp-sync-rca-vdu](../ptp-sync-rca-vdu/src/pipeline/) (`PIPELINE_SRC` names
another), which also documents the station side.

---

## Prerequisites

- Intel® Agent Toolkit installed by Toolkit Manager (see
  [../../../docs/toolkit-manager-setup.md](../../../docs/toolkit-manager-setup.md)), with an RCA model
  registered in LiteLLM — tested with `gemma-4-26b-a4b-it`. Any OpenAI-compatible endpoint
  works (`PTP_ANALYST_URL`).
- The namespace (`ptp-sync-rca-smo`) in `litellm_allowed_namespaces`
  (`env/<env>/config.agent-toolkit.yaml`, then `./es_auto_installer.sh install agent-toolkit`);
  `deploy.sh` warns when it is not, and `PATCH_LITELLM_AUTHZ=true` patches the policy as a
  temporary fix.
- `kubectl`, `helm`, `python3`, and `nerdctl` or `docker` to build the image (or
  `SKIP_BUILD=true` with `SMO_IMAGE`). On a multi-node cluster, `REGISTRY` to push it.
- For the tunnel: key-based `ssh` from the deploying box to the station, with the station's
  host key already in `known_hosts`.
- Optional: Enterprise RAG and a `cluster_config.json` for its MCP gateway (`ERAG_CONFIG`).

---

## Quick Start

A real base station. Simulation is the default, so both halves turn it off explicitly:

```bash
# 1. SMO — from a box whose kubectl reaches the cluster
export PTP_SIMULATION=false                 # a real station (the default is a simulated one)
export PTP_STATION_SSH=my-station           # ssh target (an ~/.ssh/config alias works)
export PTP_ANALYST_MODEL=gemma-4-26b-a4b-it
./deploy-usecase.sh ptp-sync-rca --mode kubernetes

# 2. vDU — on the base station (see ../ptp-sync-rca-vdu/README.md)
NP_SIMULATE=false ./deploy-usecase.sh ptp-sync-rca --mode docker

# 3. The incident wall (and, with PTP_LAB=true, the lab)
kubectl -n ptp-sync-rca-smo port-forward svc/ptp-sync-rca-smo-wall 8092:8092   # → http://127.0.0.1:8092
kubectl -n ptp-sync-rca-smo port-forward svc/ptp-sync-rca-smo-lab 8084:8084     # → http://127.0.0.1:8084
```

With the lab deployed, the wall's header has a **Lab ↗** button and the lab's a **Wall ↗**
one. Each opens the other page on the host the browser is on, at the port above
(`wall.labUrl` / `lab.wallUrl`, `":8084"` / `":8092"`); forward to other local ports and set
those to match.

Order does not matter: a station that starts first spools its records until the tunnel is
there. `usecases/ptp-sync-rca/ptp-sync-rca-smo/deploy.sh` is the same without the root script, and takes
`--status` and `--down` (`helm uninstall`; the store volume is kept).

---

## Demo without a PTP station

`PTP_SIMULATION=true`, the default, pairs this half with a **simulated** vDU station
(`ptp-sync-rca-vdu` with `NP_SIMULATE=true`, on any Linux box with Docker). The receiver,
analyst, wall, tunnel and lab are the ones in [Quick Start](#quick-start); only the station
is simulated. The lab is deployed, and its buttons drive the simulator through a second
`-L` of the tunnel, to the station's `127.0.0.1:8085`.

### Step by step, the first time

Two machines are involved. They may be the same one:

- the **SMO box**, whose `kubectl` and `helm` reach the cluster, with `python3` and
  `nerdctl` or `docker` (the image is built there);
- the **vDU box**, any Linux box with Docker Engine 24+ and Compose v2, run as root, with
  `sshd` that the SMO box can reach on tcp/22.

The cluster needs the [Prerequisites](#prerequisites) above: an RCA model in LiteLLM, and
the namespace `ptp-sync-rca-smo` in `litellm_allowed_namespaces`.

**1. The code, on both boxes.** Clone this repository on each. The vDU box only uses
`deploy-usecase.sh`, `scripts/`, `usecases/ptp-sync-rca/deploy.sh` and
`usecases/ptp-sync-rca/ptp-sync-rca-vdu/`. Every command below
runs from the repository root.

**2. A key for the tunnel.** Make it on the SMO box, for the tunnel alone, because it ends up
in a Secret:

```bash
ssh-keygen -t ed25519 -N '' -C ptp-sync-rca-tunnel -f ~/.ssh/ptp-sync-rca-tunnel
cat ~/.ssh/ptp-sync-rca-tunnel.pub
```

On the vDU box, add one line to `/root/.ssh/authorized_keys`, with the public key at its
end. It lets the key hold the tunnel's forwards and nothing else: no shell, no other port.
`8085` is the simulator; a real station does not need it.

```
command="/usr/sbin/nologin",restrict,port-forwarding,permitlisten="8090",permitopen="127.0.0.1:8081",permitopen="127.0.0.1:8085" ssh-ed25519 AAAA… ptp-sync-rca-tunnel
```

Back on the SMO box, connect once so that the vDU box's host key is in `known_hosts`.
Answer `yes`, then stop it with Ctrl-C. `-N` runs no command, so it just waits.

```bash
ssh -i ~/.ssh/ptp-sync-rca-tunnel -N root@<vdu box>
```

**3. The vDU half, on the vDU box.**

```bash
NP_SIMULATE=true ./deploy-usecase.sh ptp-sync-rca --mode docker
```

By default this also starts the station's own evidence model: vLLM on CPU, which needs about
32 GB RAM and 16 cores, and downloads `google/gemma-4-E4B-it` when it is not in the Hugging
Face cache. On a smaller box, gather the evidence without a model. The RCA model on the SMO
still writes the report:

```bash
NP_SIMULATE=true NP_LOCAL_MODEL=false NP_EVIDENCE_LLM= ./deploy-usecase.sh ptp-sync-rca --mode docker
```

It ends with a status block. `tools`, `sim` and `station` answer `{"ok":true…}`. `receiver`
does not answer yet: the tunnel of step 4 brings it, and records wait in the spool until
then.

**4. The SMO half, on the SMO box.**

```bash
PTP_SIMULATION=true \
PTP_STATION_SSH=root@<vdu box> PTP_SSH_KEY=~/.ssh/ptp-sync-rca-tunnel \
PTP_ANALYST_MODEL=<the RCA model's name in LiteLLM> \
  ./deploy-usecase.sh ptp-sync-rca --mode kubernetes
```

The first run builds the image, which takes a few minutes. It ends with a status block,
taken from inside the receiver pod. `receiver`, `model` and `station` all answer `200`.
`station` is the vDU box seen through the tunnel. If it says `FAIL`, see
[Troubleshooting](#troubleshooting).

**5. The two pages.** Keep both port-forwards running, then open the lab:

```bash
kubectl -n ptp-sync-rca-smo port-forward svc/ptp-sync-rca-smo-lab 8084:8084     # → http://127.0.0.1:8084
kubectl -n ptp-sync-rca-smo port-forward svc/ptp-sync-rca-smo-wall 8092:8092    # → http://127.0.0.1:8092
```

**6. In the lab:**

1. Press **start the simulated daemons**. The badge reads `synchronised` after about 10 s.
2. Press **m05_wrong_ptp4l_domain**. The simulated ptp4l restarts on domain 37, while the
   grandmaster and phc2sys stay on 24.
3. On the wall, a CRITICAL incident appears within seconds, and its report within about a
   minute. The report names the wrong domain (37 instead of 24) as the cause, and cites
   the capture that found traffic on 24 and none on 37. The station is labelled
   **SIMULATED** on both pages and in the report.
4. Press **revert**. ptp4l goes back to 24. The incident is WARNING for a moment (`domainNumber is now 24, and was 37`), then turns RECOVERED within about a minute. On a real station it takes a few minutes.

**7. Cleaning up.**

```bash
./usecases/ptp-sync-rca/ptp-sync-rca-smo/deploy.sh --down        # SMO box; the namespace, its Secrets and the store volume stay
./usecases/ptp-sync-rca/ptp-sync-rca-vdu/deploy.sh --down        # vDU box; the evidence model and $NP_WORK stay
```

Then remove the key's line from the vDU box's `authorized_keys`.
`kubectl delete namespace ptp-sync-rca-smo` removes everything on the cluster, store
included. `docker compose --project-directory usecases/ptp-sync-rca/ptp-sync-rca-vdu --profile local-model down`
stops the evidence model.

### Without ssh (lab networks only)

When the pods can reach the vDU box directly, and it can reach the receiver's ClusterIP
(for example, when the vDU box is a cluster node), the demo runs without the tunnel. The
station's ports are then open on every interface of the vDU box, with no authentication.
Do this only on a lab network. Deploy the SMO first, because the vDU half needs the
receiver's address:

```bash
# SMO box
PTP_SIMULATION=true PTP_TUNNEL=false \
PTP_STATION_URL=http://<vdu box ip>:8081 PTP_SIM_URL=http://<vdu box ip>:8085 \
PTP_ANALYST_MODEL=<the RCA model's name in LiteLLM> \
  ./deploy-usecase.sh ptp-sync-rca --mode kubernetes
kubectl -n ptp-sync-rca-smo get svc ptp-sync-rca-smo-receiver -o jsonpath='{.spec.clusterIP}'

# vDU box
NP_SIMULATE=true NP_TO=http://<that ClusterIP>:8090 NP_SERVE_BIND=0.0.0.0 NP_SIM_BIND=0.0.0.0 \
  ./deploy-usecase.sh ptp-sync-rca --mode docker
```

Bind `0.0.0.0`, not one address. The tool server and the health checks reach the station
and the simulator on `127.0.0.1`. With a single address the tools measure nothing, and the
report has nothing to stand on.

---

## Configuration

Every setting, with its default and meaning, is in
[`config/ptp-sync-rca-smo.env`](config/ptp-sync-rca-smo.env); `deploy.sh` reads it as
defaults, and a value in the environment always wins.

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_BASE_URL` | in-cluster LiteLLM (`litellm.litellm:4000/v1`) | where the RCA model is called |
| `OPENAI_API_KEY` | LiteLLM master key (`litellm/litellm-master-key`) | its key, sent as a Bearer token; prefer a virtual key |
| `PTP_ANALYST_MODEL` | `MODEL_NAME` | the RCA model, for this use case alone |
| `PTP_ANALYST_URL` | `OPENAI_BASE_URL` | call the model directly, e.g. `http://<model>-kserve-workload-svc.<ns>.svc.cluster.local:8000` |
| `PTP_ANALYST_KEY` | `OPENAI_API_KEY` | key for `PTP_ANALYST_URL` |
| `PTP_TUNNEL` | `true` | the ssh tunnel pod |
| `PTP_STATION_SSH` | prompted | ssh target of the station; host, user, port and key come from `ssh -G` |
| `PTP_SSH_KEY` | from `ssh -G` | private key for the tunnel — use one made for it alone, it ends up in a Secret |
| `PTP_SSH_CONFIG` | `~/.ssh/config` | another ssh config file to resolve `PTP_STATION_SSH` with (host, port, user, key, and the `UserKnownHostsFile` its host key is read from) |
| `PTP_TUNNEL_REMOTE_PORT` | `8090` | the station's `--to` port on its box |
| `PTP_TUNNEL_GATEWAY` | `false` | also forward LiteLLM to the station, for its evidence agent |
| `PTP_TUNNEL_GATEWAY_PORT` | `4000` | the port it appears on, on the station's loopback |
| `PTP_TUNNEL_GATEWAY_TARGET` | host:port of `OPENAI_BASE_URL` | what that port reaches (plain HTTP) |
| `PTP_STATION_URL` | — | without a tunnel: the station's loopback as the pods reach it |
| `PTP_KB` | `pipeline/anomaly_notes` | knowledge base: a directory in the image, `erag:`, `none`, or a comma-separated mix |
| `ERAG_CONFIG` | — | `cluster_config.json` with a `rag` section (`mcp_url`, `oauth`); becomes a Secret |
| `PTP_STORE` | `analyst` | store directory on the volume; a new name starts an empty wall |
| `PTP_STORAGE_CLASS` / `PTP_STORE_SIZE` | cluster default / `5Gi` | the store volume |
| `PTP_MESH_MODE` | `ambient` | the namespace is always prepared for the platform (PSS `restricted`, `istio.io/dataplane-mode=ambient` — LiteLLM behind STRICT mTLS refuses callers outside the mesh); another value overrides that label |
| `PTP_LAB` | `false` | also deploy the watch-only flow visualiser |
| `PTP_SIMULATION` | `true` | the station is SIMULATED (see [Demo without a PTP station](#demo-without-a-ptp-station)); implies `PTP_LAB=true` |
| `PTP_SIM_PORT` | `8085` | the simulator's port on the station's loopback (its `NP_SIM_PORT`) |
| `PTP_SIM_URL` | — | without a tunnel: the simulator as the pods reach it |
| `PTP_INGRESS` | `false` | expose `/ingest` through an HTTPRoute on the platform gateway (`eg-gateway`, host `INGRESS_HOST`, default `ptp-sync-rca-smo.<CLUSTER_URL>`) — **unauthenticated** (the route opts out of the gateway's LiteLLM-key check), trusted networks only |
| `PATCH_LITELLM_AUTHZ` | `false` | `true` = add the namespace to LiteLLM's AuthorizationPolicy directly (temporary) |
| `REGISTRY`, `SKIP_BUILD`, `SMO_IMAGE`, `CONTAINER_TOOL` | — | image build and distribution |
| `PIPELINE_SRC` | `../ptp-sync-rca-vdu/src` | where the pipeline package the image is built from lives |

The same settings as Helm values: [`helm-chart/values.yaml`](helm-chart/values.yaml).

### The tunnel key

The tunnel's private key ends up in a Secret, so give it a key of its own and, on the
station, let that key do nothing but the tunnel's forwards — no shell, no other port:

```
# /root/.ssh/authorized_keys on the station
command="/usr/sbin/nologin",restrict,port-forwarding,permitlisten="8090",permitlisten="4000",permitopen="127.0.0.1:8081" ssh-ed25519 AAAA… ptp-sync-rca-tunnel
```

(`permitlisten="4000"` only with `PTP_TUNNEL_GATEWAY=true`; add `permitopen="127.0.0.1:8085"`
with `PTP_SIMULATION=true`.) `deploy.sh` checks the key by
authenticating, not by running a command, so a key restricted like this passes.

### The evidence model

The station's evidence agent runs its own model by default (`ptp-sync-rca-vdu`,
`NP_LOCAL_MODEL=true`), so evidence is gathered with a model even while the link to the SMO
is down. To use the platform's LiteLLM instead:

```bash
# here
PTP_TUNNEL_GATEWAY=true ./deploy-usecase.sh ptp-sync-rca --mode kubernetes
# on the station
NP_LOCAL_MODEL=false NP_EVIDENCE_LLM='<model>@http://127.0.0.1:4000/v1' NP_EVIDENCE_LLM_KEY=<key> \
  ./deploy-usecase.sh ptp-sync-rca --mode docker
```

While the tunnel is down the station then gathers deterministic evidence only.

---

## API Reference

Nothing authenticates: every port is a ClusterIP, and the cross-box link is the ssh tunnel.

### Receiver (`:8090`, `svc/ptp-sync-rca-smo-receiver`)

| Method | Path | |
|---|---|---|
| GET | `/health` | roles, contract version, code hash |
| POST | `/ingest` | one message `{"kind": "observation"\|"bundle"\|"report"\|"detail", "schema_version": …, "doc": …}` — what a station sends |
| GET | `/incidents` | incident ids, newest first |
| GET | `/incident/<id>` | observations, evidence bundles and reports of one incident |
| GET | `/flow?since=N` | the receiver's beats (for the lab) |

```bash
kubectl -n ptp-sync-rca-smo port-forward svc/ptp-sync-rca-smo-receiver 8090:8090 &
curl -s http://127.0.0.1:8090/health
curl -s http://127.0.0.1:8090/incidents
curl -s http://127.0.0.1:8090/incident/<id> | python3 -m json.tool
```

### Incident wall (`:8092`, `svc/ptp-sync-rca-smo-wall`)

`GET /` the wall, `GET /api/incidents`, `GET /api/incident/<id>`, `GET /api/detail`.
`POST /api/forget-all` deletes every incident of the store (guarded by a per-page token) —
which is why the wall is never exposed beyond a port-forward.

---

## Running Examples

`examples/example_client.py` ships a recorded incident to the receiver the way a station
does — `ptp4l` restarted on PTP domain 37 while the grandmaster and `phc2sys` stay on 24 —
waits for the RCA report and prints it:

```bash
kubectl -n ptp-sync-rca-smo port-forward svc/ptp-sync-rca-smo-receiver 8090:8090 &
python3 usecases/ptp-sync-rca/ptp-sync-rca-smo/examples/example_client.py http://127.0.0.1:8090
```

```
=== 4. Report (by gemma-4-26b-a4b-it@… + kb:files:anomaly_notes) ===
severity: detector critical, analyst critical
summary:  The station lost synchronization because phc2sys is unable to communicate with
          ptp4l following a ptp4l restart. The restart changed ptp4l's domain to 37 …
cause (high): ptp4l was restarted with a different domainNumber (37) than the one phc2sys
          was expecting (24), causing the phc2sys handshake to go unanswered.
```

Each run sends the incident under a fresh id. `examples/example_client.sh` is the same with
`curl`.

---

## Local Development

This half runs on Kubernetes only (`--mode docker` refuses, and points at
`ptp-sync-rca-vdu`). To render or check the chart without a cluster:

```bash
helm lint usecases/ptp-sync-rca/ptp-sync-rca-smo/helm-chart --set analyst.model=x
helm template t usecases/ptp-sync-rca/ptp-sync-rca-smo/helm-chart --set analyst.model=x \
  --set tunnel.enabled=true --set tunnel.sshSecret=s --set tunnel.host=h
```

The pipeline itself is standard-library Python; the analyst runs by hand against a store:

```bash
cd usecases/ptp-sync-rca/ptp-sync-rca-vdu/src
python3 -m pipeline analyze --store /path/to/store --print-report
python3 -m pipeline --help
```

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Records pile up in the station's spool | the receiver is not reachable from it: the tunnel pod is down (`kubectl -n ptp-sync-rca-smo logs deploy/ptp-sync-rca-smo-tunnel`) or holds another remote port. Two tunnels to the same station race for port 8090 — run one SMO per station. |
| The tunnel pod is not Ready | it is Ready only while the ssh session is up: check that the station is up, that sshd accepts the key in Secret `ptp-sync-rca-smo-ssh`, and that the host key in it is current. |
| Reports say "No analyst model answered" | `PTP_ANALYST_MODEL` is not served at the URL, or the pod cannot reach it. `./deploy.sh --status` asks the model from inside the receiver pod. |
| Reports are thinner than expected, the receiver logs a 413 | a gateway in front of the model caps request bodies (the reference cluster's AI gateway refused anything over 32 KiB; an RCA prompt is 10–18 k tokens). The client shrinks the prompt to fit, leaving measurements out; set `PTP_ANALYST_URL` to the model's own Service. |
| `model: FAIL … Connection reset` / `RBAC: access denied` from the pod | LiteLLM sits behind STRICT mTLS and admits only `litellm_allowed_namespaces`: check the namespace has `istio.io/dataplane-mode=ambient` and is in that list (`deploy.sh` warns; `PATCH_LITELLM_AUTHZ=true` patches it temporarily). |
| Pods in `ErrImagePull` | the image is on the build node only: set `REGISTRY`, or pin the pods with `nodeSelector`. |
| Reports never cite Enterprise RAG | `PTP_KB` lacks `erag:` or `ERAG_CONFIG` was not given; `erag:` fails soft by design. |
| The station's evidence agent gets no answer from `127.0.0.1:4000` | `PTP_TUNNEL_GATEWAY=true` was not set, or the gateway is HTTPS (only plain HTTP is forwarded) — set `PTP_TUNNEL_GATEWAY_TARGET` to an HTTP endpoint. |
