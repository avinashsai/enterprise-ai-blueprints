# PTP Sync RCA — vDU half (`ptp-sync-rca-vdu`)

Root-cause reports for PTP-synchronised RAN base stations. A base station's PTP logs go in;
a report an engineer can act on comes out: what broke, when, what was measured about it,
what to check next — and, explicitly, what could **not** be measured.

The pipeline has two halves, two directories of the one use case [`ptp-sync-rca`](../), each
deployed where it has to run. `./deploy-usecase.sh ptp-sync-rca --mode <mode>` picks the half:

| Directory | Half | Mode | Where |
|---|---|---|---|
| **`ptp-sync-rca-vdu`** (this one) | vDU / base station | `--mode docker` only | on the station, next to `ptp4l` / `phc2sys` |
| [`ptp-sync-rca-smo`](../ptp-sync-rca-smo/) | SMO | `--mode kubernetes` only | the Intel® Agent Toolkit cluster (Toolkit Manager 1.2) |

This half detects and gathers evidence; it never diagnoses. The cause is written on the SMO.

> **Simulation is the default.** As shipped, this half deploys with `NP_SIMULATE=true`, on any
> Linux box with Docker. A simulated station takes the place of `ptp4l`/`phc2sys`, the NIC
> and the grandmaster, and the SMO's lab starts its daemons and injects a fault. Every other
> stage runs as it does on a real station. See [Demo without a PTP station](#demo-without-a-ptp-station).
> On a **real** base station, set `NP_SIMULATE=false`, as in [Quick Start](#quick-start).

---

## Overview

```
 vDU / BASE STATION  (ptp-sync-rca-vdu, docker)       SMO  (ptp-sync-rca-smo, Kubernetes)
┌───────────────────────────────────┐               ┌──────────────────────────────────┐
│ ptp4l / phc2sys logs              │               │ receiver     store + RCA analyst │
│   │ np-feed  ◄── np-dpll (DPLLs)  │  Observation  │                                   │
│   ▼                               │  + Evidence   │                                   │
│ np-station   detect → plan        │ ────────────> │                                   │
│                 → evidence agent  │   (ssh -R)    │                                   │
│ np-tools     read-only checks     │               │                                   │
│ vllm-evidence gemma-4-E4B-it      │ <──────────── │ wall, lab                         │
│   (or the gateway, ssh -R)        │  loopback:    │ tunnel       the one ssh session   │
│                                   │  ask / detail │                                   │
└───────────────────────────────────┘               └──────────────────────────────────┘
```

Containers on the station, all on the host network, all listening on **loopback only**:

- **np-feed** — `tail -F` of the daemons' logs, and of np-dpll's, into one merged feed.
- **np-dpll** — the station's DPLLs as a log: one line per change of a DPLL's lock
  status or of an input pin's state, priority or direction (`dpll monitor`, plus a
  `dpll device/pin show` snapshot and heartbeat every minute), on the daemons' clock.
  A DPLL that loses its input under a servo still in budget changes no daemon line, so
  without it the detector cannot see it. Phase-offset notifications (about one a second)
  are dropped. Root with `CAP_NET_ADMIN` only; it subscribes and lists, never sets.
- **np-station** — the **detector**: deterministic rules grade the daemons' own log lines
  against a station profile and open incidents; it never guesses a cause. For each record,
  the **evidence agent** — a small model — picks, within a fixed allowlist, which
  diagnostics to run. The record and its evidence are shipped to `127.0.0.1:8090`, which is
  the SMO tunnel's `-R`; while it is absent they wait in a spool and are re-delivered. The
  analyst's follow-up questions arrive on `127.0.0.1:8081` (the tunnel's `-L`).
  Every record's evidence also carries, first and outside the evidence limit,
  `ptp_driver_inventory`: the running kernel, the PTP NIC and DPLL driver modules (`ice`,
  `i40e`, `igc`, `igb`, `ixgbe`, `zl3073x*`, `ptp_ocp`: version, in-tree or out-of-tree),
  and per incident port the NVM, DDP package, netlist and PHC, plus the DPLL chip's own
  firmware, read through `devlink`. Every report shows it under *Station drivers and
  firmware*.
- **np-tools** — the read-only diagnostics over MCP (`tcpdump`, `pmc`, `dmesg`, `ethtool`,
  `dpll`, process and scheduler state…). Nothing on the station is changed, and a tool can
  only be pointed at a device the profile names. The one privileged container: host pid
  namespace, `/run`, `CAP_SYSLOG`, `CAP_NET_ADMIN`/`NET_RAW`, `CAP_SYS_PTRACE`.
- **vllm-evidence** — the evidence model, `google/gemma-4-E4B-it` on vLLM's CPU image
  (default; see [The evidence model](#the-evidence-model)).

Nothing here starts, stops or reconfigures `ptp4l` / `phc2sys`. The pipeline package in
[`src/pipeline/`](src/pipeline/) is the one copy both halves are built from; the SMO half
builds its image from it too.

---

## Prerequisites

- A Linux base station with `ptp4l` and `phc2sys` (linuxptp) running and writing their logs
  to files in one directory — or, for the [demo](#demo-without-a-ptp-station), any Linux box.
- Docker Engine 24+ with Compose v2, run as root (the tool server reads the host's
  processes, `/run` sockets and kernel log).
- `sshd` accepting the SMO tunnel's key — the SMO half connects here; nothing here connects out.
- For the local evidence model: ~32 GB RAM (weights + a 20 GB KV cache), 16 CPU cores, and
  the `google/gemma-4-E4B-it` weights in the Hugging Face cache (or a way to download them).
- A **station profile** describing this station — see [The station profile](#the-station-profile).

---

## Quick Start

Clone this repository on the base station first. This half uses only `deploy-usecase.sh`,
`scripts/`, `usecases/ptp-sync-rca/deploy.sh` and `usecases/ptp-sync-rca/ptp-sync-rca-vdu/` from it. Run the commands from the repository
root:

```bash
# on the base station (simulation is the default: turn it off)
export NP_SIMULATE=false
export NP_PTP4L_LOG=/var/log/ptp/ptp4l.log NP_PHC2SYS_LOG=/var/log/ptp/phc2sys.log
export NP_PROFILE_FILE=/etc/ptp-sync-rca/my-station.json
./deploy-usecase.sh ptp-sync-rca --mode docker

./usecases/ptp-sync-rca/deploy.sh --mode docker --status   # what runs, what answers
python3 usecases/ptp-sync-rca/ptp-sync-rca-vdu/examples/example_client.py
```

Then deploy [ptp-sync-rca-smo](../ptp-sync-rca-smo/) with `PTP_STATION_SSH` pointing here;
order does not matter. `deploy.sh --down` removes the pipeline containers and keeps the
evidence model (it takes minutes to load) and `$NP_WORK`.

---

## Demo without a PTP station

No base station? `NP_SIMULATE=true`, the default, deploys this half on any Linux box with Docker, with a
**simulated station** in place of `ptp4l`, `phc2sys`, the NIC, its DPLLs and the
grandmaster. The pipeline itself is deployed as it is on a real station, and nothing
on the box is read or changed:

**Doing it for the first time?** Follow
[the step-by-step guide in the SMO README](../ptp-sync-rca-smo/README.md#step-by-step-the-first-time).
It covers the tunnel key, both deploys, what each status block should say, the lab, and the
clean-up. In short:

```bash
# on the vDU box (no PTP needed)
NP_SIMULATE=true ./deploy-usecase.sh ptp-sync-rca --mode docker
#   less than ~32 GB RAM / 16 cores for the local evidence model? add NP_LOCAL_MODEL=false NP_EVIDENCE_LLM=

# on the SMO side
PTP_SIMULATION=true PTP_STATION_SSH=root@<this box> PTP_SSH_KEY=<tunnel key> \
  ./deploy-usecase.sh ptp-sync-rca --mode kubernetes
kubectl -n ptp-sync-rca-smo port-forward svc/ptp-sync-rca-smo-lab 8084:8084   # → http://127.0.0.1:8084
```

In the lab, press **start the simulated daemons**. The simulated ptp4l locks within about
10 s, and once the badge reads `synchronised`, press **m05_wrong_ptp4l_domain**. The
simulated ptp4l restarts on domain 37 while the grandmaster and phc2sys stay on 24. What
follows is the pipeline as it runs on a real station:

1. The detector opens a CRITICAL incident from the simulated logs.
2. The evidence agent runs its tools. Their commands (`tcpdump`, `pmc`, `ethtool`,
   `dpll`, `devlink`…) are answered from the simulated station.
3. The record is shipped through the tunnel.
4. The analyst writes the report. Any further measurement it asks for goes back through
   the tunnel to the same simulated station.

Press **revert** to restart ptp4l on 24 and watch the incident close.

What changes with `NP_SIMULATE=true`:

- **np-sim** (compose profile `simulate`) takes np-dpll's place. It writes the simulated
  daemons' logs under `$NP_WORK/sim`, which np-feed tails, and answers np-tools' commands
  on `127.0.0.1:${NP_SIM_PORT}` (8085). The SMO lab's presses arrive there through the
  tunnel's second `-L`.
- **np-tools** answers every command from np-sim (`--sim`) instead of running it here.
- **The profile** is `NP_SIM_PROFILE_FILE`
  ([`sim-station.json`](src/pipeline/du_profiles/sim-station.json)), and `NP_FLOW` is
  on.
- **Every record is labelled.** It carries the profile id `simulated/…`, and the wall and
  every report label it **SIMULATED**.

The evidence model is deployed as usual (`NP_LOCAL_MODEL`). The model and every stage
after the logs are real; only the station is simulated, in
[`src/pipeline/sim/`](src/pipeline/sim/). The simulator offers m05 for now.

---

## Configuration

Every setting, with its default and meaning, is in
[`config/ptp-sync-rca-vdu.env`](config/ptp-sync-rca-vdu.env). `deploy.sh` reads it as
defaults — a value in the environment always wins — and writes what it resolved to
`config/ptp-sync-rca-vdu.generated.env` (git-ignored, mode 0600), which is what
`docker compose` is given.

| Variable | Default | Meaning |
|---|---|---|
| `NP_PTP4L_LOG`, `NP_PHC2SYS_LOG` | `/var/log/ptp/*.log` | the daemons' logs (one directory, mounted read-only) |
| `NP_PROFILE_FILE` | the reference station's | **the station profile** (below) |
| `NP_WORK` | `/var/lib/ptp-sync-rca` | store, spool and merged feed on the host |
| `NP_TO` | `http://127.0.0.1:8090` | where records are shipped (the tunnel's `-R`) |
| `NP_SERVE_PORT` | `8081` | the evidence loopback (the tunnel's `-L` reaches it) |
| `NP_TOOLS_PORT` | `8083` | the tool server (MCP) |
| `NP_LOCAL_MODEL` | `true` | run the evidence model on this box (`vllm-evidence`); a model already answering on `NP_MODEL_PORT` is used instead |
| `NP_EVIDENCE_LLM` | `google/gemma-4-E4B-it@http://127.0.0.1:8002` | the evidence model, `MODEL@URL`; empty = deterministic evidence only |
| `NP_EVIDENCE_LLM_KEY` | — | its key, if it needs one (the gateway does) |
| `NP_VLLM_IMAGE` | `vllm/vllm-openai-cpu:v0.31.0-x86_64` | the vLLM CPU image of the local model |
| `NP_MODEL_CPUS` | `0-15` | cores vLLM binds to — keep them off the cores `ptp4l`/`phc2sys` use |
| `NP_HF_CACHE`, `NP_MODEL_PROXY`, `HF_TOKEN` | — | where the weights are, and how to fetch them |
| `NP_HOST_BIN` | `/usr/sbin/dpll /usr/local/sbin/pmc` | station-built binaries mounted into the tool server |
| `NP_FLOW` | `false` | publish the station's beats for the SMO's lab |
| `NP_SIMULATE` | `true` | a simulated station instead of the daemons (see [Demo without a PTP station](#demo-without-a-ptp-station)) |
| `NP_SIM_PORT` | `8085` | the simulator's port on loopback (the SMO lab reaches it through the tunnel's `-L`) |
| `NP_SIM_PROFILE_FILE` | `sim-station.json` | the simulated station's profile |
| `NP_SIM_AUTOSTART` | `false` | start the simulated daemons at once instead of on the lab's press |
| `SKIP_BUILD`, `NP_IMAGE` | — | use a pre-built image |

### The evidence model

**Local, by default.** `NP_LOCAL_MODEL=true` runs `vllm-evidence` on this box, so evidence is
gathered with a model even while the link to the SMO is down — a station's records are
spooled then, not lost, and their evidence is as good as when the link is up.

**The platform's LiteLLM, optionally.** The station usually reaches nothing but the SMO's ssh
tunnel, so the gateway comes through it: deploy the SMO half
(`./deploy-usecase.sh ptp-sync-rca --mode kubernetes`) with `PTP_TUNNEL_GATEWAY=true` (its tunnel then forwards `127.0.0.1:4000` here to the gateway),
and here:

```bash
NP_LOCAL_MODEL=false \
NP_EVIDENCE_LLM='<model registered in LiteLLM>@http://127.0.0.1:4000/v1' \
NP_EVIDENCE_LLM_KEY=<LiteLLM key> \
  ./deploy-usecase.sh ptp-sync-rca --mode docker
```

While the tunnel is down the station then gathers deterministic evidence only, and each
bundle's `agent` field says the model did not answer. `NP_EVIDENCE_LLM=` (empty) means
deterministic evidence always.

### The station profile

The profile is the one file that cannot be derived: the station's name, its PTP daemons and
how they log, the monitored interfaces and their PCI addresses, the expected Sync/Announce
rates and the offset budgets. Every report quotes it as a limit, and the tool server takes
its **scope ceiling** from it.

The shipped [`src/pipeline/du_profiles/ptp-gnrd.json`](src/pipeline/du_profiles/ptp-gnrd.json)
describes the reference station, with a comment on where each number was read from. Copy
it, replace every value with what you read off your own station, and point
`NP_PROFILE_FILE` at the copy. The fields and their defaults are the `Profile` and
`DetectorProfile` classes in [`src/pipeline/detect/profile.py`](src/pipeline/detect/profile.py),
and the rules that use them are in [`src/pipeline/detect/rules.py`](src/pipeline/detect/rules.py).

---

## API Reference

All on loopback; nothing authenticates. The SMO reaches the station's loopback through the
tunnel's `-L`.

### Station (`127.0.0.1:8081`)

| Method | Path | |
|---|---|---|
| GET | `/health` | roles, contract version, code hash |
| POST | `/evidence` | `{"incident_id": …, "requests": [...]}` — the analyst's follow-up measurements |
| GET | `/detail?incident_id=…&ref=…` | the full output of one measurement (text) |
| GET | `/flow?since=N` | the station's beats, with `NP_FLOW=true` |

### Tool server (`127.0.0.1:8083`)

`GET /health`, and MCP on `POST /mcp` (`initialize`, `tools/list`, `tools/call`) — so an
operator or another agent can run the same read-only diagnostics:

```bash
curl -s --noproxy '*' -X POST http://127.0.0.1:8083/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

---

## Running Examples

On the station, after `deploy.sh`:

```bash
python3 usecases/ptp-sync-rca/ptp-sync-rca-vdu/examples/example_client.py   # health, tools/list, one measurement
bash    usecases/ptp-sync-rca/ptp-sync-rca-vdu/examples/example_client.sh    # the same with curl
```

`example_client.py` lists every tool with the devices this station's profile allows it,
then runs `host_load` — whether the CPUs let the PTP daemons run — exactly as the evidence
agent asks for it (`--tool NAME` for another tool without required arguments).

---

## Local Development

`docker-compose.yml` can be run by hand with the committed defaults:

```bash
cd usecases/ptp-sync-rca/ptp-sync-rca-vdu
docker compose --env-file config/ptp-sync-rca-vdu.env --profile local-model up -d --build
docker compose --env-file config/ptp-sync-rca-vdu.env logs -f np-station
```

The detector runs without Docker or a station against any linuxptp log:

```bash
cd usecases/ptp-sync-rca/ptp-sync-rca-vdu/src
python3 -m pipeline detect --log /var/log/ptp/ptp4l.log --profile pipeline/du_profiles/ptp-gnrd.json --json
python3 -m pipeline --help
```

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `No daemon log at …` | the box is not running `ptp4l`/`phc2sys`, or they log elsewhere: set `NP_PTP4L_LOG` / `NP_PHC2SYS_LOG`. On `deploy-usecase.sh --all` such a box is skipped. For a demo on a box with no PTP, `NP_SIMULATE=true`. |
| The lab's simulator bar says it does not answer | np-sim is not up (`docker compose logs np-sim`), or the SMO tunnel was deployed without `PTP_SIMULATION=true`, so there is no `-L` to `127.0.0.1:8085`. |
| `Port 8081 is in use by something this deployment did not start` | an earlier deployment of the pipeline holds it; stop that one first. |
| Records pile up in `$NP_WORK/spool` | nothing answers on `NP_TO`: the SMO tunnel is not connected (`kubectl -n ptp-sync-rca-smo logs deploy/ptp-sync-rca-smo-tunnel`). They are re-delivered once it is. |
| `Something already serves /v1/models on :8002` | a model started by hand holds the port; it is used as the evidence model. Stop it to let `vllm-evidence` take over. |
| A bundle's `agent` field says `no answer within … s` | the evidence model does not answer yet (a CPU load takes minutes: `docker compose logs vllm-evidence`), or — with the gateway — the tunnel is down. |
| Every tool says it had to fall back to a default PTP domain | the station seeds the PTP domain from the configuration the daemons print when they start; logs that no longer hold those lines give it nothing — keep the daemons' start in their log. |
| A tool is DENIED for a device | the device is not in the profile: the scope ceiling is the profile's `interfaces` / `pci_addresses` / processes. |
