# PTP Sync RCA (`ptp-sync-rca`)

Root-cause reports for PTP-synchronised RAN base stations. A base station's PTP logs go in,
and a report an engineer can act on comes out: what broke, when, what was measured about
it, what to check next, and, explicitly, what could **not** be measured.

The pipeline has two halves, each deployed where it has to run, and each with the one mode
it runs in:

| Half | Directory | Mode | Where |
|---|---|---|---|
| **SMO**: receiver + RCA analyst, incident wall, ssh tunnel, lab | [`ptp-sync-rca-smo/`](ptp-sync-rca-smo/) | `--mode kubernetes` | the Intel® Agent Toolkit cluster, namespace `ptp-sync-rca-smo` |
| **vDU**: detector, read-only diagnostics, evidence model | [`ptp-sync-rca-vdu/`](ptp-sync-rca-vdu/) | `--mode docker` | on the base station, next to `ptp4l` / `phc2sys` |

```bash
./deploy-usecase.sh ptp-sync-rca --mode kubernetes   # the SMO half, from a box whose kubectl reaches the cluster
./deploy-usecase.sh ptp-sync-rca --mode docker       # the vDU half, on the box it runs on
```

**Simulation is the default.** As shipped, both halves run against a **simulated** station,
so no PTP hardware is needed, and the SMO's lab has buttons to start it and inject a fault.
For a real base station, set `PTP_SIMULATION=false` (SMO) and `NP_SIMULATE=false` (vDU).

- First time? Follow the
  [step-by-step guide](ptp-sync-rca-smo/README.md#step-by-step-the-first-time). It covers
  the tunnel key, both deploys, what each status block should say, the lab, and cleaning up.
- Settings: [`ptp-sync-rca-smo/config/ptp-sync-rca-smo.env`](ptp-sync-rca-smo/config/ptp-sync-rca-smo.env)
  and [`ptp-sync-rca-vdu/config/ptp-sync-rca-vdu.env`](ptp-sync-rca-vdu/config/ptp-sync-rca-vdu.env).
  Each holds every setting with its default; a value in the environment wins.
- Each half's details (configuration, API, troubleshooting) are in its own README.

`./deploy.sh` here does the same as the root dispatcher: `--mode` picks the half, and every
other option goes to that half's `deploy.sh`, for example
`./usecases/ptp-sync-rca/deploy.sh --mode kubernetes --status` or `--mode docker --down`.
