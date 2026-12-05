# Agent optimizer v1

Agent optimizer v1 improves an agent's **harness**: its system prompt and the descriptions of its tools. The model,
the code and the tools stay the same. It works with two blueprints of this repository:
[banking-assistant](../../usecases/banking-assistant/) and
[customer-support-agent](../../usecases/customer-support-agent/).

There are three steps:

1. **Search**, on a GPU machine. The blueprint runs as plain local processes. A reflection model reads the
   agent's failed conversations and proposes new harness text. Each proposal is scored on a frozen task set.
2. **Select** one harness across a few search seeds, by a fixed rule.
3. **Measure** on an Intel® Agent Toolkit cluster. A driver Job runs the default harness and the selected
   harnesses as evaluation slots, which are Helm releases of the blueprint, on held out test tasks. It then
   reports the pass rate and the solved tasks per hour.

The two blueprint folders are not changed. What the optimizer adds to a blueprint (loading a harness file and an
evaluation mode) lives in `overlay/` of this folder. `python -m agent_optimizer.overlay` copies a blueprint and
applies the overlay; the search, the driver image and the slots all run that copy. The output is one harness file,
which you deploy with the overlay's chart value `harness.configMap`. When the value is empty, the agent runs as
shipped.

## Results

These are measured on a Xeon CPU cluster with Toolkit Manager 1.2. The actor model is
`Qwen/Qwen3-4B-Instruct-2507` on vLLM (CPU). Memory, tracing and the LiteLLM response cache are off. Each run uses
14 held out test tasks with 20 trials per task, at concurrency 4 and 16. Pass rates are pooled over both levels (560
rollouts per harness).

| Blueprint | Default harness | Deployed optimized harness | Change |
|---|---|---|---|
| banking-assistant | 54.1% | 62.7% | +8.6 pts |
| customer-support-agent | 48.8% | 55.0% | +6.3 pts |

The optimized harnesses make more tool calls per task on average: from 1.82 to 1.99 for banking-assistant, and from
1.95 to 2.27 for customer-support-agent. Solved tasks per hour were 9 to 12% lower for banking-assistant and 7 to 9%
lower for customer-support-agent.

The table compares the default with one deployed harness per blueprint. For banking-assistant, the deployed harness
was chosen from the picks of 3 search seeds by the selection rule below. The customer-support-agent result is a
calibration measurement of two seed picks, so a mean across three seeds is not available. Those picks were chosen
after additional validation trials: the top 3 candidates of each seed were scored again on val with fresh tool id
seeds.

The harnesses in `agent_optimizer/banking/artifacts/` and `agent_optimizer/csa/artifacts/` come from an earlier
version of this search, with the same engine and settings (budget 800 evaluations, reflection model
`Qwen/Qwen3.6-35B-A3B`). `PROVENANCE.json` in each directory records how they were chosen.

## How it works

- **Overlay.** `overlay/<blueprint>/` holds the files the optimizer adds to the blueprint or replaces in it, and
  `BASE.json` records the sha256 of every blueprint file it replaces. If the blueprint has changed since, the
  overlay is refused until it is brought up to date, so it never runs on top of a different blueprint.
- **Harness file.** JSON with `schema: "agent-optimizer-harness/1"`, the `blueprint` it is for, and only the
  `fields` that differ from the shipped default:
  - banking-assistant: `instructions` and `tool_docs`;
  - customer-support-agent: `policy` and `tool_docs`.

  The overlaid blueprint loads it from `HARNESS_PATH`. It logs a `harness_attestation` line with the hash of what it
  actually runs, and the optimizer checks that hash before it counts any result.
- **Evaluation mode** (chart value `evaluation.enabled`, off by default). It adds a small control listener inside
  the pod. The driver uses it to reset the demo data to a fixed fixture before each task, run the task, read the
  end state and check the result. Evaluation mode requires memory to be off.
- **Tasks.** The tasks are fixed in `agent_optimizer/banking/` and `agent_optimizer/csa/`: tasks, train / val / test
  splits, fixture and checker. The search uses only train and val. The measure uses only test.
- **Selection rule.**
  - Per seed: a harness is eligible only if it scores above the seed's default on val. The pick is the best val
    score, then fewer agent tool calls, then the shorter harness. If no harness is eligible, the pick is the
    default.
  - Across seeds: the same order, applied to the seeds' picks.

## Requirements

- Search: a Linux machine with GPUs for the two models, Python 3.12, and the blueprint's own requirements
  (`usecases/<blueprint>/src/requirements*.txt`) plus `requirements.txt` of this directory.
- Measure: an Intel® Agent Toolkit cluster (see the [repository README](../../README.md)), `kubectl`, `helm`, and
  `nerdctl` or `docker` to build the driver image.

## 1. Search (local)

Start the actor model and the reflection model as servers with an OpenAI compatible API. For example, with vLLM:

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --enable-auto-tool-choice --tool-call-parser hermes
vllm serve Qwen/Qwen3.6-35B-A3B --port 8001
```

Install the requirements and run one search per seed. The configs in `configs/` point at those two ports. In all
commands below, `REPO` is your checkout of this repository.

```bash
cd "$REPO/usecases/agent-optimizer"
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt \
  -r ../../usecases/banking-assistant/src/requirements.txt \
  -r ../../usecases/banking-assistant/src/requirements-mcp.txt
for s in 0 1 2; do
  python -m agent_optimizer.cli optimize configs/bank-optimize.json --run-id bank-s$s --seed $s
done
```

What each search run does:

- It starts `slots` local copies of the blueprint (4 by default), each on free localhost ports with its own data
  directory.
- It writes everything under `runs/<run id>/`: `config.json`, the evaluations, the records, `candidates.json`,
  `result.json` and `pick.json`.
- A run that finishes writes `COMPLETE`. A run that stops writes `STATUS.json` with the first cause.
- API keys are read from the environment variables named in the config (`api_key_env`) and are never written to
  disk.

For customer-support-agent, use `configs/csa-optimize.json` and that blueprint's `requirements.txt`.

## 2. Select

```bash
cd "$REPO/usecases/agent-optimizer"
python -m agent_optimizer.cli select runs/bank-s0 runs/bank-s1 runs/bank-s2 --out bank-harness.json
```

This writes the chosen harness file. If no seed beat its default, it writes `{"default": true}`: keep the
blueprint's default (step 4). The runs must come from the same experiment (blueprint, source, tasks, models, budget
and settings), with one run per seed.

## 3. Measure on the cluster

All commands run in one evaluation namespace (`NS` below). Before you start, turn off the LiteLLM response cache
(Toolkit Manager setting `litellm_cache_enabled: false`). With the cache on, repeated trials replay the first
answer, so the trials are not independent and solved tasks per hour are too high.

1. **Fixtures.** Create the fixture ConfigMaps:

   ```bash
   cd "$REPO/usecases/agent-optimizer"
   kubectl -n "$NS" create configmap bank-fixture --from-file=fixture.json=agent_optimizer/banking/fixture.json
   kubectl -n "$NS" create configmap csa-fixture --from-file=fixture.db.gz=agent_optimizer/csa/fixture.db.gz
   ```

2. **Slots.** Prepare each blueprint with the overlay, then install the slots with the prepared `deploy.sh`. The
   overlay adds `RELEASE_NAME`, `HTTPROUTE_ENABLED`, `VALUES_FILE` and, for banking, `TRACING_ENABLED` to it.
   Give the images their own names so they do not replace the blueprint's images. Install 16 releases,
   `bank-s01` ... `bank-s16`; the measure configs name them.

   ```bash
   cd "$REPO/usecases/agent-optimizer"
   python -m agent_optimizer.overlay banking-assistant --out /tmp/ao-bank
   python -m agent_optimizer.overlay customer-support-agent --out /tmp/ao-csa
   ```

   ```yaml
   # bank-slot.yaml
   strategy: Recreate
   agent: {enableMemory: "false"}
   evaluation: {enabled: true, fixtureConfigMap: bank-fixture}
   ```

   ```bash
   AGENT_IMAGE=banking-assistant-optimizer:1 MCP_IMAGE=banking-mcp-optimizer:1 NAMESPACE="$NS" \
     RELEASE_NAME=bank-s01 HTTPROUTE_ENABLED=false TRACING_ENABLED=false VALUES_FILE="$PWD/bank-slot.yaml" \
     /tmp/ao-bank/usecases/banking-assistant/deploy.sh
   ```

   For customer-support-agent, memory is set by `MEMORY_ENABLED` (the script's `--set` wins over the values file):

   ```yaml
   # csa-slot.yaml
   strategy: Recreate
   agent: {parallel: {executor: "local"}}
   evaluation: {enabled: true, fixtureConfigMap: csa-fixture}
   ```

   ```bash
   AGENT_IMAGE=customer-support-agent-optimizer:1 NAMESPACE="$NS" RELEASE_NAME=csa-s01 HTTPROUTE_ENABLED=false \
     MEMORY_ENABLED=false VALUES_FILE="$PWD/csa-slot.yaml" /tmp/ao-csa/usecases/customer-support-agent/deploy.sh
   ```

   Install releases `csa-s01` ... `csa-s16`. The first slot builds the images; add `SKIP_BUILD=true` for the
   others. Run each command with the same environment as a normal deploy of the blueprint (see its README). The
   namespace must be allowed to call LiteLLM. All banking slots must use the same `DEVUI_AUTH_TOKEN`. Do not run
   `deploy.sh` on a slot again during a measure.

   Check the slots before a timed run: every banking pod logs `Langfuse not configured`, and every slot's chart
   values have memory off (`helm -n "$NS" get values <release>`).

3. **Driver image.** Build it from the repository root and make it available to the cluster:

   ```bash
   cd "$REPO"
   nerdctl --namespace k8s.io build -f usecases/agent-optimizer/deploy/Dockerfile -t agent-optimizer-driver:1 .
   ```

4. **RBAC, results volume and token.** Apply them in the namespace:

   ```bash
   cd "$REPO/usecases/agent-optimizer"
   kubectl -n "$NS" apply -f deploy/driver-rbac.yaml -f deploy/results-pvc.yaml
   kubectl -n "$NS" create secret generic agent-optimizer-devui --from-literal=DEVUI_AUTH_TOKEN=<banking slot token>
   ```

5. **Driver Jobs.** Run one Job per step from `deploy/driver-job.yaml`. Set the run id, the image tag and the
   args:
   - `deploy configs/bank-measure.json --arm default --releases bank-s01,bank-s02` is a short smoke check.
   - `measure configs/bank-measure.json --run-id <id>` runs the measure.
   - `report /results/<id> configs/bank-report.json` writes the report.

   The arms of a measure config are the harness files in `agent_optimizer/<bp>/artifacts/`. To measure your own
   harness, add your harness file to the image and list it as an arm.

## 4. Deploy the harness

If `select` wrote `{"default": true}`, no harness is deployed. A release without a harness needs no action. A
release that already runs an earlier harness must be cleared: deploy it again with `harness: {configMap: ""}` (the
rollback below). Never mount the `{"default": true}` marker as a harness file. Otherwise deploy the
prepared blueprint (prepared in step 3, item 2; run `python -m agent_optimizer.overlay banking-assistant --out
/tmp/ao-bank` again if `/tmp/ao-bank` is gone) with the harness file in an immutable ConfigMap:

```bash
cd "$REPO/usecases/agent-optimizer"
kubectl -n banking-assistant create configmap bank-harness-1 --from-file=harness.json=bank-harness.json
kubectl -n banking-assistant patch configmap bank-harness-1 -p '{"immutable": true}'
printf 'harness: {configMap: bank-harness-1}\n' > bank-harness-values.yaml
AGENT_IMAGE=banking-assistant-optimizer:1 MCP_IMAGE=banking-mcp-optimizer:1 \
  VALUES_FILE="$PWD/bank-harness-values.yaml" /tmp/ao-bank/usecases/banking-assistant/deploy.sh
```

To roll back, deploy again with `harness: {configMap: ""}`, or deploy the blueprint itself. For a new harness,
create a new ConfigMap name; immutable ConfigMaps are never edited.

## Tests

The tests run offline. They use a scripted fake model and need no cluster or GPU. Run them from this directory
with a Python that has the requirements above:

```bash
cd "$REPO/usecases/agent-optimizer"
for t in tests/test_*.py; do python -B "$t" || exit "$?"; done
```

`tests/test_charts.py` needs `helm`.

## Layout

```
agent_optimizer/
  cli.py                     optimize / select / deploy / measure / report
  optimize.py, search.py     the search loop and the selection rule
  harness.py, expected.py    harness candidates and the identity a slot must attest
  local.py                   local slots (search)
  overlay.py                 prepares a blueprint with the overlay
  cluster.py, kube.py        evaluation slots on Kubernetes (measure)
  measure.py, report.py      the measure step and its report
  bank_rollout.py, csa_rollout.py, control.py, devui.py, transport.py, record.py
  banking/, csa/             tasks, splits, fixture, checker, measured harnesses
overlay/                     the files added to or replaced in each blueprint, BASE.json
configs/                     search configs
deploy/                      driver image, Job, RBAC, results volume, measure / report configs
tests/
```
