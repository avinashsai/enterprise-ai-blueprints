# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# The measurement driver image (deploy / measure / report on a Kubernetes cluster). Build from the repository root:
#   docker build -f usecases/agent-optimizer/deploy/Dockerfile -t agent-optimizer-driver:<tag> .
# The driver itself uses the Python standard library only; it does not contain the search. Each blueprint is copied
# with the agent optimizer overlay applied (agent_optimizer/overlay.py) and gets its own virtual environment: the
# driver runs the blueprint's own code there to compute the harness identity a slot must report. SOURCE.json is the
# content manifest of the copied source (source_manifest.py); the measure records its tree hash.
FROM python:3.12-slim
RUN groupadd -r -g 10001 driver && useradd -r -u 10001 -g driver -d /opt/agent-optimizer driver
COPY usecases/banking-assistant /opt/repo/usecases/banking-assistant
COPY usecases/customer-support-agent /opt/repo/usecases/customer-support-agent
COPY scripts /opt/repo/scripts
COPY usecases/agent-optimizer/agent_optimizer /opt/repo/usecases/agent-optimizer/agent_optimizer
COPY usecases/agent-optimizer/overlay /opt/repo/usecases/agent-optimizer/overlay
RUN cd /opt/repo/usecases/agent-optimizer \
 && python -B -m agent_optimizer.overlay banking-assistant --out /tmp/bank \
 && python -B -m agent_optimizer.overlay customer-support-agent --out /tmp/csa \
 && mkdir -p /opt/blueprints/banking-assistant /opt/blueprints/customer-support-agent \
 && mv /tmp/bank/usecases/banking-assistant/src /opt/blueprints/banking-assistant/src \
 && mv /tmp/csa/usecases/customer-support-agent/src /opt/blueprints/customer-support-agent/src \
 && mv /opt/repo/usecases/agent-optimizer /opt/agent-optimizer \
 && rm -rf /tmp/bank /tmp/csa /opt/repo
RUN python -m venv /opt/venv-bank \
 && /opt/venv-bank/bin/pip install --no-cache-dir -r /opt/blueprints/banking-assistant/src/requirements.txt \
      -r /opt/blueprints/banking-assistant/src/requirements-mcp.txt \
 && python -m venv /opt/venv-csa \
 && /opt/venv-csa/bin/pip install --no-cache-dir -r /opt/blueprints/customer-support-agent/src/requirements.txt
COPY usecases/agent-optimizer/deploy/configs /opt/agent-optimizer/configs
COPY usecases/agent-optimizer/deploy/Dockerfile /opt/agent-optimizer/Dockerfile
RUN find /opt/blueprints /opt/agent-optimizer -name __pycache__ -prune -exec rm -rf {} + \
 && cd /opt/agent-optimizer && python -B -m agent_optimizer.source_manifest --out /opt/agent-optimizer/SOURCE.json \
      usecases/banking-assistant/src=/opt/blueprints/banking-assistant/src \
      usecases/customer-support-agent/src=/opt/blueprints/customer-support-agent/src \
      usecases/agent-optimizer/agent_optimizer=/opt/agent-optimizer/agent_optimizer \
      usecases/agent-optimizer/overlay=/opt/agent-optimizer/overlay \
      usecases/agent-optimizer/deploy/configs=/opt/agent-optimizer/configs \
      usecases/agent-optimizer/deploy/Dockerfile=/opt/agent-optimizer/Dockerfile
WORKDIR /opt/agent-optimizer
USER 10001
HEALTHCHECK NONE
ENTRYPOINT ["python", "-B", "-m", "agent_optimizer.cli"]
