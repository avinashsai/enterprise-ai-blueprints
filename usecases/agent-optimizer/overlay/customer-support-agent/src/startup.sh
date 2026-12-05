#!/usr/bin/env bash
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Evaluation slots (usecases/agent-optimizer): the API only, in the foreground. The Streamlit UI would be a second
# process with its own agent and no tool guard on the slot's DB. Normal deployments are unchanged.
case "${EVAL_CONTROL_ENABLED:-false}" in
  1|true|yes|on)
    echo "Evaluation slot: starting the FastAPI server only, on port ${API_PORT:-8502}..."
    exec uvicorn api.server:app --host 0.0.0.0 --port "${API_PORT:-8502}" ;;
esac

# Start FastAPI server in background
echo "Starting FastAPI server on port ${API_PORT:-8502}..."
uvicorn api.server:app --host 0.0.0.0 --port "${API_PORT:-8502}" &

# Start Streamlit UI in foreground
echo "Starting Streamlit UI on port ${STREAMLIT_PORT:-8501}..."
exec streamlit run customer_support_agent.py \
    --server.port "${STREAMLIT_PORT:-8501}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false
