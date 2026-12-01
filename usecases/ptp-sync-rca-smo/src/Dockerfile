###############################################################################
# PTP Sync RCA, SMO half — the image (Kubernetes): receiver, incident wall, lab, tunnel.
#
# The package is standard library only, so this is a Python runtime, the package,
# and the one binary a pod of ours runs besides Python: the ssh client of the
# optional tunnel pod. deploy.sh assembles the build context: this file and the
# pipeline package of the ptp-sync-rca-vdu use case (one copy for both halves),
# nothing else — no store, no config with a secret in it can end up in a layer.
###############################################################################
FROM python:3.12-slim

# Proxy build args (apt in proxied environments)
ARG http_proxy
ARG https_proxy
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG no_proxy
ARG NO_PROXY

RUN apt-get update \
 && apt-get install -y --no-install-recommends openssh-client \
 && rm -rf /var/lib/apt/lists/*

# Every container of the chart runs as this user, the tunnel's ssh included.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin np

WORKDIR /app
COPY pipeline /app/pipeline

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NP_HEALTH_URL=http://127.0.0.1:8090/health

USER 10001
EXPOSE 8090 8092 8084

# The receiver's /health by default; the wall's container points NP_HEALTH_URL at
# its own page. Kubernetes uses the chart's probes, not this.
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD ["python3", "-c", "import os,urllib.request; urllib.request.urlopen(os.environ['NP_HEALTH_URL'], timeout=5)"]

ENTRYPOINT ["python3", "-u", "-m", "pipeline"]
CMD ["--help"]
