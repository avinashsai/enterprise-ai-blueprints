###############################################################################
# PTP Sync RCA, vDU half — the station image (Docker): feed, tool server, station.
#
# Ubuntu 24.04 rather than python:slim on purpose — the tool server runs the
# station's own diagnostics, and two of them (`dpll`, `pmc`) may be local builds
# on the station that docker-compose bind-mounts in; those are linked against a
# glibc newer than Debian stable's.
#
# What the diagnostics need, and why each package is here:
#   procps      pgrep -x, which is how a daemon's pid is found (/proc is the host's)
#   tcpdump     wire_ptp_capture
#   ethtool     interface_counters, the PCI address behind a port, the driver build
#   iproute2    ip, for link state; devlink, the NIC and DPLL firmware versions
#               (ptp_driver_inventory)
#   linuxptp    a pmc, in case the station has none of its own to mount in
#   libmnl0     what a station-built dpll binary links against
#   systemd     the systemctl and timedatectl CLIENTS (service_state,
#               time_sync_status); they talk to the host's PID 1 over /run/dbus,
#               nothing here is booted
#   util-linux  dmesg (kernel_log_window)
#   pciutils    lspci, which ties a DPLL to a port by the PCIe serial number
###############################################################################
FROM ubuntu:24.04

# Proxy build args (apt in proxied environments). The running containers get no
# proxy at all: everything they call is on the station or behind the tunnel.
ARG http_proxy
ARG https_proxy
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG no_proxy
ARG NO_PROXY
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      python3 procps tcpdump ethtool iproute2 linuxptp libmnl0 systemd util-linux pciutils \
 && rm -rf /var/lib/apt/lists/*

# The feed and the station run as this user; only the tool server runs as root
# (docker-compose.yml says so), because the sockets it asks — /var/run/ptp4l,
# /run/systemd/private — are root's.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin np

WORKDIR /app
COPY pipeline /app/pipeline
COPY run.sh /app/run.sh

# Host binaries mounted in land on /usr/sbin, over the image's own: the tool
# server runs every command with a fixed PATH of /usr/sbin:/usr/bin:/sbin:/bin.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NP_HEALTH_URL=http://127.0.0.1:8081/health

USER 10001
EXPOSE 8081 8083

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD ["python3", "-c", "import os,urllib.request; urllib.request.urlopen(os.environ['NP_HEALTH_URL'], timeout=5)"]

ENTRYPOINT ["python3", "-u", "-m", "pipeline"]
CMD ["--help"]
