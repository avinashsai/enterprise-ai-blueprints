# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The few Kubernetes API calls the driver Job makes (in cluster, its ServiceAccount).

Only the verbs of the driver's Role (deploy/driver-rbac.yaml):
  configmaps get / create, deployments get / patch, pods get / list / delete, pods/log get, endpoints get.
Every call has a timeout and closes its response; a non 2xx answer raises KubeError (status kept; 404 =
KubeError.not_found); a connection / protocol failure (reset, truncated body) or a 2xx body that is not JSON raises
KubeError(None, ...)."""
import calendar
import http.client
import json
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

SA_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"


class KubeError(Exception):
    def __init__(self, status, detail):
        super().__init__(f"kubernetes {status}: {str(detail)[:300]}")
        self.status, self.detail = status, detail

    @property
    def not_found(self):
        return self.status == 404


class Kube:
    def __init__(self, namespace=None, timeout=30, base=None, token_path=f"{SA_DIR}/token"):
        """In cluster by default; base (a URL) + token_path override the API server (tests)."""
        if base is None:
            host, port = os.environ["KUBERNETES_SERVICE_HOST"], os.environ["KUBERNETES_SERVICE_PORT"]
            base = f"https://{host}:{port}"
            ctx = ssl.create_default_context(cafile=f"{SA_DIR}/ca.crt")
            handlers = [urllib.request.HTTPSHandler(context=ctx)]
        else:
            handlers = []
        self.base, self.timeout, self.token_path = base.rstrip("/"), timeout, token_path
        self.ns = namespace or open(f"{SA_DIR}/namespace").read().strip()
        self._op = urllib.request.build_opener(urllib.request.ProxyHandler({}), *handlers)

    def _token(self):
        return open(self.token_path).read().strip()       # read again on each call: projected tokens rotate

    def _call(self, method, path, body=None, ctype="application/json", raw=False, query=None):
        url = self.base + path + ("?" + urllib.parse.urlencode(query) if query else "")
        rq = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                    headers={"Authorization": f"Bearer {self._token()}", "Content-Type": ctype,
                                             "Accept": "application/json"})
        try:
            with self._op.open(rq, timeout=self.timeout) as resp:
                out = resp.read()
        except urllib.error.HTTPError as e:
            try:
                detail = e.read()[:500]
            except (OSError, http.client.HTTPException):
                detail = b""
            finally:
                e.close()
            raise KubeError(e.code, detail) from e
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            raise KubeError(None, f"{type(e).__name__}: {str(e)[:200]}") from e
        if raw:
            return out.decode("utf-8", "replace")
        try:
            return json.loads(out)
        except ValueError as e:
            raise KubeError(None, f"not JSON: {out[:100]!r}") from e

    # ---- the verbs
    def get_configmap(self, name):
        return self._call("GET", f"/api/v1/namespaces/{self.ns}/configmaps/{name}")

    def create_configmap(self, name, data, labels=None, immutable=True):
        body = {"apiVersion": "v1", "kind": "ConfigMap", "immutable": immutable, "data": data,
                "metadata": {"name": name, "labels": labels or {}}}
        return self._call("POST", f"/api/v1/namespaces/{self.ns}/configmaps", body)

    def get_deployment(self, name):
        return self._call("GET", f"/apis/apps/v1/namespaces/{self.ns}/deployments/{name}")

    def patch_deployment(self, name, patch):
        return self._call("PATCH", f"/apis/apps/v1/namespaces/{self.ns}/deployments/{name}", patch,
                          ctype="application/strategic-merge-patch+json")

    def list_pods(self, selector):
        return self._call("GET", f"/api/v1/namespaces/{self.ns}/pods", query={"labelSelector": selector})["items"]

    def get_pod(self, name):
        return self._call("GET", f"/api/v1/namespaces/{self.ns}/pods/{name}")

    def delete_pod(self, name):
        """A NORMAL delete (the pod's own grace period; never force)."""
        return self._call("DELETE", f"/api/v1/namespaces/{self.ns}/pods/{name}")

    def pod_log(self, name, container, since_time=None):
        q = {"container": container, "timestamps": "true"}
        if since_time:
            q["sinceTime"] = since_time
        return self._call("GET", f"/api/v1/namespaces/{self.ns}/pods/{name}/log", raw=True, query=q)

    def get_endpoints(self, name):
        return self._call("GET", f"/api/v1/namespaces/{self.ns}/endpoints/{name}")


def rfc3339(ts=None):
    t = time.time() if ts is None else ts
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1e6):06d}Z"


def parse_rfc3339(s):
    """'2026-12-03T10:11:12.123456789Z' -> epoch seconds (float, microsecond precision)."""
    s = s.rstrip("Z")
    main, _, frac = s.partition(".")
    base = calendar.timegm(time.strptime(main, "%Y-%m-%dT%H:%M:%S"))
    return base + (float("0." + frac[:6]) if frac else 0.0)
