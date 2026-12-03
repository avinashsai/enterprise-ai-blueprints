# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The same knowledge-base seam, backed by Enterprise-RAG instead of a directory.

``FileKb`` reads notes somebody wrote by hand. This reads the corpus the RAG deployment
already has — support cases, field notes, whatever was ingested — through the
``mcp-gateway``'s ``retrieve_context`` tool. Nothing else about the analyst changes: the
same ``search(rules, codes, words, limit)`` goes in, the same ``KbDoc``s come out, and
they are still labelled ``retrieved`` in the report, never as a measurement of this
station.

WHY THIS FILE EXISTS AT ALL. A working bridge exists elsewhere in the project, but it is
built on ``fastmcp``, and this tree has no third-party dependency and is meant to keep
none. So the protocol is spoken directly, and it is small enough to be worth it:

    GET  <mcp_url>                     Accept: text/event-stream   -> the stream
    <<   event: endpoint               data: /…/messages/?session_id=…
    POST <that endpoint>               initialize, notifications/initialized, tools/call
    <<   event: message                data: {"jsonrpc":"2.0","id":…,"result":{…}}

Every reply arrives on the stream that was opened first, not as the POST's body — a POST
answers ``202 Accepted`` and nothing else. So a session is: open, read, handshake, call,
close. One session per search, on purpose: a Keycloak access token lives ~15 minutes and
an incident's retrieval takes seconds, so there is nothing to keep alive between them.

FAILING SOFT IS THE POINT. A knowledge base is an aid, not a measurement. Anything that
goes wrong here — no credentials, gateway down, a token without the right audience, a
reply in a shape this code does not know — costs the report its precedent and nothing
else: ``search`` returns no notes, says why once on stderr, and the analyst writes the
report it would have written anyway. The report's provenance still names this KB, so a
reader can tell "no precedent was found" from "the corpus was not reachable" by the
absence of any note beside an ``erag:`` knowledge base.

Read-only by construction: the gateway also exposes ingest and bucket tools, and this
class has no code path that can call one.
"""
from __future__ import annotations

import base64
import itertools
import json
import os
import queue
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..contracts import KbSearch
from .kb import KbDoc, Lookup

#: The MCP revision this gateway speaks. Sent verbatim; a server that wants another one
#: says so in its ``initialize`` result, and this client does not negotiate down.
PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "new_pipeline-kb", "version": "1"}

#: A retrieval query built from codes is short by construction; one built from the record
#: described in words (``kb.describe``) is a few sentences. The cap stops either from
#: turning into a paragraph an embedding model reads as "a PTP problem" and nothing more.
MAX_QUERY_CHARS = 900
#: How much of one retrieved passage is kept; ``max_excerpt_chars`` in the gateway config
#: overrides it. A guard for a corpus chunked coarser than this one — the 82 distinct
#: passages the 0924b sweep retrieved were at most 508 characters, so none was cut — and
#: not a budget: a note reaches the analyst whole unless its prompt had to be made smaller
#: (``analyst.NOTE_BYTES``). Chunks beyond ``MAX_CHUNKS_PER_DOC`` per document are dropped:
#: three passages from three cases beat nine from one.
DEFAULT_EXCERPT_CHARS = 700
MAX_CHUNKS_PER_DOC = 3
#: How many of a search's top cases are asked for again by their own title, for the
#: sections that say what went wrong. See ``ErAgKb.lookup``.
FOLLOW_UP_DOCS = 2
#: How many cases' follow-up passages are remembered. A station's incidents retrieve the
#: same few cases over and over, and a case's root cause does not change between records.
FOLLOW_UP_CACHE = 128#: How long a retrieved note's id may be. It is a citation the analyst has to reproduce.
KEY_CHARS = 32


class ErAgError(RuntimeError):
    """Anything that stopped a retrieval. Always caught before it reaches the analyst."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ErAgConfig:
    """Where the gateway is and how to be allowed in.

    Read from the same JSON file ``oss/`` uses (``cluster_config.json``, gitignored
    because it carries an OAuth client secret) so that the secret lives in exactly one
    place on a box. A file that is only the ``rag`` section works too, which is how a
    station image can carry the gateway without carrying the model endpoint.
    """

    mcp_url: str
    token_url: str = ""
    client_id: str = ""
    client_secret: str = ""
    scope: str = ""
    expected_audience: str = ""
    static_token: str = ""
    host_header: str = ""
    ca_cert: str = ""
    insecure: bool = False
    tool: str = "retrieve_context"
    max_top_n: int = 8
    max_k: int = 64
    max_excerpt_chars: int = DEFAULT_EXCERPT_CHARS
    timeout_s: float = 60.0
    origin: str = ""

    @property
    def name(self) -> str:
        host = urllib.parse.urlsplit(self.mcp_url).hostname or "gateway"
        return f"erag:{host}"

    @property
    def has_credentials(self) -> bool:
        return bool(self.static_token or (self.token_url and self.client_id
                                          and self.client_secret))

    @classmethod
    def from_file(cls, path: str) -> "ErAgConfig":
        """Parse ``cluster_config.json`` (or just its ``rag`` section).

        ``rag.enabled`` is deliberately ignored: that flag is ``oss``'s switch for
        turning RAG on in its own agent, whereas here the operator has already asked for
        this knowledge base by naming it on the command line.
        """
        try:
            with open(path, encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ErAgError(f"{path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ErAgError(f"{path}: expected a JSON object")
        section = raw.get("rag") if isinstance(raw.get("rag"), dict) else raw
        oauth = section.get("oauth") if isinstance(section.get("oauth"), dict) else {}
        mcp_url = str(section.get("mcp_url") or "").strip()
        if not mcp_url:
            raise ErAgError(f"{path}: no rag.mcp_url — this is not a gateway config")
        ca_cert = str(section.get("ca_cert") or "")
        if ca_cert and not os.path.isabs(ca_cert):
            ca_cert = os.path.join(os.path.dirname(os.path.abspath(path)), ca_cert)
        tools = [str(t) for t in section.get("tools") or [] if str(t)]
        tool = str(section.get("kb_tool") or "") or next(
            (t for t in tools if "retrieve" in t), "retrieve_context")
        return cls(
            mcp_url=mcp_url,
            token_url=str(oauth.get("token_url") or ""),
            client_id=os.environ.get("RAN_MCP_CLIENT_ID") or str(oauth.get("client_id") or ""),
            client_secret=(os.environ.get("RAN_MCP_CLIENT_SECRET")
                           or str(oauth.get("client_secret") or "")),
            scope=str(oauth.get("scope") or ""),
            expected_audience=str(oauth.get("expected_audience") or ""),
            static_token=(os.environ.get("RAN_MCP_TOKEN")
                          or str(section.get("static_token") or "")),
            host_header=str(section.get("host_header") or ""),
            ca_cert=ca_cert,
            insecure=bool(section.get("insecure")),
            tool=tool,
            max_top_n=int(section.get("max_top_n") or 8),
            max_k=int(section.get("max_k") or 64),
            max_excerpt_chars=int(section.get("max_excerpt_chars")
                                  or DEFAULT_EXCERPT_CHARS),
            timeout_s=float(section.get("timeout_s") or 60.0),
            origin=os.path.abspath(path),
        )


def _opener(config: ErAgConfig) -> urllib.request.OpenerDirector:
    """An opener that ignores ``http_proxy``.

    The gateway is a cluster address. A corporate proxy in the environment answers it
    with a 403 and an HTML body, which reads exactly like a broken knowledge base — and
    unlike the model client, nothing here is worth an environment variable on every
    box, because a proxy can never be the route to a ClusterIP.
    """
    handlers: List[Any] = [urllib.request.ProxyHandler({})]
    context = _ssl_context(config)
    if context is not None:
        handlers.append(urllib.request.HTTPSHandler(context=context))
    return urllib.request.build_opener(*handlers)


def _ssl_context(config: ErAgConfig) -> Optional[ssl.SSLContext]:
    """The private CA in front of the gateway, when the TLS route is the one in use."""
    if config.insecure:
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context
    if config.ca_cert:
        return ssl.create_default_context(cafile=config.ca_cert)
    return None


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

class Tokens:
    """One cached client_credentials token, re-minted just before it expires.

    The gateway is an OAuth resource server: it validates a token, it never issues one,
    so the caller brings its own. What that token is allowed to retrieve is exactly what
    this pipeline can see — the corpus is not widened by asking through here.
    """

    REFRESH_MARGIN_S = 30.0

    def __init__(self, config: ErAgConfig,
                 opener: Optional[urllib.request.OpenerDirector] = None) -> None:
        self.config = config
        self._opener = opener or _opener(config)
        self._lock = threading.Lock()
        self._token = ""  # nosec B105 - no token fetched yet, not a credential
        self._expires_at = 0.0

    def token(self) -> str:
        if self.config.static_token:
            return self.config.static_token
        with self._lock:
            if self._token and time.monotonic() < self._expires_at:
                return self._token
            token, lifetime = self._mint()
            self._check_audience(token)
            self._token = token
            self._expires_at = time.monotonic() + max(1.0, lifetime - self.REFRESH_MARGIN_S)
            return self._token

    def _mint(self) -> Tuple[str, float]:
        if not self.config.has_credentials:
            raise ErAgError(
                "no gateway credentials: set rag.oauth.client_id/client_secret in "
                f"{self.config.origin or 'the config'} (or export RAN_MCP_CLIENT_ID / "
                "RAN_MCP_CLIENT_SECRET, or RAN_MCP_TOKEN with a pre-minted token)")
        form: Dict[str, str] = {"grant_type": "client_credentials",
                                "client_id": self.config.client_id,
                                "client_secret": self.config.client_secret}
        if self.config.scope:
            form["scope"] = self.config.scope
        request = urllib.request.Request(
            self.config.token_url, data=urllib.parse.urlencode(form).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"})
        try:
            with self._opener.open(request, timeout=self.config.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:200].decode("utf-8", "replace")
            raise ErAgError(f"token endpoint returned {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ErAgError(f"token endpoint unreachable: {exc}") from exc
        token = payload.get("access_token")
        if not token:
            raise ErAgError("token endpoint returned no access_token")
        return str(token), float(payload.get("expires_in") or 300)

    def _check_audience(self, token: str) -> None:
        """Refuse a token the gateway will reject anyway, with the reason.

        A missing audience mapper on the Keycloak client mints a perfectly valid token
        that the gateway answers with a bare 401 — no body, no hint. Checking the claim
        here turns half an hour of guessing into one line.
        """
        want = self.config.expected_audience
        if not want:
            return
        claims = _jwt_claims(token)
        if claims is None:
            return
        audience = claims.get("aud")
        have = [audience] if isinstance(audience, str) else list(audience or [])
        if want not in have:
            raise ErAgError(
                f"token audience {have or '[]'} does not include {want!r}: add an "
                f"audience mapper for {want!r} to the {self.config.client_id!r} client, "
                "or the gateway will answer 401 with no body")


def _jwt_claims(token: str) -> Optional[Dict[str, Any]]:
    """The claim set of a JWT, without verifying it — the gateway does that."""
    parts = token.split(".")
    if len(parts) != 3:
        return None
    body = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        return json.loads(base64.urlsafe_b64decode(body).decode("utf-8", "replace"))
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# MCP over SSE
# ---------------------------------------------------------------------------

class Session:
    """One MCP session: a stream to read, an endpoint to post to, then a tool call.

    Used as a context manager, because the stream is the session — closing it is what
    ends it, and leaving it open leaks a thread and a server-side session.
    """

    def __init__(self, config: ErAgConfig, token: str,
                 opener: Optional[urllib.request.OpenerDirector] = None) -> None:
        self.config = config
        self._headers = {"Authorization": f"Bearer {token}"}
        if config.host_header:
            self._headers["Host"] = config.host_header
        self._opener = opener or _opener(config)
        self._stream: Any = None
        self._frames: "queue.Queue[Tuple[Optional[str], str]]" = queue.Queue()
        self._post_url = ""
        self._ids = itertools.count(1)
        self.server_info: Dict[str, Any] = {}

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> "Session":
        deadline = time.monotonic() + self.config.timeout_s
        request = urllib.request.Request(
            self.config.mcp_url,
            headers=dict(self._headers, Accept="text/event-stream"))
        try:
            self._stream = self._opener.open(request, timeout=self.config.timeout_s)
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:200].decode("utf-8", "replace").strip()
            raise ErAgError(f"gateway returned {exc.code} on the event stream"
                            + (f": {detail}" if detail else "")) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise ErAgError(f"gateway unreachable at {self.config.mcp_url}: {exc}") from exc
        threading.Thread(target=self._read_frames, daemon=True).start()
        try:
            self._post_url = self._resolve(self._await(_endpoint_frame, deadline))
            self.server_info = self._rpc("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            }, deadline)
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized",
                        "params": {}})
        except BaseException:
            self.close()            # ``with`` never entered, so ``__exit__`` never runs
            raise
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """End the session by unblocking the reader, not by closing under it.

        The reading thread is inside ``readline`` and holds the response buffer's lock,
        so ``close()`` from here waits for the socket's own timeout — the entire session
        budget — before it returns, which turns every retrieval into a minute. Shutting
        the socket down makes that read see EOF at once, and the reader closes what it
        owns on its way out. There is no public accessor for the socket beneath an
        ``http.client`` response, hence the guarded walk and the plain-close fallback.
        """
        stream, self._stream = self._stream, None
        if stream is None:
            return
        sock = getattr(getattr(getattr(stream, "fp", None), "raw", None), "_sock", None)
        if sock is None:
            try:
                stream.close()
            except OSError:
                pass
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    # -- calls -------------------------------------------------------------
    def call(self, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        deadline = time.monotonic() + self.config.timeout_s
        return self._rpc("tools/call", {"name": tool, "arguments": arguments}, deadline)

    def tools(self) -> List[Dict[str, Any]]:
        deadline = time.monotonic() + self.config.timeout_s
        result = self._rpc("tools/list", {}, deadline)
        listed = result.get("tools")
        return [t for t in listed if isinstance(t, dict)] if isinstance(listed, list) else []

    # -- plumbing ----------------------------------------------------------
    def _rpc(self, method: str, params: Dict[str, Any], deadline: float) -> Dict[str, Any]:
        call_id = next(self._ids)
        self._post({"jsonrpc": "2.0", "id": call_id, "method": method, "params": params})

        def match(event: Optional[str], data: str) -> Optional[Tuple[Dict[str, Any]]]:
            if event not in (None, "message"):
                return None
            try:
                message = json.loads(data)
            except ValueError:
                return None
            if not isinstance(message, dict) or message.get("id") != call_id:
                return None
            if "error" in message:
                error = message["error"]
                detail = error.get("message") if isinstance(error, dict) else error
                raise ErAgError(f"{method} failed: {detail}")
            result = message.get("result")
            return (result if isinstance(result, dict) else {},)

        return self._await(match, deadline)

    def _post(self, message: Dict[str, Any]) -> None:
        request = urllib.request.Request(
            self._post_url, data=json.dumps(message).encode("utf-8"),
            headers=dict(self._headers, **{"Content-Type": "application/json"}))
        try:
            with self._opener.open(request, timeout=self.config.timeout_s) as response:
                response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:200].decode("utf-8", "replace").strip()
            raise ErAgError(f"{message.get('method')} rejected with {exc.code}"
                            + (f": {detail}" if detail else "")) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise ErAgError(f"{message.get('method')} could not be sent: {exc}") from exc

    def _resolve(self, endpoint: str) -> str:
        """The POST endpoint, which the gateway announces as a path, not a URL."""
        base = urllib.parse.urlsplit(self.config.mcp_url)
        return urllib.parse.urljoin(f"{base.scheme}://{base.netloc}", endpoint)

    def _await(self, match: Callable[[Optional[str], str], Optional[Tuple[Any]]],
               deadline: float) -> Any:
        """Read frames until one matches. Unmatched frames are dropped.

        The matcher returns a 1-tuple so that an empty result — a legal ``{}`` — is not
        mistaken for "keep waiting".
        """
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ErAgError(f"gateway did not answer within {self.config.timeout_s:g}s")
            try:
                event, data = self._frames.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if event == _CLOSED:
                raise ErAgError(data or "the event stream ended before the answer")
            found = match(event, data)
            if found is not None:
                return found[0]

    def _read_frames(self) -> None:
        """Split the SSE stream into frames on the reading thread.

        A frame is ``event:``/``data:`` lines terminated by a blank one; ``data:`` may
        repeat, and a line starting with ``:`` is a keep-alive comment.
        """
        event: Optional[str] = None
        data: List[str] = []
        stream = self._stream
        reason = ""
        try:
            for raw in stream:
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data.append(line[len("data:"):].strip())
                elif not line:
                    if event or data:
                        self._frames.put((event, "\n".join(data)))
                    event, data = None, []
        except (socket.timeout, TimeoutError):
            # The stream is open and the gateway is silent, which is a different fault
            # from a stream that was cut, and a different thing to tell an operator.
            reason = f"gateway sent nothing for {self.config.timeout_s:g}s"
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
        finally:
            self._frames.put((_CLOSED, reason))
            try:
                stream.close()
            except OSError:
                pass


_CLOSED = "\x00closed"


def _endpoint_frame(event: Optional[str], data: str) -> Optional[Tuple[str]]:
    if event == "endpoint" and data:
        return (data.splitlines()[0].strip(),)
    return None


# ---------------------------------------------------------------------------
# Queries and replies
# ---------------------------------------------------------------------------

def query_for(rules: Sequence[str], codes: Sequence[str],
              words: Sequence[str] = (), text: str = "") -> str:
    """One natural-language query for a record.

    ``text`` is the record described in words (``kb.describe``): what its findings measure
    and what its daemons wrote that they do not usually write. When it is given it IS the
    query, because it is the only form that can find precedent for a line no rule reads.

    Without it the query is built from the codes, as it always was. An embedding retriever
    needs words, and the record's own headline is the wrong source for them: it is
    generated, it changes wording as the code changes, and it describes this station rather
    than the class of fault. Rule and abstention ids are already the names of the fault
    classes, so they are what gets spelled out. A record with neither a finding nor an
    abstention retrieves nothing that way, exactly as ``FileKb`` scores nothing on prose
    alone.

    THE ORDER THE CALLER GAVE IS KEPT. ``terms_for`` hands over the rules worst-graded
    first, and the tail of a long query is what the cap below cuts, so the finding the
    record itself grades highest is the one that survives into the retriever either way.
    """
    if text.strip():
        query = " ".join(text.split())
        if len(query) <= MAX_QUERY_CHARS:
            return query
        cut = query[:MAX_QUERY_CHARS]
        return cut[:cut.rfind(". ") + 1] if ". " in cut else cut
    if not rules and not codes:
        return ""
    parts: List[str] = []
    if rules:
        parts.append("graded: " + ", ".join(_phrase(r) for r in rules))
    if codes:
        parts.append("could not grade: " + ", ".join(_phrase(c) for c in codes))
    scope = [str(w) for w in words if str(w).strip()]
    if scope:
        parts.append("on: " + ", ".join(scope))
    query = "PTP time synchronisation fault on a base station — " + "; ".join(parts)
    if len(query) <= MAX_QUERY_CHARS:
        return query
    cut = query[:MAX_QUERY_CHARS]
    return cut[:cut.rfind(", ")] if ", " in cut else cut


def follow_up_query(title: str) -> str:
    """The question that finds a case's own account of its mechanism.

    Measured against the live corpus on 2026-09-22: a symptom-shaped query returns a case's
    ``Symptom`` and ``Log signatures`` sections — the passages that resemble the incident,
    which is why they rank — and the model was handed a paraphrase of its own input. The
    case's title plus "root cause and resolution" returns that case's ``Root cause`` and
    ``Investigation`` sections, top-ranked, for every case tried.
    """
    return f"{title} — root cause and resolution"


def _phrase(code: str) -> str:
    return str(code).replace("_", " ").strip()


def result_text(result: Dict[str, Any]) -> str:
    """The payload of a ``tools/call`` result.

    The text blocks come first and all of them are joined: this gateway answers one
    block per returned row for some tools, so reading only the first silently reports
    one of eleven. ``structuredContent`` is the fallback for a build that stops sending
    text at all.
    """
    if result.get("isError"):
        blocks = _text_blocks(result)
        raise ErAgError("retrieval failed: "
                        + (" ".join(blocks)[:200] or "the tool reported an error"))
    blocks = _text_blocks(result)
    if blocks:
        return "\n".join(blocks)
    structured = result.get("structuredContent")
    if isinstance(structured, (dict, list)):
        return json.dumps(structured)
    return ""


def _text_blocks(result: Dict[str, Any]) -> List[str]:
    content = result.get("content")
    if not isinstance(content, list):
        return []
    return [str(block["text"]) for block in content
            if isinstance(block, dict) and block.get("text")]


def chunks_in(text: str) -> Optional[List[Dict[str, Any]]]:
    """The retrieved passages inside a ``retrieve_context`` reply.

    ``None`` means "not a shape this code recognises", which is a different thing from
    an empty corpus and is reported as such rather than as "no precedent".

    Three shapes are accepted because the reply is documented as a list of
    ``{text, metadata}`` chunks but arrives as an EDP envelope with the chunks under
    ``data.reranked_docs``, itself sometimes wrapped in ``{"result": [...]}``. A gateway
    upgrade that unwraps one layer must not silently empty the knowledge base.
    """
    documents = _json_documents(text)
    if documents is None:
        return None
    parsed: Any = documents[0] if len(documents) == 1 else documents
    if isinstance(parsed, dict) and isinstance(parsed.get("result"), list):
        parsed = parsed["result"]
    items = parsed if isinstance(parsed, list) else [parsed]
    found: List[Dict[str, Any]] = []
    recognised = False
    for item in items:
        if not isinstance(item, dict):
            continue
        data = item.get("data")
        inner = data.get("reranked_docs") if isinstance(data, dict) else None
        if isinstance(inner, list):
            recognised = True
            found.extend(chunk for chunk in inner if isinstance(chunk, dict))
        elif "text" in item or "page_content" in item or "metadata" in item:
            recognised = True
            found.append(item)
    return found if recognised else None


def _json_documents(text: str) -> Optional[List[Any]]:
    """Every JSON value in ``text``; ``None`` when it is not JSON at all."""
    decoder, index, out = json.JSONDecoder(), 0, []
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        try:
            value, index = decoder.raw_decode(text, index)
        except ValueError:
            return out or None
        out.append(value)
    return out or None


def docs_from(chunks: Sequence[Dict[str, Any]], limit: int = 3,
              max_chars: int = DEFAULT_EXCERPT_CHARS, kb: str = "") -> List[KbDoc]:
    """Group passages by the document they came from, in the order they were ranked.

    Chunks are what a retriever returns; a note is what a reader cites. Three passages
    of one case read as three independent precedents to a small model, so they are
    merged into one ``KbDoc`` under the source's name, and the ranking is left exactly
    as the reranker produced it — a score from a reranker and a score from ``FileKb``
    are not the same quantity and must not be sorted together.

    Within one case the passages are put mechanism first (``section_rank``): a note reaches
    a prompt as its first bytes, and a case's first bytes should say what went wrong there,
    not repeat what went wrong here.
    """
    groups = groups_from(chunks, max_chars)
    return [doc_of(key, groups[key], kb) for key in list(groups)[:max(0, limit)]]


def groups_from(chunks: Sequence[Dict[str, Any]],
                max_chars: int = DEFAULT_EXCERPT_CHARS) -> Dict[str, Dict[str, Any]]:
    """The passages of one reply, grouped by source, in the reranker's order of sources."""
    groups: Dict[str, Dict[str, Any]] = {}
    for chunk in chunks:
        body = str(chunk.get("text") or chunk.get("page_content") or "").strip()
        if not body:
            continue
        meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
        source = _source_of(chunk, meta)
        key = _key_for(source, groups)
        group = groups.get(key)
        if group is None:
            group = groups[key] = {"source": source, "title": _title_of(meta, source),
                                   "parts": [], "score": 0.0, "tags": _tags_of(meta)}
        _add_part(group, _section_of(meta, body), _clip(body, max_chars))
        group["score"] = max(group["score"], _score_of(meta))
    return groups


def doc_of(key: str, group: Dict[str, Any], kb: str = "") -> KbDoc:
    parts = sorted(group["parts"], key=lambda part: section_rank(part[0]))
    body = f"[retrieved from {group['source']}]\n\n" + "\n\n".join(
        text for _, text in parts[:MAX_CHUNKS_PER_DOC])
    return KbDoc(doc_id=f"erag:{key}", title=group["title"],
                 body=body.rstrip() + "\n", tags=group["tags"],
                 score=round(float(group["score"]), 3), kb=kb)


def _add_part(group: Dict[str, Any], section: str, text: str) -> None:
    if all(text != seen for _, seen in group["parts"]):
        group["parts"].append((section, text))


#: How a case's sections are ordered in a note: its mechanism and its remedy first, the
#: account of its investigation next, and last the passages that describe what it looked
#: like — which are the ones a symptom-shaped query ranks highest and the ones that tell
#: the model least, because it already has the symptom. Matched as substrings of the
#: section's heading, so a corpus that says "Cause" or "Fix" is ordered the same way; a
#: heading nothing here names keeps the reranker's order between the two groups.
MECHANISM_SECTIONS = ("root cause", "cause", "resolution", "fix", "workaround",
                      "investigation", "analysis", "guidance", "what happened")
ECHO_SECTIONS = ("symptom", "log signature", "signature", "platform", "environment")


def section_rank(section: str) -> int:
    lowered = section.lower()
    for rank, word in enumerate(MECHANISM_SECTIONS):
        if word in lowered:
            return rank
    for rank, word in enumerate(ECHO_SECTIONS):
        if word in lowered:
            return len(MECHANISM_SECTIONS) + 1 + rank
    return len(MECHANISM_SECTIONS)


def _section_of(meta: Dict[str, Any], body: str) -> str:
    """A passage's heading: the splitter's metadata, else the markdown heading it opens with."""
    for field in ("Header2", "header2", "section"):
        value = meta.get(field)
        if value and str(value).strip():
            return str(value).strip()
    first = body.lstrip().splitlines()[0] if body.strip() else ""
    return first.lstrip("#").strip() if first.startswith("#") else ""


def _source_of(chunk: Dict[str, Any], meta: Dict[str, Any]) -> str:
    for field in ("object_name", "filename", "source", "url", "uri"):
        value = meta.get(field) or chunk.get(field)
        if value:
            return str(value)
    return "gateway"


def _title_of(meta: Dict[str, Any], source: str) -> str:
    for field in ("Header1", "Header2", "title", "header1"):
        value = meta.get(field)
        if value and str(value).strip():
            return str(value).strip()[:120]
    return os.path.splitext(os.path.basename(source))[0][:120] or source


def _tags_of(meta: Dict[str, Any]) -> Tuple[str, ...]:
    bucket = meta.get("bucket_name")
    return (str(bucket),) if bucket else ()


def _score_of(meta: Dict[str, Any]) -> float:
    """The reranker's score, or a distance turned into one, or nothing."""
    for field in ("reranker_score", "score", "relevance_score"):
        value = meta.get(field)
        if isinstance(value, (int, float)):
            return float(value)
    distance = meta.get("vector_distance")
    if isinstance(distance, (int, float)):
        return 1.0 / (1.0 + max(0.0, float(distance)))
    return 0.0


def _clip(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    cut = text[:limit]
    return (cut[:cut.rfind(" ")] if " " in cut[limit // 2:] else cut).rstrip() + " …"


def _key_for(source: str, taken: Dict[str, Dict[str, Any]]) -> str:
    """A short, stable id for a source document, unique within one reply.

    Short because it is a citation: the analyst has to write this id back verbatim for
    the report to keep the note, and a corpus of ``IPS-01001768-gnr-d-cnv-boundary-clock-
    ptp-topology.md`` gives a small model 60 characters to copy without a typo. Cut on a
    word boundary so what is left still reads as a name.
    """
    stem = os.path.splitext(os.path.basename(source.rstrip("/")))[0] or "doc"
    slug = "".join(char if char.isalnum() else "-" for char in stem.lower())
    slug = "-".join(part for part in slug.split("-") if part) or "doc"
    if len(slug) > KEY_CHARS:
        cut = slug[:KEY_CHARS]
        slug = cut[:cut.rfind("-")] if "-" in cut[KEY_CHARS // 2:] else cut
    if taken.get(slug, {}).get("source", source) == source:
        return slug
    for suffix in itertools.count(2):
        candidate = f"{slug}-{suffix}"
        if taken.get(candidate, {}).get("source", source) == source:
            return candidate
    raise AssertionError                                        # unreachable


# ---------------------------------------------------------------------------
# The knowledge base
# ---------------------------------------------------------------------------

class ErAgKb:
    """``KnowledgeBase`` over Enterprise-RAG's ``retrieve_context``.

    One search is one session: mint (or reuse) a token, open the stream, hand-shake,
    call the tool, close. Roughly a second against the in-cluster gateway, and the cost
    is paid once per record the analyst looks at.
    """

    def __init__(self, config: ErAgConfig, log: Optional[Callable[[str], None]] = None,
                 opener: Optional[urllib.request.OpenerDirector] = None) -> None:
        self.config = config
        self.name = config.name
        self._log = log if log is not None else _stderr
        self._opener = opener or _opener(config)
        self.tokens = Tokens(config, self._opener)
        self.searches = 0
        self.failures = 0
        self.last_error = ""
        self._said: set = set()
        self._mechanisms: Dict[str, List[Tuple[str, str]]] = {}

    def search(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3) -> List[KbDoc]:
        """One retrieval by the record's codes: the older seam, one call and no follow-up."""
        query = query_for(rules, codes, words)
        if not query or limit <= 0:
            return []
        self.searches += 1
        try:
            return [doc_of(key, group, self.name)
                    for key, group in list(self._retrieve(query, limit).items())[:limit]]
        except ErAgError as exc:
            self._degrade(str(exc))
            return []
        except Exception as exc:                        # never fail a report over a note
            self._degrade(f"{type(exc).__name__}: {exc}")
            return []

    def lookup(self, rules: Sequence[str], codes: Sequence[str],
               words: Sequence[str] = (), limit: int = 3, text: str = "") -> Lookup:
        """Retrieve by the record described in words, then read the top cases' mechanism.

        Two steps, because the step that finds a case is not the step that explains it. The
        first query resembles the incident, so what ranks is the passage that resembles it
        too — a case's ``Symptom``. The top ``FOLLOW_UP_DOCS`` cases are then asked for by
        their own title (``follow_up_query``) and only passages from that same source are
        kept, so a follow-up can add a case's root cause but never a different case.

        A failed follow-up keeps the passages the first step found. The answer always says
        what was asked and how many notes came back, or why none did.
        """
        query = query_for(rules, codes, words, text=text)
        if not query or limit <= 0:
            return Lookup()
        self.searches += 1
        try:
            groups = self._retrieve(query, limit)
        except Exception as exc:                        # never fail a report over a note
            reason = str(exc) if isinstance(exc, ErAgError) else f"{type(exc).__name__}: {exc}"
            self._degrade(reason)
            return Lookup((), (KbSearch(self.name, query, 0, reason),))
        keys = list(groups)[:limit]
        for key in keys[:FOLLOW_UP_DOCS]:
            for section, passage in self._mechanism_of(groups[key]):
                _add_part(groups[key], section, passage)
        docs = tuple(doc_of(key, groups[key], self.name) for key in keys)
        return Lookup(docs, (KbSearch(self.name, query, len(docs)),))

    def probe(self) -> List[str]:
        """The tools the gateway offers. For a command-line check, not for retrieval."""
        with Session(self.config, self.tokens.token(), self._opener) as session:
            return [str(tool.get("name") or "?") for tool in session.tools()]

    # -- internals ---------------------------------------------------------
    def _retrieve(self, query: str, limit: int) -> Dict[str, Dict[str, Any]]:
        top_n = max(1, min(self.config.max_top_n, 2 * limit))
        arguments = {"query": query, "top_n": top_n,
                     "k": max(top_n, min(self.config.max_k, 32))}
        with Session(self.config, self.tokens.token(), self._opener) as session:
            result = session.call(self.config.tool, arguments)
        chunks = chunks_in(result_text(result))
        if chunks is None:
            raise ErAgError(f"{self.config.tool} answered in an unfamiliar shape; "
                            "no passages could be read out of it")
        return groups_from(chunks, self.config.max_excerpt_chars)

    def _mechanism_of(self, group: Dict[str, Any]) -> List[Tuple[str, str]]:
        """The passages of one case that its own title retrieves, remembered per case."""
        source = group["source"]
        if source in self._mechanisms:
            return self._mechanisms[source]
        try:
            found = self._retrieve(follow_up_query(group["title"]), FOLLOW_UP_DOCS)
        except Exception as exc:                        # the first step's passages stand
            self._degrade(f"follow-up: {exc}")
            return []
        passages = [part for other in found.values() if other["source"] == source
                    for part in other["parts"]]
        if len(self._mechanisms) >= FOLLOW_UP_CACHE:
            self._mechanisms.pop(next(iter(self._mechanisms)))
        self._mechanisms[source] = passages
        return passages

    def _degrade(self, reason: str) -> None:
        """Say why the corpus is missing — once per reason, on stderr."""
        self.failures += 1
        self.last_error = reason
        if reason in self._said:
            return
        self._said.add(reason)
        self._log(f"[kb] {self.name} unavailable: {reason}; "
                  "reports continue without retrieved precedent")


def _stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def kb_from_config(path: str, log: Optional[Callable[[str], None]] = None) -> ErAgKb:
    """The knowledge base named by a gateway config file."""
    return ErAgKb(ErAgConfig.from_file(path), log=log)
