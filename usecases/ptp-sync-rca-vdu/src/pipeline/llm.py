# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The only place this pipeline talks to a model.

Two models run in it, both CPU-served, and neither is trusted with anything except
words: the deterministic stages decide what is measured and what is allowed, and a
model's answer is parsed, validated and discarded if it does not fit. So this module
is deliberately small — a protocol, one HTTP client, and a JSON extractor that expects
small models to behave like small models.

Stdlib only. A serving endpoint reachable over HTTP is the dependency; a client
library is not, and adding one would put a version conflict between this pipeline and
whatever else runs on the base station.

WHAT THE CLIENT NEGOTIATES. Three things about a served model are not knowable from here
and are worth exactly one refused request each to find out:

*Whether a system message is accepted.* Gemma's chat template does not take a ``system``
role; some builds fold it into the first user turn, others refuse the request outright.
When one refuses, the system text is prepended to the user turn instead — as its PREFIX,
because both system prompts in this pipeline are byte-identical between calls and a
serving engine's prefix cache is what keeps a 3k-token preamble from being re-read on a
CPU for every record.

*Whether constrained JSON decoding exists.* Both agents want one JSON object, and a 4B
model asked politely produces prose about a third of the time. ``response_format`` costs
nothing where it is supported and is dropped where it is not.

*How large a request body the far end takes.* A serving engine reached directly has no
interesting limit; a gateway in front of one does, and it is a property of that route
rather than of the model. Guessing it low is not the safe choice it looks like: a guess of
32 KiB was carried here for weeks against an endpoint that answers a 54 KB body in 4.4 s,
and it silently cost every large record a kilobyte of its own measurements. So the limit
starts generous, a 413 teaches this client a real one, and the caller is told to build
something smaller rather than having its prompt quietly cut to fit.

Each concession is made once per process, remembered, and named on stderr. A model that
refuses for a reason this module does not recognise is simply unavailable.

One refusal is not a concession and is not remembered: a prompt longer than the model's
context window. That is a property of the prompt, not of the route — the next record may
fit — so it is raised as ``ContextExceeded`` with the numbers the server gave, and the
caller builds that one prompt smaller. It is the only ceiling on a prompt's length that
this pipeline does not choose itself.

FAILING. ``ChatError`` is raised for everything: a refused connection, a timeout, a
body the gateway rejected as too large, an answer cut off at ``max_tokens``. Every caller
here is expected to survive it, because a report that says "the analyst was unreachable,
here is the measurement" is useful and a crashed pipeline is not.

RETRYING. A refused or reset connection, a 429 and a 5xx are asked again, twice, after a
pause that doubles: a serving engine restarting and a gateway shedding load both clear in
seconds. A timeout is not — it has already cost the caller ``timeout_s`` — and no other
4xx is, because the same question gets the same refusal. ``last_call`` says afterwards
what the most recent question cost and how it ended, success or not.
"""
from __future__ import annotations

import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import (Any, Dict, Iterable, Iterator, List, Optional, Protocol, Tuple)

from .urls import require_http

#: How a system prompt is delivered. ``AUTO`` starts separate and folds if refused.
AUTO = "auto"
SEPARATE = "separate"
FOLD = "fold"
SYSTEM_MODES = (AUTO, SEPARATE, FOLD)

#: What separates a folded system prompt from the record underneath it. Visible, so a
#: model reading one turn can still tell the instructions from the evidence.
FOLD_SEPARATOR = "\n\n---\n\nThe record to answer about:\n\n"

#: Turn markers that leak into content when a template and a stop-token set disagree.
#: Stripped rather than parsed around, because they are never part of an answer.
_SENTINELS = ("<end_of_turn>", "<eos>", "<|im_end|>", "<start_of_turn>model")

#: A refusal that names one of these is a refusal of the system message itself.
_SYSTEM_REFUSED = re.compile(
    r"system.{0,40}(not supported|not allowed|unsupported)"
    r"|(does not support|no|only).{0,20}system (role|message|instruction)",
    re.IGNORECASE)

#: How far under a refused body the learnt limit goes, and the smallest limit worth
#: keeping. A tenth clears the gap between a round configured limit and the body that
#: happened to cross it; below the floor a request cannot carry a record at all, and a
#: route that refuses that much is broken rather than tight.
_BODY_BACKOFF = 0.9
_BODY_FLOOR = 4 * 1024

#: A refusal that names one of these is about constrained decoding, not about the prompt.
_JSON_REFUSED = re.compile(
    r"response_format|guided|xgrammar|outlines|json_schema|structured output",
    re.IGNORECASE)

#: A refusal that names one of these is about the prompt's length against the model's
#: window. vLLM: "This model's maximum context length is 32768 tokens. However, you
#: requested 2000 output tokens and your prompt contains at least 30769 input tokens" —
#: measured against the cluster's RCA model on 2026-09-24; llama.cpp answers
#: ``exceed_context_size_error`` with ``n_ctx`` and ``n_prompt_tokens``.
_CONTEXT_REFUSED = re.compile(
    r"maximum context length|maximum model length|exceed_context_size"
    r"|context (size|window) (is|of|exceeded)",
    re.IGNORECASE)

#: Where the window's size is in such a refusal, and where the prompt's own count is —
#: ``exact`` or, the way current vLLM words it once a prompt is past the window and it
#: stopped counting, a lower bound.
_CONTEXT_LIMIT = re.compile(
    r"maximum (?:context|model) length (?:is|of) (\d+)|\"?n_ctx\"?\W{1,3}(\d+)",
    re.IGNORECASE)
_PROMPT_AT_LEAST = re.compile(r"contains at least (\d+) input tokens", re.IGNORECASE)
_PROMPT_EXACT = re.compile(
    r"(\d+) (?:tokens )?in the messages|has (\d+) input tokens|\(length (\d+)\)"
    r"|resulted in (\d+) tokens|\"?n_prompt_tokens\"?\W{1,3}(\d+)",
    re.IGNORECASE)

#: The longest a server's own ``Retry-After`` is honoured for. Past this the caller is
#: better served by a failure it can report than by a thread asleep on a busy gateway.
_RETRY_AFTER_CAP_S = 30.0


class ChatError(RuntimeError):
    """A model was asked and did not answer usefully."""


class BodyTooLarge(ChatError):
    """The request was refused for its size, by this client or by the far end.

    Its own class because it is the one failure a caller can do something about: assemble
    a smaller prompt and ask again. The client will not do that for them — cutting
    somebody else's prompt to fit is how a measurement goes missing without a receipt —
    so what it does is remember a limit now known to be too high and name it here.
    """


class ContextExceeded(ChatError):
    """The model refused the prompt for its length: prompt and reply overrun its window.

    Its own class for the reason ``BodyTooLarge`` is: a caller can build a smaller prompt
    and ask again, and the client will not cut one for it. The refusal is kept as numbers
    because the next prompt has to be sized in the server's tokens, which this client
    cannot count: ``limit_tokens`` is the window, ``prompt_tokens`` what the server counted
    this prompt as, and ``exact`` whether that count is the whole prompt or — the way vLLM
    words it once a prompt is past the window and it has stopped counting — a lower bound.
    Any of them is ``None`` when the refusal did not say.
    """

    def __init__(self, message: str, limit_tokens: Optional[int] = None,
                 prompt_tokens: Optional[int] = None, exact: bool = False) -> None:
        super().__init__(message)
        self.limit_tokens = limit_tokens
        self.prompt_tokens = prompt_tokens
        self.exact = exact


class Truncated(ChatError):
    """The model stopped at ``max_tokens``: what came back is the start of an answer.

    Raised rather than returned because the first half of an answer parses more often
    than one would hope — a brace-balanced object inside the reasoning that precedes the
    real one — and a report built on it reads as a whole answer. ``text`` keeps what did
    arrive, for a caller that wants to log it or ask again with more room.
    """

    def __init__(self, message: str, text: str = "") -> None:
        super().__init__(message)
        self.text = text


class Chat(Protocol):
    """What the agent stages need from a model, and nothing more."""

    name: str

    def complete(self, system: str, user: str, *, max_tokens: int = 800,
                 temperature: float = 0.0, want_json: Optional[bool] = None) -> str:
        """``want_json=False`` asks this once without constrained decoding; ``None``
        leaves the choice to the client."""
        ...


def wire_cost(text: str) -> int:
    """What this text costs inside a JSON request body: its escaped length.

    Not its own length. A payload built by a caller is a JSON document that is then
    serialized INTO another one as a string, so every quote in it is paid for twice and
    so is every newline. Measured over the 87 records of the 2026-09-21 store the
    difference is about a tenth, which is more than the margin a caller fitting a prompt
    to a gateway's body limit has to play with.
    """
    return len(json.dumps(text).encode("utf-8")) - 2


def room_for_payload(chat: Chat, system: str, *,
                     max_tokens: int = 800) -> Optional[int]:
    """How much of a request body is left for the payload, beside this system prompt.

    In ``wire_cost`` bytes, and ``None`` from a transport that has no limit to state —
    a stub in a test, or a client talking to an endpoint with no gateway in front of it.
    Asked of the transport rather than assumed by the caller, because what the limit
    applies to is the whole body: the model name, the generation parameters, the JSON
    around all of it, and a system prompt the caller does not control the size of.

    Why a caller has to ask at all: the payload cap in ``render`` bounds one message of
    a request, and a gateway bounds the request. Those were never reconciled, and the
    system prompt in this pipeline is the larger of the two messages — 22392 B of legend
    and task against a 9800 B payload cap, inside a 32 KiB limit at the cluster's Envoy.
    The sum had about a kilobyte of headroom nobody had measured, so the day the legend
    grew by a rule and its four lines of explanation, every large record went over: 29 of
    39 reports in one round and 5 of 6 in the next came back as transcriptions of the
    detector's own measurements, and the round before that — same code, smaller legend —
    had answered all 78. Nothing in the pipeline was watching the total.
    """
    ask = getattr(chat, "room_for_payload", None)
    return ask(system, max_tokens=max_tokens) if callable(ask) else None


class _Refused(Exception):
    """A 400 from the endpoint: the request was understood and rejected."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class _Transient(ChatError):
    """A failure worth one more try: nothing was refused, the far end was not there."""

    def __init__(self, message: str, wait_s: float = 0.0) -> None:
        super().__init__(message)
        self.wait_s = wait_s


@dataclass
class OpenAICompatChat:
    """An OpenAI-shaped ``/v1/chat/completions`` endpoint: vLLM, KServe, llama.cpp.

    ``base_url`` may be given with or without a trailing ``/v1``, and with the full
    completions path, because all three are what an operator has in their shell history
    from testing the server with ``curl``. They are normalised to one endpoint here
    rather than producing a 404 that looks like an unloaded model.

    ``max_body_bytes`` exists because a gateway in front of the model may refuse a
    large body with a 413 that looks exactly like a model failure. Checking locally
    turns that into a stated number in the log instead of an unexplained refusal at
    the far end. It starts at what no prompt this pipeline builds will reach and comes
    down to a measured value the first time a route refuses one, because a low guess is
    indistinguishable, from the caller's side, from a real limit — and it is paid for in
    measurements left out of every prompt.
    """

    base_url: str
    model: str
    api_key: Optional[str] = None
    timeout_s: float = 180.0
    max_body_bytes: int = 1024 * 1024
    name: str = ""
    system_mode: str = AUTO
    want_json: bool = True
    #: What negotiation gave up on, in the order it was given up. Read by tests and
    #: worth a look when a report is thinner than the same model produced yesterday.
    conceded: List[str] = field(default_factory=list)
    #: A transient failure is asked again this many times, after ``retry_backoff_s`` and
    #: then twice that. See the module docstring for what counts as transient.
    retries: int = 2
    retry_backoff_s: float = 1.0
    #: The most recent ``complete()``, or ``None`` before the first: ``finish_reason``,
    #: ``prompt_tokens``, ``completion_tokens``, ``latency_s``, ``model`` (as the server
    #: named itself), ``attempts`` and ``error`` (``None`` on success). Set whether the
    #: call answered or raised, so a thin report can say what its model cost and why.
    last_call: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.system_mode not in SYSTEM_MODES:
            raise ValueError(f"system_mode must be one of {SYSTEM_MODES}")
        self.base_url = self.base_url.rstrip("/")
        for tail in ("/chat/completions", "/completions"):
            if self.base_url.endswith(tail):
                self.base_url = self.base_url[: -len(tail)]
        self.base_url = self.base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[: -len("/v1")]
        self.name = self.name or f"{self.model}@{self.base_url}"

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    def complete(self, system: str, user: str, *, max_tokens: int = 800,
                 temperature: float = 0.0, want_json: Optional[bool] = None) -> str:
        """One question, and up to two concessions about how to ask it.

        ``want_json`` is for this call only. ``None`` asks the way negotiation left the
        client; ``False`` sends this one request without ``response_format``, and JSON
        mode stays as negotiated for every call after. A grammar can hold a model that
        slipped inside its own JSON — one missing ``]`` — to whitespace until
        ``max_tokens``, where the same prompt asked in words finishes cleanly, so a
        caller that saw that happen needs to ask once in words without giving the mode
        up for good. ``True`` cannot bring back what the operator or a refusal turned
        off.
        """
        started = time.monotonic()
        call: Dict[str, Any] = {"finish_reason": None, "prompt_tokens": None,
                                "completion_tokens": None, "model": self.model,
                                "attempts": 0, "error": None}
        try:
            while True:
                constrained = self.want_json and want_json is not False
                try:
                    return self._post(self._payload(system, user, max_tokens,
                                                    temperature, constrained), call)
                except _Refused as refused:
                    if not self._concede(refused.detail, constrained):
                        raise ChatError(f"{self.name} returned 400: {refused.detail}") \
                            from refused
        except ChatError as exc:
            call["error"] = str(exc)
            raise
        finally:
            self.last_call = dict(call, latency_s=round(time.monotonic() - started, 3))

    def room_for_payload(self, system: str, *, max_tokens: int = 800,
                         temperature: float = 0.0) -> int:
        """How many ``wire_cost`` bytes of payload this body still has room for.

        Measured on the real thing: the request this client would send with an empty user
        turn, serialized exactly as ``_post`` serializes it. So it accounts for the
        escaping of the system prompt, for ``response_format`` if it survived negotiation,
        and for the fold separator if the system message did not — a folded prompt and a
        separate one do not cost the same, and the concession happens at run time.
        """
        empty = self._payload(system, "", max_tokens, temperature)
        return max(self.max_body_bytes
                   - len(json.dumps(empty).encode("utf-8")), 0)

    # -- the request -------------------------------------------------------
    def _payload(self, system: str, user: str, max_tokens: int,
                 temperature: float,
                 constrained: Optional[bool] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(system, user),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.want_json if constrained is None else constrained:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _messages(self, system: str, user: str) -> List[Dict[str, str]]:
        if self.system_mode == FOLD:
            return [{"role": "user", "content": system + FOLD_SEPARATOR + user}]
        return [{"role": "system", "content": system},
                {"role": "user", "content": user}]

    def _post(self, payload: Dict[str, Any], call: Dict[str, Any]) -> str:
        body = json.dumps(payload).encode("utf-8")
        if len(body) > self.max_body_bytes:
            raise BodyTooLarge(f"prompt is {len(body)} B, over the "
                               f"{self.max_body_bytes} B body limit for {self.name}")
        request = urllib.request.Request(
            self.endpoint, data=body,
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.api_key}"}
                        if self.api_key else {})})
        pause = self.retry_backoff_s
        attempt = 0
        while True:
            attempt += 1
            call["attempts"] += 1
            try:
                return self._answer(self._send(request, len(body)), call)
            except _Transient as exc:
                if attempt > max(self.retries, 0):
                    raise ChatError(str(exc)) from exc
                time.sleep(max(pause, exc.wait_s))
                pause *= 2

    def _send(self, request: urllib.request.Request, size: int) -> Any:
        """One HTTP attempt, its failure sorted into refused, too large, or worth a retry."""
        try:
            require_http(request.full_url)
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response: # nosec B310 - scheme checked by require_http
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:400].decode("utf-8", "replace")
            if exc.code == 400 and _CONTEXT_REFUSED.search(detail):
                raise _context_exceeded(self.name, detail) from exc
            if exc.code == 400:
                raise _Refused(detail) from exc
            if exc.code == 413:
                raise self._too_large(size, detail) from exc
            message = f"{self.name} returned {exc.code}: {detail}"
            if exc.code == 429 or 500 <= exc.code < 600:
                raise _Transient(message, _retry_after(exc.headers)) from exc
            raise ChatError(message) from exc
        except (urllib.error.URLError, TimeoutError, OSError,
                http.client.HTTPException) as exc:
            message = f"{self.name} unreachable: {exc}"
            if _transient(exc):
                raise _Transient(message) from exc
            raise ChatError(message) from exc
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise ChatError(f"{self.name} answered with something that is not JSON: "
                            f"{raw[:200].decode('utf-8', 'replace')}") from exc

    def _answer(self, data: Any, call: Dict[str, Any]) -> str:
        """The reply's text, or the reason there is none worth using."""
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            call["prompt_tokens"] = usage.get("prompt_tokens")
            call["completion_tokens"] = usage.get("completion_tokens")
        if isinstance(data, dict) and data.get("model"):
            call["model"] = data["model"]
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ChatError(f"{self.name} returned no message: {data}") from exc
        call["finish_reason"] = choice.get("finish_reason")
        if call["finish_reason"] == "length":
            spent = call["completion_tokens"]
            raise Truncated(f"{self.name} stopped at max_tokens"
                            f"{'' if spent is None else f' after {spent} tokens'}: "
                            f"the answer is cut off", _strip_sentinels(content))
        return _strip_sentinels(content)

    # -- the negotiation ---------------------------------------------------
    def _too_large(self, sent: int, detail: str) -> BodyTooLarge:
        """Learn a limit from a refusal, and hand the caller a number to build inside.

        A 413 says the body was too big and not how big is allowed, so what is known is an
        upper bound: the limit is below what was just sent. The new ceiling is a step under
        that rather than one byte under it, because gateways are configured in round
        numbers — a limit of 32768 refusing a 33540-byte body would otherwise be re-learnt
        one byte at a time, and every step is a prompt rebuilt.
        """
        learnt = max(int(sent * _BODY_BACKOFF), _BODY_FLOOR)
        if learnt < self.max_body_bytes:
            self._give_up(f"a body of {sent} B",
                          f"holding this route to {learnt} B", max_body_bytes=learnt)
        return BodyTooLarge(f"{self.name} refused {sent} B as too large: {detail}")

    def _concede(self, detail: str, asked_json: bool = True) -> bool:
        """Give up the one feature this refusal was about. Once each, then stop.

        Only ``AUTO`` negotiates the system message: an operator who passed ``separate``
        did so because this endpoint answers unhelpfully about it, and quietly folding
        anyway would leave the flag doing nothing. JSON mode is only given up by a refusal
        of a request that asked for it.
        """
        if self.system_mode == AUTO and _SYSTEM_REFUSED.search(detail):
            return self._give_up("a separate system message",
                                 "folding it into the user turn",
                                 system_mode=FOLD)
        if asked_json and self.want_json and _JSON_REFUSED.search(detail):
            return self._give_up("constrained JSON decoding",
                                 "asking for JSON in words only",
                                 want_json=False)
        return False

    def _give_up(self, what: str, instead: str, **change: Any) -> bool:
        for key, value in change.items():
            setattr(self, key, value)
        self.conceded.append(what)
        print(f"[llm] {self.name} refused {what}; {instead}",
              file=sys.stderr, flush=True)
        return True


def extract_json(text: str, keys: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Pull one JSON object out of whatever a small model wrapped it in.

    Fenced blocks, a sentence of preamble, a trailing apology, a paragraph of reasoning
    that itself contains braces — all common, none worth a retry. Candidates are decoded
    from each opening brace in turn, so a preamble mentioning ``{"tool": ...}`` does not
    swallow the object that follows it.

    Without ``keys`` the first object wins. With them, the object holding the most of
    those keys does — ties go to the earliest, and a reply where none holds any still
    gives its first object — because a model that quotes an example before its answer
    (``in the form {"verdict": ...}``) otherwise has the example read as the answer.

    What is NOT done here is repairing malformed JSON: a caller that cannot parse the
    answer treats the stage as unavailable and continues without it, which is honest,
    where a guessed repair would put invented structure into a report.
    """
    wanted = (keys,) if isinstance(keys, str) else tuple(keys or ())
    best: Optional[Dict[str, Any]] = None
    best_score = -1
    for source, index in _starts(text):
        try:
            parsed, _ = json.JSONDecoder().raw_decode(source, index)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        if not wanted:
            return parsed
        score = sum(1 for key in wanted if key in parsed)
        if score > best_score:
            best, best_score = parsed, score
            if score == len(wanted):
                break
    if best is not None:
        return best
    if "{" not in text:
        raise ChatError("no JSON object in the reply")
    raise ChatError("no parsable JSON object in the reply")


def _starts(text: str) -> Iterator[Tuple[str, int]]:
    """Every place an object could begin: fenced blocks first, then each brace.

    Offsets rather than slices, so a long reply is scanned without copying it once per
    brace it contains.
    """
    for match in re.finditer(r"```(?:json)?\s*(\{.*?)\s*```", text, re.S):
        yield match.group(1), 0
    for index, char in enumerate(text):
        if char == "{":
            yield text, index


def _context_exceeded(name: str, detail: str) -> ContextExceeded:
    """A window refusal, with whatever numbers it gave."""
    def first(pattern: "re.Pattern[str]") -> Optional[int]:
        match = pattern.search(detail)
        return None if match is None else int(next(g for g in match.groups() if g))

    exact = first(_PROMPT_EXACT)
    return ContextExceeded(
        f"{name} refused the prompt as longer than its context window: {detail}",
        limit_tokens=first(_CONTEXT_LIMIT),
        prompt_tokens=exact if exact is not None else first(_PROMPT_AT_LEAST),
        exact=exact is not None)


def _strip_sentinels(text: str) -> str:
    for sentinel in _SENTINELS:
        text = text.replace(sentinel, "")
    return text.strip()


def _transient(exc: BaseException) -> bool:
    """A refused, reset or dropped connection — not a timeout, not a bad address."""
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return isinstance(reason, (ConnectionError, http.client.HTTPException))


def _retry_after(headers: Any) -> float:
    """A server's own ``Retry-After`` in seconds, capped; 0 when it gave none to read."""
    try:
        value = float((headers or {}).get("Retry-After") or 0)
    except (TypeError, ValueError):
        return 0.0
    return min(max(value, 0.0), _RETRY_AFTER_CAP_S)
