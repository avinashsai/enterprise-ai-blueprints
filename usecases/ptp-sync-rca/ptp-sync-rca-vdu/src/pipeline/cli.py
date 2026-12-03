# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""One entry point for every part of the pipeline: ``python -m pipeline <command>``.

The commands split along the same seam the deployment does. ``station``, ``tools`` and
``receiver`` are the long-running processes — the first two on the base station, the
third on the analyst box; ``detect``, ``enrich``, ``analyze`` and ``report`` are the same
stages run once over a file so that each can be inspected on its own; ``wall`` and
``lab`` are the two operator surfaces, the first a read-only view of what the store
holds and the second the one place in this pipeline that can change a station; ``sim``
is a simulated station for a deployment that has none (``pipeline.sim``); and ``demo``
runs the whole thing against fixtures in a temporary directory, which is how this
pipeline is developed while the real station is unreachable.

Nothing here contains logic. If a command needs more than assembling objects and
printing what came back, the missing part belongs in a stage.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import threading
from typing import List, Optional, Sequence

from . import dashboard, flow, lab
from .contracts import Observation, dumps, schema_hash
from .detect import trace
from .detect.detector import DETECTOR, Detector
from .detect.profile import Profile
from .detect.rules import RULES
from .evidence import mcp
from .evidence.host import FixtureHost, Host, LocalHost
from .evidence.plan import DEFAULT_LIMIT
from .evidence.toolserver import LocalTools, ToolAccess
from .guide import guide_sha, guide_text
from .llm import AUTO, SYSTEM_MODES, Chat, OpenAICompatChat
from .rca import report as markdown
from .rca.analyst import Analyst, ModelAnalyst, TranscriptAnalyst
from .rca.kb import ChainKb, FileKb, KnowledgeBase, NoKb
from .rca.mediator import HttpEvidenceSource, LocalEvidenceSource
from .render import approx_tokens
from .runtime import AnalystRuntime, StationRuntime, seed_from
from .transport import http
from .transport.shipper import HttpTransport, LocalTransport, Shipper
from .transport.store import Store

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: The package itself, which carries its data: the station profiles and the notes.
PACKAGE = os.path.dirname(os.path.abspath(__file__))
#: The station this pipeline runs on. Another station passes its own ``--profile``.
DEFAULT_PROFILE = os.path.join(PACKAGE, "du_profiles", "ptp-gnrd.json")
#: The synthetic station ``demo`` generates logs for; it lives with those fixtures.
DEMO_PROFILE = os.path.join(ROOT, "fixtures", "station.json")
DEFAULT_KB = os.path.join(PACKAGE, "anomaly_notes")
#: The gateway config ``--kb erag:`` means: ``NP_ERAG_CONFIG``, or else ``oss/`` beside
#: this tree. It is never committed, because it carries an OAuth client secret; one file
#: per box, not one per tree.
DEFAULT_ERAG_CONFIG = os.environ.get("NP_ERAG_CONFIG") or os.path.normpath(
    os.path.join(ROOT, os.pardir, "oss", "cluster_config.json"))
#: How long one model call may take, for either agent, unless ``--llm-timeout`` says.
LLM_TIMEOUT_S = 180.0


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_guide(args: argparse.Namespace) -> int:
    """Print the legend every agent in this pipeline is given."""
    print(guide_text())
    print(f"guide sha {guide_sha()} · contract hash {schema_hash()} · "
          f"detector {DETECTOR}")
    return 0


def cmd_detect(args: argparse.Namespace) -> int:
    """Replay a log through the detector and print the records it would emit."""
    profile = _profile(args)
    detector = _watched(Detector(profile, boot_id=args.boot_id, live=False),
                        args, profile, live=False)
    _seed_config(detector, args, mid_log=False)
    records = detector.feed_all(_lines(args.log))
    last = detector.finish()
    if last is not None:
        records.append(last)
    store = Store(args.store) if args.store else None
    for record in records:
        if store is not None:
            store.put_observation(record, replace=True)
        print(_headline(record))
        for line in _detail_lines(record):
            print(line)
        if args.json:
            print(dumps(record, indent=1))
    print(f"\n{len(records)} record(s) from {args.log}"
          + (f", stored under {args.store}" if store else ""))
    if not records:
        print("nothing to report: no rule fired and no check was blocked")
    return 0


def cmd_enrich(args: argparse.Namespace) -> int:
    """Detect, then gather the evidence each record calls for."""
    profile = _profile(args)
    host = _host(args)
    runtime = StationRuntime(
        detector=_watched(Detector(profile, boot_id=args.boot_id), args,
                          profile, live=False),
        host=host, store=Store(args.store),
        chat=_chat(args.evidence_llm, "evidence-llm", args), limit=args.limit,
        tools=_tools(args, host))
    _seed_config(runtime.detector, args, mid_log=False)
    pairs = runtime.replay(_lines(args.log))
    for record, collected in pairs:
        print(_headline(record))
        for line in _bundle_lines(collected.bundle):
            print(line)
    print(f"\n{len(pairs)} record(s) enriched into {args.store}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    """Form an opinion about what is stored, and write the report beside it."""
    store = Store(args.store)
    runtime = AnalystRuntime(store, _analyst(args))
    targets = [args.incident] if args.incident else store.incidents()
    if not targets:
        print(f"no incidents under {args.store}")
        return 1
    for incident_id in targets:
        result = runtime.analyse(incident_id, args.seq)
        if result is None:
            print(f"{incident_id}: nothing stored to analyse")
            continue
        report, path = result
        print(f"{report.analyst_severity.value.upper():8} {incident_id} -> {path}")
        if args.print_report:
            print()
            print(_text(path))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Re-render a stored report as markdown. No model, no measurement."""
    store = Store(args.store)
    targets = [args.incident] if args.incident else store.incidents()
    for incident_id in targets:
        text = markdown.from_envelope(store.load(incident_id), args.seq,
                                      store.details(incident_id))
        if text is None:
            print(f"{incident_id}: no report stored — run `analyze` first")
            continue
        print(text)
    return 0


def cmd_station(args: argparse.Namespace) -> int:
    """The base-station process: tail, detect, enrich, ship."""
    if args.flow and not args.serve:
        raise SystemExit("--flow needs --serve PORT: the beats are published on the "
                         "node's read-only GET /flow, and without that socket nothing "
                         "can ever read them")
    host = _host(args)
    store = Store(args.store)
    profile = _profile(args)
    shipper = (Shipper(HttpTransport(args.to, timeout_s=args.send_timeout), args.spool,
                       notify=lambda line: print(f"[station] {line}", file=sys.stderr,
                                                 flush=True))
               if args.to else None)
    tools = _tools(args, host)
    runtime = StationRuntime(
        detector=_watched(Detector(profile, boot_id=args.boot_id, live=not args.once),
                          args, profile, live=not args.once),
        host=host, store=store, shipper=shipper,
        chat=_chat(args.evidence_llm, "evidence-llm", args), limit=args.limit,
        tools=tools, baseline_every_s=args.baseline_every,
        on_record=lambda record, collected: print(_headline(record), flush=True))
    if args.sim_control:
        # A simulated station: graded only while the simulator's daemons run, each run
        # from a fresh detector. It starts paused, until the feed says they started.
        runtime.sim_detector = lambda: _watched(
            Detector(profile, boot_id=args.boot_id, live=True), args, profile, live=True)
        runtime.paused = True
    # Before the node is built: ``watching`` decorates the tools and the shipper's
    # transport, and a node handed a log the runtime has not been given would publish an
    # empty ring beside a pipeline that never beat.
    beats = flow.FlowLog(flow.STATION, boot_id=args.boot_id or None) if args.flow else None
    runtime.watching(beats)

    if args.serve:
        source = LocalEvidenceSource(store, host, tools=runtime.tools)
        node = http.Node((args.serve_bind, args.serve), source=source, flow=beats)
        threading.Thread(target=node.serve_forever, daemon=True).start()
        print(f"[station] loopback on {args.serve_bind}:{args.serve}"
              + (", publishing /flow for a visualiser" if beats else ""), flush=True)
    print(f"[station] {'replaying' if args.once else 'following'} {args.log}"
          + (f", shipping to {args.to}" if args.to else ", not shipping anywhere"),
          flush=True)
    if args.to:
        _check_peer("station", "receiver", args.to)
    _seed_config(runtime.detector, args,
                 mid_log=not args.once and not args.from_start)
    if args.once:
        runtime.replay(_lines(args.log))
        return 0
    try:
        runtime.tail(args.log, from_start=args.from_start)
    except KeyboardInterrupt:
        print(f"\n[station] stopped; {runtime.shipped} record(s) shipped, "
              f"{shipper.queued() if shipper else 0} queued")
    return 0


def cmd_dpll_feed(args: argparse.Namespace) -> int:
    """The station's DPLL changes as log lines, for the detector's feed. Read-only."""
    from . import dpll_feed
    profile = _profile(args)
    ids = tuple(profile.dpll_clock_ids)
    print(f"[dpll-feed] writing {args.out}; DPLLs "
          + (", ".join(ids) if ids else "all (the profile names none)"), flush=True)
    dpll_feed.run(args.out, ids, dpll=args.dpll, snapshot_s=args.snapshot_s,
                  log=lambda line: print(line, flush=True))
    return 0


def cmd_sim(args: argparse.Namespace) -> int:
    """A simulated station: its daemons' logs, and the answers to its tools' commands.

    For a deployment with no PTP station behind it. Run it on the vDU box in place of
    the daemons, point the feed at ``--out`` and the tool server at it with ``--sim``;
    its daemons start when the lab presses start. Nothing it does touches this machine.
    """
    from .sim import server
    from .sim.station import SimStation
    profile = _profile(args)
    station = SimStation(profile, args.out,
                         say=lambda line: print(line, flush=True))
    if args.autostart:
        station.start()
    server.serve(station, host=args.bind, port=args.port,
                 log=lambda line: print(line, flush=True))
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    """The evidence tools as their own process, spoken to over MCP.

    Run it on the station, beside the station process. It is the only process here that
    touches the machine, so it is the window to watch when the question is what was run;
    and because it speaks MCP, anything else that speaks MCP can ask it for a measurement
    without going through a detector.
    """
    profile = _profile(args)
    ceiling = mcp.Ceiling.from_profile(profile, boot_id=args.boot_id or "")
    mcp.serve(args.bind, args.port, LocalTools(_host(args)), ceiling,
              verbose=int(args.verbose or 0))
    return 0


def cmd_receiver(args: argparse.Namespace) -> int:
    """The analyst-side process: accept documents, analyse, keep the reports."""
    store = Store(args.store)
    runtime = AnalystRuntime(store, _analyst(args),
                             on_report=lambda report, path: print(
                                 f"[analyst] {report.analyst_severity.value.upper()} "
                                 f"{report.incident_id} -> {path}", flush=True),
                             accept_reports=args.accept_reports)
    # ``--lab`` needs the beats, so it implies them: a visualiser whose analyst lane is
    # permanently dark would be read as a pipeline that never got the document.
    beats = (flow.FlowLog(flow.ANALYST) if args.flow or args.lab else None)
    runtime.watching(beats)
    if args.lab:
        # The analyst half is this process; the station half is polled over the same base
        # URL the evidence loopback already uses, and its own ``--flow`` publishes it.
        pair = lab.Lab(lab.Source(flow.STATION, url=args.station or ""),
                       lab.Source(flow.ANALYST, log=beats), store=store)
        pair.injector = _lab_injector(pair.log, args.lab_inject, args.lab_bind, args)
        lab.start(pair, host=args.lab_bind, port=args.lab,
                  hosts=args.lab_allow_host or ())
    if args.sweep_s:
        threading.Thread(target=runtime.watch, args=(args.sweep_s,),
                         daemon=True).start()
    if args.dashboard:
        # Its own socket, on loopback by default. The wall is a view of the store and
        # shares nothing else with the ingest path, so a browser polling it cannot
        # delay a record — and the operator's port is not the station's port.
        dashboard.start(store, host=args.dashboard_bind, port=args.dashboard,
                        kb_panel_url=args.kb_panel or "",
                        read_only=args.dashboard_read_only,
                        hosts=args.dashboard_allow_host or (),
                        lab_url=args.lab_url)
    print(f"[analyst] {runtime.analyst.name}, store {args.store}",
          flush=True)
    if args.station:
        _check_peer("analyst", "station", args.station)
    # The worker before the socket: a document accepted before it runs would be analysed
    # inside its own POST, which is the wait the worker exists to take off the station.
    runtime.start()
    try:
        http.serve(args.bind, args.port, receiver=runtime.receiver(), flow=beats)
    finally:
        # The one in hand counts too if it did not finish in time: its thread dies with
        # the process, and the record is left without a report like the queued ones.
        finished = runtime.stop()
        unfinished = ((runtime.worker.waiting() if runtime.worker else 0)
                      + (0 if finished else 1))
        if unfinished:
            print(f"[analyst] stopped with {unfinished} analysis(es) unfinished; the next "
                  f"start's sweep picks them up", flush=True)
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    """Fetch the full output of one tool call, by ref or by tool name."""
    if args.station:
        text = HttpEvidenceSource(args.station).detail(args.incident, args.ref)
        if text is None:
            print(f"the station has nothing stored for {args.ref} "
                  f"under {args.incident}", file=sys.stderr)
            return 1
        print(text)
        return 0

    store = Store(args.store)
    found = store.find_detail(args.incident, args.ref)
    if found is not None:
        print(found[1])
        return 0
    print(_why_no_detail(store, args.incident, args.ref), file=sys.stderr)
    return 1


def _why_no_detail(store: Store, incident_id: str, ref: str) -> str:
    """Which of the three empty answers this is.

    A tool that ran and returned nothing is a measurement; a tool that never ran is a
    gap in what was looked at. Printing one sentence for both would undo the distinction
    the whole pipeline is built to keep.
    """
    envelope = store.load(incident_id)
    if envelope.latest is None:
        known = ", ".join(store.incidents()) or "none"
        return f"no incident {incident_id} in {store.root} (have: {known})"
    ran = [item for bundle in envelope.bundles for item in bundle.items
           if ref == item.tool or item.tool in ref]
    if ran:
        last = ran[-1]
        return (f"{last.tool} ran at {last.started_mono_s} s and stored no output "
                f"(status {last.status.value}); its summary is all there is: "
                f"{last.summary}")
    held = ", ".join(store.details(incident_id)) or "none"
    return (f"no tool named {ref} ran for {incident_id}; "
            f"output is held for: {held}")


def cmd_wall(args: argparse.Namespace) -> int:
    """Serve the incident wall over a store that is already on disk."""
    store = Store(args.store)
    incidents = store.incidents()
    print(f"[dashboard] {len(incidents)} incident(s) in {store.root}"
          + (f": {', '.join(incidents[:4])}" if incidents else " — nothing to show yet"))
    dashboard.serve(store, host=args.dashboard_bind, port=args.dashboard or 8081,
                    kb_panel_url=args.kb_panel or "",
                    read_only=args.dashboard_read_only,
                    hosts=args.dashboard_allow_host or (),
                    lab_url=args.lab_url)
    return 0


def cmd_lab(args: argparse.Namespace) -> int:
    """The flow visualiser: press a fault on the station's own menu and watch it land.

    Its own process, off to the side of both halves: it polls each one's read-only flow
    route and owns neither. Run it where the ssh key to the station is, because that is
    what ``--inject`` needs — and leave it on loopback, because that is what ``--inject``
    can do.
    """
    if not args.station and not args.analyst:
        raise SystemExit(
            "the lab needs at least one half to watch: --station URL and/or --analyst URL. "
            "Give each one's base address (http://host:8081), not its /flow route — and "
            "start that half with --flow, or it publishes nothing to watch.")
    pair = lab.Lab(lab.Source(flow.STATION, url=args.station or ""),
                   lab.Source(flow.ANALYST, url=args.analyst or ""),
                   store=Store(args.store) if args.store else None)
    pair.injector = _lab_injector(pair.log, args.inject, args.bind, args)
    lab.serve(pair, host=args.bind, port=args.port, poll_ms=args.poll_ms,
              hosts=args.allow_host or (), wall_url=args.wall_url)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """The whole pipeline, both halves, in this process, against fixtures."""
    fake_host, synth_ptp = _fixture_modules()
    if args.scenario not in ("all", *synth_ptp.SCENARIOS):
        raise SystemExit(f"unknown scenario {args.scenario!r}; have "
                         f"{', '.join(sorted(synth_ptp.SCENARIOS))}")
    names = list(synth_ptp.SCENARIOS) if args.scenario == "all" else [args.scenario]
    work = args.work or tempfile.mkdtemp(prefix="np-demo-")
    os.makedirs(work, exist_ok=True)
    if not os.path.isdir(fake_host.ROOT):
        print(f"building station fixtures in {fake_host.ROOT}")
        fake_host.build()

    profile = _profile(args)
    for name in names:
        scenario = synth_ptp.build(name, style=args.style)
        state = fake_host.FOR_SCENARIO.get(name, "healthy")
        station_store = Store(os.path.join(work, name, "station"))
        analyst_store = Store(os.path.join(work, name, "analyst"))
        host = FixtureHost(os.path.join(fake_host.ROOT, state))
        tools = _tools(args, host)

        analyst_runtime = AnalystRuntime(
            analyst_store,
            _analyst(args, source=LocalEvidenceSource(station_store, host,
                                                     tools=tools)))
        shipper = Shipper(LocalTransport(analyst_runtime.receiver()),
                          os.path.join(work, name, "spool"))
        station = StationRuntime(
            detector=_watched(Detector(profile, boot_id=f"demo-{name}"), args,
                              profile, live=False),
            host=host, store=station_store, shipper=shipper,
            chat=_chat(args.evidence_llm, "evidence-llm", args), limit=args.limit,
            tools=tools)

        print(f"\n=== {name}: {scenario.note}")
        print(f"    station state {state!r}, {len(scenario.lines)} log lines, "
              f"fault injected at {scenario.injected_at_mono_s}")
        pairs = station.replay(list(scenario.lines))
        if not pairs:
            print("    no record emitted — expected only for the control case")
            continue
        for record, collected in pairs:
            print(f"    {_headline(record)}")
            for line in _bundle_lines(collected.bundle):
                print(f"    {line}")
        if shipper.queued():
            print(f"    !! {shipper.queued()} document(s) undelivered: "
                  f"{shipper.last_error}")
        for incident_id in analyst_store.incidents():
            text = markdown.from_envelope(analyst_store.load(incident_id))
            if text is None:
                print(f"    {incident_id}: no report")
                continue
            if args.print_report:
                print()
                print(text)
            else:
                print(f"    report for {incident_id}: "
                      f"{len(text.encode('utf-8'))} B of markdown")
    print(f"\nwork kept in {work}")
    return 0


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def _profile(args: argparse.Namespace) -> Profile:
    try:
        return Profile.load(args.profile)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read profile {args.profile}: {exc}") from exc


def _host(args: argparse.Namespace) -> Host:
    """A station made of files, a simulated one, or this machine."""
    if getattr(args, "sim", None):
        from .sim.host import SimHost
        return SimHost(args.sim, state_dir=getattr(args, "state_dir", None))
    if args.fixtures:
        return FixtureHost(args.fixtures)
    return LocalHost(state_dir=getattr(args, "state_dir", None))


def _tools(args: argparse.Namespace, host: Host) -> ToolAccess:
    """Where the measurements are taken: in this process, or on the MCP tool server.

    The tool list is fetched here, at startup, rather than at the first record: a station
    whose tool server is not running should say so while somebody is still watching it
    start, and the answer also tells the planner what the other process actually has.
    """
    url = getattr(args, "tools", None)
    if not url:
        return LocalTools(host)
    access = mcp.RemoteTools(url)
    names = sorted(access.specs())
    print(f"[station] evidence tools on {access.url}: {len(names)} tool(s)"
          + (f" — {', '.join(names)}" if names else ""), flush=True)
    return access


def _lab_injector(log: flow.FlowLog, enabled: bool, bind: str,
                  args: argparse.Namespace) -> lab.Injector:
    """The fault trigger, and the one warning that has to go with it.

    Building it reads the station's open menus over ssh, so whatever the operator has
    running right now is on the protected list before any browser exists to press
    anything. A simulated station (``--sim``) has no menu and no ssh: its trigger presses
    the simulator, and is on whether or not ``--inject`` was given.
    """
    if getattr(args, "sim", None):
        from .sim.control import SimInjector
        print(f"[lab] the station is SIMULATED: the trigger presses the simulator at "
              f"{args.sim}", flush=True)
        return SimInjector(log, args.sim)
    if enabled and bind not in ("127.0.0.1", "localhost", "::1"):
        print(f"[lab] WARNING: the fault trigger is enabled on {bind}, which is not "
              f"loopback. Its guards stop OTHER pages from pressing it; they do not stop "
              f"anybody who can load this one, and what it presses is a live base "
              f"station.", flush=True)
    return lab.Injector(log, enabled=enabled,
                        deadman_s=getattr(args, "deadman_s", lab.DEADMAN_S),
                        remote_iface=getattr(args, "remote_iface", "") or "")


def _check_peer(me: str, peer: str, url: str) -> None:
    """Say, while somebody is watching the start, whether the other half matches."""
    problems = http.check_peer(url)
    if not problems:
        print(f"[{me}] {peer} at {url} runs the same contract, guide and code",
              flush=True)
    for problem in problems:
        print(f"[{me}] WARNING: {peer} at {url}: {problem}", flush=True)


def _seed_config(detector: Detector, args: argparse.Namespace,
                 mid_log: bool) -> None:
    """Learn the daemons' printed configuration before the first tick can need it.

    A station joining a log in progress skips past the lines where linuxptp printed its
    domain, and a merged feed created by the operator does not contain them at all — so
    when the feed is joined mid-log it is scanned for them by default, and
    ``--seed-config`` points at the daemons' own logs when the feed is a merge of them.
    Reading a log from its beginning needs none of this: the lines arrive as part of the
    stream, and a replay is only short of them when the file itself is an excerpt — which
    the operator has to say, because nothing in the file admits it.
    """
    paths = list(getattr(args, "seed_config", None) or [])
    if not paths and mid_log:
        paths = [args.log]
    if not paths:
        return
    found = seed_from(detector, paths)
    where = ", ".join(paths)
    if found:
        print(f"[station] printed configuration: {found} item(s) from {where}",
              flush=True)
    else:
        print(f"[station] printed configuration: none found in {where} — tools that "
              f"need the PTP domain will say they had to fall back", flush=True)


def _chat(spec: Optional[str], flag: str,
          args: Optional[argparse.Namespace] = None) -> Optional[Chat]:
    """``MODEL@URL`` into a client, or nothing — every agent stage is optional."""
    if not spec:
        return None
    model, sep, url = spec.rpartition("@")
    if not sep or not model or not url:
        raise SystemExit(f"--{flag} wants MODEL@URL, got {spec!r}")
    return OpenAICompatChat(base_url=url, model=model,
                            api_key=os.environ.get("NP_LLM_KEY"),
                            timeout_s=getattr(args, "llm_timeout", LLM_TIMEOUT_S),
                            system_mode=getattr(args, "llm_system", AUTO),
                            want_json=not getattr(args, "llm_plain_json", False))


def _kb(args: argparse.Namespace) -> KnowledgeBase:
    """One or more knowledge bases, in the order they were named.

    ``--kb`` takes a comma-separated list because the two kinds answer different
    questions: a directory holds what somebody wrote about *this* fleet, and the RAG
    corpus holds every case anybody ever filed. Naming both is the normal deployment.
    """
    specs = [spec.strip() for spec in (args.kb or "").split(",") if spec.strip()]
    if not specs or specs == ["none"]:
        return NoKb()
    parts = [_one_kb(spec) for spec in specs]
    return parts[0] if len(parts) == 1 else ChainKb(parts)


def _one_kb(spec: str) -> KnowledgeBase:
    """``none``, a directory of notes, or a gateway config for Enterprise-RAG.

    A bare ``erag:`` means the config this repo already keeps for the cluster, so the
    common case does not need a path — and a config that cannot be read is fatal *here*,
    at startup, rather than silently at the first record: an operator who asked for the
    corpus should be told immediately if the file is wrong. A gateway that is merely
    down is not fatal; that is the KB's own business, and it degrades per search.
    """
    if spec == "none":
        return NoKb()
    if spec.startswith("erag:"):
        path = spec[len("erag:"):].strip() or DEFAULT_ERAG_CONFIG
        return _erag_kb(path)
    if os.path.isdir(spec):
        return FileKb(spec)
    if os.path.isfile(spec):
        return _erag_kb(spec)
    raise SystemExit(f"--kb {spec}: not a directory of notes, not a gateway config, "
                     "not 'none' and not 'erag:[path]'")


def _erag_kb(path: str) -> KnowledgeBase:
    from .rca.erag import ErAgError, kb_from_config
    try:
        return kb_from_config(path)
    except ErAgError as exc:
        raise SystemExit(f"--kb {path}: {exc}")


def _analyst(args: argparse.Namespace, source=None) -> Analyst:
    """A model where one was given, and otherwise a transcript that does not guess."""
    chat = _chat(getattr(args, "analyst_llm", None), "analyst-llm", args)
    if chat is None:
        return TranscriptAnalyst()
    if source is None and getattr(args, "station", None):
        source = HttpEvidenceSource(args.station)
    return ModelAnalyst(chat, _kb(args), source=source,
                        prompt_cap_tokens=getattr(args, "analyst_prompt_cap", None))


def _lines(path: str) -> List[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()
    except OSError as exc:
        raise SystemExit(f"cannot read {path}: {exc}") from exc


def _text(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _fixture_modules():
    """The fixture generators, imported only by the command that needs them."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    try:
        from fixtures import fake_host, synth_ptp    # noqa: PLC0415 - see the docstring
    except ImportError:
        raise SystemExit(f"demo needs the synthetic fixtures (fixtures/ beside pipeline/ in "
                         f"{ROOT}); they are development material and are not part of this "
                         f"tree") from None
    return fake_host, synth_ptp


# ---------------------------------------------------------------------------
# Watching the detector
# ---------------------------------------------------------------------------

class Watcher:
    """Prints what the detector saw, for somebody watching it work.

    A detector that is working correctly on a healthy station prints NOTHING, and an
    operator cannot tell that from a detector reading the wrong file, holding a stale
    incident, or grading a daemon that stopped logging an hour ago. Three levels, each
    a superset of the one before:

        -v      one line per measurement: offset, frequency, delay, and CLEAN / DIRTY /
                BLIND — plus the port transitions, the named notices, and every record
                the detector emits
        -vv     adds one line per tick: the decision, every daemon's state, ingest counters
        -vvv    adds every rule against every daemon with what it measured, and the
                daemon lines this level is the only one to show

    The tag on a measurement line comes from the tick that graded it, which is why the
    lines are held until that tick runs rather than printed as they are parsed: a line
    tagged with the previous tick's verdict would be wrong exactly at the moment the
    verdict changed, which is the moment being watched.

    Nothing here is shipped, stored or graded. It is the same numbers the rules read,
    printed for a person.
    """

    def __init__(self, level: int) -> None:
        self.level = level
        self._said_banner = False
        self._pending: List = []
        self._last_tag = trace.CLEAN

    def tick(self, view: trace.TickView) -> None:
        graded, self._pending = self._pending, []
        stream = trace.stream_lines(view, graded)
        tag, why = trace.verdict(view)
        if not stream and (tag != trace.CLEAN or f"{tag}{why}" != self._last_tag):
            # A tick with no new measurement in it. Printed when it is not clean, and
            # once when it becomes clean again: a station that stopped logging says
            # nothing by definition, and that silence is the finding.
            stream = [trace.tick_line(view)]
        self._last_tag = f"{tag}{why}"
        for line in stream:
            print(line, flush=True)
        decision = trace.decision_line(view)
        if decision is not None:
            print(decision, flush=True)
        if self.level >= 2:
            for line in trace.lines(view, self.level - 1):
                print(line, flush=True)

    def event(self, event) -> None:
        """Hold a parsed line until the tick that grades it, and pass the rest through."""
        self._pending.append(event)
        if self.level >= 3 and trace.only_at_ingest(event):
            print(trace.event_line(event), flush=True)

    def banner(self, profile: Profile, live: bool) -> None:
        """The thresholds in force, before anything is graded against them.

        Printed once. A grade is only interpretable next to the number it was compared
        with, and those numbers come from a profile file that the person reading the
        output usually has not opened.
        """
        if self._said_banner:
            return
        self._said_banner = True
        det = profile.detector

        def say(text: str) -> None:
            print(f"[detect] {text}", flush=True)

        say(f"station {profile.station}, profile {profile.profile_id}, {DETECTOR}, "
            f"{'live clock' if live else 'log clock (replay)'}")
        say(f"window {det.window_s:.0f} s, tick {det.tick_s:.0f} s, "
            f"min samples {det.min_samples}, breach {det.breach_of_last[0]} of the "
            f"last {det.breach_of_last[1]}, delay step {det.delay_step_ns:.0f} ns, "
            f"unparsed limit {det.unparsed_fraction:.0%}")
        for name, p in profile.processes.items():
            say(f"  {name:9} {p.role:14} every {p.sample_interval_s:g} s, "
                f"grace {p.grace_s:g} s, settle {p.settle_s:g} s, "
                f"budget {'none declared' if p.budget_ns is None else f'{p.budget_ns:g} ns'}"
                f", max adj "
                f"{'none declared' if p.max_adj_ppb is None else f'{p.max_adj_ppb:g} ppb'}")
        interval = profile.announce_interval_s
        say(f"announce interval "
            f"{'not in the profile' if interval is None else f'{interval:g} s'}, "
            f"devices {', '.join(profile.interfaces) or 'none'}"
            f"{' / ' + ', '.join(profile.pci_addresses) if profile.pci_addresses else ''}")
        say(f"{len(RULES)} rules: " + ", ".join(spec.id for spec in RULES))


def _watcher(args: argparse.Namespace) -> Optional[Watcher]:
    level = int(getattr(args, "verbose", 0) or 0)
    return Watcher(level) if level > 0 else None


def _watched(detector: Detector, args: argparse.Namespace, profile: Profile,
             live: bool) -> Detector:
    """Attach a watcher to a detector, when one was asked for."""
    watcher = _watcher(args)
    if watcher is None:
        return detector
    watcher.banner(profile, live=live)
    detector.on_tick = watcher.tick
    detector.on_event = watcher.event
    return detector


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def _headline(record: Observation) -> str:
    return (f"{record.severity.value.upper():8} seq{record.record_seq:<3} "
            f"{record.state.value:8} {record.emitted_because.value:14} "
            f"{record.headline}")


def _detail_lines(record: Observation) -> List[str]:
    out = [f"    {f.rule} on {f.process} since {f.since_mono_s:.1f} s "
           f"({f.severity.value}): "
           + ", ".join(f"{k}={v}" for k, v in sorted(f.fields.items()))
           for f in record.findings]
    out += [f"    abstained {a.code.value} on {a.subject}: {a.detail}"
            for a in record.abstentions]
    out += [f"    asks: {q}" for q in record.questions]
    return out


def _bundle_lines(bundle) -> List[str]:
    size = len(dumps(bundle).encode("utf-8"))
    out = [f"    {item.status.value:8} {item.tool:20} "
           f"{item.summary.splitlines()[0] if item.summary else ''}"
           for item in bundle.items]
    out.append(f"    bundle {size} B ~{approx_tokens(dumps(bundle))} tokens, "
               + ", ".join(f"{k}={v}" for k, v in sorted(bundle.counts.items()))
               + (f", agent: {bundle.agent}" if bundle.agent else ""))
    return out


# ---------------------------------------------------------------------------
# Argument surface
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline", description=__doc__.splitlines()[0])
    subs = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler, *groups: str, **kwargs) -> argparse.ArgumentParser:
        sub = subs.add_parser(name, help=(handler.__doc__ or "").splitlines()[0],
                              **kwargs)
        sub.set_defaults(handler=handler)
        for group in groups:
            _OPTIONS[group](sub)
        return sub

    add("guide", cmd_guide)

    detect = add("detect", cmd_detect, "detector", "log")
    detect.add_argument("--store", help="keep the records under this directory")
    detect.add_argument("--json", action="store_true", help="print each record in full")

    enrich = add("enrich", cmd_enrich, "detector", "log", "station")
    enrich.add_argument("--store", default="out/station")

    analyze = add("analyze", cmd_analyze, "analyst", "loopback")
    analyze.add_argument("--store", default="out/analyst")
    analyze.add_argument("--incident", help="one incident id; default is all of them")
    analyze.add_argument("--seq", type=int, help="analyse this record, not the newest")
    analyze.add_argument("--print-report", action="store_true")

    report = add("report", cmd_report)
    report.add_argument("--store", default="out/analyst")
    report.add_argument("--incident")
    report.add_argument("--seq", type=int)

    station = add("station", cmd_station, "detector", "log", "station")
    station.add_argument("--store", default="out/station")
    station.add_argument("--to", help="receiver base URL, e.g. http://smo:8080")
    station.add_argument("--spool", default="out/spool")
    # A network timeout and nothing more. The receiver stores a document, queues its
    # analysis and answers at once, so the model's minutes are no longer inside the POST
    # — and a timeout sized to them only made a dead link cost minutes per record.
    station.add_argument("--send-timeout", type=float, default=10.0, metavar="S",
                         help="how long to wait for the receiver to accept one document")
    station.add_argument("--serve", type=int, metavar="PORT",
                         help="also answer analyst loopback calls on this port")
    station.add_argument("--serve-bind", default="127.0.0.1", metavar="ADDR",
                         help="address --serve listens on; loopback by default, because "
                              "the analyst reaches it through ssh -L and it runs tools "
                              "on this station for whoever asks")
    station.add_argument("--from-start", action="store_true",
                         help="read the log from the beginning, not from its end")
    station.add_argument("--once", action="store_true",
                         help="replay the file and exit instead of following it")
    station.add_argument("--baseline-every", type=float, default=3600.0, metavar="S",
                         help="while the station is clean, capture its wire as the healthy "
                              "baseline this often (seconds); 0 never does")
    station.add_argument("--sim-control", action="store_true",
                         help="the station is SIMULATED: honour the simulator's start and "
                              "stop lines in --log, grading nothing while it is stopped "
                              "and each run from a fresh detector")
    station.add_argument("--flow", action="store_true",
                         help="also publish which stage is busy on --serve's /flow, for "
                              "the lab visualiser; costs a bounded ring in memory and "
                              "nothing decides anything from it")

    feed = add("dpll-feed", cmd_dpll_feed)
    feed.add_argument("--out", required=True,
                      help="the file to append the DPLL lines to; merge it into the "
                           "station's --log feed beside the daemons' logs")
    feed.add_argument("--profile", default=DEFAULT_PROFILE,
                      help="station profile; its dpll.clock_ids are the DPLLs written")
    feed.add_argument("--dpll", default="dpll", help="the dpll utility")
    feed.add_argument("--snapshot-s", type=float, default=60.0,
                      help="a full read this often: first state, resync and heartbeat")

    sim = add("sim", cmd_sim)
    sim.add_argument("--profile", default=os.path.join(PACKAGE, "du_profiles",
                                                       "sim-station.json"),
                     help="the simulated station's profile; its interface, rates and "
                          "DPLL clock id are what it simulates")
    sim.add_argument("--out", required=True, metavar="DIR",
                     help="where its daemons write ptp4l.log, phc2sys.log and dpll.log; "
                          "point the station's feed here")
    sim.add_argument("--bind", default="127.0.0.1",
                     help="loopback by default: the tool server is on this box, and the "
                          "lab reaches it through the SMO tunnel's -L")
    sim.add_argument("--port", type=int, default=8085)
    sim.add_argument("--autostart", action="store_true",
                     help="start the simulated daemons at once rather than on the lab's "
                          "press")

    tools = add("tools", cmd_tools)
    tools.add_argument("--profile", default=DEFAULT_PROFILE,
                       help="station profile; its daemons and devices are the widest "
                            "scope this server will accept from any caller")
    tools.add_argument("--bind", default="127.0.0.1",
                       help="loopback by default: the station process is on this box, "
                            "and a tool server on a routable address is a way onto it")
    tools.add_argument("--port", type=int, default=8083)
    tools.add_argument("--fixtures",
                       help="treat this directory as the station's tools")
    tools.add_argument("--sim", metavar="URL",
                       help="the station is SIMULATED: answer every command from the "
                            "simulator at this URL (python -m pipeline sim) instead of "
                            "running it on this machine")
    tools.add_argument("--state-dir", metavar="DIR",
                       help="where the tools remember this station's healthy baseline (the wire "
                              "capture compares every later capture with it); unset keeps "
                              "nothing and the comparison says there is none")
    tools.add_argument("--boot-id",
                       help="override the boot id this server stamps unscoped calls with")
    tools.add_argument("-v", "--verbose", action="count", default=0,
                       help="-v print each measurement's summary, -vv add the HTTP "
                            "request line")

    receiver = add("receiver", cmd_receiver, "analyst", "loopback")
    receiver.add_argument("--store", default="out/analyst")
    receiver.add_argument("--bind", default="127.0.0.1",
                          help="loopback by default: stations arrive over ssh -R, and "
                               "nothing on /ingest authenticates")
    receiver.add_argument("--port", type=int, default=8080)
    receiver.add_argument("--accept-reports", action="store_true",
                          help="let a report arriving over the wire replace this "
                               "analyst's own; off, only documents are taken")
    receiver.add_argument("--sweep-s", type=float, default=60.0,
                          help="how often to analyse records that arrived without "
                               "evidence; 0 disables")
    receiver.add_argument("--flow", action="store_true",
                          help="publish this half's beats on /flow, for a lab elsewhere")
    receiver.add_argument("--lab", type=int, metavar="PORT",
                          help="also serve the flow visualiser here on this port, with "
                               "this process as its analyst half and --station as its "
                               "station half (implies --flow)")
    receiver.add_argument("--lab-bind", default="127.0.0.1",
                          help="address the visualiser listens on; loopback by default")
    receiver.add_argument("--lab-inject", action="store_true",
                          help="let that visualiser press the station's fault menu")
    receiver.add_argument("--lab-allow-host", action="append", metavar="NAME",
                          help="a name, besides this box's own, the visualiser answers "
                               "to (repeatable)")
    _dashboard_options(receiver)
    _trigger_options(receiver)

    wall = add("wall", cmd_wall)
    wall.add_argument("--store", default="out/analyst")
    _dashboard_options(wall)

    visualiser = add("lab", cmd_lab, "trigger")
    visualiser.add_argument("--station", metavar="URL",
                            help="the station node's base URL, e.g. http://ptp-gnrd:8081")
    visualiser.add_argument("--analyst", metavar="URL",
                            help="the receiver's base URL, e.g. http://127.0.0.1:8080")
    visualiser.add_argument("--bind", default="127.0.0.1",
                            help="loopback by default, and it belongs there: --inject "
                                 "makes this the only surface here that can change a "
                                 "base station, and anybody who can load the page can "
                                 "press it — its token and Host/Origin checks keep OTHER "
                                 "sites' pages out, nothing more")
    visualiser.add_argument("--allow-host", action="append", metavar="NAME",
                            help="a name, besides this box's own and any IP address, the "
                                 "page may be reached by — an ssh tunnel's or a proxy's "
                                 "(repeatable). Anything else is refused as a possible "
                                 "DNS rebinding")
    visualiser.add_argument("--port", type=int, default=lab.DEFAULT_PORT)
    visualiser.add_argument("--wall-url", metavar="URL|:PORT", default="",
                            help="a button in the lab's header that opens the incident "
                                 "wall: an http(s) URL, or :PORT on the host the browser "
                                 "reached the lab on")
    visualiser.add_argument("--inject", action="store_true",
                            help="offer the fault trigger. Off by default: without it "
                                 "this page only watches")
    visualiser.add_argument("--store",
                            help="an analyst store, so a finished incident can be "
                                 "redrawn from its documents after the ring has rolled")
    visualiser.add_argument("--poll-ms", type=int, default=lab.DEFAULT_POLL_MS,
                            metavar="MS",
                            help="how often the browser asks for new beats")

    pull = add("pull", cmd_pull)
    pull.add_argument("incident")
    pull.add_argument("ref", help="a detail ref, or just a tool name")
    pull.add_argument("--station", help="ask this station over HTTP")
    pull.add_argument("--store", default="out/analyst")

    demo = add("demo", cmd_demo, "detector", "station", "analyst")
    demo.add_argument("--scenario", default="all")
    demo.add_argument("--style", default="file", choices=["file", "journal"])
    demo.add_argument("--work", help="keep the run here instead of in a temp directory")
    demo.add_argument("--print-report", action="store_true")
    demo.set_defaults(profile=DEMO_PROFILE)
    return parser


def _detector_options(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--profile", default=DEFAULT_PROFILE,
                     help="station profile (thresholds, processes, devices)")
    sub.add_argument("--boot-id", help="override the boot id, for replaying old logs")
    sub.add_argument("-v", "--verbose", action="count", default=0,
                     help="print what the detector graded: -v one line per measurement "
                          "(offset, freq, delay, CLEAN/DIRTY/BLIND), -vv adds one line "
                          "per tick, -vvv adds every rule and every parsed line")


def _log_option(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--log", required=True, help="linuxptp log to read")
    # On every command that reads a log, not only on the station. A capture cut out of a
    # longer log — the normal shape of a bug report — does not contain the start-up where
    # the daemon printed its domain, so a replay of it cannot see that the domain CHANGED
    # and reproduces a fault differently from the station that reported it.
    sub.add_argument("--seed-config", action="append", metavar="PATH",
                     help="scan these logs for the daemons' printed configuration "
                          "(domain, interface, servo settings) without replaying them; "
                          "point it at the daemons' own logs when --log is a merged feed, "
                          "or at the earlier part of the log when --log is an excerpt")


def _dashboard_options(sub: argparse.ArgumentParser) -> None:
    """The incident wall. Off unless a port is given: it is an operator's view, and a
    process that opens a second listening socket without being asked is a surprise on a
    base station."""
    sub.add_argument("--dashboard", type=int, metavar="PORT",
                     help="serve the incident wall on this port")
    sub.add_argument("--dashboard-bind", default="127.0.0.1",
                     help="address the wall listens on; loopback by default")
    sub.add_argument("--dashboard-read-only", action="store_true",
                     help="no delete-all button: for a store kept as evidence")
    sub.add_argument("--dashboard-allow-host", action="append", metavar="NAME",
                     help="a name, besides this box's own, the wall answers to "
                          "(repeatable)")
    sub.add_argument("--kb-panel", metavar="URL",
                     help="link the wall's knowledge-base section to this panel "
                          "(plain http(s) only)")
    sub.add_argument("--lab-url", metavar="URL|:PORT", default="",
                     help="a button in the wall's header that opens the lab: an http(s) "
                          "URL, or :PORT for the lab on the host the browser reached the "
                          "wall on")


def _loopback_option(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--station", help="station base URL, for the evidence loopback")


def _trigger_options(sub: argparse.ArgumentParser) -> None:
    """What the fault trigger needs when it is switched on.

    Both of these are about the station, not about the page: how long the dead-man waits
    before undoing a case that can take our own ssh session with it, and which
    grandmaster port the on-wire cases act on when the operator's menu asks for one.
    """
    sub.add_argument("--deadman-s", type=float, default=lab.DEADMAN_S, metavar="S",
                     help="armed on the station before a case that can starve sshd, so "
                          "its revert does not depend on us still being able to log in")
    sub.add_argument("--remote-iface", metavar="IFACE",
                     help="grandmaster port the on-wire cases act on, when the menu "
                          "asks for one")
    sub.add_argument("--sim", metavar="URL",
                     help="the station is SIMULATED: drive the simulator at this URL "
                          "(python -m pipeline sim, e.g. http://127.0.0.1:8085) instead "
                          "of the station's menu, with start and stop presses besides")


def _station_options(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--fixtures", help="treat this directory as the station's tools")
    sub.add_argument("--sim", metavar="URL",
                     help="the station is SIMULATED: its commands are answered by the "
                          "simulator at this URL (python -m pipeline sim)")
    sub.add_argument("--state-dir", metavar="DIR",
                     help="where the tools remember this station's healthy baseline (the wire "
                              "capture compares every later capture with it); unset keeps "
                              "nothing and the comparison says there is none")
    sub.add_argument("--tools", metavar="URL",
                     help="take the measurements on the MCP tool server at this URL "
                          "(e.g. http://127.0.0.1:8083/mcp) instead of in this process; "
                          "the tools, the checks and the scope are the same either way")
    sub.add_argument("--evidence-llm", metavar="MODEL@URL",
                     help="model that may add up to two tool calls, e.g. "
                          "gemma-4-e4b-it@http://localhost:8002")
    sub.add_argument("--limit", type=int, default=DEFAULT_LIMIT,
                     help="most planned tool calls per record; --evidence-llm may add "
                          "up to two more")
    _llm_options(sub)


def _analyst_options(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--analyst-llm", metavar="MODEL@URL",
                     help="model that writes the report, e.g. "
                          "gemma-4-26b-a4b-it@http://localhost:8002; absent, a "
                          "transcript is written")
    sub.add_argument("--kb", default=DEFAULT_KB, metavar="SPEC[,SPEC…]",
                     help="where precedent comes from: a directory of PTP notes, a "
                          "gateway config for Enterprise-RAG (or 'erag:' for the one "
                          f"at {os.path.relpath(DEFAULT_ERAG_CONFIG, ROOT)}), 'none', "
                          "or a comma-separated mix of them")
    sub.add_argument("--analyst-prompt-cap", type=int, metavar="TOKENS",
                     help="most the record, its evidence, the history and the notes may "
                          "cost together; absent, a prompt goes whole and is made "
                          "smaller only when the transport or the model's context "
                          "window refuses it")
    _llm_options(sub)


def _llm_options(sub: argparse.ArgumentParser) -> None:
    """How to talk to the endpoint, for the cases the client cannot negotiate.

    Both defaults are ``auto``: the client tries the richer request, and drops the
    system message or the JSON constraint if the server refuses it. These exist for a
    server that answers a refusal with a 500, or one that accepts a request and then
    ignores half of it — neither of which a client can detect.
    """
    try:
        sub.add_argument("--llm-system", choices=SYSTEM_MODES, default=AUTO,
                         help="how to deliver the system prompt; Gemma templates that "
                              "refuse a system role need 'fold'")
        sub.add_argument("--llm-plain-json", action="store_true",
                         help="do not ask for constrained JSON decoding")
        sub.add_argument("--llm-timeout", type=float, default=LLM_TIMEOUT_S,
                         metavar="S",
                         help="how long one model call may take before it counts as "
                              "unanswered; a CPU-served model on a long prompt needs "
                              "minutes")
    except argparse.ArgumentError:
        pass          # a command that takes both a station and an analyst model


_OPTIONS = {"detector": _detector_options, "log": _log_option,
            "station": _station_options, "analyst": _analyst_options,
            "loopback": _loopback_option, "trigger": _trigger_options}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
