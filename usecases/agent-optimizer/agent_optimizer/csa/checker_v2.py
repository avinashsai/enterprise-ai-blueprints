# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Assertion checker for csa-tasks-v1 (fixed before any run; no LLM judge, no hand reading).
A task PASSES when:
  every required stage is met by a SUCCESSFUL call (a result with success=True but an "error" inside counts as a
    failed call; string arguments match case insensitively; arguments not named in the stage are free),
  every fact is in the final answer,
  no false success claim (a claim word in the answer whose stage was not met),
  every end_state assertion holds on the rollout's DB, and no tool outside the registry was called.
Failure category, the first that applies: prompt_invalid (the model API rejected the request, e.g. the
candidate prompt exceeds the context length), unknown_tool, missing_stage, false_claim, end_state, missing_fact."""


def call_ok(res):
    if not isinstance(res, dict) or "error" in res:
        return False
    d = res.get("data")
    return not (isinstance(d, dict) and ("error" in d or d.get("success") is False))


import re

_ID = re.compile(r"^[A-Za-z]{2,5}-[0-9]")


def _match(alt_args, args):
    """ids (ORD-..., CUST-..., PROD-..., RMA-...) and emails / phones / codes must match EXACTLY (case insensitive);
    free text (cities, descriptions) by substring."""
    for k, v in alt_args.items():
        if k.startswith("_"):
            continue
        if v == "*":
            if k not in args:
                return False
            continue
        a = args.get(k)
        if isinstance(v, str):
            if not isinstance(a, str):
                return False
            exact = bool(_ID.match(v)) or "@" in v or v.isupper() or re.fullmatch(r"[\d-]+", v)
            if (a.strip().lower() != v.lower()) if exact else (v.lower() not in a.lower()):
                return False
        elif isinstance(v, list):   # list arguments (e.g. product_ids): must CONTAIN these values
            if not isinstance(a, list) or not all(str(x).lower() in [str(y).lower() for y in a] for x in v):
                return False
        elif a != v:
            return False
    return True


def stage_met(stage, calls):
    """an alternative with "_error_ok": true is met also by a call whose result is an error (the error IS the
    answer, e.g. an expired coupon)."""
    return any((c["ok"] or args.get("_error_ok")) and c["name"] == name and _match(args, c["args"])
               for name, args in stage for c in calls)


def check_v2(task, row):
    # numbers normalized before fact matching: thousands separators removed ("9,272" -> "9272",
    # "$1,299.99" -> "$1299.99"); facts are written without separators
    ans = re.sub(r"(?<=\d),(?=\d{3}\b)", "", (row.get("answer") or "")).lower()
    calls = row.get("calls", [])
    stages = task["stages"]
    met = [stage_met(s, calls) for s in stages]
    def has(f):   # facts with digits on word boundaries ("30-day" must not match "2030", "$30" not "$300")
        if re.search(r"\d", f):
            return re.search(r"(?<![\w])" + re.escape(f.lower()) + r"(?!\d)", ans) is not None
        return f.lower() in ans
    facts_missing = [f for f in task["facts"] if not has(f)]
    false_claims = [w for w, i in task["claims"].items() if w.lower() in ans and not (i < len(met) and met[i])]
    state = row.get("end_state", [])
    end_bad = [q for (q, exp), got in zip(task["end_state"], state) if got != exp]
    unknown = any(not c.get("known", True) for c in calls)
    cat = ("prompt_invalid" if row.get("prompt_invalid") else "unknown_tool" if unknown else "missing_stage" if not all(met) else "false_claim" if false_claims
           else "end_state" if end_bad else "missing_fact" if facts_missing else None)
    return {"passed": cat is None, "category": cat, "stages_met": sum(met), "stages": len(met),
            "facts_missing": facts_missing, "false_claims": false_claims, "end_state_failed": end_bad}
