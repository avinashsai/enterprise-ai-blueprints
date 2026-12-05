# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The reflective search engine, behind one function: the only module that imports the search library (pinned in
requirements.txt; not needed for the measure, the report or the blueprints).

run(...) proposes harness candidates by reflection on the evaluator's feedback over TRAIN minibatches and scores
every accepted candidate on VAL; it returns every candidate with its val score as the engine reports it (the
optimizer recomputes the scores it selects on from its own saved rows). The evaluator is called concurrently, at most
max_workers at a time. An exception that derives from BaseException but not Exception stops the search and
propagates (the engine catches Exception and continues)."""


def run(seed_candidate, evaluator, train, val, objective, background, seed, max_evals, max_workers, run_dir,
        reflector, name="agent-optimizer"):
    """reflector: {"model": a litellm model id, "base_url", "api_key" (or None), "max_tokens", "temperature",
    "top_p", "thinking": bool, "minibatch": int}. -> {"candidates": [...], "val_scores": [...], "best": float,
    "total_evals": int}."""
    from gepa.optimize_anything import OptimizeAnythingConfig, optimize_anything
    kw = {"api_base": reflector["base_url"], "timeout": reflector.get("timeout", 1800),
          "max_tokens": reflector.get("max_tokens", 16000), "temperature": reflector.get("temperature", 0.7),
          "top_p": reflector.get("top_p", 0.8),
          "extra_body": {"chat_template_kwargs": {"enable_thinking": bool(reflector.get("thinking", False))}}}
    if reflector.get("api_key"):
        kw["api_key"] = reflector["api_key"]
    res = optimize_anything(
        seed_candidate=seed_candidate, evaluator=evaluator, dataset=train, valset=val,
        objective=objective, background=background,
        config=OptimizeAnythingConfig(
            engine="gepa", name=name, max_evals=max_evals, stop_at_score=1.0, max_concurrency=max_workers,
            run_dir=f"{run_dir}/engine_run", output_dir=f"{run_dir}/engine_output",
            engine_config={"engine": {"seed": seed, "max_workers": max_workers, "raise_on_exception": False},
                           "reflection": {"reflection_lm": reflector["model"], "reflection_lm_kwargs": kw,
                                          "reflection_minibatch_size": reflector.get("minibatch", 3),
                                          "skip_perfect_score": True, "perfect_score": 1.0}}))
    return {"candidates": list(res.candidates or []), "val_scores": list(res.val_aggregate_scores or []),
            "best": res.best_score, "total_evals": res.total_evals}
