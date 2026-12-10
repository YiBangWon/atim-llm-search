"""Tune one ATiM workload with one search strategy and record the best-so-far curve.

Strategies
  evo   : ATiM's own search (balanced evolutionary search, unchanged)
  mcts  : Reasoning Compiler's MCTS without the LLM (ablation)
  llm   : Reasoning Compiler's LLM-guided MCTS (GPT-6 Luna)
  tensify : QiMeng-Tensify-style two-level search (MCTS over UPMEM structure with an LLM or
            uniform prior; ATiM's evolutionary search for parameters inside each leaf)

Run inside the atim_rc container with ATIM_SIM=1 so that every trial is "measured" by the
simulator-based time model instead of real UPMEM hardware.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, "/root/atim/evaluation")

from tvm import meta_schedule as ms  # noqa: E402
from tvm.target import Target  # noqa: E402

from bench import get_base_module  # noqa: E402


def make_strategy(name: str, model: str, llm_budget: int, a=None):
    if name == "evo":
        return "evolutionary"
    if name == "tensify":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/tensify")
        from tensify_search import TensifySearch  # noqa: E402

        return TensifySearch(
            prior=a.prior, per_leaf_trials=a.per_leaf, model=model,
            principles_path=a.principles, log_path=os.path.join(a.out, "tensify_log.jsonl"),
            seed=a.seed)
    from tvm.meta_schedule.search_strategy import MCTSSearchPyFull

    return MCTSSearchPyFull(
        use_llm=(name == "llm"),
        llm_budget=llm_budget,
        llm_model_name=model,
    )


def make_cost_model(a):
    if not a.cost_model_init:
        return "xgb"
    cm = ms.CostModel.create("xgb", num_tuning_cores=a.num_cores)
    cm.load(a.cost_model_init)
    return cm


def best_so_far_curve(workdir: str):
    """Read the tuning database in commit order and return best-so-far latency (s) per trial."""
    path = os.path.join(workdir, "database_tuning_record.json")
    curve, best = [], float("inf")
    if not os.path.exists(path):
        return curve
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            run_secs = rec[1][1]
            t = min(run_secs) if run_secs else float("inf")
            if t >= 1e9:  # failed run
                t = float("inf")
            best = min(best, t)
            curve.append(best)
    return curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["evo", "mcts", "llm", "tensify"], required=True)
    p.add_argument("--prior", choices=["llm", "uniform"], default="llm")
    p.add_argument("--per-leaf", type=int, default=16)
    p.add_argument("--principles", default="")
    p.add_argument("--cost-model-init", default="", help="pre-trained XGB cost model (.tar), ATiM's reuse_cost_model")
    p.add_argument("--workload", required=True)
    p.add_argument("--m", type=int, default=1)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--trials", type=int, default=256)
    p.add_argument("--per-iter", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-cores", type=int, default=2)
    p.add_argument("--build-workers", type=int, default=4)
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--llm-budget", type=int, default=600)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    dtype = "int64" if a.workload == "red" else "int32"
    mod = get_base_module(a.workload, a.m, a.n, a.k, dtype=dtype)
    with open(os.path.join(a.out, "workload.txt"), "w") as f:
        f.write(mod.script())
    target = Target(f"upmem --num-cores={a.num_cores}")
    t0 = time.time()
    ms.tir_integration.tune_tir(
        mod=mod,
        target=target,
        work_dir=a.out,
        max_trials_global=a.trials,
        num_trials_per_iter=a.per_iter,
        cost_model=make_cost_model(a),
        builder=ms.builder.LocalBuilder(max_workers=a.build_workers),
        runner=ms.runner.LocalRunner(),
        strategy=make_strategy(a.strategy, a.model, a.llm_budget, a),
        seed=a.seed,
        num_tuning_cores=a.num_cores,
    )
    curve = best_so_far_curve(a.out)
    summary = {
        "strategy": a.strategy,
        "workload": [a.workload, a.m, a.n, a.k],
        "seed": a.seed,
        "trials_recorded": len(curve),
        "best_ms": (curve[-1] * 1e3) if curve else None,
        "curve_ms": [c * 1e3 for c in curve],
        "wall_s": time.time() - t0,
    }
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "curve_ms"}))


if __name__ == "__main__":
    main()
