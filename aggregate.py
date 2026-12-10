"""Aggregate tuning runs: best modeled latency at fixed trial budgets per strategy.

Reads runs/<round>/<strategy>_<op>_<m>_<n>_<k>_s<seed>/summary.json (+ usage.jsonl for LLM cost).
Prints a table and writes results_<round>.json.
"""
import glob
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
ROUND = sys.argv[1] if len(sys.argv) > 1 else "round1"
BUDGETS = [64, 128, 256, 1000]
PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.10e-6, 0.01e-6, 0.50e-6  # GPT-6 Luna, USD per token


def llm_cost(path):
    calls = cost = lat = 0.0
    if not os.path.exists(path):
        return 0, 0.0, 0.0
    for line in open(path):
        r = json.loads(line)
        cached = r.get("cached_tokens") or 0
        cost += (r["prompt_tokens"] - cached) * PRICE_IN + cached * PRICE_CACHED
        cost += r["completion_tokens"] * PRICE_OUT
        lat += r["latency_s"]
        calls += 1
    return int(calls), cost, lat


def main():
    rows = defaultdict(dict)  # (workload) -> {(strategy, seed): info}
    for path in sorted(glob.glob(os.path.join(ROOT, "runs", ROUND, "*", "summary.json"))):
        d = os.path.basename(os.path.dirname(path))
        s = json.load(open(path))
        strategy = d.split("_")[0]
        wl = "_".join(map(str, s["workload"]))
        curve = s["curve_ms"]
        at = {b: (curve[min(b, len(curve)) - 1] if curve else None) for b in BUDGETS if len(curve) >= min(b, 64)}
        calls, cost, lat = llm_cost(os.path.join(os.path.dirname(path), "usage.jsonl"))
        rows[wl][(strategy, s["seed"])] = {"best_at": at, "n": len(curve), "wall_s": s["wall_s"],
                                           "llm_calls": calls, "llm_cost_usd": cost}
    out = {}
    for wl, runs in sorted(rows.items()):
        print(f"\n== {wl}")
        print(f"{'strategy':8s} {'seed':>4s} " + " ".join(f"@{b:>5d}" for b in BUDGETS) + "   calls   cost$  wall_min")
        for (st, seed), r in sorted(runs.items()):
            vals = " ".join(f"{r['best_at'].get(b, float('nan')) if r['best_at'].get(b) is not None else float('nan'):6.3f}"
                            if b <= r["n"] else "     -" for b in BUDGETS)
            print(f"{st:8s} {seed:4d} {vals}   {r['llm_calls']:5d} {r['llm_cost_usd']:7.3f} {r['wall_s']/60:8.1f}")
        out[wl] = {f"{st}_s{seed}": r for (st, seed), r in runs.items()}
    with open(os.path.join(ROOT, f"results_{ROUND}.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
