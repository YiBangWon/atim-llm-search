"""Aggregate round-3 runs: best execution time (ms) after N trials, per workload / variant / seed.

usage: python3 aggregate3.py [runs_dir] [out_md]
"""
import collections
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "round3")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results_round3.md")
CHECK = [64, 128, 256, 512]
VARIANTS = [
    ("evo64", "ATiM (evolutionary, 64/iter)"),
    ("evo16", "ATiM, 16/iter"),
    ("evo64x", "ATiM + offline XGB"),
    ("rcpim", "Reasoning Compiler style (LLM mutators) + UPMEM facts"),
    ("tuni", "Ours: structure MCTS, uniform prior (no LLM)"),
    ("tllm", "Ours: + LLM prior"),
    ("tevo", "Ours: + LLM prior + learned principles"),
    ("tfull", "Ours: + learned principles + offline XGB"),
]
WL_NAME = {
    ("mtv", 4096, 1, 4096): "MTV 4096x4096",
    ("mtv", 4096, 1, 16384): "MTV 4096x16384",
    ("mmtv", 256, 512, 256): "MMTV 256x512x256",
    ("mmtv", 64, 128, 256): "MMTV 64x128x256",
}
PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.10e-6, 0.01e-6, 0.50e-6  # gpt-6-luna per token


def at(curve, n, ended=True):
    """Best time after n trials. A run that ended by itself keeps its final best; a run that was
    stopped (no summary) has no value past the trials it reached."""
    if not curve or (not ended and len(curve) < 0.95 * n):
        return None
    v = curve[min(n, len(curve)) - 1]
    return v if math.isfinite(v) else None


def llm_cost(path):
    if not os.path.exists(path):
        return 0, 0.0
    n, c = 0, 0.0
    for line in open(path):
        r = json.loads(line)
        n += 1
        pin = r.get("prompt_tokens") or 0
        cached = r.get("cached_tokens") or 0
        out = r.get("completion_tokens") or 0
        c += (pin - cached) * PRICE_IN + cached * PRICE_CACHED + out * PRICE_OUT
    return n, c


def curve_from_db(d):
    """Best-so-far curve (ms) from the tuning database, for runs stopped before writing summary.json."""
    curve, best = [], float("inf")
    path = os.path.join(d, "database_tuning_record.json")
    if not os.path.exists(path):
        return curve
    for line in open(path):
        secs = json.loads(line)[1][1]
        t = sum(secs) / len(secs) if secs and max(secs) < 1e9 else float("inf")
        best = min(best, t)
        curve.append(best * 1e3)
    return curve


def gmean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def main():
    data = collections.defaultdict(dict)  # (wl, v) -> seed -> rec
    stopped = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*_s*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        parts = name.split("_")
        v, op, m, n, k, seed = parts[0], parts[1], int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5][1:])
        s = os.path.join(d, "summary.json")
        n_llm, cost = llm_cost(os.path.join(d, "usage.jsonl"))
        if os.path.exists(s):
            js = json.load(open(s))
            curve, wall, ended = js["curve_ms"], js["wall_s"], True
        else:
            curve, wall, ended = curve_from_db(d), float("nan"), False
            stopped.append(f"{name} ({len(curve)} trials)")
        data[((op, m, n, k), v)][seed] = {"curve": curve, "wall_s": wall, "n_llm": n_llm, "cost": cost,
                                        "ended": ended}
    lines = ["# Round 3: best execution time (ms, H2D + kernel + After) after N trials",
             "", "Simulator + calibrated time model on server21. Geometric mean over seeds; "
             "(x) = speedup over ATiM (evo64) at the same trial count. LLM = gpt-6-luna, xhigh.", ""]
    for wl, wname in WL_NAME.items():
        if not any((wl, v) in data for v, _ in VARIANTS):
            continue
        lines += [f"## {wname}", "",
                  "| Search | seeds | trials run | " + " | ".join(f"@{c}" for c in CHECK)
                  + " | wall (min) | LLM calls | LLM $ |",
                  "|---" * (len(CHECK) + 6) + "|"]
        base = {c: gmean([at(r["curve"], c, r["ended"]) for r in data.get((wl, "evo64"), {}).values()]) for c in CHECK}
        for v, vname in VARIANTS:
            runs = data.get((wl, v))
            if not runs:
                continue
            cells = []
            for c in CHECK:
                g = gmean([at(r["curve"], c, r["ended"]) for r in runs.values()])
                if g is None:
                    cells.append("-")
                elif base.get(c) and v != "evo64":
                    cells.append(f"{g:.3f} ({base[c] / g:.2f}x)")
                else:
                    cells.append(f"{g:.3f}")
            walls = [r["wall_s"] for r in runs.values() if r["wall_s"] == r["wall_s"]]
            wall = (sum(walls) / len(walls) / 60) if walls else float("nan")
            nllm = sum(r["n_llm"] for r in runs.values()) / len(runs)
            cost = sum(r["cost"] for r in runs.values()) / len(runs)
            ntr = ",".join(str(len(runs[s]["curve"])) for s in sorted(runs))
            lines.append(f"| {vname} | {','.join(str(s) for s in sorted(runs))} | {ntr} | " + " | ".join(cells)
                         + f" | {wall:.0f} | {nllm:.0f} | {cost:.3f} |")
        lines.append("")
    lines += ["A run with fewer than 512 trials ended by itself (Reasoning Compiler's official code ends the "
              "search the first time it finds no unmeasured candidate); its final best is carried to later "
              "trial counts.", ""]
    if stopped:
        lines += ["Runs without summary (stopped or still running; curve read from the database): "
                  + ", ".join(stopped), ""]
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
