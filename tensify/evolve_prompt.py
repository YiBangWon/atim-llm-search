"""Offline architecture-aware prompt learning (QiMeng-Tensify Algorithm 3, adapted to UPMEM).

Each round runs the LLM-guided search on the training operators with the current principles,
collects the search trajectories and UPMEM metrics (#DPUs, tasklets, WRAM, H2D/kernel/After),
and asks the LLM (meta prompt, paper Fig. 5) to refine the principles.
Training operators are different from the test operators (MTV, MMTV).

usage (inside the container): python evolve_prompt.py --out /work/tensify/evolve --rounds 3 --trials 128
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tensify_prior import UPMEM_FACTS, _get_client  # noqa: E402  pylint: disable=import-error
from tensify_search import DPU_BUCKET_TEXT  # noqa: E402  pylint: disable=import-error

TRAIN_TASKS = [("gemv", 1024, 1, 1024), ("ttv", 128, 256, 512), ("red", 8388608, 1, 1)]

META_SYSTEM = (
    "You are a compiler optimization expert for UPMEM processing-in-memory systems. Your goal is to "
    "refine and evolve a set of Hardware-aware Learned Principles. These principles guide an LLM that "
    "gives prior probabilities inside a tree search over the structure of UPMEM tensor programs: "
    "(1) whether to split the reduction axis across DPUs (rfactor), (2) how many DPUs to use, "
    "(3) where WRAM tiles are loaded and written back. Tile sizes are tuned afterwards by a cost model.\n\n"
    + UPMEM_FACTS
)

META_USER = """**Input for Evolution:**
- **Current Principles:**
{principles}

- **Execution Feedback** (search trajectories on training operators; times are measured; H2D/kernel/After is the time split of the best program of each structure):
{feedback}

**Your Task:**
Based on the execution feedback, update the Hardware-aware Learned Principles by:
- **Refine:** if a principle is vague, rewrite it with concrete quantities or thresholds seen in the metrics (for example bytes per rank, outputs per DPU, reduction length per DPU, share of After in total time).
- **Generalize:** if a structure won on one operator, extract the underlying reason as a rule for similar loop patterns.
- **Correct:** if a principle led to slow structures, rewrite it with the missing condition.
- **Expand:** add missing strategies for the bottleneck seen in the metrics (H2D, kernel, After, launch overhead, WRAM).

**Guidelines:**
- Every principle starts with a condition ("When ...") followed by an action ("prefer ..." / "avoid ...") and a reason ("because ...").
- Principles must be general: describe loop patterns and quantities (number of output elements, reduction length, data size, bytes per DPU or per rank), never operator names or exact shapes from the feedback.
- Cover all three decisions (reduction split, number of DPUs, WRAM placement). At most 12 principles.

**Output Format:** the ENTIRE updated list only, one principle per line, each line starting with "- ". No other text."""


def run_task(out_dir, task, principles, trials, seed):
    op, m, n, k = task
    d = os.path.join(out_dir, f"{op}_{m}_{n}_{k}")
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ, ATIM_LLM_USAGE_LOG=os.path.join(d, "usage.jsonl"))
    cmd = ["/work/run_tune.sh", d, "--strategy", "tensify", "--prior", "llm", "--workload", op,
           "--m", str(m), "--n", str(n), "--k", str(k), "--seed", str(seed), "--trials", str(trials),
           "--per-iter", "64", "--num-cores", "2", "--build-workers", "4"]
    if principles:
        cmd += ["--principles", principles]
    return d, subprocess.Popen(cmd, env=env)


def path_text(leaf):
    rf = "rfactor=yes" if leaf["rfactor"] else "rfactor=no"
    return f"{rf} | DPUs: {DPU_BUCKET_TEXT[leaf['bucket']]} | WRAM variant: ATiM sketch {leaf['sketch']}"


def task_feedback(d, task):
    log = [json.loads(l) for l in open(os.path.join(d, "tensify_log.jsonl"))]
    leaves = next((e["leaves"] for e in log if e["event"] == "leaves"), [])
    llm = [e for e in log if e["event"] == "llm"]
    summary = json.load(open(os.path.join(d, "summary.json")))
    script = open(os.path.join(d, "workload.txt")).read() if os.path.exists(os.path.join(d, "workload.txt")) else ""
    lines = [f"### Training operator. TensorIR:\n{script}".rstrip()]
    lines.append("Prior probabilities given during the search (step: probs over options):")
    for e in llm:
        lines.append(f"- depth {e['depth']} after {e['path']}: {e['probs']}")
    lines.append("Structures tried (best measured program each):")
    for lf in sorted(leaves, key=lambda x: x["best_ms"] if x["best_ms"] is not None else 1e9):
        s = f"- {path_text(lf)}: {lf['n']} programs, best {lf['best_ms']} ms"
        bi = lf.get("best_info") or {}
        if bi:
            s += f"; {bi.get('dpus')} DPUs, {bi.get('tasklets')} tasklets, {bi.get('wram_bytes')} B WRAM tiles per DPU"
        if lf.get("breakdown"):
            h, kk, a = lf["breakdown"]
            s += f"; H2D {h:.3f} / kernel {kk:.3f} / After {a:.3f} ms"
        lines.append(s)
    lines.append(f"Best overall: {summary['best_ms']:.3f} ms after {summary['trials_recorded']} trials.")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--trials", type=int, default=128)
    p.add_argument("--model", default="gpt-6-luna")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    principles_path = ""
    hist = []
    for r in range(1, a.rounds + 1):
        rdir = os.path.join(a.out, f"round{r}")
        t0 = time.time()
        procs = [(task,) + run_task(rdir, task, principles_path, a.trials, seed=r) for task in TRAIN_TASKS]
        for task, d, pr in procs:
            pr.wait()
        fb = []
        for task, d, _ in procs:
            try:
                fb.append(task_feedback(d, task))
            except Exception as e:  # pylint: disable=broad-except
                fb.append(f"### {task[0]}: run failed ({e})")
        cur = open(principles_path).read().strip() if principles_path else "(none yet)"
        user = META_USER.format(principles=cur, feedback="\n\n".join(fb))
        effort = os.environ.get("ATIM_LLM_EFFORT", "xhigh")
        resp = _get_client().chat.completions.create(
            model=a.model, reasoning_effort=effort,
            messages=[{"role": "system", "content": META_SYSTEM}, {"role": "user", "content": user}])
        text = resp.choices[0].message.content.strip()
        new_lines = [l.strip() for l in text.splitlines() if l.strip().startswith("- ")]
        principles_path = os.path.join(a.out, f"principles_r{r}.txt")
        with open(principles_path, "w") as f:
            f.write("\n".join(new_lines) + "\n")
        with open(os.path.join(a.out, f"meta_r{r}.json"), "w") as f:
            json.dump({"system": META_SYSTEM, "user": user, "reply": text,
                       "usage": str(getattr(resp, "usage", None))}, f, indent=1)
        best = {}
        for task, d, _ in procs:
            try:
                best[task[0]] = json.load(open(os.path.join(d, "summary.json")))["best_ms"]
            except Exception:  # pylint: disable=broad-except
                best[task[0]] = None
        hist.append({"round": r, "best_ms": best, "n_principles": len(new_lines), "sec": round(time.time() - t0)})
        print(json.dumps(hist[-1]), flush=True)
    with open(os.path.join(a.out, "principles_final.txt"), "w") as f:
        f.write(open(principles_path).read())
    json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
