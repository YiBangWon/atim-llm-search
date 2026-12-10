"""LLM prior for the Tensify-style search (paper Sec. IV-B, Fig. 6 adapted to UPMEM).

The LLM gets the workload, the UPMEM facts, the learned principles (if any), the decision to make,
and the search history (RC idea: past decisions with measured results), and returns a probability
for each option. One call per MCTS iteration at most.
"""
import json
import os
import re
import sys
import time
from typing import List, Tuple

from tensify_search import DPU_BUCKET_TEXT, has_rfactor  # pylint: disable=import-error

_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI  # pylint: disable=import-outside-toplevel

        _client = OpenAI()
    return _client


# Facts about the system only (UPMEM documentation + the calibrated cost constants of the time
# model). Nothing here comes from the test workloads' tuning results.
UPMEM_FACTS = """Target system: UPMEM DRAM processing-in-memory.
- 2048 DPUs in 32 ranks (64 DPUs per rank). A schedule may use from 8 up to 2560 DPUs.
- Each DPU: in-order 350 MHz core, up to 24 hardware threads (tasklets), 64 KB WRAM scratchpad,
  64 MB MRAM bank, no cache. A tasklet issues one instruction every 11 cycles at most, so about
  11 or more tasklets are needed to keep the pipeline full. 32-bit integer multiply is emulated (slow).
- MRAM<->WRAM DMA has a fixed setup cost plus a per-byte cost; larger contiguous chunks are cheaper per byte.
- DPUs cannot talk to each other. Only the host moves data between DPUs.
- Measured cost constants of this system:
  kernel launch about 0.32 ms per launch;
  host->DPU copy about 0.25 ms per transfer call + (bytes per rank) / 0.27 GB/s;
  DPU->host copy about 0.50 ms per transfer call + (bytes per rank) / 0.35 GB/s;
  ranks transfer in parallel, so the most loaded rank sets the time; every DPU in a transfer
  must move the same number of bytes.
- Measured time of a program = H2D (copy of inputs that are not marked in pragma_explicit_h2d)
  + kernel + After (DPU->host copy of outputs + host-side work such as adding rfactor partial results).
  Inputs listed in pragma_explicit_h2d are already resident in DPU memory and are not timed.
- In the schedule, blockIdx loops are spread over DPUs, threadIdx.x over tasklets,
  buffers in scope "local" live in WRAM, other buffers live in MRAM."""

SYSTEM = (
    "You are an expert in compiling tensor programs for UPMEM processing-in-memory systems. "
    "A Monte Carlo tree search picks the structure of a program step by step; your job is to give a "
    "prior probability to each option of the current step, so that the search tries the options most "
    "likely to give the lowest measured execution time first. Tile sizes and other parameters are "
    "tuned later by a cost model, so judge each option by the best program it can contain.\n\n"
    + UPMEM_FACTS
)


def _decision_text(node) -> Tuple[str, str]:
    d = node.depth
    if d == 0:
        return "reduction split", "Should the reduction axis be split across DPUs (rfactor)?"
    if d == 1:
        return "number of DPUs", "How many DPUs should the program use?"
    return "WRAM placement", (
        "Where should the WRAM (local) tiles be loaded and written back? The variants differ in "
        "which loop the WRAM copy blocks are attached to.")


def _path_text(nodes) -> str:
    parts = []
    for n in nodes:
        kind, val = n.key
        if kind == "rfactor":
            parts.append("rfactor=" + ("yes" if val else "no"))
        elif kind == "dpus":
            parts.append("DPUs: " + DPU_BUCKET_TEXT[val])
        elif kind == "sketch":
            parts.append(f"ATiM sketch {val}")
    return " | ".join(parts) if parts else "(nothing decided yet)"


def _history_text(search) -> str:
    rows = []
    for leaf in search.leaves:
        if leaf.n_measured == 0:
            continue
        node = _leaf_node(search.root, leaf.leaf_id)
        line = (f"- {_path_text(node.path())}: {leaf.n_measured} programs measured, "
                f"best {leaf.best_ms:.3f} ms" if leaf.best_ms < float("inf") else
                f"- {_path_text(node.path())}: {leaf.n_measured} programs measured, all failed")
        if leaf.best_info:
            bi = leaf.best_info
            line += f"; best program uses {bi['dpus']} DPUs, {bi['tasklets']} tasklets"
            if bi.get("wram_bytes") is not None:
                line += f", {bi['wram_bytes']} B of WRAM tiles per DPU"
        if leaf.breakdown:
            h, k, a = leaf.breakdown
            line += f"; time split H2D {h:.3f} ms, kernel {k:.3f} ms, After {a:.3f} ms"
        rows.append(line)
    if not rows:
        return "No program has been measured yet."
    return "\n".join(rows)


def _leaf_node(root, leaf_id):
    stack = [root]
    while stack:
        n = stack.pop()
        if n.leaf_id == leaf_id:
            return n
        stack.extend(n.children)
    return None


def _principles(search) -> str:
    p = search.principles_path
    if p and os.path.exists(p):
        txt = open(p).read().strip()
        if txt:
            return "\n\nHardware-aware learned principles (from earlier tuning on other operators):\n" + txt
    return ""


def build_prompt(search, node, refresh: bool) -> Tuple[str, str, List[int]]:
    options = [(i, c) for i, c in enumerate(node.children) if not c.dead]
    kind, question = _decision_text(node)
    opt_lines = []
    for j, (_, c) in enumerate(options):
        opt_lines.append(f"Option {j + 1}: {c.desc}")
    mod = search.ctx.mod
    user = (
        "Workload (TensorIR):\n" + mod.script() + "\n\n"
        f"Decisions already fixed on this path: {_path_text(node.path() + [])}\n\n"
        f"Current step ({kind}): {question}\n\n" + "\n\n".join(opt_lines) + "\n\n"
        "Search history so far (every structure tried, with the best measured program):\n"
        + _history_text(search) + "\n\n"
        + ("The best time found so far improved a lot since your last answer for this step; "
           "update your probabilities using the history.\n\n" if refresh else "")
        + f"First think about which option can give the lowest total time (H2D + kernel + After). "
          f"Then reply with one short sentence of reasoning, and a last line exactly in the form\n"
          f"PROBS: [p1, ..., p{len(options)}]\n"
          f"with {len(options)} probabilities that sum to 1, in option order."
    )
    return SYSTEM + _principles(search), user, [i for i, _ in options]


def _parse(text: str, k: int):
    m = re.findall(r"PROBS:\s*\[([^\]]*)\]", text or "")
    if not m:
        m = re.findall(r"\[([0-9eE.,\s+-]+)\]", text or "")
    if not m:
        return None
    try:
        vals = [float(x) for x in m[-1].replace(" ", "").split(",") if x != ""]
    except ValueError:
        return None
    if len(vals) != k or any(v < 0 for v in vals) or sum(vals) <= 0:
        return None
    s = sum(vals)
    return [v / s for v in vals]


def query_prior(search, node, refresh: bool):
    sys_p, user_p, idx = build_prompt(search, node, refresh)
    k = len(idx)
    probs_all = [0.0] * len(node.children)
    info = {"ok": False}
    effort = os.environ.get("ATIM_LLM_EFFORT", "xhigh")
    text = None
    for attempt in range(3):
        try:
            t0 = time.time()
            resp = _get_client().chat.completions.create(
                model=search.model, reasoning_effort=effort,
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}])
            text = resp.choices[0].message.content
            u = getattr(resp, "usage", None)
            info.update({
                "attempt": attempt, "api_latency_s": round(time.time() - t0, 2),
                "prompt_tokens": getattr(u, "prompt_tokens", None),
                "completion_tokens": getattr(u, "completion_tokens", None),
                "reasoning_tokens": getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None),
                "cached_tokens": getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None)})
            vals = _parse(text, k)
            if vals is not None:
                for i, v in zip(idx, vals):
                    probs_all[i] = v
                info.update({"ok": True, "response": text[-600:]})
                break
            info["parse_fail"] = (text or "")[-300:]
        except Exception as e:  # pylint: disable=broad-except
            info["error"] = str(e)[:300]
            if "no credits" in str(e) or "insufficient_quota" in str(e):
                # billing error, not a transient failure: stop the run instead of silently
                # continuing with a uniform prior (that would no longer be the LLM condition)
                print(f"LLM billing error, run stopped: {str(e)[:200]}", file=sys.stderr, flush=True)
                os._exit(3)  # called from inside TVM's C++ loop: exit directly
            time.sleep(5)
    if not info["ok"]:  # fallback (paper: random-walk policy on API failure)
        for i in idx:
            probs_all[i] = 1.0 / k
    usage_log = os.environ.get("ATIM_LLM_USAGE_LOG")
    if usage_log:
        with open(usage_log, "a") as f:
            f.write(json.dumps({"model": search.model, "effort": effort, **{
                kk: info.get(kk) for kk in ("prompt_tokens", "completion_tokens", "reasoning_tokens",
                                             "cached_tokens", "api_latency_s")}}) + "\n")
    if os.environ.get("TENSIFY_SAVE_PROMPTS") == "1" and search.log_path:
        with open(search.log_path + ".prompts", "a") as f:
            f.write(json.dumps({"iter": search.iteration, "system": sys_p, "user": user_p, "reply": text}) + "\n")
    return probs_all, info
