"""Two-level search for ATiM on UPMEM, following QiMeng-Tensify (ISCA 2026).

Upper level (QiMeng-Tensify idea, adapted to UPMEM):
  An MCTS tree over UPMEM structural decisions, in the order ATiM's rules apply them:
    depth 1: split the reduction across DPUs (rfactor) or not
    depth 2: number of DPUs (bucket)
    depth 3: WRAM cache placement (one of ATiM's sketches inside the chosen branch)
  Selection: a* = argmax_a [ g(s,a) + log pi(s,a) + sigma * Q(s,a) ], g ~ Gumbel(0,1)  (paper Eq. 2)
  pi(s,.) comes from the LLM, at most one LLM call per MCTS iteration (expansion or refresh),
  or is uniform (ablation). Q(s,a) = (global best time) / (best time found under a), i.e. the
  "highest performance achieved within the schedule rooted at a" (paper Sec. IV-B1).

Lower level (ATiM, unchanged): ATiM's EvolutionarySearch + XGBoost cost model, restricted to the
  chosen leaf (one sketch + one DPU bucket); it proposes `per_leaf_trials` programs per MCTS
  iteration (paper Algorithm 2's role: parameters are tuned by cost model + measurement, not by
  the LLM).
"""
import json
import logging
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import tvm
from tvm import meta_schedule as ms
from tvm.meta_schedule.database import PyDatabase
from tvm.meta_schedule.postproc import PyPostproc
from tvm.meta_schedule.search_strategy import PySearchStrategy, MeasureCandidate
from tvm.meta_schedule.utils import derived_object
from tvm.meta_schedule.arg_info import ArgInfo
from tvm.tir.schedule import Trace

logger = logging.getLogger("tensify")
logger.setLevel(logging.INFO)

# DPU-count buckets (64 DPUs per rank; the target allows up to 2560 DPUs).
DPU_BUCKETS = [(1, 256), (257, 512), (513, 1024), (1025, 1 << 30)]
DPU_BUCKET_TEXT = [
    "at most 256 DPUs (at most 4 ranks)",
    "257 to 512 DPUs (5 to 8 ranks)",
    "513 to 1024 DPUs (9 to 16 ranks)",
    "more than 1024 DPUs (more than 16 ranks)",
]
MIN_BUCKET_HIT = 0.02  # a (sketch, bucket) leaf needs >= 2% of random programs inside the bucket


# ----------------------------------------------------------------------------------------------
# Static features of a scheduled program
# ----------------------------------------------------------------------------------------------
def launch_info(mod, wram: bool = False) -> Dict[str, int]:
    """#DPUs (product of blockIdx extents), #tasklets (threadIdx.x extent); WRAM bytes per DPU if asked
    (needs lowering so that cache buffers are compacted to their tile size)."""
    ext: Dict[str, int] = {}

    def visit(n):
        if isinstance(n, tvm.tir.For) and n.kind == tvm.tir.ForKind.THREAD_BINDING:
            tag = n.thread_binding.thread_tag
            ext[tag] = max(ext.get(tag, 1), int(n.extent))

    tvm.tir.stmt_functor.post_order_visit(mod["main"].body, visit)
    dpus = ext.get("blockIdx.x", 1) * ext.get("blockIdx.y", 1) * ext.get("blockIdx.z", 1)
    tasklets = ext.get("threadIdx.x", 1)
    out = {"dpus": dpus, "tasklets": tasklets}
    if wram:
        out["wram_bytes"] = wram_bytes_per_dpu(mod, tasklets)
    return out


def wram_bytes_per_dpu(mod, tasklets: int) -> Optional[int]:
    try:
        low = tvm.lower(mod)
    except Exception:  # pylint: disable=broad-except
        return None
    total = 0

    def visit(n):
        nonlocal total
        if isinstance(n, tvm.tir.Allocate):
            scope = n.buffer_var.type_annotation.storage_scope
            if scope == "local":
                size = 1
                for d in n.extents:
                    size *= int(d)
                total += size * tvm.DataType(n.dtype).bits // 8

    for _, f in low.functions.items():
        if isinstance(f, tvm.tir.PrimFunc):
            tvm.tir.stmt_functor.post_order_visit(f.body, visit)
    return total * tasklets


def bucket_of(dpus: int) -> int:
    for i, (lo, hi) in enumerate(DPU_BUCKETS):
        if lo <= dpus <= hi:
            return i
    return len(DPU_BUCKETS) - 1


def has_rfactor(trace) -> bool:
    return any(inst.kind.name == "RFactor" for inst in trace.insts)


def loop_outline(mod, max_lines: int = 40) -> str:
    """Compact loop nest: one line per loop / block, with DPU / tasklet bindings marked."""
    lines: List[str] = []

    def walk(stmt, ind):
        if len(lines) >= max_lines:
            return
        if isinstance(stmt, tvm.tir.For):
            kind = "loop"
            if stmt.kind == tvm.tir.ForKind.THREAD_BINDING:
                tag = stmt.thread_binding.thread_tag
                kind = "DPUs" if tag.startswith("blockIdx") else "tasklets"
            elif stmt.kind == tvm.tir.ForKind.UNROLLED:
                kind = "unrolled"
            lines.append(f"{'  ' * ind}for {stmt.loop_var.name} in range({int(stmt.extent)})  # {kind}")
            walk(stmt.body, ind + 1)
        elif isinstance(stmt, tvm.tir.BlockRealize):
            blk = stmt.block
            if blk.name_hint != "root":
                rd = ",".join(sorted({r.buffer.name for r in blk.reads}))
                wr = ",".join(sorted({w.buffer.name for w in blk.writes}))
                lines.append(f"{'  ' * ind}block {blk.name_hint}: reads {rd} -> writes {wr}")
            walk(blk.body, ind + (0 if blk.name_hint == "root" else 1))
        elif isinstance(stmt, tvm.tir.SeqStmt):
            for s in stmt.seq:
                walk(s, ind)
        elif hasattr(stmt, "body"):
            walk(stmt.body, ind)

    walk(mod["main"].body, 0)
    return "\n".join(lines)


def sample_program(mod, sketch, seed: int):
    sch = tvm.tir.Schedule(mod, seed=seed)
    try:
        Trace(sketch.trace.insts, {}).apply_to_schedule(sch, remove_postproc=True)
    except Exception:  # pylint: disable=broad-except
        return None
    return sch


# ----------------------------------------------------------------------------------------------
# Postproc that keeps a leaf's programs inside its DPU bucket
# ----------------------------------------------------------------------------------------------
@derived_object
class CappedTopKDatabase(PyDatabase):
    """Leaf database: a MemoryDatabase whose get_top_k returns at most `cap` records.

    ATiM's PickBestFromDatabase asks the database for max_trials records. Early in the search
    (st < 0.4 * max_trials) it returns all of them whenever the records hold only rfactor or only
    non-rfactor programs, which is always the case inside one leaf. Once a leaf has more measured
    records than population_size, the evolution indexes past its bitmask and corrupts the heap.
    The cap gives the evolution ATiM's intended number of measured seeds
    (population_size * init_measured_ratio) and keeps the population within bounds.
    """

    def __init__(self, cap: int):
        super().__init__()
        self.cap = cap
        self.mem = ms.database.MemoryDatabase()

    def has_workload(self, mod) -> bool:
        return self.mem.has_workload(mod)

    def commit_workload(self, mod):
        return self.mem.commit_workload(mod)

    def commit_tuning_record(self, record) -> None:
        self.mem.commit_tuning_record(record)

    def get_top_k(self, workload, top_k: int):
        return self.mem.get_top_k(workload, min(top_k, self.cap))

    def get_all_tuning_records(self):
        return self.mem.get_all_tuning_records()

    def __len__(self) -> int:
        return len(self.mem)


@derived_object
class DPUBucketFilter(PyPostproc):
    def __init__(self, lo: int, hi: int):
        super().__init__()
        self.lo = lo
        self.hi = hi

    def _initialize_with_tune_context(self, context) -> None:
        pass

    def apply(self, sch) -> bool:
        try:
            d = launch_info(sch.mod)["dpus"]
        except Exception:  # pylint: disable=broad-except
            return False
        return self.lo <= d <= self.hi

    def clone(self):
        return DPUBucketFilter(self.lo, self.hi)

    def __str__(self) -> str:
        return f"DPUBucketFilter({self.lo},{self.hi})"


# ----------------------------------------------------------------------------------------------
# Targeted sampler: random programs of one sketch whose #DPUs falls in a chosen bucket.
# ATiM's own random sampling puts 93-100% of programs at <= 256 DPUs (measured on MTV/MMTV/GEMV),
# so large-DPU buckets are reached only by mutation. Here the outermost factor of each tile
# decision is drawn log-uniformly (with prob. 0.5; otherwise ATiM's random decision is kept),
# and programs outside the bucket or rejected by ATiM's postprocs are discarded.
# ----------------------------------------------------------------------------------------------
def _prime_factors(x: int) -> List[int]:
    out, p = [], 2
    while p * p <= x:
        while x % p == 0:
            out.append(p)
            x //= p
        p += 1
    if x > 1:
        out.append(x)
    return out


class TargetedSampler:
    def __init__(self, mod, sketch, postprocs, rng: random.Random):
        self.mod = mod
        self.insts = list(sketch.trace.insts)
        self.postprocs = postprocs
        self.rng = rng
        self.tile_info: Dict[int, Tuple[str, int, int, List[int]]] = {}
        for attempt in range(20):
            sch = sample_program(mod, sketch, seed=rng.randint(1, 1 << 30))
            if sch is not None and len(sch.trace.insts) == len(self.insts):
                break
        else:
            raise RuntimeError("cannot replay sketch")
        for i, inst in enumerate(sch.trace.insts):
            if inst.kind.name in ("SamplePerfectTile", "SamplePerfectTile2"):
                d = [int(x) for x in sch.trace.decisions[inst]]
                e = 1
                for v in d:
                    e *= v
                self.tile_info[i] = (inst.kind.name, e, len(d), [int(a) for a in inst.attrs])

    def _biased(self, i: int) -> Optional[List[int]]:
        kind, e, n, attrs = self.tile_info[i]
        if kind == "SamplePerfectTile2":
            lo, hi = attrs[1], attrs[2]
            divs = [d for d in range(1, e + 1) if e % d == 0 and lo <= d <= hi and e // d >= 1]
            if not divs:
                return None
            f0 = self.rng.choice(divs)
            return [f0, e // f0]
        max_inner = attrs[1] if len(attrs) > 1 else -1
        min_inner = attrs[2] if len(attrs) > 2 else 1
        for _ in range(8):
            primes = _prime_factors(e)
            self.rng.shuffle(primes)
            k = self.rng.randint(0, len(primes))
            f = [1] * n
            for p in primes[:k]:
                f[0] *= p
            for p in primes[k:]:
                f[self.rng.randint(1, n - 1) if n > 1 else 0] *= p
            if (max_inner <= 0 or f[-1] <= max_inner) and f[-1] >= min_inner:
                return f
        return None

    def sample(self, bucket: Optional[int], tries: int = 64):
        """One verified (postprocessed) program in `bucket` (None = any bucket), or None."""
        for _ in range(tries):
            seed = self.rng.randint(1, 1 << 30)
            base = tvm.tir.Schedule(self.mod, seed=seed)
            try:
                Trace(self.insts, {}).apply_to_schedule(base, remove_postproc=True)
            except Exception:  # pylint: disable=broad-except
                continue
            btr = base.trace
            if len(btr.insts) != len(self.insts):
                continue
            dec = {}
            for i, inst in enumerate(btr.insts):
                if inst in btr.decisions:
                    d = btr.decisions[inst]
                    if i in self.tile_info and self.rng.random() < 0.5:
                        nd = self._biased(i)
                        if nd is not None:
                            d = nd
                    dec[self.insts[i]] = d
            sch = tvm.tir.Schedule(self.mod, seed=seed)
            try:
                Trace(self.insts, dec).apply_to_schedule(sch, remove_postproc=True)
            except Exception:  # pylint: disable=broad-except
                continue
            if bucket is not None and bucket_of(launch_info(sch.mod)["dpus"]) != bucket:
                continue
            sch.enter_postproc()
            ok = True
            for p in self.postprocs:
                try:
                    if not p.apply(sch):
                        ok = False
                        break
                except Exception:  # pylint: disable=broad-except
                    ok = False
                    break
            if ok:
                return sch
        return None


# ----------------------------------------------------------------------------------------------
# MCTS tree
# ----------------------------------------------------------------------------------------------
class Node:
    def __init__(self, key, depth: int, parent=None, desc: str = ""):
        self.key = key  # decision value taken to reach this node
        self.depth = depth
        self.parent = parent
        self.desc = desc  # text describing the option (for the prompt)
        self.children: List["Node"] = []
        self.prior: Optional[List[float]] = None  # over children
        self.prior_ref_best: float = float("inf")  # global best (ms) when the prior was made
        self.prior_source: str = ""
        self.best_ms: float = float("inf")
        self.visits: int = 0
        self.dead: bool = False
        # leaf data
        self.leaf_id: Optional[int] = None

    def path(self) -> List["Node"]:
        out, n = [], self
        while n is not None and n.parent is not None:
            out.append(n)
            n = n.parent
        return list(reversed(out))

    def alive_children(self) -> List["Node"]:
        return [c for c in self.children if not c.dead]


class Leaf:
    def __init__(self, leaf_id, sketch_idx, bucket, sketch, sample_sch, hit_rate):
        self.leaf_id = leaf_id
        self.sketch_idx = sketch_idx
        self.bucket = bucket
        self.sketch = sketch
        self.sample_sch = sample_sch
        self.hit_rate = hit_rate
        self.inner = None
        self.db = None
        self.n_measured = 0
        self.best_ms = float("inf")
        self.best_trace_json = None
        self.best_info = None  # launch_info of best program
        self.breakdown = None  # [h2d, kernel, after] ms of best program (probed)
        self.breakdown_for = None  # best_ms value the breakdown belongs to
        self.inner_broken = False


@derived_object
class TensifySearch(PySearchStrategy):
    def __init__(
        self,
        prior: str = "llm",  # "llm" or "uniform"
        per_leaf_trials: int = 16,
        sigma: float = 5.0,
        refresh_gain: float = 0.10,
        prior_mix: float = 0.25,
        model: str = "gpt-6-luna",
        principles_path: str = "",
        log_path: str = "",
        n_feasibility_samples: int = 300,
        inner_population: int = 128,
        seed: int = 0,
    ):
        super().__init__()
        self.prior_mode = prior
        self.per_leaf_trials = per_leaf_trials
        self.sigma = sigma
        self.refresh_gain = refresh_gain
        self.prior_mix = prior_mix
        self.model = model
        self.principles_path = principles_path
        self.log_path = log_path
        self.n_feasibility_samples = n_feasibility_samples
        self.inner_population = inner_population
        self.seed = seed
        self.ctx = None
        self._reset_state()

    # ------------------------------------------------------------------ bookkeeping
    def _reset_state(self):
        self.root: Optional[Node] = None
        self.leaves: List[Leaf] = []
        self.trial_count = 0
        self.max_trials = 0
        self.database = None
        self.cost_model = None
        self.global_best_ms = float("inf")
        self.pending: Optional[Tuple[Node, Leaf]] = None
        self.iteration = 0
        self.rng = random.Random(self.seed)
        self.llm = None
        self.t_llm = 0.0
        self.t_inner = 0.0
        self.t_probe = 0.0
        self.n_llm_calls = 0
        self.measured_hashes = set()
        self.samplers = []

    def _log(self, rec: dict):
        if not self.log_path:
            return
        rec = dict(rec)
        rec["t"] = round(time.time(), 3)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _initialize_with_tune_context(self, context) -> None:
        self.ctx = context

    def clone(self):
        return TensifySearch(
            prior=self.prior_mode, per_leaf_trials=self.per_leaf_trials, sigma=self.sigma,
            refresh_gain=self.refresh_gain, prior_mix=self.prior_mix, model=self.model, principles_path=self.principles_path,
            log_path=self.log_path, n_feasibility_samples=self.n_feasibility_samples,
            inner_population=self.inner_population, seed=self.seed)

    # ------------------------------------------------------------------ tree construction
    def _build_tree(self, design_spaces) -> None:
        mod = self.ctx.mod
        postprocs = list(self.ctx.space_generator.postprocs)
        # 1) feasibility of each (sketch, DPU bucket): verified programs from the targeted sampler
        self.samplers = []
        per_sketch: List[Dict[int, Tuple[float, object]]] = []
        for si, sk in enumerate(design_spaces):
            smp = TargetedSampler(mod, sk, postprocs, random.Random(self.seed * 7919 + si + 1))
            self.samplers.append(smp)
            counts: Dict[int, List] = {}
            n_try = self.n_feasibility_samples
            for _ in range(n_try):
                sch = smp.sample(None, tries=1)
                if sch is None:
                    continue
                bkt = bucket_of(launch_info(sch.mod)["dpus"])
                if bkt not in counts:
                    counts[bkt] = [0, sch]
                counts[bkt][0] += 1
            per_sketch.append({bk: (c / n_try, sm) for bk, (c, sm) in counts.items()})
            self._log({"event": "feasibility", "sketch": si, "rfactor": has_rfactor(sk.trace),
                       "hit": {str(bk): round(v[0], 3) for bk, v in sorted(per_sketch[-1].items())}})
        # 2) tree: rfactor -> bucket -> sketch (WRAM placement)
        self.root = Node(key=None, depth=0)
        branches: Dict[bool, List[int]] = {}
        for si, sk in enumerate(design_spaces):
            branches.setdefault(has_rfactor(sk.trace), []).append(si)
        for rf in sorted(branches):
            rf_desc = (
                "Split the reduction axis across DPUs (rfactor): each DPU reduces only a slice of the "
                "reduction axis and writes partial results; the host copies all partial results back "
                "and adds them up."
                if rf else
                "Do not split the reduction axis across DPUs: each DPU computes complete output elements "
                "(the whole reduction for its outputs stays inside one DPU)."
            )
            n_rf = Node(key=("rfactor", rf), depth=1, parent=self.root, desc=rf_desc)
            for bk in range(len(DPU_BUCKETS)):
                sk_ids = [si for si in branches[rf] if per_sketch[si].get(bk, (0, None))[0] >= MIN_BUCKET_HIT]
                if not sk_ids:
                    continue
                n_b = Node(key=("dpus", bk), depth=2, parent=n_rf, desc=f"Use {DPU_BUCKET_TEXT[bk]}.")
                for vi, si in enumerate(sk_ids):
                    hit, sample = per_sketch[si][bk]
                    leaf = Leaf(len(self.leaves), si, bk, design_spaces[si], sample, hit)
                    self.leaves.append(leaf)
                    n_s = Node(key=("sketch", si), depth=3, parent=n_b,
                               desc=f"WRAM placement variant {vi + 1} (ATiM sketch {si}). Example loop nest "
                                    f"(tile sizes are only an example; they are tuned later):\n"
                                    + loop_outline(sample.mod))
                    n_s.leaf_id = leaf.leaf_id
                    n_b.children.append(n_s)
                if n_b.children:
                    n_rf.children.append(n_b)
            if n_rf.children:
                self.root.children.append(n_rf)
        self._log({"event": "tree", "leaves": [
            {"leaf": l.leaf_id, "sketch": l.sketch_idx, "rfactor": has_rfactor(l.sketch.trace),
             "bucket": l.bucket, "hit": round(l.hit_rate, 3)} for l in self.leaves]})

    # ------------------------------------------------------------------ inner (ATiM) search per leaf
    def _inner(self, leaf: Leaf):
        if leaf.inner is not None:
            return leaf.inner
        ctx = self.ctx
        sg = ctx.space_generator
        lo, hi = DPU_BUCKETS[leaf.bucket]
        postprocs = [DPUBucketFilter(lo, hi)] + [p.clone() for p in sg.postprocs]
        mut = {m.clone(): float(p.value) for m, p in sg.mutator_probs.items()}
        leaf_space = ms.space_generator.PostOrderApply(sch_rules=[], postprocs=postprocs, mutator_probs=mut)
        leaf_ctx = ms.TuneContext(
            mod=ctx.mod, target=ctx.target, space_generator=leaf_space, search_strategy=None,
            task_name=f"{ctx.task_name}_leaf{leaf.leaf_id}",
            rand_state=(self.seed * 1000 + leaf.leaf_id + 1),
            num_threads=1)  # one thread: the Python bucket filter is never called concurrently
        # ATiM's evolutionary search; population scaled to the batch (128 for 16 picks, ATiM: 512 for 64).
        # init_min_unmeasured=0: random init programs rarely fall in large-DPU buckets, so evolution
        # starts from the leaf's measured programs (random exploration is added by the caller).
        inner = ms.search_strategy.EvolutionarySearch(
            population_size=self.inner_population, init_min_unmeasured=0)
        inner._initialize_with_tune_context(leaf_ctx)  # pylint: disable=protected-access
        leaf.db = CappedTopKDatabase(int(self.inner_population * 0.2))  # ATiM default init_measured_ratio
        inner.pre_tuning(self.max_trials, self.per_leaf_trials, [leaf.sketch], leaf.db, self.cost_model)
        leaf.inner = inner
        leaf.ctx = leaf_ctx
        return inner

    # ------------------------------------------------------------------ selection
    def _q(self, node: Node) -> float:
        if node.best_ms < float("inf"):
            return min(1.0, self.global_best_ms / node.best_ms)
        # unvisited: first-play value = parent's value
        par = node.parent
        if par is not None and par.best_ms < float("inf"):
            return min(1.0, self.global_best_ms / par.best_ms)
        return 0.0

    def _pick_child(self, node: Node, prior: List[float]) -> Node:
        alive = [(i, c) for i, c in enumerate(node.children) if not c.dead]
        best, best_s = None, -float("inf")
        tot = sum(max(prior[i], 0.0) for i, _ in alive) or 1.0
        for i, c in alive:
            # prior smoothing: an over-confident wrong LLM prior must stay recoverable
            p = (1.0 - self.prior_mix) * max(prior[i], 0.0) / tot + self.prior_mix / len(alive)
            p = max(p, 1e-3)
            g = -math.log(-math.log(max(self.rng.random(), 1e-12)))
            s = g + math.log(p) + self.sigma * self._q(c)
            if s > best_s:
                best, best_s = c, s
        return best

    def _select_leaf(self) -> Optional[Node]:
        node = self.root
        llm_used = False
        while node.children:
            alive = node.alive_children()
            if not alive:
                node.dead = True
                return None
            if len(node.children) == 1:
                prior = [1.0]
                if node.prior is None:
                    node.prior, node.prior_source = [1.0], "single"
            else:
                need_expand = node.prior is None
                need_refresh = (
                    node.prior is not None and node.prior_source == "llm"
                    and node.prior_ref_best < float("inf")
                    and node.prior_ref_best / self.global_best_ms >= 1.0 + self.refresh_gain
                )
                if self.prior_mode == "uniform":
                    if node.prior is None:
                        node.prior = [1.0 / len(node.children)] * len(node.children)
                        node.prior_source = "uniform"
                    prior = node.prior
                elif (need_expand or need_refresh) and not llm_used:
                    llm_used = True
                    node.prior = self._llm_prior(node, refresh=not need_expand)
                    node.prior_ref_best = self.global_best_ms
                    prior = node.prior
                elif node.prior is None:
                    prior = [1.0 / len(node.children)] * len(node.children)  # random rollout
                else:
                    prior = node.prior
            node = self._pick_child(node, prior)
            if node is None:
                return None
        return node

    # ------------------------------------------------------------------ LLM prior
    def _llm_prior(self, node: Node, refresh: bool) -> List[float]:
        from tensify_prior import query_prior  # pylint: disable=import-outside-toplevel

        self._probe_breakdowns()
        t0 = time.time()
        probs, info = query_prior(self, node, refresh)
        dt = time.time() - t0
        self.t_llm += dt
        self.n_llm_calls += 1
        node.prior_source = "llm" if info.get("ok") else "fallback"
        self._log({"event": "llm", "iter": self.iteration, "depth": node.depth,
                   "path": [str(n.key) for n in node.path()], "refresh": refresh,
                   "probs": probs, "latency_s": round(dt, 2), **info})
        return probs

    def _probe_breakdowns(self) -> None:
        """Measure H2D / kernel / After of the best program of each measured leaf (for the prompt)."""
        todo = [l for l in self.leaves if l.best_trace_json is not None and l.breakdown_for != l.best_ms]
        if not todo:
            return
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="tensify_probe_") as td:
            spec = {"mod": tvm.ir.save_json(self.ctx.mod), "target": str(self.ctx.target),
                    "traces": [l.best_trace_json for l in todo]}
            inp, outp = os.path.join(td, "in.json"), os.path.join(td, "out.json")
            with open(inp, "w") as f:
                json.dump(spec, f)
            try:
                subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "tensify_probe.py"),
                                inp, outp], cwd=td, timeout=900, check=False,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                res = json.load(open(outp))
            except Exception as e:  # pylint: disable=broad-except
                self._log({"event": "probe_error", "error": str(e)[:300]})
                res = [None] * len(todo)
        for l, r in zip(todo, res):
            if isinstance(r, list) and len(r) == 3:
                l.breakdown = r
            l.breakdown_for = l.best_ms
        self.t_probe += time.time() - t0
        self._log({"event": "probe", "n": len(todo), "sec": round(time.time() - t0, 1),
                   "results": {str(l.leaf_id): l.breakdown for l in todo}})

    # ------------------------------------------------------------------ SearchStrategy API
    def pre_tuning(self, max_trials, num_trials_per_iter, design_spaces, database=None, cost_model=None):
        self._reset_state()
        self.max_trials = max_trials
        self.database = database
        self.cost_model = cost_model
        t0 = time.time()
        self._build_tree(list(design_spaces))
        self._log({"event": "pre_tuning", "max_trials": max_trials, "n_leaves": len(self.leaves),
                   "sec": round(time.time() - t0, 1), "prior": self.prior_mode})

    def post_tuning(self) -> None:
        if self.log_path and self.prior_mode == "llm":
            try:
                self._probe_breakdowns()  # final feedback for prompt learning (after tuning; not timed)
            except Exception:  # pylint: disable=broad-except
                pass
        self._log({"event": "leaves", "leaves": [
            {"leaf": l.leaf_id, "rfactor": has_rfactor(l.sketch.trace), "bucket": l.bucket,
             "sketch": l.sketch_idx, "n": l.n_measured,
             "best_ms": None if l.best_ms == float("inf") else round(l.best_ms, 4),
             "best_info": l.best_info, "breakdown": l.breakdown} for l in self.leaves if l.n_measured]})
        for l in self.leaves:
            if l.inner is not None:
                try:
                    l.inner.post_tuning()
                except Exception:  # pylint: disable=broad-except
                    pass
        self._log({"event": "done", "trials": self.trial_count, "best_ms": self.global_best_ms,
                   "llm_calls": self.n_llm_calls, "t_llm": round(self.t_llm, 1),
                   "t_inner": round(self.t_inner, 1), "t_probe": round(self.t_probe, 1)})

    def _eps(self) -> float:
        """ATiM's adaptive epsilon-greedy schedule (0.5 -> 0.05 over the first 40% of trials)."""
        e0 = 0.05
        return max(0.5 - (0.5 - e0) * self.trial_count / (self.max_trials * 0.4), e0)

    def _targeted(self, leaf: Leaf, n: int, pool: int):
        """n new verified in-bucket programs of the leaf; if pool > n, keep the top n by cost model."""
        smp = self.samplers[leaf.sketch_idx]
        out, seen = [], set()
        budget = max(64, int(pool / max(leaf.hit_rate, 0.02) * 2))
        for _ in range(budget):
            if len(out) >= pool:
                break
            sch = smp.sample(leaf.bucket, tries=1)
            if sch is None:
                continue
            h = tvm.ir.structural_hash(sch.mod)
            if h in self.measured_hashes or h in seen:
                continue
            seen.add(h)
            out.append(sch)
        cands = [MeasureCandidate(sch, ArgInfo.from_entry_func(sch.mod, remove_preproc=True)) for sch in out]
        if len(cands) > n and self.cost_model is not None:
            try:
                scores = list(self.cost_model.predict(self.ctx, cands))
                order = sorted(range(len(cands)), key=lambda i: -scores[i])
                cands = [cands[i] for i in order[:n]]
            except Exception as e:  # pylint: disable=broad-except
                self._log({"event": "predict_error", "error": str(e)[:200]})
                cands = cands[:n]
        return cands[:n]

    def generate_measure_candidates(self) -> Optional[List[MeasureCandidate]]:
        if self.trial_count >= self.max_trials or self.root is None:
            return None
        remaining = self.max_trials - self.trial_count
        k = min(self.per_leaf_trials, remaining)
        for _attempt in range(64):
            node = self._select_leaf()
            if node is None:
                return None
            leaf = self.leaves[node.leaf_id]
            t0 = time.time()
            inner_cands: List = []
            if leaf.n_measured > 0:
                # ATiM evolutionary search inside the leaf + epsilon random (targeted) programs
                n_rand = int(round(self._eps() * k))
                got = []
                if not leaf.inner_broken:
                    try:
                        got = self._inner(leaf).generate_measure_candidates() or []
                    except Exception as e:  # pylint: disable=broad-except
                        # never call this inner search again (its state may be inconsistent);
                        # the leaf continues with targeted programs ranked by the cost model
                        leaf.inner_broken = True
                        self._log({"event": "inner_error", "leaf": leaf.leaf_id, "error": str(e)[-1500:]})
                        got = []
                if leaf.inner_broken:
                    n_rand = 0
                    rand_cands = self._targeted(leaf, k, 4 * k)
                for c in got:
                    if len(inner_cands) >= k - n_rand:
                        break
                    if tvm.ir.structural_hash(c.sch.mod) not in self.measured_hashes:
                        inner_cands.append(c)
                if not leaf.inner_broken:
                    rand_cands = self._targeted(leaf, k - len(inner_cands), k - len(inner_cands))
            else:
                # first visit (paper Alg. 2): random programs of the leaf, top-k by the cost model
                self._inner(leaf)
                rand_cands = self._targeted(leaf, k, 4 * k)
            self.t_inner += time.time() - t0
            cands = inner_cands + rand_cands
            if not cands:
                node.dead = True
                self._log({"event": "leaf_dead", "leaf": leaf.leaf_id})
                continue
            self.pending = (node, leaf, len(inner_cands))
            self.iteration += 1
            return cands
        return None

    def notify_runner_results(self, measure_candidates, results) -> None:
        if self.pending is None:
            return
        node, leaf, n_inner = self.pending
        self.pending = None
        if n_inner > 0:
            leaf.inner.notify_runner_results(list(measure_candidates)[:n_inner], list(results)[:n_inner])
        wl = leaf.db.commit_workload(self.ctx.mod)
        it_best = float("inf")
        it_best_sch = None
        for cand, res in zip(measure_candidates, results):
            self.measured_hashes.add(tvm.ir.structural_hash(cand.sch.mod))
            secs = [float(x) for x in (res.run_secs or [])]
            if res.error_msg or not secs or max(secs) >= 1e9:
                continue
            leaf.db.commit_tuning_record(ms.database.TuningRecord(
                cand.sch.trace, wl, run_secs=secs, target=self.ctx.target, args_info=cand.args_info))
            t = 1e3 * sum(secs) / len(secs)
            if t < it_best:
                it_best, it_best_sch = t, cand.sch
        self.trial_count += len(results)
        leaf.n_measured += len(results)
        improved = it_best < leaf.best_ms
        if improved:
            leaf.best_ms = it_best
            leaf.best_trace_json = it_best_sch.trace.as_json()
            leaf.best_info = launch_info(it_best_sch.mod, wram=True)
        # backpropagation: best time within each subtree
        n = node
        while n is not None:
            n.visits += 1
            n.best_ms = min(n.best_ms, it_best)
            n = n.parent
        self.global_best_ms = min(self.global_best_ms, it_best)
        self._log({"event": "iter", "iter": self.iteration, "leaf": leaf.leaf_id,
                   "path": [str(x.key) for x in node.path()], "n": len(results),
                   "iter_best_ms": None if it_best == float("inf") else round(it_best, 4),
                   "leaf_best_ms": None if leaf.best_ms == float("inf") else round(leaf.best_ms, 4),
                   "global_best_ms": None if self.global_best_ms == float("inf") else round(self.global_best_ms, 4),
                   "trials": self.trial_count, "best_info": leaf.best_info})
