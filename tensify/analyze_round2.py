"""Which sketch / #DPU / #tasklet did ATiM's 1000 measured trials use, and how fast were they?"""
import json, sys, collections
sys.path.insert(0, "/root/atim/evaluation")
import tvm
from tvm import meta_schedule as ms
from tvm.target import Target
from bench import get_base_module

def sig(sch):
    """Leaf id = (rfactor?, loop depth of every *_local cache block)."""
    depths = {}
    def walk(stmt, d):
        if isinstance(stmt, tvm.tir.For):
            walk(stmt.body, d + 1)
        elif isinstance(stmt, tvm.tir.BlockRealize):
            nm = stmt.block.name_hint
            if nm.endswith("_local"):
                depths[nm] = d
            walk(stmt.block.body, d)
        elif isinstance(stmt, tvm.tir.SeqStmt):
            for x in stmt.seq: walk(x, d)
        elif hasattr(stmt, "body"):
            walk(stmt.body, d)
    walk(sch.mod["main"].body, 0)
    rf = any(i.kind.name == "RFactor" for i in sch.trace.insts)
    return (rf,) + tuple(sorted(depths.items()))

def binds(mod):
    out = collections.defaultdict(int)
    def f(n):
        if isinstance(n, tvm.tir.For) and n.kind == tvm.tir.ForKind.THREAD_BINDING:
            out[n.thread_binding.thread_tag] = max(out[n.thread_binding.thread_tag], int(n.extent))
    tvm.tir.stmt_functor.post_order_visit(mod["main"].body, f)
    return dict(out)

for run, (wl, m, n, k) in [("evo_mtv_4096_1_4096_s0", ("mtv", 4096, 1, 4096)),
                           ("evo_mmtv_256_512_256_s0", ("mmtv", 256, 512, 256))]:
    mod = get_base_module(wl, m, n, k, dtype="int32")
    ctx = ms.TuneContext(mod=mod, target=Target("upmem --num-cores=2"), space_generator="post-order-apply",
                         search_strategy="evolutionary", task_name=wl)
    leaves = {sig(s): i for i, s in enumerate(ctx.generate_design_space())}
    print(wl, 'leaf signatures:', leaves)
    d = f"/work/runs/round2/{run}"
    rows = []
    with open(f"{d}/database_tuning_record.json") as fh:
        for order, line in enumerate(fh):
            rec = json.loads(line)
            secs = rec[1][1]
            t = 1e3 * sum(secs) / len(secs) if secs and min(secs) < 1e9 else None
            sch = tvm.tir.Schedule(mod)
            tvm.tir.schedule.Trace.apply_json_to_schedule(rec[1][0], sch)
            tr = sch.trace
            b = binds(sch.mod)
            dpus = b.get("blockIdx.x", 1) * b.get("blockIdx.y", 1) * b.get("blockIdx.z", 1)
            rows.append({"order": order, "leaf": leaves.get(sig(sch), -1), "dpus": dpus,
                         "tasklets": b.get("threadIdx.x", 1), "ms": t})
    json.dump(rows, open(f"/work/tensify/round2_{wl}_rows.json", "w"))
    ok = [r for r in rows if r["ms"] is not None]
    print(f"== {wl}: {len(rows)} records, {len(rows)-len(ok)} failed")
    by = collections.defaultdict(list)
    for r in ok: by[r["leaf"]].append(r)
    for lf in sorted(by):
        v = by[lf]; first64 = sum(1 for r in v if r["order"] < 64); first256 = sum(1 for r in v if r["order"] < 256)
        print(f"leaf {lf}: n={len(v)} (in first64={first64}, first256={first256}) best={min(r['ms'] for r in v):.3f} "
              f"median={sorted(r['ms'] for r in v)[len(v)//2]:.3f}")
    best = sorted(ok, key=lambda r: r["ms"])[:5]
    rd = collections.defaultdict(list)
    for r in ok:
        rd[(r["leaf"] >= 4, 1 << (r["dpus"].bit_length() - 1))].append(r)
    print("by (rfactor, DPU bucket): n, n_first64, best:", {k: (len(v), sum(1 for r in v if r['order'] < 64), round(min(r['ms'] for r in v), 3)) for k, v in sorted(rd.items())})
    print("top5:", [(r["leaf"], r["dpus"], r["tasklets"], round(r["ms"], 3), r["order"]) for r in best])
    bd = collections.defaultdict(list)
    for r in ok:
        bucket = 1 << (r["dpus"].bit_length() - 1)
        bd[bucket].append(r["ms"])
    print("by #DPU bucket (pow2 floor): ", {b: (len(v), round(min(v), 3)) for b, v in sorted(bd.items())})
    bt = collections.defaultdict(list)
    for r in ok: bt[r["tasklets"]].append(r["ms"])
    print("by tasklets: ", {b: (len(v), round(min(v), 3)) for b, v in sorted(bt.items())})
