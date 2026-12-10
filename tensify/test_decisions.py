import sys
sys.path.insert(0, "/root/atim/evaluation"); sys.path.insert(0, "/work/tensify")
import tvm
from tvm import meta_schedule as ms
from tvm.target import Target
from tvm.tir.schedule import Trace
from bench import get_base_module
from tensify_search import launch_info
mod = get_base_module("mmtv", 256, 512, 256, dtype="int32")
ctx = ms.TuneContext(mod=mod, target=Target("upmem --num-cores=2"), space_generator="post-order-apply", search_strategy="evolutionary", task_name="mmtv")
sp = ctx.generate_design_space()
for si in (0, 4):
    sk = sp[si]
    sch = tvm.tir.Schedule(mod, seed=3)
    Trace(sk.trace.insts, {}).apply_to_schedule(sch, remove_postproc=True)
    tr = sch.trace
    print("len sketch insts", len(sk.trace.insts), "len replay insts", len(tr.insts))
    for i, inst in enumerate(tr.insts):
        if inst.kind.name.startswith("SamplePerfectTile"):
            print(i, inst.kind.name, [int(a) if hasattr(a, "value") else a for a in inst.attrs], "decision", tr.decisions[inst], type(tr.decisions[inst]))
    # build new decisions: move everything to position 0 for every tile inst
    dec = {}
    for i, inst in enumerate(tr.insts):
        if inst in tr.decisions:
            d = tr.decisions[inst]
            if inst.kind.name == "SamplePerfectTile":
                vals = [int(x) for x in d]; p = 1
                for v in vals: p *= v
                new = [p] + [1] * (len(vals) - 1)
                dec[sk.trace.insts[i]] = new
            else:
                dec[sk.trace.insts[i]] = d
    sch2 = tvm.tir.Schedule(mod)
    Trace(sk.trace.insts, dec).apply_to_schedule(sch2, remove_postproc=True)
    print("after edit:", launch_info(sch2.mod), [list(map(int, sch2.trace.decisions[x])) for x in sch2.trace.insts if x.kind.name == "SamplePerfectTile"])
    sch2.enter_postproc()
    oks = [p.apply(sch2) for p in ctx.space_generator.postprocs]
    print("postprocs ok:", oks)
