"""Premise check: rebuild the best round-2 schedules with ATiM optimization levels 0-6 and measure."""
import json, sys
sys.path.insert(0, "/root/atim/evaluation")
import tvm
from tvm import meta_schedule as ms
from tvm.target import Target
from tvm.meta_schedule.arg_info import ArgInfo
from bench import get_base_module

KEY = "meta_schedule.optimization_level"
target = Target("upmem --num-cores=2")
builder = ms.builder.LocalBuilder(max_workers=4)
runner = ms.runner.LocalRunner()

def measure(schs):
    bins = builder.build([ms.builder.BuilderInput(s.mod, target) for s in schs])
    ins, idx = [], []
    for i, (s, b) in enumerate(zip(schs, bins)):
        if b.error_msg is None:
            ins.append(ms.runner.RunnerInput(b.artifact_path, "upmem", ArgInfo.from_entry_func(s.mod, remove_preproc=True)))
            idx.append(i)
    out = [None] * len(schs)
    for i, f in zip(idx, runner.run(ins)):
        r = f.result()
        out[i] = None if r.error_msg else 1e3 * sum(float(x) for x in r.run_secs) / len(r.run_secs)
    return out

for run, (wl, m, n, k) in [("evo_mtv_4096_1_4096_s0", ("mtv", 4096, 1, 4096)),
                           ("evo_mmtv_256_512_256_s0", ("mmtv", 256, 512, 256))]:
    d = f"/work/runs/round2/{run}"
    db = ms.database.JSONDatabase(f"{d}/database_workload.json", f"{d}/database_tuning_record.json", allow_missing=False)
    mod = get_base_module(wl, m, n, k, dtype="int32")
    recs = db.get_top_k(db.commit_workload(mod), 3)
    for ri, rec in enumerate(recs):
        schs = []
        for L in range(7):
            sch = tvm.tir.Schedule(mod)
            rec.trace.apply_to_schedule(sch, remove_postproc=False)
            sch.annotate(sch.get_block("root"), KEY, L)
            schs.append(sch)
        rf = any(i.kind.name == "RFactor" for i in rec.trace.insts)
        rec_ms = 1e3 * sum(float(x) for x in rec.run_secs) / len(rec.run_secs)
        res = measure(schs)
        print(json.dumps({"wl": wl, "rank": ri, "rfactor": rf, "recorded_ms": round(rec_ms, 4),
                          "ms_by_level": [None if x is None else round(x, 4) for x in res]}), flush=True)
