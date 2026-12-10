"""Offline XGBoost cost model from the prompt-learning runs (QiMeng-Tensify Sec. IV-C; same mechanism
as ATiM's reuse_cost_model option). usage: python train_offline_xgb.py <out.tar> <run_dir> [<run_dir> ...]"""
import json
import sys

sys.path.insert(0, "/root/atim/evaluation")
import tvm  # noqa: E402
from tvm import meta_schedule as ms  # noqa: E402
from tvm.meta_schedule.arg_info import ArgInfo  # noqa: E402
from tvm.meta_schedule.runner import RunnerResult  # noqa: E402
from tvm.target import Target  # noqa: E402
from bench import get_base_module  # noqa: E402


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    cm = ms.CostModel.create("xgb", num_tuning_cores=2)
    total = 0
    for d in runs:
        summ = json.load(open(f"{d}/summary.json"))
        op, m, n, k = summ["workload"]
        mod = get_base_module(op, m, n, k, dtype="int64" if op == "red" else "int32")
        ctx = ms.TuneContext(mod=mod, target=Target("upmem --num-cores=2"), space_generator="post-order-apply",
                             search_strategy="evolutionary", task_name=op)
        cands, results = [], []
        for line in open(f"{d}/database_tuning_record.json"):
            rec = json.loads(line)
            secs = rec[1][1]
            if not secs or max(secs) >= 1e9:
                continue
            sch = tvm.tir.Schedule(mod)
            tvm.tir.schedule.Trace.apply_json_to_schedule(rec[1][0], sch)
            cands.append(ms.MeasureCandidate(sch, ArgInfo.from_entry_func(sch.mod, remove_preproc=True)))
            results.append(RunnerResult(run_secs=[float(x) for x in secs], error_msg=None))
        if cands:
            cm.update(ctx, cands, results)
            total += len(cands)
        print(d, len(cands), flush=True)
    cm.save(out)
    print("saved", out, "records", total)


if __name__ == "__main__":
    main()
