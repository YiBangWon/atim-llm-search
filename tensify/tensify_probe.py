"""Measure H2D / kernel / After (ms) of given traces with the simulator (ATiM bench mode).

usage: python tensify_probe.py <in.json> <out.json>
in.json: {"mod": <tvm json>, "target": str, "traces": [trace_json, ...]}
"""
import json
import sys

import tvm
from tvm.meta_schedule.arg_info import ArgInfo
from tvm.meta_schedule.runner.local_runner import default_alloc_argument


def main():
    spec = json.load(open(sys.argv[1]))
    mod = tvm.ir.load_json(spec["mod"])
    target = tvm.target.Target(spec["target"])
    dev = tvm.runtime.device("upmem", 0)
    out = []
    for tj in spec["traces"]:
        try:
            sch = tvm.tir.Schedule(mod)
            tvm.tir.schedule.Trace.apply_json_to_schedule(tj, sch)
            rt = tvm.build(sch.mod, target=target)
            args_info = [a.as_json() for a in ArgInfo.from_entry_func(sch.mod, remove_preproc=True)]
            args = default_alloc_argument(dev, args_info, 1)[0]
            ev = rt.time_evaluator(rt.entry_name, dev, number=1, repeat=1, bench=True)
            res = ev(*args).results
            out.append([1e3 * float(x) for x in res][:3])
        except Exception as e:  # pylint: disable=broad-except
            out.append({"error": str(e)[:300]})
    json.dump(out, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
