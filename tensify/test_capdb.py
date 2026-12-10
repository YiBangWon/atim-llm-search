import json, sys
sys.path.insert(0, "/work/tensify"); sys.path.insert(0, "/work")
import tvm
from tvm import meta_schedule as ms
from tvm.meta_schedule import _ffi_api  # C++ entry, same path EvolutionarySearch uses
from tvm.target import Target
from tensify_search import CappedTopKDatabase
src = ms.database.JSONDatabase(path_workload="/work/runs/round3/tfull_mtv_4096_1_4096_s0/database_workload.json",
                               path_tuning_record="/work/runs/round3/tfull_mtv_4096_1_4096_s0/database_tuning_record.json")
recs = src.get_all_tuning_records()
db = CappedTopKDatabase(25)
wl = db.commit_workload(recs[0].workload.mod)
for r in recs:
    db.commit_tuning_record(ms.database.TuningRecord(r.trace, wl, r.run_secs, r.target, r.args_info))
print("records", len(db), "python top_k(500)", len(db.get_top_k(wl, 500)),
      "C++ GetTopK(500)", len(_ffi_api.DatabaseGetTopK(db, wl, 500)), "top_k(10)", len(db.get_top_k(wl, 10)))
