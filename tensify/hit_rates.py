import sys, collections
sys.path.insert(0, "/root/atim/evaluation"); sys.path.insert(0, "/work/tensify")
from tvm import meta_schedule as ms
from tvm.target import Target
from bench import get_base_module
from tensify_search import sample_program, launch_info, bucket_of, has_rfactor
N = 1000
for wl, (m, n, k) in [("mtv", (4096, 1, 4096)), ("mmtv", (256, 512, 256)), ("gemv", (1024, 1, 1024)), ("gemv", (8192, 1, 8192)),
                      ("ttv", (128, 256, 512)), ("red", (8388608, 1, 1)), ("mtv", (8192, 1, 8192)), ("mmtv", (512, 512, 512))]:
    mod = get_base_module(wl, m, n, k, dtype="int64" if wl == "red" else "int32")
    ctx = ms.TuneContext(mod=mod, target=Target("upmem --num-cores=2"), space_generator="post-order-apply", search_strategy="evolutionary", task_name=wl)
    res = []
    for si, sk in enumerate(ctx.generate_design_space()):
        c = collections.Counter(); ok = 0
        for j in range(N):
            s = sample_program(mod, sk, j + 1)
            if s is None: continue
            ok += 1; c[bucket_of(launch_info(s.mod)["dpus"])] += 1
        res.append(("R" if has_rfactor(sk.trace) else "N") + str(si) + ":" + "/".join(f"{100*c[b]/max(ok,1):.1f}" for b in range(4)))
    print(wl, m, n, k, " ".join(res), flush=True)
