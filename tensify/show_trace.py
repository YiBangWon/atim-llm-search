import sys
sys.path.insert(0, "/root/atim/evaluation")
from tvm import meta_schedule as ms
from tvm.target import Target
from bench import get_base_module
mod = get_base_module("mmtv", 256, 512, 256, dtype="int32")
ctx = ms.TuneContext(mod=mod, target=Target("upmem --num-cores=2"), space_generator="post-order-apply", search_strategy="evolutionary", task_name="mmtv")
sp = ctx.generate_design_space()
print(str(sp[0].trace))
print("=====")
print(str(sp[4].trace))
