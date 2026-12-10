# rc_port

`mcts_search.py`, `llm_guidance.py` come from Reasoning Compiler
(https://github.com/he-actlab/REASONING_COMPILER, commit `1390945b7`, Apache License 2.0)
and were modified to run inside ATiM's TVM (TVM 0.13). The changes are listed in the top-level
README ("Reasoning Compiler 이식 시 바꾼 점"). Copy both files to
`python/tvm/meta_schedule/search_strategy/` of ATiM; `atim_sim.patch` registers them in `__init__.py`.
