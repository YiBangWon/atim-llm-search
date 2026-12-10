# Round 2 (simulator, seed 0, 2026-11-24)
Best execution time found (ms, H2D + kernel + After, calibrated simulator model) after N trials.
LLM = GPT-6 Luna, reasoning_effort xhigh, at most 100 LLM calls per run.

| Workload | Search | @64 | @128 | @256 | @1000 | LLM cost |
|---|---|---|---|---|---|---|
| MTV 4096x4096 | ATiM (evolutionary) | 2.454 | 2.008 | 1.642 | 1.620 | - |
| | MCTS, no LLM | 2.040 | 1.724 | 1.724 | - | - |
| | MCTS + LLM | 3.391 | 3.357 | 2.121 | - | $0.18 |
| | MCTS + LLM + UPMEM facts | 1.776 | 1.776 | 1.719 | - | $0.23 |
| MMTV 256x512x256 | ATiM (evolutionary) | 11.738 | 3.828 | 2.709 | 1.996 | - |
| | MCTS, no LLM | 6.174 | 6.147 | 4.274 | - | - |
| | MCTS + LLM | 2.872 | 2.872 | (stopped at 190) | - | $0.21 |
| | MCTS + LLM + UPMEM facts | 85.238 | 5.440 | 5.440 | - | $0.26 |

Notes: one seed only; MMTV MCTS+LLM run was stopped at 190 trials (a candidate hung in the simulator for 13+ min).
