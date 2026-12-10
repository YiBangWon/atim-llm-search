# Round 3: best execution time (ms, H2D + kernel + After) after N trials

Simulator + calibrated time model on server21. Geometric mean over seeds; (x) = speedup over ATiM (evo64) at the same trial count. LLM = gpt-6-luna, xhigh.

## MTV 4096x4096

| Search | seeds | trials run | @64 | @128 | @256 | @512 | wall (min) | LLM calls | LLM $ |
|---|---|---|---|---|---|---|---|---|---|
| ATiM (evolutionary, 64/iter) | 0,42 | 512,512 | 1.715 | 1.713 | 1.636 | 1.626 | 16 | 0 | 0.000 |
| ATiM, 16/iter | 0,42 | 512,512 | 1.699 (1.01x) | 1.665 (1.03x) | 1.622 (1.01x) | 1.621 (1.00x) | 22 | 0 | 0.000 |
| ATiM + offline XGB | 0,42 | 512,512 | 1.683 (1.02x) | 1.670 (1.03x) | 1.643 (1.00x) | 1.629 (1.00x) | 19 | 0 | 0.000 |
| Reasoning Compiler style (LLM mutators) + UPMEM facts | 0,42 | 54,516 | 2.158 (0.79x) | 2.158 (0.79x) | 2.158 (0.76x) | 1.977 (0.82x) | 46 | 147 | 0.338 |
| Ours: structure MCTS, uniform prior (no LLM) | 0,42 | 512,512 | 2.260 (0.76x) | 1.688 (1.02x) | 1.636 (1.00x) | 1.630 (1.00x) | 22 | 0 | 0.000 |

## MTV 4096x16384

| Search | seeds | trials run | @64 | @128 | @256 | @512 | wall (min) | LLM calls | LLM $ |
|---|---|---|---|---|---|---|---|---|---|
| ATiM (evolutionary, 64/iter) | 0,42 | 512,512 | 3.853 | 3.291 | 2.774 | 2.731 | 39 | 0 | 0.000 |
| ATiM, 16/iter | 0,42 | 512,512 | 4.407 (0.87x) | 2.803 (1.17x) | 2.739 (1.01x) | 2.724 (1.00x) | 47 | 0 | 0.000 |
| ATiM + offline XGB | 0,42 | 512,512 | 2.941 (1.31x) | 2.868 (1.15x) | 2.846 (0.97x) | 2.841 (0.96x) | 39 | 0 | 0.000 |
| Reasoning Compiler style (LLM mutators) + UPMEM facts | 0 | 541 | 18.062 (0.21x) | 18.055 (0.18x) | 18.055 (0.15x) | 18.055 (0.15x) | 89 | 234 | 0.460 |
| Ours: structure MCTS, uniform prior (no LLM) | 0,42 | 512,512 | 5.025 (0.77x) | 2.783 (1.18x) | 2.739 (1.01x) | 2.732 (1.00x) | 55 | 0 | 0.000 |

## MMTV 256x512x256

| Search | seeds | trials run | @64 | @128 | @256 | @512 | wall (min) | LLM calls | LLM $ |
|---|---|---|---|---|---|---|---|---|---|
| ATiM (evolutionary, 64/iter) | 0,42 | 512,512 | 6.651 | 6.651 | 2.740 | 1.975 | 25 | 0 | 0.000 |
| ATiM, 16/iter | 0,42 | 512,512 | 8.207 (0.81x) | 3.602 (1.85x) | 2.005 (1.37x) | 1.968 (1.00x) | 39 | 0 | 0.000 |
| ATiM + offline XGB | 0,42 | 512,512 | 2.033 (3.27x) | 2.011 (3.31x) | 2.011 (1.36x) | 1.985 (0.99x) | 28 | 0 | 0.000 |
| Reasoning Compiler style (LLM mutators) + UPMEM facts | 0 | 523 | 2.047 (3.25x) | 2.047 (3.25x) | 2.038 (1.34x) | 2.027 (0.97x) | 78 | 210 | 0.520 |
| Ours: structure MCTS, uniform prior (no LLM) | 0,42 | 512,512 | 2.270 (2.93x) | 1.996 (3.33x) | 1.983 (1.38x) | 1.979 (1.00x) | 33 | 0 | 0.000 |

## MMTV 64x128x256

| Search | seeds | trials run | @64 | @128 | @256 | @512 | wall (min) | LLM calls | LLM $ |
|---|---|---|---|---|---|---|---|---|---|
| ATiM (evolutionary, 64/iter) | 0,42 | 512,512 | 2.013 | 1.805 | 1.476 | 1.371 | 10 | 0 | 0.000 |
| ATiM, 16/iter | 0,42 | 512,512 | 1.654 (1.22x) | 1.282 (1.41x) | 1.242 (1.19x) | 1.230 (1.11x) | 22 | 0 | 0.000 |
| ATiM + offline XGB | 0,42 | 512,512 | 1.374 (1.47x) | 1.249 (1.45x) | 1.248 (1.18x) | 1.237 (1.11x) | 9 | 0 | 0.000 |
| Ours: structure MCTS, uniform prior (no LLM) | 0,42 | 512,512 | 1.437 (1.40x) | 1.364 (1.32x) | 1.363 (1.08x) | 1.363 (1.01x) | 16 | 0 | 0.000 |

A run with fewer than 512 trials ended by itself (Reasoning Compiler's official code ends the search the first time it finds no unmeasured candidate); its final best is carried to later trial counts.

