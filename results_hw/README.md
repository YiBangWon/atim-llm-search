# 실제 UPMEM 서버 실험 결과

ATiM의 자동 탐색을 LLM 방식으로 바꿔 본 실험의 결과 데이터다.
실험 하나는 후보 코드 1000개를 만들어 실제 장비에서 실행 시간을 잰 것이다.

## 비교한 방식

| `method` | 실행 이름의 앞부분 | 내용 |
|---|---|---|
| ATiM | `evo64` | 원래 ATiM의 탐색 (기준) |
| Tensify | `tllm` | LLM이 유망한 탐색 영역을 고르는 방식 |
| RC | `rcpim` | LLM이 후보마다 변형 방법을 고르는 방식 (Reasoning Compiler) |
| ATiM+read_levels_4567 | `evo64r` | ATiM 탐색 그대로, 입력 복사 위치 후보를 level 4, 6에서 4, 5, 6, 7로 늘린 것 |

실행 이름은 `<방식>_<연산>_<크기 3개>_s<seed>` 형식이다. 예: `evo64_mtv_4096_1_4096_s0`.

## 파일

| 파일 | 내용 |
|---|---|
| `summary.csv` | 실험마다 한 줄. 세 지표와 전체 시간 |
| `top5.csv` | 실험마다 가장 빨랐던 후보 5개의 실행 시간 |
| `read_levels.csv` | 입력 복사 위치별 후보 수와 가장 빠른 기록 (복사 위치 확장 실험 4개와 그 기준인 ATiM 실험 4개) |
| `runs/<round>/<실행 이름>/` | 실험별 원본 파일 |

### `summary.csv`의 열

| 열 | 뜻 |
|---|---|
| `round` | 실험 묶음. `hw2`, `hw3`은 ATiM, Tensify, RC 비교이고 `hw4`는 복사 위치 확장 |
| `status` | `done`은 완료, `stopped_by_user`는 도중에 멈춤, `timeout_no_summary`는 4시간 제한에 걸려 결과 없음 |
| `best_ms` | 가장 빠른 후보의 실행 시간 (ms) |
| `trials_to_best` | 그 후보가 몇 번째로 측정됐는가 |
| `time_to_best_s` | 실험 시작부터 그 후보를 측정하기까지 걸린 시간 (초) |
| `wall_s` | 실험 전체 시간 (초) |
| `trials_recorded` | 기록된 후보 수 |
| `llm_wait_s` | LLM 응답을 기다린 시간의 합 (초). RC만 기록 |

### `read_levels.csv`의 열

| 열 | 뜻 |
|---|---|
| `rfactor` | reduction loop를 DPU에 나누는 변환(rfactor)을 썼으면 1 |
| `read_level` | 입력 복사(`cache_read`)를 둔 loop의 level. 바깥에서부터 센 번호 |
| `new_structure` | 원래 ATiM이 만들 수 없는 위치(level 5, 7)면 1 |
| `trials` | 그 위치의 후보 수 (측정에 실패한 후보 제외) |
| `best_ms` | 그 위치에서 가장 빠른 기록 (ms) |

### `runs/` 아래의 파일

| 파일 | 내용 |
|---|---|
| `summary.json` | 세 지표와 `curve_ms` (후보 순서대로 그때까지의 가장 빠른 기록) |
| `trial_times.txt` | 후보마다 한 줄. 경과 시간(초)과 실행 시간(ms) |
| `workload.txt` | 실험한 연산의 TIR |
| `usage.jsonl` | LLM 호출마다 한 줄. token 수와 응답 시간 (Tensify, RC만) |
| `tensify_log.jsonl` | Tensify 방식이 round마다 고른 영역 (Tensify만) |

## 측정 방법

- 후보 하나의 값은 warm-up 1회 뒤, 합이 100 ms 이상이 될 때까지 연속 실행한 평균이다.
- 후보 하나는 한 번만 측정했다. 가장 빠른 기록 하나는 우연히 빠르게 측정된 값일 수 있어 `top5.csv`를 같이 본다.
- 실행 시간에 행렬 A를 DPU로 옮기는 시간은 포함하지 않는다.
- 후보마다의 schedule이 들어 있는 `database_tuning_record.json`은 크기 때문에 넣지 않았다.
