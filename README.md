# ATiM + Reasoning Compiler: UPMEM 시뮬레이션 실험 (server21)

UPMEM 하드웨어 없이 server21에서 ATiM의 탐색과 Reasoning Compiler의 LLM-guided MCTS를 같은 조건에서 비교하는 환경입니다.

## 저장소 안내

**들어 있는 것**
- `tune_compare.py`, `run_*.sh`, `jobs_*.txt`: 실험 실행 스크립트와 job 목록
- `atim_sim.patch`: ATiM에 넣은 변경 전부. UPMEM 시뮬레이션 측정과 RC 탐색 등록이 들어 있습니다.
- `rc_port/`: ATiM의 TVM에 이식한 Reasoning Compiler 파일(원본 Apache-2.0)
- `tensify/`: Round 3 코드와 offline 학습 결과(`evolve/principles_final.txt`, `offline_xgb.tar`)
- `calibrate.py`, `calibration.json`: 시뮬레이터 시간 모델 보정
- `results_round2.md`, `results_round3.md`, `runs/round*/*/summary.json`: 결과 요약
  - Round 3의 LLM 조건 run 28개는 아직 없습니다. API 잔액이 떨어져 다시 돌려야 하고, 목록은 `jobs_round3_e.txt`입니다.
- `slides/`: 발표용 구현 그림과 그 생성 스크립트

**빠진 것**
- 외부 저장소 원본: 아래 URL과 commit으로 받습니다.
- run 원본 데이터(약 3 GB: tuning database, log)
- API key

| 외부 코드 | 저장소 | commit |
|---|---|---|
| ATiM | https://github.com/yongwonshin/atim (branch `artifact`) | `4d6dc5d` |
| Reasoning Compiler | https://github.com/he-actlab/REASONING_COMPILER | `1390945b7` |

**재현 순서**
1. Docker image `yongwonshin/atim:v0.1`로 container를 만듭니다. 이 저장소를 `/work`에 mount합니다.
   - API key는 저장소 밖의 파일 하나에 `export OPENAI_API_KEY=...` 한 줄로 둡니다.
   - 그 파일이 든 디렉터리를 `/secrets`에 read-only로 mount합니다(`run_tune.sh`가 `/secrets/openai.env`를 읽습니다).
   ```bash
   docker run -dit --name atim_rc --cpuset-cpus 16-63 -v $PWD:/work -v <key 디렉터리>:/secrets:ro yongwonshin/atim:v0.1 bash
   ```
2. Container 안에서 `setup_in_container.sh`의 clone 단계까지 진행합니다. 그다음 build 전에 patch를 적용하고 RC 파일을 복사합니다. 끝으로 build합니다.
   ```bash
   cd /root/atim && git checkout 4d6dc5d && git apply /work/atim_sim.patch
   cp /work/rc_port/*.py python/tvm/meta_schedule/search_strategy/
   ```
3. 실행 방법은 아래 각 Round 절에 있습니다. 실제 UPMEM 서버에서는 먼저 [실제 UPMEM 서버에서 실행](#실제-upmem-서버에서-실행) 절의 설정을 적용합니다.

## 구성

| 항목 | 내용 |
|---|---|
| 컨테이너 | `atim_rc` (image `yongwonshin/atim:v0.1`, Ubuntu 20.04, UPMEM SDK 2021.3), CPU core 16–63에 고정 |
| ATiM | `/root/atim` (artifact branch, commit 4d6dc5d, TVM 0.13) + 시뮬레이션 patch `atim_sim.patch` |
| Reasoning Compiler | 공식 코드(`rc/`)의 `mcts_search.py`, `llm_guidance.py`를 ATiM의 TVM에 이식 (`rc_port/`) |
| LLM | OpenAI `gpt-6-luna`, `reasoning_effort=xhigh` (key는 저장소 밖 파일, container에 `/secrets/openai.env`로 read-only mount) |

## 시뮬레이션 측정 방법 (`ATIM_SIM=1`)

1. ATiM이 만든 host 코드와 DPU kernel을 UPMEM SDK functional simulator에서 실제로 실행합니다(결과값도 실제로 계산).
2. DPU kernel 시간은 각 tasklet이 perfcounter로 센 cycle의 최댓값을 사용합니다(`codegen_upmem.cc`에서 계측 코드 삽입).
3. Host↔DPU 전송은 호출마다 byte 수와 DPU 수를 기록하고, 아래 모델로 시간을 계산합니다.
   - push/broadcast: 고정 지연 + rank당 byte / rank 대역폭 (rank = 64 DPU, rank끼리는 병렬)
4. Host 계산 시간(전송 제외)은 server21에서 잰 실제 시간입니다.
5. 모델 상수는 ATiM 저자의 실제 UPMEM 측정값(artifact `result_poly.csv`, `result_gptj.csv`, 54개 workload)으로 맞췄습니다: `calibrate.py` → `calibration.json`.

### 검증 결과 (54개 workload, ATiM 저자의 tuned schedule)

| 항목 | 실측과 순위 상관 (Spearman) | 평균 오차 |
|---|---|---|
| Kernel | 0.94 | 25% |
| 전체 시간 | 0.96 | 36% |

- Kernel: 시뮬레이터 cycle에서 나온 유효 클럭 361 MHz (실제 UPMEM 350 MHz), launch 고정 비용 약 0.32 ms
- 전송 고정 비용: H2D 약 0.25 ms/호출, D2H 약 0.50 ms/호출

이 숫자는 실제 하드웨어 측정이 아니라 추정입니다. 최종 결과는 Server22/23에서 다시 재야 합니다.

## Reasoning Compiler 이식 시 바꾼 점

- LLM client를 지연 생성하고, `reasoning_effort`(기본 `xhigh`)와 token 사용량 기록(`ATIM_LLM_USAGE_LOG`)을 추가.
- 초기 후보 생성: 원 코드는 design space의 결정값까지 그대로 재생해서 항상 같은 schedule이 나옴. TVM 원래 방식처럼 결정값을 비우고 무작위로 다시 뽑도록 수정. ATiM verifier가 후보를 많이 거르므로 시도 상한을 20 → 2000으로 늘림.
- 선택 사항 `ATIM_LLM_PIM_CONTEXT=1`: system prompt에 UPMEM 하드웨어 설명을 추가.

## 실행

```bash
# 컨테이너 안에서 (server21 규칙: core 16–63만 사용)
/work/run_tune.sh /work/runs/<이름> --strategy {evo|mcts|llm} --workload mtv --m 4096 --k 4096 --trials 256 --seed 0
ROUND=round2 LLM_BUDGET=100 /work/run_jobs.sh /work/jobs_round2.txt 8   # 여러 개 병렬
python3 aggregate.py round2   # server21 host에서 결과 표
```

## 실제 UPMEM 서버에서 실행

이 저장소의 스크립트는 server21 시뮬레이터용 값으로 고정돼 있습니다. 실제 UPMEM에서 재려면 아래를 먼저 바꿉니다. server21에는 UPMEM이 없어서 이 절차는 코드로만 확인했고, 실제 서버에서 돌려 보지는 않았습니다.

**1. Container:** DPU 장치가 보이도록 `--privileged`로 만들고(ATiM README와 같음), server21용 `--cpuset-cpus 16-63`은 뺍니다.

```bash
docker run -dit --privileged --name atim_rc -v $PWD:/work -v <key 디렉터리>:/secrets:ro yongwonshin/atim:v0.1 bash
```

**2. 시뮬레이션 모드와 host thread 제한 끄기** (저장소 root에서)

```bash
sed -i -e 's/ ATIM_SIM=1$//' -e 's/^export TVM_NUM_THREADS=2 OMP_NUM_THREADS=2 /export /' run_tune.sh
```

- `ATIM_SIM=1`이 남아 있으면 실제 서버에서도 DPU를 `backend=simulator`로 할당하고, 시간도 모델 값으로 기록합니다. 끄면 patch의 시뮬레이션 코드는 모두 건너뛰고 ATiM 원래 측정 코드가 돕니다. 다시 build할 필요는 없습니다.
- `TVM_NUM_THREADS=2`, `OMP_NUM_THREADS=2`는 server21의 CPU 사용 제한 때문에 넣은 값입니다. rfactor 프로그램은 DPU별 부분 결과를 host가 여러 thread로 더하므로, 이 제한이 남아 있으면 After 시간이 길어질 수 있습니다.

**3. 시뮬레이터 결과 치우기**

```bash
mv runs/round3 runs/round3_sim
```

- `run_jobs3.sh`는 `summary.json`이 이미 있는 run을 건너뜁니다. 저장소에는 시뮬레이터 run 36개의 `summary.json`이 들어 있습니다(evo64, evo16, evo64x, tuni 전부와 rcpim 4개). 치우지 않으면 ATiM 기준값(evo64)은 새로 재지 않고, 실제 하드웨어에서 잰 LLM 결과와 시뮬레이터 ATiM 결과가 한 표에 섞입니다.

**4. 한 번에 job 1개씩 실행** (container 안에서)

```bash
/work/run_jobs3.sh /work/jobs_round3_a.txt 1
```

- 두 번째 인자가 동시 실행 수입니다. 여러 job이 같이 돌면 DPU와 host 메모리 대역폭을 나눠 써서 측정값이 흔들리고, DPU가 모자라면 할당에 실패합니다.
- `jobs_round3_a.txt`는 evo64, evo16, rcpim, tuni, tllm을 workload 4개, seed 0과 42로 512 trial씩 돌립니다(40개).

**5. 결과 표** (저장소 root에서)

```bash
python3 tensify/aggregate3.py runs/round3 results_round3_hw.md
```

- 표 머리말의 "Simulator + calibrated time model on server21"은 스크립트에 고정된 문구이므로 무시합니다.

**비교할 때 주의**
- ATiM 기준값은 같은 서버에서 같은 스크립트의 `evo64`로 잰 값을 씁니다. ATiM 원본 `atim_autotune.py`는 기본값이 1000 trial이고 host thread 제한도 없어서, 512 trial 결과와 바로 비교하면 조건이 다릅니다.
- `tensify/offline_xgb.tar`(evo64x, tfull)와 `tensify/evolve/principles_final.txt`(tevo, tfull)는 시뮬레이터 측정으로 만든 것입니다. 실제 하드웨어에서 LLM prior의 효과만 보려면 `tllm`과 `tuni`를 비교합니다.

## 주의

- simulator는 DPU 1개마다 thread를 하나 만듭니다(2048 DPU면 약 2100 thread). 컨테이너를 cpuset으로 묶지 않으면 server21 전체가 느려집니다.
- TVM builder는 기본으로 CPU 수만큼 worker를 띄우므로 `--build-workers`로 제한합니다.

## Round 3: QiMeng-Tensify 방식 2단 탐색 (`tensify/`)

QiMeng-Tensify (ISCA 2026)의 아이디어를 UPMEM에 맞춰 ATiM에 붙인 것입니다. 코드는 `tensify/tensify_search.py`(탐색), `tensify/tensify_prior.py`(LLM prior)에 있습니다.

- **상단 (Tensify):** MCTS tree가 UPMEM 구조를 순서대로 고릅니다.
  1. reduction을 DPU에 나눌지(rfactor)
  2. DPU 수 구간: ≤256 / 257–512 / 513–1024 / >1024
  3. WRAM 위치: ATiM sketch 하나
  - 선택식은 `argmax[Gumbel + log prior + σ·Q]`이고 σ=5입니다. prior는 uniform과 25% 섞습니다. LLM이 틀린 확신을 줘도 회복할 수 있게 하려는 것입니다.
  - LLM(gpt-6-luna, xhigh)은 MCTS iteration당 최대 1회 부릅니다. 새 node를 펼칠 때, 또는 best가 10% 이상 좋아진 뒤 prior를 갱신할 때입니다.
  - prompt에는 workload TensorIR, UPMEM 사실(문서와 보정된 비용 상수), 지금까지의 탐색 기록이 들어갑니다. 탐색 기록에는 구조별 best 시간, DPU/tasklet/WRAM, H2D/kernel/After 분해가 있습니다.
- **하단 (ATiM):** 고른 leaf 안에서 ATiM의 EvolutionarySearch와 XGBoost가 iteration당 16개를 고릅니다. 이 범위는 sketch 1개와 DPU 구간 1개입니다.
  - population은 128입니다. ATiM이 64개를 고를 때 512를 쓰는 것과 같은 비율입니다.
  - 무작위 탐색 비율 ε는 ATiM의 일정을 그대로 씁니다(0.5에서 0.05로).
- **Targeted sampler:** ATiM의 무작위 표본은 MTV/MMTV/GEMV에서 93–100%가 256 DPU 이하입니다. 그래서 tile 결정의 가장 바깥 factor를 log-uniform으로 뽑아(확률 0.5) 원하는 DPU 구간의 프로그램을 만듭니다. leaf를 처음 방문할 때는 이렇게 만든 64개 중 cost model 상위 16개를 측정합니다.
- **Offline 학습 (Tensify Algorithm 3):** `tensify/evolve_prompt.py`가 학습용 연산(GEMV 1024, TTV 128×256×512, RED 8M)에서 3 round를 돌립니다. 그 결과로 "When …, prefer … because …" 원칙을 `tensify/evolve/principles_final.txt`에 만듭니다. `tensify/train_offline_xgb.py`는 같은 run의 기록으로 XGB를 학습합니다(ATiM의 `reuse_cost_model`과 같은 방식).
- **Test workload:** ATiM의 GPT-J 6B 평가 shape에서 골랐고, 학습용 연산과 겹치지 않습니다.
  - MTV 4096×4096
  - MTV 4096×16384
  - MMTV 256×512×256
  - MMTV 64×128×256
- **선행 확인 결과:**
  - ATiM의 경계 검사 최적화 level(0–6)은 최적 kernel 시간을 측정 잡음 이상으로 바꾸지 않았습니다(`tensify/probe_optlevel.py`). 그래서 action에서 뺐습니다.
  - ATiM은 처음 64 trial의 약 60%를 3.5–50배 느린 rfactor branch에 썼습니다(`tensify/analyze_round2.py`).

```bash
# 컨테이너 안에서
/work/run_tune.sh /work/runs/<이름> --strategy tensify --prior {llm|uniform} [--principles <txt>] [--cost-model-init <tar>] --workload mtv --m 4096 --k 4096 --trials 512 --seed 0
/work/run_jobs3.sh /work/jobs_round3_a.txt 5     # variant: evo64 evo16 evo64x rcpim tuni tllm tevo tfull
python3 tensify/aggregate3.py                   # host에서 results_round3.md 생성
```

**Round 3 실행 기록 (12/10)**
- **Leaf database 상한 25개:** ATiM의 `PickBestFromDatabase`는 탐색 초반(trial 40% 미만)에 기록이 rfactor 쪽이거나 non-rfactor 쪽 한쪽뿐이면 기록을 개수 제한 없이 모두 돌려줍니다. Leaf는 항상 한쪽 branch만 가지므로 기록이 128개를 넘으면 population 범위를 넘어 heap이 깨졌습니다. 그래서 `CappedTopKDatabase`가 population×0.2(25)개만 돌려주게 했습니다. 수정 전 run은 `runs/round3_discarded_dbbug/`에 있습니다.
- **API 잔액 소진:** 12/10 06:57 KST에 OpenAI API 잔액이 떨어져 LLM 호출이 429로 실패했습니다. 해당 run은 `runs/round3_discarded_nocredit/`에 있고, 잔액을 채운 뒤 `jobs_round3_e.txt`(28개)로 다시 돌립니다. 이제 우리 방식 코드는 잔액 부족 오류가 나면 run을 바로 멈춥니다.
- **H2D/kernel/After 분해 수정 (12/12):** `tensify_probe.py`가 프로그램을 잰 뒤 DPU를 반납하지 않아서, 한 번에 여러 개를 재면 두 번째부터 첫 프로그램의 DPU와 kernel로 측정됐습니다. 이 값은 LLM prompt에만 들어가므로 LLM prior를 쓰는 variant(tllm, tevo, tfull)만 영향을 받았고, best 실행 시간 기록은 맞습니다. 이 수정 전에 돌린 세 variant의 결과는 다시 돌려야 합니다. 시뮬레이터나 실제 DPU로는 아직 확인하지 않았습니다.
  - `principles_final.txt`를 만든 offline 학습 기록에서는 여러 개를 한 번에 잰 8개 값 중 1개(TTV)만 10% 넘게 틀렸습니다.
- **RC의 조기 종료:** RC 공식 코드는 측정할 새 후보가 한 번이라도 없으면 탐색을 끝냅니다(`rc/python/tvm/meta_schedule/search_strategy/mcts_search.py`, 공식 코드 그대로). 이 경우 집계에서 마지막 best를 이후 trial 수에도 그대로 씁니다.
