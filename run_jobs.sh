#!/bin/bash
# each line: strategy op m n k seed trials tag ; runs under /work/runs/round1
JOBS=$1; PAR=${2:-12}
cat $JOBS | xargs -P $PAR -L 1 bash -c '
  st=$0; op=$1; m=$2; n=$3; k=$4; seed=$5; trials=$6
  strat=$st; pim=0; [ "$st" = "llmpim" ] && strat=llm && pim=1
  out=/work/runs/${ROUND:-round2}/${st}_${op}_${m}_${n}_${k}_s${seed}
  [ -f $out/summary.json ] && { echo "skip $out"; exit 0; }
  rm -rf $out; mkdir -p $out
  ATIM_LLM_PIM_CONTEXT=$pim ATIM_LLM_USAGE_LOG=$out/usage.jsonl /work/run_tune.sh $out --strategy $strat --workload $op --m $m --n $n --k $k --seed $seed --trials $trials --per-iter 64 --num-cores 2 --build-workers 4 --llm-budget ${LLM_BUDGET:-100}
  echo "$(date +%H:%M) done $out $(tail -1 $out/run.log) $(grep -o "\"best_ms\": [0-9.e-]*" $out/summary.json 2>/dev/null)"'
echo ALL_JOBS_DONE
