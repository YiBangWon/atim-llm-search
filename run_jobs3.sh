#!/bin/bash
# Round 3: Tensify-style search vs ATiM. Each job line: variant op m n k seed trials
# variants: evo64 evo16 evo64x rcpim tuni tllm tevo tfull  (see README / results_round3.md)
JOBS=$1; PAR=${2:-8}
cat $JOBS | xargs -P $PAR -L 1 bash -c '
  v=$0; op=$1; m=$2; n=$3; k=$4; seed=$5; trials=$6
  out=/work/runs/round3/${v}_${op}_${m}_${n}_${k}_s${seed}
  [ -f $out/summary.json ] && { echo "skip $out"; exit 0; }
  rm -rf $out; mkdir -p $out
  XGB=/work/tensify/offline_xgb.tar; PR=/work/tensify/evolve/principles_final.txt
  pim=0
  case $v in
    evo64)  args="--strategy evo --per-iter 64";;
    evo16)  args="--strategy evo --per-iter 16";;
    evo64x) args="--strategy evo --per-iter 64 --cost-model-init $XGB";;
    rcpim)  args="--strategy llm --per-iter 64 --llm-budget 100000"; pim=1;;
    tuni)   args="--strategy tensify --prior uniform";;
    tllm)   args="--strategy tensify --prior llm";;
    tevo)   args="--strategy tensify --prior llm --principles $PR";;
    tfull)  args="--strategy tensify --prior llm --principles $PR --cost-model-init $XGB";;
    *) echo "bad variant $v"; exit 1;;
  esac
  ATIM_LLM_PIM_CONTEXT=$pim ATIM_LLM_USAGE_LOG=$out/usage.jsonl /work/run_tune.sh $out $args --workload $op --m $m --n $n --k $k --seed $seed --trials $trials --num-cores 2 --build-workers 4
  echo "$(date +%m-%d_%H:%M) done $out $(tail -1 $out/run.log) $(grep -o "\"best_ms\": [0-9.e-]*" $out/summary.json 2>/dev/null)"'
echo ALL_JOBS_DONE
