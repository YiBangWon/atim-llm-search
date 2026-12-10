#!/bin/bash
# Evaluate every pre-tuned ATiM module under the simulator (one process per module).
source /root/miniconda3/etc/profile.d/conda.sh && conda activate atim-venv
export PYTHONPATH=/root/atim/python:$PYTHONPATH ATIM_SIM=1
cd /root/atim/evaluation
mkdir -p /work/logs/validate
ls results/tuned_modules | sed 's/atim_//; s/\.py//' | tr '_' ' ' | \
  xargs -P ${PAR:-16} -L 1 bash -c 'op=$0; m=$1; n=$2; k=$3; tag=${op}_${m}_${n}_${k};
    rm -f /work/logs/validate/$tag.jsonl
    ATIM_SIM_LOG=/work/logs/validate/$tag.jsonl timeout 3600 python atim_eval.py --pretuned --workload $op --m $m --n $n --k $k > /work/logs/validate/$tag.log 2>&1
    echo "$tag exit=$? $(grep -E "^H2D" /work/logs/validate/$tag.log)"'
echo VALIDATE_DONE
