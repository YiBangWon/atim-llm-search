#!/bin/bash
# usage: run_tune.sh <out_dir> <tune_compare args...>
source /root/miniconda3/etc/profile.d/conda.sh && conda activate atim-venv
source /secrets/openai.env
export PYTHONPATH=/root/atim/python:$PYTHONPATH ATIM_SIM=1
export TVM_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ATIM_SIM_PARAMS="361.497,323.534,244.912,0.265346,1e+06,502.8,0.352525,1e+06,0,0.020151,0,1e+06,64"
OUT=$1; shift
mkdir -p $OUT
cd $OUT && python /work/tune_compare.py --out $OUT "$@" > $OUT/run.log 2>&1
echo "EXIT $?" >> $OUT/run.log
