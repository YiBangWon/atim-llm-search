#!/bin/bash
# usage: run_atim.sh <log> <python args...>
source /root/miniconda3/etc/profile.d/conda.sh && conda activate atim-venv
export PYTHONPATH=/root/atim/python:$PYTHONPATH
cd /root/atim/evaluation
LOG=$1; shift
python "$@" > /work/logs/$LOG 2>&1
echo "EXIT $?" >> /work/logs/$LOG
