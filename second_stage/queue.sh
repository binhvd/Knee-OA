#!/bin/bash
# queue.sh WORKERS < jobs ; one job per line: NAME MODEL extra arguments of train.py
export PY=${PYTHON:-python}; cd "$(dirname "$0")"; mkdir -p oof ckpt logs
xargs -P "$1" -d '\n' -I{} bash -c 'set -- {}; n=$1; m=$2; shift 2; $PY train.py --name $n --model $m "$@" >> logs/$n.log 2>&1; echo "$n exit $?"'
