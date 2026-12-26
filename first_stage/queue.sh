#!/bin/bash
# queue.sh PYTHON WORKERS member member ... ; runs members in parallel
PY=$1; W=$2; shift 2; cd "$(dirname "$0")"; mkdir -p logs
printf '%s\n' "$@" | xargs -P $W -I{} sh -c 'f=$(echo {}|cut -d_ -f1); i=$(echo {}|cut -d_ -f2); TF_CPP_MIN_LOG_LEVEL=2 '$PY' run_member.py $f $i > logs/{}.log 2>&1; echo "{} exit $?"'
