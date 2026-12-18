#!/bin/bash
set -eu
source ~/.venvs/minidistilllab/bin/activate
export HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$HOME/.cache/mdl/hub"
export PYTHONUNBUFFERED=1
run() { echo "$(date -Is) $*"; python -m rewrite.experiment "$@"; }
case "$1" in
main)
 run predict e1 dev
 for m in e2 e3; do run pilot "$m"; done
 for m in e2 e3; do run train "$m"; run predict "$m" dev; done ;;
extra)
 for m in e1_gen e4; do run train "$m"; run predict "$m" dev; done ;;
bench)
 for m in e1 e2 e3 e1+e2; do python -m rewrite.evaluate bench "$m"; done ;;
judge)
 HF_HUB_CACHE=/mnt/d/cache/huggingface/hub python -m rewrite.calibrate "$2" ;;
test)
 python check.py
 python -m unittest discover -s tests
 run freeze all
 for m in e1 e2 e3; do run predict "$m" test; done
 bash rewrite/stages.sh judge test ;;
esac
