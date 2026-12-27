#!/bin/bash
# usage: runone.sh <design> <seed> [threads]
d=$1; s=$2; th=${3:-8}
case $d in
  c) opts="--eimode c";;
  cs2all) opts="--eimode c --supralin 2 --taumode all";;
esac
cd ~/01_PROJECTS/DynVision-circe
out=/tmp/circe-D3/runs/$d-s$s.csv
[ -s /tmp/circe-D3/runs/$d-s$s.json ] && exit 0
echo "$(date +%T) start $d s$s threads $th" >> /tmp/circe-D3/queue.log
~/.miniforge3/envs/dynvision/bin/python /tmp/circe-D3/d3_driver.py --steps 700 --seed $s --threads $th --workers 2 --eval-samples 500 $opts --out $out > /tmp/circe-D3/runs/$d-s$s.log 2>&1
echo "$(date +%T) end $d s$s exit $?" >> /tmp/circe-D3/queue.log
~/.miniforge3/envs/dynvision/bin/python /tmp/circe-D3/reeval.py /tmp/circe-D3/runs/$d-s$s 2>&1 | grep -v "stability threshold" >> /tmp/circe-D3/reeval.log
echo "$(date +%T) reeval $d s$s done" >> /tmp/circe-D3/queue.log
