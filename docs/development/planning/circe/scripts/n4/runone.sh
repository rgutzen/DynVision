#!/bin/bash
# usage: runone.sh <design> <seed>
d=$1; s=$2
case $d in
  base) opts="";;
  s2) opts="--supralin 2";;
  path) opts="--nlmode path";;
  relay) opts="--nlmode relay";;
  add) opts="--fbint add";;
  slide) opts="--nlmode path --fbint add";;
esac
cd ~/01_PROJECTS/DynVision-circe
out=/tmp/circe-N4/runs/$d-s$s.csv
mkdir -p /tmp/circe-N4/runs
[ -s /tmp/circe-N4/runs/$d-s$s.json ] && exit 0
echo "$(date +%T) start $d s$s" >> /tmp/circe-N4/queue.log
~/.miniforge3/envs/dynvision/bin/python /tmp/circe-N4/n4_driver.py --steps ${STEPS:-700} --seed $s --threads ${THREADS:-4} --workers 2 --eval-samples 500 $opts --out $out > /tmp/circe-N4/runs/$d-s$s.log 2>&1
echo "$(date +%T) end $d s$s exit $?" >> /tmp/circe-N4/queue.log
