#!/bin/bash
# Run the D3 jobs: one at a time with 4 threads while N4's queue runs, two
# at a time with 8 threads after it.
cd /tmp/circe-D3
jobs=("c 1" "c 2" "cs2all 0" "cs2all 1" "cs2all 2")
i=0
while [ $i -lt ${#jobs[@]} ]; do
  # one runone.sh per job (training, then re-evaluation)
  mains=$(( $(grep -c " start " queue.log) - $(grep -c " reeval .* done" queue.log) ))
  if pgrep -f "bin/python /tmp/circe-N4/n4_driver.py" > /dev/null; then limit=1; th=4; else limit=2; th=8; fi
  if [ "$mains" -lt "$limit" ]; then
    set -- ${jobs[$i]}
    setsid nohup ./runone.sh $1 $2 $th > /dev/null 2>&1 &
    echo "$(date +%T) scheduler launched $1 s$2 threads $th (limit $limit)" >> queue.log
    i=$((i+1))
    sleep 30
  fi
  sleep 60
done
echo "$(date +%T) scheduler: all launched" >> queue.log
