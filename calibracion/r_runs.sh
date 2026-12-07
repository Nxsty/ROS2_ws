#!/bin/bash
D="$(cd "$(dirname "$0")" && pwd)"
S="$D/datos"
mkdir -p "$S"
cd /home/mfederi/ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
for F in nominal aceite; do
  for i in $(seq 1 30); do
    [ -z "$(pgrep -f 'gz sim')" ] && break
    sleep 1
  done
  sleep 10
  echo "START $F $(date +%H:%M:%S)"
  bash run_experiment.sh spline rapida all $F -d 300 -n "rid_$F" > "$S/rid_$F.log" 2>&1 &
  EP=$!
  python3 $D/r_recorder.py $S/r_$F.npz > $S/rrec_$F.log 2>&1 &
  RP=$!
  wait $EP
  kill -INT $RP; wait $RP
  cat $S/rrec_$F.log
  echo "DONE $F $(date +%H:%M:%S)"
done
echo "ALL DONE"
