#!/bin/bash
D="$(cd "$(dirname "$0")" && pwd)"
S="$D/datos"
mkdir -p "$S"
cd /home/mfederi/ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
for F in nominal aceite; do
  echo "START $F $(date +%H:%M:%S)"
  bash run_experiment.sh spline rapida all $F -d 300 -n "qid_$F" > "$S/qid_$F.log" 2>&1 &
  EP=$!
  python3 $D/q_recorder.py $S/q_$F.npz > $S/qrec_$F.log 2>&1 &
  RP=$!
  wait $EP
  kill -INT $RP; wait $RP
  cat $S/qrec_$F.log
  sleep 5
done
echo "ALL DONE"
