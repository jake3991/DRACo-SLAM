#!/bin/bash
# Headless DRACo-SLAM three-robot demo on the authors' sample bag (replication helper).
#  1. roscore on a private port ($ROS_MASTER_URI, default 11358)
#  2. roslaunch draco_slam slam.launch rviz:=false (upstream launch file; 3 x dead reckoning + CFAR feature extraction +
#     multi-robot SLAM; robots talk only through the simulated /common/* acoustic channel)
#  3. demo_monitor.py records SLAM keyframes, inter-robot loop closures and channel usage
#  4. rosbag play --clock of the bag, then a grace period, then results + PASS/FAIL
set -u
source /catkin_ws/devel/setup.bash

BAG=${BAG:-/data/sample_data_three_robot.bag}
PLAY_RATE=${PLAY_RATE:-1.0}
START_SEC=${START_SEC:-0}
MAX_SEC=${MAX_SEC:-0}
GRACE=${GRACE:-30}
export OUT=${OUT:-/data/out}
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://localhost:11358}
export ROS_HOSTNAME=localhost
PORT=${ROS_MASTER_URI##*:}
mkdir -p "$OUT"

if [ ! -f "$BAG" ]; then
    echo "[demo] $BAG not found; fetching it (3.0 GB) ..."
    /catkin_ws/src/DRACo-SLAM/docker/fetch_sample_data.sh "$(dirname "$BAG")" || { echo "[demo] RESULT: FAIL (no data)"; exit 1; }
fi

cleanup() { kill $(jobs -p) 2>/dev/null; }
trap cleanup EXIT

roscore -p "$PORT" > "$OUT/roscore.log" 2>&1 &
until rosparam list >/dev/null 2>&1; do sleep 0.5; done
rosparam set /use_sim_time true

echo "[demo] launching DRACo-SLAM (3 robots, rviz off)"
roslaunch draco_slam slam.launch rviz:=false ${LAUNCH_ARGS:-} > "$OUT/slam.log" 2>&1 &
LAUNCH_PID=$!
python3 /catkin_ws/src/DRACo-SLAM/docker/demo_monitor.py > "$OUT/monitor.log" 2>&1 &
MON_PID=$!
sleep 8

PLAY_OPTS=(--clock -q -r "$PLAY_RATE" -s "$START_SEC")
[ "$MAX_SEC" != "0" ] && PLAY_OPTS+=(-u "$MAX_SEC")
echo "[demo] rosbag play ${PLAY_OPTS[*]} $BAG"
T0=$(date +%s)
rosbag play "${PLAY_OPTS[@]}" "$BAG"
echo "[demo] bag finished after $(( $(date +%s) - T0 )) s; waiting ${GRACE}s for the SLAM back ends"
sleep "$GRACE"

kill -INT $MON_PID; wait $MON_PID 2>/dev/null
kill -INT $LAUNCH_PID; wait $LAUNCH_PID 2>/dev/null

echo "[demo] ---- monitor summary ----"
sed -n '/^{/,/^}/p' "$OUT/monitor.log"
echo "[demo] errors in node logs:"
grep -E "Traceback|Error|process has died" "$OUT/slam.log" | sort | uniq -c | head -20

python3 - "$OUT/summary.json" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
r = s["robots"]
kf = {k: v["slam_keyframes"] for k, v in r.items()}
lc = s["inter_robot_loop_closures_published"]
merged = {k: v["partners_merged"] for k, v in r.items()}
fac = {k: v["inter_robot_factors"] for k, v in r.items()}
ok = all(v >= 10 for v in kf.values()) and lc > 0 and any(v > 0 for v in fac.values())
print("[demo] SLAM keyframes per robot:", kf)
print("[demo] inter-robot loop closures published:", lc, "pairs:", s["loop_closure_pairs"])
print("[demo] inter-robot factors in each robot's graph:", fac, "partners merged:", merged)
print("[demo] channel usage (msgs/bytes):", {k: (v["msgs"], v["bytes"]) for k, v in s["comms"].items()})
print("[demo] RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
