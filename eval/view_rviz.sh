#!/usr/bin/env bash
# In-container: launch RViz2 + the bag viewer node together.
# Usage (inside container):  bash /project/eval/view_rviz.sh [bag_dir] [param_file] [rate]
set -o pipefail

source /opt/ros/foxy/setup.bash
export PYTHONPATH=/project/eval_ws/OpenPCDet:/project/eval_ws/src/pcdet_ros2:/project/eval_ws/src/ros2_numpy:${PYTHONPATH:-}

BAG="${1:-/project/Datasets_Extra/sensor/60m_zz_best}"
PARAMS="${2:-/project/eval_ws/config/pcdet_second.param.yaml}"
RATE="${3:-1.0}"
TRACKER="${4:-iou}"
PREP="${5:-}"            # pass "prep" to enable the deployed preprocessing
EXTRA=""
[ "$PREP" = "prep" ] && EXTRA="--preprocess"

# RViz first (it tolerates topics that appear later)
rviz2 -d /project/eval/tracking.rviz &
RVIZ_PID=$!
sleep 3

python3 /project/eval/view_bag_rviz.py \
  --bag "$BAG" --params "$PARAMS" --pkg /project/eval_ws --rate "$RATE" --tracker "$TRACKER" $EXTRA --loop

kill $RVIZ_PID 2>/dev/null
