#!/usr/bin/env bash
# Run tracking (Script A) + evaluation (Script B) for every bag x model.
# Intended to run INSIDE the anticaffe/ugv_project:1.0.0 container with
# sensor_project mounted at /project.
set -o pipefail

source /opt/ros/foxy/setup.bash
export PYTHONPATH=/project/eval_ws/OpenPCDet:/project/eval_ws/src/pcdet_ros2:/project/eval_ws/src/ros2_numpy:${PYTHONPATH:-}

PKG=/project/eval_ws
BAGS_DIR=/project/Datasets_Manual/exp_261012
GT_DIR=/project/Datasets_Manual/GT_CSV
OUT=/project/eval/out
mkdir -p "$OUT"

BAGS=(
  rosbag2_2026_10_12-18_15_28
  rosbag2_2026_10_12-18_17_10
  rosbag2_2026_10_12-18_19_55
  rosbag2_2026_10_12-18_22_35
)
declare -A PARAMS=(
  [second]=/project/eval_ws/config/pcdet_second.param.yaml
  [center]=/project/eval_ws/config/pcdet_center.param.yaml
)

for model in second center; do
  for bag in "${BAGS[@]}"; do
    short=${bag#rosbag2_2026_10_12-}
    tag=${model}__${short}
    echo "=========================================================="
    echo ">>> TRACKING  $tag"
    echo "=========================================================="
    python3 /project/eval/run_tracker_on_bag.py \
      --bag "$BAGS_DIR/$bag" \
      --params "${PARAMS[$model]}" \
      --pkg "$PKG" \
      --out "$OUT/${tag}.csv"

    echo ">>> EVAL      $tag"
    python3 /project/eval/evaluate_vs_gt.py \
      --tracks "$OUT/${tag}.csv" \
      --gt-dir "$GT_DIR/$bag" \
      --label "$model" \
      --out-dir "$OUT/${tag}"
  done
done
echo "ALL DONE"
