#!/usr/bin/env bash
# Far-range dataset (2026-10-14 Datasets_Extra): tracking + GT eval, 2 bags x 2 models.
# Run INSIDE the anticaffe/ugv_project:1.0.0 container with sensor_project at /project.
set -o pipefail

source /opt/ros/foxy/setup.bash
export PYTHONPATH=/project/eval_ws/OpenPCDet:/project/eval_ws/src/pcdet_ros2:/project/eval_ws/src/ros2_numpy:${PYTHONPATH:-}

PKG=/project/eval_ws
DS=/project/Datasets_Extra
OUT=/project/eval/out_far
mkdir -p "$OUT"

BAGS=(60m_zz_best 60m_random_best)
declare -A PARAMS=(
  [second]=/project/eval_ws/config/pcdet_second.param.yaml
  [center]=/project/eval_ws/config/pcdet_center.param.yaml
)

for model in second center; do
  for bag in "${BAGS[@]}"; do
    tag=${model}__${bag}
    echo "========== TRACKING $tag =========="
    python3 /project/eval/run_tracker_on_bag.py \
      --bag "$DS/sensor/$bag" --params "${PARAMS[$model]}" \
      --pkg "$PKG" --out "$OUT/${tag}.csv"
    echo "========== EVAL $tag =========="
    python3 /project/eval/evaluate_vs_gt.py \
      --tracks "$OUT/${tag}.csv" --gt-dir "$DS/gt/$bag" \
      --label "$model" --gate 1.0 --out-dir "$OUT/${tag}"
  done
done
echo "ALL DONE"
