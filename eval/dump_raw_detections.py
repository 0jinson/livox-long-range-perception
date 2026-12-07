#!/usr/bin/env python3
"""Dump RAW detector output (before tracking) as a CSV, in the GT camera-BEV frame.

Lets the dashboard overlay what the detector sees each frame, separate from the
tracker output -- to show "detector finds them, tracker drops them".

    python3 eval/dump_raw_detections.py --bag <dir> --params <yaml> --pkg eval_ws \
        --out eval/out_far/raw_second__60m_zz_best.csv --roi-min 35 --roi-max 72
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_tracker_on_bag import (load_ros_params, build_network_from_params,
                                cloud_to_points, run_inference, iter_livox,
                                lidar_to_gt_bev)

PED = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--params', required=True)
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--roi-min', type=float, default=0.0)
    ap.add_argument('--roi-max', type=float, default=1e9)
    args = ap.parse_args()

    params = load_ros_params(args.params)
    nf = int(params.get('num_features', 4))
    net, ds, dev, _ = build_network_from_params(params, args.pkg)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n = 0
    with open(args.out, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['t_bag', 'X', 'Z', 'score'])
        for t, cloud in iter_livox(args.bag):
            pts = cloud_to_points(cloud, nf)
            sc, bx, ty = run_inference(net, ds, dev, pts)
            for i in range(len(sc)):
                if int(round(float(ty[i]))) != PED:
                    continue
                X, Z = lidar_to_gt_bev([bx[i][0], bx[i][1], bx[i][2]])
                rad = float(np.hypot(X, Z))
                if rad < args.roi_min or rad > args.roi_max:
                    continue
                w.writerow([f'{t:.6f}', f'{float(X):.2f}', f'{float(Z):.2f}', f'{float(sc[i]):.3f}'])
                n += 1
    print(f'[raw] {args.bag} -> {args.out}  ({n} detections)')


if __name__ == '__main__':
    main()
