#!/usr/bin/env python3
"""Export unlabeled Livox frames for 3D-DINO adaptation (deployment parity).

Applies the exact deployment preprocessing (ground calibration -> 0.2 s scan
accumulation -> ground removal) and dumps each output frame as float32 (N, 4)
.npy in the leveled lidar frame, plus a train.txt split.

EVAL-SET HYGIENE: the far evaluation bags (60m_zz_best / 60m_random_best) are
refused unless --allow-eval-bags is passed. Use the size bags / future
collection bags for training.

Run inside the container:
    python3 /project/eval/export_dino_frames.py \
        --bags 5m_size,10m_size,20m_size,60m_size \
        --out /project/dino_ws/OpenPCDet/data/livox_dino --every 3
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_tracker_on_bag import cloud_to_points, iter_livox, GroundPreprocessor

EVAL_BAGS = {'60m_zz_best', '60m_random_best'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bags', required=True, help='comma-separated bag names')
    ap.add_argument('--bag-root', default='/project/Datasets_Extra/sensor',
                    help='directory containing the bag folders')
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=3, help='keep every Nth preprocessed frame')
    ap.add_argument('--min-points', type=int, default=500)
    ap.add_argument('--allow-eval-bags', action='store_true')
    args = ap.parse_args()

    bags = [b for b in args.bags.split(',') if b]
    blocked = [b for b in bags if b in EVAL_BAGS]
    if blocked and not args.allow_eval_bags:
        sys.exit(f'[export] refused: {blocked} are evaluation-only bags '
                 '(pass --allow-eval-bags only if you really mean it)')

    pts_dir = os.path.join(args.out, 'points')
    os.makedirs(pts_dir, exist_ok=True)
    ids = []
    for bag in bags:
        bagdir = os.path.join(args.bag_root, bag)
        prep = GroundPreprocessor(remove_ground=True)   # deployment parity
        k = n = 0
        for t, cloud in iter_livox(bagdir):
            pts = cloud_to_points(cloud, 4)
            out = prep.process(t, pts)
            if out is None:
                continue
            k += 1
            if (k - 1) % args.every:
                continue
            p = np.asarray(out, dtype=np.float32)
            if len(p) < args.min_points:
                continue
            fid = f'{bag}_{k:05d}'
            np.save(os.path.join(pts_dir, f'{fid}.npy'), p)
            ids.append(fid)
            n += 1
        print(f'[export] {bag}: {n} frames (pitch={np.degrees(prep.pitch):.2f} deg)')

    with open(os.path.join(args.out, 'train.txt'), 'w') as fh:
        fh.write('\n'.join(ids) + '\n')
    print(f'[export] total {len(ids)} frames -> {args.out}')


if __name__ == '__main__':
    main()
