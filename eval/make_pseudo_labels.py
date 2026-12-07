#!/usr/bin/env python3
"""Build clean pseudo-labels for detector fine-tuning from collected bags.

Inputs
  - eval/out_collect/<bag>.csv      tracks from the optimized pipeline
  - frame time index per bag        (k, t) of preprocessed frames (built by
                                    eval/export_frame_times.py inside container)
  - dino_ws/.../data/livox_dino/points/<bag>_<k>.npy   exported frames

Pseudo-label policy (contamination-free, conservative):
  - MOVING persistent tracks only: lifespan >= 2 s AND median speed >= 0.3 m/s
    AND median score >= 0.3  -> true walking pedestrians (static structures
    like pillars can never pass the moving filter)
  - box = (x,y,z from track row in leveled lidar frame, 0.8 x 0.6 x 1.73, yaw)
  - frames with >= 1 box go to pseudo_train.txt; points are symlink-copied
    from the dino export (same deployment preprocessing)

Run on host:
    python3 make_pseudo_labels.py --bags ground_spot1_01,... \
        --dino-root ../dino_ws/OpenPCDet/data/livox_dino \
        --out-root  ../dino_ws/OpenPCDet/data/livox_pseudo
"""
import argparse
import os
import shutil

import numpy as np

PED_DIMS = (0.8, 0.6, 1.73)   # dx, dy, dz (= second_KN Pedestrian anchor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bags', required=True)
    ap.add_argument('--tracks-dir', default='out_collect')
    ap.add_argument('--time-index', default='out_collect/frame_times.csv')
    ap.add_argument('--dino-root', default='../dino_ws/OpenPCDet/data/livox_dino')
    ap.add_argument('--out-root', default='../dino_ws/OpenPCDet/data/livox_pseudo')
    ap.add_argument('--min-dur', type=float, default=2.0)
    ap.add_argument('--min-speed', type=float, default=0.3)
    ap.add_argument('--min-score', type=float, default=0.3)
    args = ap.parse_args()

    times = {}
    for ln in open(args.time_index):
        bag, k, t = ln.strip().split(',')
        times.setdefault(bag, []).append((int(k), float(t)))

    os.makedirs(f'{args.out_root}/points', exist_ok=True)
    os.makedirs(f'{args.out_root}/boxes', exist_ok=True)
    kept_fids, n_boxes_total, n_tracks_kept = [], 0, 0

    for bag in args.bags.split(','):
        rows = np.genfromtxt(f'{args.tracks_dir}/{bag}.csv', delimiter=',', names=True)
        rows = np.atleast_1d(rows)
        rows = rows[(rows['cls'] == 2) & (rows['pub'] >= 0.5)]
        good = {}
        for tid in np.unique(rows['track_id']):
            tr = rows[rows['track_id'] == tid]
            dur = float(tr['t_bag'].max() - tr['t_bag'].min())
            spd = float(np.median(np.hypot(tr['vX'], tr['vZ'])))
            sc = float(np.median(tr['score']))
            if dur >= args.min_dur and spd >= args.min_speed and sc >= args.min_score:
                good[int(tid)] = tr
        n_tracks_kept += len(good)
        if not good:
            print(f'[pseudo] {bag}: moving tracks 0 — skipped')
            continue
        allrows = np.concatenate(list(good.values()))
        nb = 0
        for k, t in times.get(bag, []):
            fid = f'{bag}_{k:05d}'
            src = f'{args.dino_root}/points/{fid}.npy'
            if not os.path.exists(src):
                continue
            sel = allrows[np.abs(allrows['t_bag'] - t) < 0.051]
            if len(sel) == 0:
                continue
            boxes = np.stack([
                sel['x_lidar'], sel['y_lidar'], sel['z_lidar'],
                np.full(len(sel), PED_DIMS[0]), np.full(len(sel), PED_DIMS[1]),
                np.full(len(sel), PED_DIMS[2]), sel['yaw']], axis=1).astype(np.float32)
            np.save(f'{args.out_root}/boxes/{fid}.npy', boxes)
            dst = f'{args.out_root}/points/{fid}.npy'
            if not os.path.exists(dst):
                shutil.copy(src, dst)
            kept_fids.append(fid)
            nb += len(boxes)
        n_boxes_total += nb
        print(f'[pseudo] {bag}: moving tracks {len(good)}, labeled frames '
              f'{sum(1 for f in kept_fids if f.startswith(bag))}, boxes {nb}')

    with open(f'{args.out_root}/pseudo_train.txt', 'w') as fh:
        fh.write('\n'.join(kept_fids) + '\n')
    print(f'[pseudo] total: {len(kept_fids)} frames, {n_boxes_total} boxes, '
          f'{n_tracks_kept} tracks -> {args.out_root}')


if __name__ == '__main__':
    main()
