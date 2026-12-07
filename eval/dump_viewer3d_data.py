#!/usr/bin/env python3
"""Dump compact 3D-viewer data (points + track boxes + GT) for one far bag.

Everything in the LEVELED lidar frame (ground flat at z=-1.73) the detector
sees. Points are 5 Hz keyframes, range-cropped, voxel-downsampled, int16 cm,
gzip+base64 — small enough to inline into a self-contained WebGL HTML.

Run inside the container:
    python3 eval/dump_viewer3d_data.py --bag 60m_zz_best --out eval/viewer3d_data.json
"""
import argparse
import base64
import gzip
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_tracker_on_bag import (cloud_to_points, iter_livox, GroundPreprocessor,
                                T_L2C)

YAW_ALIGN = math.radians(1.162)   # GT frame -> sensor frame bearing alignment


def gt_to_leveled(X, Z, prep):
    """Camera-BEV GT -> leveled lidar XY (bearing-aligned into sensor frame)."""
    # rotate GT bearing by -1.162 deg (measured GT-vs-cloud offset)
    c, s = math.cos(-YAW_ALIGN), math.sin(-YAW_ALIGN)
    Xs = c * X + s * Z
    Zs = c * Z - s * X
    # camera -> raw lidar (inverse of T_l2c), with a nominal cam height point
    pc = np.array([Xs, 0.0, Zs, 1.0])
    Tinv = np.linalg.inv(T_L2C)
    pl = Tinv @ pc
    # raw -> leveled
    p = np.array([pl[0], pl[1], pl[2]])
    p = p @ prep.rot.T
    p[2] += prep.z_offset
    return float(p[0]), float(p[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', default='60m_zz_best')
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=2, help='keep every Nth output frame')
    ap.add_argument('--rmin', type=float, default=25.0)
    ap.add_argument('--rmax', type=float, default=72.0)
    ap.add_argument('--voxel', type=float, default=0.18)
    ap.add_argument('--cap', type=int, default=1500)
    ap.add_argument('--tracks-csv', default=None,
                    help='override online tracks CSV (default hy_mh5a015__<bag>)')
    args = ap.parse_args()

    bagdir = f'/project/Datasets_Extra/sensor/{args.bag}'
    prep = GroundPreprocessor(remove_ground=True)
    frames = []          # (t, pts int16 cm (n,3))
    k = 0
    for t, cloud in iter_livox(bagdir):
        pts = cloud_to_points(cloud, 4)
        out = prep.process(t, pts)
        if out is None:
            continue
        k += 1
        if (k - 1) % args.every:
            continue
        p = np.asarray(out)[:, :3]
        rng = np.hypot(p[:, 0], p[:, 1])
        p = p[(rng >= args.rmin) & (rng <= args.rmax)]
        if len(p):
            keys = np.floor(p / args.voxel).astype(np.int64)
            _, sel = np.unique(keys, axis=0, return_index=True)
            p = p[np.sort(sel)]
        if len(p) > args.cap:
            sel = np.linspace(0, len(p) - 1, args.cap).astype(int)
            p = p[sel]
        frames.append((float(t), np.round(p * 100).astype(np.int16)))

    t0 = frames[0][0]
    counts = [len(p) for _, p in frames]
    times = [round(t - t0, 3) for t, _ in frames]
    flat = np.concatenate([p for _, p in frames]) if frames else np.zeros((0, 3), np.int16)
    blob = base64.b64encode(gzip.compress(flat.tobytes(), 6)).decode()

    # track boxes (published only), leveled frame — online + post-processed sets
    tarr = np.array(times)

    def load_boxes(csv_path, cam_fallback=False):
        rows = np.genfromtxt(csv_path, delimiter=',', names=True)
        rows = np.atleast_1d(rows)
        rows = rows[(rows['cls'] == 2) & (rows['pub'] >= 0.5)]
        # display filter: drop tracks whose total published span is <0.6 s --
        # those render as distracting blinks; offline we know full lifespans.
        keep_ids = set()
        for tid in np.unique(rows['track_id']):
            ts = rows[rows['track_id'] == tid]['t_bag']
            if float(ts.max() - ts.min()) >= 0.6:
                keep_ids.add(int(tid))
        rows = rows[np.isin(rows['track_id'].astype(int), list(keep_ids))]
        out = [[] for _ in frames]
        Tinv = np.linalg.inv(T_L2C)
        for r in rows:
            tt = float(r['t_bag']) - t0
            j = int(np.argmin(np.abs(tarr - tt)))
            if abs(tarr[j] - tt) > 0.11:
                continue
            if cam_fallback and (r['x_lidar'] == 0.0 and r['y_lidar'] == 0.0):
                # interpolated pp rows carry no lidar coords -> derive from cam X,Z
                pc = np.array([float(r['X']), 0.0, float(r['Z']), 1.0])
                pl = Tinv @ pc
                p = np.array([pl[0], pl[1], -0.85])
            else:
                p = np.array([r['x_lidar'], r['y_lidar'], r['z_lidar']])
            p = p @ prep.rot.T
            p[2] += prep.z_offset
            out[j].append([int(r['track_id']),
                           round(float(p[0]), 2), round(float(p[1]), 2),
                           round(float(p[2]), 2), round(float(r['yaw']), 2)])
        return out

    tcsv = args.tracks_csv or f'/project/eval/out_far/hy_mh5a015__{args.bag}.csv'
    boxes_by_frame = load_boxes(tcsv)
    boxes_pp = load_boxes(f'/project/eval/pp/pp_hy__{args.bag}.csv', cam_fallback=True)

    # GT rover positions per frame (leveled XY)
    gts_by_frame = [[] for _ in frames]
    gtdir = f'/project/Datasets_Extra/gt/{args.bag}'
    for name in sorted(os.listdir(gtdir)):
        if not name.endswith('.csv'):
            continue
        g = np.genfromtxt(os.path.join(gtdir, name), delimiter=',', names=True)
        g = np.atleast_1d(g)
        g = g[g['in_bag'] == 1]
        rid = int(name[5]) if name[5].isdigit() else 0
        for row in g:
            tt = float(row['t_bag']) - t0
            j = int(np.argmin(np.abs(tarr - tt)))
            if abs(tarr[j] - tt) > 0.11:
                continue
            x, y = gt_to_leveled(float(row['X']), float(row['Z']), prep)
            gts_by_frame[j].append([rid, round(x, 2), round(y, 2)])

    data = {'bag': args.bag, 'times': times, 'counts': counts,
            'points_gz_b64': blob, 'ground_z': -1.73,
            'boxes': boxes_by_frame, 'boxes_pp': boxes_pp, 'gts': gts_by_frame,
            'pitch_deg': round(math.degrees(prep.pitch), 2)}
    with open(args.out, 'w') as fh:
        json.dump(data, fh, separators=(',', ':'))
    size = os.path.getsize(args.out) / 1e6
    print(f'[viewer3d] frames={len(frames)} pts={len(flat)} -> {args.out} ({size:.2f} MB)')


if __name__ == '__main__':
    main()
