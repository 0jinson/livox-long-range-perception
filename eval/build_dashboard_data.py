#!/usr/bin/env python3
"""Consolidate GT + per-model assigned tracks into one JSON for the dashboard.

Reuses the association logic from evaluate_vs_gt so the dashboard shows exactly
what the metrics are computed from: for every evaluable GT sample, the matched
track position (per model) and its BEV error.

    python3 eval/build_dashboard_data.py --out-dir eval/out \
        --gt-root Datasets_Manual/GT_CSV --out eval/out/dashboard_data.json
"""
import argparse
import glob
import json
import os

import numpy as np

from evaluate_vs_gt import (load_gt, load_tracks, interp_track, valid_gt_times,
                            GATE_DEFAULT)

BAGS = [
    'rosbag2_2026_10_12-18_15_28',
    'rosbag2_2026_10_12-18_17_10',
    'rosbag2_2026_10_12-18_19_55',
    'rosbag2_2026_10_12-18_22_35',
]
MODELS = ['second', 'center']


def assign_series(g, tracks, gate):
    """Sticky nearest-track association; return per-GT-sample matched pos + error."""
    ok = valid_gt_times(g)
    n = len(g)
    aX = np.full(n, np.nan)
    aZ = np.full(n, np.nan)
    err = np.full(n, np.nan)
    current = None
    for i in range(n):
        if not ok[i]:
            current = None
            continue
        tq, gx, gz = g['t_bag'][i], g['X'][i], g['Z'][i]
        cand = {}
        for tid, tr in tracks.items():
            r = interp_track(tr, tq)
            if r is not None:
                cand[tid] = r
        chosen = None
        if current is not None and current in cand:
            cx, cz = cand[current][0], cand[current][1]
            if np.hypot(cx - gx, cz - gz) <= gate:
                chosen = current
        if chosen is None:
            best, best_d = None, gate
            for tid, (cx, cz, _, _) in cand.items():
                d = np.hypot(cx - gx, cz - gz)
                if d <= best_d:
                    best, best_d = tid, d
            chosen = best
        current = chosen
        if chosen is not None:
            cx, cz, _, _ = cand[chosen]
            aX[i], aZ[i] = cx, cz
            err[i] = np.hypot(cx - gx, cz - gz)
    return aX, aZ, err


def rnd(a, p=2):
    return [None if (x is None or (isinstance(x, float) and np.isnan(x))) else round(float(x), p)
            for x in a]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='eval/out')
    ap.add_argument('--gt-root', default='Datasets_Manual/GT_CSV')
    ap.add_argument('--gate', type=float, default=GATE_DEFAULT)
    ap.add_argument('--out', default='eval/out/dashboard_data.json')
    ap.add_argument('--bags', default=','.join(BAGS),
                    help='comma-separated bag ids (gt subdir names)')
    args = ap.parse_args()

    bag_list = [b for b in args.bags.split(',') if b]
    data = {'gate_m': args.gate, 'bags': {}}
    for bag in bag_list:
        short = bag.replace('rosbag2_2026_10_12-', '')  # near bags -> short; far bags unchanged
        gt_dir = os.path.join(args.gt_root, bag)
        if not os.path.isdir(gt_dir):
            continue
        rovers = load_gt(gt_dir)
        # common t0 across rovers
        t0 = min(float(g['t_bag'][0]) for g in rovers.values())
        tmax = max(float(g['t_bag'][-1]) for g in rovers.values())

        entry = {'t0': 0.0, 'tmax': round(tmax - t0, 2),
                 'rovers': {}, 'models': {}, 'metrics': {}}
        for name, g in rovers.items():
            entry['rovers'][name] = {
                't': rnd(g['t_bag'] - t0), 'X': rnd(g['X']),
                'Z': rnd(g['Z']), 'sp': rnd(g['speed']),
            }

        for model in MODELS:
            tcsv = os.path.join(args.out_dir, f'{model}__{short}.csv')
            mjson = os.path.join(args.out_dir, f'{model}__{short}', 'metrics.json')
            if not os.path.exists(tcsv):
                continue
            tracks = load_tracks(tcsv, ped_only=True)
            mdl = {}
            for name, g in rovers.items():
                aX, aZ, err = assign_series(g, tracks, args.gate)
                mdl[name] = {'aX': rnd(aX), 'aZ': rnd(aZ), 'e': rnd(err)}
            entry['models'][model] = mdl
            if os.path.exists(mjson):
                with open(mjson) as fh:
                    m = json.load(fh)
                entry['metrics'][model] = {'overall': m['overall'], 'per_rover': m['per_rover']}
        data['bags'][short] = entry

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(data, fh, separators=(',', ':'))
    sz = os.path.getsize(args.out) / 1e6
    print(f'-> {args.out}  ({sz:.2f} MB, {len(data["bags"])} bags)')


if __name__ == '__main__':
    main()
