#!/usr/bin/env python3
"""CLEAR-MOT (MOTA/MOTP) + IDF1 for BEV tracking vs RTK GT.

Matching uses BEV center distance (the GT has no boxes, so IoU-based matching is
not possible).  Evaluated on the GT 5 Hz grid, in_bag==1, skipping GT gaps > 1.5 s,
pedestrian-class tracks only.  GT identities are the RTK rovers.

    python3 eval/mot_metrics.py --out-dir out --gt-root ../Datasets_Manual/GT_CSV \
        --dist 1.0
"""
import argparse
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate_vs_gt import load_gt, load_tracks, interp_track, valid_gt_times

BAGS = ['rosbag2_2026_10_12-18_15_28', 'rosbag2_2026_10_12-18_17_10',
        'rosbag2_2026_10_12-18_19_55', 'rosbag2_2026_10_12-18_22_35']
MODELS = ['second', 'center']


def build_frames(rovers, tracks, dist, roi_min=None, roi_max=None):
    """Per GT-time frame: list of (gt_id, X, Z) and (hyp_id, X, Z).

    roi_min/roi_max (radial m) restrict which hypotheses are kept -- used so
    far-range FP counting is limited to the evaluation region (EVALUATION_NOTE
    recommends a region of interest, since GT only covers the target band)."""
    times = set()
    gt_at = {}  # t -> {rover: (X,Z)}
    for name, g in rovers.items():
        ok = valid_gt_times(g)
        for i in range(len(g)):
            if not ok[i]:
                continue
            t = round(float(g['t_bag'][i]), 3)
            times.add(t)
            gt_at.setdefault(t, {})[name] = (g['X'][i], g['Z'][i])
    frames = []
    for t in sorted(times):
        gts = gt_at[t]
        hyps = {}
        for tid, tr in tracks.items():
            r = interp_track(tr, t)
            if r is None:
                continue
            if roi_min is not None or roi_max is not None:
                rad = (r[0] ** 2 + r[1] ** 2) ** 0.5
                if roi_min is not None and rad < roi_min:
                    continue
                if roi_max is not None and rad > roi_max:
                    continue
            hyps[tid] = (r[0], r[1])
        frames.append((t, gts, hyps))
    return frames


def clear_mot(frames, dist):
    """Return MOTA, MOTP, components, and per-frame matches for IDF1."""
    total_gt = 0
    fp = fn = idsw = 0
    dist_sum = 0.0
    n_match = 0
    prev = {}  # gt_id -> hyp_id from previous frame (last known)
    id_pairs = {}  # (gt_id, hyp_id) -> count of matched frames (for IDF1)
    hyp_count = 0
    gt_count = 0

    for _, gts, hyps in frames:
        total_gt += len(gts)
        gt_count += len(gts)
        hyp_count += len(hyps)
        gids = list(gts.keys())
        hids = list(hyps.keys())
        matches = {}
        if gids and hids:
            C = np.full((len(gids), len(hids)), 1e6)
            for a, gi in enumerate(gids):
                for b, hi in enumerate(hids):
                    d = np.hypot(gts[gi][0] - hyps[hi][0], gts[gi][1] - hyps[hi][1])
                    if d <= dist:
                        C[a, b] = d
            ri, ci = linear_sum_assignment(C)
            for a, b in zip(ri, ci):
                if C[a, b] <= dist:
                    gi, hi = gids[a], hids[b]
                    matches[gi] = hi
                    dist_sum += C[a, b]
                    n_match += 1
                    id_pairs[(gi, hi)] = id_pairs.get((gi, hi), 0) + 1
        # FP / FN
        fn += len(gts) - len(matches)
        fp += len(hyps) - len(matches)
        # ID switches: GT previously matched to a different hyp
        for gi, hi in matches.items():
            if gi in prev and prev[gi] != hi:
                idsw += 1
        # update prev (keep last known assignment even across a miss)
        for gi, hi in matches.items():
            prev[gi] = hi

    mota = 1.0 - (fn + fp + idsw) / total_gt if total_gt else None
    motp = dist_sum / n_match if n_match else None
    idf1 = compute_idf1(id_pairs, gt_count, hyp_count)
    return {
        'MOTA': mota, 'MOTP': motp, 'IDF1': idf1,
        'FP': fp, 'FN': fn, 'IDSW': idsw, 'GT': total_gt,
        'matches': n_match, 'hyp': hyp_count,
    }


def compute_idf1(id_pairs, gt_count, hyp_count):
    """Global ID matching -> IDF1 = 2*IDTP / (2*IDTP + IDFP + IDFN)."""
    if not id_pairs:
        return 0.0
    gids = sorted({g for g, _ in id_pairs})
    hids = sorted({h for _, h in id_pairs})
    gidx = {g: i for i, g in enumerate(gids)}
    hidx = {h: i for i, h in enumerate(hids)}
    M = np.zeros((len(gids), len(hids)))
    for (g, h), c in id_pairs.items():
        M[gidx[g], hidx[h]] = c
    # maximize matched frames -> minimize negative
    ri, ci = linear_sum_assignment(-M)
    idtp = sum(M[a, b] for a, b in zip(ri, ci))
    idfn = gt_count - idtp
    idfp = hyp_count - idtp
    return 2 * idtp / (2 * idtp + idfp + idfn) if (2 * idtp + idfp + idfn) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='out')
    ap.add_argument('--gt-root', default='../Datasets_Manual/GT_CSV')
    ap.add_argument('--dist', type=float, default=1.0, help='BEV match distance (m)')
    ap.add_argument('--bags', default=','.join(BAGS), help='comma-separated bag ids (gt subdir)')
    ap.add_argument('--roi-min', type=float, default=None, help='restrict hyps to radial >= this (m)')
    ap.add_argument('--roi-max', type=float, default=None, help='restrict hyps to radial <= this (m)')
    ap.add_argument('--min-score', type=float, default=0.0)
    ap.add_argument('--yaw-deg', type=float, default=0.0)
    ap.add_argument('--models', default=None,
                    help='comma-separated csv tags (default: second,center)')
    ap.add_argument('--score-field', default='score', choices=['score', 'ema', 'pub'])
    args = ap.parse_args()
    bag_ids = [b for b in args.bags.split(',') if b]
    global MODELS
    if args.models:
        MODELS = [m for m in args.models.split(',') if m]

    agg = {m: {'FP': 0, 'FN': 0, 'IDSW': 0, 'GT': 0, 'dist_sum': 0.0, 'matches': 0,
               'idtp': 0.0, 'gt_count': 0, 'hyp_count': 0} for m in MODELS}

    print(f'\n=== CLEAR-MOT + IDF1 (BEV match dist = {args.dist} m) ===')
    hdr = f'{"model":7} {"bag":10} {"MOTA":>7} {"MOTP":>6} {"IDF1":>6} {"FP":>6} {"FN":>6} {"IDSW":>5} {"GT":>6}'
    print(hdr); print('-' * len(hdr))

    for model in MODELS:
        for bag in bag_ids:
            short = bag.replace('rosbag2_2026_10_12-', '')
            tcsv = os.path.join(args.out_dir, f'{model}__{short}.csv')
            gt_dir = os.path.join(args.gt_root, bag)
            if not os.path.exists(tcsv) or not os.path.isdir(gt_dir):
                continue
            rovers = load_gt(gt_dir)
            tracks = load_tracks(tcsv, ped_only=True, min_score=args.min_score,
                                 yaw_deg=args.yaw_deg, score_field=args.score_field)
            frames = build_frames(rovers, tracks, args.dist, args.roi_min, args.roi_max)
            r = clear_mot(frames, args.dist)
            def f(v, p=3):
                return f'{v:.{p}f}' if isinstance(v, float) else ('--' if v is None else str(v))
            print(f'{model:7} {short:10} {f(r["MOTA"]):>7} {f(r["MOTP"],3):>6} '
                  f'{f(r["IDF1"],3):>6} {r["FP"]:>6} {r["FN"]:>6} {r["IDSW"]:>5} {r["GT"]:>6}')
            a = agg[model]
            a['FP'] += r['FP']; a['FN'] += r['FN']; a['IDSW'] += r['IDSW']; a['GT'] += r['GT']
            a['dist_sum'] += (r['MOTP'] or 0) * r['matches']; a['matches'] += r['matches']
        print('-' * len(hdr))

    print(f'\n=== per-model aggregate (all bags, dist={args.dist} m) ===')
    print(f'{"model":7} {"MOTA":>7} {"MOTP":>6} {"FP":>7} {"FN":>7} {"IDSW":>5} {"GT":>7}')
    for model in MODELS:
        a = agg[model]
        mota = 1 - (a['FN'] + a['FP'] + a['IDSW']) / a['GT'] if a['GT'] else None
        motp = a['dist_sum'] / a['matches'] if a['matches'] else None
        def f(v, p=3):
            return f'{v:.{p}f}' if isinstance(v, float) else '--'
        print(f'{model:7} {f(mota):>7} {f(motp):>6} {a["FP"]:>7} {a["FN"]:>7} {a["IDSW"]:>5} {a["GT"]:>7}')


if __name__ == '__main__':
    main()
