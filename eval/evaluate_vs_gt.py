#!/usr/bin/env python3
"""Evaluate tracker output against RTK GT for one bag (one model).

Implements the dataset's reference evaluation protocol (EVALUATION_NOTE.md):
  - compare in BEV (X, Z); times aligned on the t_bag clock
  - use only GT samples with in_bag == 1
  - do NOT interpolate across GT gaps > 1.5 s
  - per GT time (5 Hz) assign nearest track within a distance gate (default 1.0 m),
    keeping the previously-assigned track if it is still inside the gate (sticky),
    so ID switches do not break a rover's evaluated trajectory
  - metrics per rover and overall: BEV position RMSE (X, Z, Euclidean),
    speed RMSE, recall (fraction of GT times with a track inside the gate),
    and ID-switch count

Pure numpy; matplotlib only for the optional BEV plot. Run anywhere (host ok):

    python3 eval/evaluate_vs_gt.py \
        --tracks eval/out/second__18_15_28.csv \
        --gt-dir Datasets_Manual/GT_CSV/rosbag2_2026_10_12-18_15_28 \
        --label SECOND --out-dir eval/out/second__18_15_28
"""
import argparse
import json
import os

import numpy as np

GT_GAP_MAX = 1.5       # s, do not evaluate across GT gaps larger than this
TRACK_GAP_MAX = 0.2    # s, only interpolate a track across samples closer than this
GATE_DEFAULT = 1.0     # m, BEV association gate
PED_CLASS = 2          # OpenPCDet label for Pedestrian


def load_gt(gt_dir):
    """Return {rover_name: structured array} filtered to in_bag == 1, time-sorted."""
    rovers = {}
    for name in sorted(os.listdir(gt_dir)):
        if not name.endswith('.csv'):
            continue
        g = np.genfromtxt(os.path.join(gt_dir, name), delimiter=',', names=True)
        if g.size == 0:
            continue
        g = np.atleast_1d(g)
        g = g[g['in_bag'] == 1]
        if g.size == 0:
            continue
        g = g[np.argsort(g['t_bag'])]
        rovers[os.path.splitext(name)[0]] = g
    return rovers


def load_tracks(path, ped_only=True, min_score=0.0, yaw_deg=0.0, score_field='score',
                far_min_score=None, far_start=40.0):
    """Return {track_id: (t, X, Z, vX, vZ) sorted by t}.

    yaw_deg: bearing alignment correction added to the TRACK bearing before
    comparison (GT frame vs lidar->camera mapping carries a measured ~+1.16 deg
    bias on the 2026-10-14 far set: tracks sit left of GT)."""
    t = np.genfromtxt(path, delimiter=',', names=True)
    if t.size == 0:
        return {}
    t = np.atleast_1d(t)
    if ped_only:
        t = t[t['cls'] == PED_CLASS]
    if score_field == 'pub' and 'pub' in (t.dtype.names or ()):
        t = t[t['pub'] >= 0.5]           # runtime hysteresis publish decision
    elif min_score > 0.0:
        field = score_field if score_field in (t.dtype.names or ()) else 'score'
        if far_min_score is not None:
            rng = np.hypot(t['X'], t['Z'])
            thr = np.where(rng >= far_start, min(min_score, far_min_score), min_score)
            t = t[t[field] >= thr]       # range-adaptive publish threshold
        else:
            t = t[t[field] >= min_score]  # parity with the node's publish threshold
    if yaw_deg:
        ph = np.radians(yaw_deg); c, s_ = np.cos(ph), np.sin(ph)
        X = t['X'].copy(); Z = t['Z'].copy()
        t['X'] = c * X + s_ * Z          # bearing += yaw_deg (theta = atan2(X, Z))
        t['Z'] = c * Z - s_ * X
        vX = t['vX'].copy(); vZ = t['vZ'].copy()
        t['vX'] = c * vX + s_ * vZ
        t['vZ'] = c * vZ - s_ * vX
    tracks = {}
    for tid in np.unique(t['track_id']).astype(int):
        rows = t[t['track_id'] == tid]
        rows = rows[np.argsort(rows['t_bag'])]
        tracks[tid] = {
            't': rows['t_bag'], 'X': rows['X'], 'Z': rows['Z'],
            'vX': rows['vX'], 'vZ': rows['vZ'],
        }
    return tracks


def interp_track(tr, tq):
    """Linear-interpolate a track at time tq; None if tq outside span or across a gap."""
    t = tr['t']
    if tq < t[0] or tq > t[-1]:
        return None
    j = int(np.searchsorted(t, tq))
    if j == 0:
        if abs(t[0] - tq) < 1e-6:
            return tr['X'][0], tr['Z'][0], tr['vX'][0], tr['vZ'][0]
        return None
    t_lo, t_hi = t[j - 1], t[j]
    if t_hi - t_lo > TRACK_GAP_MAX:
        return None
    a = 0.0 if t_hi == t_lo else (tq - t_lo) / (t_hi - t_lo)
    return (
        tr['X'][j - 1] + a * (tr['X'][j] - tr['X'][j - 1]),
        tr['Z'][j - 1] + a * (tr['Z'][j] - tr['Z'][j - 1]),
        tr['vX'][j - 1] + a * (tr['vX'][j] - tr['vX'][j - 1]),
        tr['vZ'][j - 1] + a * (tr['vZ'][j] - tr['vZ'][j - 1]),
    )


def valid_gt_times(g):
    """Boolean mask: GT sample is evaluable (gap to the previous sample <= GT_GAP_MAX)."""
    t = g['t_bag']
    ok = np.ones(len(t), dtype=bool)
    if len(t) > 1:
        ok[1:] = np.diff(t) <= GT_GAP_MAX
    return ok


def eval_rover(g, tracks, gate):
    """Sticky nearest-track association + error accumulation for one rover."""
    ok = valid_gt_times(g)
    n_eval = int(ok.sum())
    errs_x, errs_z, errs_sp = [], [], []
    current = None
    n_hit = 0
    id_switches = 0
    assigned_xy = []  # (t, X, Z) of assigned track, for plotting
    for i in range(len(g)):
        if not ok[i]:
            current = None
            continue
        tq = g['t_bag'][i]
        gx, gz = g['X'][i], g['Z'][i]
        gsp = g['speed'][i]
        # interpolate every candidate track at tq
        cand = {}
        for tid, tr in tracks.items():
            r = interp_track(tr, tq)
            if r is not None:
                cand[tid] = r
        # sticky: keep current if still within gate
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
            if chosen is not None and current is not None and chosen != current:
                id_switches += 1
        current = chosen
        if chosen is None:
            continue
        cx, cz, cvx, cvz = cand[chosen]
        n_hit += 1
        errs_x.append(cx - gx)
        errs_z.append(cz - gz)
        errs_sp.append(np.hypot(cvx, cvz) - gsp)
        assigned_xy.append((tq, cx, cz))

    def rmse(a):
        return float(np.sqrt(np.mean(np.square(a)))) if len(a) else None

    return {
        'gt_samples_evaluable': n_eval,
        'matched': n_hit,
        'recall': (n_hit / n_eval) if n_eval else None,
        'rmse_X': rmse(errs_x),
        'rmse_Z': rmse(errs_z),
        'rmse_pos': rmse(np.hypot(errs_x, errs_z)) if errs_x else None,
        'rmse_speed': rmse(errs_sp),
        'id_switches': id_switches,
        '_assigned': assigned_xy,
    }


def plot_bev(rovers, results, out_png, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 9))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for k, (name, g) in enumerate(sorted(rovers.items())):
        c = colors[k % 10]
        ax.plot(g['X'], g['Z'], '-', color=c, lw=1.5, label=f'{name} GT')
        asg = results[name]['_assigned']
        if asg:
            a = np.array(asg)
            ax.scatter(a[:, 1], a[:, 2], s=8, color=c, alpha=0.5, marker='x')
    ax.set_xlabel('X (right) [m]')
    ax.set_ylabel('Z (forward) [m]')
    ax.set_title(f'BEV: GT (line) vs {label} track (x)')
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracks', required=True)
    ap.add_argument('--gt-dir', required=True)
    ap.add_argument('--label', default='model')
    ap.add_argument('--gate', type=float, default=GATE_DEFAULT)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--all-classes', action='store_true',
                    help='evaluate all tracker classes, not only Pedestrian')
    ap.add_argument('--min-score', type=float, default=0.0,
                    help='drop track rows below this score (node publish threshold)')
    ap.add_argument('--yaw-deg', type=float, default=0.0,
                    help='bearing alignment added to track bearing (deg)')
    ap.add_argument('--score-field', default='score', choices=['score', 'ema', 'pub'],
                    help='which column the min-score filter applies to')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rovers = load_gt(args.gt_dir)
    tracks = load_tracks(args.tracks, ped_only=not args.all_classes, min_score=args.min_score, yaw_deg=args.yaw_deg, score_field=args.score_field)

    results = {name: eval_rover(g, tracks, args.gate) for name, g in rovers.items()}

    # overall (pool all rover errors by recomputing from per-rover aggregates)
    tot_eval = sum(r['gt_samples_evaluable'] for r in results.values())
    tot_match = sum(r['matched'] for r in results.values())

    def pooled_rmse(key):
        num, den = 0.0, 0
        for name, g in rovers.items():
            r = results[name]
            if r[key] is not None and r['matched']:
                num += (r[key] ** 2) * r['matched']
                den += r['matched']
        return float(np.sqrt(num / den)) if den else None

    overall = {
        'gt_samples_evaluable': tot_eval,
        'matched': tot_match,
        'recall': (tot_match / tot_eval) if tot_eval else None,
        'rmse_X': pooled_rmse('rmse_X'),
        'rmse_Z': pooled_rmse('rmse_Z'),
        'rmse_pos': pooled_rmse('rmse_pos'),
        'rmse_speed': pooled_rmse('rmse_speed'),
        'id_switches': sum(r['id_switches'] for r in results.values()),
    }

    clean = {name: {k: v for k, v in r.items() if not k.startswith('_')}
             for name, r in results.items()}
    summary = {'label': args.label, 'gate_m': args.gate,
               'tracks_csv': os.path.abspath(args.tracks),
               'gt_dir': os.path.abspath(args.gt_dir),
               'per_rover': clean, 'overall': overall}
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)

    plot_bev(rovers, results, os.path.join(args.out_dir, 'bev.png'), args.label)

    # console table
    hdr = f'{"rover":8} {"recall":>7} {"rmseX":>7} {"rmseZ":>7} {"rmsePos":>8} {"rmseSpd":>8} {"IDsw":>5} {"n":>5}'
    print(f'\n=== {args.label}  gate={args.gate} m  (GT dir: {os.path.basename(args.gt_dir)}) ===')
    print(hdr)
    print('-' * len(hdr))
    def fmt(v, p=3):
        return f'{v:.{p}f}' if isinstance(v, float) else ('--' if v is None else str(v))
    for name in sorted(results):
        r = results[name]
        print(f'{name:8} {fmt(r["recall"]):>7} {fmt(r["rmse_X"]):>7} {fmt(r["rmse_Z"]):>7} '
              f'{fmt(r["rmse_pos"]):>8} {fmt(r["rmse_speed"]):>8} {r["id_switches"]:>5} {r["matched"]:>5}')
    print('-' * len(hdr))
    r = overall
    print(f'{"OVERALL":8} {fmt(r["recall"]):>7} {fmt(r["rmse_X"]):>7} {fmt(r["rmse_Z"]):>7} '
          f'{fmt(r["rmse_pos"]):>8} {fmt(r["rmse_speed"]):>8} {r["id_switches"]:>5} {r["matched"]:>5}')
    print(f'\n-> {args.out_dir}/metrics.json , bev.png')


if __name__ == '__main__':
    main()
