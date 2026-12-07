#!/usr/bin/env python3
"""Offline post-processing mode: per-track RTS smoothing + gap interpolation.

Online mode never outputs during occlusion (coasting rejected for FP cost).
Offline, with the full sequence available, the same CV Kalman model can run a
forward pass + RTS backward pass per track, yielding the optimal estimate that
*uses both sides of an occlusion gap* — so gaps up to --max-gap seconds inside
a single identity are filled with smoothed interpolation, and all positions /
velocities are denoised. Platform-agnostic; adds latency only (report as a
separate operating mode).

    python3 eval/postprocess_tracks.py --in out_far/sw_schmitt__<bag>.csv \
        --out out_far/pp_schmitt__<bag>.csv
"""
import argparse

import numpy as np


def rts_smooth(ts, xs, zs, sigma_a=1.0, sigma_r=0.35):
    """Forward CV-KF + RTS backward on (x, z). Returns smoothed pos/vel arrays."""
    n = len(ts)
    means = np.zeros((n, 4))            # [x, vx, z, vz]
    covs = np.zeros((n, 4, 4))
    pred_means = np.zeros((n, 4))
    pred_covs = np.zeros((n, 4, 4))
    H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=float)
    R = np.eye(2) * sigma_r ** 2
    m = np.array([xs[0], 0.0, zs[0], 0.0])
    P = np.diag([sigma_r ** 2, 4.0, sigma_r ** 2, 4.0])
    Fs = np.zeros((n, 4, 4))
    for i in range(n):
        if i == 0:
            F = np.eye(4)
            mp, Pp = m, P
        else:
            dt = max(float(ts[i] - ts[i - 1]), 1e-3)
            F = np.eye(4)
            F[0, 1] = F[2, 3] = dt
            q = sigma_a ** 2
            G = np.array([[dt * dt / 2, 0], [dt, 0], [0, dt * dt / 2], [0, dt]])
            Q = G @ G.T * q
            mp = F @ means[i - 1]
            Pp = F @ covs[i - 1] @ F.T + Q
        Fs[i] = F
        pred_means[i], pred_covs[i] = mp, Pp
        y = np.array([xs[i], zs[i]]) - H @ mp
        S = H @ Pp @ H.T + R
        K = Pp @ H.T @ np.linalg.inv(S)
        means[i] = mp + K @ y
        covs[i] = (np.eye(4) - K @ H) @ Pp
    # RTS backward
    sm = means.copy()
    sP = covs.copy()
    for i in range(n - 2, -1, -1):
        C = covs[i] @ Fs[i + 1].T @ np.linalg.inv(pred_covs[i + 1])
        sm[i] = means[i] + C @ (sm[i + 1] - pred_means[i + 1])
        sP[i] = covs[i] + C @ (sP[i + 1] - pred_covs[i + 1]) @ C.T
    return sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-gap', type=float, default=1.5,
                    help='fill intra-track gaps up to this many seconds')
    ap.add_argument('--grid', type=float, default=0.1, help='fill cadence (s)')
    ap.add_argument('--min-pub', type=int, default=10, help='min published frames for gap fill')
    args = ap.parse_args()

    t = np.genfromtxt(args.inp, delimiter=',', names=True)
    t = np.atleast_1d(t)
    names = list(t.dtype.names)
    rows_out = []

    for tid in np.unique(t['track_id']).astype(int):
        r = t[t['track_id'] == tid]
        r = r[np.argsort(r['t_bag'])]
        # smoothing operates on published-identity tracks only
        if 'pub' in names and not (r['pub'] >= 0.5).any():
            for row in r:
                rows_out.append(tuple(row[n] for n in names))
            continue
        sm = rts_smooth(r['t_bag'], r['X'], r['Z'])
        pub_mask = (r['pub'] >= 0.5) if 'pub' in names else np.ones(len(r), bool)
        pub_idx = np.flatnonzero(pub_mask)
        fill_ok = len(pub_idx) >= args.min_pub   # only well-supported identities get gap fill
        for i in range(len(r)):
            row = list(r[i][n] for n in names)
            row[names.index('X')] = sm[i, 0]
            row[names.index('Z')] = sm[i, 2]
            row[names.index('vX')] = sm[i, 1]
            row[names.index('vZ')] = sm[i, 3]
            rows_out.append(tuple(row))
        # gap fill ONLY between consecutive PUBLISHED rows of well-supported tracks
        if fill_ok:
            for a_i, b_i in zip(pub_idx[:-1], pub_idx[1:]):
                gap = float(r['t_bag'][b_i] - r['t_bag'][a_i])
                if not (args.grid < gap <= args.max_gap):
                    continue
                k = int(gap / args.grid)
                for step in range(1, k + 1):
                    a = step * args.grid / gap
                    if a >= 1.0:
                        break
                    fill = list(r[a_i][n] for n in names)
                    fill[names.index('t_bag')] = r['t_bag'][a_i] + step * args.grid
                    fill[names.index('X')] = (1 - a) * sm[a_i, 0] + a * sm[b_i, 0]
                    fill[names.index('Z')] = (1 - a) * sm[a_i, 2] + a * sm[b_i, 2]
                    fill[names.index('vX')] = (1 - a) * sm[a_i, 1] + a * sm[b_i, 1]
                    fill[names.index('vZ')] = (1 - a) * sm[a_i, 3] + a * sm[b_i, 3]
                    if 'pub' in names:
                        fill[names.index('pub')] = 1.0
                    rows_out.append(tuple(fill))

    rows_out.sort(key=lambda x: x[names.index('t_bag')])
    with open(args.out, 'w') as fh:
        fh.write(','.join(names) + '\n')
        for row in rows_out:
            fh.write(','.join(f'{v:.6f}' if isinstance(v, float) else str(v)
                              for v in row) + '\n')
    print(f'[pp] {args.inp} -> {args.out} ({len(rows_out)} rows)')


if __name__ == '__main__':
    main()
