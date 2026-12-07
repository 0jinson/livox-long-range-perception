#!/usr/bin/env python3
"""Build dashboard data comparing two trackers (IoU baseline vs BEV-distance)
on the far-range bags. Emits model_meta so the dashboard is label/colour driven.

    python3 eval/build_compare_data.py   # -> eval/dashboard_data.json
"""
import json
import os

import numpy as np

from build_dashboard_data import assign_series, rnd
from evaluate_vs_gt import load_gt, load_tracks, eval_rover

# (key, label, colour, csv tag in out-dir, score field for publish filter)
MODELS = [
    ('prep_iou', '배포 구성 (전처리+IoU)', '#36d6c3', 'second_prep_iou', 'score', None),
    ('best', '개선 최종 · 온라인 (+번들결합 mh5·EMA0.15)', '#ff9d42', 'hy_mh5a015', 'pub', None),
    ('pp', '후처리 모드 (RTS+공백보간)', '#b48cff', '../pp/pp_hy', 'pub', None),
    ('final', '최종 구성 (자가학습 재학습 + 최적화 스택)', '#5ee07c', 'pseudo_ep12', 'pub', None),
]
BAGS = ['60m_zz_best', '60m_random_best']
GATE = 2.0
MIN_SCORE = 0.3   # node publish threshold parity
YAW_DEG = 1.162   # measured GT-vs-lidar bearing bias on the 10-14 far set
OUT_DIR = 'out_far'
GT_ROOT = '../Datasets_Extra/gt'


def main():
    data = {'gate_m': GATE,
            'model_meta': [{'key': m[0], 'label': m[1], 'color': m[2]} for m in MODELS],
            'bags': {}}
    for bag in BAGS:
        rovers = load_gt(os.path.join(GT_ROOT, bag))
        t0 = min(float(g['t_bag'][0]) for g in rovers.values())
        tmax = max(float(g['t_bag'][-1]) for g in rovers.values())
        E = {'t0': 0.0, 'tmax': round(tmax - t0, 2), 'rovers': {}, 'models': {}, 'metrics': {}}
        for nm, g in rovers.items():
            E['rovers'][nm] = {'t': rnd(g['t_bag'] - t0), 'X': rnd(g['X']),
                               'Z': rnd(g['Z']), 'sp': rnd(g['speed'])}
        for key, label, color, tag, sfield, farms in MODELS:
            csv = os.path.join(OUT_DIR, f'{tag}__{bag}.csv')
            tracks = load_tracks(csv, ped_only=True, min_score=MIN_SCORE, yaw_deg=YAW_DEG, score_field=sfield, far_min_score=farms, far_start=40.0)
            mdl, per_rover = {}, {}
            num = {'pos': 0.0, 'spd': 0.0}; den = 0; ev = hit = idsw = 0
            for nm, g in rovers.items():
                aX, aZ, err = assign_series(g, tracks, GATE)
                mdl[nm] = {'aX': rnd(aX), 'aZ': rnd(aZ), 'e': rnd(err)}
                r = eval_rover(g, tracks, GATE)
                per_rover[nm] = {k2: r[k2] for k2 in
                                 ('recall', 'rmse_X', 'rmse_Z', 'rmse_pos', 'rmse_speed',
                                  'id_switches', 'matched', 'gt_samples_evaluable')}
                ev += r['gt_samples_evaluable']; hit += r['matched']; idsw += r['id_switches']
                if r['matched']:
                    if r['rmse_pos'] is not None:
                        num['pos'] += r['rmse_pos'] ** 2 * r['matched']
                    if r['rmse_speed'] is not None:
                        num['spd'] += r['rmse_speed'] ** 2 * r['matched']
                    den += r['matched']
            E['models'][key] = mdl
            E['metrics'][key] = {
                'overall': {
                    'recall': (hit / ev) if ev else None,
                    'rmse_pos': float(np.sqrt(num['pos'] / den)) if den else None,
                    'rmse_speed': float(np.sqrt(num['spd'] / den)) if den else None,
                    'rmse_X': None, 'rmse_Z': None, 'id_switches': idsw,
                    'gt_samples_evaluable': ev, 'matched': hit,
                },
                'per_rover': per_rover,
            }
        data['bags'][bag] = E

    with open('dashboard_data.json', 'w') as fh:
        json.dump(data, fh, separators=(',', ':'))
    print('-> dashboard_data.json  %.2f MB  bags=%s' %
          (os.path.getsize('dashboard_data.json') / 1e6, list(data['bags'])))


if __name__ == '__main__':
    main()
