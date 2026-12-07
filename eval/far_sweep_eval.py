#!/usr/bin/env python3
"""Range-adaptive threshold sweep eval: publish 0.3 near / lowered beyond 40 m.

    python3 eval/far_sweep_eval.py
"""
import numpy as np

from evaluate_vs_gt import load_gt, load_tracks, eval_rover
from mot_metrics import build_frames, clear_mot

GT = '../Datasets_Extra/gt'
BAGS = ['60m_zz_best', '60m_random_best']
YAW = 1.162
VARIANTS = [
    ('기준(far off)', 'sw_lisrlvs', None),
    ('far 0.25', 'sw_far25', 0.25),
    ('far 0.20', 'sw_far20', 0.20),
    ('far 0.15', 'sw_far15', 0.15),
]


def load(csv, bag, far):
    return load_tracks(f'out_far/{csv}__{bag}.csv', ped_only=True, min_score=0.3,
                       yaw_deg=YAW, score_field='ema',
                       far_min_score=far, far_start=40.0)


def run(csv, far, gate):
    rn = rd = idsw = 0
    pnum = snum = 0.0; den = 0
    for bag in BAGS:
        rovers = load_gt(f'{GT}/{bag}')
        tracks = load(csv, bag, far)
        for nm, g in rovers.items():
            r = eval_rover(g, tracks, gate)
            rn += r['matched']; rd += r['gt_samples_evaluable']
            idsw += r['id_switches']
            if r['matched']:
                if r['rmse_pos'] is not None:
                    pnum += r['rmse_pos'] ** 2 * r['matched']
                if r['rmse_speed'] is not None:
                    snum += r['rmse_speed'] ** 2 * r['matched']
                den += r['matched']
    return {'recall': rn / rd, 'rmse_pos': (pnum / den) ** 0.5,
            'rmse_spd': (snum / den) ** 0.5, 'idsw': idsw}


def mot(csv, far):
    FP = FN = IDSW = GTn = 0; idf = []
    for bag in BAGS:
        rovers = load_gt(f'{GT}/{bag}')
        tracks = load(csv, bag, far)
        r = clear_mot(build_frames(rovers, tracks, 2.0, 40, 70), 2.0)
        FP += r['FP']; FN += r['FN']; IDSW += r['IDSW']; GTn += r['GT']
        idf.append(r['IDF1'])
    return {'MOTA': 1 - (FP + FN + IDSW) / GTn, 'IDF1': float(np.mean(idf)),
            'FP': FP, 'FN': FN}


hdr = (f'{"variant":13} {"rec@1m":>7} {"rec@2m":>7} {"spdRMSE":>8} '
       f'| {"MOTA":>6} {"IDF1":>6} {"FP":>5} {"FN":>5}')
print('(전처리+yaw+EMA, 근거리 발행 0.3 / 40m밖 완화)')
print(hdr); print('-' * len(hdr))
for name, csv, far in VARIANTS:
    try:
        a1 = run(csv, far, 1.0); a2 = run(csv, far, 2.0); m = mot(csv, far)
    except OSError:
        print(f'{name:13} (파일 없음)'); continue
    print(f'{name:13} {a1["recall"]:7.3f} {a2["recall"]:7.3f} {a2["rmse_spd"]:8.3f} '
          f'| {m["MOTA"]:6.3f} {m["IDF1"]:6.3f} {m["FP"]:5d} {m["FN"]:5d}')
