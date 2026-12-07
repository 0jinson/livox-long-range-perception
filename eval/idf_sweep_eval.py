#!/usr/bin/env python3
"""IDF1/speed-RMSE improvement sweep evaluation (far bags, adopted base).

    python3 eval/idf_sweep_eval.py
"""
import numpy as np

from evaluate_vs_gt import load_gt, load_tracks, eval_rover
from mot_metrics import build_frames, clear_mot

GT = '../Datasets_Extra/gt'
BAGS = ['60m_zz_best', '60m_random_best']
YAW, MIN_SCORE = 1.162, 0.3
VARIANTS = [
    ('기준(채택본)', 'sw_r175vw2'),
    ('+Lost2차연관', 'sw_lis'),
    ('+재연결', 'sw_lisrl'),
    ('+속도평활', 'sw_lisrlvs'),
    ('+신규0.25/mh3', 'sw_full'),
]


def eval_all(csv, gate):
    rn = rd = idsw = 0
    pnum = snum = 0.0
    den = 0
    for bag in BAGS:
        rovers = load_gt(f'{GT}/{bag}')
        tracks = load_tracks(f'out_far/{csv}__{bag}.csv', ped_only=True,
                             min_score=MIN_SCORE, yaw_deg=YAW, score_field='ema')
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


def eval_mot2(csv):
    FP = FN = IDSW = GTn = 0
    idf = []
    for bag in BAGS:
        rovers = load_gt(f'{GT}/{bag}')
        tracks = load_tracks(f'out_far/{csv}__{bag}.csv', ped_only=True,
                             min_score=MIN_SCORE, yaw_deg=YAW, score_field='ema')
        r = clear_mot(build_frames(rovers, tracks, 2.0, 40, 70), 2.0)
        FP += r['FP']; FN += r['FN']; IDSW += r['IDSW']; GTn += r['GT']
        idf.append(r['IDF1'])
    return {'MOTA': 1 - (FP + FN + IDSW) / GTn, 'IDF1': float(np.mean(idf)),
            'FP': FP, 'FN': FN}


hdr = (f'{"variant":14} {"rec@2m":>7} {"spdRMSE":>8} {"posRMSE":>8} '
       f'{"IDsw":>5} | {"MOTA":>6} {"IDF1":>6} {"FP":>5} {"FN":>5}')
print('(전처리+yaw+EMA0.3, gate2m, 2bag 합산 / MOT ROI 40-70m)')
print(hdr); print('-' * len(hdr))
for name, csv in VARIANTS:
    try:
        a = eval_all(csv, 2.0)
        m = eval_mot2(csv)
    except OSError:
        print(f'{name:14} (파일 없음)'); continue
    print(f'{name:14} {a["recall"]:7.3f} {a["rmse_spd"]:8.3f} {a["rmse_pos"]:8.3f} '
          f'{a["idsw"]:5d} | {m["MOTA"]:6.3f} {m["IDF1"]:6.3f} {m["FP"]:5d} {m["FN"]:5d}')
