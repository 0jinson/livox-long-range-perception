#!/usr/bin/env python3
"""Overnight variant sweep: evaluate every night_* run, instant vs EMA publish
filter, gates 1/2 m, plus MOT (MOTA/IDF1, ROI 40-70 m). Prints one tidy table.

    python3 eval/night_eval.py
"""
import os
import numpy as np

from evaluate_vs_gt import load_gt, load_tracks, eval_rover
from mot_metrics import build_frames, clear_mot

GT = '../Datasets_Extra/gt'
BAGS = ['60m_zz_best', '60m_random_best']
YAW = 1.162
MIN_SCORE = 0.3
VARIANTS = [
    ('prep_iou',  'second_prep_iou',  'score'),   # 배포 구성 (IoU, 순간score)
    ('base',      'night_base',       'score'),   # 거리연관 (순간score)
    ('base+EMA',  'night_base',       'ema'),     # + EMA 발행필터
    ('acc04+EMA', 'night_acc04',      'ema'),     # + 누적 0.4s
    ('ml15+EMA',  'night_ml15',       'ema'),     # + max_lost 1.5s
    ('combo+EMA', 'night_combo',      'ema'),     # 누적0.4 + ml1.5 + EMA
]


def eval_variant(csv, score_field, gate):
    rec_n = rec_d = 0
    num = 0.0; den = 0; idsw = 0
    for bag in BAGS:
        path = os.path.join('out_far', f'{csv}__{bag}.csv')
        if not os.path.exists(path):
            return None
        rovers = load_gt(os.path.join(GT, bag))
        tracks = load_tracks(path, ped_only=True, min_score=MIN_SCORE,
                             yaw_deg=YAW, score_field=score_field)
        for nm, g in rovers.items():
            r = eval_rover(g, tracks, gate)
            rec_n += r['matched']; rec_d += r['gt_samples_evaluable']
            idsw += r['id_switches']
            if r['matched'] and r['rmse_pos'] is not None:
                num += r['rmse_pos'] ** 2 * r['matched']; den += r['matched']
    return {'recall': rec_n / rec_d if rec_d else None,
            'rmse': (num / den) ** 0.5 if den else None, 'idsw': idsw}


def eval_mot(csv, score_field):
    FP = FN = IDSW = GTn = 0; dsum = 0.0; m = 0
    idf1s = []
    for bag in BAGS:
        path = os.path.join('out_far', f'{csv}__{bag}.csv')
        if not os.path.exists(path):
            return None
        rovers = load_gt(os.path.join(GT, bag))
        tracks = load_tracks(path, ped_only=True, min_score=MIN_SCORE,
                             yaw_deg=YAW, score_field=score_field)
        fr = build_frames(rovers, tracks, 2.0, 40, 70)
        r = clear_mot(fr, 2.0)
        FP += r['FP']; FN += r['FN']; IDSW += r['IDSW']; GTn += r['GT']
        dsum += (r['MOTP'] or 0) * r['matches']; m += r['matches']
        idf1s.append(r['IDF1'])
    return {'MOTA': 1 - (FP + FN + IDSW) / GTn if GTn else None,
            'MOTP': dsum / m if m else None, 'IDF1': float(np.mean(idf1s)),
            'FP': FP, 'FN': FN, 'IDSW': IDSW}


def f(v, p=3):
    return f'{v:.{p}f}' if isinstance(v, float) else ('--' if v is None else str(v))


def main():
    hdr = (f'{"variant":10} {"rec@1m":>7} {"rmse@1m":>8} {"rec@2m":>7} {"rmse@2m":>8} '
           f'{"IDsw":>5} | {"MOTA":>7} {"MOTP":>6} {"IDF1":>6} {"FP":>6} {"FN":>6}')
    print(f'(2 bag 합산, 전처리+yaw정렬+발행임계 {MIN_SCORE}, MOT는 gate2 ROI40-70)')
    print(hdr); print('-' * len(hdr))
    for name, csv, field in VARIANTS:
        g1 = eval_variant(csv, field, 1.0)
        g2 = eval_variant(csv, field, 2.0)
        mt = eval_mot(csv, field)
        if g1 is None or mt is None:
            print(f'{name:10} (파일 없음: {csv})'); continue
        print(f'{name:10} {f(g1["recall"]):>7} {f(g1["rmse"]):>8} {f(g2["recall"]):>7} '
              f'{f(g2["rmse"]):>8} {g2["idsw"]:>5} | {f(mt["MOTA"]):>7} {f(mt["MOTP"]):>6} '
              f'{f(mt["IDF1"]):>6} {mt["FP"]:>6} {mt["FN"]:>6}')


if __name__ == '__main__':
    main()
