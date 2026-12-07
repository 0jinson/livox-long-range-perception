#!/usr/bin/env python3
"""Aggregate metrics.json from every <model>__<bag> run into a comparison table.

    python3 eval/compare_models.py --out-dir eval/out
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='eval/out')
    args = ap.parse_args()

    rows = []
    for mpath in sorted(glob.glob(os.path.join(args.out_dir, '*', 'metrics.json'))):
        with open(mpath) as fh:
            m = json.load(fh)
        tag = os.path.basename(os.path.dirname(mpath))
        model, _, bag = tag.partition('__')
        o = m['overall']
        rows.append((model, bag, o))

    def fmt(v, p=3):
        return f'{v:.{p}f}' if isinstance(v, float) else ('--' if v is None else str(v))

    hdr = (f'{"model":7} {"bag":10} {"recall":>7} {"rmseX":>7} {"rmseZ":>7} '
           f'{"rmsePos":>8} {"rmseSpd":>8} {"IDsw":>5} {"matched":>8}')
    print(hdr)
    print('-' * len(hdr))
    for model, bag, o in rows:
        print(f'{model:7} {bag:10} {fmt(o["recall"]):>7} {fmt(o["rmse_X"]):>7} '
              f'{fmt(o["rmse_Z"]):>7} {fmt(o["rmse_pos"]):>8} {fmt(o["rmse_speed"]):>8} '
              f'{o["id_switches"]:>5} {o["matched"]:>8}')

    # per-model aggregate (match-weighted RMSE, summed recall counts)
    print('\n=== per-model aggregate (all bags) ===')
    print(f'{"model":7} {"recall":>7} {"rmseX":>7} {"rmseZ":>7} {"rmsePos":>8} {"rmseSpd":>8} {"IDsw":>5}')
    print('-' * 52)
    import math
    by_model = {}
    for model, bag, o in rows:
        d = by_model.setdefault(model, {'num': {}, 'den': {}, 'eval': 0, 'match': 0, 'idsw': 0})
        d['eval'] += o['gt_samples_evaluable'] or 0
        d['match'] += o['matched'] or 0
        d['idsw'] += o['id_switches'] or 0
        for k in ('rmse_X', 'rmse_Z', 'rmse_pos', 'rmse_speed'):
            if o[k] is not None and o['matched']:
                d['num'][k] = d['num'].get(k, 0.0) + o[k] ** 2 * o['matched']
                d['den'][k] = d['den'].get(k, 0) + o['matched']
    for model, d in by_model.items():
        rec = d['match'] / d['eval'] if d['eval'] else None
        def agg(k):
            return math.sqrt(d['num'][k] / d['den'][k]) if d['den'].get(k) else None
        print(f'{model:7} {fmt(rec):>7} {fmt(agg("rmse_X")):>7} {fmt(agg("rmse_Z")):>7} '
              f'{fmt(agg("rmse_pos")):>8} {fmt(agg("rmse_speed")):>8} {d["idsw"]:>5}')


if __name__ == '__main__':
    main()
