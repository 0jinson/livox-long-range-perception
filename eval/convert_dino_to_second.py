#!/usr/bin/env python3
"""Merge a DINO-adapted backbone into an inference-ready SECONDNet checkpoint.

Takes the backbone weights from a 3D-DINO checkpoint (student_backbone by
default) and overwrites the matching keys of a base OpenPCDet checkpoint
(e.g. second_KN.pth), keeping the base detection head untouched. The output
is a standard {'model_state': ...} checkpoint the runtime node / eval harness
loads as-is.

Run inside the container:
    python3 /project/eval/convert_dino_to_second.py \
        --dino /project/dino_ws/OpenPCDet/output/.../dino_checkpoint_epoch_N.pth \
        --base /project/eval_ws/checkpoints/second_KN.pth \
        --out  /project/dino_ws/converted/second_dino_epN.pth
"""
import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dino', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--source', choices=['student', 'teacher'], default='student',
                    help='which DINO branch to take the backbone from')
    args = ap.parse_args()

    dino = torch.load(args.dino, map_location='cpu')
    sd = dino[f'{args.source}_backbone']
    base = torch.load(args.base, map_location='cpu')
    ms = base['model_state']

    replaced, skipped = [], []
    for k, v in sd.items():
        if 'projection_head' in k or k == 'global_step':
            continue
        if k in ms and ms[k].shape == v.shape:
            ms[k] = v
            replaced.append(k)
        else:
            skipped.append(k)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({'model_state': ms,
                'epoch': dino.get('epoch', -1),
                'version': f'dino-{args.source}-merged'}, args.out)
    print(f'[convert] replaced {len(replaced)} backbone keys '
          f'(skipped {len(skipped)}), head kept from base')
    if skipped:
        print('[convert] skipped:', skipped[:8])
    print('->', args.out)


if __name__ == '__main__':
    main()
