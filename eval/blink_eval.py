#!/usr/bin/env python3
"""Blink metric + standard metrics for gate variants."""
import numpy as np
from evaluate_vs_gt import load_gt, load_tracks, eval_rover
from mot_metrics import build_frames, clear_mot
GT='../Datasets_Extra/gt'; BAGS=['60m_zz_best','60m_random_best']

def blinks(csv):
    """발행 조각 중 0.6s 미만(=화면에서 깜빡이는 것) 개수"""
    n=0
    for bag in BAGS:
        t=np.genfromtxt(f'out_far/{csv}__{bag}.csv',delimiter=',',names=True)
        t=np.atleast_1d(t); t=t[(t['cls']==2)&(t['pub']>=0.5)]
        for tid in np.unique(t['track_id']):
            r=np.sort(t[t['track_id']==tid]['t_bag'])
            # 연속 조각 분리 (0.25s 초과 간격이면 새 조각)
            seg_start=r[0]; prev=r[0]
            for x in r[1:]:
                if x-prev>0.25:
                    if prev-seg_start<0.6: n+=1
                    seg_start=x
                prev=x
            if prev-seg_start<0.6: n+=1
    return n

def ev(csv):
    rn=rd=0
    for bag in BAGS:
        rovers=load_gt(f'{GT}/{bag}')
        tr=load_tracks(f'out_far/{csv}__{bag}.csv',ped_only=True,min_score=0.3,yaw_deg=1.162,score_field='pub')
        for nm,g in rovers.items():
            r=eval_rover(g,tr,2.0); rn+=r['matched']; rd+=r['gt_samples_evaluable']
    FP=FN=IDSW=GTn=0; idf=[]
    for bag in BAGS:
        rovers=load_gt(f'{GT}/{bag}')
        tr=load_tracks(f'out_far/{csv}__{bag}.csv',ped_only=True,min_score=0.3,yaw_deg=1.162,score_field='pub')
        m=clear_mot(build_frames(rovers,tr,2.0,40,70),2.0)
        FP+=m['FP'];FN+=m['FN'];IDSW+=m['IDSW'];GTn+=m['GT'];idf.append(m['IDF1'])
    rovers=load_gt(f'{GT}/60m_zz_best')
    tr=load_tracks(f'out_far/{csv}__60m_zz_best.csv',ped_only=True,min_score=0.3,yaw_deg=1.162,score_field='pub')
    r5=eval_rover(rovers['rover5'],tr,2.0)['recall']
    return rn/rd, 1-(FP+FN+IDSW)/GTn, float(np.mean(idf)), FP, r5

print(f'{"variant":16} {"rec@2m":>7} {"MOTA":>6} {"IDF1":>6} {"FP":>5} {"rover5":>7} {"깜빡임(<0.6s조각)":>14}')
for name,csv in [('v2 (현행)','sw_gate2'),('v3 (+보호관찰)','sw_gate3')]:
    r=ev(csv); b=blinks(csv)
    print(f'{name:16} {r[0]:7.3f} {r[1]:6.3f} {r[2]:6.3f} {r[3]:5d} {r[4]:7.3f} {b:14d}')
