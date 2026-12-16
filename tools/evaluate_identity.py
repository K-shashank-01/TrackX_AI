"""Evaluate one labelled camera sequence; matching uses bounding-box IoU.

CSV columns: frame,id,x1,y1,x2,y2. Both files must use identical frame numbering.
Uses trajectory-level assignment for IDF1 and frame-level assignment for switches.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment


def load(path):
    result=defaultdict(dict)
    with open(path,newline='',encoding='utf-8') as file:
        for row in csv.DictReader(file):
            frame=int(row['frame']); ident=str(row['id'])
            box=tuple(float(row[name]) for name in ('x1','y1','x2','y2'))
            if frame<0 or not ident or not np.isfinite(box).all() or box[2]<=box[0] or box[3]<=box[1] or ident in result[frame]:
                raise ValueError(f'invalid or duplicate annotation at frame {frame}')
            result[frame][ident]=box
    return result


def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def evaluate(ground,predictions,threshold=.5):
    if not 0<threshold<=1: raise ValueError('IoU threshold must be in (0,1]')
    counts=Counter(); last_id={}; matched_last={}; previously_matched=set(); switches=fragments=0
    gt_total=sum(len(x) for x in ground.values()); pred_total=sum(len(x) for x in predictions.values())
    gt_ids=sorted({k for row in ground.values() for k in row}); pred_ids=sorted({k for row in predictions.values() for k in row})
    for frame in sorted(set(ground)|set(predictions)):
        g=ground.get(frame,{}); p=predictions.get(frame,{})
        gs=list(g); ps=list(p); matrix=np.zeros((len(gs),len(ps)))
        for i,gid in enumerate(gs):
            for j,pid in enumerate(ps):
                overlap=iou(g[gid],p[pid]); matrix[i,j]=overlap
                if overlap>=threshold: counts[(gid,pid)]+=1
        matched={}
        if matrix.size:
            # Invalid matches must not steal valid assignments.
            cost=np.where(matrix>=threshold,-matrix,1e6)
            rows,cols=linear_sum_assignment(cost)
            matched={gs[i]:ps[j] for i,j in zip(rows,cols) if matrix[i,j]>=threshold}
        for gid in gs:
            if gid in matched:
                if gid in last_id and last_id[gid]!=matched[gid]: switches+=1
                if gid in previously_matched and not matched_last.get(gid,False): fragments+=1
                last_id[gid]=matched[gid]; previously_matched.add(gid)
            matched_last[gid]=gid in matched
    weights=np.array([[counts[(g,p)] for p in pred_ids] for g in gt_ids],dtype=int)
    if weights.size:
        rows,cols=linear_sum_assignment(-weights); idtp=int(weights[rows,cols].sum())
    else: idtp=0
    idfp=pred_total-idtp; idfn=gt_total-idtp
    return {'ground_truth_detections':gt_total,'predicted_detections':pred_total,'idtp':idtp,'idfp':idfp,'idfn':idfn,
            'idf1':2*idtp/(2*idtp+idfp+idfn) if 2*idtp+idfp+idfn else None,
            'id_switches':switches,'fragmentations':fragments,'iou_threshold':threshold,
            'method':'trajectory assignment from all valid per-frame IoU pairs; frame assignment for switches'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ground-truth',required=True); parser.add_argument('--predictions',required=True)
    parser.add_argument('--iou',type=float,default=.5)
    args=parser.parse_args(); print(json.dumps(evaluate(load(args.ground_truth),load(args.predictions),args.iou),indent=2))


if __name__=='__main__': main()
