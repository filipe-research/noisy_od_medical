"""Métricas por lesão no mesmo critério da planilha de Claudiany:
detecções com confiança >= 0,05; acerto se IoU >= 0,5; casamento guloso por confiança (cada lesão casa uma vez).
Uso: python tools/eval_det.py data/annotations/test.json work_dirs/<modelo>/test/pred.bbox.json"""
import json, sys
from collections import defaultdict
def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0]+a[2], a[1]+a[3]; bx1, by1, bx2, by2 = b[0], b[1], b[0]+b[2], b[1]+b[3]
    iw = max(0.0, min(ax2, bx2)-max(ax1, bx1)); ih = max(0.0, min(ay2, by2)-max(ay1, by1)); inter = iw*ih
    return inter / (a[2]*a[3] + b[2]*b[3] - inter + 1e-12)
def evaluate(ann_file, pred_file, score_thr=0.05, iou_thr=0.5):
    gt = defaultdict(list)
    A = json.load(open(ann_file))
    for a in A['annotations']: gt[a['image_id']].append(a['bbox'])
    preds = defaultdict(list)
    for p in json.load(open(pred_file)):
        if p['score'] >= score_thr: preds[p['image_id']].append(p)
    tp = fp = 0; n_gt = sum(len(v) for v in gt.values())
    for img in A['images']:
        g = gt.get(img['id'], []); used = [False]*len(g)
        for p in sorted(preds.get(img['id'], []), key=lambda x: -x['score']):
            best, bj = 0.0, -1
            for j, b in enumerate(g):
                if used[j]: continue
                v = iou(p['bbox'], b)
                if v > best: best, bj = v, j
            if best >= iou_thr: used[bj] = True; tp += 1
            else: fp += 1
    fn = n_gt - tp; rec = tp/max(n_gt, 1); prec = tp/max(tp+fp, 1)
    return dict(TP=tp, FP=fp, FN=fn, n_lesoes=n_gt, n_deteccoes=tp+fp, recall=rec, precisao=prec,
                F1=2*prec*rec/max(prec+rec, 1e-12), accuracy=tp/max(tp+fp+fn, 1))
if __name__ == '__main__':
    print(json.dumps(evaluate(sys.argv[1], sys.argv[2]), indent=1))
