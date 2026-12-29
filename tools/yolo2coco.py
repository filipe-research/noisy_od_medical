"""Converte um conjunto de dados em formato YOLO (images/<parte>/*.png, labels/<parte>/*.txt) para COCO.
Uso: python tools/yolo2coco.py --data-root /caminho/vindr-mammo-png_v2-mass --out data/annotations
Gera um <parte>.json para cada parte (train, val, calibration, test). Imagens sem rótulo entram sem anotações."""
import argparse, json, os
from PIL import Image

def convert(root, split, name='mass'):
    img_dir, lab_dir = os.path.join(root, 'images', split), os.path.join(root, 'labels', split)
    images, anns = [], []
    for fn in sorted(f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))):
        with Image.open(os.path.join(img_dir, fn)) as im: W, H = im.size
        iid = len(images) + 1
        images.append(dict(id=iid, file_name=fn, width=W, height=H))
        lab = os.path.join(lab_dir, os.path.splitext(fn)[0] + '.txt')
        if not os.path.exists(lab): continue
        for line in open(lab):
            p = line.split()
            if len(p) < 5: continue
            xc, yc, w, h = (float(v) for v in p[1:5])
            bw, bh = w * W, h * H
            anns.append(dict(id=len(anns) + 1, image_id=iid, category_id=1,
                             bbox=[(xc - w / 2) * W, (yc - h / 2) * H, bw, bh], area=bw * bh, iscrowd=0))
    return dict(images=images, annotations=anns, categories=[dict(id=1, name=name)],
                info=dict(description='VinDr-Mammo (classe Mass), convertido de YOLO', version='1.0'), licenses=[])

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True); ap.add_argument('--out', default='data/annotations')
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'calibration', 'test'])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for s in a.splits:
        d = convert(a.data_root, s); json.dump(d, open(os.path.join(a.out, s + '.json'), 'w'))
        print(s, len(d['images']), 'imagens', len(d['annotations']), 'caixas')
