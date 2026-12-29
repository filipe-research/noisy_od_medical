"""Avalia um checkpoint no conjunto de teste: métricas COCO e contagem por lesão (TP/FP/FN).
Uso: python tools/test.py configs/oamil.py work_dirs/oamil            (usa o melhor checkpoint da pasta)
     python tools/test.py configs/oamil.py work_dirs/oamil --checkpoint caminho.pth
Resultados em <work_dir>/test/: pred.bbox.json (detecções) e metrics.json."""
import argparse
import common
from mmengine.config import Config

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('config'); ap.add_argument('work_dir'); ap.add_argument('--checkpoint')
    common.add_data_args(ap); a = ap.parse_args()
    common.run_test(common.set_data(Config.fromfile(a.config), a), a.work_dir, a.checkpoint)
