"""Treina um modelo e, ao final, avalia o melhor checkpoint (por mAP 50:95 na validação) no teste.
Uso: python tools/train.py configs/faster_rcnn.py --data-root /caminho/vindr-mammo-png_v2-mass --ann-dir data/annotations"""
import argparse, os
import common
from mmengine.config import Config, DictAction
from mmengine.runner import Runner

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('config'); ap.add_argument('--work-dir'); ap.add_argument('--seed', type=int)
    ap.add_argument('--no-test', action='store_true', help='não avaliar no teste ao final')
    ap.add_argument('--cfg-options', nargs='+', action=DictAction, help='sobrescreve chaves da configuração, ex.: train_cfg.max_epochs=2')
    common.add_data_args(ap); a = ap.parse_args()
    cfg = common.set_data(Config.fromfile(a.config), a)
    if a.cfg_options: cfg.merge_from_dict(a.cfg_options)
    if a.seed is not None: cfg.randomness = dict(seed=a.seed)
    cfg.work_dir = a.work_dir or os.path.join('work_dirs', os.path.splitext(os.path.basename(a.config))[0])
    Runner.from_cfg(cfg).train()
    if not a.no_test:
        common.run_test(cfg, cfg.work_dir)
