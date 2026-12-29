import functools, glob, json, os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)            # para `import noisy_od`
sys.path.insert(0, os.path.join(ROOT, 'tools'))

def add_data_args(ap):
    ap.add_argument('--data-root', default='data/vindr-mammo', help='pasta com images/{train,val,test}')
    ap.add_argument('--ann-dir', default='data/annotations', help='pasta com os .json gerados por tools/yolo2coco.py')
    ap.add_argument('--train-ann', default='train.json', help='arquivo de anotações de treino dentro de --ann-dir')
    ap.add_argument('--val-ann', default='val.json'); ap.add_argument('--test-ann', default='test.json')

def set_data(cfg, a):
    root = os.path.abspath(a.data_root) + '/'; ann = lambda f: os.path.join(os.path.abspath(a.ann_dir), f)
    for part, f in (('train', a.train_ann), ('val', a.val_ann), ('test', a.test_ann)):
        ds = cfg[part + '_dataloader'].dataset; ds.data_root = root; ds.ann_file = ann(f)
        assert os.path.exists(ds.ann_file), ds.ann_file
        if part != 'train': cfg[part + '_evaluator'].ann_file = ann(f)
    cfg.data_root = root; cfg.ann_dir = os.path.abspath(a.ann_dir) + '/'
    return cfg

def best_checkpoint(work_dir):
    c = sorted(glob.glob(os.path.join(work_dir, 'best_coco_bbox_mAP_epoch_*.pth')), key=os.path.getmtime)
    assert c, 'nenhum best_coco_bbox_mAP_epoch_*.pth em ' + work_dir
    return c[-1]

def allow_mmengine_checkpoints():
    """O PyTorch >= 2.6 recusa por padrão (weights_only=True) checkpoints do MMEngine, que guardam metadados
    além dos pesos. Carregue assim apenas checkpoints gerados por você."""
    if not isinstance(torch.load, functools.partial):
        torch.load = functools.partial(torch.load, weights_only=False)

def run_test(cfg, work_dir, checkpoint=None):
    """Avalia no teste o checkpoint dado (ou o melhor da pasta); grava pred.bbox.json e metrics.json em <work_dir>/test."""
    from mmengine.runner import Runner
    from eval_det import evaluate
    allow_mmengine_checkpoints()
    ckpt = checkpoint or best_checkpoint(work_dir)
    out = os.path.join(work_dir, 'test'); os.makedirs(out, exist_ok=True)
    cfg = cfg.copy(); cfg.work_dir = out; cfg.load_from = ckpt; cfg.resume = False
    cfg.test_evaluator.outfile_prefix = os.path.join(out, 'pred')
    coco = Runner.from_cfg(cfg).test()
    res = dict(checkpoint=os.path.basename(ckpt), coco={k: float(v) for k, v in coco.items()},
               por_lesao=evaluate(cfg.test_evaluator.ann_file, os.path.join(out, 'pred.bbox.json')))
    json.dump(res, open(os.path.join(out, 'metrics.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1)); return res
