# Dados: VinDr-Mammo, classe única "mass", anotações em formato COCO (geradas por tools/yolo2coco.py).
# tools/train.py e tools/test.py substituem data_root e os ann_file pelos caminhos passados em
# --data-root e --ann-dir; os valores abaixo são apenas os padrões.
dataset_type = 'CocoDataset'
data_root = 'data/vindr-mammo/'
ann_dir = 'data/annotations/'
metainfo = dict(classes=('mass',))
backend_args = None
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))]
train_dataloader = dict(
    batch_size=4, num_workers=4, persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type, data_root=data_root, metainfo=metainfo, ann_file=ann_dir + 'train.json',
        data_prefix=dict(img='images/train/'), filter_cfg=dict(filter_empty_gt=True, min_size=0),
        serialize_data=False, pipeline=train_pipeline, backend_args=backend_args))
val_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=False, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type, data_root=data_root, metainfo=metainfo, ann_file=ann_dir + 'val.json',
        data_prefix=dict(img='images/val/'), test_mode=True, pipeline=test_pipeline, backend_args=backend_args))
test_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=False, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type, data_root=data_root, metainfo=metainfo, ann_file=ann_dir + 'test.json',
        data_prefix=dict(img='images/test/'), test_mode=True, pipeline=test_pipeline, backend_args=backend_args))
val_evaluator = dict(type='CocoMetric', ann_file=ann_dir + 'val.json', metric='bbox', format_only=False, backend_args=backend_args)
test_evaluator = dict(type='CocoMetric', ann_file=ann_dir + 'test.json', metric='bbox', format_only=False, backend_args=backend_args)
