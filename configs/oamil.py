# OA-MIL (Liu et al., ECCV 2022) sobre Faster R-CNN R50-FPN, com os parâmetros padrão do código.
_base_ = ['./_base_/model_oamil.py', './_base_/vindr_mammo.py', './_base_/schedule_runtime.py']
# O OA-MIL precisa saber a época atual: o SetHeadEpochHook é obrigatório.
custom_hooks = [dict(type='SetHeadEpochHook'),
                dict(type='EarlyStoppingHook', monitor='coco/bbox_mAP', rule='greater', patience=30, min_delta=0.0)]
