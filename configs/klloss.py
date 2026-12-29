# KL-Loss (He et al., CVPR 2019) sobre Faster R-CNN R50-FPN, com soft-NMS e votação por variância na inferência.
_base_ = ['./_base_/model_klloss.py', './_base_/vindr_mammo.py', './_base_/schedule_runtime.py']
optim_wrapper = dict(optimizer=dict(lr=0.0025))
