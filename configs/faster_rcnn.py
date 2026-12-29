# Faster R-CNN R50-FPN padrão do MMDetection (linha de base, sem tratamento de ruído).
_base_ = ['./_base_/model_faster_rcnn.py', './_base_/vindr_mammo.py', './_base_/schedule_runtime.py']
