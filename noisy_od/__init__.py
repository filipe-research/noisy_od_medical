"""Módulos de detecção robusta a anotações ruidosas (OA-MIL e KL-Loss) para o MMDetection 3.3.0.
Basta importar este pacote (as configurações fazem isso via `custom_imports`) para registrar os módulos."""
from .hooks import SetHeadEpochHook
from .kl_bbox_head import KLConvFCBBoxHead, KLShared2FCBBoxHead
from .kl_bbox_head_base import KLBBoxHead
from .kl_roi_head import KLRoIHead
from .oamil_bbox_head import OAMILConvFCBBoxHead, OAMILShared2FCBBoxHead
from .oamil_roi_head import OAMILRoIHead

__all__ = ['SetHeadEpochHook', 'KLBBoxHead', 'KLConvFCBBoxHead', 'KLShared2FCBBoxHead', 'KLRoIHead',
           'OAMILConvFCBBoxHead', 'OAMILShared2FCBBoxHead', 'OAMILRoIHead']
