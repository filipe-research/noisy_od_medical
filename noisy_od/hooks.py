from mmengine.hooks import Hook
from mmengine.model.wrappers import is_model_wrapper

from mmdet.registry import HOOKS


@HOOKS.register_module()
class SetHeadEpochHook(Hook):
    """Informa a época atual (contada de 0) ao RoI head e à cabeça de caixas no início de cada época.

    O OA-MIL precisa disso para ligar a seleção (oais_epoch) e a extensão (oaie_epoch) de instâncias;
    sem este hook o treino do OA-MIL falha com AttributeError em `current_epoch`.
    Equivale ao SetEpochInfoHook modificado do vcnc_mil."""

    def before_train_epoch(self, runner):
        epoch = runner.epoch
        model = runner.model
        if is_model_wrapper(model):
            model = model.module
        if hasattr(model, 'set_epoch'):
            model.set_epoch(epoch)
        if hasattr(model, 'roi_head'):
            model.roi_head.current_epoch = epoch
            if hasattr(model.roi_head, 'set_epoch'):
                model.roi_head.set_epoch(epoch)
            if hasattr(model.roi_head, 'bbox_head'):
                model.roi_head.bbox_head.current_epoch = epoch
                if hasattr(model.roi_head.bbox_head, 'set_epoch'):
                    model.roi_head.bbox_head.set_epoch(epoch)
