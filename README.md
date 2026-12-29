# noisy-od-vindr

Detecção de massas na VinDr-Mammo com três modelos sobre o MMDetection 3.3.0:

| Modelo | Configuração | O que é |
|---|---|---|
| Faster R-CNN R50-FPN | `configs/faster_rcnn.py` | linha de base padrão do MMDetection |
| OA-MIL | `configs/oamil.py` | Liu et al., ECCV 2022; parâmetros padrão do código |
| KL-Loss | `configs/klloss.py` | He et al., CVPR 2019; soft-NMS e votação por variância na inferência |

O código do OA-MIL e do KL-Loss (pasta `noisy_od/`) foi extraído do repositório `vcnc_mil` e funciona como
plugin do MMDetection instalado pelo `pip`: não é preciso uma cópia modificada do MMDetection.

## Instalação

```bash
conda create -n noisyod python=3.11 -y && conda activate noisyod
# instale o PyTorch com CUDA conforme a sua GPU (https://pytorch.org), depois:
pip install -U openmim && mim install "mmengine==0.10.7" "mmcv==2.1.0" "mmdet==3.3.0"
pip install pycocotools pillow
```

No zeus, o ambiente `mmlab-bw311` já tem tudo: `conda activate mmlab-bw311`.

## Dados

A base deve estar em formato YOLO, com `images/{train,val,calibration,test}` e `labels/{...}`
(no zeus: `/home/pesquisador/pesquisa/datasets/vindr-mammo-png_v2-mass`). Converta para COCO uma vez:

```bash
python tools/yolo2coco.py --data-root /caminho/vindr-mammo-png_v2-mass --out data/annotations
```

## Treino e teste

```bash
D=/caminho/vindr-mammo-png_v2-mass
python tools/train.py configs/faster_rcnn.py --data-root $D --ann-dir data/annotations
python tools/train.py configs/oamil.py       --data-root $D --ann-dir data/annotations
python tools/train.py configs/klloss.py      --data-root $D --ann-dir data/annotations

```

Ao terminar, o `train.py` avalia no teste o melhor checkpoint e grava em `<work_dir>/test/`:
`metrics.json` (métricas COCO e TP/FP/FN por lesão) e `pred.bbox.json` (detecções).
Para reavaliar um checkpoint: `python tools/test.py configs/oamil.py work_dirs/oamil --data-root $D --ann-dir data/annotations`.
Cada treino leva cerca de 15 minutos em uma RTX 5090. Outras opções: `--seed N` e `--cfg-options chave=valor`.

## Protocolo

- Imagens redimensionadas para caber em 1024x1024 (mantendo a proporção), espelhamento horizontal, lote 4.
- Backbone ResNet-50 pré-treinado na ImageNet (`torchvision://resnet50`, baixado na primeira execução).
- SGD (momento 0,9; decaimento 1e-4), taxa 0,005 (KL-Loss: 0,0025), aquecimento de 500 iterações e cosseno.
- Até 150 épocas, com parada antecipada (paciência 30) e melhor checkpoint escolhidos pelo mAP 50:95 na validação.
- Semente 2025. O treino em GPU não é determinístico: duas execuções com a mesma semente dão números próximos, não idênticos.
- Métricas por lesão (`tools/eval_det.py`): detecções com confiança >= 0,05, acerto se IoU >= 0,5, casamento guloso por confiança.

## Pontos de atenção

- **OA-MIL depende da época.** A seleção de instâncias liga na época `oais_epoch=2` e a extensão na `oaie_epoch=9`.
  Quem informa a época é o `SetHeadEpochHook` (já está em `configs/oamil.py`); sem ele o treino falha.
- **Parâmetros do OA-MIL** ficam em `configs/_base_/model_oamil.py`. No código original eles estavam fixos dentro da
  classe; aqui são argumentos, com os mesmos valores padrão.
- **KL-Loss:** no código original, `var_sigma_t` e os demais parâmetros escritos na configuração não chegavam à classe,
  e valiam os padrões internos (`var_sigma_t=0.01`, e não o 0.02 da configuração). Aqui a configuração traz o valor
  que de fato foi usado (0.01), e mudá-la passa a ter efeito.
- **Uma classe só.** `num_classes=1` nos três modelos. Para outra base, ajuste `num_classes` e `metainfo.classes`.

## Diferenças em relação ao `vcnc_mil`

Ficaram de fora o VCNC, as funções de extração de logits/features usadas por ele, as variantes `Shared4Conv1FC`
e as configurações de VOC/COCO. As classes foram renomeadas (`OAMILRoIHead`, `OAMILShared2FCBBoxHead`, `KLRoIHead`,
`KLShared2FCBBoxHead`, `SetHeadEpochHook`). A lógica de treino e de inferência não mudou; ver `VALIDACAO.md`.
