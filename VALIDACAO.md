# Validação: este repositório reproduz o código do `vcnc_mil`?

Testes feitos no zeus (RTX 5090, ambiente `mmlab-bw311`, MMDetection 3.3.0 instalado pelo pip), em 29/12/2026,
com a base original (sem ruído).

## 1. Mesmos pesos, mesmas previsões e mesmas perdas

Os três modelos treinados antes com o código do `vcnc_mil` foram carregados neste repositório e comparados de duas formas:

- **Inferência:** o melhor checkpoint de cada treino foi avaliado no teste (219 imagens, 237 lesões) com `tools/test.py`,
  e as detecções foram comparadas, uma a uma, com as gravadas na avaliação original.
- **Treino:** com o mesmo checkpoint, as perdas foram calculadas em 8 lotes fixos do treino (32 imagens), com as mesmas
  sementes, pelo código antigo e pelo novo, com a época fixada em 10 (seleção e extensão de instâncias do OA-MIL ligadas).

| Modelo treinado no `vcnc_mil` | Detecções (antigo / novo) | Maior diferença de caixa (px) | Maior diferença de confiança | Maior diferença nas perdas | mAP50 | mAP50:95 | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 544 / 544 | 0 | 0 | 0 | 0.592 | 0.265 | 176 | 368 | 61 |
| OA-MIL | 1189 / 1189 | 0 | 0 | 0 | 0.603 | 0.287 | 199 | 990 | 38 |
| KL-Loss | 1544 / 1544 | 0 | 0 | 0 | 0.607 | 0.292 | 192 | 1352 | 45 |

As diferenças são exatamente zero nos três casos: o código novo produz as mesmas detecções e as mesmas perdas que o antigo.
As métricas da tabela são as do código novo e coincidem com as obtidas originalmente.

## 2. Configurações

As configurações resolvidas deste repositório foram comparadas, chave a chave, com as gravadas pelos treinos originais.
Faster R-CNN: nenhuma diferença. OA-MIL: só aparecem a mais os dez parâmetros que antes estavam fixos no código, com os
mesmos valores. KL-Loss: só `var_sigma_t`, que passa de 0.02 (ignorado pelo código original) para 0.01 (valor efetivo).

## 3. Anotações

`tools/yolo2coco.py` regenera os arquivos usados nos experimentos originais com as mesmas imagens, as mesmas caixas e os
mesmos identificadores; a maior diferença de coordenada é de 0,0005 pixel.

## 4. Retreino completo a partir deste repositório

Os três modelos foram treinados do zero com `tools/train.py`, com as anotações geradas por `tools/yolo2coco.py`, a mesma
semente (2025) e o mesmo protocolo, e avaliados no teste (219 imagens, 237 lesões). "Original" é o treino feito com o `vcnc_mil`.

| Modelo | mAP50 original | mAP50 retreino | mAP50:95 original | mAP50:95 retreino | TP / FP / FN original | TP / FP / FN retreino | Melhor época (original / retreino) |
|---|---|---|---|---|---|---|---|
| Faster R-CNN | 0.592 | 0.609 | 0.265 | 0.291 | 176 / 368 / 61 | 197 / 1281 / 40 | 26 / 13 |
| OA-MIL | 0.603 | 0.554 | 0.287 | 0.263 | 199 / 990 / 38 | 177 / 441 / 60 | 13 / 18 |
| KL-Loss | 0.607 | 0.596 | 0.292 | 0.280 | 192 / 1352 / 45 | 200 / 1716 / 37 | 14 / 15 |

Na validação (106 imagens), usada para escolher o checkpoint, o melhor mAP50:95 ficou muito próximo do original:
Faster R-CNN 0,314 (original) e 0,308 (retreino); OA-MIL 0,318 e 0,315; KL-Loss 0,328 e 0,321. No OA-MIL, a perda
`loss_oais` segue a mesma trajetória nas duas execuções (0,094 na época 1; cerca de 0,006 na época 18).

No teste as diferenças são maiores, de 1 a 5 pontos de mAP50, em direções diferentes para cada modelo. O treino em GPU
não é determinístico: duas execuções com a mesma semente escolhem checkpoints diferentes, e o teste tem só 237 lesões.
Como a seção 1 mostra que, com os mesmos pesos, o código novo e o antigo dão resultados idênticos, essas diferenças
são atribuídas à variação entre execuções. Elas indicam também que diferenças de poucos pontos entre os modelos, com
uma única execução, não são conclusivas: para comparar métodos, repita com várias sementes (`--seed`).
