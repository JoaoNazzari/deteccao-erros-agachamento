# Detecção de erros no agachamento com estimativa de pose

Material complementar do TCC *Detecção de Erros no Agachamento com Estimativa de
Pose e Análise Biomecânica: uma Prova de Conceito em Estudo de Caso Único*
(Ciência da Computação, Atitus Educação).

**Artigo:** [artigo/Artigo_Deteccao_Erros_Agachamento.pdf](artigo/Artigo_Deteccao_Erros_Agachamento.pdf)

O repositório contém as medidas extraídas dos vídeos, o código que reproduz
todos os resultados da tarefa de quatro erros reportados no artigo e os
detalhes técnicos que não couberam no texto.

## Estrutura

```
artigo/
  Artigo_Deteccao_Erros_Agachamento.pdf  artigo do trabalho
dados/
  medidas_por_repeticao_mediapipe.csv   medidas do fundo de cada repetição (MediaPipe), por vista
analise/
  pipeline.py                           regras biomecânicas, classificadores e validação cruzada
  reproduzir_4erros.py                  gera todos os CSVs de resultados/ e as figuras de resultados
resultados/
  metricas_4erros.csv                   F1 macro, acurácia, precisão, revocação, F1 por erro,
                                        média e desvio entre dobras e IC 95% (bootstrap por vídeo)
  matrizes_confusao_4erros.csv          matrizes de confusão de todas as abordagens e vistas
  regras_isoladas_4erros.csv            F1 de cada regra avaliada isoladamente (mapa de detectabilidade)
  limiares_calibrados_4erros.csv        limiares das regras calibrados com todas as repetições
  hiperparametros_4erros.csv            grade testada e hiperparâmetros escolhidos em cada dobra
  importancia_permutacao_4erros.csv     importância por permutação (Random Forest)
notebooks/                              Colabs originais usados no trabalho, com as saídas
  02_analise_por_repeticao_mediapipe.ipynb   segmentação das repetições e medidas (MediaPipe)
  04_extracao_pose_vitpose_huge.ipynb        extração e medidas com o ViTPose+-huge
  06_comparar_estimadores_pose.ipynb         comparação MediaPipe, YOLO26x-pose e ViTPose+-huge
  08_analises_complementares.ipynb           bootstrap, importância por permutação, regra de
                                             valgo invertida e teste com séries corretas do autor
  extra_extracao_pose_rtmw_x.ipynb           teste exploratório com o RTMW-x (não usado no artigo)
figuras/
  figura_agachamento.py, figura_fluxograma.py   scripts das figuras esquemáticas do artigo
  *.png                                 figuras do artigo e todas as matrizes de confusão
```

## Dados

Cada linha de `medidas_por_repeticao_mediapipe.csv` é uma repetição em uma vista:

| coluna | descrição |
|---|---|
| `video_id` | série (um vídeo por vista, mesmo nome nas duas vistas) |
| `label` | erro induzido na série |
| `vista` | `frontal` ou `lateral` |
| `rep`, `frame_fundo` | número da repetição e quadro do fundo |
| `knee_flexion` | ângulo do joelho (graus; 180 = perna estendida) |
| `trunk_inclination` | inclinação do tronco em relação à vertical (graus) |
| `trunk_tibia` | inclinação do tronco menos inclinação da tíbia (graus) |
| `heel_rise` | elevação do calcanhar, *C* (fração do comprimento da tíbia) |
| `knee_valgus_norm` | alinhamento dos joelhos, *V* (fração do comprimento da tíbia) |
| `vis_media` | escore médio de visibilidade do MediaPipe |

São 513 repetições (23 vídeos por vista) de quatro erros executados
deliberadamente por um único participante, o autor: profundidade insuficiente,
inclinação excessiva do tronco, calcanhar elevado e valgo de joelho. Os vídeos
não são distribuídos.

## Notebooks

Os notebooks em `notebooks/` são os Colabs em que as análises foram feitas.
Eles leem os vídeos e CSVs a partir do Google Drive. Os caminhos originais foram
trocados por `/content/drive/MyDrive/SEU_PROJETO/...`, então ajuste a célula de
configuração de cada notebook antes de rodar. Os notebooks mantêm as saídas (tabelas e gráficos) da execução original.
Os resultados do artigo podem ser reproduzidos sem o Drive pelo script abaixo.

## Como reproduzir

```bash
pip install -r requirements.txt
python analise/reproduzir_4erros.py      # alguns minutos
python figuras/figura_agachamento.py
python figuras/figura_fluxograma.py
```

A versão do scikit-learn está fixada em 1.6.1 porque versões posteriores mudam
a divisão do `StratifiedGroupKFold` com `shuffle=True`, o que altera as dobras e,
portanto, os números.

## Protocolo, em resumo

- Unidade de análise: o fundo de cada repetição, segmentado automaticamente pela
  trajetória do quadril na vista lateral.
- Vistas: frontal, lateral e as duas combinadas.
- Regras: uma regra por erro sobre uma única medida; *mistas* usam os valores
  publicados (90° no joelho, 10° no tronco-tíbia) e *calibradas* escolhem os
  limiares nos vídeos de treino. Vence a regra com maior folga.
- Classificadores: KNN, SVM (RBF) e Random Forest, com hiperparâmetros por busca
  em grade em três dobras internas.
- Avaliação: validação cruzada estratificada e agrupada por vídeo, cinco dobras,
  semente 42.
