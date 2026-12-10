import os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(13,6.2)); ax.set_xlim(0,13); ax.set_ylim(0,6.2); ax.axis('off')
def box(x,y,w,h,t,fc='#eaf1f9',ec='#2a6db0',fs=9,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.12',fc=fc,ec=ec,lw=1.3))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else None,wrap=True)
def arr(x1,y1,x2,y2,t=None):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color='#555',lw=1.3))
    if t: ax.text((x1+x2)/2,(y1+y2)/2+0.12,t,ha='center',fontsize=7.5,color='#555')
G='#f3f3f3'; GE='#888'
# row: data
box(0.1,4.6,2.0,1.0,'Vídeos sincronizados\nfrontal + lateral\n(1920×1080, 60 qps)')
box(2.6,4.6,2.2,1.0,'Estimativa de pose\n(MediaPipe; comparação:\nYOLO26x-pose, ViTPose+)')
box(5.3,4.6,2.4,1.0,'Segmentação (vista lateral)\nfundos = máximos de $y$\ndo quadril; topo entre fundos')
box(8.2,4.6,2.3,1.0,'Medidas no fundo\n(mediana de 3 amostras),\nnas duas vistas')
box(10.9,4.6,2.0,1.0,'5 medidas por vista:\njoelho, tronco, tronco-tíbia,\n$C$ e $V$',fs=8)
arr(2.1,5.1,2.6,5.1); arr(4.8,5.1,5.3,5.1); arr(7.7,5.1,8.2,5.1); arr(10.5,5.1,10.9,5.1)
# split
ax.plot([11.9,11.9],[4.6,4.2],color='#555',lw=1.3); ax.plot([3.3,11.9],[4.2,4.2],color='#555',lw=1.3)
arr(3.3,4.2,3.3,3.75); arr(9.7,4.2,9.7,3.75)
box(0.6,2.75,5.4,1.0,'Regras: uma regra por erro, sobre uma única medida\n(na configuração combinada, cada regra lê a vista do erro)',fc='#fdf1e6',ec='#d9822b',fs=8.5)
box(0.6,1.45,5.4,1.0,'Limiar: publicado (regras mistas: 90° e 10°) ou calibrado no treino\nFolga de cada regra = (valor − limiar) / desvio-padrão no treino',fc='#fdf1e6',ec='#d9822b',fs=8.5)
box(1.6,0.2,3.4,0.85,'Erro previsto = regra\ncom maior folga',fc='#fdf1e6',ec='#d9822b')
arr(3.3,2.75,3.3,2.45); arr(3.3,1.45,3.3,1.05)
# classifiers
box(7.0,2.75,5.4,1.0,'Classificadores: KNN, SVM, Random Forest\n(5 medidas de uma vista, ou 10 das duas)',fc='#eef7ee',ec='#3c8d40')
box(7.0,1.45,5.4,1.0,'Busca em grade dos hiperparâmetros\n(3 dobras internas, só vídeos de treino)',fc='#eef7ee',ec='#3c8d40',fs=8.5)
box(8.0,0.2,3.4,0.85,'Erro previsto',fc='#eef7ee',ec='#3c8d40')
arr(9.7,2.75,9.7,2.45); arr(9.7,1.45,9.7,1.05)
ax.text(6.5,0.62,'Validação cruzada agrupada por vídeo\n(5 dobras): F1, acurácia, IC 95%',ha='center',va='center',fontsize=8,color='#333',bbox=dict(fc='white',ec='#aaa',boxstyle='round'))
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)),'fluxograma_sistema.png'),dpi=200,bbox_inches='tight')
