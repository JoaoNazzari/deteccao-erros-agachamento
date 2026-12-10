"""Reproduz todos os resultados da tarefa de quatro erros reportados no artigo.

Uso (na raiz do repositório):
    python analise/reproduzir_4erros.py

Saídas em resultados/ (CSVs) e figuras/ (PNGs). Leva alguns minutos por causa
da busca em grade aninhada e da importância por permutação.
"""
import os, sys, collections, warnings
warnings.filterwarnings("ignore")
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "analise"))
from pipeline import *  # noqa: F401,F403
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

RES = os.path.join(RAIZ, "resultados"); FIG = os.path.join(RAIZ, "figuras")
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)

DADOS = carregar(os.path.join(RAIZ, "dados", "medidas_por_repeticao_mediapipe.csv"))
D4 = DADOS[DADOS.label.isin(ERROS)]
df4, y4, preds4, fd4, folds4 = rodar_tarefa(D4, ERROS)
print("Repetições:", len(df4))

# 1) métricas gerais e por erro
linhas = []
for (cfg, met), p in preds4.items():
    p = p.astype(str)
    pf = [f1_score(y4[te], p[te], labels=sorted(set(y4[te])), average="macro", zero_division=0) for _, te in folds4]
    lo, hi = bootstrap_video(df4, y4, p, ERROS)
    por_erro = f1_score(y4, p, labels=ERROS, average=None, zero_division=0)
    linhas.append(dict(vista=cfg, abordagem=met,
                       f1_macro=f1_score(y4, p, labels=ERROS, average="macro"),
                       acuracia=accuracy_score(y4, p),
                       precisao_macro=precision_score(y4, p, labels=ERROS, average="macro", zero_division=0),
                       revocacao_macro=recall_score(y4, p, labels=ERROS, average="macro", zero_division=0),
                       f1_media_dobras=np.mean(pf), f1_dp_dobras=np.std(pf, ddof=1),
                       ic95_inf=lo, ic95_sup=hi,
                       **{f"f1_{e}": v for e, v in zip(ERROS, por_erro)}))
pd.DataFrame(linhas).to_csv(os.path.join(RES, "metricas_4erros.csv"), index=False)

# 2) matrizes de confusão (todas as abordagens e vistas)
linhas = []
for (cfg, met), p in preds4.items():
    M = confusion_matrix(y4, p.astype(str), labels=ERROS)
    for i, a in enumerate(ERROS):
        for j, b in enumerate(ERROS):
            linhas.append(dict(vista=cfg, abordagem=met, real=a, previsto=b, n=M[i, j]))
pd.DataFrame(linhas).to_csv(os.path.join(RES, "matrizes_confusao_4erros.csv"), index=False)

# 3) regras avaliadas isoladamente (mapa de detectabilidade)
iso = []
for cfg in ORDEM_CFG:
    for var in ["literatura", "calibrada"]:
        dispara = collections.defaultdict(lambda: np.zeros(len(df4), bool))
        for tr, te in folds4:
            m = ClassificadorRegras(cfg, var, ERROS).fit(df4.iloc[tr])
            P = m.pontuacoes(df4.iloc[te])
            for e in ERROS:
                dispara[e][te] = (P[e] > 0).to_numpy()
        for e in ERROS:
            iso.append(dict(vista=cfg, variante="mistas" if var == "literatura" else "calibradas",
                            erro=e, f1=f1_score(y4 == e, dispara[e])))
ISO = pd.DataFrame(iso); ISO.to_csv(os.path.join(RES, "regras_isoladas_4erros.csv"), index=False)

# 4) limiares calibrados com todas as repetições (apenas registro)
lim = []
for cfg in ["frontal", "lateral"]:
    m = ClassificadorRegras(cfg, "calibrada", ERROS).fit(df4)
    for e, (col, t, s, _) in m.lim.items():
        lim.append(dict(vista=cfg, erro=e, medida=col, limiar=t, sentido="acima" if s > 0 else "abaixo"))
pd.DataFrame(lim).to_csv(os.path.join(RES, "limiares_calibrados_4erros.csv"), index=False)

# 5) hiperparâmetros escolhidos em cada dobra
hp = []
for cfg in ORDEM_CFG:
    X = df4[CONFIG[cfg]].to_numpy()
    for nome, (base, grade) in MODELOS.items():
        for k, (tr, te) in enumerate(folds4):
            gs = GridSearchCV(base, grade, scoring="f1_macro", cv=GroupKFold(n_splits=3), n_jobs=-1)
            gs.fit(X[tr], y4[tr], groups=df4["video_id"].iloc[tr])
            hp.append(dict(vista=cfg, modelo=NOME_METODO[nome], dobra=k, grade=str(grade), escolhido=str(gs.best_params_)))
pd.DataFrame(hp).to_csv(os.path.join(RES, "hiperparametros_4erros.csv"), index=False)

# 6) importância por permutação (Random Forest, um erro contra os demais)
TAX = {"profundidade_insuficiente": ["knee_flexion"], "inclinacao_tronco": ["trunk_inclination", "trunk_tibia"],
       "calcanhar_elevado": ["heel_rise"], "valgo_joelho": ["knee_valgus_norm"]}
imp = []
for vista in ["frontal", "lateral"]:
    X = df4[CONFIG[vista]].to_numpy()
    for k, (tr, te) in enumerate(folds4):
        for c in ERROS:
            ytr, yte = (y4[tr] == c), (y4[te] == c)
            if yte.all() or (~yte).all():
                continue
            rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEMENTE, n_jobs=-1).fit(X[tr], ytr)
            r = permutation_importance(rf, X[te], yte, scoring="roc_auc", n_repeats=20, random_state=SEMENTE, n_jobs=-1)
            auc = roc_auc_score(yte, rf.predict_proba(X[te])[:, 1])
            for j, f in enumerate(FEATURES):
                imp.append(dict(vista=vista, erro=c, dobra=k, medida=f, auc_teste=auc, queda_auc=r.importances_mean[j]))
IMP = pd.DataFrame(imp)
IMPm = IMP.groupby(["vista", "erro", "medida"]).agg(media=("queda_auc", "mean"), dp=("queda_auc", "std"),
                                                     auc_teste=("auc_teste", "mean")).reset_index()
IMPm.to_csv(os.path.join(RES, "importancia_permutacao_4erros.csv"), index=False)

# ---------- figuras ----------
ROT = ["Profundidade insuf.", "Inclinação do tronco", "Calcanhar elevado", "Valgo de joelho"]
MET = ["Regras\n(mistas)", "Regras\n(calibradas)", "KNN", "SVM", "RF"]
R4 = pd.DataFrame(linhas_metr := [dict(vista=c, abordagem=m, **{e: f1_score(y4 == e, p.astype(str) == e) for e in ERROS})
                                  for (c, m), p in preds4.items()])
fig, axs = plt.subplots(1, 3, figsize=(20, 5.5))
for ax, cfg, tit in zip(axs, ORDEM_CFG, ["Vista frontal", "Vista lateral", "Vistas combinadas"]):
    M = np.zeros((4, 5))
    for i, e in enumerate(ERROS):
        M[i, 0] = ISO[(ISO.vista == cfg) & (ISO.variante == "mistas") & (ISO.erro == e)].f1.iloc[0]
        M[i, 1] = ISO[(ISO.vista == cfg) & (ISO.variante == "calibradas") & (ISO.erro == e)].f1.iloc[0]
        for j, m in enumerate(["KNN", "SVM", "Random Forest"]):
            M[i, 2 + j] = R4[(R4.vista == cfg) & (R4.abordagem == m)][e].iloc[0]
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(5):
            ax.text(j, i, virgula(M[i, j]), ha="center", va="center", fontsize=13, color="white" if M[i, j] > 0.55 else "black")
    ax.set_xticks(range(5)); ax.set_xticklabels(MET, fontsize=11)
    ax.set_yticks(range(4)); ax.set_yticklabels(ROT if cfg == "frontal" else [], fontsize=13)
    ax.set_title(tit, fontsize=15); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01).set_label("F1")
plt.savefig(os.path.join(FIG, "mapa_detectabilidade_4erros.png"), dpi=200, bbox_inches="tight"); plt.close()

AZUL, CINZA = "#2a6db0", "#b8bec6"
fig, axs = plt.subplots(4, 2, figsize=(11, 8.8), sharex=True)
xmax = max(0.05, IMPm.media.max() * 1.15); xmin = min(0, IMPm.media.min() * 1.1)
for i, c in enumerate(ERROS):
    for j, vista in enumerate(["frontal", "lateral"]):
        ax = axs[i, j]; d = IMPm[(IMPm.vista == vista) & (IMPm.erro == c)].set_index("medida").reindex(FEATURES)
        ax.barh(range(5), d.media, xerr=d.dp, color=[AZUL if f in TAX[c] else CINZA for f in FEATURES], height=0.6,
                error_kw=dict(lw=0.8, capsize=2, ecolor="#555"))
        ax.axvline(0, color="#888", lw=0.8); ax.set_yticks(range(5))
        ax.set_yticklabels([NOMES[f] for f in FEATURES] if j == 0 else [], fontsize=9)
        ax.invert_yaxis(); ax.set_xlim(xmin, xmax)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
        if i == 0:
            ax.set_title(f"Vista {vista}", fontsize=12, fontweight="bold", pad=26)
        if j == 0:
            ax.text(-0.62, 1.08, ROTULO[c], transform=ax.transAxes, fontsize=10, fontweight="bold")
for ax in axs[-1]:
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: virgula(v, 2)))
fig.supxlabel("Importância por permutação (queda média da AUC no teste da dobra; barra = desvio entre dobras)", fontsize=10)
fig.legend(handles=[Patch(color=AZUL, label="medida associada ao erro na taxonomia"), Patch(color=CINZA, label="demais medidas")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.03))
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig(os.path.join(FIG, "importancia_permutacao_4erros.png"), dpi=200, bbox_inches="tight"); plt.close()

R = ["Profundidade\ninsuficiente", "Inclinação\ndo tronco", "Calcanhar\nelevado", "Valgo de\njoelho"]
cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe0f3", "#2a6db0", "#0f3b6e"])
VIS = {"frontal": "Vista frontal", "lateral": "Vista lateral", "combinada": "Vistas combinadas"}
def matrizes(metodos, arq):
    f, axs = plt.subplots(len(metodos), 3, figsize=(14, 4.8 * len(metodos)), squeeze=False)
    for r, met in enumerate(metodos):
        for c, v in enumerate(VIS):
            ax = axs[r, c]; M = confusion_matrix(y4, preds4[(v, met)].astype(str), labels=ERROS); N = M / M.sum(1, keepdims=True)
            ax.imshow(N, cmap=cmap, vmin=0, vmax=1)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=12,
                            color="white" if N[i, j] > 0.55 else "#222", fontweight="bold" if i == j else None)
            ax.set_xticks(range(4)); ax.set_xticklabels(R, fontsize=9, rotation=45, ha="right")
            ax.set_yticks(range(4)); ax.set_yticklabels(R if c == 0 else [], fontsize=9)
            if r == len(metodos) - 1:
                ax.set_xlabel("Classe prevista", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{met}\n\nClasse real", fontsize=10)
            ax.set_title(VIS[v], fontsize=11, fontweight="bold")
            ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 4), minor=True)
            ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
            for s in ax.spines.values():
                s.set_visible(False)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, arq), dpi=200, bbox_inches="tight"); plt.close()
matrizes(["Regras (calibradas)", "Random Forest"], "matrizes_confusao_4erros.png")
matrizes(ORDEM_MET, "matrizes_confusao_4erros_todas.png")
print("Concluído. Resultados em resultados/ e figuras/.")
