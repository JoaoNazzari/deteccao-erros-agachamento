"""Funções do pipeline de avaliação (regras biomecânicas e classificadores).

Extraído do notebook usado no TCC. Requer scikit-learn 1.6.1 para reproduzir
exatamente as mesmas dobras do StratifiedGroupKFold.
"""
import os
N_DOBRAS=5
SEMENTE=42
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.inspection import permutation_importance

FEATURES = ["knee_flexion", "trunk_inclination", "trunk_tibia", "heel_rise", "knee_valgus_norm"]
NOMES = {"knee_flexion": "Ângulo do joelho", "trunk_inclination": "Inclinação do tronco",
         "trunk_tibia": "Ângulo tronco-tíbia", "heel_rise": "Elevação do calcanhar",
         "knee_valgus_norm": "Alinhamento dos joelhos"}
ERROS = ["profundidade_insuficiente", "inclinacao_tronco", "calcanhar_elevado", "valgo_joelho"]
CORRETO = "correto"
CLASSES5 = [CORRETO] + ERROS
ROTULO = {"correto": "Correto", "profundidade_insuficiente": "Profundidade insuficiente",
          "inclinacao_tronco": "Inclinação do tronco", "calcanhar_elevado": "Calcanhar elevado",
          "valgo_joelho": "Valgo de joelho"}
CONFIG = {"frontal": [f + "_F" for f in FEATURES],
          "lateral": [f + "_L" for f in FEATURES],
          "combinada": [f + "_F" for f in FEATURES] + [f + "_L" for f in FEATURES]}
NOME_METODO = {"Regras (literatura)": "Regras (mistas)", "Regras (calibradas)": "Regras (calibradas)",
               "KNN": "KNN", "SVM": "SVM", "RF": "Random Forest"}
ORDEM_MET = ["Regras (mistas)", "Regras (calibradas)", "KNN", "SVM", "Random Forest"]
ORDEM_CFG = ["frontal", "lateral", "combinada"]


def carregar(csv):
    bruto = pd.read_csv(csv)
    larga = bruto.pivot_table(index=["video_id", "rep", "label"], columns="vista", values=FEATURES)
    larga.columns = [f"{f}_{'F' if v == 'frontal' else 'L'}" for f, v in larga.columns]
    return larga.reset_index().dropna().reset_index(drop=True)


REGRAS_ARTIGO = {  # erro: (medida_literatura, limiar_lit, medida_calibrada, sentido)  +1: erro se valor > limiar
    "profundidade_insuficiente": ("knee_flexion", 90.0, "knee_flexion", +1),
    "inclinacao_tronco": ("trunk_tibia", 10.0, "trunk_inclination", +1),
    "calcanhar_elevado": (None, None, "heel_rise", +1),
    "valgo_joelho": (None, None, "knee_valgus_norm", -1),
}
VISTA_DO_ERRO = {"profundidade_insuficiente": "L", "inclinacao_tronco": "L",
                 "calcanhar_elevado": "L", "valgo_joelho": "F"}


def coluna(medida, erro, config):
    if config == "frontal":
        return medida + "_F"
    if config == "lateral":
        return medida + "_L"
    return medida + "_" + VISTA_DO_ERRO[erro]


def calibrar(x, alvo, sentido):
    """Limiar que maximiza a acurácia balanceada de 'alvo' (bool) com a regra sentido*(x - t) > 0."""
    v = np.sort(np.unique(x))
    cand = (v[:-1] + v[1:]) / 2 if len(v) > 1 else v
    melhor, t_best = -1, cand[0]
    for t in cand:
        pred = (sentido * (x - t)) > 0
        tpr = pred[alvo].mean() if alvo.any() else 0
        tnr = (~pred[~alvo]).mean() if (~alvo).any() else 0
        ba = (tpr + tnr) / 2
        if ba > melhor:
            melhor, t_best = ba, t
    return t_best


class ClassificadorRegras:
    def __init__(self, config, variante, classes, regras=REGRAS_ARTIGO):
        self.config, self.variante, self.classes, self.regras = config, variante, classes, regras

    def fit(self, df):
        self.lim = {}
        for erro, (m_lit, t_lit, m_cal, s) in self.regras.items():
            if erro not in self.classes:
                continue
            if self.variante == "literatura" and m_lit is not None:
                col, t = coluna(m_lit, erro, self.config), t_lit
            else:
                col = coluna(m_cal, erro, self.config)
                t = calibrar(df[col].to_numpy(), (df["label"] == erro).to_numpy(), s)
            self.lim[erro] = (col, t, s, df[col].std() + 1e-9)
        return self

    def pontuacoes(self, df):
        return pd.DataFrame({e: s * (df[c] - t) / sd for e, (c, t, s, sd) in self.lim.items()}, index=df.index)

    def predict(self, df):
        P = self.pontuacoes(df)
        pred = P.idxmax(axis=1)
        if CORRETO in self.classes:
            pred[P.max(axis=1) <= 0] = CORRETO
        return pred.to_numpy()


MODELOS = {
    "KNN": (make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [3, 5, 7, 11, 15],
             "kneighborsclassifier__weights": ["uniform", "distance"]}),
    "SVM": (make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
            {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1, 1]}),
    "RF": (RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEMENTE, n_jobs=-1),
           {"max_depth": [None, 5, 10], "min_samples_leaf": [1, 3, 5]}),
}


def dobras(df, n=N_DOBRAS):
    n = min(n, df.groupby("label")["video_id"].nunique().min())
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEMENTE)
    return list(sgkf.split(df, df["label"], groups=df["video_id"]))


def rodar_tarefa(df, classes, com_regras=True, regras=REGRAS_ARTIGO, configs=ORDEM_CFG):
    """Predições fora da dobra (regras + 3 classificadores) e F1 macro de cada dobra."""
    df = df.reset_index(drop=True)
    y = df["label"].to_numpy()
    folds = dobras(df)
    preds, f1_dobra = {}, []
    for config in configs:
        X = df[CONFIG[config]].to_numpy()
        for metodo in (["Regras (literatura)", "Regras (calibradas)"] if com_regras else []) + list(MODELOS):
            p = np.empty(len(df), dtype=object)
            for k, (tr, te) in enumerate(folds):
                if metodo.startswith("Regras"):
                    var = "literatura" if "literatura" in metodo else "calibrada"
                    m = ClassificadorRegras(config, var, classes, regras).fit(df.iloc[tr])
                    p[te] = m.predict(df.iloc[te])
                else:
                    base, grade = MODELOS[metodo]
                    gs = GridSearchCV(base, grade, scoring="f1_macro", cv=GroupKFold(n_splits=3), n_jobs=-1)
                    gs.fit(X[tr], y[tr], groups=df["video_id"].iloc[tr])
                    p[te] = gs.predict(X[te])
                f1_dobra.append(dict(config=config, metodo=NOME_METODO[metodo], dobra=k,
                                     f1=f1_score(y[te], p[te], labels=classes, average="macro", zero_division=0)))
            preds[(config, NOME_METODO[metodo])] = p
    return df, y, preds, pd.DataFrame(f1_dobra), folds


def virgula(x, casas=2):
    return "—" if pd.isna(x) else f"{x:.{casas}f}".replace(".", ",")


def bootstrap_video(df, y, p, classes, B=1000, semente=SEMENTE):
    rng = np.random.default_rng(semente)
    vids = df["video_id"].to_numpy()
    uniq = np.unique(vids)
    idx_por_video = {v: np.flatnonzero(vids == v) for v in uniq}
    # estratificado por classe: sorteia vídeos dentro de cada classe (mantém todas as classes presentes)
    classe_do_video = df.groupby("video_id")["label"].first()
    grupos = [classe_do_video[classe_do_video == c].index.to_numpy() for c in classe_do_video.unique()]
    vals = []
    for _ in range(B):
        idx = np.concatenate([idx_por_video[v] for g in grupos for v in rng.choice(g, len(g), replace=True)])
        vals.append(f1_score(y[idx], p[idx], labels=classes, average="macro", zero_division=0))
    return np.percentile(vals, [2.5, 97.5])


def resumir(nome_tarefa, df, y, preds, fd, classes):
    linhas = []
    for (config, metodo), p in preds.items():
        d = fd[(fd.config == config) & (fd.metodo == metodo)]["f1"]
        lo, hi = bootstrap_video(df, y, p, classes)
        linhas.append(dict(tarefa=nome_tarefa, config=config, metodo=metodo,
                           f1_agregado=f1_score(y, p, labels=classes, average="macro", zero_division=0),
                           f1_media=d.mean(), f1_dp=d.std(ddof=1), f1_min=d.min(), f1_max=d.max(),
                           ic95_inf=lo, ic95_sup=hi))
    return pd.DataFrame(linhas)


