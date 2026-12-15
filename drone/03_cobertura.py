"""Etapa 03 — classificador de cobertura e mapa das frações do livro a 0,10 m.

Floresta de árvores extremamente aleatórias (ExtraTrees) treinada com os pontos fotointerpretados do conjunto de treino. O acerto é medido no
conjunto de validação (sorteio simples, nunca usado no treino) e por validação cruzada entre voos.
Depois da classificação, vegetação com altura > 1 m vira "duvidosa", qualquer que seja a classe.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import joblib
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict

import cobertura as K
import config as C

PASTA = C.RAIZ / "dados" / "interpretacao"
MODELO = C.RAIZ / "dados" / "modelo_cobertura.joblib"
CODIGO = {v[0]: k for k, v in K.CLASSES.items()}
# agregação usada pela Tabela 5.4: verde e seca são, ambas, forrageira (plantas desejáveis)
GRUPO = {1: "desejável", 2: "desejável", 3: "solo", 4: "indesejável", 5: "duvidosa", 6: "outros"}


# Escolha por validação cruzada entre voos, só com pontos de treino (RandomForest, ExtraTrees e boosting; cortes de
# 0,25 a 0,45): ExtraTrees com 0,40 teve o melhor equilíbrio para planta indesejável (F1 0,28 -> 0,40) sem perder no solo.
CORTE_INDESEJAVEL = C.CORTE_INDESEJAVEL


def floresta():
    return ExtraTreesClassifier(C.ARVORES, min_samples_leaf=C.FOLHAS_MIN, max_features=C.MAX_ATRIBUTOS, class_weight="balanced", n_jobs=C.PROCESSOS, random_state=0)


def decidir(prob, classes):
    """Classe por pixel: indesejável/árvore se a soma das duas passa do corte; senão a mais provável das outras."""
    classes = np.asarray(classes)
    p45 = prob[classes == 4].sum(0) + prob[classes == 5].sum(0)
    outras = np.isin(classes, [1, 2, 3, 6])
    y = classes[outras][prob[outras].argmax(0)]
    a = np.where(prob[classes == 5].sum(0) > prob[classes == 4].sum(0), 5, 4)
    return np.where(p45 >= CORTE_INDESEJAVEL, a, y)


def _extrair(args):
    voo, P = args
    cv2.setNumThreads(1)
    F, ok, T, *_ = K.preparar(voo)
    c, l = ~T * (P.e.to_numpy(), P.n.to_numpy())
    c, l = np.floor(c).astype(int), np.floor(l).astype(int)
    dentro = (l >= 0) & (l < ok.shape[0]) & (c >= 0) & (c < ok.shape[1])
    P, l, c = P[dentro], l[dentro], c[dentro]
    v = ok[l, c]                                  # pontos na faixa de borda descartada saem
    return pd.concat([P[v].reset_index(drop=True), pd.DataFrame(F[:, l[v], c[v]].T, columns=K.TODOS)], axis=1)


def rotulados(processos=C.PROCESSOS):
    """Pontos rotulados com os atributos lidos dos mosaicos já corrigidos."""
    P = pd.concat([pd.read_csv(PASTA / f"pontos{s}.csv").merge(pd.read_csv(PASTA / f"rotulos{s}.csv"), on="id") for s in ("", "_duvida")
                   if (PASTA / f"rotulos{s}.csv").exists()], ignore_index=True)
    P = P[P.classe != "?"]                        # o intérprete não soube dizer
    with ProcessPoolExecutor(processos) as ex:
        P = pd.concat(list(ex.map(_extrair, [(v, g) for v, g in P.groupby("voo")])), ignore_index=True)
    P["y"] = P.classe.map(CODIGO)
    if P.y.isna().any():
        raise ValueError(f"rótulos desconhecidos: {P.classe[P.y.isna()].unique()}")
    P.to_csv(PASTA / "pontos_atributos.csv", index=False)
    return P


def regra_altura(y, P):
    """Aplica a regra do mapa a pontos: vegetação > 1 m que sobressai do entorno (ou é árvore/arbusto) = duvidosa;
    árvore/arbusto ≤ 1 m = indesejável."""
    y = np.array(y).copy()
    veg = np.isin(y, [1, 2, 4, 5])
    alto = (P.chm_topo.to_numpy() > C.ALTURA_DUVIDOSA) & ((P.cume.to_numpy() > C.SALIENCIA_MIN) | np.isin(y, [4, 5]))
    y[veg & alto] = 5
    y[(y == 5) & ~alto] = 4
    return y


def medir(y, p, nomes):
    m = confusion_matrix(y, p, labels=nomes)
    n = m.sum(); ac = np.trace(m) / n
    ep = 1.96 * np.sqrt(ac * (1 - ac) / n)
    with np.errstate(invalid="ignore", divide="ignore"):
        prod, usu = np.diag(m) / m.sum(1), np.diag(m) / m.sum(0)
    return dict(n=int(n), acerto=round(float(ac), 3), ic95=[round(float(ac - ep), 3), round(float(ac + ep), 3)],
                kappa=round(float(cohen_kappa_score(y, p, labels=nomes)), 3), classes=list(map(str, nomes)),
                matriz_linhas_referencia=m.tolist(), produtor=[None if np.isnan(v) else round(float(v), 3) for v in prod],
                usuario=[None if np.isnan(v) else round(float(v), 3) for v in usu])


def treinar():
    P = rotulados()
    T, V = P[P.conjunto == "treino"], P[P.conjunto == "validacao"]
    rf = floresta().fit(T[K.ATRIBUTOS], T.y)
    joblib.dump(rf, MODELO)
    cv = decidir(cross_val_predict(floresta(), T[K.ATRIBUTOS], T.y, groups=T.voo, cv=GroupKFold(8), method="predict_proba").T, np.unique(T.y))
    g = lambda v: np.array([GRUPO[i] for i in v])
    nomes = ["desejável", "solo", "indesejável", "duvidosa", "outros"]
    # referência: rótulo do intérprete com a altura medida; predição: classificador com a mesma regra
    pv = regra_altura(decidir(rf.predict_proba(V[K.ATRIBUTOS]).T, rf.classes_), V); yv = regra_altura(V.y, V)
    pasto = yv != 5                                # a duvidosa sai da altura medida dos dois lados: não conta como acerto
    sn, sr = (V.ndvi.to_numpy() < C.NDVI_SOLO)[pasto], (yv == 3)[pasto]; sm = (pv == 3)[pasto]
    f = lambda p: dict(acha_pct=round(100 * float((p & sr).sum() / sr.sum()), 1), certo_quando_diz_pct=round(100 * float((p & sr).sum() / max(p.sum(), 1)), 1),
                       area_dita_pct=round(100 * float(p.mean()), 1))
    out = dict(solo_modelo_novo=f(sm), solo_regra_ndvi_03=f(sn), solo_referencia_pct=round(100 * float(sr.mean()), 1),
               acerto_sem_duvidosa=medir(g(yv[pasto]), g(pv[pasto]), [n for n in nomes if n != "duvidosa"]),
               pontos_treino=len(T), pontos_validacao=len(V),
               validacao_independente=medir(g(yv), g(pv), nomes),
               validacao_cruzada_por_voo=medir(g(regra_altura(T.y, T)), g(regra_altura(cv, T)), nomes),
               composicao_validacao_referencia_pct={n: round(100 * float((g(yv) == n).mean()), 1) for n in nomes},
               composicao_validacao_mapa_pct={n: round(100 * float((g(pv) == n).mean()), 1) for n in nomes},
               importancia={k: round(float(v), 3) for k, v in sorted(zip(K.ATRIBUTOS, rf.feature_importances_), key=lambda t: -t[1])})
    (C.RES / "tabelas").mkdir(parents=True, exist_ok=True)
    (C.RES / "tabelas" / "validacao_cobertura.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    return out


def classificar(voo):
    cv2.setNumThreads(1)
    rf = joblib.load(MODELO); rf.n_jobs = 1
    F, ok, T, (chm, topo, _, cume), _ = K.preparar(voo)
    h, w = ok.shape
    prob = np.zeros((len(rf.classes_), h, w), "float32")
    l, c = np.nonzero(ok)
    for i in range(0, len(l), 400_000):
        s = slice(i, i + 400_000)
        prob[:, l[s], c[s]] = rf.predict_proba(pd.DataFrame(F[:, l[s], c[s]].T, columns=K.TODOS)[K.ATRIBUTOS]).T
    prob = np.stack([cv2.blur(p, (3, 3)) for p in prob])               # suaviza o sal-e-pimenta (0,3 m)
    y = np.where(ok, decidir(prob, rf.classes_), 0).astype("uint8")
    # vegetação > 1 m: manchas de pelo menos AREA_MIN_DUVIDOSA, na grade de 0,25 m
    lenhosa = cv2.resize(np.isin(y, [4, 5]).astype("float32"), topo.shape[::-1], interpolation=cv2.INTER_AREA) > .5
    alto = (np.nan_to_num(topo, nan=0) > C.ALTURA_DUVIDOSA) & ((np.nan_to_num(cume, nan=0) > C.SALIENCIA_MIN) | lenhosa)
    # na beira de barranco o classificador também se confunde com a altura: exige saliência mínima de 0,3 m em mancha comprida
    alto &= np.nan_to_num(cume, nan=0) > .3
    area = np.isfinite(chm)
    r, k = ndi.label(alto, np.ones((3, 3)))
    if k:
        tam = np.bincount(r.ravel()); tam[0] = 0
        alto = tam[r] >= C.AREA_MIN_DUVIDOSA / .0625
    buraco = ndi.binary_fill_holes(alto) & ~alto                       # miolo de copa grande tomado por terreno
    r, k = ndi.label(buraco)
    if k:
        tam = np.bincount(r.ravel()); tam[0] = 0
        alto |= buraco & (tam[r] <= 20 / .0625)
    alto = cv2.resize(alto.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    # copa sem correspondência estéreo: "árvore" até 1 m de uma mancha alta ou sem altura medida; e a borda da copa (0,6 m)
    semz = cv2.resize((~area).astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    dist = ndi.distance_transform_edt(~alto)
    veg = np.isin(y, [1, 2, 4, 5])
    duv = (veg & alto) | ((y == 5) & ((dist <= 10) | semz)) | ((y == 4) & (dist <= 6)) | ((y == 6) & alto)
    y[(y == 5) & ~duv] = 4                                             # arbusto baixo: planta indesejável
    y[duv] = 5
    with rasterio.open(C.PROC / voo / "cobertura.tif", "w", driver="GTiff", height=h, width=w, count=1, dtype="uint8",
                       crs=f"EPSG:{C.EPSG}", transform=T, nodata=0, compress="deflate", tiled=True) as s:
        s.write(y, 1)
        s.write_colormap(1, {0: (0, 0, 0, 0), **{k: (*(int(v[i:i + 2], 16) for i in (1, 3, 5)), 255) for k, v in C.CORES_COBERTURA.items()}})
        s.update_tags(**{f"classe_{k}": v[2] for k, v in K.CLASSES.items()})
    n = np.bincount(y[y > 0], minlength=7)[1:]
    return voo, (100 * n / n.sum()).round(1).tolist()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--processos", type=int, default=5)
    ap.add_argument("--so-treino", action="store_true"); a = ap.parse_args()
    r = treinar()
    print(json.dumps({k: v for k, v in r.items() if k != "importancia"}, ensure_ascii=False))
    if a.so_treino:
        return
    with ProcessPoolExecutor(a.processos) as ex:
        for voo, n in ex.map(classificar, [v for v in C.VOOS if (C.PROC / v / "voo.json").exists()]):
            print(voo, dict(zip("VPSIAO", n)), flush=True)


if __name__ == "__main__":
    main()
