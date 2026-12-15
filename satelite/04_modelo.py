"""Etapa 04 — modelo do satélite treinado com o drone: validação em voos não vistos e mapa da região.

Alvo: % de solo descoberto no pixel de 10 m, medida pelo drone. O nível sai da linha "solo descoberto" da Tabela 5.4.
Validação: deixa um grupo de voos de fora por vez (voos a menos de 100 m ficam no mesmo grupo).
Comparações: regra antiga da fase 2 (NDVI_SOLO e NDVI_BOM da configuração) e NDVI sozinho calibrado com o drone.
"""
import json
import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.neighbors import NearestNeighbors

import atributos as A
import cfg as S
from criterios_nivel import nivel

warnings.simplefilter("ignore")
from criterios_nivel import NIVEIS as NIV
CAMPO = S.CLASSE_PASTO                      # valor de campo/pastagem no MAPA_PASTO
FORA = S.CD.N_NIVEIS + 1                    # código, no mapa de níveis, dos pixels diferentes do que o drone mostrou


def modelo():
    return ExtraTreesRegressor(S.ARVORES, min_samples_leaf=S.FOLHAS_MIN, max_features=S.MAX_ATRIBUTOS, n_jobs=S.PROCESSOS, random_state=0)


def medir(y, p):
    # "forte" = o nível mais grave da configuração (solo acima do último limite de LIM_SOLO)
    p = np.clip(p, 0, 100); f, q = y > S.CD.LIM_SOLO[-1], p > S.CD.LIM_SOLO[-1]; tp = (f & q).sum(); a, b = nivel(y), nivel(p)
    m = confusion_matrix(a, b, labels=range(S.CD.N_NIVEIS))
    return dict(n=len(y), r2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), rmse=np.sqrt(((y - p) ** 2).mean()), vies=(p - y).mean(),
                forte_acha=tp / f.sum(), forte_certo=tp / max(q.sum(), 1), forte_f1=2 * tp / (f.sum() + q.sum()), acerto_nivel=(a == b).mean(),
                kappa_quadratico=cohen_kappa_score(a, b, weights="quadratic"), matriz=m.tolist())


def gravar(nome, a, nodata, tipo, cores=None, **tags):
    with rasterio.open(S.RES / "geotiff" / nome, "w", driver="GTiff", width=S.GRADE[2], height=S.GRADE[3], count=1, dtype=tipo, crs=f"EPSG:{S.EPSG}",
                       transform=from_origin(S.GRADE[0], S.GRADE[1], 10, 10), nodata=nodata, compress="deflate", tiled=True) as s:
        s.write(a.astype(tipo), 1); s.update_tags(**tags)
        if cores:
            s.write_colormap(1, {0: (0, 0, 0, 0), **{k: (*(int(c[i:i + 2], 16) for i in (1, 3, 5)), 255) for k, c in cores.items()}})


def main():
    for d in ("geotiff", "tabelas", "mapas"):
        (S.RES / d).mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(S.DADOS / "referencia_10m.csv"); P = P[P.nivel >= 0].reset_index(drop=True)
    F = A.pilha(); X = pd.DataFrame({k: v[P.lin, P.col] for k, v in F.items()})
    fora = [a for a in S.ATRIBUTOS if a not in {c.split("_", 1)[1] for c in X}]
    if fora:
        raise ValueError(f"ATRIBUTOS_SATELITE tem nomes desconhecidos: {fora}")
    c3 = [c for c in X if c.split("_", 1)[1] in S.ATRIBUTOS]; c2 = [c for c in c3 if not c.startswith("junjul")]; y, g = P.solo.to_numpy(), P.grupo.to_numpy()
    t3 = np.isfinite(X).all(axis=1).to_numpy(); cv = LeaveOneGroupOut()
    P["sat3"] = np.nan; P.loc[t3, "sat3"] = cross_val_predict(modelo(), X.loc[t3, c3], y[t3], groups=g[t3], cv=cv)
    P["sat2"] = cross_val_predict(modelo(), X[c2], y, groups=g, cv=cv)
    P["satelite"] = P.sat3.fillna(P.sat2)                # sem cena limpa em jun–jul: usa só abril e agosto
    nd = X.junjul_NDVI.to_numpy(); P["ndvi_junjul"] = nd
    P["regra_antiga"] = np.where(np.isnan(nd), np.nan, np.where(nd < S.NDVI_SOLO, 100., np.where(nd <= S.NDVI_BOM, 25., 0.)))
    P["ndvi_calibrado"] = np.nan
    for a, b in cv.split(y[t3], y[t3], g[t3]):
        P.loc[np.where(t3)[0][b], "ndvi_calibrado"] = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(nd[t3][a], y[t3][a]).predict(nd[t3][b])
    V = {n: medir(y[t3], P.loc[t3, c].to_numpy()) for n, c in (("regra_antiga_ndvi", "regra_antiga"), ("ndvi_calibrado_drone", "ndvi_calibrado"), ("modelo_drone_satelite", "sat3"))}
    V["modelo_todos_os_pixels"] = medir(y, P.satelite.to_numpy()); V["sem_jun_jul"] = medir(y, P.sat2.to_numpy())
    v = P.groupby("voo").agg(drone=("solo", "mean"), satelite=("satelite", "mean"), pixels=("solo", "size")); v.round(2).to_csv(S.RES / "tabelas" / "solo_por_voo.csv")
    V["por_voo"] = dict(rmse=float(np.sqrt(((v.drone - v.satelite) ** 2).mean())), maior_erro=float(abs(v.drone - v.satelite).max()), voo_maior_erro=str(abs(v.drone - v.satelite).idxmax()).split("_")[-1],
                        mesmo_nivel=int((nivel(v.drone) == nivel(v.satelite)).sum()), voos=len(v))
    # ganho sobre o NDVI calibrado: reamostragem dos grupos de voos
    rng = np.random.default_rng(0); gs = np.unique(g[t3]); Q = P[t3]; partes = {k: Q[Q.grupo == k] for k in gs}; gan = []
    for _ in range(2000):
        q = pd.concat([partes[k] for k in rng.choice(gs, len(gs))]); e = lambda c: 1 - ((q.solo - q[c]) ** 2).sum() / ((q.solo - q.solo.mean()) ** 2).sum(); gan.append(e("sat3") - e("ndvi_calibrado"))
    V["ganho_r2_sobre_ndvi_calibrado"] = dict(ic95=[float(x) for x in np.percentile(gan, [2.5, 97.5])])
    P.round(3).to_csv(S.RES / "tabelas" / "pixels_validacao.csv", index=False)

    # modelo final com todos os voos, aplicado à região
    m3, m2 = modelo().fit(X.loc[t3, c3], y[t3]), modelo().fit(X[c2], y)
    G3 = np.stack([F[c].ravel() for c in c3], 1); G2 = np.stack([F[c].ravel() for c in c2], 1)
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    with rasterio.open(S.MAPA_PASTO) as s, WarpedVRT(s, crs=f"EPSG:{S.EPSG}", transform=from_origin(S.GRADE[0], S.GRADE[1], 10, 10), width=S.GRADE[2],
                                                     height=S.GRADE[3], resampling=Resampling.nearest) as v:
        campo = v.read(1).ravel() == CAMPO
    # o WorldCover é de 2021 e marca como campo parte da margem da represa: tira o que está com água em abril ou agosto
    agua = np.zeros(len(campo), bool)
    for e in ("abril", "agosto"):
        agua |= (F[f"{e}_B03"] > F[f"{e}_B08"]).ravel() | (F[f"{e}_NDVI"] < S.AGUA_NDVI).ravel()
    from scipy import ndimage as ndi
    agua = ndi.binary_dilation(ndi.binary_opening(agua.reshape(S.GRADE[3], S.GRADE[2]), iterations=1), iterations=3).ravel(); campo &= ~agua
    b3 = campo & np.isfinite(G3).all(1); b2 = campo & ~b3 & np.isfinite(G2).all(1); solo = np.full(len(campo), np.nan, "float32")
    solo[b3] = m3.predict(pd.DataFrame(G3[b3], columns=c3)); solo[b2] = m2.predict(pd.DataFrame(G2[b2], columns=c2))
    # área de aplicabilidade (Meyer e Pebesma, 2021): distância ao ponto de treino mais próximo, em atributos ponderados pela importância
    mu, sd, w = X[c2].mean().to_numpy(), X[c2].std().to_numpy(), m2.feature_importances_; Z = lambda a: (a - mu) / sd * w
    tr = Z(X[c2].to_numpy()); med = np.mean(np.linalg.norm(tr[rng.choice(len(tr), 1500)] - tr[rng.choice(len(tr), 1500)], axis=1)); d = np.zeros(len(tr))
    for a, b in cv.split(tr, y, g):
        d[b] = NearestNeighbors(n_neighbors=1).fit(tr[a]).kneighbors(tr[b])[0][:, 0]
    d /= med; q1, q3 = np.percentile(d, [25, 75]); lim = min(d.max(), q3 + 1.5 * (q3 - q1)); al = b3 | b2; di = np.full(len(campo), np.nan)
    di[al] = NearestNeighbors(n_neighbors=1, n_jobs=S.PROCESSOS).fit(tr).kneighbors(Z(G2[al]))[0][:, 0] / med; fora = di > lim
    sh = (S.GRADE[3], S.GRADE[2]); nv = np.where(np.isfinite(solo), nivel(np.nan_to_num(solo)) + 1, 0); nv = np.where(al & fora, FORA, nv); ha = lambda k: float(k.sum()) / 100
    CD = S.CD
    gravar("solo_descoberto_pct_10m.tif", np.where(np.isfinite(solo), solo, -1).reshape(sh), -1, "float32", unidade="% de solo descoberto estimada no Sentinel-2")
    gravar("nivel_solo_descoberto_10m.tif", nv.reshape(sh), 0, "uint8", {**{i + 1: c for i, c in enumerate(CD.CORES_NIVEL)}, FORA: "#5b666d"}, **{f"classe_{i + 1}": n for i, n in enumerate(NIV)},
           **{f"classe_{FORA}": "Fora do que o drone mostrou (sem classificação)"})
    gravar("fora_do_dominio_10m.tif", np.where(al, 1 + fora, 0).reshape(sh), 0, "uint8", {1: "#d9d9d9", 2: "#444444"}, classe_1="parecido com o que o drone mostrou", classe_2="diferente: estimativa sem apoio")
    V["regiao"] = dict(pasto_ha=ha(al), por_nivel_ha={n: ha(nv == i + 1) for i, n in enumerate(NIV)}, solo_medio_pct=float(np.nanmean(solo[al & ~fora])), fora_do_dominio_ha=ha(al & fora), fora_do_dominio_pct=100 * float(fora[al].mean()), so_abril_agosto_pct=100 * float(b2.sum() / al.sum()),
                       drone_ha=len(P) / 100)
    V["variaveis_mais_usadas"] = {c: round(float(i), 3) for c, i in sorted(zip(c3, m3.feature_importances_), key=lambda t: -t[1])[:10]}
    (S.RES / "tabelas" / "validacao.json").write_text(json.dumps(V, ensure_ascii=False, indent=2, default=float) + "\n")
    for k in ("regra_antiga_ndvi", "ndvi_calibrado_drone", "modelo_drone_satelite", "modelo_todos_os_pixels", "sem_jun_jul"):
        print(k, {a: round(float(b), 2) for a, b in V[k].items() if a != "matriz"})
    for k in ("por_voo", "ganho_r2_sobre_ndvi_calibrado", "regiao", "variaveis_mais_usadas"):
        print(k, V[k])
    print(np.array(V["modelo_todos_os_pixels"]["matriz"]))


if __name__ == "__main__":
    main()
