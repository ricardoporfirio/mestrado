"""Etapa 03 — mapa do drone (0,10 m) resumido em pixels de 10 × 10 m, na grade do Sentinel-2.

Antes de resumir, mede o deslocamento entre drone (RTK) e satélite: o que maximiza a correlação do NDVI dentro de cada
voo. Cada pixel recebe a % de solo, indesejáveis, desejáveis e vegetação > 1 m vistas pelo drone, e o nível da Tabela 5.4.
"""
import json

import numpy as np
import pandas as pd
import rasterio

import cfg as S
import criterios as R                     # critérios da Tabela 5.4 (pasta drone)

PROC = S.DRONE_PROC
COB_MIN = S.COB_MIN                       # parte do pixel de 10 m que o drone precisa ter mapeado
B = 5                                     # blocos de 0,5 m


def blocos(voo):
    """Somas por bloco de 0,5 m: contagem das 6 classes, R, NIR e n válidos; e as coordenadas dos blocos."""
    with rasterio.open(PROC / voo / "cobertura.tif") as s:
        c = s.read(1); T = s.transform
    with rasterio.open(PROC / voo / "ms_eq.tif") as s:
        r, n = s.read(2), s.read(4)
    h, w = c.shape[0] // B * B, c.shape[1] // B * B
    f = lambda a: a[:h, :w].reshape(h // B, B, w // B, B).sum((1, 3))
    ok = (c > 0) & np.isfinite(r) & np.isfinite(n)
    K = np.stack([f(c == k) for k in range(1, 7)] + [f(np.where(ok, r, 0)), f(np.where(ok, n, 0)), f(ok)]).astype("float64")
    x = T.c + (np.arange(w // B) + .5) * B * .1; y = T.f - (np.arange(h // B) + .5) * B * .1
    X, Y = np.meshgrid(x, y); m = K[:6].sum(0) > 0
    return K[:, m], X[m], Y[m]


def agregar(K, X, Y, dx=0., dy=0.):
    """Soma os blocos nos pixels de 10 m. (dx, dy): deslocamento do satélite em relação ao drone."""
    x0, y1, W, H = S.GRADE
    c, l = np.floor((X + dx - x0) / 10).astype(int), np.floor((y1 - Y - dy) / 10).astype(int)
    u, inv = np.unique(l * W + c, return_inverse=True)
    return u // W, u % W, np.stack([np.bincount(inv, k) for k in K])


def main():
    voos = sorted(p.parent.name for p in PROC.glob("*/cobertura.tif")); D = {v: blocos(v) for v in voos}
    sat = {}
    for e in ("abril", "junjul", "agosto"):
        with rasterio.open(S.DADOS / f"{e}.tif") as s:
            a = s.read([3, 7]); sat[e] = (a[1] - a[0]) / (a[1] + a[0])
    desl = {}
    for e, nd in sat.items():
        melhor = []
        for dx in np.arange(-14, 14.1, 2):
            for dy in np.arange(-14, 14.1, 2):
                p, q = [], []
                for v in voos:
                    l, c, K = agregar(*D[v], dx, dy); ok = (K[8] >= COB_MIN * 1e4) & np.isfinite(nd[l, c])
                    if ok.sum() < 30:
                        continue
                    a = ((K[7] - K[6]) / (K[7] + K[6]))[ok]; b = nd[l, c][ok]; p.append(a - a.mean()); q.append(b - b.mean())
                melhor.append((np.corrcoef(np.concatenate(p), np.concatenate(q))[0, 1], dx, dy))
        r0 = next(m[0] for m in melhor if m[1] == 0 and m[2] == 0); m = max(melhor); desl[e] = dict(dx=float(m[1]), dy=float(m[2]), r=round(float(m[0]), 3), r_sem_ajuste=round(float(r0), 3)); print(e, desl[e])
    # um deslocamento só para todas as datas (o Sentinel-2 é corregistrado entre datas)
    dx, dy = (float(np.mean([desl[e][k] for e in desl])) for k in ("dx", "dy")); print("deslocamento adotado", dx, dy)
    L = []
    for v in voos:
        l, c, K = agregar(*D[v], dx, dy); n = K[:6].sum(0); ok = n >= COB_MIN * 1e4
        l, c, K, n = l[ok], c[ok], K[:, ok], n[ok]; av = K[:4].sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            L.append(pd.DataFrame(dict(voo=v, lin=l, col=c, solo=100 * K[2] / av, indes=100 * K[3] / av, verde=100 * K[0] / av, seca=100 * K[1] / av, duvidosa=100 * K[4] / n, outros=100 * K[5] / n,
                                       solo_tot=100 * K[2] / n, ndvi_drone=(K[7] - K[6]) / (K[7] + K[6]))))
    P = pd.concat(L, ignore_index=True)
    P = P.sort_values("duvidosa").drop_duplicates(["lin", "col"])          # voos vizinhos que se sobrepõem
    P["nivel"] = R.niveis(P.solo, P.indes)["final"]; P.loc[P.duvidosa >= 50, "nivel"] = -1
    P["x"], P["y"] = S.GRADE[0] + (P.col + .5) * 10, S.GRADE[1] - (P.lin + .5) * 10
    # grupos de voos vizinhos: pixels a menos de 100 m ficam no mesmo grupo na validação
    from scipy.spatial import cKDTree
    g = {v: i for i, v in enumerate(voos)}; arv = {v: cKDTree(P.loc[P.voo == v, ["x", "y"]]) for v in voos if (P.voo == v).any()}
    for a in arv:
        for b in arv:
            if a < b and g[a] != g[b] and arv[a].query(arv[b].data)[0].min() < 100:
                k = g[b]; g = {v: (g[a] if i == k else i) for v, i in g.items()}
    P["grupo"] = P.voo.map(g); P.to_csv(S.DADOS / "referencia_10m.csv", index=False)
    (S.DADOS / "deslocamento.json").write_text(json.dumps(dict(por_data=desl, adotado=[dx, dy]), indent=2) + "\n")
    print(len(P), "pixels de 10 m;", P.grupo.nunique(), "grupos de voos;", P.nivel.value_counts().sort_index().to_dict())
    print(P.groupby("grupo").voo.unique().map(lambda v: "+".join(x.split("_")[-1] for x in v)).tolist())


if __name__ == "__main__":
    main()
