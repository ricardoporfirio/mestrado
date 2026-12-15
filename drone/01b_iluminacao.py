"""Etapa 01b — iguala a iluminação entre as fotos do voo (nuvem passando, mudança de exposição).

O mesmo ponto do chão aparece em várias fotos. A diferença de brilho entre elas, banda a banda, é luz e não
pasto. Resolve-se um ganho por foto e por banda (mínimos quadrados robustos sobre todos os pares de fotos que
se sobrepõem) e aplica-se ao ortomosaico. Sombra de morro ou de árvore é fixa no chão e não muda com isso.
Saída: rgb_eq.tif, ms_eq.tif e os ganhos em iluminacao.npz.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import rasterio
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

import config as C
import denso as X
import orto as O
from fotogrametria import dewarp

PASSO = C.ILUMINACAO_PASSO      # m, malha de pontos de comparação


def _amostra(args):
    """Valor médio (~0,3 m) de R, G, B e das bandas MS nos pontos da malha vistos pela foto."""
    arqs, (R, cen), P, intr, dist, tam, Hb = args
    cv2.setNumThreads(1)
    d = np.hypot(P[:, 0] - cen[0], P[:, 1] - cen[1]) / np.maximum(cen[2] - P[:, 2], 1)
    q = np.where(d < .75)[0]
    x, y = O._normalizado(P[q], R, cen)
    u, v = O._distorcer(x, y, X.K_escala(intr, 1), dist)
    ok = (u > 250) & (u < tam[0] - 250) & (v > 250) & (v < tam[1] - 250)
    q, x, y, u, v = q[ok], x[ok], y[ok], u[ok], v[ok]
    if len(q) < 20:
        return q, np.zeros((7, 0), "float32")
    out = []
    im = cv2.GaussianBlur(cv2.imread(arqs["rgb"], cv2.IMREAD_REDUCED_COLOR_4)[..., ::-1].astype("float32"), (0, 0), 3)
    a = cv2.remap(im, (u / 4 - .375).astype("float32")[None], (v / 4 - .375).astype("float32")[None], cv2.INTER_LINEAR)[0]
    out += [a[:, i] for i in range(3)]
    for b in O.BANDAS:
        s, m = O.sinal(arqs[b], 4); w = dewarp(m); H = Hb[b]
        s = cv2.GaussianBlur(s, (0, 0), 2)
        z = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        um, vm = O._distorcer((H[0, 0] * x + H[0, 1] * y + H[0, 2]) / z, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / z,
                              X.K_escala(w[:4], 4), np.array(w[4:9] + [0, 0, 0], float))
        out.append(cv2.remap(s, um.astype("float32")[None], vm.astype("float32")[None], cv2.INTER_LINEAR, borderValue=np.nan)[0])
    return q, np.stack(out).astype("float32")


def resolver(n, pares, d, peso, lam=.02):
    """g que minimiza Σ w (g_i − g_j + d_ij)² + λ Σ g²; IRLS contra pares discrepantes."""
    i, j = pares.T
    w = peso.copy()
    for _ in range(8):
        W = np.concatenate([w, w, -w, -w])
        A = coo_matrix((W, (np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i]))), (n, n)).tocsc()
        A = A + coo_matrix((np.full(n, lam * np.median(peso)), (range(n), range(n))), (n, n)).tocsc()
        b = np.bincount(i, -w * d, n) + np.bincount(j, w * d, n)
        g = spsolve(A, b)
        r = abs(g[i] - g[j] + d)
        w = peso / np.maximum(1, r / (2 * np.median(r) + 1e-4))
    return g, float(np.median(abs(d))), float(np.median(r))


def equalizar(voo, processos):
    sai = C.PROC / voo
    info = json.loads((sai / "voo.json").read_text()); o = info["origem"]
    with rasterio.open(sai / "alturas.tif") as s:
        z, dtm, T = s.read(1) - o[2], s.read(2), s.transform
    area = np.isfinite(dtm); zc = X.preencher(z, np.isfinite(z) & area)
    g = (T.c - o[0], T.f - o[1], z.shape[1], z.shape[0])
    poses, intr, dist, tam = X.cameras(sai / "modelo" / "poses.npz")
    disp = O.disparos(C.FOTOS / voo)
    nomes = sorted(n for n, (R, _) in poses.items() if n in disp and abs(R[2, 2]) > .985)
    arqs = [disp[n] for n in nomes]
    Hb, _ = O.ligar_bandas(arqs, intr, dist, processos)
    k = int(PASSO / X.RES)
    l, c = np.nonzero(area[k // 2::k, k // 2::k]); l, c = l * k + k // 2, c * k + k // 2
    P = np.c_[g[0] + (c + .5) * X.RES, g[1] - (l + .5) * X.RES, zc[l, c]]
    with ProcessPoolExecutor(processos) as ex:
        am = list(ex.map(_amostra, [(a, poses[n], P, intr, dist, tam, Hb) for a, n in zip(arqs, nomes)]))
    N = len(nomes); V = np.full((N, 7, len(P)), np.nan, "float32")
    for i, (q, v) in enumerate(am):
        if v.shape[1]:
            V[i][:, q] = v
    with np.errstate(invalid="ignore", divide="ignore"):
        L = np.log(np.where(V > 0, V, np.nan))
    cen = np.array([poses[n][1][:2] for n in nomes])
    par, D, W = [], [], []
    for i in range(N):
        for j in np.where((np.hypot(*(cen - cen[i]).T) < 30) & (np.arange(N) > i))[0]:
            d = L[i] - L[j]; m = np.isfinite(d).all(0)
            if m.sum() >= 25:
                par.append((i, j)); D.append(np.median(d[:, m], 1)); W.append(np.sqrt(m.sum()))
    par, D, W = np.array(par), np.array(D), np.array(W, float)
    G = np.zeros((N, 7)); antes, depois = [], []
    for b in range(7):
        G[:, b], a_, d_ = resolver(N, par, D[:, b], W); antes.append(a_); depois.append(d_)
    # aplica: cada célula de 0,5 m recebe o ganho da foto que a formou
    zs = cv2.GaussianBlur(cv2.medianBlur(zc.astype("float32"), 5), (0, 0), 1.2)
    nad = [n for n in info_nadir(voo) if n in poses and n in disp]
    idx = O.atribuir(zs, g, poses, nad, intr, dist, tam)
    pos = np.array([nomes.index(n) if n in nomes else -1 for n in nad] + [-1])
    f = np.concatenate([np.exp(G), np.ones((1, 7))]).astype("float32")[np.where(idx >= 0, pos[idx], -1)]
    for nome, faixa, res in (("rgb", slice(0, 3), O.RES_RGB), ("ms", slice(3, 7), O.RES_MS)):
        with rasterio.open(sai / f"{nome}.tif") as s:
            a = s.read(); perfil = s.profile; des = s.descriptions
        q = int(round(.5 / res))
        ganho = np.stack([np.kron(f[..., b], np.ones((q, q), "float32")) for b in range(7)[faixa]])[:, :a.shape[1], :a.shape[2]]
        # vazio (0) continua vazio
        b = np.clip(a * ganho, 1, 255).astype("uint8") * (a.sum(0) > 0) if nome == "rgb" else (a * ganho).astype("float32")
        with rasterio.open(sai / f"{nome}_eq.tif", "w", **perfil) as s:
            s.write(b); [s.set_band_description(i + 1, d) for i, d in enumerate(des)]
    np.savez(sai / "iluminacao.npz", nomes=np.array(nomes), ganho=np.exp(G))
    info["iluminacao"] = dict(pares=len(par), amplitude_ganho=[round(float(v), 2) for v in np.ptp(G, 0)],
                              diferenca_antes_pct=[round(100 * v, 1) for v in antes], diferenca_depois_pct=[round(100 * v, 1) for v in depois])
    (sai / "voo.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info["iluminacao"]


def info_nadir(voo):
    from fotogrametria import ler_xmp
    return [f.name for f in sorted((C.FOTOS / voo).glob("*_D.JPG")) if float(ler_xmp(f)["GimbalPitchDegree"]) < -80]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--voo", action="append"); ap.add_argument("--processos", type=int, default=10)
    ap.add_argument("--pendentes", action="store_true"); ap.add_argument("--refazer", action="store_true"); a = ap.parse_args()
    prontos = [v for v in C.VOOS if (C.PROC / v / "voo.json").exists()]
    if a.pendentes:
        print("\n".join(v for v in prontos if a.refazer or not (C.PROC / v / "ms_eq.tif").exists()))
    else:
        for v in prontos:
            if a.voo and not any(v == x or v.endswith("_" + x) for x in a.voo):
                continue
            if (C.PROC / v / "ms_eq.tif").exists() and not (a.voo or a.refazer):
                continue
            print(v, equalizar(v, a.processos), flush=True)
