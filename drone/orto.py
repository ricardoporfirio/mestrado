"""Ortomosaicos do voo sobre o DSM: RGB (0,05 m) e bandas G, R, RE, NIR (0,10 m).

Cada ponto do terreno recebe a foto que o vê mais na vertical. As quatro câmeras multiespectrais são
ligadas à câmera RGB por uma homografia fixa por voo (em coordenadas normalizadas, já sem distorção),
medida com pontos homólogos entre as fotos do mesmo disparo.
"""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import rasterio
import warnings
from rasterio.errors import NotGeoreferencedWarning

import denso as X
from fotogrametria import dewarp, ler_xmp

warnings.simplefilter("ignore", NotGeoreferencedWarning)
import config as C

RES_RGB = C.RES_RGB
RES_MS = C.RES_MS
BANDAS = ["G", "R", "RE", "NIR"]
# cada banda é ligada à mais parecida com ela; o NIR direto no RGB quase não tem pontos em comum (contraste invertido)
LIGACAO = {"G": "rgb", "R": "rgb", "RE": "G", "NIR": "RE"}


def disparos(pasta):
    """{nome do JPG: {banda: caminho}} pelo número de sequência: o horário no nome do TIF às vezes difere 1 s."""
    seq = {}
    for f in pasta.glob("DJI_*_MS_*.TIF"):
        p = f.stem.split("_")
        seq.setdefault(p[2], {})[p[4]] = str(f)
    out = {}
    for j in pasta.glob("DJI_*_D.JPG"):
        b = seq.get(j.stem.split("_")[2], {})
        if len(b) == 4:
            out[j.name] = dict(rgb=str(j), **b)
    return out


# ----------------------------------------------------------------- multiespectral
def sinal(caminho, red=1):
    """Sinal relativo DJI (guia do Mavic 3M, eq. 4–9): black level, vinheta, ganho, exposição e irradiância."""
    m = ler_xmp(caminho)
    with rasterio.open(caminho) as s:
        dn = s.read(1).astype("float32")
        bits = int(s.tags(ns="IMAGE_STRUCTURE").get("NBITS", np.dtype(s.dtypes[0]).itemsize * 8))
    if red > 1:                                   # média antes da correção: mesmo resultado, muito mais rápido
        dn = cv2.resize(dn, (dn.shape[1] // red, dn.shape[0] // red), interpolation=cv2.INTER_AREA)
    h, w = dn.shape
    cx, cy = float(m["CalibratedOpticalCenterX"]), float(m["CalibratedOpticalCenterY"])
    r = np.hypot(((np.arange(w, dtype="float32") + .5) * red - cx)[None], ((np.arange(h, dtype="float32") + .5) * red - cy)[:, None])
    v = np.ones_like(r)
    for i, c in enumerate(float(x) for x in m["VignettingData"].split(",")):
        v += c * r ** (i + 1)
    exp = float(m["SensorGain"]) * float(m["ExposureTime"]) / 1e6
    return ((dn - float(m["BlackLevel"])) / 2 ** bits * v / exp
            * float(m.get("SensorGainAdjustment", 1)) / float(m["Irradiance"])), m


def _K(v):
    return np.array([[v[0], 0, v[2] - .5], [0, v[1], v[3] - .5], [0, 0, 1.0]]), np.array(v[4:9] + [0, 0, 0], float)


def _oito(im):
    a, b = np.percentile(im, [1, 99])
    return np.clip((im - a) / max(b - a, 1e-9) * 255, 0, 255).astype("uint8")


def _pontos(arqs, k, canal, intr, dist):
    sift = cv2.SIFT_create(6000, contrastThreshold=.02)
    if k == "rgb":
        im = cv2.imread(arqs["rgb"], cv2.IMREAD_REDUCED_COLOR_2)[..., canal]
        K, d = X.K_escala(intr, 2.0), dist
    else:
        im, m = sinal(arqs[k])
        K, d = _K(dewarp(m))
    kp, de = sift.detectAndCompute(_oito(im), None)
    if de is None or len(kp) < 50:
        return None
    return cv2.undistortPoints(np.float64([p.pt for p in kp])[:, None], K, d)[:, 0], de, K[0, 0]


def _homologos(args):
    """Pontos homólogos de um disparo entre cada banda e a sua referência (coordenadas normalizadas)."""
    arqs, intr, dist = args
    cv2.setNumThreads(1)
    P = {k: _pontos(arqs, k, None, intr, dist) for k in BANDAS}
    P["rgb>G"], P["rgb>R"] = _pontos(arqs, "rgb", 1, intr, dist), _pontos(arqs, "rgb", 2, intr, dist)
    out = {}
    for k, ref in LIGACAO.items():
        a, b = P[f"rgb>{k}"] if ref == "rgb" else P[ref], P[k]
        if a is None or b is None:
            continue
        bons = [m for m, n in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if m.distance < .8 * n.distance]
        if len(bons) < 30:
            continue
        pa, pb = a[0][[m.queryIdx for m in bons]], b[0][[m.trainIdx for m in bons]]
        _, ok = cv2.findHomography(pa, pb, cv2.RANSAC, 2.5 / b[2])
        if ok is not None and ok.sum() >= 25:
            ok = ok.ravel() > 0
            out[k] = (pa[ok], pb[ok], b[2])
    return out


def ligar_bandas(arqs, intr, dist, processos):
    """Homografia normalizada RGB -> banda para o voo (composta pela cadeia) e resíduo mediano de cada elo (px)."""
    am = [arqs[i] for i in np.unique(np.linspace(0, len(arqs) - 1, 14).astype(int))]
    with ProcessPoolExecutor(processos) as ex:
        tudo = list(ex.map(_homologos, [(a, intr, dist) for a in am]))
    H, res = {}, {}
    for k, ref in LIGACAO.items():
        r = [x[k] for x in tudo if k in x]
        if not r:
            raise RuntimeError(f"Sem pontos homólogos para a banda {k}")
        a, b, f = np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r]), r[0][2]
        h, _ = cv2.findHomography(a, b, cv2.RANSAC, 3 / f)
        p = np.c_[a, np.ones(len(a))] @ h.T
        e = np.hypot(*(p[:, :2] / p[:, 2:] - b).T) * f
        H[k] = h if ref == "rgb" else h @ H[ref]
        res[k] = dict(referencia=ref, residuo_px=round(float(np.median(e)), 2), pontos=len(a), fotos=len(r))
    return H, res


# ----------------------------------------------------------------- mosaico
def _normalizado(P, R, C):
    q = (P - C) @ R.T
    return q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]


def _distorcer(x, y, K, d):
    r2 = x * x + y * y
    k1, k2, p1, p2, k3, k4, k5, k6 = d
    a = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
    xd = x * a + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * a + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]


def atribuir(z, grade, poses, nomes, intr, dist, tam):
    """Índice da foto mais vertical para cada célula de 0,5 m (−1 fora de todas)."""
    xmin, ymax, nx, ny = grade
    p = int(round(.5 / X.RES))
    zz = z[p // 2::p, p // 2::p]
    xs = xmin + (np.arange(zz.shape[1]) * p + p // 2 + .5) * X.RES
    ys = ymax - (np.arange(zz.shape[0]) * p + p // 2 + .5) * X.RES
    P = np.stack([*np.meshgrid(xs, ys), zz], -1)
    K = X.K_escala(intr, 1)
    melhor = np.full(zz.shape, np.inf); idx = np.full(zz.shape, -1, int)
    W, H = tam
    for i, n in enumerate(nomes):
        R, C = poses[n]
        ang = np.hypot(P[..., 0] - C[0], P[..., 1] - C[1]) / np.maximum(C[2] - P[..., 2], 1)
        cand = (ang < np.minimum(melhor, 1.0))
        if not cand.any():
            continue
        x, y = _normalizado(P[cand], R, C)
        # margem de 6% porque a câmera multiespectral cobre menos que a RGB nas bordas
        u, v = _distorcer(x, y, K, dist)
        ok = (u > .06 * W) & (u < .94 * W) & (v > .06 * H) & (v < .94 * H)
        l, c = np.nonzero(cand); l, c = l[ok], c[ok]
        melhor[l, c] = ang[l, c]; idx[l, c] = i
    return idx


def _foto(args):
    arqs, RC, Z, mascara, x0, y0, intr, dist, Hb = args
    cv2.setNumThreads(1)
    R, C = RC
    saida = []
    for modo, res in (("rgb", RES_RGB), ("ms", RES_MS)):
        f = int(round(X.RES * 2 / res))               # subpixels por célula de 0,5 m
        h, w = mascara.shape[0] * f, mascara.shape[1] * f
        Zf = cv2.resize(Z, (w, h), interpolation=cv2.INTER_LINEAR)
        xs = x0 + (np.arange(w) + .5) * res; ys = y0 - (np.arange(h) + .5) * res
        P = np.stack([*np.meshgrid(xs, ys), Zf], -1)
        x, y = _normalizado(P, R, C)
        m = cv2.resize(mascara.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        alt = C[2] - float(np.median(Z))
        if modo == "rgb":
            s = max(1, int(round(res / (alt / intr[0]))))
            im = cv2.imread(arqs["rgb"], cv2.IMREAD_COLOR_RGB)
            hh, ww = im.shape[:2]
            im = cv2.resize(im, (ww // s, hh // s), interpolation=cv2.INTER_AREA)
            K = X.K_escala((intr[0], intr[1], intr[2], intr[3]), s)
            u, v = _distorcer(x, y, K, dist)
            a = cv2.remap(im, u.astype("float32"), v.astype("float32"), cv2.INTER_LINEAR)
            saida.append((np.where(m[..., None], a, 0), m))
        else:
            pil = []
            for b in BANDAS:
                im, me = sinal(arqs[b])
                v_ = dewarp(me)
                s = max(1, int(round(res / (alt / v_[0]))))
                hh, ww = im.shape
                im = cv2.resize(im[:hh // s * s, :ww // s * s], (ww // s, hh // s), interpolation=cv2.INTER_AREA)
                Hk = Hb[b]
                q = Hk[2, 0] * x + Hk[2, 1] * y + Hk[2, 2]
                xm, ym = (Hk[0, 0] * x + Hk[0, 1] * y + Hk[0, 2]) / q, (Hk[1, 0] * x + Hk[1, 1] * y + Hk[1, 2]) / q
                Km = X.K_escala(v_[:4], s)
                u, v = _distorcer(xm, ym, Km, np.array(v_[4:9] + [0, 0, 0], float))
                a = cv2.remap(im, u.astype("float32"), v.astype("float32"), cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
                pil.append(np.where(m, a, np.nan).astype("float32"))
            saida.append((np.stack(pil), m))
    return saida


def mosaicos(pasta, rec, nadir, dsm_cheio, area, grade, processos=10):
    """(rgb uint8 [h,w,3], ms float32 [4,h,w], índice da foto, resíduos das bandas)."""
    poses, intr, dist, tam = X.cameras(rec)
    disp = disparos(pasta)
    nomes = [n for n in nadir if n in poses and n in disp]
    bases = [disp[n] for n in nomes]
    Hb, res = ligar_bandas(bases, intr, dist, processos)
    zs = cv2.GaussianBlur(cv2.medianBlur(dsm_cheio.astype("float32"), 5), (0, 0), 1.2)
    idx = atribuir(zs, grade, poses, nomes, intr, dist, tam)
    p = int(round(.5 / X.RES))
    ar = cv2.resize(area.astype("uint8"), idx.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    idx[~ar] = -1
    xmin, ymax, nx, ny = grade
    ny5, nx5 = idx.shape
    fr, fm = int(round(.5 / RES_RGB)), int(round(.5 / RES_MS))
    rgb = np.zeros((ny5 * fr, nx5 * fr, 3), "uint8")
    ms = np.full((4, ny5 * fm, nx5 * fm), np.nan, "float32")
    tarefas, cantos = [], []
    for i in np.unique(idx[idx >= 0]):
        l, c = np.nonzero(idx == i)
        l0, l1, c0, c1 = l.min(), l.max() + 1, c.min(), c.max() + 1
        Z = zs[l0 * p:l1 * p, c0 * p:c1 * p]
        tarefas.append((bases[i], poses[nomes[i]], Z, idx[l0:l1, c0:c1] == i, xmin + c0 * .5, ymax - l0 * .5,
                        intr, dist, Hb))
        cantos.append((l0, l1, c0, c1))
    with ProcessPoolExecutor(processos) as ex:
        for (l0, l1, c0, c1), ((a, m), (b, mm)) in zip(cantos, ex.map(_foto, tarefas)):
            alvo = rgb[l0 * fr:l1 * fr, c0 * fr:c1 * fr]; alvo[m] = a[m]
            alvo = ms[:, l0 * fm:l1 * fm, c0 * fm:c1 * fm]; alvo[:, mm] = b[:, mm]
    return rgb, ms, idx, res, nomes
