"""Nuvem densa -> modelo de superfície (DSM), terreno (DTM) e altura da vegetação (CHM).

Estéreo semi-global (OpenCV SGBM) entre fotos a nadir vizinhas, retificadas pelas poses do SfM.
Cada par gera uma grade de altitudes; o DSM é a mediana entre pares, célula a célula.
O DTM vem de filtro morfológico progressivo sobre a superfície sem a tendência da encosta.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import config as C

RES = C.RES_ALTURA                # m, grade do DSM/DTM/CHM
GSD_ESTEREO = C.GSD_ESTEREO       # m, resolução das fotos reduzidas no estéreo (a redução depende da altura de voo)
BASE_ALTURA = C.BASE_ALTURA       # razão base/altura procurada (faixa aceita: 0,15 a 0,5)
PARES_POR_FOTO = C.PARES_POR_FOTO # um ao longo e um através da linha de voo: ~20 pares por célula
MIN_PARES = C.MIN_PARES           # pares mínimos por célula do DSM


def cameras(rec):
    """{foto: (R mundo->câmera, centro)} e (K, distorção) na convenção OpenCV (pixel 0 no centro).
    rec: reconstrução do pycolmap ou caminho do poses.npz gravado na etapa 01."""
    if isinstance(rec, (str, Path)):
        with np.load(rec) as d:
            return ({str(n): (R, c) for n, R, c in zip(d["nomes"], d["R"], d["C"])}, tuple(map(float, d["intr"])),
                    d["dist"], tuple(map(int, d["tam"])))
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = cam.params[:4]
    d = np.zeros(8)                          # k1 k2 p1 p2 k3 k4 k5 k6 (mesma ordem do OpenCV)
    d[:len(cam.params) - 4] = cam.params[4:]
    poses = {}
    for im in rec.images.values():
        if im.has_pose:
            T = im.cam_from_world()
            poses[im.name] = (T.rotation.matrix(), im.projection_center())
    return poses, (fx, fy, cx, cy), d, (cam.width, cam.height)


def K_escala(intr, s):
    fx, fy, cx, cy = intr
    return np.array([[fx / s, 0, cx / s - .5], [0, fy / s, cy / s - .5], [0, 0, 1.0]])


def altura_voo(C, xyz):
    """Altura de cada foto sobre a superfície (pontos esparsos num raio de 15 m)."""
    from scipy.spatial import cKDTree
    t = cKDTree(xyz[:, :2])
    out = np.full(len(C), np.nan)
    for i, c in enumerate(C):
        k = t.query_ball_point(c[:2], 15)
        if len(k) >= 10:
            out[i] = c[2] - np.median(xyz[k, 2])
    return np.where(np.isfinite(out), out, np.nanmedian(out))


def guardar_poses(rec, destino):
    p, intr, dist, tam = cameras(rec)
    n = sorted(p)
    np.savez(destino, nomes=np.array(n), R=np.stack([p[k][0] for k in n]), C=np.stack([p[k][1] for k in n]),
             intr=np.array(intr), dist=dist, tam=np.array(tam))


def escolher_pares(poses, nadir, xyz):
    nomes = sorted(nadir)
    C = np.array([poses[n][1] for n in nomes])
    H = altura_voo(C, xyz)
    pares = set()
    for i in range(len(nomes)):
        d = C - C[i]
        dist = np.hypot(d[:, 0], d[:, 1])
        Hm = (H + H[i]) / 2
        bh = dist / Hm
        incl = abs(d[:, 2]) / np.maximum(dist, .1)       # desnível do par: muito inclinado, a retificação estica
        ok = np.where((bh >= .15) & (bh <= .5) & (incl < .5) & (np.maximum(H, H[i]) / np.minimum(H, H[i]) < 1.35))[0]
        custo = abs(bh - BASE_ALTURA) + .3 * incl
        if not len(ok):
            continue
        # espalha as direções: em cada setor, o vizinho com base/altura mais próxima da procurada
        ang = np.degrees(np.arctan2(d[ok, 1], d[ok, 0])) % 180
        usados = 0
        for q in range(PARES_POR_FOTO):
            sel = ok[(ang >= q * 180 / PARES_POR_FOTO) & (ang < (q + 1) * 180 / PARES_POR_FOTO)]
            if len(sel):
                j = sel[np.argmin(custo[sel])]
                pares.add((min(i, j), max(i, j)))
                usados += 1
        if usados < PARES_POR_FOTO:
            for j in ok[np.argsort(custo[ok])][:PARES_POR_FOTO]:
                pares.add((min(i, j), max(i, j)))
    return [(nomes[a], nomes[b], (H[a] + H[b]) / 2) for a, b in sorted(pares)]


def _ler(caminho, s):
    im = cv2.imread(str(caminho), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    h, w = im.shape
    return cv2.resize(im, (int(round(w * 2 / s)), int(round(h * 2 / s))), interpolation=cv2.INTER_AREA)


def _par(args):
    pasta, a, b, Pa, Pb, intr, dist, zs, grade, ESCALA = args
    cv2.setNumThreads(1)
    (Ra, Ca), (Rb, Cb) = Pa, Pb
    K = K_escala(intr, ESCALA)
    f = K[0, 0]
    B = np.linalg.norm(Cb - Ca)
    e1 = (Cb - Ca) / B
    z = Ra[2] + Rb[2]
    e2 = np.cross(z, e1); e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    Rr = np.stack([e1, e2, e3])
    ia, ib = _ler(pasta / a, ESCALA), _ler(pasta / b, ESCALA)
    h, w = ia.shape
    borda = np.array([[0, 0], [w / 2, 0], [w, 0], [w, h / 2], [w, h], [w / 2, h], [0, h], [0, h / 2]], float)

    def caixa(R):
        n = cv2.undistortPoints(borda.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        v = np.c_[n, np.ones(len(n))] @ (Rr @ R.T).T
        p = f * v[:, :2] / v[:, 2:]
        return p.min(0), p.max(0)
    (a0, a1), (b0, b1) = caixa(Ra), caixa(Rb)
    zmin, zmax = zs                                # profundidades possíveis no eixo e3
    dmin, dmax = f * B / zmax, f * B / zmin
    nd = int(np.ceil((dmax - dmin) / 16) * 16)
    if nd <= 0 or nd > 512:
        return None
    y0, y1 = max(a0[1], b0[1]), min(a1[1], b1[1])
    x0, x1 = max(a0[0], b0[0] + dmin), min(a1[0], b1[0] + dmax)
    # janela limitada ao redor do eixo óptico: longe dele a retificação só estica a borda da foto
    ox, oy = f * np.mean([(Rr @ R[2])[:2] / (Rr @ R[2])[2] for R in (Ra, Rb)], axis=0)
    x0, x1 = max(x0, ox - .75 * w), min(x1, ox + .75 * w)
    y0, y1 = max(y0, oy - .75 * w), min(y1, oy + .75 * w)
    W, H = int(x1 - x0), int(y1 - y0)
    if W < nd + 100 or H < 100:
        return None
    KA = np.array([[f, 0, -x0], [0, f, -y0], [0, 0, 1.0]])
    KB = np.array([[f, 0, -(x0 - dmin)], [0, f, -y0], [0, 0, 1.0]])
    ma = cv2.initUndistortRectifyMap(K, dist, Rr @ Ra.T, KA, (W, H), cv2.CV_32FC1)
    mb = cv2.initUndistortRectifyMap(K, dist, Rr @ Rb.T, KB, (W, H), cv2.CV_32FC1)
    # faixa extra à esquerda para o SGBM ter todas as disparidades
    A = cv2.copyMakeBorder(cv2.remap(ia, *ma, cv2.INTER_LINEAR), 0, 0, nd, 0, cv2.BORDER_CONSTANT)
    Bm = cv2.copyMakeBorder(cv2.remap(ib, *mb, cv2.INTER_LINEAR), 0, 0, nd, 0, cv2.BORDER_CONSTANT)
    win = 5
    sg = cv2.StereoSGBM_create(0, nd, win, 8 * win * win, 32 * win * win, 1, 31, 8, 100, 2,
                               cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = sg.compute(A, Bm)[:, nd:].astype("float32") / 16
    ok = (d > 0) & (A[:, nd:] > 0)
    v, u = np.nonzero(ok)
    D = d[v, u] + dmin
    Z = f * B / D
    X = (u + x0) * Z / f
    Y = (v + y0) * Z / f
    P = np.c_[X, Y, Z] @ Rr + Ca
    xmin, ymax, nx, ny = grade
    c = np.floor((P[:, 0] - xmin) / RES).astype(int)
    l = np.floor((ymax - P[:, 1]) / RES).astype(int)
    dentro = (c >= 0) & (c < nx) & (l >= 0) & (l < ny)
    if dentro.sum() < 1000:
        return None
    idx = l[dentro] * nx + c[dentro]
    z = P[dentro, 2]
    u_, inv, cont = np.unique(idx, return_inverse=True, return_counts=True)
    med = np.bincount(inv, z) / cont
    m = cont >= 4
    return u_[m].astype("int32"), med[m].astype("float32")


def dsm(rec, pasta, nadir, grade, processos=10):
    """DSM por mediana entre pares; devolve (dsm, topo, nº de pares, dispersão MAD, tarefas) na grade.

    topo = percentil 80 entre pares: em copa rala parte dos pares enxerga o chão e a mediana some com a
    árvore; o topo a mantém. No pasto baixo os dois diferem poucos centímetros."""
    poses, intr, dist, _ = cameras(rec)
    nadir = [n for n in nadir if n in poses]
    xyz = np.array([p.xyz for p in rec.points3D.values() if p.error < 2 and p.track.length() >= 3])
    pares = escolher_pares(poses, nadir, xyz)
    tarefas = []
    for a, b, alt in pares:
        C = (poses[a][1] + poses[b][1]) / 2
        e1 = (poses[b][1] - poses[a][1]); e1 /= np.linalg.norm(e1)
        z = poses[a][0][2] + poses[b][0][2]
        e2 = np.cross(z, e1); e2 /= np.linalg.norm(e2)
        e3 = np.cross(e1, e2)
        perto = np.hypot(*(xyz[:, :2] - C[:2]).T) < .85 * alt
        if perto.sum() < 50:
            continue
        zz = (xyz[perto] - poses[a][1]) @ e3
        z0, z1 = np.percentile(zz, [.5, 99.5])
        tarefas.append((pasta, a, b, poses[a], poses[b], intr, dist, (max(.45 * alt, z0 - .14 * alt), z1 + .06 * alt), grade,
                        float(np.clip(GSD_ESTEREO * intr[0] / alt, 2, 6))))
    xmin, ymax, nx, ny = grade
    ids, zs = [], []
    with ProcessPoolExecutor(processos) as ex:
        for r in ex.map(_par, tarefas, chunksize=4):
            if r is not None:
                ids.append(r[0]); zs.append(r[1])
    i = np.concatenate(ids); z = np.concatenate(zs)
    o = np.lexsort((z, i)); i, z = i[o], z[o]
    u, ini, n = np.unique(i, return_index=True, return_counts=True)
    med = (z[ini + (n - 1) // 2] + z[ini + n // 2]) / 2
    desvio = abs(z - np.repeat(med, n))
    o = np.lexsort((desvio, i)); mad = desvio[o][ini + n // 2]
    topo = z[ini + np.minimum(np.ceil(.8 * (n - 1)).astype(int), n - 1)]      # percentil 80 entre pares
    out = np.full(nx * ny, np.nan, "float32"); cnt = np.zeros(nx * ny, "uint16"); disp = out.copy(); alto = out.copy()
    ok = n >= MIN_PARES
    out[u[ok]] = med[ok]; cnt[u] = n; disp[u[ok]] = 1.4826 * mad[ok]; alto[u[ok]] = topo[ok]
    return out.reshape(ny, nx), alto.reshape(ny, nx), cnt.reshape(ny, nx), disp.reshape(ny, nx), len(tarefas)


# ----------------------------------------------------------------- terreno
def preencher(a, ok):
    """Preenche falhas por interpolação linear suave a partir dos pixels válidos (pirâmide normalizada)."""
    if ok.all():
        return a.copy()
    v = np.where(ok, a, 0).astype("float64"); w = ok.astype("float64")
    out = np.where(ok, a, np.nan).astype("float64")
    s = 1.0
    while np.isnan(out).any() and s < 600:
        num, den = ndi.gaussian_filter(v, s), ndi.gaussian_filter(w, s)
        novo = np.isnan(out) & (den > 1e-3)
        out[novo] = num[novo] / den[novo]
        s *= 1.7
    return np.where(np.isnan(out), np.nanmean(a[ok]), out)


def _reg_linear(z, w, sigma):
    """Regressão linear local ponderada (gaussiana): plano ajustado em cada pixel. Sem viés em encosta
    nem em borda, ao contrário da média local. Devolve (superfície, suporte)."""
    g = lambda a: cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    h, l = z.shape
    y, x = np.mgrid[0:h, 0:l].astype("float64") / sigma
    # origem no centro para estabilidade numérica
    x -= x.mean(); y -= y.mean()
    z0 = float((w * z).sum() / max(w.sum(), 1e-9))
    zc = z - z0
    S = g(w); Sx, Sy, Sz = g(w * x), g(w * y), g(w * zc)
    Sxx, Sxy, Syy = g(w * x * x), g(w * x * y), g(w * y * y)
    Sxz, Syz = g(w * x * zc), g(w * y * zc)
    s = np.maximum(S, 1e-12)
    mx, my, mz = Sx / s, Sy / s, Sz / s
    cxx, cyy, cxy = Sxx / s - mx * mx + 1e-3, Syy / s - my * my + 1e-3, Sxy / s - mx * my
    cxz, cyz = Sxz / s - mx * mz, Syz / s - my * mz
    det = np.maximum(cxx * cyy - cxy * cxy, 1e-9)
    bx, by = (cxz * cyy - cyz * cxy) / det, (cyz * cxx - cxz * cxy) / det
    return z0 + mz + bx * (x - mx) + by * (y - my), S


def terreno(z, valido, mad, solo=None):
    """DTM por regressão local robusta, do grosso ao fino. Vegetação só desvia para cima, por isso o que
    fica acima da superfície perde peso. Trabalha a 1 m com o percentil 20 de cada bloco (desconta
    touceiras). Copas são reconhecidas pela aspereza fina e pela dispersão entre pares: encosta e talude são
    lisos, copa não é; assim um barranco volta a ser terreno quando a escala diminui, e uma copa não.

    solo: máscara opcional (mesma grade) de solo exposto seguro no ortomosaico. Onde há solo visível a
    superfície é o próprio terreno, então esses blocos entram sempre, acima ou abaixo da tendência."""
    F = int(round(1 / RES))
    ny, nx = z.shape
    Ny, Nx = -(-ny // F), -(-nx // F)

    def blocos(a):
        g = np.full((Ny * F, Nx * F), np.nan)
        g[:ny, :nx] = a
        return g.reshape(Ny, F, Nx, F).transpose(0, 2, 1, 3).reshape(Ny, Nx, F * F)
    b = blocos(np.where(valido & (mad < .35), z, np.nan))
    ok = np.isfinite(b).sum(2) >= F * F // 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanpercentile(b, 20, axis=2)
        md = np.nanmedian(blocos(np.where(valido, mad, np.nan)), axis=2)
    certo = np.zeros_like(ok)
    if solo is not None:
        bs = blocos(np.where(valido & solo & (mad < .35), z, np.nan))
        certo = np.isfinite(bs).sum(2) >= 4
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q = np.where(certo, np.nanmedian(bs, axis=2), q)
        ok |= certo
    q0 = np.where(ok, q, 0.0)
    w0 = ok.astype("float64")
    # aspereza fina: desvio das células de 0,25 m em relação ao plano do próprio bloco de 1 m. Talude com capim é
    # inclinado mas liso; copa é áspera e os pares de fotos discordam entre si (md).
    yy, xx = np.divmod(np.arange(F * F), F)
    M = np.c_[np.ones(F * F), xx - xx.mean(), yy - yy.mean()]
    cheio = np.isfinite(b)
    bz = np.where(cheio, b, 0) - np.where(ok, q, 0)[..., None] * cheio
    G = np.einsum("ijk,kp,kq->ijpq", cheio.astype("float64"), M, M) + 1e-6 * np.eye(3)
    h = np.linalg.solve(G, np.einsum("ijk,kp->ijp", bz, M)[..., None])[..., 0]
    res = np.where(cheio, bz - np.einsum("ijp,kp->ijk", h, M), 0)
    asp = np.sqrt((res ** 2).sum(2) / np.maximum(cheio.sum(2) - 3, 1))
    inc = np.hypot(h[..., 1], h[..., 2]) * F                      # inclinação dentro do bloco (m/m)
    asp = cv2.GaussianBlur(asp * ok, (0, 0), .8) / np.maximum(cv2.GaussianBlur(w0, (0, 0), .8), 1e-6)
    liso = np.where(ok, np.exp(-(asp / .13) ** 2 - (np.nan_to_num(md, nan=1) / .20) ** 2 - (inc / 2.2) ** 6), 0)
    liso = np.where(certo, 1.0, liso)
    w, sup = liso.copy(), None
    # (sigma em m, desvio aceito, iterações)
    for sigma, tol, it in ((20, 3.0, 3), (10, 1.5, 5), (5, .7, 6), (3, .40, 5), (2, .28, 4), (1.2, .25, 3)):
        w = liso * np.maximum(w, .35)           # devolve voto ao que a escala grossa excluiu, se for liso
        for _ in range(it):
            s_, peso = _reg_linear(q0, w, sigma)
            if sup is None:
                nova = s_
            else:                               # sem chão visível por perto: mantém a escala anterior
                m = np.clip((peso - .04) / .08, 0, 1)
                nova = m * s_ + (1 - m) * sup
            r = q0 - nova
            w = liso * np.where(r > 0, np.clip(1 - r / tol, 0, 1) ** 2, np.where(liso > .5, 1, np.clip(1 + r / (1.5 * tol), 0, 1)))
            w = np.where(certo, 2.0, w)
        sup = nova
    dtm = cv2.resize(sup, (Nx * F, Ny * F), interpolation=cv2.INTER_LINEAR)
    dtm = cv2.GaussianBlur(dtm, (0, 0), F * .6)[:ny, :nx]
    chao = cv2.resize(w, (Nx * F, Ny * F), interpolation=cv2.INTER_NEAREST)[:ny, :nx] > .2
    return dtm.astype("float32"), chao


def area_util(z, n, mad):
    """Região coberta com qualidade: exclui a franja ruidosa nas bordas do voo (poucos pares)."""
    bom = (np.isfinite(z) & (n >= 4) & (mad < 1)).astype("float32")
    d = ndi.uniform_filter(bom, int(5 / RES)) > .5
    d = ndi.binary_opening(d, iterations=int(2 / RES))
    r, k = ndi.label(d)
    if k == 0:
        return d
    tam = ndi.sum(d, r, range(1, k + 1))
    return ndi.binary_fill_holes(np.isin(r, 1 + np.where(tam >= .05 * tam.max())[0]))
