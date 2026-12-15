"""Atributos por pixel (0,10 m) e classificação da cobertura nas frações do livro (p. 71–73)."""
import cv2
import numpy as np
import rasterio
from scipy import ndimage as ndi

import config as C
import denso as X

# Classes fotointerpretadas (código, fração do livro, rótulo)
CLASSES = {
    1: ("V", "Fração Verde", "Forrageira verde"),
    2: ("P", "Fração Seca + Liteira", "Forrageira seca / palha"),
    3: ("S", "Fração Solo", "Solo exposto"),
    4: ("I", "Fração Indesejáveis", "Planta indesejável"),
    5: ("A", "Duvidosa", "Árvore ou arbusto alto"),
    6: ("O", "Fração Outros", "Outros (sombra densa, rocha, construção)"),
}
TODOS = ["ndvi", "ndre", "gndvi", "p_g", "p_r", "p_re", "ngrdi", "rb", "gb", "lum", "tex_02", "tex_05", "tex_15", "ndvi_05", "ndvi_15", "ndre_05", "ngrdi_05", "lum_05", "chm", "chm_topo", "chm_max", "chm_medio", "chm_dp", "cume", "cume_1"]      # todos os que são calculados
ATRIBUTOS = list(C.ATRIBUTOS_COBERTURA)                # os que o classificador usa (executar.py)
_fora = [a for a in ATRIBUTOS if a not in TODOS]
if _fora:
    raise ValueError(f"ATRIBUTOS_COBERTURA tem nomes desconhecidos: {_fora}. Disponíveis: {TODOS}")


def ler(voo, sufixo="_eq"):
    with rasterio.open(C.PROC / voo / f"ms{sufixo}.tif") as s:
        ms = s.read()
    with rasterio.open(C.PROC / voo / f"rgb{sufixo}.tif") as s:
        rgb = s.read().transpose(1, 2, 0)
    with rasterio.open(C.PROC / voo / "alturas.tif") as s:
        alt = s.read()
        T = s.transform
    return ms, rgb, alt, T


def _razao(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a - b) / (a + b)


def media(a, ok, s):
    """Média local ignorando falhas (janela quadrada de s pixels)."""
    k = (s, s)
    num = cv2.blur(np.where(ok, a, 0).astype("float32"), k)
    return num / np.maximum(cv2.blur(ok.astype("float32"), k), 1e-3)


def alturas_refinadas(ms, rgb, alt):
    """Segunda passada do terreno, ancorada no solo exposto seguro. Devolve chm, chm_topo, dtm (0,25 m)."""
    z, dtm0, chm0, n, mad, topo0 = alt
    h, w = z.shape
    G, R, RE, N = ms
    okm = np.isfinite(N) & np.isfinite(R)
    nd = cv2.resize(np.where(okm, _razao(N, R), 1).astype("float32"), (w, h), interpolation=cv2.INTER_AREA)
    c = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype("float32")
    lum = c.mean(2)
    ng = _razao(c[..., 1], c[..., 0] + 1)
    solo = (ng < C.SOLO_SEGURO_NGRDI) & (nd < C.SOLO_SEGURO_NDVI) & (lum > C.SOLO_SEGURO_BRILHO)
    bom = np.isfinite(z)
    dtm, _ = X.terreno(np.where(bom, z, 0), bom, np.nan_to_num(mad, nan=9), solo)
    area = np.isfinite(dtm0)
    chm = np.where(bom, z - dtm, np.nan)
    topo = np.where(bom, topo0 + dtm0 - dtm, np.nan)
    return chm.astype("float32"), topo.astype("float32"), np.where(area, dtm, np.nan).astype("float32")


def atributos(ms, rgb, chm, topo, cume, cume1):
    """Pilha [atributo, h, w] a 0,10 m e máscara de pixels válidos."""
    G, R, RE, N = ms
    h, w = N.shape
    ok = np.isfinite(ms).all(0) & (ms > 0).all(0)
    tot = G + R + RE + N
    c = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype("float32")
    ok &= c.sum(2) > 0
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    lum = c.mean(2)
    # brilho relativo ao entorno de ~20 m: tira o que sobrar de variação de luz dentro do voo e entre voos
    ref = np.where(ok, cv2.GaussianBlur(np.where(ok, lum, 0), (0, 0), 100) / np.maximum(cv2.GaussianBlur(ok.astype("float32"), (0, 0), 100), 1e-3), 1) + 1e-3
    cinza = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("float32") / np.maximum(cv2.resize(ref.astype("float32"), rgb.shape[1::-1]), 5)
    h2, w2 = cinza.shape

    def textura(m):
        k = int(round(m / .05)) | 1
        v = cv2.blur(cinza * cinza, (k, k)) - cv2.blur(cinza, (k, k)) ** 2
        return cv2.resize(np.sqrt(np.maximum(v, 0)), (w, h), interpolation=cv2.INTER_AREA)
    nd, nre, ng = _razao(N, R), _razao(N, RE), _razao(g, r)
    sobe = lambda a, modo=cv2.INTER_LINEAR: cv2.resize(a, (w, h), interpolation=modo)
    okc = np.isfinite(chm)
    ch = np.where(okc, chm, 0).astype("float32"); tp = np.where(okc, topo, 0).astype("float32")
    md = media(ch, okc, 5)
    dp = np.sqrt(np.maximum(media(ch * ch, okc, 5) - md ** 2, 0))
    f = dict(ndvi=nd, ndre=nre, gndvi=_razao(N, G), p_g=G / tot, p_r=R / tot, p_re=RE / tot, ngrdi=ng,
             rb=_razao(r, b), gb=_razao(g, b), lum=lum / ref, tex_02=textura(.15), tex_05=textura(.45), tex_15=textura(1.5),
             ndvi_05=media(nd, ok, 5), ndvi_15=media(nd, ok, 15), ndre_05=media(nre, ok, 5), ngrdi_05=media(ng, ok, 5),
             lum_05=media(lum / ref, ok, 5), chm=sobe(ch), chm_topo=sobe(tp), chm_max=sobe(ndi.maximum_filter(ch, 5)),
             chm_medio=sobe(md), chm_dp=sobe(dp),
             cume=sobe(np.nan_to_num(cume)), cume_1=sobe(np.nan_to_num(cume1)))
    return np.stack([np.where(ok, f[k], 0).astype("float32") for k in TODOS]), ok


def saliencia(chm, topo, dtm, raio):
    """Quanto a superfície sobressai do entorno por todos os lados (top-hat com disco de `raio` m).

    Uma copa ou touceira sobressai de todos os lados; a beira de um barranco não, porque de um dos lados o
    terreno segue no mesmo nível. Separa planta alta de degrau do terreno mal acompanhado pelo DTM."""
    ok = np.isfinite(chm)
    z = X.preencher(np.where(ok, dtm + chm, 0).astype("float64"), ok).astype("float32")
    z -= float(z.mean())
    k = int(round(raio / X.RES)) * 2 + 1
    ab = cv2.morphologyEx(z, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), borderType=cv2.BORDER_REPLICATE)
    return np.where(ok, z - ab + np.maximum(topo - chm, 0), np.nan).astype("float32")


def preparar(voo, guardar=True, sufixo="_eq"):
    """Lê o voo, refina alturas (grava alturas_refinadas.tif) e devolve atributos, máscara e transform de 0,10 m."""
    ms, rgb, alt, T = ler(voo, sufixo)
    chm, topo, dtm = alturas_refinadas(ms, rgb, alt)
    # descarta a faixa de borda: ali poucos pares se cruzam e aparecem alturas falsas acima de 1 m
    dentro = ndi.binary_fill_holes(np.isfinite(alt[1]))
    dentro = ndi.distance_transform_edt(np.pad(dentro, 1))[1:-1, 1:-1] * X.RES > C.BORDA
    chm, topo, dtm = (np.where(dentro, a, np.nan).astype("float32") for a in (chm, topo, dtm))
    ms[:, cv2.resize(dentro.astype("uint8"), ms.shape[:0:-1], interpolation=cv2.INTER_NEAREST) == 0] = np.nan
    if guardar:
        with rasterio.open(C.PROC / voo / "alturas_refinadas.tif", "w", driver="GTiff", height=chm.shape[0],
                           width=chm.shape[1], count=3, dtype="float32", crs=f"EPSG:{C.EPSG}", transform=T,
                           nodata=np.nan, compress="deflate", predictor=3, tiled=True) as s:
            s.write(np.stack([chm, topo, dtm]))
            for i, k in enumerate(("chm_m", "chm_topo_m", "dtm_m"), 1):
                s.set_band_description(i, k)
    cume, cume1 = saliencia(chm, topo, dtm, 4.0), saliencia(chm, topo, dtm, 1.0)
    F, ok = atributos(ms, rgb, chm, topo, cume, cume1)
    return F, ok, rasterio.transform.from_origin(T.c, T.f, .10, .10), (chm, topo, dtm, cume), rgb
