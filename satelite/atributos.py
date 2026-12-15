"""Atributos do Sentinel-2 por pixel de 10 m."""
import numpy as np
import rasterio

import cfg as S

NB = list(S.BANDAS.values())


def indices(b):
    """b: dict banda -> array (reflectância)."""
    r = lambda a, c: (b[a] - b[c]) / (b[a] + b[c])
    with np.errstate(all="ignore"):
        bsi = ((b["B11"] + b["B04"]) - (b["B08"] + b["B02"])) / ((b["B11"] + b["B04"]) + (b["B08"] + b["B02"]))
        return dict(NDVI=r("B08", "B04"), SAVI=(1 + S.SAVI_L) * (b["B08"] - b["B04"]) / (b["B08"] + b["B04"] + S.SAVI_L), NDRE=r("B8A", "B05"), NDMI=r("B8A", "B11"),
                    NBR2=r("B11", "B12"), BSI=bsi, NGRDI=r("B03", "B04"), RI=b["B04"] ** 2 / np.maximum(b["B03"], 1e-3) ** 3 / 100)


def pilha(epocas=("abril", "junjul", "agosto")):
    """{nome: array [linhas, colunas]} com as 10 bandas e 8 índices de cada época."""
    F = {}
    for e in epocas:
        with rasterio.open(S.DADOS / f"{e}.tif") as s:
            b = dict(zip(NB, s.read()))
        F.update({f"{e}_{k}": v for k, v in {**b, **indices(b)}.items()})
    return F
