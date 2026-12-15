"""Etapa 02 — máscara de nuvem e sombra por comparação no tempo e composições livres de nuvem.

A máscara do produto (SCL) deixava passar muita nuvem. Aqui cada pixel é comparado com o valor esperado para ele na
data, interpolado entre as cenas totalmente limpas (27/04, 10/08 e 20/08): nuvem e névoa sobem o azul, sombra derruba
NIR e SWIR. Saída: abril.tif, junjul.tif (mediana das observações limpas) e agosto.tif, com 10 bandas cada.
"""
import json
from datetime import date

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage as ndi

import cfg as S

T = from_origin(S.GRADE[0], S.GRADE[1], 10, 10)
LIMPAS = [S.CENA_ANTES, *S.CENAS_DEPOIS]               # cenas sem nuvem: referência de brilho de cada pixel
dias = lambda a: (date.fromisoformat(a[-10:]) - date(2000, 1, 1)).days


def ler(nome):
    with rasterio.open(S.DADOS / "cenas" / f"{nome}.tif") as s:
        return s.read(list(range(1, 11))).astype("float32") / 10000


def gravar(nome, a, **tags):
    with rasterio.open(S.DADOS / nome, "w", driver="GTiff", width=a.shape[2], height=a.shape[1], count=len(a), dtype="float32", crs=f"EPSG:{S.EPSG}",
                       transform=T, nodata=np.nan, compress="deflate", predictor=3, tiled=True) as s:
        s.write(a.astype("float32")); s.update_tags(**tags)
        if len(a) == 10:
            [s.set_band_description(i + 1, k) for i, k in enumerate(S.BANDAS.values())]


def main():
    ab = ler(S.CENA_ANTES); ag = np.mean([ler(c) for c in S.CENAS_DEPOIS], axis=0)
    t0, t1 = dias(S.CENA_ANTES), float(np.mean([dias(c) for c in S.CENAS_DEPOIS]))
    info = [x for x in json.loads((S.DADOS / "cenas.json").read_text()) if x["epoca"] == "seca" and S.JANELA[0] <= x["data"] <= S.JANELA[1]]
    pilha = []
    for x in info:
        c = ler(x["arquivo"][:-4]); f = np.clip((dias(x["data"]) - t0) / (t1 - t0), 0, 1); e = ab * (1 - f) + ag * f
        nuvem = (c[0] > e[0] + S.NUVEM_AZUL_ACIMA) | (c[0] > S.NUVEM_AZUL_MAX) | (c[2] > np.maximum(ab[2], ag[2]) + S.NUVEM_VERMELHO_ACIMA)
        sombra = (c[6] < S.SOMBRA_NIR * np.minimum(ab[6], ag[6])) & (c[8] < S.SOMBRA_SWIR * np.minimum(ab[8], ag[8]))
        ruim = ndi.binary_dilation(ndi.binary_opening(nuvem), iterations=6) | ndi.binary_dilation(ndi.binary_opening(sombra), iterations=3) | nuvem | sombra | (c[6] <= 0)
        x["limpo_pct"] = round(100 * float((~ruim).mean()), 1); pilha.append(np.where(ruim, np.nan, c)); print(x["data"], "limpo", x["limpo_pct"], "%")
    P = np.stack(pilha); n = np.isfinite(P[:, 0]).sum(0)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning); jj = np.nanmedian(P, 0)
    print("pixels com ≥1 observação em jun–jul: %.1f%%; ≥2: %.1f%%" % (100 * (n >= 1).mean(), 100 * (n >= 2).mean()))
    gravar("abril.tif", ab, datas=S.CENA_ANTES); gravar("agosto.tif", ag, datas=",".join(S.CENAS_DEPOIS)); gravar("junjul.tif", jj, datas=",".join(x["data"] for x in info)); gravar("junjul_n.tif", n[None])
    (S.DADOS / "composicao.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
