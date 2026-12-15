"""Etapa 01 — baixa as 10 bandas do Sentinel-2 L2A (recorte da região), estação seca e chuvosa."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

import cfg as S

T = from_origin(S.GRADE[0], S.GRADE[1], 10, 10); W, H = S.GRADE[2:]
AMB = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="2",
           GDAL_HTTP_TIMEOUT="90", VSI_CACHE="TRUE", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")


def cenas(ini, fim, nuvem):
    q = dict(collections=[S.COLECAO], bbox=list(S.BBOX), datetime=f"{ini}T00:00:00Z/{fim}T23:59:59Z", limit=200)
    f = requests.post(S.STAC, json=q, timeout=60).json()["features"]
    f = [x for x in f if (not S.TILE or x["properties"].get("grid:code") == f"MGRS-{S.TILE}") and x["properties"]["eo:cloud_cover"] <= nuvem]
    return sorted(f, key=lambda x: x["properties"]["datetime"])


def ler(item, chave):
    a = item["assets"][chave]; rb = (a.get("raster:bands") or [{}])[0]
    modo = Resampling.nearest if chave == "scl" else Resampling.bilinear
    with rasterio.Env(**AMB), rasterio.open("/vsicurl/" + a["href"]) as s:
        with WarpedVRT(s, crs=f"EPSG:{S.EPSG}", transform=T, width=W, height=H, resampling=modo) as v:
            d = v.read(1)
    if chave == "scl":
        return d
    return np.where(d == 0, np.nan, d * rb.get("scale", 1e-4) + rb.get("offset", 0)).astype("float32")


def cena(item, epoca):
    """Guarda o recorte sem máscara: a do produto (SCL) deixa passar nuvem e sombra; a nossa é feita na etapa 02."""
    dia = item["properties"]["datetime"][:10]; arq = S.DADOS / "cenas" / f"{epoca}_{dia}.tif"
    if not arq.exists():
        with ThreadPoolExecutor(6) as ex:
            scl, *b = ex.map(lambda k: ler(item, k), ["scl", *S.BANDAS])
        b = np.stack([np.nan_to_num(np.clip(x, 0, 2) * 10000) for x in b] + [scl]).astype("uint16")
        arq.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(arq, "w", driver="GTiff", width=W, height=H, count=len(b), dtype="uint16", crs=f"EPSG:{S.EPSG}", transform=T,
                           nodata=0, compress="deflate", predictor=2, tiled=True) as s:
            s.write(b); [s.set_band_description(i + 1, k) for i, k in enumerate([*S.BANDAS.values(), "SCL"])]; s.update_tags(item=item["id"])
    return dict(epoca=epoca, data=dia, item=item["id"], nuvem_cena_pct=round(item["properties"]["eo:cloud_cover"], 1), arquivo=arq.name)


def main():
    info = []
    for epoca, (ini, fim) in (("seca", S.SECA), ("chuva", S.CHUVA)):
        for it in cenas(ini, fim, S.NUVEM_MAX[epoca]):
            info.append(cena(it, epoca)); print(info[-1], flush=True)
    (S.DADOS / "cenas.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
