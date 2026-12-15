"""Etapa 01 — fotogrametria de cada voo a partir das fotos brutas.

Saída em dados/processados/<voo>/:
  alturas.tif   0,25 m: superfície (DSM), terreno (DTM), altura da vegetação (CHM), nº de pares, dispersão, CHM do topo
  rgb.tif       0,05 m: ortomosaico RGB
  ms.tif        0,10 m: sinal relativo G, R, RE, NIR ortorretificado
  voo.json      estatísticas de qualidade; modelo/ guarda câmeras e poses

Chamada pelo pipeline.py (notebook), um processo por voo:  01_fotogrametria.py --voo PASTA --processos 4 [--refazer]
"""
import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

import config as C
import denso as X
import fotogrametria as F
import orto as O


def metadados(pasta):
    T = Transformer.from_crs(4326, C.EPSG, always_xy=True)
    L, m = [], None
    for f in sorted(pasta.glob("*_D.JPG")):
        m = F.ler_xmp(f)
        e, n = T.transform(float(m["GpsLongitude"]), float(m["GpsLatitude"]))
        L.append(dict(foto=f.name, e=e, n=n, h=float(m["AbsoluteAltitude"]), rel=float(m["RelativeAltitude"]),
                      std_e=float(m["RtkStdLon"]), std_n=float(m["RtkStdLat"]), std_h=float(m["RtkStdHgt"]),
                      pitch=float(m["GimbalPitchDegree"]), rtk=int(m["RtkFlag"]),
                      hora=m["UTCAtExposure"]))
    d = pd.DataFrame(L)
    d.attrs["dewarp"] = F.dewarp(m)
    return d


def gravar(caminho, pilha, x0, y1, res, nodata, nomes, **extra):
    with rasterio.open(caminho, "w", driver="GTiff", height=pilha.shape[1], width=pilha.shape[2], count=pilha.shape[0],
                       dtype=pilha.dtype, crs=f"EPSG:{C.EPSG}", transform=from_origin(x0, y1, res, res),
                       nodata=nodata, tiled=True, **extra) as s:
        s.write(pilha)
        for i, n in enumerate(nomes, 1):
            s.set_band_description(i, n)


VERSAO_ORTO = 2       # 2: bandas ligadas em cadeia (RGB-G-RE-NIR) e TIF casado pelo nº de sequência


def ortomosaicos(voo, poses, nadir, z, area, g, o, processos):
    sai = C.PROC / voo
    rgb, ms, idx, bandas, _ = O.mosaicos(C.FOTOS / voo, poses, nadir, X.preencher(z, np.isfinite(z) & area), area, g, processos)
    X0, Y1 = o[0] + g[0], o[1] + g[1]
    gravar(sai / "rgb.tif", rgb.transpose(2, 0, 1), X0, Y1, O.RES_RGB, None, ["R", "G", "B"], compress="deflate", predictor=2)
    gravar(sai / "ms.tif", ms, X0, Y1, O.RES_MS, np.nan, O.BANDAS, compress="deflate", predictor=3)
    return dict(versao_orto=VERSAO_ORTO, fotos_no_mosaico=int(len(np.unique(idx[idx >= 0]))),
                mosaico_sem_foto_pct=round(100 * float(1 - (ms[3] > 0).sum() * O.RES_MS ** 2 / (area.sum() * X.RES ** 2)), 2),
                ligacao_bandas=bandas)


def so_orto(voo, processos):
    """Refaz só os ortomosaicos, com poses e superfície já gravadas."""
    t0, sai = time.time(), C.PROC / voo
    info = json.loads((sai / "voo.json").read_text())
    o = np.array(info["origem"])
    with rasterio.open(sai / "alturas.tif") as s:
        z, dtm, T = s.read(1) - o[2], s.read(2), s.transform
    D = metadados(C.FOTOS / voo)
    g = (T.c - o[0], T.f - o[1], z.shape[1], z.shape[0])
    info.update(ortomosaicos(voo, sai / "modelo" / "poses.npz", D.foto[D.pitch < -80].tolist(), z, np.isfinite(dtm), g, o, processos))
    (sai / "voo.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{voo}: ortomosaico refeito em {time.time() - t0:.0f} s, bandas {[(k, v['residuo_px'], v['pontos']) for k, v in info['ligacao_bandas'].items()]}", flush=True)


def processar(voo, processos):
    t0 = time.time()
    pasta, sai = C.FOTOS / voo, C.PROC / voo
    sai.mkdir(parents=True, exist_ok=True)
    D = metadados(pasta)
    nadir = D.foto[D.pitch < -80].tolist()
    o = np.array([np.floor(D.e.mean() / 10) * 10, np.floor(D.n.mean() / 10) * 10, np.floor(D.h.min() - 60)])
    rec, tempos = F.sfm(pasta, D, o, sai / "sfm", processos)
    (sai / "modelo").mkdir(exist_ok=True)
    X.guardar_poses(rec, sai / "modelo" / "poses.npz")
    poses, intr, dist, _ = X.cameras(rec)
    M = D.set_index("foto")
    d = np.array([c - (M.loc[n, ["e", "n", "h"]].to_numpy(float) - o) for n, (_, c) in poses.items()])
    cq = C.CELULA
    cn = np.array([poses[n][1] for n in nadir if n in poses])
    x0, y0 = np.floor((cn[:, :2].min(0) - 35) / cq) * cq
    x1, y1 = np.ceil((cn[:, :2].max(0) + 35) / cq) * cq
    g = (x0, y1, int(round((x1 - x0) / X.RES)), int(round((y1 - y0) / X.RES)))
    z, topo, n, mad, npares = X.dsm(rec, pasta, nadir, g, processos)
    area = X.area_util(z, n, mad)
    bom = np.isfinite(z) & area
    dtm, _ = X.terreno(z, bom, np.nan_to_num(mad, nan=9))
    tempos["dsm"] = round(time.time() - t0)
    zz = z + o[2]
    chm = np.where(bom, z - dtm, np.nan)
    pil = np.stack([np.where(bom, zz, np.nan), np.where(area, dtm + o[2], np.nan), chm,
                    np.where(area, n, np.nan), np.where(area, mad, np.nan),
                    np.where(bom, topo - dtm, np.nan)]).astype("float32")
    X0, Y1 = o[0] + x0, o[1] + y1
    gravar(sai / "alturas.tif", pil, X0, Y1, X.RES, np.nan, ["dsm_m", "dtm_m", "chm_m", "pares", "dispersao_m", "chm_topo_m"],
           compress="deflate", predictor=3)
    orto = ortomosaicos(voo, rec, nadir, z, area, g, o, processos)
    shutil.rmtree(sai / "sfm")
    tempos["total"] = round(time.time() - t0)
    info = dict(voo=voo, fotos=len(D), fotos_nadir=len(nadir), fotos_alinhadas=len(poses), origem=o.tolist(),
                inicio_utc=D.hora.min(), fim_utc=D.hora.max(), rtk_fixo_pct=round(100 * float((D.rtk == 50).mean()), 1),
                erro_reprojecao_px=round(rec.compute_mean_reprojection_error(), 3),
                residuo_rtk_m=[round(float(v), 4) for v in d.std(0)],
                altura_voo_m=round(float(np.median(X.altura_voo(cn, np.array([p.xyz for p in rec.points3D.values()])))), 1),
                altitude_relativa_decolagem_m=[float(D.rel.min()), float(D.rel.max())],
                pares_estereo=npares, dispersao_dsm_mediana_m=round(float(np.nanmedian(mad[area])), 3),
                area_mapeada_ha=round(float(area.sum()) * X.RES ** 2 / 1e4, 3),
                dsm_sem_dado_pct=round(100 * float((~np.isfinite(z) & area).sum() / area.sum()), 2),
                **orto,
                intrinsecos=[round(float(v), 6) for v in (*intr, *dist[:5])], tempos_s=tempos)
    (sai / "voo.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def main():
    import pycolmap
    pycolmap.logging.minloglevel = 2
    ap = argparse.ArgumentParser()
    ap.add_argument("--voo", action="append")
    ap.add_argument("--processos", type=int, default=11)
    ap.add_argument("--refazer", action="store_true")
    ap.add_argument("--pendentes", action="store_true", help="só lista os voos que faltam processar")
    a = ap.parse_args()
    if a.pendentes:
        for voo in C.VOOS:
            f = C.PROC / voo / "voo.json"
            if a.refazer or not f.exists() or json.loads(f.read_text()).get("versao_orto", 1) < VERSAO_ORTO:
                print(voo)
        return
    for voo in C.VOOS:
        if a.voo and not any(voo.endswith("_" + v) or voo == v for v in a.voo):
            continue
        feito = C.PROC / voo / "voo.json"
        try:
            if feito.exists() and not a.refazer:
                if json.loads(feito.read_text()).get("versao_orto", 1) >= VERSAO_ORTO:
                    print(voo, "pronto", flush=True)
                else:
                    so_orto(voo, a.processos)
                continue
            i = processar(voo, a.processos)
            print(f"{voo}: {i['fotos_alinhadas']}/{i['fotos']} fotos, {i['area_mapeada_ha']} ha, "
                  f"resíduo RTK {i['residuo_rtk_m']} m, reproj. {i['erro_reprojecao_px']} px, {i['tempos_s']}", flush=True)
        except Exception:
            print(voo, "FALHOU", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
