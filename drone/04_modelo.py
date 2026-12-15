"""Etapa 04 — nível de degradação (Tabela 5.4 do livro) por célula e por voo, e índice de risco.

Também reproduz sobre a classificação a amostragem de campo do livro (dois transectos em X de 150 m, 15
quadrados de 0,25 m² em cada um; Ficha 2) e mede a sensibilidade às escolhas.
"""
import json

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy import ndimage as ndi

import config as C
import criterios as R

TAB, GEO = C.RES / "tabelas", C.RES / "geotiff"
PX = 0.10


rotulo = C.rotulo


def data_voo(voo):
    d = voo.split("_")[1]
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"


def contar(cob, f):
    """Nº de pixels de cada classe (1–6) por bloco de f × f."""
    h, w = cob.shape[0] // f * f, cob.shape[1] // f * f
    b = cob[:h, :w].reshape(h // f, f, w // f, f)
    return np.stack([(b == k).sum((1, 3)) for k in range(1, 7)]).astype("float64")


def percentuais(n, duvidosa="fora"):
    """% de solo e de indesejáveis sobre a área avaliada. duvidosa: fora | indesejavel | desejavel."""
    v, p, s, i, d, _ = n
    ind = i + (d if duvidosa == "indesejavel" else 0)
    base = v + p + s + i + (0 if duvidosa == "fora" else d)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(base > 0, 100 * s / base, np.nan), np.where(base > 0, 100 * ind / base, np.nan), base


def relevo(voo, forma):
    """Declividade (%) e orientação por célula, do terreno do drone suavizado a ~2,5 m."""
    with rasterio.open(C.PROC / voo / "alturas_refinadas.tif") as s:
        z = s.read(3); r = s.transform.a
    ok = np.isfinite(z)
    sg = 2.5 / r / 2
    w = ndi.gaussian_filter(ok.astype("float64"), sg)
    m = float(np.nanmean(z))
    zs = np.where(w > .5, ndi.gaussian_filter(np.where(ok, z - m, 0).astype("float64"), sg) / np.maximum(w, 1e-6), np.nan)
    gy, gx = np.gradient(zs, r)
    gy = -gy                                            # linhas crescem para o sul
    f = int(round(C.CELULA / r))
    H, W = z.shape[0] // f, z.shape[1] // f
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        mb = lambda a: np.nanmean(a[:H * f, :W * f].reshape(H, f, W, f), (1, 3))
        mx, my = mb(gx), mb(gy)
    pct = 100 * np.hypot(mx, my)
    asp = (np.degrees(np.arctan2(-mx, -my)) + 360) % 360
    a = lambda x: x[:forma[0], :forma[1]]
    return a(pct), a(asp)


def solos(T, forma):
    gj = json.loads(C.SOLOS_GEOJSON.read_text(encoding="utf-8"))
    tab = pd.read_csv(C.SOLOS_TABELA).set_index("id")
    ids = rasterize([(f["geometry"], f["properties"]["id"]) for f in gj["features"]], forma, transform=T, fill=0, dtype="int32")
    nota = np.zeros(forma)
    for i in np.unique(ids[ids > 0]):
        nota[ids == i] = tab.nota[i]
    return ids, nota, tab


def transectos(cob, T, area_ha, asp_medio):
    """Amostragem do livro: dois transectos em X de 150 m com quadrados de 0,25 m² a cada 10 m, repetida 1
    (≤ 2 ha), 3 (2–10 ha) ou 5 vezes (> 10 ha). Onde os 150 m não cabem no mapeado, o X encolhe (e o passo
    junto), mantendo os 15 pontos por transecto."""
    rep = 1 if area_ha <= 2 else 3 if area_ha <= 10 else 5
    f = int(round(C.QUADRADO / PX))
    ok = cob > 0
    h, w = ok.shape
    cand = np.argwhere(ok[::100, ::100]) * 100
    centro_dist = ndi.distance_transform_edt(ok[::10, ::10])
    melhor = None
    for L in (150, 135, 120, 105, 90, 75, 60):
        t = np.linspace(-L / 2, L / 2, 15) / PX
        lst = []
        for az in (asp_medio + 35, asp_medio - 35), (asp_medio + 25, asp_medio - 25), (asp_medio + 45, asp_medio - 45):
            pts = np.concatenate([np.c_[-t * np.cos(np.radians(a)), t * np.sin(np.radians(a))] for a in az])
            for c in cand:
                q = np.round(c + pts).astype(int)
                d = (q[:, 0] >= f) & (q[:, 0] < h - f) & (q[:, 1] >= f) & (q[:, 1] < w - f)
                n = int(ok[q[d, 0], q[d, 1]].sum())
                if n >= 28:
                    lst.append((n, float(centro_dist[min(c[0] // 10, centro_dist.shape[0] - 1), min(c[1] // 10, centro_dist.shape[1] - 1)]), tuple(c), q))
        lst.sort(key=lambda x: (-x[0], -x[1]))
        esc = []
        for x in lst:
            if all(np.hypot(x[2][0] - y[2][0], x[2][1] - y[2][1]) * PX >= min(40, L / 3) for y in esc):
                esc.append(x)
            if len(esc) == rep:
                break
        if melhor is None or len(esc) > len(melhor[1]):
            melhor = (L, esc)
        if len(esc) == rep:
            break
    L, esc = melhor
    linhas = []
    for r, (_, _, _, q) in enumerate(esc, 1):
        for k, (l, c) in enumerate(q, 1):
            jan = cob[max(0, l - f // 2):max(0, l - f // 2) + f, max(0, c - f // 2):max(0, c - f // 2) + f]
            n = np.array([(jan == i).sum() for i in range(1, 7)], float)
            av = n[:4].sum()
            if not n.sum():
                continue
            linhas.append(dict(repeticao=r, transecto=1 if k <= 15 else 2, ponto=k, e=round(T.c + (c + .5) * PX, 2), n=round(T.f - (l + .5) * PX, 2),
                               comprimento_m=L, solo_pct=100 * n[2] / av if av else np.nan, indesejaveis_pct=100 * n[3] / av if av else np.nan,
                               desejaveis_pct=100 * (n[0] + n[1]) / av if av else np.nan, duvidosa_pct=100 * n[4] / n.sum(),
                               avaliado=bool(av >= .5 * n.sum())))
    return pd.DataFrame(linhas)


def tif(nome, pilha, T, nodata, nomes, cores=None, **tags):
    pilha = pilha if pilha.ndim == 3 else pilha[None]
    with rasterio.open(GEO / nome, "w", driver="GTiff", height=pilha.shape[1], width=pilha.shape[2], count=len(pilha), dtype=pilha.dtype,
                       crs=f"EPSG:{C.EPSG}", transform=T, nodata=nodata, compress="deflate") as s:
        s.write(pilha)
        for i, k in enumerate(nomes, 1):
            s.set_band_description(i, k)
        if cores:
            s.write_colormap(1, {0: (0, 0, 0, 0), **{k: (*(int(v[i:i + 2], 16) for i in (1, 3, 5)), 255) for k, v in cores.items()}})
        s.update_tags(**tags)


def main():
    for p in (TAB, GEO):
        p.mkdir(parents=True, exist_ok=True)
    W, rc = R.pesos()
    f = int(round(C.CELULA / PX))
    linhas, amostras, cel = [], [], []
    for voo in C.VOOS:
        if not (C.PROC / voo / "cobertura.tif").exists():
            continue
        info = json.loads((C.PROC / voo / "voo.json").read_text())
        with rasterio.open(C.PROC / voo / "cobertura.tif") as s:
            cob = s.read(1); Tp = s.transform
        n = contar(cob, f)
        T = rasterio.transform.from_origin(Tp.c, Tp.f, C.CELULA, C.CELULA)
        tot = n.sum(0)
        mapeada = tot >= .5 * f * f
        solo, ind, base = percentuais(n)
        with np.errstate(invalid="ignore", divide="ignore"):
            duv = np.where(mapeada, 100 * n[4] / tot, np.nan)
        e_duv = mapeada & (duv >= C.DUVIDOSA_CELULA)
        aval = mapeada & ~e_duv & (base >= C.MIN_AVALIADO / 100 * f * f)
        solo, ind = np.where(aval, solo, np.nan), np.where(aval, ind, np.nan)
        nv = R.niveis(solo, ind)
        # mapa: 1..N níveis do livro, N+1 duvidosa, N+2 sem avaliação (sombra, construção)
        mapa = np.where(aval, nv["final"] + 1, np.where(e_duv, C.COD_DUVIDOSA, np.where(mapeada, C.COD_SEM_AVALIACAO, 0))).astype("uint8")
        pct, asp = relevo(voo, mapa.shape)
        ids, nsolo, tab_s = solos(T, mapa.shape)
        notas = dict(condicao=R.nota_condicao(solo, ind), declividade=R.nota_tabela(np.nan_to_num(pct), C.DECLIVIDADE),
                     solos=nsolo, orientacao=R.nota_orientacao(asp, pct))
        ird = np.where(aval, sum(W[k] * notas[k] for k in W), np.nan)
        risco = np.where(aval, R.nota_tabela(np.nan_to_num(ird), C.CLASSES_RISCO), 0)
        risco = np.where(e_duv, 4, risco).astype("uint8")
        tif(f"{voo}_nivel_degradacao.tif", mapa, T, 0, ["nivel"],
            {**{i + 1: c for i, c in enumerate(C.CORES_NIVEL)}, C.COD_DUVIDOSA: C.COR_DUVIDOSA, C.COD_SEM_AVALIACAO: "#9aa0a0"},
            **{f"classe_{i + 1}": n for i, n in enumerate(C.NIVEIS)}, **{f"classe_{C.COD_DUVIDOSA}": "Duvidosa (vegetação > 1 m)",
                                                                       f"classe_{C.COD_SEM_AVALIACAO}": "Sem avaliação"})
        tif(f"{voo}_risco.tif", risco, T, 0, ["risco"], {**C.CORES_RISCO, 4: C.COR_DUVIDOSA},
            classe_1="Baixo", classe_2="Intermediário", classe_3="Alto", classe_4="Duvidosa (vegetação > 1 m)")
        tif(f"{voo}_fatores.tif", np.stack([np.where(mapeada, a, np.nan) for a in
            (solo, ind, 100 - solo - ind, duv, pct, asp, *(np.where(aval, notas[k], np.nan) for k in W), ird)]).astype("float32"), T, np.nan,
            ["solo_pct", "indesejaveis_pct", "desejaveis_pct", "duvidosa_pct", "declividade_pct", "orientacao_graus",
             *(f"nota_{k}" for k in W), "indice_risco"])
        # voo inteiro: percentuais sobre toda a área avaliada (como a média dos quadrados no livro)
        N = np.array([(cob == k).sum() for k in range(1, 7)], float)
        ha = N * PX ** 2 / 1e4
        S, I, B = (float(x) for x in percentuais(N))
        nvv = {k: int(v) for k, v in R.niveis(S, I).items()}
        alt = {}
        for modo in ("indesejavel", "desejavel"):
            s2, i2, _ = percentuais(N, modo)
            alt[f"nivel_duvidosa_{modo}"] = C.NIVEIS[int(R.niveis(s2, i2)["final"])]
        m_ = np.isfinite(asp) & aval & (pct >= C.PLANO_PCT)
        am = float(np.degrees(np.arctan2(np.sin(np.radians(asp[m_])).mean(), np.cos(np.radians(asp[m_])).mean()))) if m_.any() else 0.0
        tr = transectos(cob, Tp, ha.sum(), am); tr.insert(0, "voo", voo); amostras.append(tr)
        ta = tr[tr.avaliado] if len(tr) else tr
        ts, ti = (float(ta.solo_pct.mean()), float(ta.indesejaveis_pct.mean())) if len(ta) else (np.nan, np.nan)
        mc = {k: 100 * float((mapa[aval | e_duv] == k).mean()) for k in range(1, C.COD_DUVIDOSA + 1)}
        cl = pd.DataFrame(dict(voo=voo, solo=solo[aval], ind=ind[aval], duv=duv[aval], risco=risco[aval], ird=ird[aval], pct=pct[aval], asp=asp[aval],
                               nivel=nv["final"][aval], **{f"n_{k}": notas[k][aval] for k in W}))
        cel.append(cl)
        sp = pd.Series(ids[aval]).mode()
        linhas.append(dict(
            voo=voo, ponto=rotulo(voo), data=data_voo(voo), fotos=info["fotos"], area_mapeada_ha=ha.sum(), area_avaliada_ha=ha[:4].sum(),
            duvidosa_ha=ha[4], outros_ha=ha[5], duvidosa_pct=100 * ha[4] / ha.sum(), solo_pct=S, indesejaveis_pct=I, desejaveis_pct=100 - S - I,
            verde_pct=100 * N[0] / B, seca_pct=100 * N[1] / B,
            nivel=C.NIVEIS[nvv["final"]], nivel_solo=C.NIVEIS[nvv["solo"]], nivel_indesejaveis=C.NIVEIS[nvv["indesejaveis"]], nivel_soma=C.NIVEIS[nvv["soma"]], **alt,
            transecto_pontos=len(ta), transecto_comprimento_m=int(tr.comprimento_m.iloc[0]) if len(tr) else 0, transecto_solo_pct=ts, transecto_indesejaveis_pct=ti,
            transecto_nivel=C.NIVEIS[int(R.niveis(ts, ti)["final"])] if np.isfinite(ts) else "",
            **{f"cel_{C.chave(k)}_pct": mc[i + 1] for i, k in enumerate([*C.NIVEIS, "Duvidosa"])},
            indice_risco=float(np.nanmean(ird)), **{f"risco_{k}_pct": 100 * float((risco[aval] == i).mean()) for i, k in ((1, "baixo"), (2, "intermediario"), (3, "alto"))},
            declividade_pct=float(np.nanmean(pct[aval])), faces_norte_pct=100 * float((notas["orientacao"][aval] >= 4).mean()),
            solo_unidade=str(tab_s.loc[int(sp.iloc[0])].get("unidade", "")) if len(sp) and sp.iloc[0] > 0 else "",
            altura_voo_m=info["altura_voo_m"], residuo_rtk_cm=100 * float(np.linalg.norm(info["residuo_rtk_m"])) / 3 ** .5))
        x = linhas[-1]
        print(f"{x['ponto']:<14} {x['area_mapeada_ha']:.2f} ha | solo {S:.0f}% indes. {I:.0f}% desej. {100 - S - I:.0f}% | {x['nivel']:<8} | "
              f"transectos {ts:.0f}/{ti:.0f} {x['transecto_nivel']} | duvidosa {x['duvidosa_pct']:.0f}% | risco alto {x['risco_alto_pct']:.0f}%", flush=True)
    res = pd.DataFrame(linhas)
    res.round(3).to_csv(TAB / "resumo_voos.csv", index=False)
    pd.concat(amostras).round(2).to_csv(TAB / "ficha2_transectos.csv", index=False)
    pd.concat(cel).round(3).to_csv(C.RAIZ / "dados" / "celulas.csv.gz", index=False)
    (C.RES / "modelo.json").write_text(json.dumps(dict(pesos={k: round(v, 4) for k, v in W.items()}, razao_consistencia=round(rc, 4), voos=len(res),
        limites=dict(solo=C.LIM_SOLO, indesejaveis=C.LIM_INDESEJAVEIS, soma=C.LIM_SOMA), altura_duvidosa_m=C.ALTURA_DUVIDOSA, celula_m=C.CELULA), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
