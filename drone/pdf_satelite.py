"""Figuras da etapa do Sentinel-2 para o PDF (lê classificação-landsat-2/resultados)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.patches import Patch

import config as C

SAT = C.SAIDA_SATELITE
X0, Y1, *_ = C.grade_satelite()                # canto da grade de 10 m
_L = C.LIM_SOLO
ROT = [f"{C.NIVEIS[0]} (até {_L[0]}%)", f"{C.NIVEIS[1]} ({_L[0]} a {_L[1]}%)", f"{C.NIVEIS[2]} ({_L[1]} a {_L[2]}%)", f"{C.NIVEIS[3]} (mais de {_L[2]}%)"]
CN = {i + 1: c for i, c in enumerate(C.CORES_NIVEL)}


def dados():
    return (json.loads((SAT / "resultados" / "tabelas" / "validacao.json").read_text()),
            pd.read_csv(SAT / "resultados" / "tabelas" / "pixels_validacao.csv"), pd.read_csv(SAT / "resultados" / "tabelas" / "solo_por_voo.csv"))


def exemplos(M, P, finais, destino, larg_cm):
    """Uma linha por voo: RGB, drone a 10 m, satélite com o drone, satélite com a regra antiga."""
    niv = lambda s: np.digitize(s, np.array(C.LIM_SOLO) + 1e-9) + 1
    Q = [P[P.voo.str.endswith("_" + f)] for f in finais]; cx = []
    for q in Q:
        l0, l1, c0, c1 = q.lin.min() - 1, q.lin.max() + 2, q.col.min() - 1, q.col.max() + 2; cx.append((l0, l1, c0, c1))
    w = (larg_cm - .6) / 4; alt = [min(w * (b - a) / (d - c), 4.6) for a, b, c, d in cx]; topo, pe, vao, rot = .55, .65, .12, .42; H = topo + pe + sum(alt) + (vao + rot) * len(Q)
    fig = plt.figure(figsize=(larg_cm / 2.54, H / 2.54)); y = H - topo
    for j, t in enumerate(("RGB do drone", "Drone (10 × 10 m)", "Sentinel-2 com o drone", "Sentinel-2, regra antiga")):
        fig.text((j * (w + .2) + w / 2) / larg_cm, 1 - .28 / H, t, ha="center", va="center", fontsize=8.8, weight="bold")
    for q, (l0, l1, c0, c1), a, f in zip(Q, cx, alt, finais):
        y -= rot; fig.text(.02 / larg_cm, (y + .18) / H, f"{f}: solo descoberto de {M.br(q.solo.mean(), 0)}% no drone e {M.br(q.satelite.mean(), 0)}% no satélite", fontsize=8.4, va="center"); y -= a
        rgb, b = M.rgb_de(q.voo.iloc[0], 4); gx, gy = X0 + c0 * 10 - 6, Y1 - l1 * 10; hh, ww = (l1 - l0) * 10, (c1 - c0) * 10
        for j, x in enumerate((None, q.solo, q.satelite, q.regra_antiga)):
            ax = fig.add_axes([j * (w + .2) / larg_cm, y / H, w / larg_cm, a / H])
            if x is None:
                ax.imshow(rgb, extent=(b.left - gx, b.right - gx, b.bottom - gy, b.top - gy), interpolation="bilinear")
            else:
                g = np.zeros((l1 - l0, c1 - c0), "uint8"); ok = np.isfinite(x); g[q.lin[ok] - l0, q.col[ok] - c0] = niv(x[ok]); M.cat(ax, g, CN, (0, ww, 0, hh))
            M.moldura(ax, ww, hh, grade=False); ax.set_facecolor("white"); [s.set_visible(False) for s in ax.spines.values()]
        y -= vao
    fig.legend(handles=[Patch(color=CN[i + 1], label=r) for i, r in enumerate(ROT)], loc="lower center", ncol=4, frameon=False, fontsize=8.2, handlelength=1.1, columnspacing=1.4, bbox_to_anchor=(.5, -.004))
    fig.savefig(destino, dpi=230, facecolor="white"); plt.close(fig)
    return destino


def regiao(M, P, V, destino, larg_cm):
    with rasterio.open(SAT / "resultados" / "geotiff" / "nivel_solo_descoberto_10m.tif") as s:
        nv = s.read(1)
    with rasterio.open(SAT / "dados" / "agosto.tif") as s:
        a = s.read([3, 2, 1]).transpose(1, 2, 0)
    f = (np.clip(a / .24, 0, 1) ** .75).mean(2); cinza = np.repeat((.6 + .38 * f)[..., None], 3, 2); h, w = nv.shape; e = (0, w / 100, 0, h / 100)
    lm = larg_cm * .66; am = lm * h / w; fig = plt.figure(figsize=(larg_cm / 2.54, (am + .1) / 2.54)); ax = fig.add_axes([.003, .05 / (am + .1), .66, am / (am + .1)]); ax.imshow(cinza, extent=e); M.cat(ax, nv, {**CN, 5: "#5b666d"}, e)
    c = P.groupby("voo")[["x", "y"]].mean(); ax.scatter((c.x - X0) / 1000, h / 100 - (Y1 - c.y) / 1000, s=17, facecolor="none", edgecolor="black", lw=1, zorder=8)
    ax.set_xlim(0, w / 100); ax.set_ylim(0, h / 100); ax.set_xticks([]); ax.set_yticks([]); [s.set_linewidth(.6) for s in ax.spines.values()]
    ax.plot([.4, 2.4], [.35, .35], color="black", lw=2.2, solid_capstyle="butt"); ax.text(1.4, .48, "2 km", ha="center", va="bottom", fontsize=7.5, bbox=dict(fc="white", ec="none", alpha=.8, pad=.8))
    ax.annotate("N", xy=(.965, .975), xytext=(.965, .895), xycoords="axes fraction", ha="center", va="center", fontsize=8.5, weight="bold", bbox=dict(boxstyle="circle,pad=.18", fc="white", ec="black", lw=.8), arrowprops=dict(fc="white", ec="black", width=2.4, headwidth=7, lw=.8))
    A = list(V["regiao"]["por_nivel_ha"].values())
    fig.legend(handles=[Patch(color=CN[i + 1], label=f"{r}\n{M.br(x, 0)} ha") for i, (r, x) in enumerate(zip(ROT, A))] + [Patch(color="#5b666d", label=f"Sem classificação\n{M.br(V['regiao']['fora_do_dominio_ha'], 0)} ha"),
               Patch(color="#c4c4c4", label="Mata, água, área urbana\ne outros usos"), plt.Line2D([], [], marker="o", ls="", mfc="none", mec="black", mew=1, ms=5, label="Voos de drone")],
               title="Nível pelo solo descoberto", title_fontproperties=dict(weight="bold", size=9), alignment="left", loc="center left", bbox_to_anchor=(.685, .5), frameon=False, fontsize=8.8, handlelength=1.2, labelspacing=.95)
    fig.savefig(destino, dpi=260, facecolor="white", pil_kwargs=dict(quality=88)); plt.close(fig)
    return destino
