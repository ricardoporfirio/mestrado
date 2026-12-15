"""Etapa 05 — mapas: por voo (RGB, drone a 10 m, satélite, regra antiga) e da região."""
import importlib.util
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

import cfg as S
from criterios_nivel import nivel


def carregar(nome, arq):
    sp = importlib.util.spec_from_file_location(nome, arq); m = importlib.util.module_from_spec(sp); sys.modules[nome] = m; sp.loader.exec_module(m)
    return m


CD = S.CD; M = carregar("mapas5", S.CODIGO_DRONE / "05_mapas.py")
CN = {i + 1: c for i, c in enumerate(CD.CORES_NIVEL)}; NIV = [*CD.NIVEIS]; br = M.br
from criterios_nivel import ROTULOS as ROT


def por_voo(P):
    d = S.RES / "mapas" / "por_voo"; d.mkdir(parents=True, exist_ok=True); rot = S.rotulo
    for v, q in P.groupby("voo"):
        l0, l1, c0, c1 = q.lin.min() - 1, q.lin.max() + 2, q.col.min() - 1, q.col.max() + 2; h, w = l1 - l0, c1 - c0
        def grade(x):
            a = np.zeros((h, w), "uint8"); ok = np.isfinite(x); a[q.lin[ok] - l0, q.col[ok] - c0] = nivel(x[ok]) + 1
            return a
        X0, Y1 = S.GRADE[0] + c0 * 10 - 6, S.GRADE[1] - l0 * 10           # −6 m: desfaz o ajuste drone × satélite para o RGB casar
        rgb, b = M.rgb_de(v, 4); ext = (0, w * 10, 0, h * 10)
        larg = 3.7; alt = larg * h / w; alt = min(max(alt, 1.6), 5.2); fig, ax = plt.subplots(1, 4, figsize=(4 * larg + .6, alt + 1.45))
        ax[0].imshow(rgb, extent=(b.left - X0, b.right - X0, b.bottom - Y1 + h * 10, b.top - Y1 + h * 10), interpolation="bilinear")
        for a, x in zip(ax[1:], (q.solo, q.satelite, q.regra_antiga)):
            M.cat(a, grade(x), CN, ext)
        s = lambda x: f"{br(np.nanmean(x), 0)}%"
        for a, t in zip(ax, ("RGB do drone", f"Drone em 10 × 10 m · solo {s(q.solo)}", f"Sentinel-2 + drone · solo {s(q.satelite)}", "Sentinel-2, regra antiga (NDVI)" if np.isfinite(q.regra_antiga).mean() > .5 else "Regra antiga: sem imagem limpa")):
            M.moldura(a, w * 10, h * 10, grade=False); a.set_title(t, fontsize=10.5, loc="left")
        H = fig.get_figheight(); fig.subplots_adjust(left=.01, right=.99, top=1 - .8 / H, bottom=.5 / H, wspace=.04)
        fig.text(.01, 1 - .3 / H, f"{S.NOME_AREA} — {rot(v)}", fontsize=15, weight="bold", va="center"); fig.text(.99, 1 - .3 / H, "Este voo não entrou no treino do modelo mostrado aqui", fontsize=10, ha="right", va="center", color=M.SUAVE)
        fig.legend(handles=[Patch(color=CN[i + 1], label=r) for i, r in enumerate(ROT)], loc="lower center", ncol=len(ROT), frameon=False, fontsize=9.5, handlelength=1.1)
        fig.savefig(d / f"{v}.png", dpi=130, facecolor="white"); plt.close(fig)


def regiao(P):
    g = S.RES / "geotiff"; le = lambda n: rasterio.open(g / n).read(1)
    nv, so, fo = le("nivel_solo_descoberto_10m.tif"), le("solo_descoberto_pct_10m.tif"), le("fora_do_dominio_10m.tif")
    with rasterio.open(S.DADOS / "agosto.tif") as s:
        a = s.read([3, 2, 1]).transpose(1, 2, 0)
    rgb = np.clip(a / .24, 0, 1) ** .75; cinza = .55 + .4 * rgb.mean(2, keepdims=True).repeat(3, 2); H, W = nv.shape; ext = (0, W / 100, 0, H / 100)
    c = P.groupby("voo")[["x", "y"]].mean(); cx, cy = (c.x - S.GRADE[0]) / 1000, H / 100 - (S.GRADE[1] - c.y) / 1000
    def base(t, sub):
        fig, ax = plt.subplots(figsize=(11.5, 11.2)); ax.set_xlim(0, W / 100); ax.set_ylim(0, H / 100); ax.set_aspect("equal"); ax.set_xlabel("Leste (km, relativo)", fontsize=9); ax.set_ylabel("Norte (km, relativo)", fontsize=9); ax.tick_params(labelsize=8)
        fig.subplots_adjust(left=.055, right=.985, top=.905, bottom=.1); fig.text(.055, .968, t, fontsize=16, weight="bold", va="center"); fig.text(.055, .936, sub, fontsize=10.5, color=M.SUAVE, va="center")
        ax.annotate("N", xy=(.965, .975), xytext=(.965, .91), xycoords="axes fraction", ha="center", va="center", fontsize=12, weight="bold", bbox=dict(boxstyle="circle,pad=.2", fc="white", ec="black"), arrowprops=dict(fc="white", ec="black", width=4, headwidth=11), zorder=9)
        return fig, ax
    FORA = CD.N_NIVEIS + 1; n = [(nv == i).sum() / 100 for i in range(1, FORA + 1)]; CR = {**CN, FORA: "#5b666d"}
    fig, ax = base(f"Solo descoberto no pasto ({S.NOME_AREA}), estimado pelo Sentinel-2 com base no drone", f"Pixel de 10 × 10 m · {br(sum(n), 0)} ha de pasto (ESA WorldCover) · cinza-claro: mata, água, cidade e outros usos"); ax.imshow(cinza, extent=ext)
    M.cat(ax, nv, CR, ext); ax.scatter(cx, cy, s=46, facecolor="none", edgecolor="black", lw=1.6, zorder=8)
    fig.legend(handles=[Patch(color=CN[i + 1], label=f"{r}: {br(n[i], 0)} ha") for i, r in enumerate(ROT)] + [Patch(color=CR[FORA], label=f"Diferente do que o drone mostrou: {br(n[-1], 0)} ha"), plt.Line2D([], [], marker="o", ls="", mfc="none", mec="black", mew=1.6, label="Voos de drone")], loc="lower center", ncol=3, frameon=False, fontsize=9.5, handlelength=1.1, columnspacing=1.3, bbox_to_anchor=(.52, .008))
    fig.savefig(S.RES / "mapas" / "regiao_nivel.png", dpi=170, facecolor="white"); plt.close(fig)
    fig, ax = base("Porcentagem de solo descoberto em cada pixel", "Escuro: áreas pouco parecidas com as que o drone mostrou, onde a estimativa tem menos apoio"); ax.imshow(cinza, extent=ext)
    cm = LinearSegmentedColormap.from_list("s", ["#f6ece4", "#d98b5f", "#7a2a0c"]); im = ax.imshow(np.where((so >= 0) & (fo == 1), so, np.nan), extent=ext, cmap=cm, vmin=0, vmax=60, interpolation="nearest")
    ax.imshow(np.where(fo == 2, 1, np.nan), extent=ext, cmap=ListedColormap(["#3d4a52"]), interpolation="nearest"); q = fig.colorbar(im, cax=fig.add_axes([.3, .035, .4, .014]), orientation="horizontal", ticks=[0, 10, 20, 30, 60]); q.ax.set_xticklabels(["0%", "10%", "20%", "30%", "60% ou mais"]); q.outline.set_visible(False)
    fig.savefig(S.RES / "mapas" / "regiao_solo_pct.png", dpi=170, facecolor="white"); plt.close(fig)


def dispersao(P):
    v = P.groupby("voo")[["solo", "satelite", "regra_antiga"]].mean(); fig, ax = plt.subplots(figsize=(6.2, 6)); ax.plot([0, 70], [0, 70], color="#55635c", lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.scatter(v.solo, v.satelite, s=52, color="#17553a", edgecolor="white", lw=1.5, zorder=3)
    for k, r in v.iterrows():
        if abs(r.solo - r.satelite) > 6 or r.solo > 40:
            ax.annotate(k.split("_")[-1], (r.solo, r.satelite), xytext=(6, -9 if r.satelite < r.solo else 5), textcoords="offset points", fontsize=8.5)
    ax.set_xlim(-1, 70); ax.set_ylim(-1, 70); ax.set_aspect("equal"); ax.grid(color="#e3e7e5", lw=.7); ax.set_axisbelow(True); [x.set_visible(False) for x in ax.spines.values()]; ax.tick_params(length=0)
    ax.set_xlabel("Solo descoberto medido pelo drone (% do voo)"); ax.set_ylabel("Estimado pelo satélite, sem usar esse voo (%)"); ax.set_title("Cada ponto é um voo; tracejado: valores iguais", fontsize=10.5, loc="left", weight="normal"); fig.tight_layout()
    fig.savefig(S.RES / "mapas" / "drone_x_satelite_por_voo.png", dpi=170, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    P = pd.read_csv(S.RES / "tabelas" / "pixels_validacao.csv"); por_voo(P); regiao(P); dispersao(P)
    with zipfile.ZipFile(S.RES / "mapas.zip", "w", zipfile.ZIP_STORED) as z:
        [z.write(f, f.relative_to(S.RES / "mapas")) for f in sorted((S.RES / "mapas").rglob("*.png"))]
    print("ok")
