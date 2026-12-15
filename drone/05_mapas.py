"""Etapa 05 — mapas por voo e gráficos.

mapas_comparacao/  RGB × nível de degradação (Tabela 5.4), lado a lado, mesmo formato das versões anteriores
mapas_detalhe/     cobertura a 0,10 m, altura, % de solo, % de indesejáveis, nível e risco
graficos/          composição da cobertura e níveis por voo
"""
import argparse
import zipfile
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

import cobertura as K
import config as C

TXT, SUAVE = "#1f2d27", "#4a5852"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TXT, "axes.labelcolor": TXT, "axes.titleweight": "bold"})
NIV = dict(zip(range(1, C.COD_SEM_AVALIACAO + 1), [*C.NIVEIS, "Duvidosa (vegetação > 1 m)", "Sem avaliação"]))
CN = {**{i + 1: c for i, c in enumerate(C.CORES_NIVEL)}, C.COD_DUVIDOSA: C.COR_DUVIDOSA, C.COD_SEM_AVALIACAO: "#9aa0a0"}
LEGENDA = range(1, C.COD_DUVIDOSA + 1)                 # níveis + duvidosa
COLUNAS_CEL = [f"cel_{C.chave(n)}_pct" for n in [*C.NIVEIS, "Duvidosa"]]
br = lambda v, c=1: f"{v:,.{c}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def ler(p, b=1):
    with rasterio.open(p) as s:
        return (s.read(b) if b else s.read()), s.bounds


def moldura(ax, w, h, grade=True):
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.set_facecolor("#e9ecea")
    if grade:
        p = next(v for v in (10, 20, 50, 100, 200) if max(w, h) / v <= 8)
        ax.set_xticks(np.arange(0, w + 1e-6, p)); ax.set_yticks(np.arange(0, h + 1e-6, p))
        ax.tick_params(labelsize=8, colors=SUAVE, length=2); ax.grid(color="white", lw=.5, alpha=.45); ax.set_axisbelow(False)
    else:
        ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#9aa6a0")


def cat(ax, z, cores, ext, **k):
    n = max(cores)
    cm = ListedColormap(["#00000000"] + [cores.get(i, "#00000000") for i in range(1, n + 1)])
    ax.imshow(z, extent=ext, cmap=cm, norm=BoundaryNorm(np.arange(-.5, n + 1), n + 1), interpolation="nearest", **k)


def rgb_de(voo, passo):
    a, b = ler(C.PROC / voo / "rgb_eq.tif", None)
    h, w = a.shape[1] // passo * passo, a.shape[2] // passo * passo
    a = a[:, :h, :w].reshape(3, h // passo, passo, w // passo, passo).mean((2, 4)).astype("uint8").transpose(1, 2, 0)
    vazio = a.sum(2) == 0
    p0, p1 = np.percentile(a[~vazio], [1, 99])                # brilho só para exibição, igual nas três bandas
    a = np.clip((a.astype("float32") - p0 * .6) / (p1 - p0 * .6) * 235, 1, 255).astype("uint8")
    return np.dstack([a, np.where(vazio, 0, 255).astype("uint8")]), b


def recorte(mapa, b):
    l, c = np.nonzero(mapa)
    m = 3
    l0, l1, c0, c1 = max(0, l.min() - m), l.max() + 1 + m, max(0, c.min() - m), c.max() + 1 + m
    q = C.CELULA
    return (b.left + c0 * q, b.top - l1 * q, b.left + c1 * q, b.top - l0 * q)      # x0, y0, x1, y1


def comparacao(r):
    voo = r["voo"]
    z, b = ler(C.RES / "geotiff" / f"{voo}_nivel_degradacao.tif")
    rgb, rb = rgb_de(voo, 2)
    x0, y0, x1, y1 = recorte(z, b); w, h = x1 - x0, y1 - y0
    e = lambda q: (q.left - x0, q.right - x0, q.bottom - y0, q.top - y0)
    alto = np.clip(15 * .44 * h / w, 2.6, 8.6)                 # painel na proporção do voo
    H = alto + 2.75
    fy = lambda p: p / H                                       # polegadas a partir da base
    fig = plt.figure(figsize=(15, H))
    A, B = fig.add_axes([.045, fy(1.35), .44, fy(alto)]), fig.add_axes([.53, fy(1.35), .44, fy(alto)])
    for ax in (A, B):
        ax.imshow(rgb, extent=e(rb), interpolation="bilinear", zorder=0)
        for cor, lw in (("black", 2), ("white", .9)):
            ax.contour((z > 0).astype(float), levels=[.5], colors=cor, linewidths=lw, extent=e(b), origin="upper", zorder=3)
        moldura(ax, w, h); ax.set_xlabel("Leste (m, relativo)", fontsize=9, color=SUAVE)
    cat(B, z, CN, e(b), alpha=.78, zorder=2)
    moldura(B, w, h)
    A.set_title("RGB do voo (ortomosaico)", fontsize=12.5, loc="left"); A.set_ylabel("Norte (m, relativo)", fontsize=9, color=SUAVE)
    B.set_title("Nível de degradação (Embrapa 2026, Tabela 5.4)", fontsize=12.5, loc="left")
    A.annotate("N", xy=(.965, 1 - .1 / alto), xytext=(.965, 1 - .72 / alto), xycoords="axes fraction", ha="center", va="center", fontsize=12, weight="bold", color="black",
               bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="black"), arrowprops=dict(fc="white", ec="black", width=4, headwidth=11), zorder=6)
    d = pd.Timestamp(r["data"]).strftime("%d/%m/%Y")
    fig.text(.045, 1 - fy(.36), f"{C.NOME_AREA} — {r['ponto']}", fontsize=18, weight="bold", va="center")
    fig.text(.045, 1 - fy(.74), f"Voo de {d}  ·  {br(r['area_mapeada_ha'], 2)} ha mapeados  ·  solo descoberto {br(r['solo_pct'], 0)}%  ·  plantas indesejáveis "
                         f"{br(r['indesejaveis_pct'], 0)}%  ·  plantas desejáveis {br(r['desejaveis_pct'], 0)}%", fontsize=11, color="#444", va="center")
    fig.text(.97, 1 - fy(.36), f"Voo inteiro: {r['nivel'].upper()}", fontsize=14, weight="bold", ha="right", va="center")
    v = z[(z > 0) & (z < C.COD_SEM_AVALIACAO)]
    passo = min(.165, .9 / len(LEGENDA))
    for i in LEGENDA:
        x = .045 + (i - 1) * passo
        fig.patches.append(plt.Rectangle((x, fy(.5)), .014, fy(.2), color=CN[i], transform=fig.transFigure, figure=fig))
        fig.text(x + .018, fy(.6), f"{NIV[i]}: {br(100 * (v == i).mean(), 0)}%", fontsize=10, va="center")
    fig.text(.045, fy(.22), "Células de 2,5 m; % de células. Percentuais de cobertura sobre a área avaliada, sem a vegetação duvidosa. Cobertura classificada por imagem e "
                        "altura do drone; plantas indesejáveis precisam de confirmação em campo.", fontsize=8.5, color="#666", va="center")
    fig.savefig(C.RES / "mapas_comparacao" / f"{voo}.png", dpi=140, facecolor="white"); plt.close(fig)


def detalhe(r):
    voo = r["voo"]
    z, b = ler(C.RES / "geotiff" / f"{voo}_nivel_degradacao.tif")
    rk, _ = ler(C.RES / "geotiff" / f"{voo}_risco.tif")
    fa, _ = ler(C.RES / "geotiff" / f"{voo}_fatores.tif", None)
    cob, cb = ler(C.PROC / voo / "cobertura.tif")
    alt, ab = ler(C.PROC / voo / "alturas_refinadas.tif", 2)
    x0, y0, x1, y1 = recorte(z, b); w, h = x1 - x0, y1 - y0
    e = lambda q: (q.left - x0, q.right - x0, q.bottom - y0, q.top - y0)
    fig, axs = plt.subplots(2, 3, figsize=(17, 4.2 + 11.2 * min(1.15, h / w)))
    H = fig.get_figheight()
    fig.subplots_adjust(left=.02, right=.98, top=1 - 1.25 / H, bottom=.95 / H, wspace=.05, hspace=.22)
    cs = LinearSegmentedColormap.from_list("solo", ["#f6ece4", "#d98b5f", "#7a2a0c"])
    ci = LinearSegmentedColormap.from_list("ind", ["#f3eaf6", "#b878cc", "#54106b"])
    ch = LinearSegmentedColormap.from_list("alt", ["#f1f5f2", "#8fc3a5", "#1f6b4a"])
    ax = axs[0, 0]; cat(ax, cob, C.CORES_COBERTURA, e(cb))
    ax.set_title("Cobertura do solo (pixels de 0,10 m)", fontsize=11.5, loc="left")
    ax.legend(handles=[Patch(color=c, label=K.CLASSES[k][2].split(" (")[0] if k != 5 else "Duvidosa (> 1 m)") for k, c in C.CORES_COBERTURA.items()],
              loc="upper center", bbox_to_anchor=(.5, -.01), ncol=3, fontsize=8, frameon=False, handlelength=1.1, columnspacing=1.1)
    ax = axs[0, 1]; a = np.where(np.isfinite(alt), np.clip(alt, 0, None), np.nan)
    im = ax.imshow(np.where(a <= C.ALTURA_DUVIDOSA, a, np.nan), extent=e(ab), cmap=ch, vmin=0, vmax=1, interpolation="nearest")
    cat(ax, (np.nan_to_num(a) > C.ALTURA_DUVIDOSA).astype("uint8"), {1: C.COR_DUVIDOSA}, e(ab))
    ax.set_title("Altura da vegetação (m); roxo = acima de 1 m", fontsize=11.5, loc="left"); barra(fig, ax, im)
    for ax, k, cm, t, lim in ((axs[0, 2], 0, cs, "Solo descoberto (%)", C.LIM_SOLO), (axs[1, 0], 1, ci, "Plantas indesejáveis (%)", C.LIM_INDESEJAVEIS)):
        im = ax.imshow(fa[k], extent=e(b), cmap=cm, vmin=0, vmax=60, interpolation="nearest"); ax.set_title(t, fontsize=11.5, loc="left"); barra(fig, ax, im, ["0", "10", "20", "30", "60 ou mais"], [0, 10, 20, 30, 60])
    cat(axs[1, 1], z, CN, e(b)); axs[1, 1].set_title("Nível de degradação (Tabela 5.4)", fontsize=11.5, loc="left")
    axs[1, 1].legend(handles=[Patch(color=CN[i], label=NIV[i]) for i in LEGENDA], loc="upper center", bbox_to_anchor=(.5, -.01), ncol=3, fontsize=8, frameon=False, handlelength=1.1)
    cat(axs[1, 2], rk, {**C.CORES_RISCO, 4: C.COR_DUVIDOSA}, e(b)); axs[1, 2].set_title("Risco (condição 75% + meio físico 25%)", fontsize=11.5, loc="left")
    axs[1, 2].legend(handles=[Patch(color=C.CORES_RISCO[i], label=l) for i, l in ((1, "Baixo"), (2, "Intermediário"), (3, "Alto"))] + [Patch(color=C.COR_DUVIDOSA, label="Duvidosa")],
                     loc="upper center", bbox_to_anchor=(.5, -.01), ncol=4, fontsize=8, frameon=False, handlelength=1.1)
    for ax in axs.flat:
        moldura(ax, w, h, grade=False)
    fig.text(.02, 1 - .35 / H, f"{C.NOME_AREA} — {r['ponto']}: como o nível foi obtido", fontsize=16, weight="bold", va="center")
    fig.text(.02, 1 - .72 / H, f"Voo de {pd.Timestamp(r['data']).strftime('%d/%m/%Y')} · {br(r['area_mapeada_ha'], 2)} ha · declividade média {br(r['declividade_pct'], 0)}% · "
                               f"vegetação duvidosa (> 1 m) em {br(r['duvidosa_pct'], 0)}% da área", fontsize=10.5, color=SUAVE, va="center")
    fig.savefig(C.RES / "mapas_detalhe" / f"{voo}.png", dpi=115, facecolor="white"); plt.close(fig)


def barra(fig, ax, im, rot=None, t=None):
    c = ax.inset_axes([.2, -.045, .6, .022])
    q = fig.colorbar(im, cax=c, orientation="horizontal", ticks=t); c.tick_params(labelsize=8, length=2)
    if rot:
        c.set_xticklabels(rot)
    else:
        c.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    q.outline.set_visible(False)


def graficos(R):
    r = R.sort_values(["desejaveis_pct"]).reset_index(drop=True)
    y = np.arange(len(r))[::-1]
    fig, ax = plt.subplots(figsize=(11, .33 * len(r) + 2.1))
    esq = np.zeros(len(r))
    for k, c, l in (("solo_pct", 3, "Solo descoberto"), ("indesejaveis_pct", 4, "Plantas indesejáveis"), ("seca_pct", 2, "Forrageira seca / palha"), ("verde_pct", 1, "Forrageira verde")):
        ax.barh(y, r[k], left=esq, height=.66, color=C.CORES_COBERTURA[c], edgecolor="white", linewidth=1.5, label=l); esq += r[k]
    ax.set_yticks(y, [f"{p}  ·  {n}" for p, n in zip(r.ponto, r.nivel)], fontsize=9); ax.set_xlim(0, 100); ax.set_ylim(-.6, len(r) - .4)
    ax.set_xlabel("% da área avaliada (sem a vegetação duvidosa, > 1 m)", fontsize=9.5)
    acabar(fig, ax, "Cobertura do solo por voo, do mais para o menos degradado", 4); fig.savefig(C.RES / "graficos" / "cobertura_por_voo.png", dpi=150, facecolor="white"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, .33 * len(r) + 2.1)); esq = np.zeros(len(r))
    for i, k in zip(LEGENDA, COLUNAS_CEL):
        ax.barh(y, r[k], left=esq, height=.66, color=CN[i], edgecolor="white", linewidth=1.5, label=NIV[i]); esq += r[k]
    ax.set_yticks(y, r.ponto, fontsize=9); ax.set_xlim(0, 100); ax.set_ylim(-.6, len(r) - .4); ax.set_xlabel("% das células de 2,5 m", fontsize=9.5)
    acabar(fig, ax, "Nível de degradação das células por voo", len(LEGENDA)); fig.savefig(C.RES / "graficos" / "niveis_por_voo.png", dpi=150, facecolor="white"); plt.close(fig)


def acabar(fig, ax, t, ncol):
    H = fig.get_figheight()
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#b9c2bd"); ax.tick_params(length=0); ax.grid(axis="x", color="#e3e7e5", lw=.8); ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0, 1, 1 - .85 / H))
    fig.text(.012, 1 - .28 / H, t, fontsize=12.5, weight="bold", va="center")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(.005, 1 - .63 / H), ncol=ncol, frameon=False, fontsize=9, handlelength=1.1, columnspacing=1.4)


def um(r):
    comparacao(r); detalhe(r)
    return r["ponto"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--voo", action="append"); ap.add_argument("--processos", type=int, default=6); a = ap.parse_args()
    for p in ("mapas_comparacao", "mapas_detalhe", "graficos"):
        (C.RES / p).mkdir(parents=True, exist_ok=True)
    R = pd.read_csv(C.RES / "tabelas" / "resumo_voos.csv")
    graficos(R)
    L = [r for r in R.to_dict("records") if not a.voo or r["ponto"] in a.voo]
    with ProcessPoolExecutor(a.processos) as ex:
        for p in ex.map(um, L):
            print("mapas", p, flush=True)
    with zipfile.ZipFile(C.RES / "mapas.zip", "w", zipfile.ZIP_STORED) as zf:
        for p in ("mapas_comparacao", "mapas_detalhe"):
            for f in sorted((C.RES / p).glob("*.png")):
                zf.write(f, f"{p}/{f.name}")
        zf.write(C.RES / "tabelas" / "resumo_voos.csv", "resumo_voos.csv")


if __name__ == "__main__":
    main()
