"""Etapa 07 — PDF resumido (metodologia e resultados em tópicos), com números lidos das tabelas."""
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config as C
import criterios as Cr
import pdf_satelite as Sat

spec = importlib.util.spec_from_file_location("mapas5", Path(__file__).with_name("05_mapas.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
def _fontes():
    """Liberation Sans (parecida com Arial) se estiver instalada; senão a DejaVu Sans que vem com o matplotlib."""
    for d in (Path("/usr/share/fonts/liberation-fonts"), Path("/usr/share/fonts/truetype/liberation"), Path("/usr/share/fonts/liberation"),
              Path("/usr/share/fonts/TTF"), Path("C:/Windows/Fonts"), Path("/Library/Fonts")):
        if (d / "LiberationSans-Regular.ttf").exists():
            return "Liberation Sans", [d / f"LiberationSans-{a}.ttf" for a in ("Regular", "Bold", "Italic", "BoldItalic")]
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return "DejaVu Sans", [d / f"DejaVuSans{a}.ttf" for a in ("", "-Bold", "-Oblique", "-BoldOblique")]


FAMILIA, _arqs = _fontes()
for n, f in zip(("L", "LB", "LI", "LBI"), _arqs):
    pdfmetrics.registerFont(TTFont(n, str(f))); fm.fontManager.addfont(str(f))
pdfmetrics.registerFontFamily("L", normal="L", bold="LB", italic="LI", boldItalic="LBI")
plt.rcParams.update({"font.family": FAMILIA})
TAB, FIG = C.RES / "tabelas", C.RES / "graficos"
br = M.br
VERDE, TEXTO, SUAVE, LINHA = colors.HexColor("#17553a"), colors.HexColor("#1f2d27"), colors.HexColor("#55635c"), colors.HexColor("#cfd8d3")
LARG = A4[0] - 4 * cm - 12          # margens de 2 cm e folga interna do quadro


def est(nome, **k):
    return ParagraphStyle(nome, **{**dict(fontName="L", fontSize=10, leading=14, textColor=TEXTO, alignment=TA_LEFT), **k})


PRETO = colors.black
TIT = est("t", fontName="LB", fontSize=14, leading=18, textColor=PRETO, alignment=TA_CENTER, spaceAfter=8)
SUB = est("s", fontSize=11, leading=15, textColor=PRETO, alignment=TA_CENTER)
H1 = est("h1", fontName="LB", fontSize=12, leading=16, textColor=PRETO, spaceBefore=12, spaceAfter=5, keepWithNext=1)
P = est("p", fontSize=11, leading=15.5, textColor=PRETO, alignment=TA_JUSTIFY, spaceAfter=6)
TOP = est("top", fontSize=11, leading=15.5, textColor=PRETO, alignment=TA_JUSTIFY, leftIndent=14, bulletIndent=2, spaceAfter=4.5)
LEG = est("leg", fontSize=9.5, leading=12, textColor=PRETO, alignment=TA_CENTER, spaceAfter=3, keepWithNext=1)
FON = est("fon", fontSize=9, leading=11, textColor=PRETO, alignment=TA_CENTER, spaceAfter=9)
CEL, CAB = est("c", fontSize=8.6, leading=10.2, textColor=PRETO), est("cb", fontName="LB", fontSize=8.6, leading=10.2, textColor=PRETO)
CELD, CABD = est("cd", parent=CEL, fontSize=8.6, leading=10.2, textColor=PRETO, alignment=TA_RIGHT), est("cbd", fontName="LB", fontSize=8.6, leading=10.2, textColor=PRETO, alignment=TA_RIGHT)
AUTOR, ORIENTADOR = C.AUTOR, C.ORIENTADOR
EXT = ["nenhum", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez"]
ext = lambda n: EXT[n] if n < len(EXT) else str(n)
ADJ = {"Ausente": "ausente", "Baixa": "baixo", "Moderada": "moderado", "Forte": "forte"}
adj = lambda n: ADJ.get(n, n.lower())


def topico(texto, titulo=""):
    return Paragraph((f"<b>{titulo}:</b> " if titulo else "") + texto, TOP, bulletText="•")


def tabela(linhas, larg, extra=(), direita=()):
    t = Table([[Paragraph(x, ((CABD if j in direita else CAB) if i == 0 else (CELD if j in direita else CEL))) for j, x in enumerate(l)] for i, l in enumerate(linhas)], colWidths=larg, repeatRows=1)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEABOVE", (0, 0), (-1, 0), .9, PRETO), ("LINEBELOW", (0, 0), (-1, 0), .6, PRETO), ("LINEBELOW", (0, -1), (-1, -1), .9, PRETO),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4), *extra]))
    return t


def fig_cobertura(R):
    r = R.sort_values("desejaveis_pct").reset_index(drop=True); y = np.arange(len(r))[::-1]
    fig, ax = plt.subplots(figsize=(17 / 2.54, 13.2 / 2.54)); esq = np.zeros(len(r))
    for k, c, l in (("solo_pct", 3, "Solo descoberto"), ("indesejaveis_pct", 4, "Plantas indesejáveis"), ("seca_pct", 2, "Capim seco ou palha"), ("verde_pct", 1, "Capim verde")):
        ax.barh(y, r[k], left=esq, height=.7, color=C.CORES_COBERTURA[c], edgecolor="white", linewidth=1, label=l); esq += r[k]
    for yy, s in zip(y, r.solo_pct):
        if s >= 8:
            ax.text(s - .8, yy - .02, br(s, 0), ha="right", va="center", fontsize=7.6, color="white", weight="bold")
    ax.set_yticks(y, r.ponto, fontsize=8.2); ax.set_xlim(0, 100); ax.set_ylim(-.6, len(r) - .4); ax.set_xlabel("% da área avaliada", fontsize=8.5, color="#55635c")
    ax.tick_params(length=0, labelsize=8.2); ax.grid(axis="x", color="#e3e7e5", lw=.7); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    lim = np.cumsum([(r.nivel == n).sum() for n in reversed(C.NIVEIS)]); ini = 0
    for n, f in zip(reversed(C.NIVEIS), lim):
        if f > ini:
            ax.text(101.5, len(r) - 1 - (ini + f - 1) / 2, n, fontsize=9, weight="bold", va="center", color="#1f2d27")
            if f < len(r):
                ax.plot([-.5, 112], [len(r) - f - .5] * 2, color="#8d9a94", lw=.8, clip_on=False)
        ini = f
    ax.legend(loc="lower left", bbox_to_anchor=(-.01, 1.0), ncol=4, frameon=False, fontsize=8.4, handlelength=1.1, columnspacing=1.4)
    fig.subplots_adjust(left=.135, right=.885, top=.945, bottom=.075)
    d = FIG / "pdf_cobertura.png"; fig.savefig(d, dpi=220, facecolor="white"); plt.close(fig)
    return d


ALT_MAX = 5.15       # cm, altura máxima de cada imagem dos pares


def par(r, alt_max=ALT_MAX):
    """RGB (esquerda) e nível de degradação (direita) do voo, lado a lado, na mesma escala."""
    z, b = M.ler(C.RES / "geotiff" / f"{r.voo}_nivel_degradacao.tif"); x0, y0, x1, y1 = M.recorte(z, b); w, h = x1 - x0, y1 - y0
    cm_l = LARG / cm; larg = min((cm_l - .5) / 2, alt_max * w / h); alt = larg * h / w
    rgb, rb = M.rgb_de(r.voo, max(2, int(round(w / .05 / (larg / 2.54 * 230))))); e = lambda q: (q.left - x0, q.right - x0, q.bottom - y0, q.top - y0)
    pe = .42; tot = alt + pe; fig = plt.figure(figsize=(cm_l / 2.54, tot / 2.54)); folga = cm_l / 2 - larg
    for k, x in enumerate((folga / 2, cm_l / 2 + folga / 2)):
        ax = fig.add_axes([x / cm_l, pe / tot, larg / cm_l, alt / tot]); ax.imshow(rgb, extent=e(rb), interpolation="bilinear")
        if k:
            M.cat(ax, z, M.CN, e(b), alpha=.82)
        M.moldura(ax, w, h, grade=False); ax.set_facecolor("white")
        for s_ in ax.spines.values():
            s_.set_visible(False)
        m = 50 * larg / w                                  # 50 m em cm, abaixo da imagem
        fig.add_artist(plt.Line2D([(x + .1) / cm_l, (x + .1 + m) / cm_l], [.2 / tot] * 2, color="black", lw=1.8, solid_capstyle="butt"))
        fig.text((x + .25 + m) / cm_l, .2 / tot, "50 m", ha="left", va="center", fontsize=7.5)
    d = FIG / "pdf_pares"; d.mkdir(exist_ok=True); d = d / f"{r.voo}.jpg"
    fig.savefig(d, dpi=230, facecolor="white", pil_kwargs=dict(quality=88)); plt.close(fig)
    return img(d)


ANEXO_B = []          # página em que começa o anexo de mapas


class Legenda(Flowable):
    """Legenda dos níveis, centralizada."""
    def __init__(self, marca=False):
        super().__init__(); self.marca = marca

    def wrap(self, w, h):
        self.w = w
        return w, 15

    def draw(self):
        if self.marca:
            ANEXO_B.append(self.canv.getPageNumber())
        itens = [(M.CN[i], M.NIV[i]) for i in M.LEGENDA]; c = self.canv
        tam = [11 + pdfmetrics.stringWidth(n, "L", 9) + 14 for _, n in itens]; x = (self.w - sum(tam) + 14) / 2
        for (cor, n), t in zip(itens, tam):
            c.setFillColor(colors.HexColor(cor)); c.rect(x, 3, 8, 8, stroke=0, fill=1); c.setFillColor(PRETO); c.setFont("L", 9); c.drawString(x + 11, 3.8, n); x += t


def e_(g):
    p = [x.replace(" ", "\u00a0") for x in g.ponto]
    return p[0] if len(p) == 1 else ", ".join(p[:-1]) + " e " + p[-1]


def img(d, fracao=1.0):
    i = Image(str(d)); f = LARG * fracao / i.imageWidth; i.drawWidth, i.drawHeight = LARG * fracao, i.imageHeight * f
    return i


def rodape(c, doc):
    if doc.page > 1:
        c.saveState(); c.setFont("L", 10); c.drawRightString(A4[0] - 2 * cm - 6, A4[1] - 1.25 * cm, str(doc.page)); c.restoreState()
    if ANEXO_B and doc.page > ANEXO_B[0]:                  # repete a legenda no pé das páginas de mapas
        g = Legenda(); g.canv = c; g.w = LARG; c.saveState(); c.translate(2 * cm + 6, 1.1 * cm); g.draw(); c.restoreState()


def main():
    R = pd.read_csv(TAB / "resumo_voos.csv"); inv = pd.read_csv(TAB / "inventario_voos.csv"); V = json.loads((TAB / "validacao_cobertura.json").read_text())
    cel = pd.read_csv(C.RAIZ / "dados" / "celulas.csv.gz"); voo = {v: json.loads((C.PROC / v / "voo.json").read_text()) for v in R.voo}
    arq_ant = C.ANTERIOR / "tabelas" / "resumo_campanhas.csv" if C.ANTERIOR else None
    ant = pd.read_csv(arq_ant) if arq_ant and arq_ant.exists() else pd.DataFrame(columns=["campanha", "area_ha"])
    ant = ant[ant.campanha.str.split("/").str[-1].isin(R.voo)].assign(v=lambda x: x.campanha.str.split("/").str[-1]).drop_duplicates("v")
    A, sn, sv = V["acerto_sem_duvidosa"], V["solo_modelo_novo"], V["solo_regra_ndvi_03"]; m = A["matriz_linhas_referencia"]
    G = {n: R[R.nivel == n].sort_values("desejaveis_pct") for n in C.NIVEIS}; lst = lambda n: ", ".join(G[n].ponto)
    av = R.area_avaliada_ha; st, it = (R.solo_pct * av).sum() / av.sum(), (R.indesejaveis_pct * av).sum() / av.sum()
    TOP, tl = C.TOPO, C.TOPO.lower(); ft = G[TOP]; foco = R[R.ponto == C.EXEMPLO_FOCO].iloc[0] if (R.ponto == C.EXEMPLO_FOCO).any() else None
    sl = lambda a, b: cel[(cel.pct > a) & (cel.pct <= b)].solo.mean()
    muda = R[R.nivel != R.nivel_duvidosa_indesejavel]
    disp = 100 * np.median([voo[v]["dispersao_dsm_mediana_m"] for v in R.voo]); real = sum(voo[v]["area_mapeada_ha"] for v in R.voo)
    inc = inv[inv.situacao == "incompleto"]; falta = inv[inv.situacao == "sem fotos no disco"]
    voc = int(falta.voo.str.lower().str.contains("vocoroca|voçoroca").sum())
    dv = pd.to_datetime(R.data); d0, d1 = dv.min(), dv.max()
    MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]
    periodo = (f"em {d0.day} de {MESES[d0.month - 1]} de {d0.year}" if d0 == d1 else f"entre {d0.day} e {d1.day} de {MESES[d1.month - 1]} de {d1.year}"
               if (d0.month, d0.year) == (d1.month, d1.year) else f"entre {d0:%d/%m/%Y} e {d1:%d/%m/%Y}")
    soma = Cr.nivel_por_limites(R.solo_pct + R.indesejaveis_pct, C.LIM_SOMA, True); msoma = R[[C.NIVEIS[int(k)] != n for k, n in zip(soma, R.nivel)]]
    exd = [R[R.ponto == p].iloc[0] for p in C.EXEMPLOS_DRONE if (R.ponto == p).any()]
    cita = "(MARTINS et al., 2026)"
    VS, PS, SV = Sat.dados(); Ra, Rn, Rm, Rt, Rg = (VS[k] for k in ("regra_antiga_ndvi", "ndvi_calibrado_drone", "modelo_drone_satelite", "modelo_todos_os_pixels", "regiao"))
    sub = (SV.drone - SV.satelite).sort_values(ascending=False).index[:2]; sub = [SV.loc[i] for i in sub]; rotv = lambda v: C.rotulo(v)
    mt = np.array(Rt["matriz"]); hn = Rg["por_nivel_ha"]; hc = sum(hn.values()); pv = VS["por_voo"]; svo = lambda f: SV[SV.voo.str.endswith("_" + f)].iloc[0]
    ls = lambda n, x: [n, br(x["r2"], 2), br(x["rmse"], 0), f"{br(100 * x['forte_acha'], 0)}%", f"{br(100 * x['acerto_nivel'], 0)}%"]
    meio = list(reversed(C.MEIO))                              # do mais para o menos grave
    contagem = (", ".join([f"{len(G[TOP])} ficaram com degradação {tl}", *(f"{len(G[n])} com {n.lower()}" for n in meio[:-1])])
                + (f" e {len(G[meio[-1]])} com {meio[-1].lower()}" if meio else "") + f". Nos outros {len(G[C.NIVEIS[0]])} a degradação foi considerada {C.NIVEIS[0].lower()}.")
    if meio:
        quais = f"Os de nível {adj(meio[0])} foram {e_(G[meio[0]])}" + "".join((", e " if k == len(meio) - 2 else ", ") + f"os de nível {adj(n)}, {e_(G[n])}" for k, n in enumerate(meio[1:])) + ". "
    else:
        quais = ""
    acerto = lambda k: br(100 * mt[k, k] / mt[k].sum(), 0) if mt[k].sum() else "—"
    sat_meio = ("" if not C.MEIO else f", e o do meio teve {acerto(1)}% de acerto ({adj(C.MEIO[0])})" if len(C.MEIO) == 1 else
                ", mas os do meio se confundem muito: " + C.juntar(f"{acerto(k)}% no {adj(n)}" for k, n in enumerate(C.MEIO, 1)))
    S = [Paragraph(C.TITULO_PDF.upper(), TIT),
         Paragraph(AUTOR, SUB), Paragraph(f"Orientador: {ORIENTADOR}", SUB), Paragraph(C.PROGRAMA, SUB), Paragraph(C.LOCAL_DATA, SUB), Spacer(1, 12),
         Paragraph(f"Este resumo mostra como foi feita a fase 2 ({C.NOME_AREA}) e o que saiu de resultado. Nesta rodada usei somente os voos dessa área e troquei os critérios anteriores, que eram limiares de NDVI e SAVI, pelos do capítulo de Mata Atlântica do livro da Embrapa {cita}. "
                   f"Dos {len(R)} voos, {contagem} Depois, usei esse mapa do drone para treinar a classificação de imagens do Sentinel-2 na mesma região (seção 3).", P),
         Paragraph("1 METODOLOGIA", H1),
         topico(f"{len(R)} voos do Mavic 3 Multiespectral, com RTK, feitos {periodo}, no começo da seca, que é a época indicada no livro." + (f" A base tem {len(inv)} voos, mas {ext(len(falta))} estão sem as fotos e ficaram de fora." if len(falta) else ""), "Imagens"),
         topico(f"as fotos de cada voo foram alinhadas e ortorretificadas. O mosaico RGB ficou com {br(100 * C.RES_RGB, 0)} cm de resolução e o multiespectral com {br(100 * C.RES_MS, 0)} cm. Em alguns voos a luz mudou no meio do caminho, então o brilho foi corrigido entre uma foto e outra.", "Ortomosaicos"),
         topico("é a diferença entre o modelo de superfície e o modelo de terreno, os dois gerados a partir das próprias fotos. O que passou de 1 m foi tratado como duvidoso e ficou fora das porcentagens, porque as forrageiras das tabelas do livro são manejadas a no máximo 60 cm. Pode ser árvore, arbusto ou capim passado, e só dá para saber indo a campo.", "Altura da vegetação"),
         topico(f"cada pixel de {br(100 * C.RES_MS, 0)} cm foi classificado em capim verde, capim seco ou palha, solo descoberto, planta indesejável, árvore ou arbusto, e outros. Usei o Extra Trees, que é parecido com o Random Forest, e as variáveis foram cor, índices de vegetação, textura e altura. O treinamento teve {V['pontos_treino']} pontos marcados nas fotos originais, todos do Rio Doce.", "Classificação da cobertura"),
         topico(f"segui a Tabela 5.4 do livro (Tabela 1), para o voo inteiro e também para células de {br(C.CELULA, 1)} m, que são as que aparecem nos mapas. Quando um indicador dava um nível e outro dava outro, fiquei com o pior.", "Nível de degradação"),
         KeepTogether([Spacer(1, 4), Paragraph("Tabela 1 – Limites de cada nível de degradação", LEG),
          tabela([["Indicador", *C.NIVEIS], *C.tabela_livro("pdf")], [LARG * x for x in (.28, *[.72 / C.N_NIVEIS] * C.N_NIVEIS)]), Spacer(1, 3), Paragraph("Fonte: adaptado de Martins et al. (2026).", FON)]),
         topico(f"mantive o índice da versão anterior, com peso de {br(100 * Cr.pesos()[0]['condicao'], 0)}% para a cobertura e de {br(100 - 100 * Cr.pesos()[0]['condicao'], 0)}% para declividade, solo e orientação da encosta.", "Índice de risco"),
         topico(f"{A['n']} pontos sorteados ficaram fora do treinamento e foram usados para calcular a acurácia. Os mapas também foram comparados com o RGB dos voos.", "Validação"),
         topico("o processamento, inclusive o do satélite, foi programado com apoio de uma IA (Claude), que também marcou nas fotos os pontos de treinamento e de validação. Essa marcação ainda precisa ser revisada.", "Uso de inteligência artificial"),
         Paragraph("2 RESULTADOS", H1),
         topico(f"Os voos com degradação {tl} foram {e_(G[TOP])}. {quais}A tabela com todos os voos está no Anexo A e os mapas, no Anexo B."),
         topico(f"O que puxou o resultado foi o solo descoberto. Nos {ext(len(ft))} voos piores ele ocupa entre {br(ft.solo_pct.min(), 0)}% e {br(ft.solo_pct.max(), 0)}% da área, e na média geral, {br(st, 0)}% (Figura 1). As plantas indesejáveis ficaram em {br(it, 0)}% na média e não definiram o nível de nenhum voo."),
         KeepTogether([Spacer(1, 3), Paragraph("Figura 1 – Cobertura do solo em cada voo, sem a vegetação acima de 1 m", LEG), img(fig_cobertura(R)), Paragraph("Nota: o número dentro da barra é a porcentagem de solo descoberto.<br/>Fonte: elaborada pelo autor (2026).", FON)]),
         topico(f"Nas encostas mais inclinadas, acima de 45% de declividade, o solo descoberto chegou a {br(sl(45, 1e9), 0)}% em média. Nas áreas com até 20% de declividade ficou em {br(sl(0, 20), 0)}%."),
         *([topico(f"Nos {ext(len(ft))} voos com degradação {tl}, entre {br(ft.risco_alto_pct.min(), 0)}% e {br(ft.risco_alto_pct.max(), 0)}% da área ficou com risco alto.")] if len(ft) else []),
         *([topico(f"Nem sempre a média do voo mostra o problema. O {foco.ponto} ficou com nível {adj(foco.nivel)}, mas {br(foco[f'cel_{C.chave(TOP)}_pct'], 0)}% das células dele deram degradação {tl}, acompanhando as valas de erosão (Figura 2).")] if foco is not None else []),
         topico(f"A vegetação acima de 1 m somou {br(R.duvidosa_ha.sum(), 1)} ha, cerca de {br(100 * R.duvidosa_ha.sum() / R.area_mapeada_ha.sum(), 0)}% da área. Se tudo isso fosse planta indesejável, " + (f"{ext(len(muda))} voo{'s' if len(muda) > 1 else ''} mudaria{'m' if len(muda) > 1 else ''} de nível: {e_(muda)}." if len(muda) else "nenhum voo mudaria de nível.")),
         *([topico(f"As áreas em hectares das versões anteriores estavam erradas e não devem ser usadas. O mosaico antigo foi calculado com a altitude em relação ao ponto de decolagem, e não com a altura do drone sobre o terreno. Com isso, esses voos somavam {br(ant.area_ha.sum(), 0)} ha, quando o certo é em torno de {br(real, 0)} ha.")] if len(ant) else []),
         KeepTogether([Spacer(1, 3), Paragraph(f"Figura 2 – Imagem RGB (esquerda) e nível de degradação (direita) dos voos {e_(pd.DataFrame(exd))}", LEG), Legenda(), Spacer(1, 2),
                       *[x for q in exd for x in (par(q, 5.3), Spacer(1, 5))],
                       Paragraph("Nota: de cima para baixo, degradação " + ", ".join(f"{q.nivel.lower()} ({q.ponto})" for q in exd[:-1]) + f" e {exd[-1].nivel.lower()} ({exd[-1].ponto}).<br/>Fonte: elaborada pelo autor (2026).", FON)]),
         Paragraph("3 APLICAÇÃO NO SENTINEL-2", H1),
         Paragraph("O drone cobre áreas pequenas, então a ideia desta etapa foi usar o mapa dele como referência para classificar imagens de satélite da mesma região.", P),
         topico(f"o mapa do drone foi resumido em pixels de 10 × 10 m, que é a resolução do Sentinel-2, com a porcentagem de solo descoberto em cada um. No total foram {br(Rt['n'], 0)} pixels. O satélite estava cerca de 6 m deslocado em relação ao drone, e isso foi corrigido antes.", "Referência"),
         topico("10 bandas do Sentinel-2 em três épocas de 2026: abril, junho e julho, e agosto. A máscara de nuvens que vem com a imagem deixou passar muita nuvem, por isso foi feita outra, comparando as datas entre si.", "Imagens"),
         topico("também Extra Trees, estimando a porcentagem de solo descoberto. O nível foi dado só pelo solo descoberto da Tabela 1, já que as plantas indesejáveis não ficaram confiáveis nem no drone.", "Modelo"),
         topico(f"em cada rodada um grupo de voos ficou fora do treinamento e foi usado só para testar. Comparei com a regra anterior, de NDVI menor que {br(C.NDVI_SOLO, 1)} e entre {br(C.NDVI_SOLO, 1)} e {br(C.NDVI_BOM, 1)}, e com o NDVI usando limites ajustados pelo drone (Tabela 2).", "Teste"),
         KeepTogether([Spacer(1, 4), Paragraph("Tabela 2 – Desempenho no Sentinel-2 em voos fora do treinamento", LEG),
          tabela([["Método", "R²", "RMSE (%)", f"Degradação {tl} encontrada", "Acerto do nível"], ls("Regra anterior de NDVI", Ra), ls("NDVI ajustado com o drone", Rn), ls("Modelo treinado com o drone", Rm)],
                 [LARG * x for x in (.36, .1, .14, .22, .18)], direita=(1, 2, 3, 4)), Spacer(1, 3), Paragraph(f"Nota: R² e RMSE da porcentagem de solo descoberto, nos mesmos {br(Rm['n'], 0)} pixels.<br/>Fonte: elaborada pelo autor (2026).", FON)]),
         topico(f"O modelo treinado com o drone explicou {br(100 * Rm['r2'], 0)}% da variação do solo descoberto, e a regra anterior, {br(100 * Ra['r2'], 0)}%. Boa parte da melhora já aparece quando só se ajusta o limite do NDVI com o drone, que chegou a {br(100 * Rn['r2'], 0)}%."),
         topico(f"Considerando a média de cada voo, o satélite deu o mesmo nível do drone em {pv['mesmo_nivel']} dos {pv['voos']} voos."),
         topico(f"O {C.EXEMPLOS_SATELITE[0]} mostra bem a diferença. O pasto está seco, mas cobre o solo. A regra anterior marcou quase tudo como moderado, e o modelo novo ficou quase igual ao drone, com {br(svo(C.EXEMPLOS_SATELITE[0]).satelite, 0)}% de solo descoberto contra {br(svo(C.EXEMPLOS_SATELITE[0]).drone, 0)}% (Figura 3)."),
         topico(f"Depois o modelo foi aplicado em toda a região, nas áreas de campo do WorldCover (ZANAGA et al., 2022). Dos {br(Rg['pasto_ha'], 0)} ha de pasto, {br(hc, 0)} ha foram classificados e {br(hn[TOP], 0)} ha deles ({br(100 * hn[TOP] / hc, 0)}%) ficaram com degradação {tl} (Figura 4). Os outros {br(Rg['fora_do_dominio_ha'], 0)} ha são muito diferentes do que foi voado, e preferi deixar sem classificação."),
         KeepTogether([Spacer(1, 3), Paragraph("Figura 3 – Nível pelo solo descoberto no drone e no Sentinel-2, em voos fora do treinamento", LEG), img(Sat.exemplos(M, PS, C.EXEMPLOS_SATELITE, FIG / "pdf_sat_exemplos.png", LARG / cm * .94), .94), Paragraph("Fonte: elaborada pelo autor (2026).", FON)]),
         KeepTogether([Spacer(1, 3), Paragraph("Figura 4 – Nível de degradação pelo solo descoberto no pasto da região, Sentinel-2 com referência do drone", LEG), img(Sat.regiao(M, PS, VS, FIG / "pdf_sat_regiao.jpg", LARG / cm)), Paragraph("Fonte: elaborada pelo autor (2026).", FON)]),
         Paragraph("4 LIMITAÇÕES", H1),
         topico(f"A acurácia do mapa do drone foi de {br(100 * A['acerto'], 0)}% (intervalo de confiança de 95%: {br(100 * A['ic95'][0], 0)}% a {br(100 * A['ic95'][1], 0)}%), mas em relação ao que se vê nas fotos, já que ainda não houve conferência em campo. Esses pontos também foram consultados durante os ajustes, então o valor pode estar um pouco alto."),
         topico(f"O solo descoberto foi bem identificado. O mapa achou {br(sn['acha_pct'], 0)}% dele e acertou {br(sn['certo_quando_diz_pct'], 0)}% das vezes em que apontou solo. Com a regra antiga, de NDVI menor que {br(C.NDVI_SOLO, 1)}, seriam {br(sv['acha_pct'], 0)}% e {br(sv['certo_quando_diz_pct'], 0)}%."),
         topico(f"Planta indesejável foi o ponto fraco. Dos {sum(m[2])} pontos de validação dessa classe, o mapa só achou {m[2][2]}, então a porcentagem real deve ser maior. Também não deu para separar a grama-batatais do capim baixo."),
         topico(f"Não avaliei a altura crítica de pastejo do livro, que vai de 3 a 20 cm, porque a incerteza da altura medida, de uns {br(disp, 0)} cm, é dessa mesma ordem."),
         topico("Estradas e pátios de terra entraram como solo descoberto, pois não tenho o limite dos pastos para tirar essas partes."),
         *([topico((f"Dos {ext(len(falta))} voos sem fotos, {ext(voc)} são de voçoroca. " if voc else (f"{ext(len(falta)).capitalize()} voos estão sem fotos. " if len(falta) else ""))
                   + "".join(f"O {r.ponto} está incompleto, com {r.disparos_completos} dos {r.disparos_na_base} disparos. " for r in inc.itertuples()) + "Com esses voos completos, a média provavelmente seria pior.")] if len(falta) or len(inc) else []),
         topico(f"No Sentinel-2, os níveis {adj(C.NIVEIS[0])} e {adj(TOP)} ficaram bem separados ({acerto(0)}% e {acerto(C.N_NIVEIS - 1)}% de acerto){sat_meio}."),
         topico(f"O satélite também erra mais onde o solo aparece em manchas pequenas no meio da vegetação. No {rotv(sub[0].voo)} deu {br(sub[0].satelite, 0)}% de solo, contra {br(sub[0].drone, 0)}% no drone, e no {rotv(sub[1].voo)}, {br(sub[1].satelite, 0)}% contra {br(sub[1].drone, 0)}%."),
         Paragraph("5 PONTOS PARA DISCUTIR", H1),
         topico(f"O livro não diz qual nível usar quando os indicadores não concordam. Usei o pior deles, mas a Tabela 5.4 também traz a opção de somar solo descoberto e plantas indesejáveis. Pela soma, " + (f"{ext(len(msoma))} voo{'s' if len(msoma) > 1 else ''} mudaria{'m' if len(msoma) > 1 else ''} de nível: {e_(msoma)}." if len(msoma) else "nenhum voo mudaria de nível.")),
         topico("Considerei o capim seco e a palha como planta desejável, porque em junho boa parte do pasto já está seca. Preciso confirmar se esse é o entendimento correto."),
         *([topico(f"No mapa do satélite, talvez seja melhor juntar os níveis {C.juntar(adj(n) for n in C.MEIO)}, ou usar direto a porcentagem de solo descoberto.")] if len(C.MEIO) >= 2 else []),
         topico("A máscara de pasto do WorldCover é de 2021. Se for possível conseguir a do MapBiomas, o mapa da região pode ser refeito com ela."),
         topico("Falta a validação em campo, principalmente para identificar as plantas indesejáveis e verificar o que é a vegetação acima de 1 m."),
         Paragraph("REFERÊNCIAS", H1),
          Paragraph("MARTINS, C. E. et al. Diagnóstico e monitoramento de pastagens no bioma Mata Atlântica. In: SANTOS, P. M. et al. (ed.). <b>Diagnóstico e monitoramento de pastagens nos biomas brasileiros</b>. Brasília, DF: Embrapa, 2026. cap. 5, p. 61-79.", est("ref", fontSize=11, leading=14, textColor=PRETO, spaceAfter=8)),
         Paragraph("ZANAGA, D. et al. <b>ESA WorldCover 10 m 2021 v200</b>. Zenodo, 2022. DOI: 10.5281/zenodo.7254221.", est("ref2", fontSize=11, leading=14, textColor=PRETO)),
         PageBreak(), Paragraph("ANEXO A – SITUAÇÃO DOS VOOS", H1), Paragraph("Tabela 3 – Situação e resultado de cada voo da base", LEG)]
    r = R.set_index("voo"); cab = ["Ponto", "Data", "Fotos", "Área (ha)", "Solo %", "Indesej. %", "Desej. %", "&gt; 1 m %", "", "Nível"]
    nome = lambda p: p.replace("P100vocoroca", "P100 voçoroca").replace("P104105106Vocoroca", "P104/105/106 voçoroca").replace("P104105106A", "P104/105/106 A")
    L, ex = [cab], []
    ordem = inv.assign(k=[r.desejaveis_pct.get(v, 999) for v in inv.voo]).sort_values(["k", "voo"])
    for i, x in enumerate(ordem.itertuples(), 1):
        a = [nome(x.ponto) + (" *" if x.situacao == "incompleto" else ""), pd.Timestamp(x.data).strftime("%d/%m"), f"{x.disparos_completos}/{x.disparos_na_base}"]
        if x.voo in r.index:
            q = r.loc[x.voo]; a += [br(q.area_mapeada_ha, 2), br(q.solo_pct), br(q.indesejaveis_pct), br(q.desejaveis_pct), br(q.duvidosa_pct), "", q.nivel]
            ex.append(("BACKGROUND", (8, i), (8, i), colors.HexColor(C.CORES_NIVEL[C.NIVEIS.index(q.nivel)])))
        else:
            a += ["—"] * 5 + ["", "Sem fotos"]
        L.append(a)
    S += [tabela(L, [LARG * x for x in (.222, .075, .1, .1, .085, .115, .098, .088, .012, .105)], [*ex, ("LEFTPADDING", (8, 0), (8, -1), 0), ("RIGHTPADDING", (8, 0), (8, -1), 0)], direita=range(2, 8)), Spacer(1, 5),
          Paragraph(f"Nota: “Fotos” são os disparos com todas as bandas sobre o total da base. Solo, indesejáveis e desejáveis são porcentagens da área sem a vegetação acima de 1 m. * Voo incompleto.<br/>Fonte: elaborada pelo autor (2026).", est("n", fontSize=9, leading=11, textColor=PRETO, alignment=TA_LEFT, spaceAfter=8))]
    S += [PageBreak(), Paragraph("ANEXO B – MAPAS DOS VOOS", H1), Paragraph("Figura 5 – Imagem RGB (esquerda) e nível de degradação (direita) de cada voo", LEG), Legenda(True), Spacer(1, 4)]
    for q in R.sort_values("desejaveis_pct").itertuples():
        t = (f"<b>{q.ponto}</b>: degradação {q.nivel.lower()}; solo {br(q.solo_pct, 0)}%, indesejáveis {br(q.indesejaveis_pct, 0)}%, desejáveis {br(q.desejaveis_pct, 0)}%" + (" (voo incompleto)" if q.voo in set(inc.voo) else ""))
        S += [KeepTogether([Paragraph(t, est("cap", fontSize=9.5, leading=12, textColor=PRETO, spaceAfter=2)), par(q), Spacer(1, 4)])]
    S += [Paragraph("Fonte: elaborada pelo autor (2026).", FON)]
    d = C.RAIZ / "METODOLOGIA_E_RESULTADOS.pdf"
    SimpleDocTemplate(str(d), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=1.9 * cm, title=C.TITULO_PDF,
                      author=AUTOR, lang="pt-BR").build(S, onFirstPage=rodape, onLaterPages=rodape)
    print(d)


if __name__ == "__main__":
    main()
