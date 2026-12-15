"""Parâmetros das etapas, lidos de configuracao.py (gravado pelo notebook executar.ipynb). Não edite aqui: edite no notebook.

Critérios: SANTOS, P. M. et al. (ed.). Diagnóstico e monitoramento de pastagens nos biomas brasileiros. Brasília, DF:
Embrapa, 2026. Cap. 5, Mata Atlântica (MARTINS, C. E. et al.), p. 61–79.
"""
import importlib.util
import os
import re
import unicodedata
from pathlib import Path


def _carregar():
    arq = Path(os.environ.get("FASE2_CONFIG") or Path(__file__).resolve().parents[1] / "configuracao.py")
    if not arq.exists():
        raise FileNotFoundError(f"{arq} não existe: rode as células de configuração do notebook executar.ipynb")
    spec = importlib.util.spec_from_file_location("_configuracao_fase2", arq)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


P = _carregar()
_op = lambda x: Path(x) if x else None

# ----------------------------------------------------------------- pastas
RAIZ = Path(P.SAIDA_DRONE)                         # saída do drone
FOTOS = Path(P.FOTOS)
PROC = RAIZ / "dados" / "processados"
RES = RAIZ / "resultados"
SAIDA_SATELITE = Path(P.SAIDA_SATELITE)
SOLOS_GEOJSON, SOLOS_TABELA = Path(P.SOLOS_GEOJSON), Path(P.SOLOS_TABELA)
BASE_VOOS, BASE_FILTRO = _op(P.BASE_VOOS), P.BASE_FILTRO
ANTERIOR = _op(P.VERSAO_ANTERIOR)
PYTHON_GPU = _op(P.PYTHON_GPU)
VOOS = sorted(P.VOOS) if P.VOOS else sorted(p.name for p in FOTOS.iterdir() if p.is_dir())

NOME_AREA, EPSG, BBOX, CELULA = P.NOME_AREA, P.EPSG, tuple(P.BBOX), P.CELULA

# ----------------------------------------------------------------- fotogrametria
SIFT_TAMANHO_FOTO, SIFT_PONTOS, VIZINHOS, DISTANCIA_VIZINHOS = P.SIFT_TAMANHO_FOTO, P.SIFT_PONTOS, P.VIZINHOS, P.DISTANCIA_VIZINHOS
RES_ALTURA, RES_RGB, RES_MS = P.RES_ALTURA, P.RES_RGB, P.RES_MS
GSD_ESTEREO, BASE_ALTURA, PARES_POR_FOTO, MIN_PARES = P.GSD_ESTEREO, P.BASE_ALTURA, P.PARES_POR_FOTO, P.MIN_PARES
BORDA, ILUMINACAO_PASSO, PROCESSOS = P.BORDA, P.ILUMINACAO_PASSO, P.PROCESSOS

# ----------------------------------------------------------------- classes de cobertura (papéis fixos por código)
if sorted(P.CLASSES) != list(range(1, 7)):
    raise ValueError("CLASSES precisa ter exatamente os códigos 1 a 6 (os papéis de cada código são fixos)")
if len({v[0] for v in P.CLASSES.values()}) != 6 or "?" in {v[0] for v in P.CLASSES.values()}:
    raise ValueError("Cada classe precisa de uma letra diferente (e ? é reservado para 'não dá para dizer')")
CLASSES = {k: (v[0], v[2], v[1]) for k, v in P.CLASSES.items()}        # código: (letra, fração do livro, nome)
CORES_COBERTURA = {k: v[3] for k, v in P.CLASSES.items()}
ATRIBUTOS_COBERTURA = list(P.ATRIBUTOS_COBERTURA)
PONTOS_TREINO_POR_VOO, PONTOS_VALIDACAO_POR_VOO = P.PONTOS_TREINO_POR_VOO, P.PONTOS_VALIDACAO_POR_VOO
PONTOS_DUVIDA_INDESEJAVEL, PONTOS_DUVIDA_SOLO = P.PONTOS_DUVIDA_INDESEJAVEL, P.PONTOS_DUVIDA_SOLO
ARVORES, FOLHAS_MIN, MAX_ATRIBUTOS, CORTE_INDESEJAVEL = P.ARVORES, P.FOLHAS_MIN, P.MAX_ATRIBUTOS, P.CORTE_INDESEJAVEL

# ----------------------------------------------------------------- critérios do livro (Tabela 5.4) e altura
NIVEIS = list(P.NIVEIS)
LIM_SOLO, LIM_INDESEJAVEIS, LIM_SOMA = tuple(P.LIM_SOLO), tuple(P.LIM_INDESEJAVEIS), tuple(P.LIM_SOMA)
N_NIVEIS = len(NIVEIS)


def chave(nome):
    """Nome sem acento, em minúsculas, para nomes de colunas (Moderada -> moderada)."""
    s = unicodedata.normalize("NFKD", str(nome)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


if N_NIVEIS < 2:
    raise ValueError("NIVEIS precisa de pelo menos 2 níveis")
if len({chave(n) for n in NIVEIS}) != N_NIVEIS or "duvidosa" in {chave(n) for n in NIVEIS}:
    raise ValueError("Os nomes em NIVEIS precisam ser diferentes entre si (sem contar acentos) e não podem ser 'Duvidosa'")
for _nome, _lim in (("LIM_SOLO", LIM_SOLO), ("LIM_INDESEJAVEIS", LIM_INDESEJAVEIS), ("LIM_SOMA", LIM_SOMA)):
    if len(_lim) != N_NIVEIS - 1:
        raise ValueError(f"{_nome} tem {len(_lim)} valores, mas NIVEIS tem {N_NIVEIS} níveis: são precisos {N_NIVEIS - 1} limites "
                         f"(um a menos que o número de níveis), em ordem crescente")
    if any(b <= a for a, b in zip(_lim, _lim[1:])):
        raise ValueError(f"{_nome} precisa estar em ordem crescente: {_lim}")
TOPO = NIVEIS[-1]                                   # nível mais grave (Forte, no livro)
MEIO = NIVEIS[1:-1]                                 # níveis intermediários, do menos para o mais grave
COD_DUVIDOSA, COD_SEM_AVALIACAO = N_NIVEIS + 1, N_NIVEIS + 2   # códigos nos mapas, depois dos níveis (1..N)
ALTURA_DUVIDOSA, SALIENCIA_MIN, AREA_MIN_DUVIDOSA = P.ALTURA_DUVIDOSA, P.SALIENCIA_MIN, P.AREA_MIN_DUVIDOSA
DUVIDOSA_CELULA, MIN_AVALIADO = P.DUVIDOSA_CELULA, P.MIN_AVALIADO
NDVI_SOLO, NDVI_BOM = P.NDVI_SOLO, P.NDVI_BOM
SOLO_SEGURO_NDVI, SOLO_SEGURO_NGRDI, SOLO_SEGURO_BRILHO = P.SOLO_SEGURO_NDVI, P.SOLO_SEGURO_NGRDI, P.SOLO_SEGURO_BRILHO


_f = lambda x: f"{x:g}".replace(".", ",")


def tabela_livro(formato="md"):
    """Linhas da Tabela 5.4 com os limites configurados: [indicador, um texto por nível]."""
    s, i, u = LIM_SOLO, LIM_INDESEJAVEIS, LIM_SOMA
    f = _f
    meio = lambda l, m: [m(a, b) for a, b in zip(l, l[1:])]
    if formato == "md":
        faixa = lambda l: [f"≤ {f(l[0])}", *meio(l, lambda a, b: f"{f(a)}–{f(b)}"), f"> {f(l[-1])}"]
        des = [f"≥ {f(100 - u[0])}", *meio(u, lambda a, b: f"{f(100 - b)}–{f(100 - a)}"), f"≤ {f(100 - u[-1])}"]
        return [["Solo descoberto (%)", *faixa(s)], ["Plantas indesejáveis (%)", *faixa(i)], ["Plantas desejáveis (%)", *des],
                ["Solo + indesejáveis (sugestão unificada)", f"≤ {f(u[0])}", *meio(u, lambda a, b: f"{f(a)}–{f(b)}"), f"≥ {f(u[-1])}"]]
    faixa = lambda l: [f"até {f(l[0])}%", *meio(l, lambda a, b: f"{f(a)} a {f(b)}%"), f"mais de {f(l[-1])}%"]
    des = [f"{f(100 - u[0])}% ou mais", *meio(u, lambda a, b: f"{f(100 - b)} a {f(100 - a)}%"), f"até {f(100 - u[-1])}%"]
    return [["Solo descoberto", *faixa(s)], ["Plantas indesejáveis", *faixa(i)], ["Plantas desejáveis", *des]]


def rotulos_solo(depois_do_primeiro="%"):
    """Legenda dos níveis só pelo solo descoberto (satélite): 'Ausente (até 10%)', 'Baixa (10 a 20%)'..."""
    L = LIM_SOLO
    return [f"{NIVEIS[0]} (até {_f(L[0])}{depois_do_primeiro})", *(f"{NIVEIS[k]} ({_f(L[k - 1])} a {_f(L[k])}%)" for k in range(1, N_NIVEIS - 1)),
            f"{NIVEIS[-1]} (mais de {_f(L[-1])}%)"]


def juntar(itens, e="e"):
    """['a'] -> 'a'; ['a', 'b'] -> 'a e b'; ['a', 'b', 'c'] -> 'a, b e c'."""
    itens = list(itens)
    return "" if not itens else itens[0] if len(itens) == 1 else ", ".join(itens[:-1]) + f" {e} " + itens[-1]
QUADRADO, TRANSECTO, PASSO = P.QUADRADO, P.TRANSECTO, P.PASSO_TRANSECTO

# ----------------------------------------------------------------- índice de risco
DECLIVIDADE, PLANO_PCT, NOTA_OCTANTE, NOTA_PLANO = P.DECLIVIDADE, P.PLANO_PCT, P.NOTA_OCTANTE, P.NOTA_PLANO
OCTANTES = ["N", "NE", "L", "SE", "S", "SO", "O", "NO"]
AHP_GRUPOS, AHP_MEIO, NOTA_SOLO, NOTA_SOMA, CLASSES_RISCO = P.AHP_GRUPOS, P.AHP_MEIO, P.NOTA_SOLO, P.NOTA_SOMA, P.CLASSES_RISCO

# ----------------------------------------------------------------- cores
CORES_NIVEL, COR_DUVIDOSA, CORES_RISCO = P.CORES_NIVEL, P.COR_DUVIDOSA, P.CORES_RISCO
if len(CORES_NIVEL) != N_NIVEIS:
    raise ValueError(f"CORES_NIVEL tem {len(CORES_NIVEL)} cores, mas NIVEIS tem {N_NIVEIS} níveis: é preciso uma cor por nível")

# ----------------------------------------------------------------- relatórios
AUTOR, ORIENTADOR, PROGRAMA, LOCAL_DATA, TITULO_PDF = P.AUTOR, P.ORIENTADOR, P.PROGRAMA, P.LOCAL_DATA, P.TITULO_PDF
EXEMPLOS_DRONE, EXEMPLO_FOCO, EXEMPLOS_SATELITE = tuple(P.EXEMPLOS_DRONE), P.EXEMPLO_FOCO, tuple(P.EXEMPLOS_SATELITE)


def rotulo(voo, todos=None):
    """Nome curto do voo: o fim do nome da pasta (P82). Se dois voos têm o mesmo fim, acrescenta o número do voo."""
    t = voo.split("_")
    if len(t) < 3:
        return voo
    if sum(x.split("_")[-1] == t[-1] for x in (todos or VOOS)) > 1:
        return f"{t[-1]} (voo {t[2]})"
    return t[-1]


def grade_satelite():
    """(xmin, ymax, colunas, linhas) da grade de 10 m que cobre a BBOX, com bordas múltiplas de 30 m."""
    import numpy as np
    from pyproj import Transformer
    t = Transformer.from_crs(4326, EPSG, always_xy=True)
    lo0, la0, lo1, la1 = BBOX
    xs, ys = t.transform([lo0, lo0, lo1, lo1], [la0, la1, la0, la1])
    x0, x1 = np.floor(min(xs) / 30) * 30, np.ceil(max(xs) / 30) * 30
    y0, y1 = np.floor(min(ys) / 30) * 30, np.ceil(max(ys) / 30) * 30
    return float(x0), float(y1), int(round((x1 - x0) / 10)), int(round((y1 - y0) / 10))


def data_voo(voo):
    """Data do voo pelo nome da pasta DJI_AAAAMMDDhhmm_...; None se o nome não seguir esse padrão."""
    import re
    m = re.match(r"DJI_(\d{4})(\d{2})(\d{2})", voo)
    return f"{m[1]}-{m[2]}-{m[3]}" if m else None
