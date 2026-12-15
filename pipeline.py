"""Motor da fase 2: grava a configuração, roda as etapas e mostra os resultados.

Normalmente é usado pelo notebook executar.ipynb. Também funciona no terminal, com a configuração
gravada pelo notebook (configuracao.py), o que é útil para etapas longas como a fotogrametria:

    python3 pipeline.py --listar
    python3 pipeline.py --etapas fotogrametria,iluminacao
    python3 pipeline.py --de cobertura --ate pdf
"""
import csv
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODIGO = Path(__file__).resolve().parent
CONFIGURACAO = CODIGO / "configuracao.py"          # gravada pelo notebook; as etapas leem daqui

ETAPAS = [  # nome, pasta, script, o que faz
    ("inventario", "drone", "00_inventario.py", "o que há e o que falta dos voos"),
    ("fotogrametria", "drone", "01_fotogrametria.py", "alinha as fotos, mede a altura e faz os ortomosaicos (longa)"),
    ("iluminacao", "drone", "01b_iluminacao.py", "iguala o brilho entre as fotos de cada voo"),
    ("pontos", "drone", "02_pontos.py", "sorteia os pontos de interpretação (só se ainda não existirem)"),
    ("testes", "drone", "testes.py", "testa os critérios da Tabela 5.4 e o cálculo do terreno"),
    ("cobertura", "drone", "03_cobertura.py", "treina o classificador, mede o acerto e mapeia a cobertura"),
    ("pontos_duvida", "drone", "02b_pontos_duvida.py", "2ª rodada de pontos onde o modelo hesitou"),
    ("degradacao", "drone", "04_modelo.py", "nível da Tabela 5.4, transectos e índice de risco"),
    ("mapas", "drone", "05_mapas.py", "mapas e gráficos do drone"),
    ("relatorio", "drone", "06_relatorio.py", "RELATORIO.md do drone"),
    ("sat_imagens", "satelite", "01_sentinel2.py", "baixa as cenas do Sentinel-2 (pula as já baixadas)"),
    ("sat_composicoes", "satelite", "02_composicoes.py", "máscara de nuvem e composições"),
    ("sat_referencia", "satelite", "03_referencia.py", "mapa do drone resumido em 10 × 10 m"),
    ("sat_modelo", "satelite", "04_modelo.py", "modelo do satélite, validação e mapa da região"),
    ("sat_mapas", "satelite", "05_mapas.py", "mapas do satélite"),
    ("sat_relatorio", "satelite", "06_relatorio.py", "RELATORIO.md do satélite"),
    ("pdf", "drone", "07_pdf.py", "PDF de metodologia e resultados"),
]
NOMES = [e[0] for e in ETAPAS]

# Todos os parâmetros que o notebook define (seções 1 a 7)
PARAMETROS = [
    "TESE", "PYTHON", "PYTHON_GPU", "FOTOS", "VOOS", "SAIDA_DRONE", "SAIDA_SATELITE", "SOLOS_GEOJSON", "SOLOS_TABELA", "MAPA_PASTO",
    "CLASSE_PASTO", "BASE_VOOS", "BASE_FILTRO", "VERSAO_ANTERIOR",
    "NOME_AREA", "EPSG", "BBOX", "AUTOR", "ORIENTADOR", "PROGRAMA", "LOCAL_DATA", "TITULO_PDF",
    "VOOS_SIMULTANEOS", "PROCESSOS_POR_VOO", "PROCESSOS", "SIFT_TAMANHO_FOTO", "SIFT_PONTOS", "VIZINHOS", "DISTANCIA_VIZINHOS",
    "RES_ALTURA", "RES_RGB", "RES_MS", "GSD_ESTEREO", "BASE_ALTURA", "PARES_POR_FOTO", "MIN_PARES", "BORDA", "ILUMINACAO_PASSO",
    "CLASSES", "PONTOS_TREINO_POR_VOO", "PONTOS_VALIDACAO_POR_VOO", "SEGUNDA_RODADA", "PONTOS_DUVIDA_INDESEJAVEL", "PONTOS_DUVIDA_SOLO",
    "ARVORES", "FOLHAS_MIN", "MAX_ATRIBUTOS", "CORTE_INDESEJAVEL", "ATRIBUTOS_COBERTURA",
    "NIVEIS", "LIM_SOLO", "LIM_INDESEJAVEIS", "LIM_SOMA", "NDVI_SOLO", "NDVI_BOM", "SOLO_SEGURO_NDVI", "SOLO_SEGURO_NGRDI", "SOLO_SEGURO_BRILHO",
    "ALTURA_DUVIDOSA", "SALIENCIA_MIN", "AREA_MIN_DUVIDOSA", "DUVIDOSA_CELULA", "MIN_AVALIADO", "CELULA", "QUADRADO", "TRANSECTO", "PASSO_TRANSECTO",
    "DECLIVIDADE", "PLANO_PCT", "NOTA_OCTANTE", "NOTA_PLANO", "AHP_GRUPOS", "AHP_MEIO", "NOTA_SOLO", "NOTA_SOMA", "CLASSES_RISCO",
    "CORES_NIVEL", "COR_DUVIDOSA", "CORES_RISCO",
    "STAC", "COLECAO", "TILE", "DATAS_SECA", "DATAS_CHUVA", "JANELA_VOOS", "NUVEM_MAX", "CENA_ANTES", "CENAS_DEPOIS", "NUVEM_AZUL_ACIMA",
    "NUVEM_AZUL_MAX", "NUVEM_VERMELHO_ACIMA", "SOMBRA_NIR", "SOMBRA_SWIR", "COBERTURA_MIN_PIXEL", "SAVI_L", "AGUA_NDVI", "ATRIBUTOS_SATELITE",
    "ARVORES_SATELITE", "FOLHAS_MIN_SATELITE", "MAX_ATRIBUTOS_SATELITE",
    "EXEMPLOS_DRONE", "EXEMPLO_FOCO", "EXEMPLOS_SATELITE",
]


# ================================================================================================== configuração
def _py(v):
    """Valor como código Python legível (caminhos como Path, infinito como float("inf"))."""
    if isinstance(v, Path):
        return f'Path({str(v)!r})'
    if isinstance(v, float) and math.isinf(v):
        return 'float("inf")' if v > 0 else '-float("inf")'
    if isinstance(v, (list, tuple)):
        itens = ", ".join(_py(x) for x in v)
        return f"({itens}{',' if len(v) == 1 else ''})" if isinstance(v, tuple) else f"[{itens}]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_py(k)}: {_py(x)}" for k, x in v.items()) + "}"
    return repr(v)


def salvar(ns, destino=CONFIGURACAO):
    """Grava em configuracao.py os parâmetros definidos no notebook (ns = globals() do notebook)."""
    falta = [n for n in PARAMETROS if n not in ns]
    if falta:
        raise NameError(f"Rode antes as células de configuração. Faltam: {', '.join(falta)}")
    linhas = ['"""Configuração gravada pelo notebook executar.ipynb. Edite no notebook: este arquivo é reescrito."""',
              "from pathlib import Path", ""]
    linhas += [f"{n} = {_py(ns[n])}" for n in PARAMETROS]
    texto = "\n".join(linhas) + "\n"
    if not destino.exists() or destino.read_text(encoding="utf-8") != texto:
        destino.write_text(texto, encoding="utf-8")
    return destino


def carregar(arq=CONFIGURACAO):
    import importlib.util
    if not Path(arq).exists():
        raise FileNotFoundError(f"{arq} não existe: rode as células de configuração do notebook.")
    spec = importlib.util.spec_from_file_location("_configuracao_fase2", arq)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


# ================================================================================================== execução
def listar():
    for i, (n, p, s, d) in enumerate(ETAPAS, 1):
        print(f"{i:>2}. {n:<16} {p + '/' + s:<30} {d}")


def rodar(*etapas, de=None, ate=None, refazer_voos=False, config=None):
    """Roda as etapas pedidas (todas, se nenhuma for dada). config: globals() do notebook, para gravar antes.

    Devolve True se tudo correu bem; False se parou para você interpretar pontos. Erro em uma etapa gera exceção.
    """
    if config is not None:
        salvar(config)
    P = carregar()
    for e in etapas:
        if e not in NOMES:
            raise ValueError(f"Etapa desconhecida: {e}. Etapas: {', '.join(NOMES)}")
    if etapas:
        sel = [e for e in ETAPAS if e[0] in etapas]
    else:
        i0, i1 = NOMES.index(de) if de else 0, NOMES.index(ate) if ate else len(NOMES) - 1
        sel = ETAPAS[i0:i1 + 1]
    for nome, arq in (("PYTHON", P.PYTHON), ("FOTOS", P.FOTOS)):
        if not Path(arq).exists():
            raise FileNotFoundError(f"{nome} não encontrado: {arq}. Ajuste a seção 1 da configuração.")
    logs = Path(P.SAIDA_DRONE) / "logs"; logs.mkdir(parents=True, exist_ok=True)
    shutil.copy(CONFIGURACAO, logs / f"configuracao_{time.strftime('%Y%m%d_%H%M')}.py")      # registro do que foi usado
    env = dict(os.environ, FASE2_CONFIG=str(CONFIGURACAO), PYTHONIOENCODING="utf-8")
    interp = Path(P.SAIDA_DRONE) / "dados" / "interpretacao"
    trava = threading.Lock()
    letras = ", ".join(f"{v[0]} = {v[1].lower()}" for v in P.CLASSES.values()) + ", ? = não dá para dizer"

    def executar(pasta, script, *args, log=None, mostrar=True):
        cmd = [str(P.PYTHON), str(CODIGO / pasta / script), *args]
        p = subprocess.Popen(cmd, cwd=CODIGO / pasta, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        linhas = []
        for linha in p.stdout:
            linhas.append(linha)
            if mostrar:
                print("   " + linha, end="", flush=True)
        p.wait()
        if log:
            with trava, open(log, "a", encoding="utf-8") as f:
                f.write(f"\n# {time.strftime('%d/%m %H:%M')} {' '.join(cmd[1:])}\n" + "".join(linhas))
        return p.returncode, "".join(linhas)

    def por_voo(pasta, script, log, extra=()):
        cod, txt = executar(pasta, script, "--pendentes", *extra, mostrar=False)
        if cod:
            print(txt); return cod
        pend = [x for x in txt.split() if x.strip()]
        if not pend:
            print("   todos os voos já estão prontos"); return 0
        print(f"   {len(pend)} voos a processar, {P.VOOS_SIMULTANEOS} por vez", flush=True)
        falhas = []

        def um(v):
            c, t = executar(pasta, script, "--voo", v, "--processos", str(P.PROCESSOS_POR_VOO), *extra, log=log, mostrar=False)
            ok = c == 0 and "FALHOU" not in t
            print(f"   {'ok  ' if ok else 'ERRO'} {v}", flush=True)
            if not ok:
                falhas.append(v)
        with ThreadPoolExecutor(P.VOOS_SIMULTANEOS) as ex:
            list(ex.map(um, pend))
        if falhas:
            print(f"   {len(falhas)} voo(s) com erro; veja {log}")
        return 1 if falhas else 0

    def modelo_rotulos(pontos, destino):
        if destino.exists():
            return
        with open(pontos, encoding="utf-8") as f:
            ids = [r["id"] for r in csv.DictReader(f)]
        with open(destino, "w", encoding="utf-8", newline="") as f:
            f.write("id,classe\n" + "".join(f"{i},?\n" for i in ids))

    def parar(msg):
        print("\n" + "=" * 100 + "\n" + msg + "\n" + "=" * 100)
        return False

    print(f"Fase 2 — {P.NOME_AREA}: {len(sel)} etapa(s). Registro em {logs}")
    for nome, pasta, script, desc in sel:
        t0 = time.time()
        print(f"\n▶ {nome}: {desc}", flush=True)
        log = logs / f"{nome}.log"
        extra = ("--refazer",) if refazer_voos else ()
        if nome in ("fotogrametria", "iluminacao"):
            cod = por_voo(pasta, script, log, extra)
        elif nome == "pontos":
            if (interp / "pontos.csv").exists():
                print("   pontos.csv já existe (não é refeito, para não perder os rótulos)"); cod = 0
            else:
                cod, _ = executar(pasta, script, "--processos", str(max(1, P.PROCESSOS // 2)), log=log)
            if cod == 0 and not (interp / "rotulos.csv").exists():
                modelo_rotulos(interp / "pontos.csv", interp / "rotulos_PREENCHER.csv")
                return parar(f"Interprete os pontos nas imagens de {interp / 'pranchas'} (o que está no centro da cruz).\n"
                             f"Preencha a coluna classe de {interp / 'rotulos_PREENCHER.csv'} ({letras})\n"
                             f"e salve como rotulos.csv na mesma pasta. Depois continue a partir da etapa cobertura.")
        elif nome == "pontos_duvida":
            if not P.SEGUNDA_RODADA:
                print("   desligada (SEGUNDA_RODADA = False)"); cod = 0
            elif (interp / "pontos_duvida.csv").exists():
                print("   pontos_duvida.csv já existe"); cod = 0
            else:
                cod, _ = executar(pasta, script, log=log)
            if cod == 0 and P.SEGUNDA_RODADA and not (interp / "rotulos_duvida.csv").exists():
                modelo_rotulos(interp / "pontos_duvida.csv", interp / "rotulos_duvida_PREENCHER.csv")
                return parar(f"Segunda rodada: interprete as pranchas duvida_*.png de {interp / 'pranchas'},\n"
                             f"preencha {interp / 'rotulos_duvida_PREENCHER.csv'} ({letras})\n"
                             f"e salve como rotulos_duvida.csv. Depois continue a partir da etapa cobertura\n"
                             f"(ou ponha SEGUNDA_RODADA = False para seguir sem ela).")
        else:
            args = ("--processos", str(P.PROCESSOS)) if nome == "cobertura" else ()
            cod, _ = executar(pasta, script, *args, log=log)
        if cod:
            raise RuntimeError(f"A etapa {nome} falhou. Registro: {log}")
        print(f"   ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("\nPronto.")
    return True


# ================================================================================================== resultados no notebook
def _saidas():
    P = carregar()
    return P, Path(P.SAIDA_DRONE), Path(P.SAIDA_SATELITE)


def imagem(arq, largura=1000):
    from IPython.display import Image, display
    arq = Path(arq)
    if not arq.exists():
        print(f"(ainda não existe: {arq})"); return
    display(Image(filename=str(arq), width=largura))


def tabela(arq, colunas=None):
    import pandas as pd
    arq = Path(arq)
    if not arq.exists():
        print(f"(ainda não existe: {arq})"); return None
    t = pd.read_csv(arq)
    return t[colunas] if colunas else t


def inventario():
    _, d, _ = _saidas()
    t = tabela(d / "resultados" / "tabelas" / "inventario_voos.csv", ["ponto", "data", "disparos_na_base", "disparos_completos", "situacao"])
    if t is not None:
        print(t.situacao.value_counts().to_string())
    return t


def pranchas(n=1, duvida=False):
    _, d, _ = _saidas()
    arqs = sorted((d / "dados" / "interpretacao" / "pranchas").glob("duvida_*.png" if duvida else "prancha_*.png"))
    print(f"{len(arqs)} pranchas em {d / 'dados' / 'interpretacao' / 'pranchas'}")
    for a in arqs[:n]:
        imagem(a, 900)


def acerto():
    """Acerto da classificação nos pontos de validação (nunca usados no treino)."""
    import json
    import pandas as pd
    _, d, _ = _saidas()
    arq = d / "resultados" / "tabelas" / "validacao_cobertura.json"
    if not arq.exists():
        print("(rode a etapa cobertura)"); return None
    V = json.loads(arq.read_text()); A = V["acerto_sem_duvidosa"]
    print(f"Acerto: {100 * A['acerto']:.0f}% em {A['n']} pontos (IC 95%: {100 * A['ic95'][0]:.0f}–{100 * A['ic95'][1]:.0f}%), kappa {A['kappa']:.2f}")
    s, r = V["solo_modelo_novo"], V["solo_regra_ndvi_03"]
    print(f"Solo descoberto: o mapa acha {s['acha_pct']:.0f}% e acerta {s['certo_quando_diz_pct']:.0f}% quando diz solo "
          f"(regra só de NDVI: {r['acha_pct']:.0f}% e {r['certo_quando_diz_pct']:.0f}%)")
    m = pd.DataFrame(A["matriz_linhas_referencia"], index=[f"foto: {c}" for c in A["classes"]], columns=[f"mapa: {c}" for c in A["classes"]])
    return m


def resumo_voos():
    _, d, _ = _saidas()
    t = tabela(d / "resultados" / "tabelas" / "resumo_voos.csv")
    if t is None:
        return None
    t = t.sort_values("desejaveis_pct")[["ponto", "data", "area_mapeada_ha", "solo_pct", "indesejaveis_pct", "desejaveis_pct", "nivel", "duvidosa_pct", "risco_alto_pct"]]
    return t.round(1).reset_index(drop=True)


def _voo(nome, pasta):
    arqs = sorted(Path(pasta).glob(f"*_{nome}.png")) or sorted(Path(pasta).glob(f"*{nome}*.png"))
    return arqs


def ver_voo(nome, detalhe=True, satelite=True):
    """Mapas de um voo pelo nome curto (ex.: "P98B")."""
    _, d, s = _saidas()
    arqs = _voo(nome, d / "resultados" / "mapas_comparacao")
    if not arqs:
        print(f"Voo {nome} não encontrado em {d / 'resultados' / 'mapas_comparacao'}"); return
    for a in arqs:
        imagem(a, 1100)
        if detalhe:
            imagem(d / "resultados" / "mapas_detalhe" / a.name, 1100)
        if satelite:
            imagem(s / "resultados" / "mapas" / "por_voo" / a.name, 1100)


def desempenho_satelite():
    import json
    import pandas as pd
    _, _, s = _saidas()
    arq = s / "resultados" / "tabelas" / "validacao.json"
    if not arq.exists():
        print("(rode a etapa sat_modelo)"); return None
    V = json.loads(arq.read_text())
    L = [(n, V[k]) for n, k in (("Regra de NDVI (fase 2 anterior)", "regra_antiga_ndvi"), ("NDVI ajustado com o drone", "ndvi_calibrado_drone"),
                                 ("Modelo treinado com o drone", "modelo_drone_satelite"))]
    t = pd.DataFrame([dict(metodo=n, r2=x["r2"], rmse=x["rmse"], acha_forte_pct=100 * x["forte_acha"], acerta_nivel_pct=100 * x["acerto_nivel"]) for n, x in L])
    pv, R = V["por_voo"], V["regiao"]
    print(f"Mesmo nível do drone em {pv['mesmo_nivel']} de {pv['voos']} voos. Região: {R['pasto_ha']:.0f} ha de pasto, "
          f"{R['por_nivel_ha'][list(R['por_nivel_ha'])[-1]]:.0f} ha no nível mais alto, {R['fora_do_dominio_ha']:.0f} ha sem classificação.")
    return t.round(2)


def conferir():
    """Confere se as pastas e arquivos da configuração existem."""
    P = carregar()
    fotos = Path(P.FOTOS)
    voos = list(P.VOOS) or (sorted(p.name for p in fotos.iterdir() if p.is_dir()) if fotos.exists() else [])
    for n in ("PYTHON", "PYTHON_GPU", "FOTOS", "SOLOS_GEOJSON", "SOLOS_TABELA", "MAPA_PASTO", "BASE_VOOS", "VERSAO_ANTERIOR"):
        v = getattr(P, n)
        print(f"{'✓' if v and Path(v).exists() else ('–' if v is None else '✗')} {n:<16} {v if v is not None else '(não usado)'}")
    print(f"  {len(voos)} voos em FOTOS; resultados em {P.SAIDA_DRONE}")
    # classes, níveis, limites e cores: a mesma checagem que as etapas fazem ao começar
    r = subprocess.run([str(P.PYTHON), "-c", "import config"], cwd=CODIGO / "drone", capture_output=True, text=True,
                       env=dict(os.environ, FASE2_CONFIG=str(CONFIGURACAO), PYTHONIOENCODING="utf-8"))
    if r.returncode:
        print(f"✗ CONFIGURAÇÃO     {(r.stderr.strip().splitlines() or ['erro ao ler a configuração'])[-1]}")
    else:
        print(f"✓ NÍVEIS           {', '.join(P.NIVEIS)} (solo: {', '.join(map(str, P.LIM_SOLO))}%)")


def arquivos():
    """Onde estão os principais resultados."""
    _, d, s = _saidas()
    for n, a in (("Relatório do drone", d / "RELATORIO.md"), ("Relatório do satélite", s / "RELATORIO.md"),
                 ("PDF", d / "METODOLOGIA_E_RESULTADOS.pdf"), ("Mapas do drone (zip)", d / "resultados" / "mapas.zip"),
                 ("Mapas do satélite (zip)", s / "resultados" / "mapas.zip"), ("GeoTIFFs do drone", d / "resultados" / "geotiff"),
                 ("GeoTIFFs do satélite", s / "resultados" / "geotiff")):
        print(f"{'✓' if a.exists() else '·'} {n:<26} {a}")


# ================================================================================================== terminal
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Fase 2 (configuração gravada pelo notebook em configuracao.py)")
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--de", choices=NOMES); ap.add_argument("--ate", choices=NOMES)
    ap.add_argument("--etapas", help="lista separada por vírgula")
    ap.add_argument("--refazer-voos", action="store_true")
    a = ap.parse_args()
    if a.listar:
        listar(); sys.exit(0)
    try:
        ok = rodar(*([x.strip() for x in a.etapas.split(",")] if a.etapas else []), de=a.de, ate=a.ate, refazer_voos=a.refazer_voos)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        sys.exit(f"\n✖ {e}")
    sys.exit(0 if ok else 0)
