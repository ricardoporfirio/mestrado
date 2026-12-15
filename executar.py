"""Fase 2 — degradação de pastagens com drone e Sentinel-2. SCRIPT PRINCIPAL.

Tudo o que se ajusta fica nesta primeira parte (seções 1 a 7). Depois é só rodar:

    python3 executar.py                       # todas as etapas, na ordem (o que já está pronto é pulado)
    python3 executar.py --listar              # mostra as etapas
    python3 executar.py --de cobertura        # a partir de uma etapa (ex.: depois de mudar um critério)
    python3 executar.py --de cobertura --ate relatorio
    python3 executar.py --etapas mapas,pdf    # só as etapas indicadas

Qualquer Python 3 serve para chamar este arquivo; as etapas rodam com o Python indicado em PYTHON.
O registro de cada etapa fica em <SAIDA_DRONE>/logs/.
"""
from pathlib import Path

# =====================================================================================================
# 1. PASTAS E PROGRAMAS
# =====================================================================================================
TESE = Path("/media/ricardo/ea25b424-ba19-45eb-a153-3b3f85c13674/tese")    # pasta-base usada abaixo

PYTHON = TESE / "fase2-rio-doce" / ".venv" / "bin" / "python"    # Python com as bibliotecas do requirements.txt
PYTHON_GPU = TESE / "fase2-rio-doce" / ".venv-gpu" / "bin" / "python"   # opcional: pycolmap-cuda12 (placa NVIDIA).
                                                                          # None = tudo na CPU

FOTOS = TESE / "fase2" / "FAPESP" / "Rio Doce"    # uma subpasta por voo, com os JPG (RGB) e os TIF (G, R, RE, NIR)
VOOS = []                                          # [] = todas as subpastas de FOTOS; ou uma lista de nomes de pasta

SAIDA_DRONE = TESE / "fase2-rio-doce"                         # resultados do drone, RELATORIO.md e o PDF
SAIDA_SATELITE = SAIDA_DRONE / "classificação-landsat-2"      # resultados do Sentinel-2

# Camadas de apoio (já preparadas em fase-2-novo; não são baixadas aqui)
SOLOS_GEOJSON = TESE / "fase-2-novo" / "dados" / "processados" / "solos" / "solos_rio_doce_utm.geojson"   # IBGE 1:250.000
SOLOS_TABELA = TESE / "fase-2-novo" / "dados" / "processados" / "solos" / "solos_rio_doce.csv"   # colunas id, unidade, nota
MAPA_PASTO = TESE / "fase-2-novo" / "dados" / "brutos" / "worldcover" / "rio_doce.tif"           # ESA WorldCover 10 m
CLASSE_PASTO = 30                                  # valor de "campo/pastagem" no MAPA_PASTO

# Opcionais (None = a parte correspondente do relatório é omitida)
BASE_VOOS = TESE / "fase2" / "Resultado_IA" / "dados" / "predicoes.csv"   # lista antiga de voos: tabela do que falta
BASE_FILTRO = "FAPESP/Rio Doce"                    # só os voos da base cujo caminho começa assim
VERSAO_ANTERIOR = TESE / "fase-2-sem-precipitação" / "resultados"         # para comparar áreas com a versão anterior

# =====================================================================================================
# 2. ÁREA E IDENTIFICAÇÃO
# =====================================================================================================
NOME_AREA = "Rio Doce"                             # aparece em títulos de mapas e relatórios
EPSG = 32723                                       # sistema de coordenadas (WGS 84 / UTM 23S)
BBOX = (-42.99, -20.28, -42.86, -20.17)            # lon_min, lat_min, lon_max, lat_max da região do satélite

AUTOR = "Ricardo Tristão Porfirio"                 # capa do PDF
ORIENTADOR = "Dr. Ricardo Guimarães Andrade"
PROGRAMA = "Programa de Pós-Graduação em Engenharia Civil – UFJF"
LOCAL_DATA = "Juiz de Fora, dezembro de 2026"
TITULO_PDF = "Degradação de pastagens no Rio Doce: metodologia e resultados da fase 2"

# =====================================================================================================
# 3. FOTOGRAMETRIA (etapas fotogrametria e iluminacao)
# =====================================================================================================
VOOS_SIMULTANEOS = 3                # voos processados ao mesmo tempo
PROCESSOS_POR_VOO = 4               # núcleos de CPU por voo (VOOS_SIMULTANEOS × PROCESSOS_POR_VOO ≈ núcleos da máquina)
PROCESSOS = 8                       # núcleos para as demais etapas

SIFT_TAMANHO_FOTO = 1760            # px, lado maior da foto na busca de pontos homólogos
SIFT_PONTOS = 4000                  # pontos por foto
VIZINHOS = 18                       # fotos vizinhas comparadas com cada foto
DISTANCIA_VIZINHOS = 70             # m, distância máxima entre fotos comparadas

RES_ALTURA = 0.25                   # m, grade da superfície, do terreno e da altura da vegetação
RES_RGB = 0.05                      # m, ortomosaico RGB
RES_MS = 0.10                       # m, ortomosaico multiespectral (é também o pixel da classificação)
GSD_ESTEREO = 0.05                  # m, resolução das fotos no cálculo da superfície
BASE_ALTURA = 0.26                  # razão base/altura procurada nos pares de fotos
PARES_POR_FOTO = 2
MIN_PARES = 3                       # pares mínimos para a altura de uma célula valer
BORDA = 3.0                         # m descartados junto à borda do mosaico (altura instável)
ILUMINACAO_PASSO = 2.0              # m, malha de comparação de brilho entre fotos

# =====================================================================================================
# 4. CLASSES DE COBERTURA
# =====================================================================================================
# Os códigos têm papel fixo: 1 e 2 = plantas desejáveis; 3 = solo descoberto; 4 = planta indesejável;
# 5 = árvore ou arbusto alto (vira "duvidosa" acima de ALTURA_DUVIDOSA); 6 = outros (fora da conta).
# Pode trocar a letra (usada no rotulos.csv), o nome, a fração do livro (Ficha 2, p. 79) e a cor.
# Criar uma classe nova exige mudar o código.
CLASSES = {
    #    letra  nome                                         fração do livro            cor
    1: ("V", "Forrageira verde",                         "Fração Verde",            "#55b25a"),
    2: ("P", "Forrageira seca / palha",                  "Fração Seca + Liteira",   "#f0dc9c"),
    3: ("S", "Solo exposto",                             "Fração Solo",             "#c24a18"),
    4: ("I", "Planta indesejável",                       "Fração Indesejáveis",     "#b04fd0"),
    5: ("A", "Árvore ou arbusto alto",                   "Duvidosa",                "#1d3a6b"),
    6: ("O", "Outros (sombra densa, rocha, construção)", "Fração Outros",           "#9aa0a0"),
}
# No rotulos.csv, "?" = não deu para dizer (o ponto não é usado).

# Pontos de fotointerpretação (método SamplePoint)
PONTOS_TREINO_POR_VOO = 16          # estratificados pela aparência (cobre classes raras)
PONTOS_VALIDACAO_POR_VOO = 8        # sorteio simples: só para medir o acerto
SEGUNDA_RODADA = True               # sorteia mais pontos de treino onde o primeiro modelo hesitou
PONTOS_DUVIDA_INDESEJAVEL = 4       # por voo, na 2ª rodada
PONTOS_DUVIDA_SOLO = 2

# Classificador (Extra Trees)
ARVORES = 200
FOLHAS_MIN = 2
MAX_ATRIBUTOS = 0.5
CORTE_INDESEJAVEL = 0.40            # probabilidade mínima para o pixel virar planta indesejável/árvore

# Variáveis que o classificador do drone usa (tire da lista para não usar). Disponíveis:
#   índices: ndvi, ndre, gndvi | proporção de cada banda: p_g, p_r, p_re | cor do RGB: ngrdi, rb, gb, lum
#   textura em 0,15 / 0,45 / 1,5 m: tex_02, tex_05, tex_15 | médias no entorno: ndvi_05, ndvi_15, ndre_05, ngrdi_05, lum_05
#   altura: chm, chm_topo, chm_max, chm_medio, chm_dp | quanto sobressai do entorno (4 m e 1 m): cume, cume_1
ATRIBUTOS_COBERTURA = ["ndvi", "ndre", "gndvi", "p_g", "p_r", "p_re", "ngrdi", "rb", "gb", "lum", "tex_02", "tex_05", "tex_15",
                       "ndvi_05", "ndvi_15", "ndre_05", "ngrdi_05", "lum_05", "chm", "chm_topo", "chm_max", "chm_medio", "chm_dp",
                       "cume", "cume_1"]

# =====================================================================================================
# 5. CRITÉRIOS DE DEGRADAÇÃO (Embrapa 2026, cap. 5, Tabela 5.4) — as tabelas do relatório e do PDF seguem estes valores
# =====================================================================================================
NIVEIS = ["Ausente", "Baixa", "Moderada", "Forte"]
LIM_SOLO = (10, 20, 30)             # % de solo descoberto: até 10 | 10–20 | 20–30 | mais de 30
LIM_INDESEJAVEIS = (10, 20, 30)     # % de plantas indesejáveis
LIM_SOMA = (20, 40, 60)             # solo + indesejáveis (= plantas desejáveis 80 | 60 | 40)
# Quando os indicadores discordam, vale o mais grave (ver o relatório).

# NDVI. O classificador NÃO usa um limiar fixo de NDVI: o NDVI e os outros índices são variáveis que ele aprende
# com os pontos marcados. A regra abaixo (a da fase 2 anterior) entra como comparação, no drone e no satélite,
# para medir quanto o modelo melhora.
NDVI_SOLO = 0.3                     # NDVI abaixo disto = solo exposto
NDVI_BOM = 0.4                      # entre NDVI_SOLO e NDVI_BOM = intermediário; acima = pastagem boa
# Pixels com certeza de solo exposto, que servem de apoio para o cálculo do terreno (e, portanto, da altura)
SOLO_SEGURO_NDVI = 0.32             # NDVI abaixo disto
SOLO_SEGURO_NGRDI = -0.15           # e vermelho acima do verde no RGB: (G − R)/(G + R) abaixo disto
SOLO_SEGURO_BRILHO = 45             # e não está na sombra (brilho médio do RGB, 0–255)

ALTURA_DUVIDOSA = 1.0               # m: vegetação mais alta é "duvidosa" e sai das porcentagens
SALIENCIA_MIN = 0.7                 # m que a planta precisa sobressair do entorno (descarta beira de barranco)
AREA_MIN_DUVIDOSA = 0.25            # m², mancha mínima acima da altura
DUVIDOSA_CELULA = 50                # % da célula duvidosa para a célula inteira ser duvidosa
MIN_AVALIADO = 25                   # % mínima da célula com cobertura avaliada
CELULA = 2.5                        # m, célula dos mapas de nível

QUADRADO = 0.5                      # m, quadrado de 0,25 m² da Ficha 2 (transectos simulados)
TRANSECTO, PASSO_TRANSECTO = 150.0, 10.0

# Índice de risco: condição da cobertura × meio físico (declividade, solos, orientação)
DECLIVIDADE = [(3, 1, "Plano (0–3%)"), (8, 2, "Suave ondulado (3–8%)"), (20, 3, "Ondulado (8–20%)"),
               (45, 4, "Forte ondulado (20–45%)"), (float("inf"), 5, "Montanhoso/escarpado (>45%)")]
PLANO_PCT = 3.0
NOTA_OCTANTE = [5, 4, 3, 2, 1, 2, 3, 4]       # N, NE, L, SE, S, SO, O, NO (face norte mais quente no hemisfério Sul)
NOTA_PLANO = 3
AHP_GRUPOS = [[1, 3], [1 / 3, 1]]             # condição × meio físico
AHP_MEIO = [[1, 2, 4], [1 / 2, 1, 3], [1 / 4, 1 / 3, 1]]      # declividade, solos, orientação
NOTA_SOLO = ([0, 10, 20, 30, 60], [1, 2, 3, 4, 5])
NOTA_SOMA = ([0, 20, 40, 60, 100], [1, 2, 3, 4, 5])
CLASSES_RISCO = [(7 / 3, 1, "Baixo"), (11 / 3, 2, "Intermediário"), (float("inf"), 3, "Alto")]

CORES_NIVEL = ["#1a8a50", "#cfdf62", "#f39b2c", "#8f1212"]
COR_DUVIDOSA = "#8f7be0"
CORES_RISCO = {1: "#1a8a50", 2: "#f2c12e", 3: "#b3201f"}

# =====================================================================================================
# 6. SATÉLITE (Sentinel-2)
# =====================================================================================================
STAC = "https://earth-search.aws.element84.com/v1/search"
COLECAO = "sentinel-2-c1-l2a"
TILE = "23KQT"                      # quadrícula do Sentinel-2; "" = todas as que cobrem a BBOX
DATAS_SECA = ("2026-05-10", "2026-08-31")       # cenas baixadas na seca
DATAS_CHUVA = ("2026-01-01", "2026-04-30")      # cenas baixadas na chuva
JANELA_VOOS = ("2026-06-01", "2026-07-31")      # composição livre de nuvens em torno dos voos ("junjul")
NUVEM_MAX = dict(seca=75, chuva=60)             # % de nuvem na cena inteira para baixar
# Cenas sem nuvem na região (confira em <SAIDA_SATELITE>/dados/cenas). Servem de referência para achar nuvem e
# sombra nas outras datas e viram as épocas "abril" (antes dos voos) e "agosto" (depois).
CENA_ANTES = "chuva_2026-04-27"
CENAS_DEPOIS = ["seca_2026-08-10", "seca_2026-08-20"]
NUVEM_AZUL_ACIMA = 0.022            # azul acima do esperado = nuvem ou névoa
NUVEM_AZUL_MAX = 0.16
NUVEM_VERMELHO_ACIMA = 0.07
SOMBRA_NIR = 0.75                   # NIR e SWIR abaixo destas frações do esperado = sombra
SOMBRA_SWIR = 0.80

COBERTURA_MIN_PIXEL = 0.90          # parte do pixel de 10 m que o drone precisa ter mapeado
SAVI_L = 0.5                        # fator de solo do SAVI
AGUA_NDVI = 0.05                    # abaixo disto (ou verde > NIR) é água e sai do mapa de pasto
# Variáveis do modelo do satélite, em cada época (abril, junjul, agosto). Disponíveis: as 10 bandas
# B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 e os índices NDVI SAVI NDRE NDMI NBR2 BSI NGRDI RI.
ATRIBUTOS_SATELITE = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12",
                      "NDVI", "SAVI", "NDRE", "NDMI", "NBR2", "BSI", "NGRDI", "RI"]
ARVORES_SATELITE = 300
FOLHAS_MIN_SATELITE = 3
MAX_ATRIBUTOS_SATELITE = 0.4

# =====================================================================================================
# 7. RELATÓRIOS E PDF
# =====================================================================================================
EXEMPLOS_DRONE = ("P98B", "P103", "P107")       # Figura 2 do PDF: forte, baixa e ausente
EXEMPLO_FOCO = "P103"                           # voo de nível baixo com focos de degradação forte
EXEMPLOS_SATELITE = ("P101", "P91", "P103")     # Figura 3 do PDF
# Atenção: as frases de interpretação dos relatórios e do PDF foram escritas para os resultados de dez/2026.
# Se os dados ou os critérios mudarem, os números são recalculados, mas releia o texto antes de enviar.


# =====================================================================================================
# 8. ETAPAS (normalmente não é preciso mexer daqui para baixo)
# =====================================================================================================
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


def main():
    import argparse
    import os
    import shutil
    import subprocess
    import sys
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    codigo = Path(__file__).resolve().parent
    nomes = [e[0] for e in ETAPAS]
    ap = argparse.ArgumentParser(description="Fase 2: drone + Sentinel-2", formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Etapas: " + ", ".join(nomes))
    ap.add_argument("--listar", action="store_true", help="mostra as etapas e sai")
    ap.add_argument("--de", choices=nomes, help="primeira etapa")
    ap.add_argument("--ate", choices=nomes, help="última etapa")
    ap.add_argument("--etapas", help="lista separada por vírgula (ex.: mapas,pdf)")
    ap.add_argument("--refazer-voos", action="store_true", help="refaz fotogrametria e iluminação mesmo nos voos prontos")
    a = ap.parse_args()

    if a.listar:
        for i, (n, p, s, d) in enumerate(ETAPAS, 1):
            print(f"{i:>2}. {n:<16} {p + '/' + s:<30} {d}")
        return
    if a.etapas:
        pedidas = [x.strip() for x in a.etapas.split(",")]
        for x in pedidas:
            if x not in nomes:
                sys.exit(f"Etapa desconhecida: {x}. Use --listar.")
        rodar = [e for e in ETAPAS if e[0] in pedidas]
    else:
        i0 = nomes.index(a.de) if a.de else 0
        i1 = nomes.index(a.ate) if a.ate else len(nomes) - 1
        rodar = ETAPAS[i0:i1 + 1]

    for nome, arq in (("PYTHON", PYTHON), ("FOTOS", FOTOS)):
        if not Path(arq).exists():
            sys.exit(f"{nome} não encontrado: {arq}\nAjuste a seção 1 de {Path(__file__).name}.")
    logs = Path(SAIDA_DRONE) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, logs / f"configuracao_{time.strftime('%Y%m%d_%H%M')}.py")    # registro do que foi usado
    env = dict(os.environ, FASE2_CONFIG=str(Path(__file__).resolve()), PYTHONIOENCODING="utf-8")
    interp = Path(SAIDA_DRONE) / "dados" / "interpretacao"
    trava = threading.Lock()

    def executar(pasta, script, *args, log=None, mostrar=True):
        """Roda uma etapa; mostra a saída e guarda no log. Devolve (código de saída, texto)."""
        cmd = [str(PYTHON), str(codigo / pasta / script), *args]
        p = subprocess.Popen(cmd, cwd=codigo / pasta, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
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
        """Etapas longas: um processo por voo, VOOS_SIMULTANEOS de cada vez; pula voos prontos."""
        cod, txt = executar(pasta, script, "--pendentes", *extra, mostrar=False)
        if cod:
            print(txt); return cod
        pend = [x for x in txt.split() if x.strip()]
        if not pend:
            print("   todos os voos já estão prontos"); return 0
        print(f"   {len(pend)} voos a processar, {VOOS_SIMULTANEOS} por vez")
        falhas = []

        def um(v):
            c, t = executar(pasta, script, "--voo", v, "--processos", str(PROCESSOS_POR_VOO), *extra, log=log, mostrar=False)
            ok = c == 0 and "FALHOU" not in t
            print(f"   {'ok  ' if ok else 'ERRO'} {v}", flush=True)
            if not ok:
                falhas.append(v)
        with ThreadPoolExecutor(VOOS_SIMULTANEOS) as ex:
            list(ex.map(um, pend))
        if falhas:
            print(f"   {len(falhas)} voo(s) com erro; veja {log}")
        return 1 if falhas else 0

    def modelo_rotulos(pontos, destino):
        import csv
        with open(pontos, encoding="utf-8") as f:
            ids = [r["id"] for r in csv.DictReader(f)]
        with open(destino, "w", encoding="utf-8", newline="") as f:
            f.write("id,classe\n" + "".join(f"{i},?\n" for i in ids))

    def parar(msg):
        print("\n" + "=" * 100 + "\n" + msg + "\n" + "=" * 100)
        sys.exit(0)

    letras = ", ".join(f"{v[0]} = {v[1].lower()}" for v in CLASSES.values()) + ", ? = não dá para dizer"
    print(f"Fase 2 — {NOME_AREA}: {len(rodar)} etapa(s). Registro em {logs}")
    for nome, pasta, script, desc in rodar:
        t0 = time.time()
        print(f"\n▶ {nome}: {desc}", flush=True)
        log = logs / f"{nome}.log"
        if nome == "fotogrametria":
            cod = por_voo(pasta, script, log, ("--refazer",) if a.refazer_voos else ())
        elif nome == "iluminacao":
            cod = por_voo(pasta, script, log, ("--refazer",) if a.refazer_voos else ())
        elif nome == "pontos":
            if (interp / "pontos.csv").exists():
                print("   pontos.csv já existe (não é refeito, para não perder os rótulos)"); cod = 0
            else:
                cod, _ = executar(pasta, script, "--processos", str(PROCESSOS // 2), log=log)
                if cod == 0:
                    modelo_rotulos(interp / "pontos.csv", interp / "rotulos_PREENCHER.csv")
            if cod == 0 and not (interp / "rotulos.csv").exists():
                if not (interp / "rotulos_PREENCHER.csv").exists():
                    modelo_rotulos(interp / "pontos.csv", interp / "rotulos_PREENCHER.csv")
                parar(f"Interprete os pontos nas imagens de {interp / 'pranchas'} (o que está no centro da cruz).\n"
                      f"Preencha a coluna classe de {interp / 'rotulos_PREENCHER.csv'} ({letras})\n"
                      f"e salve como rotulos.csv na mesma pasta. Depois rode de novo: python3 {Path(__file__).name} --de cobertura")
        elif nome == "pontos_duvida":
            if not SEGUNDA_RODADA:
                print("   desligada (SEGUNDA_RODADA = False)"); cod = 0
            elif (interp / "pontos_duvida.csv").exists():
                print("   pontos_duvida.csv já existe"); cod = 0
            else:
                cod, _ = executar(pasta, script, log=log)
                if cod == 0:
                    modelo_rotulos(interp / "pontos_duvida.csv", interp / "rotulos_duvida_PREENCHER.csv")
            if cod == 0 and SEGUNDA_RODADA and not (interp / "rotulos_duvida.csv").exists():
                if not (interp / "rotulos_duvida_PREENCHER.csv").exists():
                    modelo_rotulos(interp / "pontos_duvida.csv", interp / "rotulos_duvida_PREENCHER.csv")
                parar(f"Segunda rodada: interprete as pranchas duvida_*.png de {interp / 'pranchas'},\n"
                      f"preencha {interp / 'rotulos_duvida_PREENCHER.csv'} ({letras})\n"
                      f"e salve como rotulos_duvida.csv. Depois: python3 {Path(__file__).name} --de cobertura\n"
                      f"(ou ponha SEGUNDA_RODADA = False para seguir sem ela)")
        else:
            args = ("--processos", str(PROCESSOS)) if nome == "cobertura" else ()
            cod, _ = executar(pasta, script, *args, log=log)
        if cod:
            sys.exit(f"\n✖ A etapa {nome} falhou. Registro: {log}")
        print(f"   ({(time.time() - t0) / 60:.1f} min)")
    print(f"\nPronto. Relatórios: {Path(SAIDA_DRONE) / 'RELATORIO.md'} e {Path(SAIDA_SATELITE) / 'RELATORIO.md'}")


if __name__ == "__main__":
    main()
