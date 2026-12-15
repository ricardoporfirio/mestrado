"""Parâmetros da etapa do satélite, lidos de configuracao.py (gravado pelo notebook executar.ipynb). Não edite aqui."""
import sys
from pathlib import Path

CODIGO_DRONE = Path(__file__).resolve().parents[1] / "drone"
sys.path.insert(1, str(CODIGO_DRONE))                   # critérios e configuração do drone
import config as CD                                     # noqa: E402

P = CD.P
RAIZ = Path(P.SAIDA_SATELITE)
DRONE = CD.RAIZ                                         # saída do drone (mapa de cobertura de cada voo)
DRONE_PROC = CD.PROC
DADOS, RES = RAIZ / "dados", RAIZ / "resultados"
MAPA_PASTO, CLASSE_PASTO = Path(P.MAPA_PASTO), P.CLASSE_PASTO
EPSG, BBOX, NOME_AREA = CD.EPSG, CD.BBOX, CD.NOME_AREA
GRADE = CD.grade_satelite()                             # xmin, ymax, colunas, linhas a 10 m
BANDAS = {"blue": "B02", "green": "B03", "red": "B04", "rededge1": "B05", "rededge2": "B06", "rededge3": "B07",
          "nir": "B08", "nir08": "B8A", "swir16": "B11", "swir22": "B12"}
STAC, COLECAO, TILE = P.STAC, P.COLECAO, P.TILE
SECA, CHUVA, JANELA = tuple(P.DATAS_SECA), tuple(P.DATAS_CHUVA), tuple(P.JANELA_VOOS)
NUVEM_MAX = dict(P.NUVEM_MAX)
CENA_ANTES, CENAS_DEPOIS = P.CENA_ANTES, list(P.CENAS_DEPOIS)
NUVEM_AZUL_ACIMA, NUVEM_AZUL_MAX, NUVEM_VERMELHO_ACIMA = P.NUVEM_AZUL_ACIMA, P.NUVEM_AZUL_MAX, P.NUVEM_VERMELHO_ACIMA
SOMBRA_NIR, SOMBRA_SWIR = P.SOMBRA_NIR, P.SOMBRA_SWIR
COB_MIN = P.COBERTURA_MIN_PIXEL
SAVI_L, AGUA_NDVI, NDVI_SOLO, NDVI_BOM = P.SAVI_L, P.AGUA_NDVI, P.NDVI_SOLO, P.NDVI_BOM
ATRIBUTOS = list(P.ATRIBUTOS_SATELITE)
ARVORES, FOLHAS_MIN, MAX_ATRIBUTOS, PROCESSOS = P.ARVORES_SATELITE, P.FOLHAS_MIN_SATELITE, P.MAX_ATRIBUTOS_SATELITE, P.PROCESSOS
EXEMPLOS = CD.EXEMPLOS_SATELITE
rotulo = CD.rotulo
