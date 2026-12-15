# Mestrado — degradação de pastagens com drone e Sentinel-2

Código da fase 2: mapeia a degradação das pastagens com imagens de drone (DJI Mavic 3 Multiespectral), seguindo
os critérios do capítulo de Mata Atlântica de *Diagnóstico e monitoramento de pastagens nos biomas brasileiros*
(Embrapa, 2026), e usa esse mapa para classificar imagens do Sentinel-2 da mesma região.

**Tudo é configurado e executado pelo [`executar.py`](executar.py).** As pastas de imagens e de saída, os
parâmetros, as classes e os critérios ficam na parte de cima dele.

## Instalação

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Depois indique esse Python em `PYTHON`, na seção 1 do `executar.py`. O `requirements-gpu.txt` é opcional: um
segundo ambiente com o pycolmap para placa NVIDIA (`PYTHON_GPU`), que só acelera o pareamento das fotos.

## Uso

```sh
python3 executar.py --listar               # etapas
python3 executar.py                        # tudo, na ordem; o que já está pronto é pulado
python3 executar.py --de cobertura         # a partir de uma etapa (ex.: depois de rever rótulos ou critérios)
python3 executar.py --etapas mapas,pdf     # só algumas etapas
```

O script para sozinho nos pontos em que é preciso interpretar imagens: ele sorteia os pontos, gera as pranchas
e explica como preencher o `rotulos.csv`. Na primeira rodada completa, a fotogrametria leva algumas horas.

## Etapas

| Etapa | O que faz |
|---|---|
| inventario | o que há e o que falta dos voos |
| fotogrametria | alinha as fotos pelo RTK, mede a altura da vegetação e gera os ortomosaicos RGB e multiespectral |
| iluminacao | iguala o brilho entre as fotos de cada voo |
| pontos, pontos_duvida | sorteiam os pontos de fotointerpretação (método SamplePoint) |
| cobertura | classificador (Extra Trees): verde, seco/palha, solo, indesejável, árvore, outros; altura > 1 m = duvidosa |
| degradacao | nível da Tabela 5.4 por célula e por voo, transectos da Ficha 2 e índice de risco |
| mapas, relatorio | mapas, gráficos e relatório do drone |
| sat_imagens … sat_relatorio | Sentinel-2: máscara de nuvem, referência do drone em 10 × 10 m, modelo, validação e mapa da região |
| pdf | resumo de metodologia e resultados |

Código: `drone/` e `satelite/`. Os arquivos `config.py` e `cfg.py` só leem o `executar.py` e não precisam ser editados.
