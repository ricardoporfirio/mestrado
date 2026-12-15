# Mestrado — degradação de pastagens com drone e Sentinel-2

Código da fase 2: mapeia a degradação das pastagens com imagens de drone (DJI Mavic 3 Multiespectral), seguindo
os critérios do capítulo de Mata Atlântica de *Diagnóstico e monitoramento de pastagens nos biomas brasileiros*
(Embrapa, 2026), e usa esse mapa para classificar imagens do Sentinel-2 da mesma região.

**Tudo é configurado e executado pelo notebook [`executar.ipynb`](executar.ipynb).** As pastas de imagens e de
saída, os parâmetros, as classes, os critérios do livro e os limiares de NDVI ficam nas células de configuração;
cada etapa roda numa célula e mostra os resultados (tabelas, acerto, mapas) logo abaixo.

## Instalação

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

No VS Code (ou Jupyter), abra o `executar.ipynb`, escolha esse Python como kernel e indique-o em `PYTHON`, na seção 1.
O `requirements-gpu.txt` é opcional: um segundo ambiente com o pycolmap para placa NVIDIA (`PYTHON_GPU`), que só
acelera o pareamento das fotos.

## Uso

Rode as células de cima para baixo. Para mudar algo, altere o valor na célula de configuração, rode-a de novo e
rode as etapas a partir da que o parâmetro afeta. O que já está pronto é pulado. O notebook para sozinho quando é
preciso interpretar imagens: ele sorteia os pontos, gera as pranchas e explica como preencher o `rotulos.csv`.

Etapas longas (a fotogrametria leva algumas horas na primeira vez) também rodam no terminal, com a configuração
que o notebook gravou em `configuracao.py`:

```sh
python3 pipeline.py --listar
python3 pipeline.py --etapas fotogrametria,iluminacao
python3 pipeline.py --de cobertura
```

Antes de fazer commit do notebook, limpe as saídas (*Clear All Outputs*), para não enviar imagens ao repositório.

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

Código: `pipeline.py` (execução e exibição dos resultados), `drone/` e `satelite/`. Os arquivos `config.py` e
`cfg.py` só leem a configuração gravada pelo notebook e não precisam ser editados.
