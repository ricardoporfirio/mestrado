"""Etapa 06 — relatório curto, com números lidos dos resultados."""
import json

import numpy as np
import pandas as pd

import cfg as S

br = lambda v, c=1: f"{v:,.{c}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main():
    V = json.loads((S.RES / "tabelas" / "validacao.json").read_text()); D = json.loads((S.DADOS / "deslocamento.json").read_text()); C = json.loads((S.DADOS / "composicao.json").read_text())
    v = pd.read_csv(S.RES / "tabelas" / "solo_por_voo.csv"); A, N, M, T = V["regra_antiga_ndvi"], V["ndvi_calibrado_drone"], V["modelo_drone_satelite"], V["modelo_todos_os_pixels"]; R = V["regiao"]; m = np.array(T["matriz"]); g = V["ganho_r2_sobre_ndvi_calibrado"]["ic95"]
    L = lambda n, x: f"| {n} | {br(x['r2'], 2)} | {br(x['rmse'], 0)} | {br(100 * x['forte_acha'], 0)}% | {br(100 * x['forte_certo'], 0)}% | {br(100 * x['acerto_nivel'], 0)}% |"
    NV = list(S.CD.NIVEIS); H = R["por_nivel_ha"]; av = sum(H.values()); rot = S.rotulo; TOP, tl = S.CD.TOPO, S.CD.TOPO.lower()
    ac = lambda k: br(100 * m[k, k] / m[k].sum(), 0) if m[k].sum() else "—"
    meio = S.CD.MEIO
    if len(meio) >= 2:
        dificil = (f'- **Níveis intermediários são difíceis.** O modelo separa bem "{NV[0].lower()}" (acerta {ac(0)}%) e "{tl}" ({ac(len(NV) - 1)}%), mas acerta só '
                   + S.CD.juntar([f'{ac(1)}% dos pixels "{meio[0].lower()}"', *(f'{ac(k)}% dos "{n.lower()}"' for k, n in enumerate(meio[1:], 2))])
                   + f", que costumam ir para o nível vizinho. Para decisão, use a % de solo ou agrupe esses {'dois' if len(meio) == 2 else len(meio)} níveis.")
    else:
        dificil = (f'- **Acerto por nível:** ' + S.CD.juntar(f'{ac(k)}% dos pixels "{n.lower()}"' for k, n in enumerate(NV))
                   + ".")
    dd = lambda c: pd.Timestamp(c[-10:]); dv = pd.to_datetime([S.CD.data_voo(x) for x in v.voo]); dmin, dmax = dv.min(), dv.max()
    sub = (v.drone - v.satelite).sort_values(ascending=False); sub = [rot(v.voo[i]) for i in sub.index[:2]]
    ex = next((x for x in v.voo if rot(x) == S.EXEMPLOS[0]), v.voo.iloc[0])
    t = f"""# Classificação do Sentinel-2 com o modelo do drone — {S.NOME_AREA}

## Resumo

- O mapa de cobertura feito com o drone foi resumido em pixels de 10 × 10 m e usado para treinar a classificação do satélite na mesma região.
- **O drone melhora a classificação.** Em voos que o modelo não viu, ele explica {br(100 * M['r2'], 0)}% da variação do solo descoberto (R² de {br(M['r2'], 2)}), contra {br(100 * A['r2'], 0)}% da regra antiga de NDVI.
- Ele encontra {br(100 * T['forte_acha'], 0)}% dos pixels de degradação {tl} (nos {br(T['n'], 0)} pixels de teste, com ou sem imagem limpa em junho e julho) e dá o mesmo nível do drone em {V['por_voo']['mesmo_nivel']} dos {V['por_voo']['voos']} voos.
- Na região foram mapeados {br(R['pasto_ha'], 0)} ha de pasto. Em {br(av, 0)} ha o modelo tem apoio do que o drone mostrou, e ali {br(H[TOP], 0)} ha ({br(100 * H[TOP] / av, 0)}%) têm degradação {tl} pelo solo descoberto.

![Mapa da região](resultados/mapas/regiao_nivel.png)

**Sobre o satélite.** O pedido falava em Landsat 2, mas ele saiu de operação nos anos 1980 e tinha pixel de cerca de 80 m. Com pixel de 10 m e imagem de 2026, o satélite usado foi o **Sentinel-2**. A pasta manteve o nome pedido.

## O drone melhorou a classificação?

Todos os métodos foram testados nos mesmos {br(M['n'], 0)} pixels, sempre em voos fora do treino:

| Método no satélite | R² do solo | Erro típico (pontos de %) | Acha a degradação {tl} | Acerta quando diz {tl} | Acerta o nível |
|---|---:|---:|---:|---:|---:|
{L(f'Regra antiga da fase 2 (NDVI {br(S.NDVI_SOLO)} e {br(S.NDVI_BOM)})', A)}
{L('NDVI, com limites calibrados pelo drone', N)}
{L('**Modelo treinado com o drone (10 bandas, 3 épocas)**', M)}

*Leitura.* A maior parte do ganho vem de calibrar o satélite com o drone. Usar todas as bandas e épocas acrescenta mais um pouco sobre o NDVI calibrado (ganho de R² entre {br(g[0], 2)} e {br(g[1], 2)}, intervalo de 95%). O limite fixo de NDVI falha porque depende da época: no pasto seco, mas coberto, como o do P101, ele aponta degradação onde o drone não viu solo.

![Drone e satélite por voo](resultados/mapas/drone_x_satelite_por_voo.png)

Exemplo de voo que não entrou no treino (um mapa destes para cada voo em `resultados/mapas/por_voo/`):

![{rot(ex)}](resultados/mapas/por_voo/{ex}.png)

## Como foi feito

1. **Imagens.** Sentinel-2 L2A, 10 bandas, em três épocas: {dd(S.CENA_ANTES):%d/%m/%Y} (antes dos voos), {pd.Timestamp(S.JANELA[0]):%d/%m} a {pd.Timestamp(S.JANELA[1]):%d/%m} (perto dos voos, de {dmin:%d/%m} a {dmax:%d/%m}) e {" e ".join(f"{dd(c):%d/%m}" for c in S.CENAS_DEPOIS)} (depois).
2. **Nuvens.** A máscara que vem com o produto deixava passar muita nuvem e sombra. Foi feita outra, comparando cada pixel com ele mesmo nas datas totalmente limpas. Onde não sobrou imagem limpa em junho e julho ({br(R['so_abril_agosto_pct'], 0)}% do pasto), o modelo usa só abril e agosto.
3. **Encaixe.** O satélite está cerca de {br(abs(D['adotado'][0]), 0)} m deslocado em relação ao drone, que tem GPS de precisão. O deslocamento foi medido e corrigido antes de resumir o drone em 10 × 10 m.
4. **Referência.** {br(T['n'], 0)} pixels com a % de solo descoberto medida pelo drone, com pelo menos 90% do pixel voado e sem os dominados por vegetação acima de 1 m.
5. **Modelo.** Extra Trees, o mesmo tipo usado no drone, estimando a % de solo. O nível vem da linha "solo descoberto" da Tabela 5.4 do livro da Embrapa: até 10%, 10 a 20%, 20 a 30% e mais de 30%.
6. **Teste.** Um grupo de voos fica de fora por vez; voos a menos de 100 m um do outro ficam juntos.
7. **Região.** O modelo foi aplicado ao que o ESA WorldCover marca como campo, sem a água. As áreas muito diferentes das que o drone mostrou ({br(R['fora_do_dominio_ha'], 0)} ha, {br(R['fora_do_dominio_pct'], 0)}% do pasto) aparecem em cinza-escuro, sem classificação.

## Resultado na região

| Nível pelo solo descoberto | Área (ha) | % do pasto classificado |
|---|---:|---:|
""" + "\n".join(f"| {n} | {br(H[n], 0)} | {br(100 * H[n] / av, 0)}% |" for n in NV) + f"""
| **Classificado** | **{br(av, 0)}** | **100%** |
| Diferente do que o drone mostrou | {br(R['fora_do_dominio_ha'], 0)} | — |

O solo descoberto médio é de {br(R['solo_medio_pct'], 0)}% na região e de {br(v.drone.mean(), 0)}% nos voos: o drone foi levado a áreas mais degradadas que a média.

## Resultado por voo

| Voo | Solo no drone % | Solo no satélite % | Diferença |
|---|---:|---:|---:|
""" + "\n".join(f"| {rot(r.voo)} | {br(r.drone)} | {br(r.satelite)} | {'' if abs(r.satelite - r.drone) < .05 else '+' if r.satelite > r.drone else '−'}{br(abs(r.satelite - r.drone))} |" for r in v.sort_values("drone", ascending=False).itertuples()) + f"""

Cada estimativa do satélite foi feita por um modelo que não usou aquele voo.

## Limitações

- **Só solo descoberto.** A planta indesejável não entrou: no drone ela já era pouco confiável, e em 10 m se mistura mais. O nível aqui é um mínimo.
{dificil}
- **Subestima onde o solo aparece em manchas pequenas**, entre árvores ou moitas. Os casos mais visíveis são o {sub[0]} e o {sub[1]}.
- **A referência é o mapa do drone, não o campo.** Os erros dele passam para o satélite.
- **Vale para esta área ({S.NOME_AREA}) em {dmax.year}.** Em outra região ou ano é preciso voar e treinar de novo.
- **A máscara de pasto é de 2021** e chama de campo também lavoura baixa e capoeira rala. O MapBiomas seria melhor, mas o acesso direto ao arquivo foi recusado.

**Aviso sobre versões anteriores.** `fase-2-novo` e `fase-2-sem-precipitação` escolhiam as cenas do Sentinel-2 pela máscara do produto, que falha nesta região. A calibração do SAVI e a comparação com o satélite feitas lá podem ter usado pixels com nuvem.

## Arquivos

- `resultados/geotiff/nivel_solo_descoberto_10m.tif`, `solo_descoberto_pct_10m.tif` e `fora_do_dominio_10m.tif`: para abrir no QGIS.
- `resultados/mapas/` e `resultados/mapas.zip`: mapa da região e um mapa por voo.
- `resultados/tabelas/`: validação, solo por voo e os pixels usados no teste.
- Para refazer: rode as células do satélite no notebook `executar.ipynb` (a configuração fica nele).
"""
    (S.RAIZ / "RELATORIO.md").write_text(t, encoding="utf-8"); print(len(t))


if __name__ == "__main__":
    main()
