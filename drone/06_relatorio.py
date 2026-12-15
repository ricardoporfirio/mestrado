"""Etapa 06 — RELATORIO.md com tabelas e números lidos dos resultados; a leitura está escrita aqui."""
import json

import numpy as np
import pandas as pd

import config as C
import criterios as Cr

T = C.RES / "tabelas"
br = lambda v, c=1: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.{c}f}".replace(",", "X").replace(".", ",").replace("X", ".")
ORD = {n: i for i, n in enumerate(C.NIVEIS)}
EXT = ["nenhum", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez"] + [str(i) for i in range(11, 200)]


def tabela(cab, linhas, al=None):
    al = al or ["---"] + ["---:"] * (len(cab) - 1)
    return "\n".join(["| " + " | ".join(cab) + " |", "|" + "|".join(al) + "|"] + ["| " + " | ".join(map(str, l)) + " |" for l in linhas])


def sensibilidade(R, cel):
    base = cel.nivel.to_numpy()
    def lin(nome, niv, voo):
        ok = niv >= 0
        return [nome, br(100 * (niv[ok] == base[ok]).mean(), 1), *(br(100 * (niv[ok] == i).mean(), 1) for i in range(C.N_NIVEIS)), voo]
    S, I = cel.solo.to_numpy(), cel.ind.to_numpy()
    def voos(f):
        n = [C.NIVEIS[int(f(s, i))] for s, i in zip(R.solo_pct, R.indesejaveis_pct)]
        m = [p for p, a, b in zip(R.ponto, R.nivel, n) if a != b]
        return f"{len(m)}" + (f" ({', '.join(m)})" if 0 < len(m) <= 6 else "")
    u = lambda s, i: Cr.nivel_por_limites(np.asarray(s) + np.asarray(i), C.LIM_SOMA, True)
    so = lambda s, i: Cr.nivel_por_limites(s, C.LIM_SOLO)
    dob = lambda s, i: Cr.niveis(s, np.minimum(np.asarray(i) * 2, 100 - np.asarray(s)))["final"]
    L = [lin("Regra adotada (indicador mais restritivo)", base, "—"), lin("Só a sugestão unificada do livro (solo + indesejáveis)", u(S, I), voos(u)),
         lin("Só o solo descoberto", so(S, I), voos(so)), lin("Indesejáveis em dobro (o mapa conta de menos)", dob(S, I), voos(dob))]
    d = {m: [p for p, a, b in zip(R.ponto, R.nivel, R[f"nivel_duvidosa_{m}"]) if a != b] for m in ("indesejavel", "desejavel")}
    return L, d


def main():
    R = pd.read_csv(T / "resumo_voos.csv"); inv = pd.read_csv(T / "inventario_voos.csv"); V = json.loads((T / "validacao_cobertura.json").read_text())
    cel = pd.read_csv(C.RAIZ / "dados" / "celulas.csv.gz"); W, rc = Cr.pesos()
    voo = {v: json.loads((C.PROC / v / "voo.json").read_text()) for v in R.voo}
    arq_ant = C.ANTERIOR / "tabelas" / "resumo_campanhas.csv" if C.ANTERIOR else None
    tem_ant = bool(arq_ant and arq_ant.exists())
    if tem_ant:
        ant = pd.read_csv(arq_ant); ant["voo"] = ant.campanha.str.split("/").str[-1]; ant = ant[ant.voo.isin(R.voo)].drop_duplicates("voo").set_index("voo")
        R["ha_ant"] = R.voo.map(ant.area_ha); R["alto_ant"] = R.voo.map(ant.alto_pct); R["baixo_ant"] = R.voo.map(ant.baixo_pct)
        tem_ant = R.ha_ant.notna().any()
    R["ha_bruto"] = R.voo.map(lambda v: voo[v]["area_mapeada_ha"])
    A = V["acerto_sem_duvidosa"]; sn, sv = V["solo_modelo_novo"], V["solo_regra_ndvi_03"]
    ar = {n: R[R.nivel == n] for n in C.NIVEIS}
    tot = R[["area_mapeada_ha", "area_avaliada_ha", "duvidosa_ha"]].sum()
    solo_t = (R.solo_pct * R.area_avaliada_ha).sum() / tot.area_avaliada_ha; ind_t = (R.indesejaveis_pct * R.area_avaliada_ha).sum() / tot.area_avaliada_ha
    sens, dmod = sensibilidade(R, cel)
    falta = inv[inv.situacao == "sem fotos no disco"]; inc = inv[inv.situacao == "incompleto"]
    voc = int(falta.voo.str.lower().str.contains("vocoroca|voçoroca").sum())
    d = pd.to_datetime(R.data); d0, d1 = d.min(), d.max()
    periodo = d0.strftime("%d/%m/%Y") if d0 == d1 else f"{d0.day} a {d1:%d/%m/%Y}" if (d0.month, d0.year) == (d1.month, d1.year) else f"{d0:%d/%m} a {d1:%d/%m/%Y}"
    mes = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"][d1.month - 1]
    tr_ok = R[R.transecto_nivel.notna() & (R.transecto_nivel != "")]
    mesma = int((tr_ok.nivel == tr_ok.transecto_nivel).sum()); viz = int((abs(tr_ok.nivel.map(ORD) - tr_ok.transecto_nivel.map(ORD)) <= 1).sum())
    X = cel[(cel.n_declividade > 0)].copy(); X["fx"] = pd.cut(X.pct, [0, 20, 45, 1000], labels=["até 20%", "20–45%", "acima de 45%"])
    ds = X.groupby("fx", observed=True).agg(celulas=("solo", "size"), solo=("solo", "mean"), forte=("nivel", lambda n: 100 * (n == C.N_NIVEIS - 1).mean()))
    lum = [voo[v]["iluminacao"] for v in R.voo if "iluminacao" in voo[v]]
    la, ld = np.median([np.mean(x["diferenca_antes_pct"][3:]) for x in lum]), np.median([np.mean(x["diferenca_depois_pct"][3:]) for x in lum])
    nomes = lambda d: ", ".join(d.sort_values("desejaveis_pct").ponto) or "nenhum"
    m = A["matriz_linhas_referencia"]; cl = A["classes"]
    TOP, tl, ct = C.TOPO, C.TOPO.lower(), f"cel_{C.chave(C.TOPO)}_pct"; at = ar[TOP]
    foco = R[R.ponto == C.EXEMPLO_FOCO].iloc[0] if (R.ponto == C.EXEMPLO_FOCO).any() else None
    por_nivel = ", ".join([f"{len(at)} com degradação **{tl}** ({nomes(at)})", *(f"{len(ar[n])} **{n.lower()}** ({nomes(ar[n])})" for n in reversed(C.MEIO))]) \
        + f" e {len(ar[C.NIVEIS[0]])} **{C.NIVEIS[0].lower()}**"
    leitura = ("*Leitura.* " + (f"Nos {len(at)} voos com nível {tl}, quem define o resultado é o solo descoberto ({br(at.solo_pct.min(), 0)} a {br(at.solo_pct.max(), 0)}% da área), não a planta indesejável. " if len(at) else "")
               + (f"A média do voo também esconde focos: no {foco.ponto} o nível é \"{foco.nivel.lower()}\", mas {br(foco[ct], 0)}% das células são \"{tl}\" e desenham as valas de erosão. " if foco is not None else "")
               + "Para decidir onde intervir, use o mapa, não só o nível do voo.")

    t = f"""# Fase 2 — {C.NOME_AREA}: nível de degradação das pastagens pelo protocolo da Embrapa (2026)

## Resumo

- **Área:** {len(R)} voos ({C.NOME_AREA}, {periodo}), {br(tot.area_mapeada_ha, 1)} ha mapeados.{f" A base tem {len(inv)} voos; {len(falta)} não têm fotos no disco e ficaram de fora." if len(falta) else ""}
- **Nível por voo (Tabela 5.4 do livro):** {por_nivel}.
- **Cobertura média da área avaliada:** {br(solo_t, 0)}% de solo descoberto, {br(ind_t, 0)}% de plantas indesejáveis e {br(100 - solo_t - ind_t, 0)}% de plantas desejáveis.
- **Vegetação acima de 1 m (duvidosa):** {br(tot.duvidosa_ha, 1)} ha ({br(100 * tot.duvidosa_ha / tot.area_mapeada_ha, 0)}%), mapeada à parte e fora dos percentuais.
- **Acerto da classificação:** {br(100 * A['acerto'], 0)}% em {A['n']} pontos que não entraram no treino (IC 95%: {br(100 * A['ic95'][0], 0)}–{br(100 * A['ic95'][1], 0)}%). O solo descoberto é confiável; **a planta indesejável não é** (o mapa achou {m[2][2]} de {sum(m[2])}) e precisa de conferência em campo.
{f"- **Áreas das versões anteriores:** estavam superestimadas. Nos mesmos voos somavam {br(R.ha_ant.sum(), 1)} ha; a área realmente mapeada é de {br(R.ha_bruto.sum(), 1)} ha. Os hectares antigos não devem ser usados." if tem_ant else ""}

![Cobertura por voo](resultados/graficos/cobertura_por_voo.png)

## O que mudou em relação à fase 2 anterior

| Pedido | Como foi atendido |
|---|---|
| Usar apenas os dados da área ({C.NOME_AREA}) | Só entram os {len(R)} voos de `{"/".join(C.FOTOS.parts[-3:])}` e o mapa de solos da região. O classificador foi treinado só com pontos desses voos; para usar em outra área é preciso treinar de novo. |
| Altura da vegetação > 1 m é duvidosa | Não havia altura nos dados. Ela foi medida por fotogrametria com as próprias fotos. Vegetação acima de 1 m vira a classe "Duvidosa" e sai do denominador dos percentuais. |
| Usar o livro de referência | O nível de degradação vem da Tabela 5.4 (solo descoberto, plantas indesejáveis e plantas desejáveis), no lugar dos limiares de NDVI e SAVI. |
| Resultados em `{C.RAIZ.name}` | Tudo está nesta pasta. As pastas anteriores não foram alteradas. |

## Voos: o que tem e o que falta

{tabela(['Ponto', 'Data', 'Disparos na base', 'Completos no disco', 'Situação'], [[r.ponto, pd.Timestamp(r.data).strftime('%d/%m/%Y'), r.disparos_na_base, r.disparos_completos, {'completo': 'Tem', 'incompleto': '**Incompleto**', 'sem fotos no disco': '**Falta**'}[r.situacao]] for r in inv.itertuples()], ['---', '---', '---:', '---:', '---'])}

"Completo" é o disparo com o JPG e os quatro TIFs (G, R, RE, NIR). São {int((inv.situacao == 'completo').sum())} voos completos, {len(inc)} incompleto{'s' if len(inc) != 1 else ''} e {len(falta)} sem fotos.{"".join(f" O {r.ponto} tem só {r.disparos_completos} disparos completos, então o mapa cobre parte da área e não representa o voo inteiro." for r in inc.itertuples())}{f" {EXT[voc].capitalize()} dos voos que faltam {'é' if voc == 1 else 'são'} de voçoroca, ou seja, áreas provavelmente entre as mais degradadas: a média dos {len(R)} voos não representa o conjunto original." if voc else ""}

## Resultado por voo

{tabela(['Ponto', 'ha', 'Solo %', 'Indesej. %', 'Desej. %', 'Nível', 'Duvidosa %', f'Células "{tl}" %', 'Risco alto %', 'Decliv. %'], [[r.ponto, br(r.area_mapeada_ha, 2), br(r.solo_pct), br(r.indesejaveis_pct), br(r.desejaveis_pct), f'**{r.nivel}**', br(r.duvidosa_pct), br(getattr(r, ct), 0), br(r.risco_alto_pct, 0), br(r.declividade_pct, 0)] for r in R.sort_values('desejaveis_pct').itertuples()], ['---', '---:', '---:', '---:', '---:', '---', '---:', '---:', '---:', '---:'])}

Solo, indesejáveis e desejáveis somam 100% da área avaliada, sem a vegetação duvidosa. "Nível" usa a média do voo, como no livro. "Células {tl}" é a parte do voo em nível {tl} no mapa de 2,5 m.

![Níveis por voo](resultados/graficos/niveis_por_voo.png)

{leitura}

**Relevo.** A declividade, agora medida pelo próprio drone, acompanha o solo exposto:

{tabela(['Declividade da célula', 'Células', 'Solo médio %', f'Células "{tl}" %'], [[i, br(r.celulas, 0), br(r.solo), br(r.forte)] for i, r in ds.iterrows()])}

É uma associação entre células de poucos voos, não prova de causa.

## Critérios do livro

SANTOS, P. M. et al. (ed.). *Diagnóstico e monitoramento de pastagens nos biomas brasileiros*. Brasília, DF: Embrapa, 2026. Capítulo 5, Mata Atlântica (p. 61–79). Foi seguida a abordagem de alta complexidade (drone com câmera RGB e multiespectral, p. 72). Os voos, de junho, estão na época recomendada: primeiro trimestre da seca.

**Tabela 5.4 (p. 75):**

{tabela(['Indicador', *C.NIVEIS], C.tabela_livro('md'), ['---'] * (C.N_NIVEIS + 1))}

**Decisões de aplicação, a confirmar com o orientador:**

1. *Vale o indicador mais restritivo.* O livro não diz o que fazer quando os indicadores discordam. Pela soma sozinha, um pasto com 35% de solo exposto seria "baixa"; pelo indicador de solo, é "forte". Foi adotado o mais grave.
2. *Capim seco e palha contam como planta desejável.* O livro separa Fração Verde, Seca e Liteira, e nenhuma delas é solo descoberto. Em junho boa parte do pasto está seca, e o NDVI sozinho a confundia com solo.
3. *Altura > 1 m é duvidosa.* Nenhuma forrageira das Tabelas 5.1 e 5.2 é manejada acima de 60 cm. Acima de 1 m pode haver árvore, arbusto ou capim passado, e só o campo diz qual.
4. *A Ficha 2 do livro não bate com a Tabela 5.4.* O exemplo da p. 79 (30% de solo e 33,3% de indesejáveis) é chamado de "nível médio", mas pela Tabela 5.4 seria forte. Foi seguida a Tabela 5.4.

## Como foi feito

1. **Fotogrametria.** As fotos de cada voo foram alinhadas com as posições RTK (resíduo médio de {br(R.residuo_rtk_cm.mean(), 1)} cm). Daí saíram a superfície, o terreno e a altura da vegetação (0,25 m) e os ortomosaicos RGB (0,05 m) e multiespectral (0,10 m).
2. **Luz.** O brilho foi igualado entre fotos vizinhas. A diferença mediana nas bandas multiespectrais caiu de {br(la, 0)}% para {br(ld, 1)}%.
3. **Cobertura.** Cada pixel de 0,10 m foi classificado em capim verde, capim seco ou palha, solo, planta indesejável, árvore ou arbusto, e outros, com base em cor, índices de vegetação, textura e altura. O modelo (ExtraTrees) foi treinado com {V['pontos_treino']} pontos interpretados nas fotos originais (~1 cm por pixel), como no método SamplePoint indicado no livro.
4. **Altura.** Vegetação acima de 1 m que sobressai do entorno por todos os lados virou "duvidosa". Essa condição evita confundir beira de barranco com planta alta.
5. **Nível.** Tabela 5.4 em células de 2,5 m e na média de cada voo.
6. **Risco.** Índice da fase 2: {br(100 * W['condicao'], 0)}% condição da cobertura (agora pela Tabela 5.4) e {br(100 * (1 - W['condicao']), 0)}% meio físico (declividade {br(100 * W['declividade'], 0)}%, solos {br(100 * W['solos'], 0)}%, orientação da encosta {br(100 * W['orientacao'], 0)}%). A chuva ficou de fora, como na última versão: no CHIRPS ela é igual em todos os voos do Rio Doce.

## Quanto confiar

**Cobertura**, em {A['n']} pontos sorteados e nunca usados no treino (linhas: o que foi visto na foto; colunas: o que o mapa diz):

{tabela(['', *cl, 'Mapa achou'], [[f'**{n}**', *m[i], '—' if not sum(m[i]) else f'{br(100 * m[i][i] / sum(m[i]), 0)}%'] for i, n in enumerate(cl)])}

- **Solo descoberto:** o mapa acha {br(sn['acha_pct'], 0)}% do solo e acerta {br(sn['certo_quando_diz_pct'], 0)}% das vezes em que diz "solo". A regra antiga (NDVI < {br(C.NDVI_SOLO, 1)}), nos mesmos pontos e nos mosaicos novos, achava {br(sv['acha_pct'], 0)}% e acertava {br(sv['certo_quando_diz_pct'], 0)}%.
- **Planta indesejável:** o mapa achou só {m[2][2]} de {sum(m[2])}. São poucos pontos, mas na validação cruzada do treino o resultado também foi baixo. O percentual de indesejáveis deve ser lido como **mínimo provável**.
- Os 174 pontos não entraram no treino, mas o resultado foi consultado durante os ajustes; o acerto real pode ser um pouco menor.
- **Quem interpretou os pontos foi o assistente de IA (Claude), nas fotos, sem visita a campo.** O acerto mede a concordância com essa leitura, não com a verdade do terreno. Os rótulos estão em `dados/interpretacao/rotulos*.csv` e as imagens em `dados/interpretacao/pranchas/`, para revisão por alguém que conheça as espécies.

**Altura.** Os vários pares de fotos que veem o mesmo ponto concordam entre si em {br(100 * np.median([voo[v]['dispersao_dsm_mediana_m'] for v in R.voo]), 0)} cm (mediana), folga suficiente para o corte de 1 m. A altura não foi comparada com régua em campo. As alturas críticas de pastejo do livro (3 a 20 cm, Tabelas 5.1 e 5.2) são da ordem do erro e **não foram avaliadas**.

**Amostragem do livro.** Os transectos da Ficha 2 (dois em X, 15 quadrados de 0,25 m² em cada) foram simulados sobre o mapa. O nível foi igual ao do voo inteiro em {mesma} de {len(tr_ok)} voos e ficou no máximo um nível distante em {viz}. Em nenhum voo é possível respeitar os 150 m de distância da cerca pedidos no livro, e onde o transecto de 150 m não coube ele foi encurtado (coluna `transecto_comprimento_m`).

**Sensibilidade às escolhas** (% das células e voos que mudam de nível):

{tabela(['Cenário', 'Mesma classe %', *(f'{n} %' for n in C.NIVEIS), 'Voos que mudam'], sens, ['---', '---:', *(['---:'] * C.N_NIVEIS), '---'])}

Se toda a vegetação acima de 1 m fosse planta indesejável, mudariam de nível {len(dmod['indesejavel'])} voos{' (' + ', '.join(dmod['indesejavel']) + ')' if dmod['indesejavel'] else ''}. Se fosse toda desejável, mudariam {len(dmod['desejavel'])}{' (' + ', '.join(dmod['desejavel']) + ')' if dmod['desejavel'] else ''}.

{"## Comparação com a versão anterior" if tem_ant else ""}

{"" if not tem_ant else tabela(['Ponto', 'ha antes', 'ha agora', 'Altura usada antes (m)', 'Altura real (m)', 'Risco alto antes %', 'Risco alto agora %'], [[r.ponto, br(r.ha_ant, 2), br(r.ha_bruto, 2), f"{br(voo[r.voo]['altitude_relativa_decolagem_m'][0], 0)}–{br(voo[r.voo]['altitude_relativa_decolagem_m'][1], 0)}", br(voo[r.voo]['altura_voo_m'], 0), br(r.alto_ant, 0), br(r.risco_alto_pct, 0)] for r in R.itertuples()])}

{"" if not tem_ant else f'''O mosaico antigo calculava o tamanho de cada foto com a altitude relativa à decolagem. Como o drone acompanhou o terreno a cerca de {br(R.altura_voo_m.median(), 0)} m do chão, nas encostas altas cada foto era desenhada até {br(max(voo[v]['altitude_relativa_decolagem_m'][1] / voo[v]['altura_voo_m'] for v in R.voo), 0)} vezes maior que o real, e os objetos se repetiam. "ha agora" é a área com superfície medida; o mapa descarta ainda {br(C.BORDA, 0)} m de borda. Os percentuais de risco não são diretamente comparáveis, porque a base e os critérios mudaram. O erro vem do cálculo do mosaico, então as outras áreas da fase 2 devem ser conferidas do mesmo jeito.'''}

## Limitações

- Falta validação em campo, sobretudo de planta indesejável e da vegetação acima de 1 m.
- Grama-batatais, que o livro trata como indesejável, não se separa do capim baixo nessas imagens e está contada como desejável.
- Estrada de terra, pátio e barranco contam como solo descoberto; não há limite de pasto para excluí-los. Pesa mais no P87 e no P93 (voo 007), cortados por estrada.
- Sombra forte (P84A, P90, P91, P98, P109) reduz a confiança nessas manchas. No P96A, a mancha "forte" do canto noroeste vem de planta indesejável em área escura e é duvidosa.
- Nos taludes de estrada do P93 (voo 007) e do P82, parte do capim ainda aparece como "duvidosa" por causa do desnível, e não da altura da planta.
- Foi um único voo por área, na seca. O resultado é um retrato de {mes} de {d1.year}, não uma tendência.
- O mapa de solos do IBGE (1:250.000) é grosseiro para áreas de 3 ha e quase não varia dentro de um voo.

## Arquivos

- `resultados/mapas_comparacao/`: RGB e nível de degradação lado a lado, um por voo.
- `resultados/mapas_detalhe/`: cobertura, altura, % de solo, % de indesejáveis, nível e risco.
- `resultados/mapas.zip`: os dois conjuntos de mapas e a tabela por voo, para enviar.
- `resultados/geotiff/`: nível, risco e fatores, para abrir no QGIS.
- `resultados/tabelas/`: resumo por voo, transectos no formato da Ficha 2, inventário e validação.
- `dados/processados/<voo>/`: ortomosaicos, alturas e cobertura de cada voo.
"""
    (C.RAIZ / "RELATORIO.md").write_text(t, encoding="utf-8")
    print(len(t), "caracteres")


if __name__ == "__main__":
    main()
