"""Critérios do livro (Tabela 5.4) e da suscetibilidade, em funções puras (testadas em testes.py)."""
import numpy as np

import config as C


def nivel_por_limites(v, lim, ultimo_inclusivo=False):
    """Índice do nível em NIVEIS (0 = o mais leve); −1 sem dado. Aceita qualquer número de limites (um a menos que
    o de níveis). O limite pertence ao nível de baixo, salvo o último da soma (≥ 60 é Forte, como no livro)."""
    v = np.asarray(v, float)
    lim = list(lim)
    with np.errstate(invalid="ignore"):
        n = sum((v > l).astype(int) for l in lim[:-1]) + ((v >= lim[-1]) if ultimo_inclusivo else (v > lim[-1])).astype(int)
    return np.where(np.isfinite(v), n, -1).astype("int8")


def niveis(solo, indes):
    """Nível por indicador e nível final (o mais restritivo). Entradas em % da área avaliada."""
    solo, indes = np.asarray(solo, float), np.asarray(indes, float)
    s = nivel_por_limites(solo, C.LIM_SOLO)
    i = nivel_por_limites(indes, C.LIM_INDESEJAVEIS)
    u = nivel_por_limites(solo + indes, C.LIM_SOMA, ultimo_inclusivo=True)
    return dict(solo=s, indesejaveis=i, soma=u, final=np.maximum(np.maximum(s, i), u))


def nota_condicao(solo, indes):
    """Nota contínua 1–5 da condição; os limites da Tabela 5.4 caem nas notas 2, 3 e 4."""
    solo, indes = np.asarray(solo, float), np.asarray(indes, float)
    return np.maximum.reduce([np.interp(solo, *C.NOTA_SOLO), np.interp(indes, *C.NOTA_SOLO),
                              np.interp(solo + indes, *C.NOTA_SOMA)]) + 0 * solo


def nota_tabela(v, tab):
    out, ant = np.zeros(np.shape(v)), -np.inf
    for lim, nota, _ in tab:
        out[(v >= ant) & (v < lim)] = nota
        ant = lim
    return out


def nota_orientacao(asp, pct):
    """asp = azimute da descida, em graus a partir do norte."""
    o = np.floor(((np.nan_to_num(asp) + 22.5) % 360) / 45).astype(int)
    n = np.asarray(C.NOTA_OCTANTE, float)[o]
    return np.where(np.isfinite(asp) & np.isfinite(pct), np.where(pct < C.PLANO_PCT, C.NOTA_PLANO, n), 0)


def ahp(m):
    m = np.array(m, float)
    val, vet = np.linalg.eig(m)
    i = int(np.argmax(val.real)); w = abs(vet[:, i].real); n = len(m)
    ir = {1: 0, 2: 0, 3: .58, 4: .9}[n]
    return w / w.sum(), ((val[i].real - n) / (n - 1) / ir if ir else 0.0)


def pesos():
    (g, rg), (m, rm) = ahp(C.AHP_GRUPOS), ahp(C.AHP_MEIO)
    return dict(condicao=g[0], declividade=g[1] * m[0], solos=g[1] * m[1], orientacao=g[1] * m[2]), max(rg, rm)
