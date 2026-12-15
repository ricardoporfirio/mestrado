"""Nível de degradação pela % de solo descoberto (linha "solo descoberto" da Tabela 5.4), com os limites da configuração."""
import numpy as np

import cfg as S

NIVEIS = S.CD.NIVEIS
LIM = tuple(S.CD.LIM_SOLO)
ROTULOS = [f"{NIVEIS[0]} (até {LIM[0]}% de solo)", f"{NIVEIS[1]} ({LIM[0]} a {LIM[1]}%)", f"{NIVEIS[2]} ({LIM[1]} a {LIM[2]}%)", f"{NIVEIS[3]} (mais de {LIM[2]}%)"]


def nivel(solo, lim=LIM):
    return np.digitize(solo, np.array(lim) + 1e-9)
