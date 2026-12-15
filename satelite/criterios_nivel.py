"""Nível de degradação pela % de solo descoberto (linha "solo descoberto" da Tabela 5.4), com os limites da configuração."""
import numpy as np

import cfg as S

NIVEIS = S.CD.NIVEIS
LIM = tuple(S.CD.LIM_SOLO)
ROTULOS = S.CD.rotulos_solo("% de solo")


def nivel(solo, lim=LIM):
    return np.digitize(solo, np.array(lim) + 1e-9)
