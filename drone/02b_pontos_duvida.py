"""Etapa 02b — segunda rodada de pontos de TREINO, onde o primeiro modelo ficou em dúvida.

PONTOS_DUVIDA_INDESEJAVEL pontos por voo com probabilidade intermediária de planta indesejável e PONTOS_DUVIDA_SOLO com probabilidade
intermediária de solo. Não entram na validação, que continua sendo só o sorteio simples da etapa 02.
"""
from concurrent.futures import ProcessPoolExecutor

import cv2
import joblib
import numpy as np
import pandas as pd

import amostra as A
import cobertura as K
import config as C

PASTA = C.RAIZ / "dados" / "interpretacao"


def sortear(voo):
    cv2.setNumThreads(1)
    import zlib
    rf = joblib.load(C.RAIZ / "dados" / "modelo_cobertura.joblib"); rf.n_jobs = 1
    F, ok, T, *_ = K.preparar(voo, guardar=False)
    rng = np.random.default_rng(zlib.crc32(voo.encode()) + 1)
    l, c = np.nonzero(cv2.erode(ok.astype("uint8"), np.ones((21, 21), "uint8"), borderValue=0))
    i = rng.choice(len(l), min(30000, len(l)), replace=False); l, c = l[i], c[i]
    X_ = pd.DataFrame(F[:, l, c].T, columns=K.TODOS)
    p = rf.predict_proba(X_[K.ATRIBUTOS]); k = list(rf.classes_)
    baixo = X_.chm_topo.to_numpy() < C.ALTURA_DUVIDOSA
    pi = p[:, k.index(4)] + p[:, k.index(5)]; ps = p[:, k.index(3)]
    a = np.where(baixo & (pi > .25) & (pi < .65))[0]; b = np.where(baixo & (ps > .3) & (ps < .65))[0]
    esc = [*rng.choice(a, min(C.PONTOS_DUVIDA_INDESEJAVEL, len(a)), replace=False), *rng.choice(b, min(C.PONTOS_DUVIDA_SOLO, len(b)), replace=False)]
    R = A.Recortador(voo); L, I = [], []
    for j in esc:
        e, n = T * (c[j] + .5, l[j] + .5)
        L.append(dict(voo=voo, conjunto="treino", e=round(e, 2), n=round(n, 2))); I.append(R(e, n, lado=3.0, px=260))
    return L, I


if __name__ == "__main__":
    with ProcessPoolExecutor(max(1, C.PROCESSOS // 2)) as ex:
        s = list(ex.map(sortear, C.VOOS))
    P = pd.DataFrame([x for a, _ in s for x in a]); ims = [x for _, b in s for x in b]
    o = np.random.default_rng(11).permutation(len(P)); P = P.iloc[o].reset_index(drop=True); ims = [ims[i] for i in o]
    P.insert(0, "id", np.arange(1001, 1001 + len(P))); P.to_csv(PASTA / "pontos_duvida.csv", index=False)
    for k in range(0, len(P), 30):
        cv2.imwrite(str(PASTA / "pranchas" / f"duvida_{k // 30 + 1:02d}.png"), A.prancha(ims[k:k + 30], [str(i) for i in P.id[k:k + 30]], 6))
    print(len(P))
