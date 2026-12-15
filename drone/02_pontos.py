"""Etapa 02 — sorteia os pontos de fotointerpretação e gera as pranchas de recortes.

Segue a lógica do SamplePoint indicado no livro (Booth et al., 2006): em cada ponto o intérprete diz o que
há no pixel central. Dois conjuntos independentes:
  treino     16 pontos por voo, estratificados por grupos espectrais/estruturais (cobre classes raras)
  validacao   8 pontos por voo, sorteio simples na área mapeada (serve para medir o acerto e as áreas)
Saída: dados/interpretacao/pontos.csv e pranchas/*.png. Os rótulos ficam em rotulos.csv.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

import amostra as A
import cobertura as K
import config as C

PASTA = C.RAIZ / "dados" / "interpretacao"
N_TREINO, N_VALID, GRUPOS = C.PONTOS_TREINO_POR_VOO, C.PONTOS_VALIDACAO_POR_VOO, 8


def sortear(voo):
    cv2.setNumThreads(1)
    F, ok, T, *_ = K.preparar(voo, guardar=False, sufixo="")      # o sorteio não depende da correção da luz
    rng = np.random.default_rng(abs(hash_estavel(voo)))
    # longe da borda do mosaico (a janela de 4 m precisa caber)
    dentro = cv2.erode(ok.astype("uint8"), np.ones((21, 21), "uint8"), borderValue=0) > 0
    l, c = np.nonzero(dentro)
    am = rng.choice(len(l), min(60000, len(l)), replace=False)
    X_ = F[:, l[am], c[am]].T
    Z = (X_ - np.median(X_, 0)) / (np.percentile(X_, 84, 0) - np.percentile(X_, 16, 0) + 1e-6)
    g = MiniBatchKMeans(GRUPOS, random_state=0, n_init=3).fit_predict(np.clip(Z, -5, 5))
    esc = np.concatenate([rng.choice(np.where(g == k)[0], min(N_TREINO // GRUPOS, (g == k).sum()), replace=False)
                          for k in range(GRUPOS)])
    L = [("treino", am[i]) for i in esc] + [("validacao", i) for i in rng.choice(len(l), N_VALID, replace=False)]
    R = A.Recortador(voo)
    linhas, rec = [], []
    for conj, i in L:
        e, n = T * (c[i] + .5, l[i] + .5)
        linhas.append(dict(voo=voo, conjunto=conj, e=round(e, 2), n=round(n, 2)))
        rec.append(R(e, n, lado=3.0, px=260))
    return linhas, rec


def hash_estavel(t):
    import zlib
    return zlib.crc32(t.encode())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--processos", type=int, default=4); a = ap.parse_args()
    (PASTA / "pranchas").mkdir(parents=True, exist_ok=True)
    voos = [v for v in C.VOOS if (C.PROC / v / "voo.json").exists()]
    with ProcessPoolExecutor(a.processos) as ex:
        saidas = list(ex.map(sortear, voos))
    P = pd.DataFrame([x for s, _ in saidas for x in s]); ims = [x for _, s in saidas for x in s]
    # embaralha para o intérprete não ver pontos do mesmo voo em sequência nem saber o conjunto
    ordem = np.random.default_rng(7).permutation(len(P))
    P = P.iloc[ordem].reset_index(drop=True); ims = [ims[i] for i in ordem]
    P.insert(0, "id", np.arange(1, len(P) + 1))
    P.to_csv(PASTA / "pontos.csv", index=False)
    for k in range(0, len(P), 30):
        cv2.imwrite(str(PASTA / "pranchas" / f"prancha_{k // 30 + 1:02d}.png"),
                    A.prancha(ims[k:k + 30], [f"{i}" for i in P.id[k:k + 30]], 6))
    print(len(P), "pontos em", len(voos), "voos;", -(-len(P) // 30), "pranchas")


if __name__ == "__main__":
    main()
