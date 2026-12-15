"""Etapa 00 — o que há e o que falta dos voos: base antiga (BASE_VOOS, opcional) × arquivos no disco.

Só entram no modelo os voos com fotos no disco; os demais ficam registrados no relatório.
"""
import pandas as pd

import config as C


def contar(pasta):
    """(nº de JPG, nº de disparos com o JPG e os quatro TIF), casando pelo número de sequência."""
    seq, jpg = {}, []
    if pasta.exists():
        for f in pasta.glob("*_MS_*.TIF"):
            t = f.stem.split("_"); seq.setdefault(t[2], set()).add(t[4])
        jpg = [f.stem.split("_")[2] for f in pasta.glob("*_D.JPG")]
    return len(jpg), sum(len(seq.get(j, ())) == 4 for j in jpg)


def inventario():
    L = []
    if C.BASE_VOOS and C.BASE_VOOS.exists():
        d = pd.read_csv(C.BASE_VOOS, usecols=["id_captura", "campanha", "data_voo"], low_memory=False)
        d = d[d.campanha.str.startswith(C.BASE_FILTRO)]
        base = {c.split("/")[-1]: (len(g), g.data_voo.iloc[0]) for c, g in d.groupby("campanha")}
    else:
        base = {}
    todos = sorted(set(base) | set(C.VOOS))
    for v in todos:
        nj, n = contar(C.FOTOS / v)
        na = base[v][0] if v in base else nj
        L.append(dict(voo=v, ponto=C.rotulo(v, todos), data=base[v][1] if v in base else C.data_voo(v), disparos_na_base=na, jpg_no_disco=nj,
                      disparos_completos=n, situacao="sem fotos no disco" if not nj else "completo" if n >= na else "incompleto"))
    return pd.DataFrame(L)


if __name__ == "__main__":
    t = inventario()
    (C.RES / "tabelas").mkdir(parents=True, exist_ok=True)
    t.to_csv(C.RES / "tabelas" / "inventario_voos.csv", index=False)
    print(t.situacao.value_counts().to_string())
