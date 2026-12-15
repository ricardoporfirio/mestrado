"""Recortes das fotos originais em pontos do terreno, para fotointerpretação no estilo SamplePoint."""
import cv2
import numpy as np
import rasterio

import config as C
import denso as X
import orto as O


def abrir_modelo(voo):
    return C.PROC / voo / "modelo" / "poses.npz"


class Recortador:
    """Recorta, da foto que vê o ponto mais na vertical, uma janela quadrada de `lado` metros."""

    def __init__(self, voo, rec=None, alturas=None, origem=None, nadir=None, pasta=None):
        import json
        self.pasta = pasta or C.FOTOS / voo
        info = json.loads((C.PROC / voo / "voo.json").read_text()) if origem is None else dict(origem=origem)
        self.o = np.array(info["origem"])
        self.poses, self.intr, self.dist, self.tam = X.cameras(rec or abrir_modelo(voo))
        self.nomes = [n for n, (R, c) in self.poses.items() if abs(R[2, 2]) > .98]      # só a nadir
        self.C = np.array([self.poses[n][1] for n in self.nomes])
        if alturas is None:
            with rasterio.open(C.PROC / voo / "alturas.tif") as s:
                z, dtm = s.read(1), s.read(2)
                self.T = s.transform
            self.z = np.where(np.isfinite(z), z, dtm) - self.o[2]
        else:
            self.z, self.T = alturas

    def __call__(self, e, n, lado=4.0, px=300, marca=True):
        c, l = ~self.T * (e, n)
        z = float(self.z[int(l), int(c)])
        P = np.array([e - self.o[0], n - self.o[1], z])
        for i in np.argsort(np.hypot(*(self.C[:, :2] - P[:2]).T))[:6]:
            R, cen = self.poses[self.nomes[i]]
            d = lado / 2 * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
            Q = np.vstack([P, np.c_[P[:2] + d, np.full(4, z)]])
            x, y = O._normalizado(Q, R, cen)
            u, v = O._distorcer(x, y, X.K_escala(self.intr, 1), self.dist)
            if u[1:].min() < 0 or v[1:].min() < 0 or u[1:].max() >= self.tam[0] or v[1:].max() >= self.tam[1]:
                continue
            im = cv2.imread(str(self.pasta / self.nomes[i]))
            alvo = np.float32([[0, 0], [px, 0], [px, px], [0, px]])
            H = cv2.getPerspectiveTransform(np.float32(np.c_[u, v][1:]), alvo)
            a = cv2.warpPerspective(im, H, (px, px), flags=cv2.INTER_AREA if px < 250 else cv2.INTER_LINEAR)
            if marca:
                k = px // 2
                for cor, e_ in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                    for a0, a1 in ((-16, -5), (5, 16)):
                        cv2.line(a, (k + a0, k), (k + a1, k), cor, e_)
                        cv2.line(a, (k, k + a0), (k, k + a1), cor, e_)
            return a
        return np.zeros((px, px, 3), "uint8")


def prancha(recortes, rotulos, colunas=6):
    L = []
    for im, r in zip(recortes, rotulos):
        f = np.zeros((22, im.shape[1], 3), "uint8")
        cv2.putText(f, str(r), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        L.append(cv2.copyMakeBorder(np.vstack([f, im]), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(90, 90, 90)))
    while len(L) % colunas:
        L.append(np.zeros_like(L[0]))
    return np.vstack([np.hstack(L[i:i + colunas]) for i in range(0, len(L), colunas)])
