"""Pontos homólogos entre as fotos do voo (extração SIFT e pareamento), na GPU quando houver.

A versão CUDA da biblioteca fica num ambiente separado (PYTHON_GPU no executar.py) e roda como subprocesso; se não existir
ou falhar, tudo é refeito na CPU, com os mesmos parâmetros.
"""
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import config as C

PY_GPU = C.PYTHON_GPU                  # None: tudo na CPU


def limpar(db):
    for f in db.parent.glob(db.name + "*"):
        f.unlink()


def montar(db, pasta, metas, origem, threads, gpu):
    import pycolmap as pc
    t0 = time.time()
    dev = pc.Device.cuda if gpu else pc.Device.cpu
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = metas.attrs["dewarp"]
    leitor = pc.ImageReaderOptions()
    leitor.camera_model = "OPENCV"                   # k1, k2, p1, p2
    r = np.linspace(.01, .88, 200)                   # k3 de fábrica absorvido em k1 e k2
    k1, k2 = np.linalg.lstsq(np.c_[r ** 3, r ** 5], k1 * r ** 3 + k2 * r ** 5 + k3 * r ** 7, rcond=None)[0]
    leitor.camera_params = ",".join(f"{v:.12g}" for v in (fx, fy, cx, cy, k1, k2, p1, p2))
    ext = pc.FeatureExtractionOptions()
    ext.max_image_size, ext.num_threads, ext.use_gpu = C.SIFT_TAMANHO_FOTO, threads, gpu
    ext.sift.max_num_features = C.SIFT_PONTOS
    ext.sift.first_octave = 0               # sem ampliar a foto: 2,3x mais rápido, mesmo nº de pontos
    pc.extract_features(db, pasta, image_names=metas.foto.tolist(), camera_mode=pc.CameraMode.SINGLE,
                        reader_options=leitor, extraction_options=ext, device=dev)
    t1 = time.time()
    m = metas.set_index("foto")
    with pc.Database.open(db) as banco:
        banco.clear_pose_priors()
        for im in banco.read_all_images():
            r = m.loc[im.name]
            pr = pc.PosePrior()
            pr.corr_data_id = im.data_id
            pr.position = np.array([r.e - origem[0], r.n - origem[1], r.h - origem[2]])
            pr.position_covariance = np.diag([max(r.std_e, .02) ** 2, max(r.std_n, .02) ** 2, max(r.std_h, .03) ** 2])
            pr.coordinate_system = pc.PosePriorCoordinateSystem.CARTESIAN
            banco.write_pose_prior(pr)
    casa = pc.FeatureMatchingOptions()
    casa.use_gpu, casa.num_threads = gpu, threads
    par = pc.SpatialPairingOptions()
    par.ignore_z, par.max_num_neighbors, par.max_distance = True, C.VIZINHOS, C.DISTANCIA_VIZINHOS
    pc.match_spatial(db, matching_options=casa, pairing_options=par, device=dev)
    with pc.Database.open(db) as banco:
        if banco.num_images() < len(metas) or banco.num_verified_image_pairs() < 2 * len(metas):
            raise RuntimeError("pareamento insuficiente")
    return dict(extracao=round(t1 - t0), pareamento=round(time.time() - t0), gpu=int(gpu))


def banco_de_pontos(db, pasta, metas, origem, threads):
    limpar(db)
    if PY_GPU and PY_GPU.exists():
        arq = db.with_suffix(".pkl")
        arq.write_bytes(pickle.dumps((str(db), str(pasta), metas.to_dict("list"), metas.attrs["dewarp"], list(origem), threads)))
        r = subprocess.run([str(PY_GPU), __file__, str(arq)], capture_output=True, text=True)
        ok = arq.with_suffix(".ok")
        if r.returncode == 0 and ok.exists():
            t = pickle.loads(ok.read_bytes()); arq.unlink(); ok.unlink()
            return t
        print("GPU indisponível, seguindo na CPU:", r.stderr.strip().splitlines()[-1:] or r.returncode, flush=True)
        limpar(db)
    return montar(db, pasta, metas, origem, threads, False)


if __name__ == "__main__":
    import pandas as pd
    import pycolmap
    pycolmap.logging.minloglevel = 2
    if not pycolmap.has_cuda:
        raise SystemExit("biblioteca sem CUDA")
    arq = Path(sys.argv[1])
    db, pasta, d, dw, origem, threads = pickle.loads(arq.read_bytes())
    metas = pd.DataFrame(d); metas.attrs["dewarp"] = dw
    t = montar(Path(db), Path(pasta), metas, origem, threads, True)
    arq.with_suffix(".ok").write_bytes(pickle.dumps(t))
