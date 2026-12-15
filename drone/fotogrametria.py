"""Fotogrametria dos voos: posição e orientação das fotos, modelo de superfície (DSM) e câmeras.

SfM incremental (COLMAP/pycolmap) com as posições RTK do XMP como observações (1–3 cm) e a
calibração de fábrica da câmera (DewarpData) como ponto de partida. Sistema local: UTM 23S
deslocado pela origem do voo; altura = AbsoluteAltitude (RTK, elipsoidal).
"""
import re
import time
from pathlib import Path

import numpy as np

PADRAO = re.compile(r'drone-dji:(\w+)="([^"]*)"')


def ler_xmp(caminho):
    with open(caminho, "rb") as f:
        b = f.read(200_000)
    i, j = b.find(b"<x:xmpmeta"), b.find(b"</x:xmpmeta>")
    if i < 0 or j < i:
        raise ValueError(f"XMP ausente: {caminho}")
    return dict(PADRAO.findall(b[i:j].decode(errors="ignore")))


def dewarp(m):
    """DewarpData da DJI -> (fx, fy, cx, cy, k1, k2, p1, p2, k3); cx/cy em pixels absolutos."""
    v = [float(x) for x in m["DewarpData"].split(";")[1].split(",")]
    v[2] += float(m["CalibratedOpticalCenterX"])
    v[3] += float(m["CalibratedOpticalCenterY"])
    return v


def sfm(pasta_fotos, metas, origem, trabalho, threads=11):
    """Retorna (reconstrução pycolmap, estatísticas). metas: DataFrame com foto, e, n, h, std_*."""
    import pycolmap as pc
    trabalho.mkdir(parents=True, exist_ok=True)
    t0, tempos = time.time(), {}
    db = trabalho / "banco.db"
    if (trabalho / "0" / "points3D.bin").exists() and db.exists():      # execução interrompida depois do SfM
        rec = pc.Reconstruction(str(trabalho / "0"))
        with pc.Database.open(db) as banco:
            ajuste_final(rec, banco.read_all_pose_priors())
        return rec, dict(retomado=1, sfm=round(time.time() - t0))
    import pontos
    tempos.update(pontos.banco_de_pontos(db, pasta_fotos, metas, origem, threads))
    op = pc.IncrementalPipelineOptions()
    op.use_prior_position = True
    op.num_threads = threads
    op.multiple_models = False
    op.ba_refine_principal_point = True
    op.ba_refine_extra_params = False       # distorção de fábrica; refinada em ajuste_final()
    op.extract_colors = False
    op.ba_global_frames_ratio = op.ba_global_points_ratio = 1.35     # menos ajustes globais intermediários
    op.ba_global_max_refinements = 2
    op.ba_global_max_num_iterations = 30
    op.ba_local_max_refinements = 1
    op.ba_use_gpu = False
    op.random_seed = 1
    modelos = pc.incremental_mapping(db, pasta_fotos, trabalho, op)
    if not modelos:
        raise RuntimeError("SfM sem solução")
    tempos["sfm"] = time.time() - t0
    rec = max(modelos.values(), key=lambda r: r.num_reg_images())
    with pc.Database.open(db) as banco:
        priors = banco.read_all_pose_priors()
    ajuste_final(rec, priors)
    tempos["total"] = time.time() - t0
    return rec, {k: round(v) for k, v in tempos.items()}


def ajuste_final(rec, priors):
    """Ajuste de feixes global liberando também a distorção da lente, com as posições RTK."""
    import pycolmap as pc
    cfg = pc.BundleAdjustmentConfig()
    for i in rec.reg_image_ids():
        cfg.add_image(i)
    op = pc.BundleAdjustmentOptions()
    op.refine_focal_length = op.refine_principal_point = op.refine_extra_params = True
    op.print_summary = False
    pc.create_pose_prior_bundle_adjuster(op, pc.PosePriorBundleAdjustmentOptions(), cfg, priors, rec).solve()
    rec.update_point_3d_errors()
