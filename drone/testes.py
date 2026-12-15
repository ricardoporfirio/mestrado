"""Testes dos critérios do livro e do tratamento da altura.   .venv/bin/python scripts/testes.py"""
import importlib.util
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import config as C
import criterios as R
import denso as X

spec = importlib.util.spec_from_file_location("modelo", Path(__file__).with_name("04_modelo.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


# Os testes da Tabela 5.4 usam os valores do livro, qualquer que seja a configuração do notebook.
LIVRO = dict(LIM_SOLO=(10, 20, 30), LIM_INDESEJAVEIS=(10, 20, 30), LIM_SOMA=(20, 40, 60),
             NOTA_SOLO=([0, 10, 20, 30, 60], [1, 2, 3, 4, 5]), NOTA_SOMA=([0, 20, 40, 60, 100], [1, 2, 3, 4, 5]))


class Tabela54(unittest.TestCase):
    def setUp(self):
        for k, v in LIVRO.items():
            p = mock.patch.object(C, k, v); p.start(); self.addCleanup(p.stop)

    def test_limites_solo(self):
        n = R.nivel_por_limites([0, 10, 10.1, 20, 20.1, 30, 30.1, np.nan], C.LIM_SOLO)
        self.assertEqual(n.tolist(), [0, 0, 1, 1, 2, 2, 3, -1])

    def test_limites_soma(self):
        n = R.nivel_por_limites([20, 20.1, 40, 59.9, 60], C.LIM_SOMA, ultimo_inclusivo=True)
        self.assertEqual(n.tolist(), [0, 1, 1, 2, 3])

    def test_soma_equivale_a_desejaveis(self):
        # desejáveis ≥80 ausente; 60–80 baixa; 40–60 moderado; ≤40 forte
        for des, esp in ((80, 0), (70, 1), (60, 1), (50, 2), (40, 3), (10, 3)):
            self.assertEqual(int(R.nivel_por_limites(100 - des, C.LIM_SOMA, True)), esp)

    def test_ficha2(self):
        # Ficha 2: 30% solo, 33,33% indesejáveis, 36,67% desejáveis -> pela Tabela 5.4, forte (soma 63,3 ≥ 60)
        n = R.niveis(30.0, 33.33)
        self.assertEqual((int(n["solo"]), int(n["indesejaveis"]), int(n["soma"]), int(n["final"])), (2, 3, 3, 3))

    def test_solo_sozinho_define(self):
        n = R.niveis(35.0, 0.0)
        self.assertEqual((int(n["soma"]), int(n["final"])), (1, 3))

    def test_nota_continua(self):
        self.assertAlmostEqual(float(R.nota_condicao(30, 0)), 4)
        self.assertAlmostEqual(float(R.nota_condicao(0, 0)), 1)
        self.assertTrue(np.isnan(R.nota_condicao(np.nan, np.nan)))


class OutrosNumerosDeNiveis(unittest.TestCase):
    def test_tres_niveis(self):
        n = R.nivel_por_limites([5, 10, 15, 20, 25, np.nan], (10, 20))
        self.assertEqual(n.tolist(), [0, 0, 1, 1, 2, -1])
        self.assertEqual(R.nivel_por_limites([20, 39.9, 40, 50], (20, 40), ultimo_inclusivo=True).tolist(), [0, 1, 2, 2])

    def test_dois_niveis(self):
        self.assertEqual(R.nivel_por_limites([5, 20, 20.1], (20,)).tolist(), [0, 0, 1])

    def test_tabela_com_tres_niveis(self):
        with mock.patch.multiple(C, LIM_SOLO=(10, 25), LIM_INDESEJAVEIS=(10, 25), LIM_SOMA=(25, 50)):
            for formato in ("md", "pdf"):
                self.assertTrue(all(len(l) == 4 for l in C.tabela_livro(formato)))
            self.assertEqual(C.tabela_livro("pdf")[0][1:], ["até 10%", "10 a 25%", "mais de 25%"])
            self.assertEqual(C.tabela_livro("pdf")[2][1:], ["75% ou mais", "50 a 75%", "até 50%"])


class Altura(unittest.TestCase):
    def test_duvidosa_fora_do_denominador(self):
        n = np.array([40, 10, 30, 20, 100, 0.0])
        s, i, b = M.percentuais(n)
        self.assertEqual((s, i, b), (30, 20, 100))
        s, i, b = M.percentuais(n, "indesejavel")
        self.assertEqual((s, i, b), (15, 60, 200))

    def test_terreno_em_encosta_com_arvore(self):
        y, x = np.mgrid[0:400, 0:400] * X.RES
        rng = np.random.default_rng(0)
        chao = .45 * x + 3 * np.sin(y / 18)                               # encosta de 45% ondulada
        z = chao + rng.normal(.15, .05, chao.shape)                       # pasto de 15 cm
        arv = np.hypot(x - 50, y - 50) < 4
        z[arv] = chao[arv] + 5 + rng.normal(0, .6, arv.sum())
        arb = np.hypot(x - 25, y - 70) < 1
        z[arb] = chao[arb] + 1.5
        d, _ = X.terreno(z, np.ones_like(z, bool), np.full(z.shape, .05))
        chm = z - d
        self.assertGreater(np.mean(chm[arv] > 1), .97)
        self.assertGreater(np.median(chm[arb]), 1.1)
        fora = ~arv & ~arb
        fora[:8] = fora[-8:] = False; fora[:, :8] = fora[:, -8:] = False
        self.assertLess(np.mean(chm[fora] > 1), .001)
        self.assertLess(abs(np.median(chm[fora]) - .05), .12)


class Meio(unittest.TestCase):
    def test_orientacao(self):
        self.assertEqual(R.nota_orientacao(np.array([0., 90, 180, 270, 45, 0]), np.array([20., 20, 20, 20, 20, 1])).tolist(), [5, 3, 1, 3, 4, 3])

    def test_pesos(self):
        w, rc = R.pesos()
        self.assertAlmostEqual(sum(w.values()), 1); self.assertAlmostEqual(w["condicao"], .75); self.assertLess(rc, .1)


if __name__ == "__main__":
    unittest.main()
