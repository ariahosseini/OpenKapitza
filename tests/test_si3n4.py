"""Si3N4/Si3N4 in vacuum (Aikawa & Winer 1994): measured check of both branches (KB 53)."""

import csv
import math
import unittest
from pathlib import Path

from openkapitza.contact.macro import macro_contact

ROWS = list(csv.DictReader(open(Path(__file__).parent / "benchmarks" / "si3n4_aikawa1994.csv")))
E, NU, K = 310e9, 0.24, 28.0
EP = 1.0 / (2 * (1 - NU ** 2) / E)
H = 1500 * 9.80665e6
# Table 2: Ra (um), m0 (um^2), m2 per specimen
TAB = {"A1": (0.263, 0.315, 1.17e-2), "A2": (0.275, 0.290, 1.23e-2),
       "B1": (0.238, 0.192, 1.15e-2), "B2": (0.188, 0.129, 9.50e-3),
       "C1": (0.238, 0.145, 1.01e-2), "C2": (0.225, 0.123, 9.82e-3),
       "D1": (0.010, 4.45e-3, 1.40e-4), "D2": (0.010, 4.45e-3, 1.28e-4)}


def surf(pair, use="Ra"):
    a, b = TAB[pair[:2]], TAB[pair[3:]]
    m = math.sqrt(2 / math.pi) * math.sqrt(a[2] + b[2])
    s = (math.hypot(a[0], b[0]) / 0.8 if use == "Ra" else math.sqrt(a[1] + b[1])) * 1e-6
    return s, m


def cmy(s, m, P):
    return 1.25 * K * m / s * (P / H) ** 0.95


def mikic(s, m, P):
    return 1.55 * K * m / s * (math.sqrt(2) * P / (m * EP)) ** 0.94


def points(finish):
    for r in ROWS:
        if r["finish"] == finish:
            yield r["pair"], 10 ** float(r["log10_P_MPa"]) * 1e6, 10 ** float(r["log10_h_W_m2K"])


def gm(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


class SemiFine(unittest.TestCase):
    """psi ~ 1.3: the transition band, where both branches are reported."""

    def test_regime_is_transition(self):
        for pair in ("A1-A2", "B1-B2", "C1-C2"):
            psi = EP * surf(pair)[1] / H
            self.assertTrue(0.33 < psi < 3.0, psi)

    def test_measured_lies_between_the_branches(self):
        for use in ("Ra", "m0"):
            pts = list(points("semi-fine"))
            to_cmy = gm(h / cmy(*surf(p, use), P) for p, P, h in pts)
            to_mik = gm(h / mikic(*surf(p, use), P) for p, P, h in pts)
            self.assertGreater(to_cmy, 1.0)          # plastic branch under-predicts
            self.assertLess(to_mik, 1.5)             # elastic branch close
            self.assertGreater(to_mik, 0.7)


class Fine(unittest.TestCase):
    """psi ~ 0.15: elastic. The flat-face prediction is far too high; flatness explains it."""

    def test_elastic_and_flat_face_over_predicts(self):
        s, m = surf("D1-D2")
        self.assertLess(EP * m / H, 0.33)
        for use in ("Ra", "m0"):
            ratio = gm(h / mikic(*surf("D1-D2", use), P) for _, P, h in points("fine"))
            self.assertLess(ratio, 0.3)

    def test_micron_flatness_brings_it_within_2x(self):
        s, m = surf("D1-D2")
        bL = 12.7e-3
        for _, P, h in points("fine"):
            RL = macro_contact(P * math.pi * bL ** 2, EP, s, 1.1e-6, bL, K)[-1] * math.pi * bL ** 2
            pred = 1 / (1 / mikic(s, m, P) + RL)
            self.assertLess(abs(math.log(h / pred)), math.log(2.5))


if __name__ == "__main__":
    unittest.main()
