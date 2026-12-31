"""P0-2 closed (KB 48): brass/Al and Al/Al flats in air at 1 atm (Mahammed et al.,
HEFAT 2010; tests/benchmarks/mahammed_air.csv).

Their surfaces are characterised (sigma, slope, out-of-flatness, bulk hardness) and
crowned (5-40 um over a 25 mm face), so the joint is CMY + gas gap + the macro
constriction of P0-9. Hardness: Sridhar & Yovanovich's c1, c2 from the bulk
Brinell value, as the paper did. Brass and their Al are not in materials.yaml;
their k, E, nu replace the base entries' values here.
"""

import csv
import dataclasses
import math
import unittest
from pathlib import Path

from openkapitza import build_joint, run_continuum
from openkapitza.schema.quantities import Quantity

A = 4.91e-4
HBGM = 3.178
SURF = {  # sigma um, m, flatness um, H_B GPa, k, E GPa, nu, base material
    "A1": (0.166, 0.029, 7, 1.67, 121, 97, 0.32, "Cu"),
    "B1": (0.2, 0.04, 5, 1.36, 180, 69, 0.33, "Al6061"),
    "F1": (1.4, 0.09, 13, 1.36, 180, 69, 0.33, "Al6061"),
    "D1": (0.528, 0.05, 40, 1.36, 180, 69, 0.33, "Al6061"),
}
PAIRS = {"G1": ("A1", "B1"), "G2": ("F1", "D1")}


def sridhar(hb):
    k = hb / HBGM
    return (HBGM * (4.0 - 5.77 * k + 4.0 * k * k - 0.61 * k ** 3),
            -0.57 + 0.825 * k - 0.41 * k * k + 0.06 * k ** 3)


def measured(row):
    t1, t2, t3, t4, t5, t6, t7, t8 = row
    dT = 1.5 * (t4 - t5) - 0.5 * (t3 - t6)
    q = 121 * A / 2 * ((t1 - t2) + (t7 - t8)) / 0.015
    return dT / q, 0.5 * (t4 + t5)


def predict(run, F, Tm, gas=True, macro=True):
    a, b = (SURF[s] for s in PAIRS[run])
    c1a, c2a = sridhar(a[3]); c1b, c2b = sridhar(b[3])
    kw = dict(sigma_a_um=a[0], sigma_b_um=b[0], slope_a=a[1], slope_b=b[1],
              pressure_MPa=F / A / 1e6, temperature_K=Tm + 273.15,
              c1_a_GPa=c1a, c2_a=c2a, c1_b_GPa=c1b, c2_b=c2b)
    if gas:
        kw.update(gas="air", gas_pressure_kPa=101.325)
    if macro:
        kw.update(flatness_um=a[2] + b[2], joint_radius_mm=12.5, clamping="uniform")
    inp = build_joint(a[7], b[7], **kw)

    def own(m, s):
        return dataclasses.replace(m, k=Quantity(si=s[4], unit="W/mK"),
                                   E=Quantity(si=s[5] * 1e9, unit="Pa"),
                                   nu=Quantity(si=s[6], unit="-"))
    inp = dataclasses.replace(inp, material_a=own(inp.material_a, a),
                              material_b=own(inp.material_b, b))
    return run_continuum(inp, with_uncertainty=False).primary.h_joint.si


class MahammedAir(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).parent / "benchmarks" / "mahammed_air.csv"
        rows = list(csv.reader(l for l in p.open() if not l.startswith("#")))[1:]
        cls.points = [(r[0], float(r[1]), *measured([float(x) for x in r[2:]])) for r in rows]

    def ratios(self, **kw):
        return [predict(run, F, Tm, **kw) * R * A for run, F, R, Tm in self.points]

    def test_transcription_reproduces_their_resistances(self):
        R = {(run, F): r for run, F, r, _ in self.points}
        self.assertAlmostEqual(R[("G1", 1071)], 0.2661, delta=0.002)
        self.assertAlmostEqual(R[("G1", 3499)], 0.0744, delta=0.002)
        self.assertAlmostEqual(R[("G2", 647.15)], 0.45, delta=0.005)
        self.assertAlmostEqual(R[("G2", 2593.62)], 0.3145, delta=0.005)

    def test_air_joint_with_flatness(self):
        r = self.ratios()
        gm = math.exp(sum(map(math.log, r)) / len(r))
        self.assertTrue(all(0.8 < x < 2.0 for x in r), r)
        self.assertAlmostEqual(gm, 1.13, delta=0.06)       # 1.13; 1.06 without G1's first point
        rest = r[1:]
        self.assertAlmostEqual(math.exp(sum(map(math.log, rest)) / len(rest)), 1.06, delta=0.05)

    def test_air_and_flatness_both_matter(self):
        vac = self.ratios(gas=False)
        flat = self.ratios(macro=False)
        self.assertLess(max(vac), 1.0)      # without the air path the model reads low
        self.assertGreater(min(flat), 2.9)  # without the crown it reads 3-6x high


if __name__ == "__main__":
    unittest.main()
