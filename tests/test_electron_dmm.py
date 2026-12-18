"""Metal/metal faces use the electronic estimate (S-4, KB 47)."""

import unittest

from openkapitza.md.electron_dmm import (MEASURED_BAND_GW, TRANSITION_FALLBACK_W,
                                         interface_conductance)
from openkapitza.schema import load_material
from openkapitza.schema.flags import FlagSet
from openkapitza.schema.quantities import Quantity

T300 = Quantity(si=300.0, unit="K")


def h(a, b, T=T300):
    f = FlagSet()
    e = interface_conductance(load_material(a, FlagSet()), load_material(b, FlagSet()), T, f)
    return e, f


class ElectronDMM(unittest.TestCase):
    def test_al_cu_inside_measured_range(self):
        # Gundrum 2005 ~4 GW/m^2K; Li & Feser 2023 likely 8.5-8.8 (7-21).
        e, f = h("Al", "Cu")
        self.assertEqual(e.source, "edmm")
        self.assertTrue(4e9 <= e.h_K.si <= 9e9, e.h_K.si)
        self.assertIn("KAPITZA_ELECTRONIC", {str(x.code) for x in f.flags})
        self.assertNotIn("KAPITZA_PLACEHOLDER", {str(x.code) for x in f.flags})

    def test_linear_in_temperature(self):
        lo, _ = h("Al", "Cu", Quantity(si=150.0, unit="K"))
        hi, _ = h("Al", "Cu")
        self.assertAlmostEqual(hi.h_K.si / lo.h_K.si, 2.0, places=9)

    def test_formula(self):
        # Z = gamma T v_F; h = Za Zb / (4 (Za + Zb)), by hand for Al/Cu.
        za, zb = 135.0 * 300 * 2.03e6, 98.0 * 300 * 1.57e6
        e, _ = h("Al", "Cu")
        self.assertAlmostEqual(e.h_K.si, za * zb / (4 * (za + zb)), delta=1.0)

    def test_transition_metals_use_the_measured_class(self):
        for a, b in (("Ni200", "Ni200"), ("SS304", "SS304"), ("Al6061", "Ni200")):
            e, _ = h(a, b)
            self.assertEqual(e.source, "edmm_measured_class")
            self.assertEqual(e.h_K.si, TRANSITION_FALLBACK_W)
            self.assertGreaterEqual(e.h_K.si / 1e9, MEASURED_BAND_GW[0])

    def test_metal_on_semiconductor_stays_phonon(self):
        e, _ = h("Si", "Al")
        self.assertEqual(e.source, "dmm_debye")


if __name__ == "__main__":
    unittest.main()
