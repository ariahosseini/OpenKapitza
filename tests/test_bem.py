"""Elastic BEM reference (contact/bem.py, KB 53)."""

import math
import unittest

import numpy as np

from openkapitza.contact.bem import (
    elastic_conductance, mikic_elastic, self_affine_map, solve_elastic_contact,
    surface_parameters,
)


class Westergaard(unittest.TestCase):
    def test_wavy_surface_contact_width(self):
        # h = D cos(2 pi x / L): p/p* = sin^2(pi a / L), p* = pi E* D / L (Johnson 1985).
        n, L, D, E = 256, 1.0, 1e-3, 1.0
        x = np.arange(n) * L / n
        h = np.tile(D * np.cos(2 * np.pi * x / L), (4, 1))
        p_star = math.pi * E * D / L
        for f in (0.1, 0.5):
            r = solve_elastic_contact(h, L / n, E, f * p_star)
            self.assertTrue(r.converged)
            exact = 2 / math.pi * math.asin(math.sqrt(f))
            self.assertAlmostEqual(r.area_fraction, exact, delta=2.0 / n)


class Stiffness(unittest.TestCase):
    def test_grid_converged_and_close_to_mikic(self):
        # Same surface on two grids: h_c agrees within 2 %; Mikic within 0.5-1.2x.
        z = self_affine_map(256, 1.0, 0.8, 1e-3, q_r_over_qL=4, q_s_over_qL=16, seed=3)
        vals = []
        for sub in (2, 1):
            zz = z[::sub, ::sub]
            n = zz.shape[0]
            sp = surface_parameters(zz, 1 / n)
            r = elastic_conductance(zz, 1 / n, 1.0, 1.0, [1e-2 * sp["rms_gradient"]],
                                    rel_step=0.1)[0]
            self.assertTrue(r.converged)
            vals.append((r, sp))
        (r1, sp1), (r2, _) = vals
        self.assertAlmostEqual(r1.h_c / r2.h_c, 1.0, delta=0.02)
        ratio = r2.h_c / mikic_elastic(sp1["sigma"], sp1["m"], r2.pressure, 1.0, 1.0)
        self.assertGreater(ratio, 0.5)
        self.assertLess(ratio, 1.2)

    def test_barber_scaling(self):
        # h_c scales as k_s / E* at fixed P / E*.
        z = self_affine_map(128, 1.0, 0.8, 1e-3, q_s_over_qL=16, seed=1)
        sp = surface_parameters(z, 1 / 128)
        P = 1e-2 * sp["rms_gradient"]
        a = elastic_conductance(z, 1 / 128, 1.0, 1.0, [P])[0]
        b = elastic_conductance(z, 1 / 128, 10.0, 3.0, [10 * P])[0]
        self.assertAlmostEqual(b.h_c / a.h_c, 3.0, delta=0.03)


class Params(unittest.TestCase):
    def test_slope_of_known_plane_wave(self):
        n, L, A = 128, 1.0, 1e-3
        x = np.arange(n) * L / n
        z = np.tile(A * np.sin(2 * np.pi * 4 * x / L), (n, 1))
        sp = surface_parameters(z, L / n)
        g = A * 2 * np.pi * 4 / L / math.sqrt(2)          # rms of the x-gradient
        self.assertAlmostEqual(sp["rms_gradient"] / g, 1.0, places=6)
        self.assertAlmostEqual(sp["sigma"] / (A / math.sqrt(2)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
