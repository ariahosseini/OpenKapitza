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


class FromMap(unittest.TestCase):
    def test_prepare_mirrors_and_levels(self):
        from openkapitza.contact.bem import prepare_map
        z = self_affine_map(64, 1e-5, 0.8, 1e-8, seed=1)
        z = z + np.linspace(0, 1e-7, 64)[None, :]          # a tilt
        z[3, 3] = np.nan
        Z, dx, meta = prepare_map(z, 1e-5 / 64)
        self.assertEqual(Z.shape, (128, 128))
        self.assertTrue(np.isfinite(Z).all())
        np.testing.assert_allclose(Z[:, :64], Z[:, 64:][:, ::-1])
        self.assertLess(abs(np.polyfit(np.arange(64), Z[:64, :64].mean(0), 1)[0]) * 64, 2e-9)

    def test_composite_of_two_maps(self):
        from openkapitza.contact.bem import composite_map
        a = np.ones((40, 40))
        b = np.zeros((80, 80))
        b[:, 40:] = 1.0                                   # finer pitch, covers 2x the area
        Z, dx = composite_map([(a, 1.0), (b, 0.5)])
        self.assertEqual(Z.shape, (40, 40))
        self.assertEqual(dx, 1.0)
        self.assertAlmostEqual(Z[:, :19].mean() - Z[:, 21:].mean(), 1.0, places=6)

    def test_joint_uses_the_map_and_is_fast(self):
        import time
        from openkapitza import build_joint, run_continuum
        z = self_affine_map(128, 20e-6, 0.8, 10e-9, seed=2)
        kw = dict(sigma_a_um=0.01, sigma_b_um=0.0, slope_a=0.01, slope_b=0.0,
                  pressure_MPa=20, temperature_K=300)
        plain = run_continuum(build_joint("Si", "Si", **kw), with_uncertainty=False)
        t = time.time()
        r = run_continuum(build_joint("Si", "Si", contact_map_a=(z, 20e-6 / 128), **kw))
        self.assertLess(time.time() - t, 20)
        f = next(x for x in r.flags.flags if "measured map" in x.message)
        sf = f.context["shape_factor"]
        ratio = (r.branches["elastic"].h_joint.si / plain.branches["elastic"].h_joint.si)
        self.assertLess(abs(math.log(ratio)), abs(math.log(sf)) + 1e-6)   # Kapitza dilutes it
        self.assertGreater(sf, 0.4)
        self.assertLess(sf, 1.6)

    def test_too_light_a_load_leaves_mikic_alone(self):
        from openkapitza import build_joint, run_continuum
        z = self_affine_map(64, 20e-6, 0.8, 10e-9, seed=2)
        kw = dict(sigma_a_um=0.01, sigma_b_um=0.0, slope_a=0.01, slope_b=0.0,
                  pressure_MPa=0.1, temperature_K=300)
        plain = run_continuum(build_joint("Si", "Si", **kw), with_uncertainty=False)
        r = run_continuum(build_joint("Si", "Si", contact_map_a=(z, 20e-6 / 64), **kw),
                          with_uncertainty=False)
        self.assertTrue(any("not used" in x.message for x in r.flags.flags))
        self.assertAlmostEqual(r.branches["elastic"].h_joint.si,
                               plain.branches["elastic"].h_joint.si, delta=1e-6 * 1e9)

    def test_plastic_joint_ignores_the_map(self):
        from openkapitza import build_joint, run_continuum
        z = self_affine_map(64, 20e-6, 0.8, 1e-6, seed=2)
        r = run_continuum(build_joint("Al6061", "Al6061", sigma_a_um=1, sigma_b_um=1,
                                      slope_a=0.1, slope_b=0.1, pressure_MPa=1,
                                      temperature_K=300, contact_map_a=(z, 20e-6 / 64)),
                          with_uncertainty=False)
        self.assertTrue(any("not used" in x.message for x in r.flags.flags))
