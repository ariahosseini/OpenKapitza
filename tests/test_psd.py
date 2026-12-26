"""Surface-spectrum route to the CMY slope (contact/psd.py, P0-12, KB 52)."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from openkapitza import build_joint
from openkapitza.agent.intake import Intake
from openkapitza.contact.psd import (
    MEAN_ABS_OVER_RMS, StylusBand, band_moments, iso_band_for_Ra, load_topography,
    psd_from_map, psd_from_profiles, psd_from_table, self_affine_psd, stylus_equivalent,
    stylus_equivalent_multi, despike, stitch_psds,
)
from openkapitza.schema import FlagSet, Provenance, Severity
from openkapitza.schema.flags import Code

STYLUS = StylusBand(0.8e-3, 2.5e-6, 2e-6)


def synth_profiles(psd, n_points, dx, n, seed=1):
    """Random-phase profiles whose expected PSD is `psd` (one-sided convention)."""
    rng = np.random.default_rng(seed)
    q = 2 * np.pi * np.fft.rfftfreq(n_points, d=dx)
    C = psd.evaluate(q)
    C[0] = 0.0
    A = 2 * np.sqrt(C * q[1])
    out = []
    for _ in range(n):
        ph = rng.uniform(0, 2 * np.pi, q.size)
        out.append(np.fft.irfft(A * np.exp(1j * ph) * n_points / 2, n=n_points))
    return out


# A machined-like surface: H = 0.8, roll-off at 50 um, features down to 0.1 um.
TRUE = self_affine_psd(H=0.8, h_rms=0.5e-6, q_r=2 * np.pi / 50e-6,
                       q_s=2 * np.pi / 0.1e-6, q_L=2 * np.pi / 20e-3)
TRUE_BAND = band_moments(TRUE, STYLUS)


class IsoBand(unittest.TestCase):
    def test_table(self):
        # ISO 4288 Table 1 / ISO 3274 Table 1
        for Ra, lc, ls in ((0.01, 0.08e-3, 2.5e-6), (0.05, 0.25e-3, 2.5e-6),
                           (0.5, 0.8e-3, 2.5e-6), (5.0, 2.5e-3, 8e-6), (20.0, 8e-3, 25e-6)):
            b = iso_band_for_Ra(Ra)
            self.assertAlmostEqual(b.lambda_c, lc)
            self.assertAlmostEqual(b.lambda_s, ls)

    def test_gaussian_filter_passes_half_amplitude_at_cutoffs(self):
        b = StylusBand(1e-3, 1e-6, 2e-6)
        # amplitude 50 % at lambda_c (high-pass) and at lambda_s (low-pass)
        self.assertAlmostEqual(b.power_weight(np.array([2 * np.pi / 1e-3]))[0], 0.25, places=3)
        self.assertAlmostEqual(b.power_weight(np.array([2 * np.pi / 1e-6]))[0], 0.25, places=3)
        self.assertGreater(b.power_weight(np.array([2 * np.pi / 3e-5]))[0], 0.99)


class Spectra(unittest.TestCase):
    def test_self_affine_normalisation_and_slope(self):
        m = band_moments(TRUE)
        self.assertAlmostEqual(m["h_rms"], 0.5e-6, delta=1e-9)
        # analytic slope^2 = 2 C(q_r) [q_r^3/3 - q_L^3/3 + q_r^3 (x^{2-2H}-1)/(2-2H)]
        H, qr, qs, qL = 0.8, TRUE.meta["q_r"], TRUE.meta["q_s"], TRUE.meta["q_L"]
        C0 = float(TRUE.evaluate(np.array([qr]))[0])
        s2 = 2 * C0 * ((qr ** 3 - qL ** 3) / 3 + qr ** 3 * ((qs / qr) ** (2 - 2 * H) - 1) / (2 - 2 * H))
        self.assertAlmostEqual(m["slope_rms"] / math.sqrt(s2), 1.0, delta=0.01)

    def test_profile_psd_obeys_parseval(self):
        rng = np.random.default_rng(3)
        z = rng.normal(0, 1e-6, 4096)
        p = psd_from_profiles(z, 0.5e-6)
        h2 = 2 * np.sum(p.C) * (p.q[1] - p.q[0])
        self.assertAlmostEqual(h2 / np.var(z), 1.0, delta=0.05)

    def test_table_conventions(self):
        a = psd_from_table(TRUE.q, TRUE.C)
        b = psd_from_table(TRUE.q, TRUE.C * 2 * np.pi, convention="jacobs2017")
        self.assertAlmostEqual(band_moments(a)["h_rms"], 0.5e-6, delta=1e-9)
        self.assertAlmostEqual(band_moments(b)["h_rms"], 0.5e-6, delta=1e-9)
        with self.assertRaises(ValueError):
            psd_from_table(TRUE.q, TRUE.C, convention="other")

    def test_hurst_recovered(self):
        p = psd_from_profiles(synth_profiles(TRUE, 8000, 0.5e-6, 8), 0.5e-6)
        self.assertAlmostEqual(p.hurst(2 * np.pi / 20e-6, 2 * np.pi / 2e-6), 0.8, delta=0.05)


class StylusEquivalent(unittest.TestCase):
    def test_stylus_trace_reproduces_band_truth(self):
        p = psd_from_profiles(synth_profiles(TRUE, 8000, 0.5e-6, 8), 0.5e-6)
        f = FlagSet()
        r = stylus_equivalent(p, f)
        self.assertAlmostEqual(r.band.lambda_c, 0.8e-3)   # Ra ~ 0.39 um -> 0.8 mm band
        self.assertAlmostEqual(r.band.lambda_s, 2.5e-6)
        m_true = TRUE_BAND["slope_rms"] * MEAN_ABS_OVER_RMS
        self.assertAlmostEqual(r.m.si / m_true, 1.0, delta=0.05)
        self.assertAlmostEqual(r.sigma.si / TRUE_BAND["h_rms"], 1.0, delta=0.08)
        self.assertEqual(r.m.provenance, Provenance.COMPUTED)
        self.assertEqual(f.flags[0].code, Code.SLOPE_FROM_PSD)
        self.assertEqual(f.flags[0].severity, Severity.INFO)

    def test_afm_scan_slope_corrected_and_sigma_flagged(self):
        # 40 um scan at 20 nm pixels: sees the fine slope, misses the waviness.
        p = psd_from_profiles(synth_profiles(TRUE, 2000, 20e-9, 16), 20e-9)
        f = FlagSet()
        r = stylus_equivalent(p, f, band=STYLUS, instrument="afm")
        m_true = TRUE_BAND["slope_rms"] * MEAN_ABS_OVER_RMS
        self.assertGreater(r.slope_ratio, 2.0)          # raw AFM slope reads > 2x high
        self.assertAlmostEqual(r.m.si / m_true, 1.0, delta=0.15)
        self.assertLess(r.sigma.si, TRUE_BAND["h_rms"])  # a lower bound
        self.assertGreaterEqual(f.worst, Severity.WARNING)
        self.assertTrue(any("lower bound" in x.message for x in f.flags))

    def test_coarse_profile_extrapolates_slope_with_fitted_H(self):
        # 4 um pitch cannot resolve the 2.5 um cutoff: the top end is a fitted power law.
        p = psd_from_profiles(synth_profiles(TRUE, 4000, 4e-6, 8), 4e-6)
        f = FlagSet()
        r = stylus_equivalent(p, f, band=STYLUS)
        self.assertGreater(r.slope_extrapolated, 0.2)
        self.assertAlmostEqual(r.hurst, 0.8, delta=0.1)
        m_true = TRUE_BAND["slope_rms"] * MEAN_ABS_OVER_RMS
        self.assertAlmostEqual(r.m.si / m_true, 1.0, delta=0.2)
        self.assertGreaterEqual(f.worst, Severity.CAUTION)


class Bounds(unittest.TestCase):
    def test_upper_bound_brackets_and_short_scan_is_critical(self):
        p = psd_from_profiles(synth_profiles(TRUE, 2000, 20e-9, 16), 20e-9)    # 40 um scan
        r = stylus_equivalent(p, FlagSet(), band=STYLUS)
        m_true = TRUE_BAND["slope_rms"] * MEAN_ABS_OVER_RMS
        self.assertGreaterEqual(r.m_upper, r.m.si)
        self.assertLessEqual(r.m.si, m_true * 1.15)
        short = psd_from_profiles(synth_profiles(TRUE, 1000, 1e-9, 16), 1e-9)  # 1 um scan
        f = FlagSet()
        stylus_equivalent(short, f, band=STYLUS)
        self.assertEqual(f.worst, Severity.CRITICAL)
        self.assertTrue(any("not usable" in x.message for x in f.flags))


class Multi(unittest.TestCase):
    def maps(self):
        return [psd_from_profiles(synth_profiles(TRUE, 2000, 20e-9, 16, seed=k), 20e-9)
                for k in (1, 2, 3)]

    def test_single_map_is_flagged(self):
        f = FlagSet()
        r = stylus_equivalent_multi(self.maps()[:1], f, band=STYLUS)
        self.assertEqual(r.n_maps, 1)
        self.assertTrue(any(x.context.get("n_maps") == 1 and x.severity == Severity.CAUTION
                            for x in f.flags))

    def test_consistent_maps_give_median_and_small_spread(self):
        f = FlagSet()
        r = stylus_equivalent_multi(self.maps(), f, band=STYLUS)
        m_true = TRUE_BAND["slope_rms"] * MEAN_ABS_OVER_RMS
        self.assertEqual(r.n_maps, 3)
        self.assertLess(r.m_spread, 1.3)
        self.assertAlmostEqual(r.m.si / m_true, 1.0, delta=0.15)
        self.assertEqual(r.m.si, sorted(r.m_each)[1])
        spread = [x for x in f.flags if x.context.get("n_maps") == 3]
        self.assertEqual(spread[0].severity, Severity.INFO)

    def test_disagreeing_maps_warn_and_widen_uncertainty(self):
        ms = self.maps()
        flat = psd_from_table(ms[0].q, ms[0].C * 0.05)       # an over-flattened map
        f = FlagSet()
        r = stylus_equivalent_multi([ms[0], ms[1], flat], f, band=STYLUS)
        self.assertGreater(r.m_spread, 2.0)
        self.assertTrue(any(x.context.get("n_maps") == 3 and x.severity == Severity.WARNING
                            for x in f.flags))
        self.assertGreater(r.m.uncertainty, 0.3 * r.m.si)

    def test_too_short_maps_are_dropped(self):
        short = psd_from_profiles(synth_profiles(TRUE, 1000, 1e-9, 16), 1e-9)
        f = FlagSet()
        r = stylus_equivalent_multi(self.maps()[:2] + [short], f, band=STYLUS)
        self.assertEqual(r.n_maps, 2)
        self.assertTrue(any("left out" in x.message for x in f.flags))

    def test_builder_takes_a_list(self):
        f = FlagSet()
        j = build_joint("SS304", "SS304", sigma_a_um=0.5, sigma_b_um=0.5, pressure_MPa=1,
                        temperature_K=300, topography_a=self.maps(), slope_b=0.1, flags=f)
        self.assertEqual(j.surface_a.m.provenance, Provenance.COMPUTED)


def synth_map(n, dx, seed=0):
    """Isotropic map with the TRUE spectrum (random phase)."""
    rng = np.random.default_rng(seed)
    k = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    q = np.hypot(k[None, :], k[:, None])
    C1 = TRUE.evaluate(np.where(q > 0, q, 1.0))
    # 2-D isotropic PSD from the 1-D one for a self-affine tail: C2 ~ C1 / q (shape only)
    A = np.sqrt(np.where(q > 0, C1 / np.where(q > 0, q, 1.0), 0.0))
    z = np.real(np.fft.ifft2(A * np.exp(2j * np.pi * rng.random((n, n)))))
    return z / z.std() * 0.2e-6


class Despike(unittest.TestCase):
    def test_spikes_removed_and_dropouts_filled(self):
        z = synth_map(128, 0.2e-6)
        dirty = z.copy()
        rng = np.random.default_rng(5)
        idx = rng.choice(z.size, 40, replace=False)
        dirty.flat[idx] += 50 * z.std() * np.sign(rng.standard_normal(40))
        dirty.flat[rng.choice(z.size, 30, replace=False)] = np.nan
        clean, frac = despike(dirty)
        self.assertTrue(np.isfinite(clean).all())
        self.assertAlmostEqual(frac, 70 / z.size, delta=20 / z.size)
        self.assertLess(np.abs(clean - z).max(), 5 * z.std())

    def test_a_clean_rough_surface_is_left_alone(self):
        z = synth_map(128, 0.2e-6, seed=2)
        _, frac = despike(z)
        self.assertLess(frac, 1e-3)

    def test_spiky_map_reports_both_slopes(self):
        z = synth_map(256, 0.2e-6, seed=3)
        rng = np.random.default_rng(1)
        z.flat[rng.choice(z.size, 60, replace=False)] += 80 * z.std()
        d = Path(tempfile.mkdtemp())
        np.save(d / "m.npy", z)
        p = load_topography(d / "m.npy", dx_um=0.2, height_unit="m")
        self.assertIn("clean_psd", p.meta)
        f = FlagSet()
        r = stylus_equivalent(p, f, band=STYLUS)
        hit = [x for x in f.flags if "m_despiked" in x.context]
        self.assertEqual(len(hit), 1)
        self.assertLess(hit[0].context["m_despiked"], r.m.si)
        self.assertGreater(r.m.uncertainty, abs(r.m.si - hit[0].context["m_despiked"]) * 0.99)
        q = load_topography(d / "m.npy", dx_um=0.2, height_unit="m", clean=True)
        self.assertAlmostEqual(stylus_equivalent(q, None, band=STYLUS).m.si,
                               hit[0].context["m_despiked"], delta=1e-12)


class Stitch(unittest.TestCase):
    def setUp(self):
        # "optical": 4 mm at 2 um pitch; "AFM": 40 um at 20 nm. Same surface.
        self.opt = psd_from_profiles(synth_profiles(TRUE, 2000, 2e-6, 8), 2e-6)
        self.afm = psd_from_profiles(synth_profiles(TRUE, 2000, 20e-9, 16, seed=4), 20e-9)

    def test_stitched_covers_band_without_extrapolation(self):
        f = FlagSet()
        st = stitch_psds([self.opt, self.afm], f)
        r = stylus_equivalent(st, None, band=STYLUS)
        a = stylus_equivalent(self.afm, None, band=STYLUS)
        self.assertLess(r.height_extrapolated, 0.05)
        self.assertGreater(a.height_extrapolated, 0.3)
        m_true = TRUE_BAND["slope_rms"] * MEAN_ABS_OVER_RMS
        self.assertAlmostEqual(r.m.si / m_true, 1.0, delta=0.15)
        self.assertAlmostEqual(r.sigma.si / TRUE_BAND["h_rms"], 1.0, delta=0.15)
        self.assertEqual(f.worst, Severity.INFO)

    def test_mis_scaled_instrument_is_flagged(self):
        bad = psd_from_table(self.afm.q, self.afm.C * 10)
        bad.meta["dx"] = 20e-9
        f = FlagSet()
        st = stitch_psds([self.opt, bad], f)
        self.assertGreater(st.meta["mismatch"], 3.0)
        self.assertEqual(f.worst, Severity.WARNING)

    def test_builder_stitch_mode(self):
        f = FlagSet()
        j = build_joint("SS304", "SS304", sigma_b_um=0.5, slope_b=0.1, pressure_MPa=1,
                        temperature_K=300, topography_a=[self.opt, self.afm],
                        topography_combine="stitch", flags=f)
        self.assertEqual(j.surface_a.m.provenance, Provenance.COMPUTED)
        self.assertTrue(any("stitched" in x.message for x in f.flags))


class Files(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.z = synth_profiles(TRUE, 4000, 0.5e-6, 1)[0]

    def test_two_column_profile_in_um(self):
        x = np.arange(self.z.size) * 0.5
        f = self.d / "trace.csv"
        f.write_text("x_um,z_um\n" + "\n".join(f"{a:.4f},{b * 1e6:.6f}" for a, b in zip(x, self.z)))
        p = load_topography(f)
        self.assertAlmostEqual(p.meta["dx"], 0.5e-6, delta=1e-12)
        ref = psd_from_profiles(self.z, 0.5e-6)
        self.assertAlmostEqual(band_moments(p)["h_rms"] / band_moments(ref)["h_rms"], 1, delta=1e-3)

    def test_single_column_and_map_need_dx(self):
        f = self.d / "z.txt"
        f.write_text("\n".join(f"{v * 1e9:.3f}" for v in self.z))
        with self.assertRaises(ValueError):
            load_topography(f, height_unit="nm")
        p = load_topography(f, dx_um=0.5, height_unit="nm")
        self.assertEqual(p.meta["n_points"], self.z.size)
        Z = np.array(synth_profiles(TRUE, 256, 0.2e-6, 256))
        g = self.d / "map.txt"
        np.savetxt(g, Z * 1e9, header="Gwyddion export")
        with self.assertRaises(ValueError):
            load_topography(g, height_unit="nm")
        pm = load_topography(g, dx_um=0.2, height_unit="nm")
        self.assertEqual(pm.meta["n_profiles"], 512)    # rows and columns
        np.save(self.d / "map.npy", Z)
        pn = load_topography(self.d / "map.npy", dx_um=0.2, height_unit="m")
        self.assertAlmostEqual(band_moments(pn)["h_rms"] / band_moments(pm)["h_rms"], 1, delta=1e-3)

    def test_uneven_positions_rejected(self):
        f = self.d / "bad.csv"
        f.write_text("0,1\n1,2\n3,1\n4,2\n" * 10)
        with self.assertRaises(ValueError):
            load_topography(f)


class Builder(unittest.TestCase):
    def setUp(self):
        self.p = psd_from_profiles(synth_profiles(TRUE, 8000, 0.5e-6, 8), 0.5e-6)

    def test_slope_from_spectrum_feeds_cmy(self):
        f = FlagSet()
        j = build_joint("SS304", "SS304", sigma_a_um=0.5, sigma_b_um=0.5, pressure_MPa=1,
                        temperature_K=300, topography_a=self.p, slope_b=0.1, flags=f)
        self.assertIsNotNone(j.surface_a.m)
        self.assertEqual(j.surface_a.m.provenance, Provenance.COMPUTED)
        self.assertEqual(j.surface_a.sigma.provenance, Provenance.USER_MEASURED)  # user wins
        self.assertEqual(j.surface_b.m.si, 0.1)
        self.assertIn(Code.SLOPE_FROM_PSD, [x.code for x in f.flags])
        f2 = FlagSet()
        j.surface_a.check_slope_instrument(f2, "A")
        self.assertEqual(len(f2.flags), 0)          # stylus-equivalent: no instrument warning

    def test_sigma_from_spectrum_when_not_given(self):
        j = build_joint("SS304", "SS304", sigma_b_um=0.5, slope_b=0.1, pressure_MPa=1,
                        temperature_K=300, topography_a=self.p)
        self.assertEqual(j.surface_a.sigma.provenance, Provenance.COMPUTED)
        self.assertAlmostEqual(j.surface_a.sigma.si / TRUE_BAND["h_rms"], 1, delta=0.08)

    def test_needs_sigma_or_topography(self):
        with self.assertRaises(ValueError):
            build_joint("SS304", "SS304", sigma_b_um=0.5, pressure_MPa=1, temperature_K=300)


class Agent(unittest.TestCase):
    def _intake(self, slope_a):
        it = Intake()
        for k, v in (("material_a", "SS304"), ("material_b", "SS304"), ("temperature_K", "300"),
                     ("joint_type", "bare"), ("pressure_MPa", "1"), ("sigma_a_um", "0.5"),
                     ("sigma_b_um", "0.5"), ("phase_a", "crystalline"),
                     ("phase_b", "crystalline"), ("medium", "vacuum"), ("clamping", "uniform")):
            it.set(k, v)
        if slope_a:
            it.set("slope_a", slope_a)
        return it

    def test_file_question_only_without_slope(self):
        names = [f.name for f in self._intake("0.1").applicable()]
        self.assertNotIn("topography_a", names)
        self.assertIn("topography_b", names)
        self.assertIn("topography_a", [f.name for f in self._intake(None).applicable()])

    def test_file_and_instrument_reach_the_builder(self):
        d = Path(tempfile.mkdtemp())
        np.save(d / "a.npy", np.array(synth_profiles(TRUE, 1024, 0.5e-6, 4)))
        it = self._intake(None)
        it.set("topography_a", str(d / "a.npy"))
        it.set("topography_dx_um", "0.5")
        it.set("topography_height_unit", "m")
        it.set("slope_b", "0.1")
        it.set("slope_instrument", "afm")
        kw = it.build_kwargs()
        self.assertEqual(kw["topography_a"], [str(d / "a.npy")])
        self.assertEqual(kw["slope_instrument"], "afm")
        j = build_joint(**kw)
        self.assertEqual(j.surface_a.m.provenance, Provenance.COMPUTED)

    def test_contact_map_question_and_kwargs(self):
        it = self._intake(None)
        self.assertNotIn("contact_map", [f.name for f in it.applicable()])
        it.set("topography_a", "/tmp/a.npy")
        self.assertIn("contact_map", [f.name for f in it.applicable()])
        it.set("topography_dx_um", "0.5")
        it.set("contact_map", "/tmp/a.npy@0.5")
        self.assertEqual(it.build_kwargs()["contact_map_a"], ("/tmp/a.npy", 0.5))

    def test_per_file_pixel_size_and_stitch_choice(self):
        d = Path(tempfile.mkdtemp())
        np.save(d / "a.npy", np.array(synth_profiles(TRUE, 1024, 0.5e-6, 4)))
        np.save(d / "b.npy", np.array(synth_profiles(TRUE, 1024, 20e-9, 4, seed=2)))
        it = self._intake(None)
        it.set("topography_a", f"{d / 'a.npy'}@0.5, {d / 'b.npy'}@0.02")
        it.set("topography_height_unit", "m")
        self.assertIn("topography_combine", [f.name for f in it.applicable()])
        it.set("topography_combine", "stitch")
        it.set("slope_b", "0.1")
        kw = it.build_kwargs()
        self.assertEqual(kw["topography_a"], [(str(d / "a.npy"), 0.5), (str(d / "b.npy"), 0.02)])
        self.assertEqual(kw["topography_combine"], "stitch")
        j = build_joint(**kw)
        self.assertEqual(j.surface_a.m.provenance, Provenance.COMPUTED)


if __name__ == "__main__":
    unittest.main()
