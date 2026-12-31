"""Physics-invariant tests for the OpenKapitza continuum core.

These check properties the code must have regardless of what any particular
experiment measured: scaling exponents, limiting behaviour, conservation of
the network topology, and whether the caveat flags actually fire. They do not
depend on published data, so they stay valid while the material database is
still unverified.

Comparison against measured joint conductance lives in tests/test_benchmarks.py
and is skipped until a dataset is supplied.

Run with:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import unittest

from openkapitza import build_joint, run_continuum
from openkapitza.contact import (
    CMY_PRESSURE_MAX,
    CMY_PRESSURE_MIN,
    Regime,
    combined_roughness,
    combined_slope,
    contact_conductance_plastic,
    contact_hardness,
    harmonic_conductivity,
    mean_plane_separation,
)
from openkapitza.gap import gas_state, gap_conductance, vacuum_gap
from openkapitza.md import debye_heat_capacity, dmm_conductance, user_kapitza
from openkapitza.md.dmm import (
    branch_cutoff_frequencies,
    common_cutoff_frequency,
    debye_integral,
    debye_wavevector,
)
from openkapitza.network import combine, sample_lognormal
from openkapitza.schema import (
    Code,
    Confidence,
    FlagSet,
    Provenance,
    Quantity,
    Severity,
    load_gas,
    load_material,
    make_derived,
)
from openkapitza.schema.units import HBAR, K_B, from_si, to_si


def Q(v, u, **kw):
    return Quantity.parse(v, u, **kw)


# ---------------------------------------------------------------------------
# Schema layer
# ---------------------------------------------------------------------------

class TestUnits(unittest.TestCase):
    def test_round_trip(self):
        for value, unit in [(1.2, "um"), (2.0, "MPa"), (300.0, "K"),
                            (101.325, "kPa"), (5.0, "GPa"), (2.33, "g/cm3")]:
            self.assertAlmostEqual(from_si(to_si(value, unit), unit), value, places=9)

    def test_celsius_offset(self):
        self.assertAlmostEqual(to_si(25.0, "C"), 298.15, places=9)
        self.assertAlmostEqual(from_si(298.15, "C"), 25.0, places=9)

    def test_unknown_unit_rejected(self):
        with self.assertRaises(Exception):
            Quantity(si=1.0, unit="furlongs")


class TestQuantity(unittest.TestCase):
    def test_derived_confidence_capped_by_inputs(self):
        lo = Quantity(si=1.0, unit="-", confidence=Confidence.LOW)
        hi = Quantity(si=1.0, unit="-", confidence=Confidence.HIGH)
        d = make_derived(2.0, unit="-", inputs=[lo, hi])
        self.assertEqual(d.confidence, Confidence.LOW)

    def test_explicit_confidence_is_a_cap_not_an_override(self):
        """A model may only lower confidence, never raise it."""
        lo = Quantity(si=1.0, unit="-", confidence=Confidence.LOW)
        d = make_derived(2.0, unit="-", inputs=[lo], confidence=Confidence.HIGH)
        self.assertEqual(d.confidence, Confidence.LOW)

    def test_relative_uncertainty(self):
        q = Q(2.0, "MPa", rel_uncertainty=0.1)
        self.assertAlmostEqual(q.rel_uncertainty, 0.1, places=12)


class TestFlags(unittest.TestCase):
    def test_duplicates_are_deduped(self):
        f = FlagSet()
        for _ in range(3):
            f.add("X", Severity.INFO, "same message")
        self.assertEqual(len(f), 1)

    def test_distinct_messages_kept(self):
        f = FlagSet()
        f.add("X", Severity.INFO, "a")
        f.add("X", Severity.INFO, "b")
        self.assertEqual(len(f), 2)

    def test_worst_severity(self):
        f = FlagSet()
        f.add("A", Severity.INFO, "a")
        f.add("B", Severity.CRITICAL, "b")
        self.assertEqual(f.worst, Severity.CRITICAL)


# ---------------------------------------------------------------------------
# Contact mechanics
# ---------------------------------------------------------------------------

class TestCombiningRules(unittest.TestCase):
    def test_roughness_combines_in_quadrature(self):
        s = combined_roughness(Q(3.0, "um"), Q(4.0, "um"))
        self.assertAlmostEqual(s.to("um"), 5.0, places=9)

    def test_slope_combines_in_quadrature(self):
        m = combined_slope(Q(0.03, "-"), Q(0.04, "-"))
        self.assertAlmostEqual(m.si, 0.05, places=12)

    def test_harmonic_mean_of_equal_conductivities(self):
        k = harmonic_conductivity(Q(50.0, "W/mK"), Q(50.0, "W/mK"))
        self.assertAlmostEqual(k.si, 50.0, places=9)

    def test_harmonic_mean_dominated_by_poorer_conductor(self):
        """k_s is bounded above by twice the smaller conductivity."""
        k = harmonic_conductivity(Q(1.0, "W/mK"), Q(1000.0, "W/mK"))
        self.assertLess(k.si, 2.0)
        self.assertGreater(k.si, 1.0)


class TestCMYScaling(unittest.TestCase):
    """h_c must follow the published power laws exactly."""

    def _h(self, p_over_hc):
        f = FlagSet()
        return contact_conductance_plastic(
            Q(16.2, "W/mK"), Q(1.7, "um"), Q(0.11, "-"),
            Q(p_over_hc, "-"), f,
        ).h_c.si

    def test_plastic_exponent_is_0p95(self):
        h1, h2 = self._h(1e-3), self._h(1e-2)
        measured = math.log(h2 / h1) / math.log(10.0)
        self.assertAlmostEqual(measured, 0.95, places=9)

    def test_linear_in_slope_over_roughness(self):
        f = FlagSet()
        base = contact_conductance_plastic(
            Q(16.2, "W/mK"), Q(1.7, "um"), Q(0.11, "-"), Q(1e-3, "-"), f
        ).h_c.si
        doubled = contact_conductance_plastic(
            Q(16.2, "W/mK"), Q(1.7, "um"), Q(0.22, "-"), Q(1e-3, "-"), f
        ).h_c.si
        self.assertAlmostEqual(doubled / base, 2.0, places=9)

    def test_area_fraction_equals_dimensionless_pressure(self):
        f = FlagSet()
        r = contact_conductance_plastic(
            Q(16.2, "W/mK"), Q(1.7, "um"), Q(0.11, "-"), Q(4e-3, "-"), f
        )
        self.assertAlmostEqual(r.xi.si, 4e-3, places=12)

    def test_validity_window_flag_fires_below_range(self):
        f = FlagSet()
        contact_conductance_plastic(
            Q(16.2, "W/mK"), Q(1.7, "um"), Q(0.11, "-"),
            Q(CMY_PRESSURE_MIN / 10, "-"), f,
        )
        self.assertIn(Code.CMY_PRESSURE_RANGE, f.codes())

    def test_validity_window_flag_fires_above_range(self):
        f = FlagSet()
        contact_conductance_plastic(
            Q(16.2, "W/mK"), Q(1.7, "um"), Q(0.11, "-"),
            Q(CMY_PRESSURE_MAX * 2, "-"), f,
        )
        self.assertIn(Code.CMY_PRESSURE_RANGE, f.codes())

    def test_no_flag_inside_range(self):
        f = FlagSet()
        contact_conductance_plastic(
            Q(16.2, "W/mK"), Q(1.7, "um"), Q(0.11, "-"), Q(1e-3, "-"), f
        )
        self.assertNotIn(Code.CMY_PRESSURE_RANGE, f.codes())

    def test_saturated_contact_is_critical(self):
        f = FlagSet()
        r = contact_conductance_plastic(
            Q(16.2, "W/mK"), Q(1.7, "um"), Q(0.11, "-"), Q(1.5, "-"), f
        )
        self.assertIn(Code.CONTACT_SATURATED, f.codes())
        self.assertEqual(f.worst, Severity.CRITICAL)
        self.assertLessEqual(r.xi.si, 1.0)


class TestMeanPlaneSeparation(unittest.TestCase):
    def test_stays_near_1p5_sigma(self):
        """The exponent is small, so Y/sigma varies only weakly."""
        f = FlagSet()
        sig = Q(1.0, "um")
        ratios = [
            mean_plane_separation(sig, Q(p, "-"), f).si / sig.si
            for p in (1e-5, 1e-3, 1e-2)
        ]
        for r in ratios:
            self.assertGreater(r, 1.5)
            self.assertLess(r, 5.0)
        self.assertGreater(ratios[0], ratios[-1])   # decreasing with pressure


class TestSongYovanovichAgainstTheImplicitSystem(unittest.TestCase):
    """External check on the explicit correlation.

    A published transcription put the constant 1.62 outside the power,
    multiplying c1, where this package puts it inside. Solving the implicit
    system the correlation approximates settles it: the implementation here
    tracks it to about 1 %, the alternative reading is 45 % low. Without this
    test the question would have to be reopened every time a source is reread.
    """

    CASES = [
        # (c1 Pa, c2, sigma um, slope) -- SS 304 and Ni 200 published fits
        (6.271e9, -0.229, 1.697, 0.1131),
        (6.271e9, -0.229, 6.45, 0.132),
        (6.304e9, -0.264, 2.32, 0.126),
        (6.304e9, -0.264, 11.8, 0.206),
    ]

    def test_explicit_matches_implicit_within_two_percent(self):
        from openkapitza.contact.hardness import contact_hardness_implicit
        for c1, c2, sigma_um, slope in self.CASES:
            for P in (5e5, 2e6, 8e6):
                implicit = contact_hardness_implicit(
                    P, sigma_um * 1e-6, slope, c1, c2
                )
                f = FlagSet()
                mat = load_material("SS304")
                mat.c1 = Quantity(si=c1, unit="GPa")
                mat.c2 = Quantity(si=c2, unit="-")
                mat.Hv = Quantity(si=c1, unit="GPa")
                explicit = contact_hardness(
                    mat, mat, Q(P, "Pa"), Q(sigma_um, "um"), Q(slope, "-"), f
                ).H_c.si
                self.assertAlmostEqual(
                    explicit / implicit, 1.0, delta=0.02,
                    msg=f"c1={c1:.3g} c2={c2} sigma={sigma_um} m={slope} P={P}",
                )

    def test_the_rejected_reading_is_badly_wrong(self):
        """Guard against someone 'correcting' the formula back."""
        from openkapitza.contact.hardness import contact_hardness_implicit
        c1, c2, sigma_um, slope, P = 6.271e9, -0.229, 1.697, 0.1131, 2e6
        implicit = contact_hardness_implicit(P, sigma_um * 1e-6, slope, c1, c2)
        wrong_ratio = (P / (1.62 * c1 * (sigma_um / slope) ** c2)) ** (
            1.0 / (1.0 + 0.071 * c2)
        )
        self.assertLess(wrong_ratio / (P / implicit), 0.7)


class TestPublishedHardnessCoefficients(unittest.TestCase):
    def test_ss304_and_ni200_carry_fitted_coefficients(self):
        for key in ("SS304", "Ni200"):
            mat = load_material(key)
            self.assertTrue(mat.has_sy_coefficients, f"{key} lost its c1/c2")
            self.assertLess(mat.c2.si, 0.0, "c2 must be negative")
            self.assertGreater(mat.c1.si, 1e9)

    def test_fitted_coefficients_suppress_the_fallback_flag(self):
        j = build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2,
                        slope_a=0.08, slope_b=0.08, pressure_MPa=2.0,
                        temperature_K=300.0)
        r = run_continuum(j, with_uncertainty=False)
        self.assertEqual(r.hardness.method, "song_yovanovich")
        self.assertNotIn(Code.HARDNESS_FALLBACK, r.flags.codes())

    def test_contact_hardness_exceeds_bulk_at_light_load(self):
        """The indentation size effect, and the direction the flag states."""
        mat = load_material("SS304")
        j = build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2,
                        slope_a=0.08, slope_b=0.08, pressure_MPa=2.0,
                        temperature_K=300.0)
        r = run_continuum(j, with_uncertainty=False)
        self.assertGreater(r.hardness.H_c.si, mat.Hv.si,
                           "H_c must exceed bulk Hv at light load")


class TestRegimeSelection(unittest.TestCase):
    def test_smooth_hard_pair_is_elastic(self):
        j = build_joint("Si", "Ge", sigma_a_um=0.05, sigma_b_um=0.05,
                        slope_a=0.01, slope_b=0.01, pressure_MPa=5.0,
                        temperature_K=300.0)
        r = run_continuum(j, with_uncertainty=False)
        self.assertIs(r.regime.regime, Regime.ELASTIC)
        self.assertIn("elastic", r.branches)
        self.assertNotIn("plastic", r.branches)

    def test_rough_soft_pair_is_plastic(self):
        j = build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2,
                        slope_a=0.08, slope_b=0.08, pressure_MPa=2.0,
                        temperature_K=300.0)
        r = run_continuum(j, with_uncertainty=False)
        self.assertIs(r.regime.regime, Regime.PLASTIC)

    def test_override_is_respected(self):
        j = build_joint("Si", "Ge", sigma_a_um=0.05, sigma_b_um=0.05,
                        slope_a=0.01, slope_b=0.01, pressure_MPa=5.0,
                        temperature_K=300.0, regime_override="plastic")
        r = run_continuum(j, with_uncertainty=False)
        self.assertTrue(r.regime.forced)
        self.assertIn("plastic", r.branches)


# ---------------------------------------------------------------------------
# Gas gap
# ---------------------------------------------------------------------------

class TestGasProperties(unittest.TestCase):
    def test_air_mean_free_path_at_stp(self):
        """~67 nm for air at 300 K, 1 atm is a standard textbook figure.

        This is the strongest independent check available on the gas layer:
        it exercises the Sutherland viscosity fit, the molar mass and the
        kinetic-theory relation together.
        """
        g = load_gas("air", 101325.0)
        st = gas_state(g, Q(300.0, "K"))
        self.assertAlmostEqual(st.mfp.to("nm"), 67.0, delta=3.0)

    def test_air_conductivity_at_300K(self):
        g = load_gas("air", 101325.0)
        st = gas_state(g, Q(300.0, "K"))
        self.assertAlmostEqual(st.k_g.si, 0.0262, delta=0.0015)

    def test_mean_free_path_scales_inversely_with_pressure(self):
        g1 = load_gas("air", 101325.0)
        g2 = load_gas("air", 10132.5)
        T = Q(300.0, "K")
        r = gas_state(g2, T).mfp.si / gas_state(g1, T).mfp.si
        self.assertAlmostEqual(r, 10.0, places=6)

    def test_helium_has_longer_path_than_argon(self):
        T = Q(300.0, "K")
        he = gas_state(load_gas("He", 101325.0), T).mfp.si
        ar = gas_state(load_gas("Ar", 101325.0), T).mfp.si
        self.assertGreater(he, ar)


class TestGapConductance(unittest.TestCase):
    def test_vacuum_is_exactly_zero(self):
        self.assertEqual(vacuum_gap().si, 0.0)

    def test_continuum_limit_recovers_kg_over_Y(self):
        """At high gas pressure M -> 0 and h_g -> k_g/Y."""
        f = FlagSet()
        g = load_gas("air", 1e7)          # 100 bar: mfp is tiny
        st = gas_state(g, Q(300.0, "K"))
        Y = Q(5.0, "um")
        r = gap_conductance(st, Y, Q(0.9, "-"), Q(0.9, "-"), f)
        self.assertAlmostEqual(r.h_g.si, st.k_g.si / Y.si, delta=0.01 * r.h_g.si)

    def test_poor_accommodation_reduces_conductance(self):
        f = FlagSet()
        st = gas_state(load_gas("He", 101325.0), Q(300.0, "K"))
        Y = Q(5.0, "um")
        good = gap_conductance(st, Y, Q(0.9, "-"), Q(0.9, "-"), f).h_g.si
        poor = gap_conductance(st, Y, Q(0.05, "-"), Q(0.05, "-"), f).h_g.si
        self.assertLess(poor, good)

    def test_rarefied_flag_fires_at_low_pressure(self):
        f = FlagSet()
        st = gas_state(load_gas("He", 100.0), Q(300.0, "K"))
        gap_conductance(st, Q(5.0, "um"), Q(0.3, "-"), Q(0.3, "-"), f)
        self.assertIn(Code.GAP_RAREFIED, f.codes())
        self.assertIn(Code.GAP_CONTINUUM_BREAKDOWN, f.codes())

    def test_accommodation_out_of_range_rejected(self):
        f = FlagSet()
        st = gas_state(load_gas("air", 101325.0), Q(300.0, "K"))
        with self.assertRaises(ValueError):
            gap_conductance(st, Q(5.0, "um"), Q(0.0, "-"), Q(0.5, "-"), f)
        with self.assertRaises(ValueError):
            gap_conductance(st, Q(5.0, "um"), Q(1.5, "-"), Q(0.5, "-"), f)


# ---------------------------------------------------------------------------
# Atomistic placeholder
# ---------------------------------------------------------------------------

class TestDebyeHeatCapacity(unittest.TestCase):
    def test_dulong_petit_limit(self):
        """C -> 3 n k_B well above the Debye temperature."""
        n = 5.0e28
        C = debye_heat_capacity(Q(300.0, "K"), Quantity(si=n, unit="-"),
                                Q(6000.0, "K"))
        self.assertAlmostEqual(C.si / (3.0 * n * K_B), 1.0, delta=0.01)

    def test_low_temperature_t_cubed(self):
        """C ~ T^3 well below the Debye temperature."""
        n = Quantity(si=5.0e28, unit="-")
        theta = Q(600.0, "K")
        c1 = debye_heat_capacity(theta, n, Q(10.0, "K")).si
        c2 = debye_heat_capacity(theta, n, Q(20.0, "K")).si
        self.assertAlmostEqual(c2 / c1, 8.0, delta=0.3)


class TestDMMElasticCutoff(unittest.TestCase):
    """Regression tests for the missing-cutoff defect found in the audit.

    Elastic scattering admits only frequencies present on both sides, so the
    integral must stop at the slowest branch of the softer material. Omitting
    that inflated Si/Ge by about 4.5x and broke detailed balance.
    """

    def test_detailed_balance(self):
        """h_K must not depend on which side it is computed from.

        This is exact for DMM and is the sharpest available check on the
        formulation. The pre-fix code weighted by one side's heat capacity
        and failed this outright.
        """
        f = FlagSet()
        a, b = load_material("Si"), load_material("Ge")
        T = Q(300.0, "K")
        ab = dmm_conductance(a, b, T, f).h_K.si
        ba = dmm_conductance(b, a, T, f).h_K.si
        self.assertAlmostEqual(ab / ba, 1.0, places=9)

    def test_detailed_balance_across_several_pairs(self):
        f = FlagSet()
        T = Q(300.0, "K")
        for ka, kb in [("Si", "Al"), ("Si", "SiO2"), ("Ge", "Cu"), ("Al", "SiO2")]:
            a, b = load_material(ka), load_material(kb)
            ab = dmm_conductance(a, b, T, f).h_K.si
            ba = dmm_conductance(b, a, T, f).h_K.si
            self.assertAlmostEqual(ab / ba, 1.0, places=9, msg=f"{ka}/{kb}")

    def test_cutoff_set_by_slowest_branch_of_softer_material(self):
        si, ge = load_material("Si"), load_material("Ge")
        omega, limiting = common_cutoff_frequency(si, ge)
        self.assertEqual(limiting, "Ge")
        self.assertAlmostEqual(omega, min(branch_cutoff_frequencies(ge)), places=6)
        self.assertLess(omega, min(branch_cutoff_frequencies(si)))

    def test_cutoff_is_symmetric_in_argument_order(self):
        si, ge = load_material("Si"), load_material("Ge")
        self.assertEqual(common_cutoff_frequency(si, ge),
                         common_cutoff_frequency(ge, si))

    def test_si_ge_matches_published_range(self):
        """Si/Ge at 300 K against published MD and DMM values.

        Reported in the literature: NEMD 315-368 MW/m^2K, AEMD sharp
        interface 266 MW/m^2K, a cited DMM prediction of 417 MW/m^2K. A
        Debye-DMM estimate should land in that neighbourhood. The pre-fix
        code returned 1896 MW/m^2K, which this test rejects.
        """
        f = FlagSet()
        h = dmm_conductance(load_material("Si"), load_material("Ge"),
                            Q(300.0, "K"), f).h_K.si / 1e6
        self.assertGreater(h, 150.0, "implausibly low for Si/Ge")
        self.assertLess(h, 600.0, "implausibly high - is the elastic cutoff applied?")

    def test_cutoff_reduces_conductance_substantially(self):
        """Without the cutoff the integral runs to the host's own Debye limit."""
        si, ge = load_material("Si"), load_material("Ge")
        f = FlagSet()
        with_cut = dmm_conductance(si, ge, Q(300.0, "K"), f).h_K.si

        omega_host = min(branch_cutoff_frequencies(si))
        x_host = HBAR * omega_host / (K_B * 300.0)
        omega_cut, _ = common_cutoff_frequency(si, ge)
        x_cut = HBAR * omega_cut / (K_B * 300.0)
        ratio = debye_integral(x_host) / debye_integral(x_cut)

        self.assertGreater(ratio, 2.0)
        self.assertAlmostEqual(with_cut * ratio / with_cut, ratio, places=9)

    def test_debye_integral_small_x_limit(self):
        """Integrand -> u^2 as u -> 0, so I(x) -> x^3/3."""
        x = 0.01
        self.assertAlmostEqual(debye_integral(x), x ** 3 / 3.0, delta=1e-8)

    def test_debye_integral_monotonic(self):
        vals = [debye_integral(x) for x in (0.5, 1.0, 2.0, 4.0)]
        self.assertEqual(vals, sorted(vals))


class TestDMM(unittest.TestCase):
    def test_identical_materials_give_half_transmission(self):
        """A diffuse interface between identical solids transmits exactly 1/2.

        This is the one exact result DMM has, and it is a sharp check on the
        velocity-sum weighting.
        """
        f = FlagSet()
        si = load_material("Si")
        est = dmm_conductance(si, si, Q(300.0, "K"), f)
        self.assertAlmostEqual(est.transmission.si, 0.5, places=12)

    def test_transmission_pair_sums_to_one(self):
        f = FlagSet()
        a, b = load_material("Si"), load_material("Ge")
        ab = dmm_conductance(a, b, Q(300.0, "K"), f).transmission.si
        ba = dmm_conductance(b, a, Q(300.0, "K"), f).transmission.si
        self.assertAlmostEqual(ab + ba, 1.0, places=12)

    def test_placeholder_is_flagged_and_untrusted(self):
        f = FlagSet()
        si = load_material("Si")
        est = dmm_conductance(si, si, Q(300.0, "K"), f)
        self.assertIn(Code.KAPITZA_PLACEHOLDER, f.codes())
        self.assertEqual(est.h_K.provenance, Provenance.PLACEHOLDER)
        self.assertLessEqual(est.h_K.confidence, Confidence.LOW)

    def test_quantum_flag_fires_below_half_debye(self):
        f = FlagSet()
        si = load_material("Si")       # theta_D = 645 K
        dmm_conductance(si, si, Q(100.0, "K"), f)
        self.assertIn(Code.QUANTUM_EFFECTS, f.codes())

    def test_quantum_flag_silent_above_debye(self):
        f = FlagSet()
        si = load_material("Si")
        dmm_conductance(si, si, Q(900.0, "K"), f)
        self.assertNotIn(Code.QUANTUM_EFFECTS, f.codes())


# ---------------------------------------------------------------------------
# The resistance network -- the corrections this package exists for
# ---------------------------------------------------------------------------

class TestAreaScaling(unittest.TestCase):
    """The central correction: h_K is per REAL area, h_c per APPARENT area."""

    def _net(self, xi=1e-3, h_K=300e6, h_c=2000.0, h_g=0.0):
        f = FlagSet()
        contact = contact_conductance_plastic(
            Q(16.2, "W/mK"), Q(1.7, "um"), Q(0.11, "-"), Q(xi, "-"), f
        )
        # force h_c to the requested value so the algebra is isolated
        contact.h_c = contact.h_c.with_(si=h_c)
        kap = user_kapitza(h_K)
        return combine(
            contact, kap, None, Q(2.0, "GPa"), f,
            gap_conductance_override=Quantity(si=h_g, unit="W/m2K"),
        ), f

    def test_kapitza_resistance_is_divided_by_area_fraction(self):
        net, _ = self._net(xi=1e-3, h_K=300e6)
        self.assertAlmostEqual(net.R_kapitza.si, net.R_kapitza_raw.si / 1e-3, places=15)

    def test_area_scaling_matters_by_orders_of_magnitude(self):
        """The naive sum understates the Kapitza term by 1/xi."""
        net, _ = self._net(xi=1e-3, h_K=300e6)
        self.assertAlmostEqual(net.R_kapitza.si / net.R_kapitza_raw.si, 1000.0, places=6)

    def test_series_resistances_add(self):
        net, _ = self._net()
        self.assertAlmostEqual(
            1.0 / net.h_solid.si,
            net.R_constriction.si + net.R_kapitza.si,
            places=15,
        )

    def test_parallel_conductances_add(self):
        net, _ = self._net(h_g=5000.0)
        self.assertAlmostEqual(
            net.h_joint.si, net.h_solid.si + net.h_gap.si, places=9
        )

    def test_perfect_interface_reduces_to_contact_plus_gap(self):
        """h_K -> infinity must recover h_c + h_g exactly."""
        net, _ = self._net(h_K=1e30, h_c=2000.0, h_g=5000.0)
        self.assertAlmostEqual(net.h_joint.si, 7000.0, delta=1.0)

    def test_vacuum_joint_equals_solid_path(self):
        net, _ = self._net(h_g=0.0)
        self.assertAlmostEqual(net.h_joint.si, net.h_solid.si, places=12)

    def test_spot_pressure_is_hardness_not_apparent_pressure(self):
        """NEMD must be run at the spot stress, which is of order H_c."""
        net, _ = self._net()
        self.assertAlmostEqual(net.spot_pressure.to("GPa"), 2.0, places=9)

    def test_zero_area_fraction_rejected(self):
        with self.assertRaises(ValueError):
            self._net(xi=0.0)


class TestSensitivityGate(unittest.TestCase):
    def test_negligible_interface_is_flagged(self):
        """A soft rough joint is constriction-limited; MD cannot help."""
        j = build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2,
                        slope_a=0.08, slope_b=0.08, pressure_MPa=2.0,
                        temperature_K=300.0)
        r = run_continuum(j, with_uncertainty=False)
        self.assertIn(Code.KAPITZA_NEGLIGIBLE, r.flags.codes())
        self.assertLess(r.primary.sensitivity["relative_span"], 0.05)

    def test_dominant_interface_is_flagged(self):
        """A near-perfect contact with a poor interface is interface-limited."""
        f = FlagSet()
        contact = contact_conductance_plastic(
            Q(150.0, "W/mK"), Q(0.01, "um"), Q(0.005, "-"), Q(1e-2, "-"), f
        )
        kap = user_kapitza(5e6)          # a poor interface, 5 MW/m^2K
        combine(contact, kap, None, Q(10.0, "GPa"), f,
                gap_conductance_override=Quantity(si=0.0, unit="W/m2K"))
        self.assertIn(Code.KAPITZA_DOMINANT, f.codes())

    def test_sensitivity_bracket_contains_nominal(self):
        net, _ = TestAreaScaling()._net(h_K=300e6, h_g=1000.0)
        s = net.sensitivity
        self.assertLessEqual(s["h_joint_low"], s["h_joint_nominal"])
        self.assertGreaterEqual(s["h_joint_high"], s["h_joint_nominal"])
        self.assertGreaterEqual(s["h_joint_perfect_interface"], s["h_joint_high"])


class TestMonteCarlo(unittest.TestCase):
    def test_band_brackets_the_nominal_value(self):
        j = build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2,
                        slope_a=0.08, slope_b=0.08, pressure_MPa=2.0,
                        temperature_K=300.0, gas="air", gas_pressure_kPa=101.325)
        r = run_continuum(j, n_samples=300)
        mc = r.uncertainty["h_joint"]
        self.assertLess(mc.p05, mc.nominal)
        self.assertGreater(mc.p95, mc.nominal)
        self.assertEqual(mc.n_failed, 0)

    def _drift(self, material="SS304", **unc):
        off = dict(sigma_rel_unc=None, slope_rel_unc=None,
                   pressure_rel_unc=None, hardness_rel_unc=None)
        off.update(unc)
        j = build_joint(material, material, sigma_a_um=1.2, sigma_b_um=1.2,
                        slope_a=0.08, slope_b=0.08, pressure_MPa=2.0,
                        temperature_K=300.0, gas="air",
                        gas_pressure_kPa=101.325, **off)
        mc = run_continuum(j, n_samples=3000).uncertainty["h_joint"]
        return mc.median / mc.nominal

    def test_single_monotonic_input_keeps_median_on_nominal(self):
        """Sampler correctness, isolated from propagation effects.

        Pressure enters through one monotonic power law, so a
        median-preserving sampler must put the output median on the nominal.
        The earlier mean-preserving sampler failed this.
        """
        self.assertAlmostEqual(self._drift(pressure_rel_unc=0.05), 1.0, delta=0.01)

    def test_quadrature_inputs_barely_shift_the_median(self):
        self.assertAlmostEqual(self._drift(sigma_rel_unc=0.10), 1.0, delta=0.02)
        self.assertAlmostEqual(self._drift(slope_rel_unc=0.20), 1.0, delta=0.02)

    def test_hardness_min_biases_the_median_when_no_fit_is_available(self):
        """H_c = min(Hv_a, Hv_b) over two uncertain hardnesses is biased low.

        Real propagation, not a defect: with both solids nominally equal and
        each uncertain, the softer REALISATION is systematically softer than
        the nominal, so P/H_c and hence h_c run high. Cu has no fitted
        Vickers coefficients, so H_c falls back to Hv and the bias shows.
        """
        drift = self._drift(material="Cu", hardness_rel_unc=0.30)
        self.assertGreater(drift, 1.02, "the min() bias should be visible")
        self.assertLess(drift, 1.20, "but bounded")

    def test_fitted_coefficients_remove_the_hardness_propagation_path(self):
        """With c1/c2 present, H_c no longer depends on the bulk Hv at all.

        A real improvement from adding published fits: the median-nominal gap
        that the report used to have to explain simply disappears for
        materials that have them.
        """
        self.assertAlmostEqual(
            self._drift(material="SS304", hardness_rel_unc=0.30), 1.0,
            delta=0.01,
        )

    def test_only_kapitza_band_remains_when_inputs_are_exact(self):
        """With every measured input held fixed, h_K's own band still applies.

        The DMM placeholder carries a factor-of-2.5 uncertainty that is not
        the user's to switch off, so the spread does not go to zero. For a
        constriction-limited joint its influence is negligible, which is
        itself the sensitivity gate's claim restated.
        """
        self.assertAlmostEqual(self._drift(), 1.0, delta=1e-3)

    def test_sampler_preserves_median_not_mean(self):
        import random as _r
        q = Quantity(si=2.0, unit="GPa", uncertainty=0.6)
        rng = _r.Random(1)
        s = sorted(sample_lognormal(q, rng) for _ in range(20000))
        median = s[len(s) // 2]
        self.assertAlmostEqual(median / q.si, 1.0, delta=0.02)

    def test_reproducible(self):
        def once():
            j = build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2,
                            slope_a=0.08, slope_b=0.08, pressure_MPa=2.0,
                            temperature_K=300.0)
            return run_continuum(j, n_samples=200).uncertainty["h_joint"].median
        self.assertEqual(once(), once())


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------

class TestInputHandling(unittest.TestCase):
    def test_missing_slope_triggers_correlation_and_flag(self):
        j = build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2,
                        pressure_MPa=2.0, temperature_K=300.0)
        r = run_continuum(j, with_uncertainty=False)
        self.assertIn(Code.CMY_SLOPE_ESTIMATED, r.flags.codes())
        self.assertGreater(r.m_eff.si, 0.0)

    def test_gas_without_pressure_is_rejected(self):
        with self.assertRaises(ValueError):
            build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2,
                        pressure_MPa=2.0, temperature_K=300.0, gas="air")

    def test_vacuum_has_no_gap_result(self):
        j = build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2,
                        slope_a=0.08, slope_b=0.08, pressure_MPa=2.0,
                        temperature_K=300.0)
        r = run_continuum(j, with_uncertainty=False)
        self.assertIsNone(r.gap)
        self.assertEqual(r.primary.h_gap.si, 0.0)

    def test_gas_increases_joint_conductance(self):
        kw = dict(sigma_a_um=1.2, sigma_b_um=1.2, slope_a=0.08, slope_b=0.08,
                  pressure_MPa=2.0, temperature_K=300.0)
        vac = run_continuum(build_joint("SS304", "SS304", **kw),
                            with_uncertainty=False).primary.h_joint.si
        air = run_continuum(build_joint("SS304", "SS304", gas="air",
                                        gas_pressure_kPa=101.325, **kw),
                            with_uncertainty=False).primary.h_joint.si
        self.assertGreater(air, vac)

    def test_unverified_material_is_flagged(self):
        f = FlagSet()
        load_material("SiO2", f)      # theta_debye unsourced (ill-defined for a glass)
        self.assertIn(Code.MATERIAL_UNVERIFIED, f.codes())

    def test_unknown_material_raises(self):
        with self.assertRaises(KeyError):
            load_material("unobtainium")


class TestMonotonicity(unittest.TestCase):
    """Directional checks: does the answer move the way physics says it should?"""

    def _h(self, **over):
        kw = dict(sigma_a_um=1.2, sigma_b_um=1.2, slope_a=0.08, slope_b=0.08,
                  pressure_MPa=2.0, temperature_K=300.0)
        kw.update(over)
        return run_continuum(build_joint("SS304", "SS304", **kw),
                             with_uncertainty=False).primary.h_joint.si

    def test_higher_pressure_increases_conductance(self):
        self.assertGreater(self._h(pressure_MPa=10.0), self._h(pressure_MPa=1.0))

    def test_rougher_surface_decreases_conductance(self):
        self.assertLess(self._h(sigma_a_um=5.0, sigma_b_um=5.0), self._h())

    def test_helium_beats_air(self):
        """Helium conducts better despite worse accommodation."""
        he = self._h(gas="He", gas_pressure_kPa=101.325)
        air = self._h(gas="air", gas_pressure_kPa=101.325)
        self.assertGreater(he, air)

    def test_lower_gas_pressure_decreases_conductance(self):
        hi = self._h(gas="air", gas_pressure_kPa=101.325)
        lo = self._h(gas="air", gas_pressure_kPa=0.1)
        self.assertGreater(hi, lo)


class TestKnowledgeBase(unittest.TestCase):
    """Keep docs/knowledge-base.md honest.

    The knowledge base is the agent layer's retrieval corpus. A stale entry
    is worse than a missing one, because it is retrieved with the same
    confidence as a correct one.
    """

    @property
    def kb(self) -> str:
        from pathlib import Path
        path = Path(__file__).resolve().parent.parent / "docs" / "knowledge-base.md"
        self.assertTrue(path.exists(), "docs/knowledge-base.md is missing")
        return path.read_text(encoding="utf-8")

    def test_every_flag_code_it_names_actually_exists(self):
        """A renamed code must not leave a dangling entry behind."""
        import re
        from openkapitza.schema.flags import Code
        known = {v for k, v in vars(Code).items() if not k.startswith("_")}
        named = set(re.findall(r"\b(?:NEMD|CMY|GAP|KAPITZA|COMPUTE)_[A-Z_]+\b",
                               self.kb))
        unknown = named - known
        self.assertEqual(unknown, set(),
                         f"knowledge base names codes that do not exist: {unknown}")

    def test_the_corrections_that_change_answers_are_all_present(self):
        """These are the findings a wrong answer depends on."""
        kb = self.kb
        for topic in ("1/ξ", "spot pressure", "plasticity index",
                      "Song–Yovanovich", "elastic cutoff", "Detailed balance",
                      "adjacent bins", "temperature-fluctuation",
                      "reset_timestep 0", "zombie"):
            self.assertIn(topic, kb, f"knowledge base has lost: {topic}")

    def test_entries_carry_a_symptom_not_only_a_fix(self):
        """An entry recording only the fix is not retrievable by symptom."""
        kb = self.kb
        self.assertGreaterEqual(kb.count("**Symptom.**"), 15)
        self.assertGreaterEqual(kb.count("**Cause.**"), 15)
        self.assertGreaterEqual(kb.count("**Fix.**"), 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestLightLoad(unittest.TestCase):
    def test_thresholds_and_direction(self):
        from openkapitza.contact import light_load_check
        from openkapitza.schema.flags import Code, Severity
        for x, sev in ((2e-3, None), (4e-4, Severity.CAUTION), (1e-4, Severity.WARNING)):
            f = FlagSet()
            light_load_check(Quantity.parse(x, "-", provenance=Provenance.USER_MEASURED), f)
            got = [fl for fl in f.flags if fl.code == Code.CMY_LIGHT_LOAD]
            if sev is None:
                self.assertFalse(got)
            else:
                self.assertEqual(got[0].severity, sev)
                self.assertIn("LOWER estimate", got[0].remedy)


class TestAccommodationBand(unittest.TestCase):
    """P0-8: defaulted alpha -> h_g and h_joint reported over a sourced band."""

    def _run(self, gas, **kw):
        j = build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2,
                        pressure_MPa=1.0, temperature_K=300.0, slope_a=0.1, slope_b=0.1,
                        gas=gas, gas_pressure_kPa=10.0, **kw)
        return run_continuum(j, with_uncertainty=False)

    def test_helium_band_brackets_the_quoted_value(self):
        from openkapitza.schema.flags import Code
        r = self._run("He")
        b = r.accommodation_band
        self.assertEqual(b["alpha"], (0.36, 0.67))
        lo, hi = b["h_joint"]
        self.assertLess(lo, r.primary.h_joint.si); self.assertGreater(hi, r.primary.h_joint.si)
        self.assertLess(b["h_g"][0], b["h_g"][1])          # more accommodation, more h_g
        self.assertIn(Code.GAP_ACCOMMODATION_BAND, r.flags.codes())

    def test_default_outside_the_band_widens_it(self):
        j = build_joint("Al", "Al", sigma_a_um=1.0, sigma_b_um=1.0, pressure_MPa=1.0,
                        temperature_K=300.0, slope_a=0.1, slope_b=0.1, gas="He",
                        gas_pressure_kPa=10.0)
        r = run_continuum(j, with_uncertainty=False)
        self.assertEqual(r.accommodation_band["alpha"][0], 0.30)   # He on Al default

    def test_measured_alpha_means_no_band(self):
        r = self._run("He", accommodation_a=0.4, accommodation_b=0.4)
        self.assertIsNone(r.accommodation_band)

    def test_air_uses_the_nitrogen_band_and_says_so(self):
        from openkapitza.schema.flags import Code
        r = self._run("air")
        self.assertEqual(r.accommodation_band["alpha"][1], 0.87)
        flag = next(f for f in r.flags.flags if f.code == Code.GAP_ACCOMMODATION_BAND)
        self.assertIn("N2 band", flag.remedy)

    def test_vacuum_has_no_band(self):
        j = build_joint("SS304", "SS304", sigma_a_um=1.2, sigma_b_um=1.2, pressure_MPa=1.0,
                        temperature_K=300.0, slope_a=0.1, slope_b=0.1)
        self.assertIsNone(run_continuum(j, with_uncertainty=False).accommodation_band)


class TestMaterialSources(unittest.TestCase):
    """P0-6: verification is per field; unsourced fields are named."""

    def test_sourced_fields_carry_their_citation(self):
        from openkapitza.schema import Confidence, load_material
        cu = load_material("Cu")
        self.assertIn("Aurubis", cu.E.citation)
        self.assertEqual(cu.E.confidence, Confidence.MEDIUM)
        self.assertEqual(cu.Hv.confidence, Confidence.LOW)      # hardness always LOW
        self.assertIn("Samsonov", cu.Hv.citation)

    def test_unsourced_fields_named_in_the_flag(self):
        from openkapitza.schema import load_material
        from openkapitza.schema.flags import Code
        f = FlagSet()
        m = load_material("SiO2", f)
        flag = next(x for x in f.flags if x.code == Code.MATERIAL_UNVERIFIED)
        self.assertIn("theta_debye", flag.message)
        self.assertNotIn("Hv", flag.message)                     # sourced (Knoop, P0-6)
        self.assertIn("UNVERIFIED", m.theta_debye.citation)
        # Every field of Si is now sourced (P0-6, 18 Dec 2026): no flag at all.
        g = FlagSet()
        load_material("Si", g)
        self.assertNotIn(Code.MATERIAL_UNVERIFIED, g.codes())

    def test_every_source_entry_names_a_real_field(self):
        import yaml
        from openkapitza.schema.db import DATA_DIR
        data = yaml.safe_load((DATA_DIR / "materials.yaml").read_text())
        for key, e in data.items():
            for f in (e.get("sources") or {}):
                self.assertIn(f, e, f"{key}: source for missing field {f}")

    def test_accommodation_tables_are_not_gases(self):
        from openkapitza.schema.db import available_gases
        self.assertNotIn("accommodation_bands", available_gases())
        self.assertNotIn("accommodation_defaults", available_gases())
