"""Native oxide on Al at the contact (structure/oxide.py)."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from openkapitza.md.campaign import read_spec
from openkapitza.md.nemd import build_input_deck, validate_deck
from openkapitza.structure.oxide import (
    AVOGADRO, MASS, OxideSpec, base_spec, build_data, fit_exclusion_ang, make_spec, setup_block,
    write_job,
)


def atoms(text):
    lines = text.splitlines()
    i = lines.index("Atoms # charge") + 2
    return np.array([[float(x) for x in ln.split()] for ln in lines[i:] if ln.strip()])


def cell(**kw):
    o = OxideSpec(**kw)
    s = make_spec(base_spec(), o)
    text, info = build_data(s, o)
    return s, o, atoms(text), info


class Cell(unittest.TestCase):
    def test_stoichiometry_density_and_neutral_start(self):
        s, o, a, info = cell()
        ox = a[a[:, 1] >= 3]
        self.assertEqual(info["oxide_O_fraction"], 0.6)
        n_o = np.isin(ox[:, 1], (4, 6)).sum()
        self.assertEqual(2 * n_o, 3 * (len(ox) - n_o))
        self.assertAlmostEqual(a[:, 2].sum(), 0.0, places=6)
        self.assertTrue(np.all(a[a[:, 1] <= 2, 2] == 0))
        L = info["face_ang"]
        mass = sum(MASS["O" if t in (4, 6) else "Al"] for t in ox[:, 1]) / AVOGADRO
        rho = mass / (L * L * 2 * o.thickness_ang * 1e-24)
        self.assertAlmostEqual(rho, o.density_g_cm3, delta=0.05)

    def test_layout_metal_oxide_gap_oxide_metal(self):
        s, o, a, info = cell()
        iz = s.geometry.interface_z * 1e10
        z, t = a[:, 5], a[:, 1]
        self.assertTrue(np.all(z[t == 1] < z[t == 3].min()))
        self.assertTrue(np.all(z[t == 2] > z[t == 5].max()))
        self.assertTrue(np.all(z[np.isin(t, (3, 4))] < iz - 0.5 * o.gap_ang))
        self.assertTrue(np.all(z[np.isin(t, (5, 6))] > iz + 0.5 * o.gap_ang))
        L = info["face_ang"]
        p = a[:, 3:6]
        sel = (z > iz - 30) & (z < iz + 30)
        q = p[sel]
        d = q[:, None, :] - q[None, :, :]
        d[..., :2] -= L * np.round(d[..., :2] / L)
        r = np.sqrt((d ** 2).sum(-1)) + np.eye(len(q)) * 9
        self.assertGreater(r.min(), 1.59)

    def test_fused_has_no_gap(self):
        s, o, a, info = cell(contact="fused")
        z, t = a[:, 5], a[:, 1]
        gap = z[np.isin(t, (5, 6))].min() - z[np.isin(t, (3, 4))].max()
        self.assertLess(gap, 1.0)
        self.assertEqual(fit_exclusion_ang(o), o.thickness_ang + 3.0)
        with self.assertRaises(ValueError):
            cell(contact="glued")

    def test_too_short_slab_refused(self):
        o = OxideSpec(thickness_ang=40)
        with self.assertRaises(ValueError):
            build_data(make_spec(base_spec(length_nm=3.0), o), o)


class Deck(unittest.TestCase):
    def test_deck(self):
        s, o, *_ = cell()
        deck = build_input_deck(s)
        self.assertEqual(validate_deck(deck), [])
        self.assertIn("atom_style      charge", deck)
        self.assertIn("timestep        0.000500", deck)
        self.assertIn("coul/streitz AlO.streitz Al Al Al O Al O", deck)
        self.assertIn("coul/streitz 10 wolf 0.31 eam/alloy", deck)
        self.assertNotIn("qeq/slater", deck)          # fixed charges (KB 57)
        # neutral oxide while it is melted with fixed charges
        q = {n: float(re.search(rf"group {n} charge (\S+)", deck).group(1))
             for n in ("goxal", "goxo", "gmetal")}
        self.assertAlmostEqual(2 * q["goxal"] + 3 * q["goxo"], 0.0, places=4)
        self.assertEqual(q["gmetal"], 0.0)
        # soft push, then SM, then the charges, then melt and quench
        k = deck.index("pair_style      soft")
        i = [deck.index(x, k) for x in ("pair_style      soft", "pair_style      hybrid/overlay",
                                       "set             group goxal", "fix             melt",
                                       "fix             quench", "write_data      oxide_quenched")]
        self.assertEqual(i, sorted(i))
        # the wall between the skins pushes back at any depth and cannot stop the run
        mid = s.geometry.interface_z * 1e10
        self.assertIn(f"gox_a indent 20 plane z {mid - 1.5:.4f} hi units box", deck)
        self.assertIn(f"gox_b indent 20 plane z {mid + 1.5:.4f} lo units box", deck)
        self.assertNotRegex(deck, r"(?m)^fix .*wall/region")
        z_res = s.geometry.z_bulk_b_end * 1e10
        self.assertIn(f"ramp z ${{close_dz}} 0.0 z ${{close_lo}} {z_res:.4f}", deck)
        self.assertIn("group           gside_a type 1 3 4", deck)
        self.assertNotIn(" indent ", build_input_deck(cell(contact="fused")[0]))

    def test_variable_charges_use_the_pair_styles_damping_every_step(self):
        """Any other setting loses or gains energy (KB 57)."""
        deck = build_input_deck(cell(charges="qeq")[0])
        self.assertIn("qeq/slater 1 10 1.0e-6 200 coul/streitz alpha 0.31 wolf", deck)
        self.assertLess(deck.index("unfix           quench"), deck.index("fix             qeq"))
        with self.assertRaises(ValueError):
            build_input_deck(cell(charges="guess")[0])

    def test_quench_length_follows_rate(self):
        b = base_spec()
        fast = setup_block(b, OxideSpec(quench_K_per_s=1e14))
        slow = setup_block(b, OxideSpec(quench_K_per_s=1e13))
        self.assertIn("run             54000\n", fast)       # 27 ps at 0.5 fs
        self.assertIn("run             540000\n", slow)

    def test_job_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            pot = Path(d) / "pot"
            pot.mkdir()
            for f in ("AlO.eam.alloy", "AlO.streitz"):
                (pot / f).write_text("# placeholder\n")
            wd = Path(d) / "job"
            o = OxideSpec(thickness_ang=15)
            write_job(wd, base_spec(), o, pot)
            self.assertTrue((wd / "AlO.streitz").is_file())
            spec, kind, extra = read_spec(wd)
            self.assertEqual(spec.interface_film_ang, fit_exclusion_ang(o))
            self.assertEqual(tuple(spec.types_b), (2, 5, 6))
            self.assertIn("AlO.streitz", spec.extra_files)
            self.assertEqual(extra["oxide"]["label"], "AlOx15A_pressed")
            self.assertEqual(build_input_deck(spec), (wd / "nemd.in").read_text())


class SweepScript(unittest.TestCase):
    def test_writes_cases(self):
        import contextlib
        import importlib.util
        import io
        import json
        p = Path(__file__).resolve().parent.parent / "scripts" / "prepare_oxide.py"
        sp = importlib.util.spec_from_file_location("prepare_oxide", p)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        with tempfile.TemporaryDirectory() as d:
            pot = Path(d) / "pot"
            pot.mkdir()
            for f in ("AlO.eam.alloy", "AlO.streitz"):
                (pot / f).write_text("# placeholder\n")
            root = Path(d) / "jobs"
            with contextlib.redirect_stdout(io.StringIO()):
                m.main([str(root), "--potentials", str(pot), "--only", "fused20A"])
            jobs = json.loads((root / "manifest.json").read_text())["jobs"]
            self.assertEqual([j["name"] for j in jobs], ["oxide/fused20A"])
            deck = (root / "oxide" / "fused20A" / "nemd.in").read_text()
            self.assertEqual(validate_deck(deck), [])
            self.assertIn("heat 1 ", deck)
            self.assertEqual(len(m.CASES), 3)


if __name__ == "__main__":
    unittest.main()
