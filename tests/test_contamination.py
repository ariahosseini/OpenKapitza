"""Water and alkane films between two solids (structure/contamination.py)."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from openkapitza.md.campaign import read_spec
from openkapitza.md.nemd import build_input_deck, validate_deck
from openkapitza.structure.contamination import (
    SPCE, TRAPPE, FilmSpec, build_data, dimerize_face, lj_table, make_spec, pair_block, place_film, write_job,
)

from openkapitza.structure.nonbonded import DIAMOND  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_nonbonded import base  # noqa: E402


def sections(text: str) -> dict[str, np.ndarray]:
    """Atoms / Bonds / Angles / Dihedrals rows of a data file."""
    out, name, rows = {}, None, []
    for ln in text.splitlines():
        head = ln.split("#")[0].strip()
        if head in ("Masses", "Atoms", "Bonds", "Angles", "Dihedrals"):
            if name:
                out[name] = np.array(rows, float)
            name, rows = head, []
        elif name and ln.strip():
            rows.append([float(x) for x in ln.split()])
    if name:
        out[name] = np.array(rows, float)
    return out


def cell(kind, **kw):
    f = FilmSpec(kind=kind, **kw)
    s = make_spec(base(), f)
    text, info = build_data(s, f)
    return s, f, sections(text), info, text


class Faces(unittest.TestCase):
    """The contact faces start (2x1) dimerised, so they do not rearrange and heat
    the cell while h is measured (KB 45)."""

    def _faces(self, **kw):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import check_faces
        s = make_spec(base(), FilmSpec(**kw))
        text, _ = build_data(s, FilmSpec(**kw))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "relaxed.data"
            p.write_text(text)
            return check_faces.faces(p)

    def test_both_contact_faces_fully_paired(self):
        for kind in ("water", "alkane"):
            f = self._faces(kind=kind)
            self.assertEqual((f["a_contact"], f["b_contact"]), (1.0, 1.0))
            self.assertEqual(f["a_wall_side"], 0.0)

    def test_bare_faces_on_request(self):
        f = self._faces(kind="water", dimerized=False)
        self.assertEqual((f["a_contact"], f["b_contact"]), (0.0, 0.0))

    def test_only_the_face_moves_and_every_atom_has_one_partner(self):
        a, n = 5.5, 4
        L = n * a
        cells = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(2)], float)
        pos = (cells[:, None, :] + DIAMOND[None, :, :]).reshape(-1, 3) * a
        face = np.where(np.abs(pos[:, 2] - pos[:, 2].max()) < 0.1)[0]
        new = dimerize_face(pos, face, L, a)
        rest = np.setdiff1d(np.arange(len(pos)), face)
        np.testing.assert_array_equal(new[rest], pos[rest])
        d = new[face][:, None] - new[face][None]
        d[..., :2] -= L * np.round(d[..., :2] / L)
        r = np.sqrt((d ** 2).sum(-1))
        np.fill_diagonal(r, np.inf)
        np.testing.assert_allclose(r.min(axis=1), 2.45, atol=1e-6)
        self.assertTrue(((r < 2.8).sum(axis=1) == 1).all())

    def test_odd_cell_is_refused(self):
        pos = np.zeros((4, 3))
        with self.assertRaises(ValueError):
            dimerize_face(pos, np.array([0]), 16.5, 5.5)


class ThermoTemperature(unittest.TestCase):
    def test_every_thermo_modify_follows_its_thermo_style(self):
        """thermo_style resets thermo_modify: set before it, the log shows a
        temperature averaged over the frozen walls too."""
        kinds = [ln.split()[0] for ln in build_input_deck(base()).splitlines()
                 if ln.startswith(("thermo_style", "thermo_modify", "run "))]
        for i, k in enumerate(kinds):
            if k == "thermo_modify":
                self.assertEqual((kinds[i - 1], kinds[i + 1]), ("thermo_style", "run"))


class Parameters(unittest.TestCase):
    def test_spce_neutral_and_published(self):
        self.assertAlmostEqual(SPCE["q_o"] + 2 * SPCE["q_h"], 0.0, places=12)
        self.assertAlmostEqual(SPCE["eps_o"] / 0.0433641, 0.1553, places=4)

    def test_mixing_hydrogen_has_no_lj(self):
        t = lj_table("Si", "Ge", "water")
        self.assertNotIn((1, 1), t)
        self.assertNotIn((2, 2), t)
        for (i, j), (eps, _) in t.items():
            if 4 in (i, j):
                self.assertEqual(eps, 0.0)
        from openkapitza.structure.nonbonded import UFF
        self.assertAlmostEqual(t[(1, 3)][0], math.sqrt(UFF["Si"][1] * SPCE["eps_o"]))
        self.assertAlmostEqual(t[(1, 3)][1], 0.5 * (UFF["Si"][0] + SPCE["sigma_o"]))

    def test_trappe_values(self):
        t = lj_table("Si", "Ge", "alkane")
        self.assertAlmostEqual(t[(3, 3)][1], 3.75)
        self.assertAlmostEqual(t[(4, 4)][1], 3.95)
        self.assertAlmostEqual(t[(3, 4)][1], 3.85)
        self.assertAlmostEqual(t[(3, 3)][0] / 8.617333e-5, 98.0, places=6)

    def test_pair_block_per_kind(self):
        b = base()
        w = pair_block(b, FilmSpec(kind="water"))
        self.assertIn("hybrid tersoff tersoff lj/cut/coul/dsf 0.2 12", w)
        self.assertIn("Si(D) NULL NULL NULL", w)
        self.assertIn("lj/cut/coul/cut 12", pair_block(b, FilmSpec(kind="water", coulomb="cut")))
        a = pair_block(b, FilmSpec(kind="alkane"))
        self.assertIn("hybrid tersoff tersoff lj/cut 12", a)
        self.assertNotIn("coul", a)
        with self.assertRaises(ValueError):
            pair_block(b, FilmSpec(kind="oil"))


class Film(unittest.TestCase):
    def test_water_density_and_geometry(self):
        _, f, sec, info, _ = cell("water", thickness_ang=6.0)
        self.assertEqual(info["fill"], 1.0)
        self.assertAlmostEqual(info["film_density_g_cm3"], 1.0, delta=0.05)
        at = sec["Atoms"]
        film = at[at[:, 2] >= 3]
        self.assertEqual(len(film), 3 * info["molecules"])
        for m in np.unique(film[:, 1]):
            mol = film[film[:, 1] == m]
            self.assertAlmostEqual(mol[:, 3].sum(), 0.0, places=6)
            o, h1, h2 = mol[:, 4:7]
            self.assertAlmostEqual(np.linalg.norm(h1 - o), 1.0, places=5)
            ang = math.degrees(math.acos(np.dot(h1 - o, h2 - o) / np.linalg.norm(h1 - o)
                                         / np.linalg.norm(h2 - o)))
            self.assertAlmostEqual(ang, 109.47, places=3)
        self.assertEqual(len(sec["Bonds"]), 2 * info["molecules"])
        self.assertEqual(len(sec["Angles"]), info["molecules"])
        self.assertNotIn("Dihedrals", sec)

    def test_film_sits_between_the_solids_without_overlap(self):
        for kind in ("water", "alkane"):
            _, f, sec, info, _ = cell(kind, thickness_ang=6.0)
            at = sec["Atoms"]
            z = at[:, 6]
            top_a = z[at[:, 2] == 1].max()
            bot_b = z[at[:, 2] == 2].min()
            film = at[at[:, 2] >= 3]
            self.assertTrue(np.all(film[:, 6] > top_a + 2.0), kind)
            self.assertTrue(np.all(film[:, 6] < bot_b - 2.0), kind)
            self.assertAlmostEqual(bot_b - top_a, info["plane_gap_ang"], places=4)
            L = info["face_ang"]
            P, M = film[:, 4:7], film[:, 1]
            d = P[:, None, :] - P[None, :, :]
            d[..., :2] -= L * np.round(d[..., :2] / L)
            r = np.sqrt((d ** 2).sum(-1))
            r[M[:, None] == M[None, :]] = 99
            self.assertGreater(r.min(), 1.6, kind)

    def test_alkane_topology(self):
        _, f, sec, info, _ = cell("alkane", thickness_ang=6.0, chain_length=8)
        n, k = 8, info["molecules"]
        self.assertGreater(k, 5)
        self.assertEqual(len(sec["Bonds"]), (n - 1) * k)
        self.assertEqual(len(sec["Angles"]), (n - 2) * k)
        self.assertEqual(len(sec["Dihedrals"]), (n - 3) * k)
        at = sec["Atoms"]
        xyz = {int(r[0]): r[4:7] for r in at}
        L = info["face_ang"]
        for _, _, i, j in sec["Bonds"][:20]:
            d = xyz[int(i)] - xyz[int(j)]
            d[:2] -= L * np.round(d[:2] / L)
            self.assertAlmostEqual(np.linalg.norm(d), TRAPPE["bond"], places=5)
        film = at[at[:, 2] >= 3]
        self.assertEqual(int((film[:, 2] == 3).sum()), 2 * k)        # two CH3 ends a chain
        self.assertAlmostEqual(info["film_density_g_cm3"], TRAPPE["density_g_cm3"], delta=0.08)
        with self.assertRaises(ValueError):
            cell("alkane", chain_length=3)

    def test_thicker_film_more_molecules_same_seed_same_cell(self):
        a = cell("water", thickness_ang=3.0)[3]
        b = cell("water", thickness_ang=10.0)[3]
        self.assertLess(a["molecules"], b["molecules"])
        self.assertLess(a["plane_gap_ang"], b["plane_gap_ang"])
        self.assertEqual(cell("water")[4], cell("water")[4])

    def test_place_film_respects_target(self):
        P, T, Q, M, b, an, d, target = place_film(20.0, 0.0, 6.0, FilmSpec(kind="water"))
        self.assertEqual(M.max(), target)
        self.assertTrue(np.all((P[:, 2] > -1.1) & (P[:, 2] < 7.1)))


class Deck(unittest.TestCase):
    def test_water_deck(self):
        s, *_ = cell("water")
        deck = build_input_deck(s)
        self.assertEqual(validate_deck(deck), [])
        self.assertIn("atom_style      full", deck)
        self.assertIn("fix             wshake gfilm shake", deck)
        self.assertIn("special_bonds   lj/coul 0.0 0.0 0.0", deck)
        self.assertLess(deck.index("minimize        1.0e-4"), deck.index("fix             wshake"))
        self.assertLess(deck.index("pair_coeff"), deck.index("bond_style"))
        self.assertIn("group           ggas type 3 4", deck)

    def test_alkane_deck(self):
        s, *_ = cell("alkane")
        deck = build_input_deck(s)
        self.assertEqual(validate_deck(deck), [])
        self.assertIn("dihedral_style  opls", deck)
        self.assertNotIn("shake", deck)
        c1 = 2 * TRAPPE["c"][0]
        self.assertIn(f"dihedral_coeff  1 {c1:.6f}", deck)

    def test_default_deck_unchanged(self):
        deck = build_input_deck(base())
        self.assertIn("atom_style      atomic", deck)
        self.assertNotIn("bond_style", deck)

    def test_job_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            f = FilmSpec(kind="water", thickness_ang=4.0)
            info = write_job(d, base(), f)
            spec, kind, extra = read_spec(d)
            self.assertEqual(kind, "nemd")
            self.assertEqual(spec.atom_style, "full")
            self.assertEqual(tuple(spec.gas_type), (3, 4))
            self.assertEqual(spec.molecular_block, make_spec(base(), f).molecular_block)
            self.assertEqual(extra["film"]["label"], "H2O_4A")
            self.assertEqual(build_input_deck(spec), (Path(d) / "nemd.in").read_text())
            self.assertEqual(info["label"], "H2O_4A")


class SweepScript(unittest.TestCase):
    def test_writes_every_case_and_registers_them(self):
        import contextlib
        import importlib.util
        import io
        import json
        repo = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo / "scripts"))
        p = repo / "scripts" / "prepare_contamination.py"
        spec = importlib.util.spec_from_file_location("prepare_contamination", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        with tempfile.TemporaryDirectory() as d:
            pot = Path(d) / "pot"
            pot.mkdir()
            (pot / "SiCGe.tersoff").write_text("# placeholder\n")
            root = Path(d) / "jobs"
            with contextlib.redirect_stdout(io.StringIO()):
                m.main([str(root), "--potentials", str(pot), "--only", "water3A_p0", "decane6A_p0"])
            jobs = json.loads((root / "manifest.json").read_text())["jobs"]
            self.assertEqual([j["name"] for j in jobs],
                             ["contamination/water3A_p0", "contamination/decane6A_p0"])
            deck = (root / "contamination" / "water3A_p0" / "nemd.in").read_text()
            self.assertEqual(validate_deck(deck), [])
            self.assertIn("fix             hot  ghot  heat 1 ", deck)
            self.assertEqual(len(m.cases()), 5)


if __name__ == "__main__":
    unittest.main()
