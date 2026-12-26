"""The second cloud batch writer (scripts/prepare_cloud2.py; S-A to S-D)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from openkapitza.md.campaign import read_spec
from openkapitza.md.nemd import validate_deck

REPO = Path(__file__).resolve().parent.parent


def load():
    p = REPO / "scripts" / "prepare_cloud2.py"
    sp = importlib.util.spec_from_file_location("prepare_cloud2", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


class Batch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load()
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        pot = d / "pot"
        pot.mkdir()
        for f in ("SiCGe.tersoff", "library.meam", "AlSiMgCuFe.meam"):
            (pot / f).write_text("# placeholder\n")
        cls.root = d / "batch"
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cls.m.main([str(cls.root), "--potentials", str(pot)])
        cls.out = out.getvalue()
        cls.man = json.loads((cls.root / "manifest.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_jobs_and_decks(self):
        names = {j["name"] for j in self.man["jobs"]}
        self.assertEqual(names, {"sa/sicu_2ns", "sb/r07b_64nm", "sb/r08_128nm", "sd/r00_equil"})
        for n in names:
            self.assertEqual(validate_deck((self.root / n / "nemd.in").read_text()), [], n)

    def test_what_each_job_asks_for(self):
        cu, _, _ = read_spec(self.root / "sa" / "sicu_2ns")
        self.assertGreaterEqual(cu.production_steps * cu.timestep_fs * 1e-6, 2.0)   # >= 2 ns
        self.assertEqual(cu.steady_steps, 1_000_000)
        r07, _, _ = read_spec(self.root / "sb" / "r07b_64nm")
        r08, _, _ = read_spec(self.root / "sb" / "r08_128nm")
        self.assertAlmostEqual(r08.geometry.bulk_a_length, 2 * r07.geometry.bulk_a_length)
        self.assertAlmostEqual(r07.geometry.bulk_a_length, 64e-9)
        self.assertGreaterEqual(r08.steady_steps, 1_600_000)
        eq, _, _ = read_spec(self.root / "sd" / "r00_equil")
        self.assertEqual(eq.profile_frames, 40)
        big = [j for j in self.man["jobs"] if j.get("ranks")]
        self.assertEqual([j["name"] for j in big], ["sa/sicu_2ns"])

    def test_scripts_and_estimate(self):
        sc = (self.root / "sc" / "build_sio2.sh").read_text()
        self.assertEqual(sc.count("build_si_sio2.py"), 3)
        self.assertIn("--quench-rate 1e+12 --bonding weak", sc)
        self.assertIn("--glass sio2_1e12_strong/quench/glass.data", sc)
        self.assertIn("--bulk-nm 8", sc)
        self.assertIn("--bind-to none", sc)
        self.assertLess(sc.index("sio2_1e12_strong.build.log"), sc.index("sio2_1e12_weak.build.log"))
        self.assertIn("for NP in 24 48 96 192", (self.root / "sd" / "throughput.sh").read_text())
        self.assertIn("run             ${nsteps}", (self.root / "sd" / "throughput" / "bench.in").read_text())
        compile((self.root / "sd" / "run_kappa.py").read_text(), "run_kappa.py", "exec")
        est = self.man["estimate"]
        self.assertGreater(est["wall_hours"], est["other_lane_hours"])     # Si/Cu sets it
        self.assertAlmostEqual(est["cost_usd"], est["wall_hours"] * self.m.PRICE_PER_HOUR, delta=5)
        self.assertIn("np=48 slots=2", (self.root / "RUN.md").read_text())

    def test_refuses_a_used_folder(self):
        (self.root / "jobs.json").write_text("{}")
        try:
            with self.assertRaises(SystemExit):
                self.m.main([str(self.root), "--potentials", str(self.root)])
        finally:
            (self.root / "jobs.json").unlink()


if __name__ == "__main__":
    unittest.main()
