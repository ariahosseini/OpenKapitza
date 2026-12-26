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
        self.assertEqual(names, {"sa/sicu_2ns", "sb/r08_128nm"})       # the rest is on the Mac
        for n in names:
            self.assertEqual(validate_deck((self.root / n / "nemd.in").read_text()), [], n)

    def test_what_each_job_asks_for(self):
        cu, _, _ = read_spec(self.root / "sa" / "sicu_2ns")
        self.assertGreaterEqual(cu.production_steps * cu.timestep_fs * 1e-6, 2.0)   # >= 2 ns
        self.assertEqual(cu.steady_steps, 1_000_000)
        r08, _, _ = read_spec(self.root / "sb" / "r08_128nm")
        self.assertAlmostEqual(r08.geometry.bulk_a_length, 128e-9)
        self.assertGreaterEqual(r08.steady_steps, 1_600_000)
        jobs = {n: s for n, s, _, _ in self.m.nemd_jobs()}
        self.assertAlmostEqual(jobs["sb/r07b_64nm"].geometry.bulk_a_length, 64e-9)
        self.assertEqual(jobs["sd/r00_equil"].profile_frames, 40)
        big = [j for j in self.man["jobs"] if j.get("ranks")]
        self.assertEqual([j["name"] for j in big], ["sa/sicu_2ns"])

    def test_scripts_and_estimate(self):
        self.assertFalse((self.root / "sc").exists())
        sc = self.m.build_sio2_script(self.root, self.root, False)
        self.assertEqual(sc.count("build_si_sio2.py"), 3)
        self.assertIn("--quench-rate 1e+12 --bonding weak", sc)
        self.assertIn("--glass sio2_1e12_strong/quench/glass.data", sc)
        self.assertIn("--bulk-nm 8", sc)
        self.assertIn("--bind-to none", sc)
        mac = self.m.build_sio2_script(self.root, self.root, False, ranks=4, side_by_side=False,
                                       nice=10)
        self.assertIn('nice -n 10 mpirun -np 4 $LMP', mac)
        self.assertNotIn(" &\n", mac)
        self.assertLess(mac.index("sio2_1e12_strong.build.log"), mac.index("sio2_1e12_weak.build.log"))
        self.assertIn("for NP in 24 48 96 192", (self.root / "sd" / "throughput.sh").read_text())
        self.assertIn("run             ${nsteps}", (self.root / "sd" / "throughput" / "bench.in").read_text())
        compile((self.root / "sd" / "run_kappa.py").read_text(), "run_kappa.py", "exec")
        est = self.man["estimate"]
        self.assertGreater(est["wall_hours"], est["other_lane_hours"])     # Si/Cu sets it
        self.assertAlmostEqual(est["cost_usd"], est["wall_hours"] * self.m.PRICE_PER_HOUR, delta=5)
        self.assertIn("np=48 slots=4", (self.root / "RUN.md").read_text())

    def test_refuses_a_used_folder(self):
        (self.root / "jobs.json").write_text("{}")
        try:
            with self.assertRaises(SystemExit):
                self.m.main([str(self.root), "--potentials", str(self.root)])
        finally:
            (self.root / "jobs.json").unlink()


class MacSet(unittest.TestCase):
    def test_writes_the_mac_jobs(self):
        p = REPO / "scripts" / "prepare_mac.py"
        sp = importlib.util.spec_from_file_location("prepare_mac", p)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        with tempfile.TemporaryDirectory() as d:
            pot = Path(d) / "pot"
            pot.mkdir()
            for f in ("SiCGe.tersoff", "AlO.eam.alloy", "AlO.streitz"):
                (pot / f).write_text("# placeholder\n")
            root = Path(d) / "mac"
            with contextlib.redirect_stdout(io.StringIO()):
                m.main([str(root), "--potentials", str(pot)])
            man = json.loads((root / "manifest.json").read_text())
            names = [j["name"] for j in man["jobs"]]
            self.assertEqual(names[:2], ["sb/r07b_64nm", "sd/r00_equil"])
            self.assertEqual(sum(n.startswith("contamination/") for n in names), 5)
            self.assertEqual(sum(n.startswith("oxide/") for n in names), 3)
            for n in names:
                self.assertEqual(validate_deck((root / n / "nemd.in").read_text()), [], n)
            sc = (root / "sc" / "build_sio2.sh").read_text()
            self.assertIn("nice -n 10 mpirun -np 4 $LMP", sc)
            self.assertIn("nice=10", (root / "RUN.md").read_text())


if __name__ == "__main__":
    unittest.main()
