"""The longer Si/SiO2 runs at the energy-conserving time step (scripts/prepare_sio2_long.py)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import prepare_sio2_long as psl                                   # noqa: E402
from build_si_sio2 import geometry, nemd_spec                     # noqa: E402
from openkapitza.md.campaign import read_spec, write_spec         # noqa: E402


class LongRuns(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        for case in ("sio2_1e12_strong", "sio2_1e12_weak"):
            wd = self.root / "sc" / case / "nemd"
            wd.mkdir(parents=True)
            (wd / "interface.data").write_text("cell\n\n8506 atoms\n")
            (wd / "SiO.tersoff").write_text("x\n")
            write_spec(wd, nemd_spec(geometry(8.0, 5), 1000, 200, timestep_fs=0.5), "nemd",
                       quench_rate=1e12)
        (self.root / "manifest.json").write_text(json.dumps(
            {"np": 4, "jobs": [{"name": "sb/r07b_64nm"}]}))

    def test_same_cell_shorter_step_same_times(self):
        self.assertEqual(psl.main([str(self.root)]), 0)
        wd = self.root / "sc" / "sio2_1e12_weak" / "long"
        spec, kind, extra = read_spec(wd)
        self.assertEqual((spec.timestep_fs, kind, extra["quench_rate"]), (0.25, "nemd", 1e12))
        self.assertEqual(spec.production_steps * spec.timestep_fs, 4000e3)
        self.assertEqual(spec.steady_steps * spec.timestep_fs, 200e3)
        deck = (wd / "nemd.in").read_text()
        self.assertIn("timestep        0.000250", deck)
        self.assertIn("run             16000000", deck)
        old, _, _ = read_spec(wd.parent / "nemd")
        self.assertEqual(old.geometry, spec.geometry)
        man = json.loads((self.root / "manifest.json").read_text())
        self.assertEqual(man["np"], 4)
        self.assertEqual([j["name"] for j in man["jobs"]],
                         ["sb/r07b_64nm", "sc/sio2_1e12_strong/long", "sc/sio2_1e12_weak/long"])

    def test_a_started_case_is_not_overwritten(self):
        psl.main([str(self.root)])
        (self.root / "sc" / "sio2_1e12_weak" / "long" / "log.lammps").write_text("x")
        with self.assertRaises(SystemExit):
            psl.main([str(self.root)])
        self.assertEqual(psl.main([str(self.root), "--only", "sio2_1e12_strong"]), 0)


if __name__ == "__main__":
    unittest.main()
