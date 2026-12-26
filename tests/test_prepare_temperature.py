"""The S-11 temperature job set: only the mean temperature (and one seed) changes."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import prepare_temperature as P          # noqa: E402
from plan_campaign import PRESETS, base_spec  # noqa: E402
from openkapitza.md.nemd import build_input_deck  # noqa: E402


class TemperatureJobs(unittest.TestCase):
    def test_writes_three_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            pots = Path(d) / "pots"
            pots.mkdir()
            (pots / base_spec(PRESETS["sige"]).pair_file).write_text("")
            P.main([str(Path(d) / "jobs"), "--potentials", str(pots)])
            man = json.loads((Path(d) / "jobs" / "manifest.json").read_text())
            self.assertEqual(sorted(j["name"] for j in man["jobs"]),
                             ["temperature/t350", "temperature/t400", "temperature/t400_s2"])
            deck = (Path(d) / "jobs/temperature/t400/nemd.in").read_text()
            self.assertIn("langevin 420.00 420.00", deck)
            self.assertIn("langevin 380.00 380.00", deck)

    def test_only_temperature_differs_from_the_base_cell(self):
        base = build_input_deck(base_spec(PRESETS["sige"])).splitlines()
        hot = build_input_deck(P.spec_for("t400")).splitlines()
        self.assertEqual(len(base), len(hot))
        changed = [b for b, h in zip(base, hot) if b != h]
        self.assertTrue(all(("temp" in b or "langevin" in b or "velocity" in b) for b in changed))


if __name__ == "__main__":
    unittest.main()
