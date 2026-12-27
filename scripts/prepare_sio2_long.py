"""Rewrite the built Si/a-SiO2 NEMD runs with a shorter time step and more production.

    python3 scripts/prepare_sio2_long.py ~/ok_jobs/mac2 [--production-ps 4000] [--only sio2_1e12_weak]

Reads ROOT/sc/<case>/nemd (written by build_si_sio2.py: interface.data, SiO.tersoff,
spec.json), writes ROOT/sc/<case>/long with the same cell and a new deck, and adds
sc/<case>/long to ROOT/manifest.json. Nothing is quenched or joined again, and the
first runs stay where they are. Then, in the agent: 'jobs ROOT' and
'submit sc/sio2_1e12_strong/long ... local'.

Why (KB 58): at 0.5 fs the glass gains energy, so the reservoirs disagree by up to a
third; and 1 ns leaves ~40 % error on a strongly bonded interface.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from build_si_sio2 import TIMESTEP_FS, nemd_spec                  # noqa: E402
from openkapitza.md.campaign import read_spec, write_spec         # noqa: E402
from openkapitza.md.nemd import build_input_deck, relax_steps     # noqa: E402

MAC_S_PER_STEP = 1.83e-3        # measured 27 Dec: 8.5k atoms, 4 ranks, M3 Pro


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--production-ps", type=float, default=4000.0)
    ap.add_argument("--steady-ps", type=float, default=200.0)
    ap.add_argument("--timestep-fs", type=float, default=TIMESTEP_FS)
    ap.add_argument("--only", nargs="*", help="case names (default: every built case)")
    ap.add_argument("--force", action="store_true", help="overwrite cases that have already run")
    a = ap.parse_args(argv)
    root = a.root.expanduser()
    built = sorted(p.parent for p in (root / "sc").glob("*/nemd")
                   if (p / "interface.data").is_file() and (p / "spec.json").is_file())
    if a.only:
        built = [p for p in built if p.name in a.only]
    if not built:
        raise SystemExit(f"no built Si/SiO2 cells under {root}/sc (run sc/build_sio2.sh first)")
    ran = [p.name for p in built if (p / "long" / "log.lammps").exists()]
    if ran and not a.force:
        raise SystemExit(f"already started: {', '.join(ran)}; --only the others, or --force "
                         "to delete their output and write them again.")
    jobs, total = [], 0.0
    for case in built:
        old, _, extra = read_spec(case / "nemd")
        spec = nemd_spec(old.geometry, a.production_ps, a.steady_ps, a.timestep_fs)
        wd = case / "long"
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir()
        for f in ("interface.data", "SiO.tersoff"):
            shutil.copy(case / "nemd" / f, wd / f)
        (wd / "nemd.in").write_text(build_input_deck(spec))
        write_spec(wd, spec, "nemd", **extra)
        atoms = int(next(ln.split()[0] for ln in (wd / "interface.data").read_text().splitlines()
                         if ln.strip().endswith("atoms")))
        steps = relax_steps(spec) + spec.equilibrate_steps + spec.steady_steps + \
            spec.production_steps
        h = steps * MAC_S_PER_STEP * atoms / 8506 / 3600
        total += h
        jobs.append({"name": f"sc/{case.name}/long", "issue": "S-C", "atoms": atoms,
                     "steps": steps, "mac_hours": round(h, 1)})
        print(f"sc/{case.name}/long   {atoms:,} atoms  {steps / 1e6:.1f} M steps of "
              f"{a.timestep_fs:g} fs  ~{h:.1f} h on the Mac")
    man = root / "manifest.json"
    data = json.loads(man.read_text()) if man.is_file() else {"jobs": []}
    names = {j["name"] for j in jobs}
    data["jobs"] = [j for j in data["jobs"] if j["name"] not in names] + jobs
    man.write_text(json.dumps(data, indent=2))
    print(f"\n{len(jobs)} jobs added to {man}, about {total:.0f} h on the Mac.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
