"""Write the Si/Ge temperature jobs (open issue S-11): the campaign's base cell at 350 and 400 K.

    python3 scripts/prepare_temperature.py ~/ok_jobs --potentials ~/lammps-openkapitza/potentials

The base cell (16 nm per side, 4.3 nm, Tersoff, Langevin 0.1 ps; r00 = 483 +/- 20
MW/m^2K at 300 K) with only the mean temperature changed, plus a second seed at
400 K so the 400 K value carries a seed-to-seed spread. The reservoir split is the
same 40 K. The NPT relax stage expands the lattice to the new temperature. Writes
ROOT/temperature/<case>/ and adds them to ROOT/manifest.json; in the agent:
'jobs ROOT', 'submit temperature local np=5 slots=1' (one at a time on a laptop).
Expect ~1.5-3 h each on an M3 Pro (np = 5).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from openkapitza.md.campaign import write_spec                 # noqa: E402
from openkapitza.md.nemd import build_input_deck, relax_steps, validate_deck  # noqa: E402

CASES = {"t400": dict(temperature=400.0),
         "t400_s2": dict(temperature=400.0, seed=54321),
         "t350": dict(temperature=350.0)}


def spec_for(case: str):
    from plan_campaign import PRESETS, base_spec
    s = base_spec(PRESETS["sige"])
    for k, v in CASES[case].items():
        setattr(s, k, v)
    return s


def write_case(wd: Path, name: str, pots: Path) -> dict:
    """Write one case into `wd` (replacing it); its manifest fields, without the name."""
    s = spec_for(name)
    deck = build_input_deck(s)
    problems = validate_deck(deck)
    if problems:
        raise SystemExit(f"{name}: {problems}")
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "nemd.in").write_text(deck)
    write_spec(wd, s, "nemd", note=f"Si/Ge base cell at {s.temperature:.0f} K (S-11)")
    shutil.copy(pots / s.pair_file, wd)
    steps = relax_steps(s) + s.equilibrate_steps + s.steady_steps + s.production_steps
    return {"atoms": int(s.geometry.estimate_atoms(4.99e28, 4.99e28)), "steps": steps,
            "pair_style": s.pair_style}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--potentials", type=Path, required=True)
    ap.add_argument("--only", nargs="*", help="case names (default: all)")
    a = ap.parse_args(argv)
    root = a.root.expanduser()
    jobs = []
    for name in CASES:
        if a.only and name not in a.only:
            continue
        e = write_case(root / "temperature" / name, name, a.potentials.expanduser())
        jobs.append({"name": f"temperature/{name}", **e})
        print(f"{name:8} {e['atoms']:7,} atoms  {e['steps'] / 1e6:.2f} Msteps")
    man = root / "manifest.json"
    data = json.loads(man.read_text()) if man.is_file() else {"jobs": []}
    names = {j["name"] for j in jobs}
    data["jobs"] = [j for j in data.get("jobs", []) if j["name"] not in names] + jobs
    man.write_text(json.dumps(data, indent=2))
    print(f"\n{len(jobs)} jobs under {root / 'temperature'}; in the agent: jobs {root}, "
          f"then submit temperature local np=5 slots=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
