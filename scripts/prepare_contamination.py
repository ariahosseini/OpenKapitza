"""Write the contamination-film sweep (tracker S-7 / D-4; KB 56) as jobs.

    python3 scripts/prepare_contamination.py ~/ok_jobs --potentials ~/lammps-openkapitza/potentials

Writes ROOT/contamination/<case>/ (nemd.in, interface.data, spec.json, the
potential file) and adds the cases to ROOT/manifest.json as
contamination/<case>, so the agent's job loop sees them ('jobs ROOT', then
'submit contamination local').

Same Si/Ge column and imposed-flux drive as scripts/prepare_nonbonded.py, so
the dry LJ contact there (lj1_p0, lj1_p1) is the reference these films are
compared with. Needs a LAMMPS with MOLECULE, RIGID and EXTRA-PAIR (for
lj/cut/coul/dsf); without EXTRA-PAIR, pass --coulomb cut.

Cases:
  water{3,6,10}A_p0      SPC/E film at liquid density, gap held by the walls
  water6A_p1             the 6 A film under 1 GPa (piston; the film cannot escape
                         sideways in a periodic cell, so this is a confined film)
  decane6A_p0            TraPPE-UA n-decane film

The solid faces start (2x1) dimerised (KB 45, 56). Cases that already have a
log.lammps are not overwritten without --force.

Water cells cost about 2x a dry cell per step (long-range Coulomb cut-off).
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from openkapitza.structure.contamination import FilmSpec, write_job   # noqa: E402
from prepare_nonbonded import JUMP_K, base, total_steps               # noqa: E402

# h guesses (MW/m^2K), measured 27-29 Dec 2026 (KB 61): 14-15 for every film at
# zero load, 43 for water at 1 GPa. They set the flux and the starting split; a
# guess three times too high left the zero-load jumps still rising after 1 ns.
H_ZERO_LOAD, H_LOADED = 15.0, 43.0


def h_guess(pressure_GPa) -> float:
    return H_LOADED if pressure_GPa else H_ZERO_LOAD

def cases():
    out = {}
    for t in (3.0, 6.0, 10.0):
        out[f"water{t:g}A_p0"] = (FilmSpec(kind="water", thickness_ang=t), None)
    out["water6A_p1"] = (FilmSpec(kind="water", thickness_ang=6.0), 1.0)
    out["decane6A_p0"] = (FilmSpec(kind="alkane", thickness_ang=6.0, chain_length=10), None)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="job root holding manifest.json (e.g. ~/ok_jobs)")
    ap.add_argument("--potentials", type=Path, required=True)
    ap.add_argument("--only", nargs="*", help="case names to write (default: all)")
    ap.add_argument("--coulomb", choices=("dsf", "cut"), default="dsf")
    ap.add_argument("--force", action="store_true", help="overwrite cases that have already run")
    a = ap.parse_args(argv)
    root = a.root.expanduser()
    out = root / "contamination"
    wanted = [n for n in cases() if not a.only or n in a.only]
    ran = [n for n in wanted if (out / n / "log.lammps").exists()]
    if ran and not a.force:
        raise SystemExit(f"already started: {', '.join(ran)}; --only the others, or --force "
                         "to delete their output and write them again.")
    jobs = []
    for name, (film, p) in cases().items():
        if a.only and name not in a.only:
            continue
        film.coulomb = a.coulomb
        spec = copy.deepcopy(base())
        spec.spot_pressure_GPa = p
        h = h_guess(p)
        spec.imposed_flux = h * 1e6 * JUMP_K
        spec.presplit_K = JUMP_K
        wd = out / name
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True)
        info = write_job(wd, spec, film, a.potentials.expanduser())
        jobs.append({"name": f"contamination/{name}", "atoms": int(info["atoms"]),
                     "steps": total_steps(spec), "flux_mode": spec.flux_mode,
                     "imposed_flux_W_m2": spec.imposed_flux, "h_guess_MW": h,
                     "film": info["label"]})
        print(f"{name:14} {info['atoms']:7,} atoms  {info['molecules']:4} molecules  "
              f"q = {spec.imposed_flux:.3g} W/m^2 (h guess {h:.0f} MW/m^2K)")
    man = root / "manifest.json"
    data = json.loads(man.read_text()) if man.is_file() else {"jobs": []}
    names = {j["name"] for j in jobs}
    data["jobs"] = [j for j in data.get("jobs", []) if j["name"] not in names] + jobs
    man.write_text(json.dumps(data, indent=2))
    print(f"\n{len(jobs)} jobs under {out}; added to {man}. In the agent: jobs {root}, "
          f"then submit contamination local")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
