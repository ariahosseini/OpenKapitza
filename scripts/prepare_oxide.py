"""Write the native-oxide sweep (tracker S-8 / D-5; KB 57) as jobs.

    python3 scripts/prepare_oxide.py ~/ok_jobs --potentials ~/lammps-openkapitza/potentials

Writes ROOT/oxide/<case>/ (nemd.in, interface.data, spec.json, AlO.eam.alloy,
AlO.streitz) and adds them to ROOT/manifest.json as oxide/<case>. Needs a
LAMMPS with MANYBODY, KSPACE (coul/streitz) and QEQ (fix qeq/slater).

Cases (Al/Al column, 8 nm of metal per side beyond the oxide, imposed flux,
20 K jump target):
  pressed20A_p1    two 2 nm native skins pressed at 1 GPa (the contact-spot case)
  pressed30A_p1    two 3 nm skins at 1 GPa (thickness trend)
  fused20A         one 4 nm oxide, melted as a whole (sintered spot, upper bound)

Streitz-Mintmire with charge equilibration costs about 20x a Tersoff cell
per atom-step: roughly a day per case on a laptop. A cloud machine is the
better home for these.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO)]

from openkapitza.md.nemd import relax_steps                                 # noqa: E402
from openkapitza.structure.oxide import (OxideSpec, base_spec, fit_exclusion_ang,  # noqa: E402
                                        write_job)

METAL_NM = 8.0          # metal per side left to fit, beyond the oxide

JUMP_K = 20.0
# h guesses (MW/m^2K). Hopkins et al. 2010 put a native-oxide Al/Si
# boundary near 1.8e-9 m^2K/W (~550); a pressed oxide/oxide contact is
# weaker. The measured h does not use the guess.
CASES = {
    "pressed20A_p1": (OxideSpec(thickness_ang=20.0, contact="pressed"), 1.0, 200.0),
    "pressed30A_p1": (OxideSpec(thickness_ang=30.0, contact="pressed"), 1.0, 170.0),
    "fused20A": (OxideSpec(thickness_ang=20.0, contact="fused"), None, 400.0),
}


def total_steps(spec, ox) -> int:
    dt = spec.timestep_fs * 1e-3
    prep = int((1.0 + ox.melt_ps + ox.quench_ps) / dt) + 2000
    return prep + relax_steps(spec) + spec.equilibrate_steps + spec.steady_steps + spec.production_steps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--potentials", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true", help="overwrite cases that have already run")
    a = ap.parse_args(argv)
    root = a.root.expanduser()
    out = root / "oxide"
    ran = [n for n in CASES if (not a.only or n in a.only) and (out / n / "log.lammps").exists()]
    if ran and not a.force:
        raise SystemExit(f"already started: {', '.join(ran)}; --only the others, or --force "
                         "to delete their output and write them again.")
    jobs = []
    for name, (ox, p, h) in CASES.items():
        if a.only and name not in a.only:
            continue
        spec = base_spec(length_nm=METAL_NM + fit_exclusion_ang(ox) / 10, flux_mode="heat", imposed_flux=h * 1e6 * JUMP_K, presplit_K=JUMP_K,
                         spot_pressure_GPa=p)
        wd = out / name
        if wd.exists():
            shutil.rmtree(wd)
        info = write_job(wd, spec, ox, a.potentials.expanduser())
        jobs.append({"name": f"oxide/{name}", "atoms": info["atoms"],
                     "steps": total_steps(spec, ox), "flux_mode": "heat",
                     "imposed_flux_W_m2": spec.imposed_flux, "h_guess_MW": h,
                     "oxide": info["label"]})
        print(f"{name:14} {info['atoms']:7,} atoms ({info['oxide_atoms']:,} oxide)  "
              f"q = {spec.imposed_flux:.3g} W/m^2")
    man = root / "manifest.json"
    data = json.loads(man.read_text()) if man.is_file() else {"jobs": []}
    names = {j["name"] for j in jobs}
    data["jobs"] = [j for j in data.get("jobs", []) if j["name"] not in names] + jobs
    man.write_text(json.dumps(data, indent=2))
    print(f"\n{len(jobs)} jobs under {out}; added to {man}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
