"""Write the Mac job set (Aria, 26 Dec): S-C, S-E, S-F, the 64 nm repeat, P1-12.

    python3 scripts/prepare_mac.py ~/ok_jobs/mac2 --potentials ~/lammps-openkapitza/potentials
        [--np 4] [--smoke]

Meant to run one job at a time on 4 cores at lower priority (nice 10), so the
Mac stays usable while they run. Folder layout:

  sb/r07b_64nm, sd/r00_equil      the Si/Ge repeat and the equilibration run
                                  (same decks as scripts/prepare_cloud2.py)
  contamination/<case>            S-E water and decane films (KB 56)
  oxide/<case>                    S-F native oxide on Al (KB 57)
  sc/build_sio2.sh                S-C: builds the 1e12 / 1e13 K/s Si/a-SiO2 cells one
                                  after another and registers them with the job loop

RUN.md in the folder gives the commands and the order. Times are from the
measured Mac speed (KB 51: the 16 nm base rung, 1.4 h on 5 ranks) and the
measured cost of each force field against Tersoff (water 2x, Streitz-Mintmire
20x, KB 56-57); they are rough.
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

from openkapitza.md.nemd import relax_steps                       # noqa: E402

# Core-seconds per atom-step on the M3 Pro, Tersoff: 35k atoms x ~0.76 M steps
# in 1.4 h on 5 ranks (KB 51). Other force fields by their measured cost ratio.
MAC_TERSOFF = 9.6e-7
COST_RATIO = {"tersoff": 1.0, "water": 2.0, "alkane": 1.0, "oxide": 20.0}
NICE = 10


def hours(atoms: int, steps: int, kind: str, ranks: int) -> float:
    return atoms * steps * MAC_TERSOFF * COST_RATIO[kind] / ranks / 3600


def main(argv=None) -> int:
    import prepare_cloud2 as c2
    import prepare_contamination as pc
    import prepare_oxide as po
    from openkapitza.structure import contamination, oxide

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--potentials", type=Path, required=True)
    ap.add_argument("--np", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    root, pots = a.root.expanduser(), a.potentials.expanduser()
    if (root / "jobs.json").is_file() and not a.force:
        raise SystemExit(f"{root}: jobs were already submitted from here; use another folder "
                         "or --force.")
    root.mkdir(parents=True, exist_ok=True)
    jobs = []

    def add(name, info, steps, kind, issue, note):
        h = hours(info["atoms"], steps, kind, a.np)
        jobs.append({"name": name, "atoms": int(info["atoms"]), "steps": int(steps),
                     "issue": issue, "note": note, "mac_hours": round(h, 1)})

    for name, spec, issue, note in c2.nemd_jobs():
        if name in c2.CLOUD:
            continue
        spec = c2.shorten(copy.deepcopy(spec)) if a.smoke else spec
        info = c2.write_nemd(root / name, spec, pots)
        add(name, info, info["steps"], "tersoff", issue, note)

    for name, (film, p) in pc.cases().items():
        spec = copy.deepcopy(pc.base())
        spec.spot_pressure_GPa = p
        h = pc.H_GUESS[film.kind]
        spec.imposed_flux, spec.presplit_K = h * 1e6 * pc.JUMP_K, pc.JUMP_K
        if a.smoke:
            c2.shorten(spec)
        wd = root / "contamination" / name
        if wd.exists():
            shutil.rmtree(wd)
        info = contamination.write_job(wd, spec, film, pots)
        add(f"contamination/{name}", info, pc.total_steps(spec), film.kind, "S-E", info["label"])

    for name, (ox, p, h) in po.CASES.items():
        if a.smoke:
            ox = copy.deepcopy(ox)
            ox.melt_ps, ox.quench_K_per_s = 0.2, 1e15
        spec = oxide.base_spec(length_nm=po.METAL_NM + oxide.fit_exclusion_ang(ox) / 10,
                               flux_mode="heat", imposed_flux=h * 1e6 * po.JUMP_K,
                               presplit_K=po.JUMP_K, spot_pressure_GPa=p)
        if a.smoke:
            c2.shorten(spec)
        wd = root / "oxide" / name
        if wd.exists():
            shutil.rmtree(wd)
        info = oxide.write_job(wd, spec, ox, pots)
        add(f"oxide/{name}", info, po.total_steps(spec, ox), "oxide", "S-F", info["label"])

    # S-C: built here one after another, then registered (sc/<case>/nemd)
    (root / "sc").mkdir(exist_ok=True)
    (root / "sc" / "build_sio2.sh").write_text(
        c2.build_sio2_script(root, pots, a.smoke, ranks=a.np, side_by_side=False, nice=NICE))
    atoms, q_steps, n_steps = c2.sio2_estimate()
    glass = int(atoms * 0.57)
    h_build = hours(glass, q_steps, "tersoff", a.np) * 1.1 + \
        hours(glass, q_steps // 10, "tersoff", a.np) * 1.1        # 1e12 and 1e13 glasses
    h_sc = hours(atoms, n_steps, "tersoff", a.np)

    (root / "manifest.json").write_text(json.dumps(
        {"jobs": jobs, "np": a.np, "nice": NICE, "smoke": a.smoke,
         "sc": {"build_hours": round(h_build, 1), "nemd_hours_each": round(h_sc, 1)}},
        indent=2))
    total = sum(j["mac_hours"] for j in jobs) + h_build + 3 * h_sc
    (root / "RUN.md").write_text(run_md(root, a.np, jobs, h_build, h_sc, total))
    print(f"{'job':30} {'item':5} {'atoms':>8} {'Msteps':>6} {'Mac h':>6}")
    for j in jobs:
        print(f"{j['name']:30} {j['issue']:5} {j['atoms']:8,} {j['steps'] / 1e6:6.2f} "
              f"{j['mac_hours']:6.1f}")
    print(f"{'sc build (2 glasses + joins)':30} {'S-C':5} {glass:8,} {'':>6} {h_build:6.1f}")
    print(f"{'sc runs (3)':30} {'S-C':5} {atoms:8,} {n_steps / 1e6:6.2f} {3 * h_sc:6.1f}")
    print(f"\nAbout {total:.0f} h in all on {a.np} ranks, one job at a time. Steps: {root}/RUN.md")
    return 0


def run_md(root: Path, np_: int, jobs: list, h_build: float, h_sc: float, total: float) -> str:
    rows = "\n".join(f"| {j['name']} | {j['issue']} | {j['mac_hours']:.0f} h |" for j in jobs)
    return f"""# Mac job set (S-C, S-E, S-F, 64 nm Si/Ge repeat, P1-12)

One job at a time, {np_} ranks, nice {NICE}: about {total:.0f} h in all, so spread
over several nights. The Mac must stay awake (the job runner keeps it awake
while a job runs; leave it on power).

| job | item | about |
|---|---|---|
{rows}
| sc build (two glasses, three joins) | S-C | {h_build:.0f} h |
| sc runs (three) | S-C | {3 * h_sc:.0f} h |

LMP=~/lammps-openkapitza/build/lmp. The water and oxide runs need the
MOLECULE, KSPACE, EXTRA-PAIR and QEQ packages: rebuild once with
`bash scripts/mac_setup_lammps.sh` (about 15 minutes).

1. The S-C cells, which also build the glasses (one at a time):
   cd ~/Desktop/OpenKapitza/OpenKapitza
   source .venv/bin/activate          (in every new Terminal window)
   nohup caffeinate -ims bash {root}/sc/build_sio2.sh $LMP > {root}/sc/build.log 2>&1 &
   It ends with a "registered:" line naming three sc/... jobs.
2. When step 1 has finished (so only one job uses the CPU at a time), the job
   loop, one job at a time, low priority (it queues the rest):
   python3 -m openkapitza.agent
   > jobs {root}
   > submit sc sb sd local lmp=$LMP np={np_} slots=1 nice={NICE}
   Add groups whenever you like; they queue behind the running one:
   > submit contamination local
   > submit sc local
   > submit oxide local       (the slowest: about a day each)
3. 'jobs' shows where each one is. Tell Claude when a group has finished.
"""


if __name__ == "__main__":
    raise SystemExit(main())
