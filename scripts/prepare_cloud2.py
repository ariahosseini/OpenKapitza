"""Write the second cloud batch (tracker S-A, S-B, S-C, S-D) into one folder.

    python3 scripts/prepare_cloud2.py ~/ok_cloud2 --potentials ~/lammps-openkapitza/potentials
        [--np 48] [--slots 4] [--core-rate 0.67] [--smoke]

Everything here runs on one c7a.48xlarge (192 cores), as in the first batch
(KB 50). Three kinds of work:

1. NEMD jobs for the job loop (`jobs ROOT`, `submit all local ...`):
   sa/sicu_2ns       S-A  Cu/Si MEAM, steady 1 ns, production 2.5 ns (KB 50: the
                          25 Dec run was still drifting; >= 2 ns asked)
   sb/r07b_64nm      S-B  64 nm per side again, relaxation 2x longer (the 25 Dec run
                          carried NEMD_RELAX_UNSETTLED), second seed
   sb/r08_128nm      S-B  128 nm per side: the next point on the length axis,
                          steady 1.6 ns (diffusive time grows as L^2, KB 24)
   sd/r00_equil      S-D  P1-12: the 16 nm base rung with a short steady stage and
                          2 ns of production in 40 frames, so the per-frame jump
                          shows how long the cell takes to settle
   sc/...            S-C  added by build_sio2.sh once the glasses exist (below)

2. sc/build_sio2.sh (S-C, P2-2/3/5/6): melt-quench the a-SiO2 at 1e12 K/s
   (and 1e13 K/s for the rate comparison), join it to Si(100) with strong and
   weak bonding, 8 nm per side, and write the NEMD folders. Runs the three
   builds side by side, then registers them with the job loop.

3. sd/throughput.sh (P1-11) and sd/run_kappa.py (P5-1): the same short Si/Ge
   deck at 24/48/96/192 ranks, and SW-Si k at 500 K over 22-174 nm.

RUN.md in the folder gives the order and the commands. The plan (manifest
plus the printed table) carries the time and cost estimate, which rates measured on the 25 Dec machine (KB 50 logs); --core-rate rescales.
--smoke cuts every stage to a few hundred steps for a first check on the
machine.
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

from openkapitza.md.campaign import _atoms, _steps                   # noqa: E402
from openkapitza.md.nemd import build_input_deck, validate_deck      # noqa: E402
from openkapitza.schema import FlagSet                               # noqa: E402

PRICE_PER_HOUR = 10.0      # USD, c7a.48xlarge on-demand, Ohio (KB 50: ~$230 for 23 h)
# Core-seconds per atom-step MEASURED on that machine on 25 Dec (48 ranks, the
# logs of KB 50): MEAM sicu_pp 2.9e-5 (production) / 3.7e-5 (steady), Tersoff
# r07 3.0e-6, incoherent 2.4e-6. The cost model was 1.5-2x optimistic for MEAM.
RATE = {"meam": 3.3e-5, "tersoff": 3.0e-6, "sw": 2.7e-6}
EFFICIENCY = {48: 1.0, 96: 0.85, 192: 0.75, 32: 1.0}
BIG_RANKS = 96             # the Si/Cu run takes half the machine (two slots)
SMOKE = dict(relax_steps=200, equilibrate_steps=300, steady_steps=300,
             production_steps=400)

# S-C: (case, quench rate K/s, bonding, glass reused from case)
SIO2 = [("sio2_1e12_strong", 1e12, "strong", None),
        ("sio2_1e12_weak", 1e12, "weak", "sio2_1e12_strong"),
        ("sio2_1e13_strong", 1e13, "strong", None)]
SIO2_BULK_NM, SIO2_CELLS = 8.0, 5
SIO2_STEADY_PS, SIO2_PRODUCTION_PS = 200.0, 1000.0
SIO2_RANKS = 32            # one build each, side by side (3 x 32 of the 192 cores)

THROUGHPUT_RANKS = (24, 48, 96, 192)
KAPPA_LENGTHS = (40, 80, 160, 320)   # unit cells: 21.7 / 43 / 87 / 174 nm


def nemd_jobs() -> list[tuple[str, object, str, str]]:
    """(name, spec, tracker item, note) for the job loop."""
    from plan_campaign import PRESETS, base_spec
    from prepare_cloud import _heavy
    heavy = {n: s for n, s, _, _ in _heavy()}
    out = []

    s = copy.deepcopy(heavy["sicu_pp"])
    s.steady_steps, s.production_steps, s.profile_frames = 1_000_000, 2_500_000, 10
    out.append(("sa/sicu_2ns", s, "S-A",
                f"steady 1 ns, production 2.5 ns in 10 frames, {BIG_RANKS} ranks"))

    r07 = heavy["r07_rerun"]
    s = copy.deepcopy(r07)
    s.relax_steps, s.seed = 2 * r07.relax_steps, r07.seed + 1
    out.append(("sb/r07b_64nm", s, "S-B", "64 nm, relaxation 2x, seed 2"))

    s = copy.deepcopy(r07)
    g = s.geometry
    s.geometry = type(g)(**{**g.__dict__, "bulk_a_length": 2 * g.bulk_a_length,
                            "bulk_b_length": 2 * g.bulk_b_length})
    s.relax_steps = 2 * r07.relax_steps
    s.steady_steps, s.production_steps = 1_600_000, 1_000_000
    out.append(("sb/r08_128nm", s, "S-B", "128 nm per side, steady 1.6 ns"))

    s = base_spec(PRESETS["sige"])
    s.steady_steps, s.production_steps, s.profile_frames = 20_000, 2_000_000, 40
    out.append(("sd/r00_equil", s, "S-D", "16 nm, 2 ns production in 40 frames (P1-12)"))
    return out


def shorten(spec):
    for k, v in SMOKE.items():
        setattr(spec, k, v)
    spec.relax_scale_with_length = False
    spec.profile_every, spec.profile_frames = 10, 4
    return spec


def write_nemd(wd: Path, spec, pots: Path) -> dict:
    from openkapitza.md.campaign import write_spec
    deck = build_input_deck(spec)
    problems = validate_deck(deck)
    if problems:
        raise SystemExit(f"{wd}: {problems}")
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "nemd.in").write_text(deck)
    write_spec(wd, spec, "nemd")
    for f in (spec.pair_file, *spec.extra_files):
        shutil.copy(pots / f, wd / f)
    return {"atoms": int(_atoms(spec)), "steps": int(_steps(spec)), "pair_style": spec.pair_style}


def sio2_estimate() -> tuple[int, int, int]:
    """(glass atoms, quench steps at 1e12 K/s, NEMD steps) for one S-C case."""
    width = SIO2_CELLS * 5.4321
    length = SIO2_BULK_NM * 10 + 18.0              # bulk + reservoir + wall, A
    glass = int(width * width * length * 0.0662)   # 2.2 g/cm^3 -> 0.0662 atoms/A^3
    si = int(width * width * length * 0.0500)
    quench = int((5700.0 / 1e12) * 1e12 * 2000) + 70_000 * 2   # 5.7 ns + melt/anneal at 0.5 fs
    nemd = 100_000 + 200_000 + int(SIO2_STEADY_PS * 2000) + int(SIO2_PRODUCTION_PS * 2000)
    return glass + si, quench, nemd


def build_sio2_script(root: Path, pots: Path, smoke: bool) -> str:
    lines = ["#!/usr/bin/env bash",
             "# S-C: build the Si/a-SiO2 cells on this machine, then register them.",
             "# Usage: bash sc/build_sio2.sh ~/lammps-openkapitza/build/lmp",
             "set -euo pipefail",
             'LMP="${1:?path to lmp}"',
             f'REPO="{REPO}"',
             f'ROOT="{root}"',
             f'POT="{pots}"',
             'cd "$ROOT/sc"']
    rate_scale = 100.0 if smoke else 1.0
    extra = " --production-ps 1 --steady-ps 1" if smoke else \
        f" --production-ps {SIO2_PRODUCTION_PS:g} --steady-ps {SIO2_STEADY_PS:g}"
    first = [c for c in SIO2 if c[3] is None]
    second = [c for c in SIO2 if c[3] is not None]
    for group in (first, second):
        for name, rate, bond, reuse in group:
            glass = f" --glass {reuse}/quench/glass.data" if reuse else ""
            lines.append(
                f'python3 "$REPO/scripts/build_si_sio2.py" --lmp "mpirun -np {SIO2_RANKS} '
                f'--bind-to none $LMP" --potentials "$POT" '
                f'--out {name} --quench-rate {rate * rate_scale:g} --bonding {bond} '
                f'--bulk-nm {SIO2_BULK_NM:g} --cells {SIO2_CELLS}{glass}{extra} '
                f'--timeout-h 30 > {name}.build.log 2>&1 &')
        lines.append("wait")
    # --bind-to none: side-by-side mpiruns otherwise all bind from core 0
    # (KB 42, "four things"); the job loop does the same with slots > 1.
    text = "\n".join(lines) + "\n"
    text += (
        "# Register the three NEMD folders with the job loop.\n"
        'python3 - "$ROOT" <<\'EOF\'\n'
        "import json, sys\n"
        "from pathlib import Path\n"
        "root = Path(sys.argv[1]); man = root / 'manifest.json'\n"
        "data = json.loads(man.read_text())\n"
        f"names = {[n for n, *_ in SIO2]!r}\n"
        "have = {j['name'] for j in data['jobs']}\n"
        "for n in names:\n"
        "    name = f'sc/{n}/nemd'      # the job loop's folder is ROOT/<name>\n"
        "    if (root / name / 'nemd.in').is_file() and name not in have:\n"
        "        data['jobs'].append({'name': name, 'issue': 'S-C'})\n"
        "man.write_text(json.dumps(data, indent=2))\n"
        "print('registered:', [j['name'] for j in data['jobs'] if j['name'].startswith('sc/')])\n"
        "EOF\n")
    return text


def throughput_script(smoke: bool) -> str:
    steps = 200 if smoke else 5000
    return "\n".join([
        "#!/usr/bin/env bash",
        "# P1-11: the same Si/Ge deck at several rank counts; Performance lines to a table.",
        "# Usage: bash sd/throughput.sh ~/lammps-openkapitza/build/lmp   (machine otherwise idle)",
        "set -euo pipefail",
        'LMP="${1:?path to lmp}"',
        'cd "$(dirname "$0")/throughput"',
        f"for NP in {' '.join(map(str, THROUGHPUT_RANKS))}; do",
        f'  mpirun -np $NP --bind-to core $LMP -in bench.in -var nsteps {steps} '
        '-log log.np$NP > /dev/null',
        '  echo "np $NP $(grep -m1 "atom-step/s" log.np$NP)"',
        "done | tee throughput.txt", ""])


def throughput_deck(spec) -> str:
    """The base rung's structure and potential, then a plain NVE run of nsteps."""
    deck = build_input_deck(spec)
    head = deck.split("# ---- regions")[0]
    return (head + "velocity        all create 300.0 4928 mom yes rot yes dist gaussian\n"
            "fix             nve all nve\nthermo          1000\nrun             100\n"
            "run             ${nsteps}\n")


KAPPA_SCRIPT = '''"""P5-1: SW-Si bulk k at 500 K over {lengths} unit cells, 1/L extrapolation.

    python3 sd/run_kappa.py "mpirun -np 48 --bind-to core ~/lammps-openkapitza/build/lmp" POTENTIALS

Writes sd/kappa_result.json after EACH length, so a stopped run keeps what it
finished. Target (P5-1): 93 +/- 18 W/mK.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, "{repo}")
from openkapitza.md.conductivity import KappaSpec, extrapolate, run_length
from openkapitza.md.elastic import CubicSpec
from openkapitza.schema import FlagSet

lmp, pots = sys.argv[1], Path(sys.argv[2]).expanduser()
si = CubicSpec("Si", "diamond", 5.431, 28.0855, "sw", "Si.sw", "Si", "Si")
base = dict(solid=si, temperature=500.0, cross_cells=6, steady_ps={steady},
            production_ps={prod}, theta_debye=645.0)
flags, points, out = FlagSet(), [], {{}}
path = Path(__file__).with_name("kappa_result.json")
for n in {lengths}:
    points.append(run_length(lmp, KappaSpec(**base, length_cells=n), pots, flags,
                             timeout=12 * 3600))
    out["points"] = [{{"k": p.k, "stderr": p.stderr, "length_nm": p.length / 10}} for p in points]
    if len(points) >= 2:
        try:
            r = extrapolate(points, flags, label="Si (SW)")
            out.update(k_inf=r.k_inf, stderr=r.stderr, extrapolation_ratio=r.extrapolation_ratio)
        except ValueError as e:          # too few or too noisy lengths yet
            out.update(k_inf=None, extrapolation_error=str(e))
    out["flags"] = [str(f) for f in flags]
    path.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
'''


def kappa_estimate() -> tuple[int, int]:
    """(atom-steps, largest atoms) for the kappa set."""
    total, big = 0, 0
    for n in KAPPA_LENGTHS:
        atoms = 8 * 36 * n
        steps = int((20 + 20 + 500 + 1000) * 1000)
        total += atoms * steps
        big = max(big, atoms)
    return total, big


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--potentials", type=Path, required=True)
    ap.add_argument("--np", type=int, default=48)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--core-rate", type=float, default=1.0,
                    help="speed against the 25 Dec machine (measure with the smoke run)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    root, pots = a.root.expanduser(), a.potentials.expanduser()
    if (root / "jobs.json").is_file() and not a.force:
        raise SystemExit(f"{root}: jobs were already submitted from here; use another folder "
                         "or --force.")
    root.mkdir(parents=True, exist_ok=True)
    flags = FlagSet()
    entries, plan = [], []

    def hours(atoms, steps, style, cores):
        """Wall hours from the measured rates; --core-rate rescales (1 = 25 Dec speed)."""
        eff = EFFICIENCY.get(cores, 0.85)
        return atoms * steps * RATE[style] / (cores * eff) / 3600 / a.core_rate

    for name, spec, issue, note in nemd_jobs():
        spec = shorten(copy.deepcopy(spec)) if a.smoke else spec
        e = write_nemd(root / name, spec, pots)
        ranks = BIG_RANKS if name == "sa/sicu_2ns" else a.np
        if ranks != a.np:
            e["ranks"] = ranks
        e.update(name=name, issue=issue, note=note, cores=ranks,
                 wall_hours=round(hours(e["atoms"], e["steps"], e["pair_style"], ranks), 2))
        entries.append(e)

    # S-C builds and their NEMD runs
    (root / "sc").mkdir(exist_ok=True)
    (root / "sc" / "build_sio2.sh").write_text(build_sio2_script(root, pots, a.smoke))
    atoms, q_steps, n_steps = sio2_estimate()
    glass_atoms = int(atoms * 0.57)
    h_quench = hours(glass_atoms, q_steps, "tersoff", SIO2_RANKS)
    h_sio2 = hours(atoms, n_steps, "tersoff", a.np)
    plan.append(("S-C glass quench 1e12 K/s (two glasses side by side, 32 ranks each)",
                 round(h_quench, 1)))

    # S-D throughput and kappa
    from plan_campaign import PRESETS, base_spec
    tdir = root / "sd" / "throughput"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "bench.in").write_text(throughput_deck(base_spec(PRESETS["sige"])))
    shutil.copy(pots / "SiCGe.tersoff", tdir / "SiCGe.tersoff")
    (root / "sd" / "throughput.sh").write_text(throughput_script(a.smoke))
    lengths = (4, 8) if a.smoke else KAPPA_LENGTHS
    (root / "sd" / "run_kappa.py").write_text(KAPPA_SCRIPT.format(
        lengths=lengths, repo=REPO, steady=5 if a.smoke else 500, prod=5 if a.smoke else 1000))
    k_atom_steps, _ = kappa_estimate()
    h_kappa = k_atom_steps * RATE["sw"] / 48 / 3600 / a.core_rate
    plan.append(("S-D throughput (machine idle, 4 short runs)", 0.3))

    entries.sort(key=lambda e: -e["wall_hours"])
    # Two lanes of 96 cores: the Si/Cu run holds one for its whole length; the
    # other takes throughput (idle machine, first), the S-C glass builds, then
    # every other job two at a time at 48 ranks, the S-C runs and bulk k.
    big = sum(e["wall_hours"] for e in entries if e.get("ranks"))
    rest = [e["wall_hours"] for e in entries if not e.get("ranks")] + \
        [h_sio2] * len(SIO2) + [h_kappa]
    lane = h_quench + sum(rest) / 2                     # two 48-rank jobs side by side
    wall = 0.3 + max(big, lane)
    cost = wall * PRICE_PER_HOUR
    (root / "manifest.json").write_text(json.dumps(
        {"jobs": entries, "np": a.np, "slots": a.slots, "smoke": a.smoke,
         "core_rate": a.core_rate, "estimate": {"si_cu_hours": round(big, 1),
             "other_lane_hours": round(lane, 1),
             "wall_hours": round(wall, 1), "cost_usd": round(cost),
             "sc_quench_hours": round(h_quench, 1), "sc_nemd_hours_each": round(h_sio2, 1),
             "kappa_hours": round(h_kappa, 1)},
         "flags": [str(f) for f in flags]}, indent=2))
    (root / "RUN.md").write_text(run_md(root, a, wall, cost))
    print(f"{'job':26} {'item':5} {'atoms':>8} {'Msteps':>6} {'hours':>6}  note")
    for e in entries:
        print(f"{e['name']:26} {e['issue']:5} {e['atoms']:8,} {e['steps'] / 1e6:6.2f} "
              f"{e['wall_hours']:6.1f}  {e['note']}")
    for n, *_ in SIO2:
        print(f"{'sc/' + n:26} {'S-C':5} {atoms:8,} {n_steps / 1e6:6.2f} {h_sio2:6.1f}  "
              "after its glass is built")
    print(f"{'sd/kappa':26} {'S-D':5} {'':>8} {'':>6} {h_kappa:6.1f}  4 lengths, 48 ranks")
    for what, h in plan:
        print(f"  + {what}: ~{h} h")
    print(f"\nAbout {wall:.0f} h on one c7a.48xlarge, about ${cost:.0f} "
          f"(rates measured on the 25 Dec machine, x{a.core_rate:g}); Si/Cu sets the length "
          f"({big:.0f} h on {BIG_RANKS} ranks), the rest fits beside it ({lane:.0f} h). "
          f"Steps: {root / 'RUN.md'}")
    return 0


def run_md(root: Path, a, wall: float, cost: float) -> str:
    return f"""# Second cloud batch (S-A, S-B, S-C, S-D)

Estimate: about {wall:.0f} h on one c7a.48xlarge, about ${cost:.0f}. Set the AWS spend
limit before launching.

Run from the repository folder on the machine, with LMP=~/lammps-openkapitza/build/lmp.
The LAMMPS build needs MANYBODY, MEAM, EXTRA-FIX (as for the first batch).

1. Throughput, while the machine is idle (about 20 min):
   bash {root}/sd/throughput.sh $LMP
2. Start the S-C builds (three 32-rank builds, about half the machine):
   nohup bash {root}/sc/build_sio2.sh $LMP > {root}/sc/build.log 2>&1 &
3. Start the job loop beside them with two slots, so only Si/Cu runs for now:
   python3 -m openkapitza.agent
   > jobs {root}
   > submit all local lmp=$LMP np={a.np} slots=2
   Si/Cu runs on {BIG_RANKS} ranks and counts as two slots, so it starts alone and
   the rest queue until step 4.
4. When build_sio2.sh has finished (sc/build.log says "registered"), raise the loop
   to {a.slots} slots (Si/Cu keeps two) and submit the S-C jobs:
   > jobs {root}
   > submit sc local slots={a.slots}
5. Bulk k last, once only Si/Cu and at most one other job are still running:
   nohup python3 {root}/sd/run_kappa.py "mpirun -np 48 --bind-to core $LMP" ~/lammps-openkapitza/potentials > {root}/sd/kappa.log 2>&1 &
6. Copy {root} home, then terminate the instance.
"""


if __name__ == "__main__":
    raise SystemExit(main())
