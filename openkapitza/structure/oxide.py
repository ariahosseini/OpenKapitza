"""Native oxide on a metal at the contact: Al with an amorphous Al2O3 skin.

Open issue S-8 (knowledge base 57). Aluminium in air grows a 2-4 nm
amorphous oxide within minutes, so a pressed Al joint touches oxide to
oxide, and heat crosses metal -> oxide -> (contact) -> oxide -> metal at
every spot. This module builds that column for the NEMD deck.

Potential: Streitz-Mintmire (Phys. Rev. B 50, 11996, 1994): an EAM for
Al-Al, Al-O, O-O plus electrostatics (coul/streitz). The charges are FIXED
by default at the values charge equilibration gives alpha-alumina (Al +2.87,
O -1.91, metal 0). Variable charges (charges="qeq": fix qeq/slater, QEQ
package) conserve energy in the crystal but run away in the quenched oxide
within a few ps and atoms are lost (KB 57). It is the one classical potential in LAMMPS made for Al and alumina together, so the
metal, the oxide and the boundary between them all come from one fit.
Electrostatics by the Wolf sum (alpha 0.31 / A, 10 A cut), as in the LAMMPS
example, because z is non-periodic. Files AlO.eam.alloy and AlO.streitz ship
with LAMMPS (potentials/).

Known limits, stated rather than hidden:
- Fixed charges make alumina too stiff: C33 740 GPa against 480 with variable
  charges and 498 measured, so sound ~20 % too fast along c. Treat the oxide's
  R as an estimate. Fixed charges also leave out the metal's image charge.
- The 1994 SM fit gives amorphous alumina near 3.0-3.2 g/cm^3 and a
  reasonable alpha-Al2O3; the Al-oxide boundary energy is fitted to bulk
  phases only.
- Phonons only. In aluminium electrons carry nearly all the heat, and at a
  metal/oxide boundary the electron-phonon coupling adds a series term (S-3,
  md/electron_phonon.py) that this run does not see. The measured R is the
  phonon path through the oxide, the lower bound of the joint's R.
- The oxide is made in the deck by melting it (metal held still) and
  quenching it at `quench_K_per_s` (default 5e13 K/s, fast: open issue P2
  covers what a fast quench does to a glass).

Layout along z (Angstrom), side A below the contact plane:
  [Al metal A][oxide A t_ox] | gap | [oxide B t_ox][Al metal B]
contact="pressed": the two skins are melted apart (a soft wall at the plane
  keeps them from fusing) and then meet under the piston load: two native
  oxides pressed together, the real contact-spot case.
contact="fused": one oxide of 2 t_ox, melted as a whole: a cold-welded or
  sintered spot, the upper bound.

Atom types: 1 = Al metal A, 2 = Al metal B, 3 = Al oxide A, 4 = O oxide A,
5 = Al oxide B, 6 = O oxide B (one element map Al Al Al O Al O).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

AVOGADRO = 6.02214076e23
MASS = {"Al": 26.9815, "O": 15.9994}
A_AL = 4.05                       # fcc Al lattice of AlO.eam.alloy (A)
FCC = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
EAM_FILE = "AlO.eam.alloy"
STREITZ_FILE = "AlO.streitz"
ELEMENT_MAP = "Al Al Al O Al O"
MIN_SEP = 1.6                     # A, at build time (the melt relaxes it)
WALL_K, WALL_ANG = 20.0, 1.5       # eV/A^3; A from the plane where the separating wall starts
WOLF_ALPHA = 0.31                 # 1/A, for the pair style AND the charge solver
Q_AL, Q_O = 2.87, -2.87 * 2 / 3   # e, QEq charges in alpha-alumina with this set (KB 57)
CONTACT_ANG = 2.2                 # A, closest O-O across the plane after closing


@dataclass
class OxideSpec:
    thickness_ang: float = 20.0       # oxide skin per side (native Al: 20-40 A)
    contact: str = "pressed"          # "pressed" | "fused"
    gap_ang: float = 3.0              # build gap between the skins (pressed)
    density_g_cm3: float = 3.05       # amorphous alumina (films 2.9-3.3)
    melt_K: float = 3000.0
    melt_ps: float = 10.0
    quench_K_per_s: float = 5e13
    charges: str = "fixed"            # "fixed" | "qeq" (runs away in the glass, KB 57)
    qeq_every: int = 1                # steps between charge solves: 1, or the cell loses heat
    coul_cut_ang: float = 10.0        # Wolf cut-off (erfc(0.31*10) ~ 1e-5)
    seed: int = 23

    @property
    def label(self) -> str:
        return f"AlOx{self.thickness_ang:g}A_{self.contact}"

    @property
    def quench_ps(self) -> float:
        return (self.melt_K - 300.0) / self.quench_K_per_s * 1e12


def base_spec(length_nm: float = 8.0, cross_nm: float = 2.43, **kw):
    """An Al/Al NEMD spec (each side's bulk length includes its oxide)."""
    from ..md.nemd import NEMDGeometry, NEMDSpec
    g = NEMDGeometry(wall_thickness=1.0e-9, reservoir_thickness=2.0e-9,
                     bulk_a_length=length_nm * 1e-9, bulk_b_length=length_nm * 1e-9,
                     cross_section=cross_nm * 1e-9, bin_width=0.5e-9)
    args = dict(geometry=g, element_a="Al", element_b="Al", lattice_a=A_AL * 1e-10,
                lattice_b=A_AL * 1e-10, temperature=300.0, delta_reservoir=40.0,
                pair_style="eam/alloy", pair_file=EAM_FILE, pair_elements=("Al", "Al"),
                relax_structure=True, relax_steps=50_000, equilibrate_steps=100_000,
                steady_steps=300_000, production_steps=1_000_000, timestep_fs=0.5,
                profile_every=100, profile_frames=8)
    args.update(kw)
    return NEMDSpec(**args)


# ---------------------------------------------------------------------------
# Deck pieces
# ---------------------------------------------------------------------------

def pair_block(spec, ox: OxideSpec) -> str:
    return (
        f"pair_style      hybrid/overlay coul/streitz {ox.coul_cut_ang:g} wolf {WOLF_ALPHA:g} eam/alloy\n"
        f"pair_coeff      * * coul/streitz {STREITZ_FILE} {ELEMENT_MAP}\n"
        f"pair_coeff      * * eam/alloy {EAM_FILE} {ELEMENT_MAP}\n")


def setup_block(spec, ox: OxideSpec) -> str:
    """Charge equilibration, then melt and quench the oxide with the metal held."""
    if ox.charges not in ("fixed", "qeq"):
        raise ValueError(f"charges must be 'fixed' or 'qeq', got {ox.charges!r}")
    dt_ps = spec.timestep_fs * 1e-3
    melt = max(1, int(round(ox.melt_ps / dt_ps)))
    quench = max(1, int(round(ox.quench_ps / dt_ps)))
    mid = spec.geometry.interface_z * 1e10
    z_cold = spec.geometry.z_bulk_b_end * 1e10
    lines = [
        "# Streitz-Mintmire: EAM plus variable-charge Coulomb (Wolf sum, z is",
        "# non-periodic); one element map for all six types.",
        "neighbor        1.0 bin",
        "neigh_modify    every 1 delay 0 check yes",
        "group           gmetal type 1 2",
        "group           goxide type 3 4 5 6",
        "group           gox_a  type 3 4",
        "group           gox_b  type 5 6",
        "thermo          500",
        "thermo_style    custom step temp pe press",
        "velocity        gmetal set 0.0 0.0 0.0",
        "fix             hold gmetal setforce 0.0 0.0 0.0",
    ]
    if ox.contact == "pressed":
        lines += [
            "# A wall at the contact plane keeps the two skins apart until they are",
            "# solid, so they meet as two oxides, not as one fused melt. fix indent",
            "# pushes back however far an atom gets (22 eV at the plane itself). A",
            "# weaker wall/region let the ions' attraction pull atoms through at",
            "# 3000 K, which stops the run (KB 57).",
            f"fix             sep_a gox_a indent {WALL_K:g} plane z {mid - WALL_ANG:.4f} hi units box",
            f"fix             sep_b gox_b indent {WALL_K:g} plane z {mid + WALL_ANG:.4f} lo units box",
        ]
    lines += [
        "# The oxide starts as random points: push overlaps apart with a soft",
        "# repulsion first, or the ionic forces fling atoms out of the cell.",
        "pair_style      soft 2.0",
        "pair_coeff      * * 0.0",
        "variable        soft_a equal ramp(0.0,20.0)",
        "fix             push all adapt 1 pair soft a * * v_soft_a",
        "fix             push_nve goxide nve/limit 0.05",
        "run             2000",
        "unfix           push",
        "unfix           push_nve",
        pair_block(spec, ox).rstrip("\n"),
        "# The oxide is made with fixed charges (the values QEq gives crystalline",
        "# alumina; metal neutral): in a 3000 K melt the variable charges run away.",
        "group           goxal type 3 5",
        "group           goxo type 4 6",
        f"set             group goxal charge {Q_AL:.6f}",
        f"set             group goxo charge {Q_O:.6f}",
        "set             group gmetal charge 0.0",
        "minimize        1.0e-4 1.0e-6 1000 10000",
        "reset_timestep  0",
        "# ---- make the native oxide: melt and quench it on the still metal ----",
    ]
    lines += [
        f"velocity        goxide create {ox.melt_K:.1f} {ox.seed} mom yes rot no dist gaussian",
        "# First picosecond with a displacement cap while the melt settles.",
        f"fix             settle goxide nve/limit 0.02",
        f"fix             settle_t goxide langevin {ox.melt_K:.1f} {ox.melt_K:.1f} 0.05 {ox.seed}",
        f"run             {max(1, int(round(1.0 / dt_ps)))}",
        "unfix           settle",
        "unfix           settle_t",
        f"fix             melt goxide nvt temp {ox.melt_K:.1f} {ox.melt_K:.1f} 0.05",
        f"run             {melt}",
        "unfix           melt",
        f"# Quench {ox.melt_K:.0f} -> 300 K at {ox.quench_K_per_s:.2g} K/s ({ox.quench_ps:.1f} ps).",
        f"fix             quench goxide nvt temp {ox.melt_K:.1f} 300.0 0.05",
        f"run             {quench}",
        "unfix           quench",
    ]
    if ox.contact == "pressed":
        lines += [
            "unfix           sep_a",
            "unfix           sep_b",
            "# The quenched skins shrink away from the plane (6-10 A apart in the",
            f"# smoke test). Close the gap to {CONTACT_ANG:g} A: skin B moves the full",
            "# distance and side B's metal is stretched linearly to zero at the cold",
            "# reservoir, so the reservoir and the wall stay where the regions put",
            "# them. The piston relaxation then takes out the ~0.1 % strain.",
            "group           gside_b_all type 2 5 6",
            f"variable        close_dz equal $({CONTACT_ANG:g}-(bound(gox_b,zmin)-bound(gox_a,zmax)))",
            "variable        close_lo equal $(bound(gox_b,zmin))",
            "print           \"OPENKAPITZA_OXIDE_CLOSE dz ${close_dz}\"",
            f"displace_atoms  gside_b_all ramp z ${{close_dz}} 0.0 z ${{close_lo}} {z_cold:.4f} units box",
        ]
    if ox.charges == "qeq":
        lines += [
            "# From here the charges follow the structure (QEQ package). The solver needs",
            "# the pair style's own damping (its default is 0.20) and a solve every step;",
            "# otherwise energy is not conserved and the cell cools or heats (KB 57).",
            f"fix             qeq all qeq/slater {ox.qeq_every} {ox.coul_cut_ang:g} 1.0e-6 200 "
            f"coul/streitz alpha {WOLF_ALPHA:g} wolf",
        ]
    lines += [
        "unfix           hold",
        "velocity        all set 0.0 0.0 0.0",
        "minimize        1.0e-4 1.0e-6 1000 10000",
        "reset_timestep  0",
        "write_data      oxide_quenched.data",
        "",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Cell
# ---------------------------------------------------------------------------

def _random_oxide(L: float, z0: float, z1: float, density: float, rng,
                  avoid: np.ndarray, thickness: float) -> tuple[np.ndarray, np.ndarray]:
    """Stoichiometric Al2O3 for `density` over an L x L x `thickness` skin,
    placed with centres in z0..z1: positions and is_O."""
    unit = (2 * MASS["Al"] + 3 * MASS["O"]) / AVOGADRO           # g per Al2O3
    n_units = max(1, int(round(density * L * L * thickness * 1e-24 / unit)))
    species = np.array([0] * (2 * n_units) + [1] * (3 * n_units))
    rng.shuffle(species)
    pos = np.zeros((0, 3))
    ref = avoid[(avoid[:, 2] > z0 - 4) & (avoid[:, 2] < z1 + 4)]
    out = []
    for _ in species:
        for _try in range(2000):
            p = np.array([rng.uniform(0, L), rng.uniform(0, L), rng.uniform(z0, z1)])
            near = np.vstack([ref, pos]) if len(pos) else ref
            if len(near):
                d = near - p
                d[:, :2] -= L * np.round(d[:, :2] / L)
                if (np.einsum("ij,ij->i", d, d) < MIN_SEP ** 2).any():
                    continue
            break
        else:
            raise RuntimeError("oxide packing failed: lower the density or MIN_SEP")
        pos = np.vstack([pos, p])
        out.append(p)
    return np.array(out), species.astype(bool)


def build_data(spec, ox: OxideSpec, headroom_ang: float = 5.0) -> tuple[str, dict]:
    """LAMMPS data file (atom_style charge) and a summary."""
    if ox.contact not in ("pressed", "fused"):
        raise ValueError(f"contact must be 'pressed' or 'fused', got {ox.contact!r}")
    g = spec.geometry
    a = A_AL
    n = max(1, round(g.cross_section * 1e10 / a))
    L = n * a
    total = g.total_length * 1e10
    iz = g.interface_z * 1e10
    gap = ox.gap_ang if ox.contact == "pressed" else 0.0
    lo_a, hi_b = iz - 0.5 * gap - ox.thickness_ang, iz + 0.5 * gap + ox.thickness_ang
    wall = g.wall_thickness * 1e10 + g.reservoir_thickness * 1e10
    if lo_a < wall + 10 or hi_b > total - wall - 10:
        raise ValueError("oxide reaches the reservoirs: lengthen the bulk slabs")
    nz = int(math.ceil(total / a)) + 1
    cells = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(nz)], float)
    metal = ((cells[:, None, :] + FCC[None, :, :]).reshape(-1, 3) * a)
    metal = metal[metal[:, 2] < total - 1e-6]
    # Metal stops one (100) layer short of the oxide on each side.
    keep = (metal[:, 2] < lo_a - 0.5 * a / 2) | (metal[:, 2] > hi_b + 0.5 * a / 2)
    metal = metal[keep]
    rng = np.random.default_rng(ox.seed)
    pa, oa = _random_oxide(L, lo_a, iz - 0.5 * gap - (0.75 if gap else 0.0),
                           ox.density_g_cm3, rng, metal, ox.thickness_ang)
    pb, ob = _random_oxide(L, iz + 0.5 * gap + (0.75 if gap else 0.0), hi_b,
                           ox.density_g_cm3, rng, np.vstack([metal, pa]), ox.thickness_ang)
    metal_type = np.where(metal[:, 2] < iz, 1, 2)
    types = np.concatenate([metal_type, np.where(oa, 4, 3), np.where(ob, 6, 5)])
    # Starting charges near SM's bulk values, neutral per skin; QEq sets them.
    q_al, q_o = 1.8, -1.2
    charges = np.concatenate([np.zeros(len(metal)), np.where(oa, q_o, q_al),
                              np.where(ob, q_o, q_al)])
    pos = np.vstack([metal, pa, pb])
    zhi = total + headroom_ang
    masses = [MASS["Al"], MASS["Al"], MASS["Al"], MASS["O"], MASS["Al"], MASS["O"]]
    head = [f"OpenKapitza Al/Al with {ox.label}; oxide {lo_a:.2f}-{hi_b:.2f} A", "",
            f"{len(pos)} atoms", "6 atom types", "",
            f"0.0 {L:.6f} xlo xhi", f"0.0 {L:.6f} ylo yhi", f"0.0 {zhi:.6f} zlo zhi", "",
            "Masses", ""] + [f"{i + 1} {m}" for i, m in enumerate(masses)]
    body = ["", "Atoms # charge", ""]
    body += [f"{i + 1} {t} {qq:.4f} {x:.6f} {y:.6f} {z:.6f}"
             for i, (t, qq, (x, y, z)) in enumerate(zip(types, charges, pos))]
    n_ox = len(pa) + len(pb)
    summary = {"atoms": int(len(pos)), "metal_atoms": int(len(metal)), "oxide_atoms": int(n_ox),
               "oxide_O_fraction": round(float((oa.sum() + ob.sum()) / n_ox), 4),
               "oxide_z_ang": [round(lo_a, 3), round(hi_b, 3)], "face_ang": L,
               "box_z_ang": zhi, "label": ox.label, "quench_ps": round(ox.quench_ps, 2)}
    return "\n".join(head + body) + "\n", summary


def fit_exclusion_ang(ox: OxideSpec) -> float:
    """Distance from the contact plane to the metal on each side: the bulk fits
    stop there, so the measured R covers both skins and both boundaries."""
    return ox.thickness_ang + 0.5 * (ox.gap_ang if ox.contact == "pressed" else 0.0) + 3.0


def make_spec(base, ox: OxideSpec):
    s = replace(base, structure_mode="read_data", data_file="interface.data",
                pair_block=pair_block(base, ox), types_a=(1, 3, 4), types_b=(2, 5, 6),
                atom_style="charge", molecular_block=setup_block(base, ox),
                interface_film_ang=fit_exclusion_ang(ox), interface_tally=False,
                extra_files=tuple(base.extra_files) + (STREITZ_FILE,))
    s.extra = dict(base.extra, oxide={"thickness_ang": ox.thickness_ang, "contact": ox.contact,
                                      "density_g_cm3": ox.density_g_cm3,
                                      "quench_K_per_s": ox.quench_K_per_s,
                                      "charges": ox.charges, "qeq_every": ox.qeq_every})
    return s


def write_job(wd: Path | str, base, ox: OxideSpec, potentials: Path | str | None = None) -> dict:
    """nemd.in, interface.data, spec.json (and both potential files) in `wd`."""
    import shutil
    from ..md.campaign import write_spec
    from ..md.nemd import build_input_deck
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    spec = make_spec(base, ox)
    data, summary = build_data(spec, ox)
    (wd / "interface.data").write_text(data)
    (wd / "nemd.in").write_text(build_input_deck(spec))
    write_spec(wd, spec, "nemd", oxide=summary)
    if potentials:
        for f in (EAM_FILE, STREITZ_FILE):
            shutil.copy(Path(potentials) / f, wd / f)
    return summary
