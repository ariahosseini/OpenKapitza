"""Molecular contamination at the contact: a water or hydrocarbon film between two solids.

Open issue S-7 (knowledge base 56). Surfaces assembled in air carry adsorbed
water and adventitious hydrocarbons, often 0.3-1 nm of them, and the contact
spots touch through that film rather than bonding directly. This module
builds the non-bonded column of `structure/nonbonded.py` (one diamond
lattice, side B lifted, one Tersoff per side so no cross bond forms) with a
molecular film in the gap, for the same NEMD deck.

Force fields (all published, none fitted here):

- Water: SPC/E (Berendsen, Grigera & Straatsma, J. Phys. Chem. 91, 6269,
  1987). Rigid (fix shake): r_OH = 1.0 A, HOH = 109.47 deg, q_O = -0.8476 e,
  q_H = +0.4238 e, O: sigma = 3.166 A, eps = 0.1553 kcal/mol; H has no LJ.
  Electrostatics: damped shifted force (Fennell & Gezelter, J. Chem. Phys.
  124, 234104, 2006), alpha = 0.2 / A, cut at 12 A. DSF reproduces Ewald
  energetics for water without k-space, which the non-periodic z of the
  NEMD cell would otherwise need (slab correction). `coulomb="cut"` falls
  back to a plain cutoff (core LAMMPS) when EXTRA-PAIR is not built.
- Alkane: TraPPE-UA (Martin & Siepmann, J. Phys. Chem. B 102, 2569, 1998).
  CH3: eps/k = 98 K, sigma = 3.75 A; CH2: 46 K, 3.95 A; bond 1.54 A (stiff
  harmonic, 450 kcal/mol/A^2, in place of TraPPE's fixed length); angle
  114 deg, k_theta/k = 62 500 K/rad^2; OPLS-form torsion c1 = 355.03,
  c2 = -68.19, c3 = 791.32 K. Intramolecular LJ excluded up to 1-4.
  United atoms carry no hydrogens: their vibrational modes (the ones a
  real C-H film adds above 80 THz) are absent, which matters little for
  the 0-15 THz solid phonons that carry the heat.
- Solid-film LJ: UFF for the solid (as nonbonded.py), Lorentz-Berthelot
  mixing; H sees no LJ. Uncharged solid: no image charges. A hydrophilic
  (OH-terminated) oxide is NOT modelled: this is a non-reactive physisorbed
  film on a bare face. The two contact faces start (2x1) dimerised
  (`dimerize_face`): bulk-terminated (100) faces pair up over nanoseconds and
  release ~5 eV/nm^2 as heat while h is being measured (KB 45). The thermal
  anneal used for dry contacts would boil the film, so the pairs are built in.

Atom types: 1 = side A, 2 = side B, then the film (water: 3 = O, 4 = H;
alkane: 3 = CH3, 4 = CH2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .nonbonded import DIAMOND, MASS, UFF

KCAL_EV = 0.0433641
K_EV = 8.617333e-5

SPCE = dict(r_oh=1.0, angle=109.47, q_o=-0.8476, q_h=0.4238,
            sigma_o=3.166, eps_o=0.1553 * KCAL_EV, mass_o=15.9994, mass_h=1.008,
            number_density=0.03343)          # molecules / A^3 at 1 g/cm^3
TRAPPE = dict(sigma=(3.75, 3.95), eps=(98 * K_EV, 46 * K_EV), mass=(15.035, 14.027),
              bond=1.54, k_bond=450 * KCAL_EV, angle=114.0, k_angle=62500 / 2 * K_EV,
              c=(355.03 * K_EV, -68.19 * K_EV, 791.32 * K_EV),
              density_g_cm3=0.73)             # liquid decane near 300 K
AVOGADRO = 6.02214076e23


@dataclass
class FilmSpec:
    kind: str = "water"              # "water" | "alkane"
    thickness_ang: float = 6.0       # film thickness between the two contact planes
    chain_length: int = 10           # carbons per alkane chain (decane)
    density_scale: float = 1.0       # x liquid density
    coulomb: str = "dsf"             # "dsf" (EXTRA-PAIR) | "cut" (core)
    cutoff_ang: float = 12.0
    seed: int = 11
    dimerized: bool = True           # contact faces start (2x1) reconstructed (KB 45, 56)

    @property
    def label(self) -> str:
        k = "H2O" if self.kind == "water" else f"C{self.chain_length}"
        return f"{k}_{self.thickness_ang:g}A"


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def film_lj(kind: str) -> dict[int, tuple[float, float]]:
    """type -> (eps eV, sigma A) for the film's own types."""
    if kind == "water":
        return {3: (SPCE["eps_o"], SPCE["sigma_o"]), 4: (0.0, 1.0)}
    if kind == "alkane":
        return {3: (TRAPPE["eps"][0], TRAPPE["sigma"][0]), 4: (TRAPPE["eps"][1], TRAPPE["sigma"][1])}
    raise ValueError(f"film kind must be 'water' or 'alkane', got {kind!r}")


def lj_table(el_a: str, el_b: str, kind: str) -> dict[tuple[int, int], tuple[float, float]]:
    """(eps eV, sigma A) for every pair the LJ sub-style handles (LB mixing)."""
    base = {1: (UFF[el_a][1], UFF[el_a][0]), 2: (UFF[el_b][1], UFF[el_b][0])}
    base.update(film_lj(kind))
    out = {}
    for i in range(1, 5):
        for j in range(i, 5):
            if (i, j) in ((1, 1), (2, 2)):
                continue                       # each solid's own Tersoff
            ei, si = base[i]
            ej, sj = base[j]
            out[(i, j)] = (math.sqrt(ei * ej), 0.5 * (si + sj))
    return out


def pair_block(spec, film: FilmSpec) -> str:
    """pair_style hybrid: one Tersoff per side, LJ (+ Coulomb for water) for the rest."""
    pe = spec.pair_elements or (spec.element_a, spec.element_b)
    rc = film.cutoff_ang
    if film.kind == "water":
        sub = (f"lj/cut/coul/dsf 0.2 {rc:g}" if film.coulomb == "dsf"
               else f"lj/cut/coul/cut {rc:g}")
    else:
        sub = f"lj/cut {rc:g}"
    name = sub.split()[0]
    lines = [f"pair_style      hybrid {spec.pair_style} {spec.pair_style} {sub}",
             f"pair_coeff      * * {spec.pair_style} 1 {spec.pair_file} {pe[0]} NULL NULL NULL",
             f"pair_coeff      * * {spec.pair_style} 2 {spec.pair_file} NULL {pe[1]} NULL NULL"]
    for (i, j), (eps, sig) in lj_table(spec.element_a, spec.element_b, film.kind).items():
        lines.append(f"pair_coeff      {i} {j} {name} {eps:.6f} {sig:.4f}")
    lines.append("pair_modify     shift yes")
    return "\n".join(lines) + "\n"


def molecular_block(film: FilmSpec) -> str:
    """Bonded terms, exclusions and (water) the rigid constraint."""
    if film.kind == "water":
        return (
            "# SPC/E water: rigid via SHAKE (harmonic terms only hold the geometry\n"
            "# during minimisation); no intramolecular LJ or Coulomb.\n"
            "bond_style      harmonic\n"
            f"bond_coeff      1 20.0 {SPCE['r_oh']:.4f}\n"
            "angle_style     harmonic\n"
            f"angle_coeff     1 2.0 {SPCE['angle']:.2f}\n"
            "special_bonds   lj/coul 0.0 0.0 0.0\n"
            "group           gfilm type 3 4\n"
            "# Relax the as-built film (random packing, overlapping hydrogens) before any\n"
            "# velocities: the film and both solids, walls not yet frozen.\n"
            "thermo          200\n"
            "minimize        1.0e-4 1.0e-6 2000 20000\n"
            "reset_timestep  0\n"
            "fix             wshake gfilm shake 1.0e-5 50 0 b 1 a 1\n")
    t = TRAPPE
    c1, c2, c3 = t["c"]
    return (
        f"# TraPPE-UA n-alkane: flexible bonds (stiff harmonic), angles, OPLS torsion;\n"
        f"# intramolecular LJ excluded up to 1-4.\n"
        "bond_style      harmonic\n"
        f"bond_coeff      1 {t['k_bond']:.5f} {t['bond']:.4f}\n"
        "angle_style     harmonic\n"
        f"angle_coeff     1 {t['k_angle']:.5f} {t['angle']:.2f}\n"
        "dihedral_style  opls\n"
        f"dihedral_coeff  1 {2 * c1:.6f} {2 * c2:.6f} {2 * c3:.6f} 0.0\n"
        "special_bonds   lj/coul 0.0 0.0 0.0\n"
        "group           gfilm type 3 4\n"
        "# Relax the as-built film (random packing, overlapping hydrogens) before any\n"
        "# velocities: the film and both solids, walls not yet frozen.\n"
        "thermo          200\n"
        "minimize        1.0e-4 1.0e-6 2000 20000\n"
        "reset_timestep  0\n"
)


# ---------------------------------------------------------------------------
# Molecules
# ---------------------------------------------------------------------------

def _rotation(rng) -> np.ndarray:
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a + b*b - c*c - d*d, 2*(b*c - a*d), 2*(b*d + a*c)],
                     [2*(b*c + a*d), a*a - b*b + c*c - d*d, 2*(c*d - a*b)],
                     [2*(b*d - a*c), 2*(c*d + a*b), a*a - b*b - c*c + d*d]])


def water_molecule() -> np.ndarray:
    """O, H, H positions (A), O at the origin."""
    r, th = SPCE["r_oh"], math.radians(SPCE["angle"]) / 2
    return np.array([[0, 0, 0], [r * math.sin(th), 0, r * math.cos(th)],
                     [-r * math.sin(th), 0, r * math.cos(th)]])


def alkane_chain(n: int) -> np.ndarray:
    """All-trans united-atom chain, zigzag in the xy plane, centred."""
    t = TRAPPE
    half = math.radians(t["angle"]) / 2
    dx, dy = t["bond"] * math.sin(half), t["bond"] * math.cos(half)
    pts = np.array([[i * dx, (i % 2) * dy, 0.0] for i in range(n)])
    return pts - pts.mean(0)


def _template(film: FilmSpec):
    """(positions, types, charges, bonds, angles, dihedrals) of one molecule."""
    if film.kind == "water":
        return (water_molecule(), [3, 4, 4], [SPCE["q_o"], SPCE["q_h"], SPCE["q_h"]],
                [(0, 1), (0, 2)], [(1, 0, 2)], [])
    n = film.chain_length
    if n < 4:
        raise ValueError("alkane chain_length must be >= 4")
    return (alkane_chain(n), [3] + [4] * (n - 2) + [3], [0.0] * n,
            [(a, a + 1) for a in range(n - 1)], [(a, a + 1, a + 2) for a in range(n - 2)],
            [(a, a + 1, a + 2, a + 3) for a in range(n - 3)])


def target_molecules(L: float, thickness: float, film: FilmSpec) -> int:
    """Molecules for liquid density in an L x L x (thickness + one molecular
    diameter) slab: the film's atom centres span `thickness`, and each face
    adds half a diameter of excluded volume."""
    if film.kind == "water":
        return int(round(SPCE["number_density"] * film.density_scale * L * L
                         * (thickness + SPCE["sigma_o"])))
    n = film.chain_length
    mass = (2 * TRAPPE["mass"][0] + (n - 2) * TRAPPE["mass"][1]) / AVOGADRO
    return int(round(TRAPPE["density_g_cm3"] * film.density_scale * 1e-24
                     * L * L * (thickness + TRAPPE["sigma"][1]) / mass))


MIN_SEP = 2.3        # A, any two film atoms of different molecules at build time
MIN_SEP_WATER = 1.7  # A, water on a lattice: O-O is fixed, this only spaces the H


def water_sites(L: float, z0: float, z1: float, target: int, rng) -> np.ndarray:
    """Oxygen sites: a simple-cubic-like lattice near the liquid spacing that
    fills the slab, trimmed at random to `target` (H orientation is drawn
    per molecule). O-O >= ~2.9 A at liquid density, so nothing overlaps."""
    t = max(z1 - z0, 0.0)
    pitch = (1.0 / SPCE["number_density"]) ** (1 / 3)
    m = max(1, int(round(L / pitch)))
    nz = max(1, int(math.ceil(target / (m * m))))
    nz = min(nz, max(1, int(t // 2.8) + 1))
    m = max(m, min(int(math.ceil(math.sqrt(target / nz))), int(L // 2.7)))
    zs = [0.5 * (z0 + z1)] if nz == 1 else list(np.linspace(z0 + 0.3, z1 - 0.3, nz))
    pts = np.array([((i + 0.5 * (l % 2)) * L / m, (j + 0.5 * (l % 2)) * L / m, z)
                    for l, z in enumerate(zs) for i in range(m) for j in range(m)])
    rng.shuffle(pts)
    return pts[:target]


def place_film(L: float, z0: float, z1: float, film: FilmSpec, max_tries: int = 4000):
    """Molecules with all atom centres in z0..z1 over an L x L periodic face.

    Random sequential addition with overlap rejection (the minimiser and the
    equilibration that follow relax the packing); water is randomly
    oriented, alkanes lie flat (all-trans, random in-plane direction, as
    physisorbed chains do on a bare face). Returns (positions, types,
    charges, molecule ids, bonds, angles, dihedrals, target), bonded
    indices counted from 0 over the film's atoms.
    """
    rng = np.random.default_rng(film.seed)
    tpl, ttyp, tq, tb, ta, td = _template(film)
    target = target_molecules(L, z1 - z0, film)
    placed = np.zeros((0, 3))
    pos, typ, q, mol, bonds, angles, dihs = [], [], [], [], [], [], []
    k = fails = 0
    sep = MIN_SEP_WATER if film.kind == "water" else MIN_SEP
    sites = water_sites(L, z0, z1, target, rng) if film.kind == "water" else None
    while k < target and fails < max_tries:
        if film.kind == "water":
            if k >= len(sites):
                break
            body = tpl @ _rotation(rng).T
        else:
            phi = rng.uniform(0, 2 * np.pi)
            c, s_ = math.cos(phi), math.sin(phi)
            body = tpl @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]).T
        lo, hi = body[:, 2].min(), body[:, 2].max()
        if hi - lo > z1 - z0 + 1e-9:
            zc = 0.5 * (z0 + z1) - 0.5 * (lo + hi)
        else:
            zc = rng.uniform(z0 - lo, z1 - hi)
        if film.kind == "water":
            trial = body + sites[k]
        else:
            trial = body + np.array([rng.uniform(0, L), rng.uniform(0, L), zc])
        if len(placed):
            d = trial[:, None, :] - placed[None, :, :]
            d[..., :2] -= L * np.round(d[..., :2] / L)
            if (np.einsum("ijk,ijk->ij", d, d) < sep ** 2).any():
                fails += 1
                continue
        base = len(pos)
        pos.extend(trial)
        typ += ttyp
        q += tq
        mol += [k + 1] * len(tpl)
        bonds += [(base + i, base + j) for i, j in tb]
        angles += [(base + i, base + j, base + l) for i, j, l in ta]
        dihs += [(base + i, base + j, base + l, base + m) for i, j, l, m in td]
        placed = np.vstack([placed, trial])
        k += 1
        fails = 0
    return (np.array(pos).reshape(-1, 3), np.array(typ, int), np.array(q, float),
            np.array(mol, int), bonds, angles, dihs, target)


# ---------------------------------------------------------------------------
# Cell
# ---------------------------------------------------------------------------

def dimerize_face(pos: np.ndarray, face: np.ndarray, L: float, a: float,
                  bond: float = 2.45) -> np.ndarray:
    """Pair the atoms of one (100) face into (2x1) dimer rows.

    `face` indexes the outermost layer of `pos` (cubic cell a, periodic L x L).
    Each atom moves toward its neighbour a/sqrt(2) away along the direction of
    its dangling bonds, i.e. perpendicular to the plane of its two back bonds,
    until the pair is `bond` apart; the deck's minimisation then finds the
    dimer geometry of the potential. Needs an even number of cells per side."""
    n = round(L / a)
    if n % 2:
        raise ValueError(f"(2x1) dimer rows need an even number of cells per side, got {n}")
    first = pos[face[0]]
    d = pos - first
    d[:, :2] -= L * np.round(d[:, :2] / L)
    r = np.sqrt((d ** 2).sum(axis=1))
    back = d[(r > 0.1) & (r < 0.5 * a)]             # nearest neighbours: 0.433 a
    if len(back) != 2:
        raise ValueError(f"a (100) face atom has 2 back bonds, found {len(back)}")
    b = back[0, :2] / np.linalg.norm(back[0, :2])
    u = np.array([-b[1], b[0]])
    step = a / math.sqrt(2)
    out = pos.copy()
    col = np.round((pos[face, :2] - first[:2]) @ u / step).astype(int)
    shift = np.where(col % 2 == 0, 1.0, -1.0) * 0.5 * (step - bond)
    out[face, :2] = (pos[face, :2] + shift[:, None] * u) % L
    return out


def contact_distance(el: str, kind: str) -> float:
    """Solid plane to the film's first atom centres: the solid-film LJ minimum."""
    eps, sig = UFF[el][1], UFF[el][0]
    fe, fs = film_lj(kind)[3]
    return 2 ** (1 / 6) * 0.5 * (sig + fs) * 0.95


def build_data(spec, film: FilmSpec, headroom_ang: float = 5.0) -> tuple[str, dict]:
    """LAMMPS data file (atom_style full) and a summary."""
    from ..md.nemd import M_TO_ANG
    g = spec.geometry
    a = spec.lattice_used * M_TO_ANG
    n = max(1, round(spec.snapped_cross_section * M_TO_ANG / a))
    L = n * a
    total = g.total_length * M_TO_ANG
    iz = g.interface_z * M_TO_ANG
    nz = int(math.ceil(total / a)) + 1
    cells = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(nz)], float)
    pos = (cells[:, None, :] + DIAMOND[None, :, :]).reshape(-1, 3) * a
    pos = pos[pos[:, 2] < total - 1e-6]
    is_a = pos[:, 2] < iz - 1e-6
    top_a = pos[is_a, 2].max()
    bot_b = pos[~is_a, 2].min()
    da = contact_distance(spec.element_a, film.kind)
    db = contact_distance(spec.element_b, film.kind)
    gap = da + film.thickness_ang + db
    lift = gap - (bot_b - top_a)
    pos[~is_a, 2] += lift
    if film.dimerized:
        for z_face in (top_a, bot_b + lift):
            pos = dimerize_face(pos, np.where(np.abs(pos[:, 2] - z_face) < 0.1)[0], L, a)
    z0, z1 = top_a + da, top_a + da + film.thickness_ang
    P, T, Q, M, bonds, angles, dihs, target = place_film(L, z0, z1, film)
    n_solid = len(pos)
    types = np.concatenate([np.where(is_a, 1, 2), T])
    charges = np.concatenate([np.zeros(n_solid), Q])
    mols = np.concatenate([np.zeros(n_solid, int), M])
    allpos = np.vstack([pos, P]) if len(P) else pos
    zhi = total + lift + headroom_ang
    if film.kind == "water":
        mf = [SPCE["mass_o"], SPCE["mass_h"]]
    else:
        mf = list(TRAPPE["mass"])
    masses = [MASS[spec.element_a], MASS[spec.element_b]] + mf
    off = n_solid + 1
    nb_types, na_types, nd_types = 1, 1, (1 if film.kind == "alkane" else 0)
    head = [f"OpenKapitza {spec.element_a}/{spec.element_b} with a {film.label} film; "
            f"plane gap {gap:.3f} A", "",
            f"{len(allpos)} atoms", f"{len(bonds)} bonds", f"{len(angles)} angles",
            f"{len(dihs)} dihedrals", "",
            "4 atom types", f"{nb_types} bond types", f"{na_types} angle types",
            f"{nd_types} dihedral types", "",
            f"0.0 {L:.6f} xlo xhi", f"0.0 {L:.6f} ylo yhi", f"0.0 {zhi:.6f} zlo zhi", "",
            "Masses", ""] + [f"{i + 1} {m}" for i, m in enumerate(masses)]
    body = ["", "Atoms # full", ""]
    body += [f"{i + 1} {m} {t} {qq:.4f} {x:.6f} {y:.6f} {z:.6f}"
             for i, (m, t, qq, (x, y, z)) in enumerate(zip(mols, types, charges, allpos))]
    if bonds:
        body += ["", "Bonds", ""] + [f"{k + 1} 1 {i + off} {j + off}" for k, (i, j) in enumerate(bonds)]
    if angles:
        body += ["", "Angles", ""] + [f"{k + 1} 1 {i + off} {j + off} {l + off}"
                                      for k, (i, j, l) in enumerate(angles)]
    if dihs:
        body += ["", "Dihedrals", ""] + [f"{k + 1} 1 {i + off} {j + off} {l + off} {m + off}"
                                         for k, (i, j, l, m) in enumerate(dihs)]
    n_mol = int(M.max()) if len(M) else 0
    mass_film = float(sum(masses[t - 1] for t in T)) / AVOGADRO
    sig = SPCE["sigma_o"] if film.kind == "water" else TRAPPE["sigma"][1]
    density = mass_film / (L * L * (film.thickness_ang + sig) * 1e-24) if len(T) else 0.0
    summary = {"atoms": int(len(allpos)), "film_atoms": int(len(T)),
               "molecules": n_mol, "target_molecules": target,
               "fill": round(n_mol / target, 3) if target else 0.0, "plane_gap_ang": gap,
               "lift_ang": lift, "box_z_ang": zhi, "label": film.label,
               "film_density_g_cm3": round(density, 3), "face_ang": L}
    return "\n".join(head + body) + "\n", summary


def make_spec(base, film: FilmSpec):
    """The NEMD spec for this cell."""
    s = replace(base, structure_mode="read_data", data_file="interface.data",
                pair_block=pair_block(base, film), types_a=(1,), types_b=(2,),
                gas_type=(3, 4), atom_style="full", molecular_block=molecular_block(film),
                interface_tally=False)
    s.extra = dict(base.extra, film={"kind": film.kind, "thickness_ang": film.thickness_ang,
                                     "chain_length": film.chain_length,
                                     "density_scale": film.density_scale,
                                     "coulomb": film.coulomb,
                                     "dimerized": film.dimerized})
    return s


def write_job(wd: Path | str, base, film: FilmSpec, potentials: Path | str | None = None) -> dict:
    """nemd.in, interface.data, spec.json (and the potential file) in `wd`."""
    import shutil
    from ..md.campaign import write_spec
    from ..md.nemd import build_input_deck
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    spec = make_spec(base, film)
    data, summary = build_data(spec, film)
    (wd / "interface.data").write_text(data)
    (wd / "nemd.in").write_text(build_input_deck(spec))
    write_spec(wd, spec, "nemd", film=summary)
    if potentials:
        shutil.copy(Path(potentials) / spec.pair_file, wd / spec.pair_file)
    return summary
