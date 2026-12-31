"""Direct NEMD: geometry, LAMMPS input decks, and reading the result back.

Direct NEMD is the default rather than Muller-Plathe reverse NEMD. rNEMD
imposes a flux by swapping velocities between slabs, which distorts the local
velocity distribution around the swap regions. For bulk conductivity that is
tolerable; for an interface it is not, because the quantity wanted is a
discontinuity whose neighbourhood must stay undisturbed.

The layout along the transport direction z:

    [fixed wall][hot reservoir][ bulk A ]|[ bulk B ][cold reservoir][fixed wall]

Fixed walls stop the slab drifting and make the direction non-periodic, so
heat cannot short-circuit around the box. Langevin reservoirs set the hot and
cold ends; their accumulated energy is what gives the flux, since a nominal
setpoint is not a measurement.

The geometry object also publishes the exact bulk ranges, which are handed to
the extractor rather than letting it guess where the reservoirs end -- a
guess that silently biases the jump low (see md.profile).
"""

from __future__ import annotations

import math
import re

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..schema.flags import Code, FlagSet, Severity
from .profile import TemperatureProfile

# Pairings of (potential style, pair_coeff file) by element set. Tier 1 only;
# Tier 2 MLIPs arrive in Phase 4 behind the validation gate.
# Each entry is (pair_style, file, elements-as-named-in-that-file).
#
# ONLY files that actually ship with LAMMPS belong here. An earlier version
# listed "SiGe.sw", which does not exist in the distribution -- the shakedown
# found it immediately. Verify a file is present before adding it, and never
# invent potential parameters to fill a gap: a fabricated potential produces
# numbers that look fine and mean nothing.
TIER1_POTENTIALS = {
    ("Si",): ("sw", "Si.sw", ("Si",)),
    ("Si", "Ge"): ("tersoff", "SiCGe.tersoff", ("Si", "Ge")),
    ("Si", "C"): ("tersoff", "SiC.tersoff", ("Si", "C")),
    ("Al",): ("eam/alloy", "Al.eam.alloy", ("Al",)),
    ("Cu",): ("eam/alloy", "Cu.eam.alloy", ("Cu",)),
}

# A model interface built from ONE element's potential with the second atom
# type given a different mass. There is no real chemistry across the junction,
# only an acoustic mismatch, so it is not a substitute for a fitted
# cross-species potential -- but it is a standard model system, it needs only
# Si.sw, and it exercises the whole pipeline with a genuine temperature jump.
MASS_MISMATCH = ("sw", "Si.sw", ("Si", "Si"))


def potential_elements(path: Path | str) -> list[str]:
    """Element labels exactly as written in a Tersoff or SW potential file.

    Both formats begin each entry with three element labels followed by
    numeric parameters, and both allow entries to wrap across lines. A
    continuation line therefore starts with a number, which is how the two
    are told apart here.

    This exists because labels are NOT always the plain chemical symbol.
    LAMMPS distinguishes parameterisations in the label -- the silicon entry
    in a Tersoff file may be written "Si(D)" for the Tersoff-D fit -- and
    passing "Si" to pair_coeff when the file says "Si(D)" fails with
    "Potential file is missing an entry for: Si Si Si". Reading the labels
    beats guessing them.
    """
    labels: list[str] = []
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            token = line.split()[0]
            try:                      # a continuation line starts with a number
                float(token)
                continue
            except ValueError:
                pass
            if token not in seen:
                seen.add(token)
                labels.append(token)
    return labels


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def potential_triples(path: Path | str) -> set[tuple[str, str, str]]:
    """Every (el1, el2, el3) entry present in a Tersoff or SW file.

    Knowing the labels is not sufficient. A LAMMPS potential file may carry
    several parameterisations of the same element -- SiCGe.tersoff has
    Si(B), Si(C) and Si(D) -- while providing cross-species terms for only
    ONE of them. Choosing a silicon label that has no Si-Ge entry fails with
    "Potential file is missing an entry for: Si(B) Si(B) Ge", which is how
    this was found.

    Entries are three labels followed by numeric parameters and may wrap
    across lines, so the file is tokenised whole and any run of three
    consecutive non-numeric tokens is taken as a triple.
    """
    tokens: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            tokens.extend(line.split("#", 1)[0].split())

    triples: set[tuple[str, str, str]] = set()
    i = 0
    while i < len(tokens) - 2:
        window = tokens[i:i + 3]
        if not any(_is_number(tok) for tok in window):
            triples.add((window[0], window[1], window[2]))
            i += 3
        else:
            i += 1
    return triples


def complete_pairs(
    triples: set[tuple[str, str, str]], symbol_a: str, symbol_b: str
) -> list[tuple[str, str]]:
    """Label pairs for which EVERY triple LAMMPS needs is present.

    A two-element many-body system requires all eight ordered triples over
    the two labels. Returning only complete pairs means the deck cannot be
    written against a combination the potential file does not support.
    """
    labels = {lab for triple in triples for lab in triple}

    def candidates(symbol: str) -> list[str]:
        return sorted(
            lab for lab in labels
            if lab == symbol or lab.split("(", 1)[0] == symbol
        )

    found: list[tuple[str, str]] = []
    for a in candidates(symbol_a):
        for b in candidates(symbol_b):
            required = {
                (x, y, z) for x in (a, b) for y in (a, b) for z in (a, b)
            }
            if required <= triples:
                found.append((a, b))
    return found


def locate_potential(pair_file: str, potential_dir: str | None) -> Path:
    """The readable path to `pair_file`, for verification.

    `pair_file` is what goes into the deck, so it must stay resolvable by
    LAMMPS from ITS working directory -- normally a bare filename next to the
    deck. Verification runs somewhere else entirely, so it needs the real
    location. Tries the name as given first, so an absolute or
    already-correct relative path keeps working.

    Raises
    ------
    FileNotFoundError
        If neither candidate is readable, so callers can distinguish
        "unverifiable" from "verified and wrong".
    """
    candidates = [Path(pair_file)]
    if potential_dir:
        candidates.append(Path(potential_dir) / Path(pair_file).name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"could not find {pair_file!r}" +
        (f" in {potential_dir!r}" if potential_dir else "")
    )


def resolve_pair_elements(
    path: Path | str, symbol_a: str, symbol_b: str
) -> tuple[str, str]:
    """The label pair to write into `pair_coeff`, verified against the file.

    This is the library-side entry point for the lesson that cost three
    debugging cycles: a many-body potential file names its parameterisations
    in the LABEL, and the cross terms may exist for only one of them. For
    `SiCGe.tersoff` the labels are Si(B), Si(C), C, Si(D), Ge -- and only
    Si(D) carries the full set of eight Si/Ge triples. Si(B) and Si(C) have
    two each, so a deck written against either dies on a missing entry
    minutes into a run.

    `match_species` is NOT a substitute: it returns the first label whose
    stem matches, which for "Si" in that file is Si(B) -- the wrong one.
    Prefer this function anywhere a deck is about to be written.

    Raises
    ------
    ValueError
        If no pair of labels carries every required triple. The message lists
        what the file does contain, because the next question is always
        "then what can I use?".
    """
    triples = potential_triples(path)
    pairs = complete_pairs(triples, symbol_a, symbol_b)
    if pairs:
        # Deterministic: complete_pairs sorts its candidates.
        return pairs[0]

    labels = sorted({lab for triple in triples for lab in triple})
    raise ValueError(
        f"{Path(path).name} has no complete set of triples for "
        f"{symbol_a}/{symbol_b}. Labels present: {labels}. "
        f"A two-element many-body system needs all eight ordered triples "
        f"over the two labels; this file does not provide them for any "
        f"pairing of those elements. Pick a different potential rather than "
        f"writing a deck LAMMPS will reject."
    )


def match_species(labels: list[str], symbol: str) -> str | None:
    """Find the label in `labels` denoting the element `symbol`.

    Exact match wins; otherwise the part before any parenthesised
    parameterisation tag is compared, so "Si" finds "Si(D)".
    """
    for label in labels:
        if label == symbol:
            return label
    for label in labels:
        if label.split("(", 1)[0] == symbol:
            return label
    return None


@dataclass
class NEMDGeometry:
    """Slab layout, in metres. All positions measured from z = 0."""

    wall_thickness: float = 1.0e-9
    reservoir_thickness: float = 2.0e-9
    bulk_a_length: float = 20.0e-9
    bulk_b_length: float = 20.0e-9
    cross_section: float = 5.0e-9        # side of the square cross-section
    bin_width: float = 0.5e-9

    @property
    def area(self) -> float:
        return self.cross_section ** 2

    @property
    def z_hot_start(self) -> float:
        return self.wall_thickness

    @property
    def z_bulk_a_start(self) -> float:
        return self.wall_thickness + self.reservoir_thickness

    @property
    def interface_z(self) -> float:
        return self.z_bulk_a_start + self.bulk_a_length

    @property
    def z_bulk_b_end(self) -> float:
        return self.interface_z + self.bulk_b_length

    @property
    def z_cold_end(self) -> float:
        return self.z_bulk_b_end + self.reservoir_thickness

    @property
    def total_length(self) -> float:
        return self.z_cold_end + self.wall_thickness

    @property
    def bulk_a(self) -> tuple[float, float]:
        """Exact unthermostatted range on side A, for the extractor."""
        return (self.z_bulk_a_start, self.interface_z)

    @property
    def bulk_b(self) -> tuple[float, float]:
        return (self.interface_z, self.z_bulk_b_end)

    @property
    def n_bins(self) -> int:
        return max(1, int(round(self.total_length / self.bin_width)))

    def estimate_atoms(self, number_density_a: float, number_density_b: float) -> int:
        """Atom count, for the cost model."""
        a_len = self.wall_thickness + self.reservoir_thickness + self.bulk_a_length
        b_len = self.total_length - a_len
        return int(self.area * (a_len * number_density_a + b_len * number_density_b))


@dataclass
class NEMDSpec:
    """Everything needed to write one NEMD input deck."""

    geometry: NEMDGeometry
    element_a: str
    element_b: str
    lattice_a: float                    # m
    lattice_b: float                    # m
    temperature: float                  # K, mean
    delta_reservoir: float = 40.0       # K, hot/cold split about the mean
    pair_style: str = "tersoff"
    pair_file: str = "SiCGe.tersoff"
    pair_elements: tuple[str, ...] | None = None   # names AS IN the file
    # Where to LOOK for pair_file when verifying it. Verification only: it is
    # never written into the deck. `pair_file` has to stay whatever LAMMPS
    # will resolve from its own working directory -- usually a bare filename,
    # because the runner copies the potential in beside the deck -- but a bare
    # filename is not resolvable from wherever check_spec happens to run. Not
    # separating the two made the first real run emit a spurious
    # NEMD_POTENTIAL_UNVERIFIED for a potential that was sitting right there.
    potential_dir: str | None = None
    # Relax the in-plane box before imposing the gradient. Default ON: a cell
    # built on one lattice constant carries the whole mismatch as in-plane
    # strain (6.4 GPa for Si/Ge), which changes h_K directly.
    relax_structure: bool = True
    relax_steps: int = 50_000
    # Let the top wall move as a rigid piston along z during relaxation, so the
    # cell relaxes to sigma_zz = 0 as the in-plane barostat relaxes sigma_xx,
    # sigma_yy. Default ON (open issues P1-2, P1-7): with both walls frozen the
    # cell is clamped at its built length, and because it is built on ONE
    # lattice constant the Ge half is compressed along z with nowhere to go.
    # Measured: the clamp alone reproduces the 1.5 GPa Pzz of the production
    # cell and moves the shared in-plane constant from 56 % to 67 % of the way
    # toward Ge (scripts/test_inplane_relaxation.py, 0 K).
    relax_z: bool = True
    piston_damp_ps: float = 0.5
    # A longer column takes longer to settle under the piston: the relaxation
    # is scaled up (never down) by column length / relax_ref_length. Found on
    # the M3 Pro campaign (KB 16): at 50 ps the 32 nm cell ended with Pzz
    # -0.13 GPa and a 0.77 A wall correction, the 64 nm cell needed 6.8 A and
    # lost atoms. 32 nm of column (16 + 16 nm) is where 50 ps was measured to
    # settle.
    relax_scale_with_length: bool = True
    relax_ref_length: float = 32e-9
    timestep_fs: float = 1.0
    equilibrate_steps: int = 500_000
    steady_steps: int = 500_000
    production_steps: int = 2_000_000
    profile_every: int = 100
    profile_frames: int = 8
    # Production writes a LAMMPS restart file every this many profile frames
    # (0: none), so a killed long run resumes from the last one instead of
    # starting over (md/checkpoint.py; the job loop does it). Not for TTM decks.
    checkpoint_frames: int = 1
    damping_fs: float = 100.0
    # Barostat x and y together (one scale factor). Right when the surface is
    # elastically isotropic in-plane -- cubic (100), (111), hexagonal (0001) --
    # and wrong otherwise (e.g. (110): the two axes differ in stiffness and in
    # their share of the mismatch), where each axis must relax on its own.
    couple_xy: bool = True
    spot_pressure_GPa: float | None = None
    # How the spot pressure is applied (open issue P1-10). The two bound what
    # an asperity sees, which is partly constrained laterally by the
    # material around it:
    #   "stress": uniaxial STRESS -- the in-plane barostat holds sigma_xx =
    #             sigma_yy = 0 while the piston loads z; the slab expands
    #             sideways (Poisson). Upper bound on lateral freedom.
    #   "strain": uniaxial STRAIN -- the in-plane box is relaxed UNLOADED,
    #             then held fixed while the piston loads z; lateral stress
    #             builds to ~C12/C11 * P. Fully constrained bound.
    spot_pressure_mode: str = "stress"
    load_steps: int | None = None       # strain mode: loaded stage; default relax_steps
    seed: int = 12345
    structure_mode: str = "build"       # "build" | "read_data"
    data_file: str = "interface.data"
    common_lattice: float | None = None  # m; defaults to lattice_a in build mode
    mass_a: float = 28.0855             # amu
    mass_b: float = 72.630
    # Heterostructures (e.g. fcc Al on diamond Si). When the two sides differ
    # in structure, or `supercell` is given, each side is built on its OWN
    # lattice in a shared lateral supercell of n_a and n_b cells (see
    # `lateral_cells`), instead of both on one diamond lattice.
    lattice_style_a: str = "diamond"    # "diamond" | "fcc"
    lattice_style_b: str = "diamond"
    supercell: tuple[int, int] | None = None
    # Potentials that are not `* * file label_a label_b` (MEAM: a library
    # file, its element list, a parameter file, then the type map). Give the
    # full argument list after "* *", and every extra file to stage.
    coeff_args: str | None = None
    # Full pair section (pair_style + pair_coeff lines), replacing pair_style /
    # coeff_args: hybrid set-ups such as a Tersoff solid on each side coupled
    # only by Lennard-Jones (structure/nonbonded.py).
    pair_block: str | None = None
    # How the gradient is driven. "langevin": thermostatted reservoirs at
    # T +- delta/2, flux read from their energy tallies (noisy at low h).
    # "heat": `fix heat` adds imposed_flux (W/m^2) to the hot reservoir and
    # removes it from the cold one each step, so q is exact and only the jump
    # is measured -- for resistive interfaces (KB 19). "ehex": the same imposed
    # flux through `fix ehex` (RIGID package), whose coordinate correction
    # removes the slow energy drift of plain HEX (KB 20, 26).
    flux_mode: str = "langevin"
    imposed_flux: float | None = None
    # Record the heat flow across the interface directly, from the pair forces
    # between the two sides (`compute heat/flux/virial/tally`, TALLY package):
    # an independent flux, exact for an interface coupled only by a pairwise
    # style (structure/nonbonded.py). Meaningless across a many-body (Tersoff)
    # bond, so it is refused for the bonded cell. Writes interface_flux.dat.
    interface_tally: bool = False
    # Atom type of a physisorbed gas layer (structure/nonbonded.py sets 3).
    # Production then records the layer's mean-square displacement to
    # gas_msd.dat: in-plane diffusion tells a mobile 2-D fluid from an
    # adsorbed solid (the He question, KB 26, 35).
    gas_type: int | tuple[int, ...] | None = None
    # Molecular interlayer (structure/contamination.py, open issue S-7): the
    # atom style ("full" for water or alkanes) and the lines that define the
    # bonded terms, special-bond exclusions and the rigid-water constraint.
    atom_style: str = "atomic"
    molecular_block: str | None = None
    # A film at the interface (an oxide skin, KB 57): the bulk fits stop this
    # far (A) from the contact plane on each side, so the measured R covers
    # the whole film and both of its boundaries. 0 = the default fit windows.
    interface_film_ang: float = 0.0
    # Intermixed interface (open issue S-9, KB 30): the n (100) atomic layers
    # nearest the plane, n/2 on each side, get a linear Ge fraction from
    # (0.5/n) to (1 - 0.5/n) by swapping atom types in place (`set type/ratio`,
    # exact counts). The side groups that locate the relaxed plane are fixed
    # geometrically before the swap. Built cells only; 0 = sharp.
    intermix_layers: int = 0
    intermix_seed: int = 4242
    # Stepped interface (S-9, KB 33): (height in (100) layers, periods across
    # x). The plane is a square wave in x: in half of each period side A ends
    # `height` layers higher. Built cells only; h_K stays per projected area,
    # and the relaxed plane is found at the mean of the two terraces.
    interface_steps: tuple[int, int] | None = None
    # Face anneal (KB 45). A van der Waals contact between bare (100) faces is
    # built bulk-terminated; Tersoff faces then reconstruct (dimers) over
    # several ns at 300 K, releasing ~5 eV/nm^2 of heat into the measurement.
    # With anneal_K set, the relaxation stage first runs anneal_ps at anneal_K
    # and cools over anneal_cool_ps, both under the same barostat and piston,
    # so the box, the wall and everything after are set on the annealed faces.
    anneal_K: float | None = None
    anneal_ps: float = 300.0
    anneal_cool_ps: float = 100.0
    # Equilibrate side A at T + presplit/2 and side B at T - presplit/2 instead
    # of both at T. For a resistive interface nearly all of the drive drops at
    # the plane, so this starts the run close to its steady state and skips a
    # transient of C*dT/(2q) (~0.7 ns at 20 MW/m^2K, 16 nm slabs).
    presplit_K: float | None = None
    extra_files: tuple[str, ...] = ()
    # Atom types on each side of the interface. One element per side is
    # (1,) / (2,); a read-in cell with several species per side lists them all
    # (Si/a-SiO2: (1,) and (2, 3); SiC/GaN: (1, 2) and (3, 4)). They locate the
    # relaxed interface, so a side type missing here moves the reported plane.
    types_a: tuple[int, ...] = (1,)
    types_b: tuple[int, ...] = (2,)
    # Electrons on a metal side (md.ttm.TTMSpec): two-temperature NEMD, open
    # issue P1-14. Switches the deck to periodic z with a vacuum gap.
    ttm: object | None = None
    extra: dict = field(default_factory=dict)

    @property
    def heterostructure(self) -> bool:
        return self.lattice_style_a != self.lattice_style_b or self.supercell is not None

    @property
    def lateral_cells(self) -> tuple[int, int]:
        """(n_a, n_b) unit cells across the cross-section on each side."""
        if self.supercell is not None:
            return self.supercell
        return match_lateral(self.lattice_a, self.lattice_b, self.geometry.cross_section)

    @property
    def lattice_used(self) -> float:
        """The lattice constant the built cell actually uses.

        A coherent interface needs ONE in-plane lattice constant, so one side
        is strained. That is standard practice for a Si/Ge NEMD cell, but the
        strain is not cosmetic: it shifts phonon frequencies and therefore
        h_K. `lattice_strain` reports it and check_spec flags it.
        """
        return self.common_lattice or self.lattice_a

    def _hetero_width(self) -> float:
        na, nb = self.lateral_cells
        # The mismatch is split evenly to start; the in-plane barostat then
        # moves it to where the potential's own stiffnesses put it.
        return 0.5 * (na * self.lattice_a + nb * self.lattice_b)

    @property
    def snapped_cross_section(self) -> float:
        """Cross-section rounded to a whole number of unit cells, in metres.

        x and y are periodic, so a box that is not a whole number of cells
        leaves a seam where the images meet. The flux uses THIS area, not the
        requested one, or h_K is wrong by the ratio.
        """
        if self.heterostructure:
            return self._hetero_width()
        a = self.lattice_used
        n = max(1, round(self.geometry.cross_section / a))
        return n * a

    @property
    def snapped_area(self) -> float:
        return self.snapped_cross_section ** 2

    @property
    def lattice_strain(self) -> tuple[float, float]:
        """Fractional in-plane strain carried by each side."""
        if self.heterostructure:
            w = self._hetero_width()
            na, nb = self.lateral_cells
            return (w / (na * self.lattice_a) - 1.0, w / (nb * self.lattice_b) - 1.0)
        a = self.lattice_used
        return (a / self.lattice_a - 1.0, a / self.lattice_b - 1.0)

    @property
    def t_hot(self) -> float:
        return self.temperature + 0.5 * self.delta_reservoir

    @property
    def t_cold(self) -> float:
        return self.temperature - 0.5 * self.delta_reservoir

    @property
    def total_steps(self) -> int:
        return self.equilibrate_steps + self.steady_steps + self.production_steps


# LAMMPS `metal` units: distance in Angstrom, time in ps, energy in eV.
M_TO_ANG = 1e10
FS_TO_PS = 1e-3
GPA_TO_BAR = 1e4


DECK = """\
# OpenKapitza direct NEMD -- {element_a}/{element_b} interface
# Generated; do not edit by hand. Units: metal (Angstrom, ps, eV, bar).
#
# Layout along z:
#   [wall][hot Langevin][ bulk {element_a} ]|[ bulk {element_b} ][cold Langevin][wall]
# {boundary_note}

units           metal
dimension       3
boundary        {boundary}
atom_style      {atom_style}
timestep        {timestep_ps:.6f}

{structure_block}
pair_style      {pair_style}
{pair_coeff_line}
{molecular_block}
# ---- regions, in Angstrom -------------------------------------------------
region          wall_lo  block INF INF INF INF INF {z_wall_lo:.4f} units box
region          hot      block INF INF INF INF {z_wall_lo:.4f} {z_hot_end:.4f} units box
region          cold     block INF INF INF INF {z_cold_start:.4f} {z_cold_end:.4f} units box
region          wall_hi  block INF INF INF INF {z_cold_end:.4f} INF units box

group           gwall_lo region wall_lo
group           gwall_hi region wall_hi
group           ghot     region hot
group           gcold    region cold
group           gwalls   union gwall_lo gwall_hi
group           gmobile  subtract all gwalls

velocity        gwalls set 0.0 0.0 0.0 units box
fix             freeze gwalls setforce 0.0 0.0 0.0
# Thermo temperature over MOBILE atoms. The default averages every atom, and
# the frozen walls (about 10 % of a 21 nm cell, at 0 K) pulled the reported
# mean to ~0.9 of the true one -- read for months as "equilibration did not
# finish". Re-applied before each stage because a barostat fix overrides it.
compute         tmobile gmobile temp
{relax_block}
# ---- equilibration --------------------------------------------------------
velocity        gmobile create {t_init:.2f} {seed} mom yes rot yes dist gaussian
{pressure_block}
{equil_fixes}
thermo          10000
thermo_style    custom step temp pe etotal press
# after thermo_style, which resets thermo_modify to its defaults
thermo_modify   temp tmobile
run             {equilibrate_steps}
# Stage checkpoint (md/checkpoint.py): a run killed before production resumes
# from here instead of repeating relaxation and equilibration.
write_restart   stage.equilibrated.bin
{equil_unfix}
{ttm_block}
# ---- impose the gradient --------------------------------------------------
# Langevin reservoirs on the ends only; the bulk runs NVE so the profile
# between them is physical and not thermostatted into a straight line.
fix             nve gmobile nve
{reservoir_fixes}

# Reach steady state before any averaging starts.
run             {steady_steps}
write_restart   stage.steady.bin

# ---- production -----------------------------------------------------------
# Restart the clock. fix ave/chunk writes on multiples of Nfreq and averages
# backwards over Nevery*Nrepeat steps, so on a non-zero starting timestep the
# window reaches back before the fix existed and NO frame is written at all --
# the file ends up holding nothing but its header. Resetting makes the
# averaging windows align exactly with this run.
reset_timestep  0

# Recreate the reservoirs so their energy accumulators cover the production
# window only. The flux comes from these, never from a nominal setpoint.
unfix           hot
unfix           cold
{reservoir_fixes}

# Bin along z and average the temperature in each bin. The chunk ID
# ("layers") MUST follow Nfreq and precede the values -- omitting it makes
# LAMMPS read the first value as the chunk ID and fail with "No values from
# computes, fixes, or variables used in fix ave/chunk command".
compute         layers gmobile chunk/atom bin/1d z lower {bin_width:.4f} units box
fix             profile gmobile ave/chunk {profile_every} {n_profile_samples} \
{profile_window} layers temp file temperature_profile.dat
{ttm_production}
{tally_block}{gas_block}{reservoir_vars}
variable        tnow  equal time
fix             energy all print {profile_every} "${{tnow}} ${{ehot}} ${{ecold}}" \
file reservoir_energy.dat screen no title "# time[ps] E_hot[eV] E_cold[eV]"

# Pxx/Pyy/Pzz, not just the scalar Press: `Press` is their mean, which
# averages away the anisotropy that matters. In-plane relaxation drives
# Pxx and Pyy to ~0 while Pzz keeps a residual, because z is non-periodic
# and cannot be barostatted -- and z is the transport direction, so Pzz is
# the component h_K is most sensitive to. Without these columns in the
# PRODUCTION block the stress check has nothing to test where it counts.
# Stress over the SLAB's own extent. LAMMPS divides the virial by the box
# volume, and with relax_z the box includes empty headroom above the wall, so
# raw pxx/pyy/pzz read low by slab/box (6 % on a 21 nm Si/Ge cell). The
# health check prefers these columns.
{szz_note}variable        slabf equal lz/(bound(all,zmax)-bound(all,zmin))
variable        sxx equal pxx*v_slabf
variable        syy equal pyy*v_slabf
variable        szz equal {szz}
thermo_style    custom step temp press pxx pyy pzz {reservoir_thermo} v_sxx v_syy v_szz
thermo_modify   temp tmobile
{checkpoint_on}run             {production_steps}
{checkpoint_off}
# The atoms as the run left them. relaxed.data is the START of the run; bonds
# that form across an interface during production show only in this file.
write_data      final.data
print           "OPENKAPITZA_DONE area_m2 {area:.6e} interface_z_ang {interface_ang:.4f}"
"""

READ_DATA_BLOCK = """\
read_data       {data_file}
"""

# Self-contained diamond-cubic cell. Used so a crystalline run needs no
# externally supplied structure file; Phase 2's structure module replaces this
# for anything with a real lattice mismatch, an amorphous side, or defects.
BUILD_BLOCK = """\
# Built in place on a single diamond lattice -- ONE in-plane constant, so the
# B side carries {strain_b:+.2%} strain and the A side {strain_a:+.2%}. That
# strain shifts phonon frequencies and therefore h_K; it is a deliberate
# simplification of a coherent interface, not a free choice.
lattice         diamond {lattice_ang:.6f}
# x and y are PERIODIC, so they must be whole numbers of unit cells or the
# images do not match across the boundary. z is non-periodic (walls), so a
# partial cell at the end is harmless. The box extends {headroom_ang:.2f} A
# above the built cell so a piston-relaxed top wall cannot leave a fixed box
# (atoms outside an `f` boundary are lost); that space starts empty.
region          simbox block 0.0 {cross_ang:.4f} 0.0 {cross_ang:.4f} \
                0.0 {box_z_ang:.4f} units box
create_box      2 simbox
{side_regions}create_atoms    1 region side_a
create_atoms    2 region side_b
mass            1 {mass_a:.4f}
mass            2 {mass_b:.4f}
"""

SIDE_REGIONS_FLAT = """\
region          side_a block INF INF INF INF INF {interface_ang:.4f} units box
region          side_b block INF INF INF INF {interface_ang:.4f} {nz_ang:.4f} units box
"""

# Heterostructure: each side on its own lattice. Laterally each is scaled to
# the shared supercell width (n_a and n_b cells); along z each keeps its own
# constant, and the piston relaxation finishes the job. The first B plane
# sits half a layer spacing from each side above the last A plane.
HETERO_BLOCK = """\
# Heterostructure: {style_a} side A ({na} cells, {strain_a:+.2%} in-plane) and
# {style_b} side B ({nb} cells, {strain_b:+.2%}) in a {cross_ang:.4f} A square
# supercell. The box extends {headroom_ang:.2f} A above the built cell for the
# piston (that space starts empty).
region          simbox block 0.0 {cross_ang:.4f} 0.0 {cross_ang:.4f} \
                0.0 {box_z_ang:.4f} units box
create_box      2 simbox
lattice         custom 1.0 a1 {sxa:.6f} 0.0 0.0 a2 0.0 {sxa:.6f} 0.0 a3 0.0 0.0 {aza:.6f} &
{basis_a}
region          side_a block INF INF INF INF INF {cut_a:.4f} units box
create_atoms    1 region side_a
lattice         custom 1.0 a1 {sxb:.6f} 0.0 0.0 a2 0.0 {sxb:.6f} 0.0 a3 0.0 0.0 {azb:.6f} &
                origin 0.0 0.0 {origin_b:.6f} &
{basis_b}
region          side_b block INF INF INF INF {start_b:.4f} {nz_ang:.4f} units box
create_atoms    2 region side_b
mass            1 {mass_a:.4f}
mass            2 {mass_b:.4f}
"""

BASIS = {
    "diamond": [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                (.25, .25, .25), (.25, .75, .75), (.75, .25, .75), (.75, .75, .25)],
    "fcc": [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)],
}
# (100) layer spacing as a fraction of the cubic constant.
LAYER = {"diamond": 0.25, "fcc": 0.5}
ATOMS_PER_CELL = {"diamond": 8, "fcc": 4}


def match_lateral(a_a: float, a_b: float, target: float, *,
                  max_mismatch: float = 0.01, max_cells: int = 60) -> tuple[int, int]:
    """Integer cell counts (n_a, n_b) for a coherent lateral supercell.

    Among pairs whose mismatch |n_a a_a - n_b a_b| / mean is within
    `max_mismatch`, take the width closest to `target`; if none qualifies,
    the smallest mismatch. Si/Al: 3:4 at 0.56 %.
    """
    cands = []
    for na in range(1, max_cells + 1):
        nb = max(1, round(na * a_a / a_b))
        w_a, w_b = na * a_a, nb * a_b
        mis = abs(w_a - w_b) / (0.5 * (w_a + w_b))
        cands.append((mis, abs(0.5 * (w_a + w_b) - target), na, nb))
    ok = [c for c in cands if c[0] <= max_mismatch]
    if ok:
        best = min(ok, key=lambda c: (c[1], c[0]))
    else:
        best = min(cands, key=lambda c: (c[0], c[1]))
    return best[2], best[3]


def _basis_lines(style: str) -> str:
    # LAMMPS continues a line with "&". A backslash here reached LAMMPS
    # literally ("Unknown lattice keyword: \\"): the backslashes elsewhere in
    # these templates are swallowed by Python's string literal, not LAMMPS.
    return " &\n".join(
        "                basis {:.4f} {:.4f} {:.4f}".format(*b) for b in BASIS[style])


NN_FRACTION = {"diamond": math.sqrt(3.0) / 4.0, "fcc": 1.0 / math.sqrt(2.0)}
# Closest A-B approach at the built interface, as a fraction of the mean of
# the two nearest-neighbour distances. Minimisation then settles it.
INTERFACE_CONTACT = 0.95


def _plane_xy(style: str, z_frac: float, cells: int, width: float) -> list[tuple[float, float]]:
    """In-plane positions of the atoms in one (100) plane of a scaled cell."""
    s = width / cells
    pts = []
    for bx, by, bz in BASIS[style]:
        if abs((bz - z_frac + 0.5) % 1.0 - 0.5) < 1e-6:
            for i in range(cells):
                for j in range(cells):
                    pts.append(((bx + i) * s, (by + j) * s))
    return pts


def hetero_layout(spec: "NEMDSpec") -> dict:
    """Plane positions for the heterostructure build, in Angstrom.

    The gap between the last A plane and the first B plane is set from the
    lateral registry, not from layer spacings: with half a spacing from each
    side (1.69 A for Si/Al) some Al atoms sat almost on top of Si atoms, under
    2.0 A apart. The gap now makes the closest A-B distance INTERFACE_CONTACT
    times the mean nearest-neighbour distance.
    """
    g = spec.geometry
    a_a, a_b = spec.lattice_a * M_TO_ANG, spec.lattice_b * M_TO_ANG
    d_a, d_b = LAYER[spec.lattice_style_a] * a_a, LAYER[spec.lattice_style_b] * a_b
    iz = g.interface_z * M_TO_ANG
    top_a = math.floor((iz - 1e-6) / d_a) * d_a
    w = spec.snapped_cross_section * M_TO_ANG
    na, nb = spec.lateral_cells
    pa = _plane_xy(spec.lattice_style_a, (top_a / a_a) % 1.0, na, w)
    # B planes start at its origin; the bottom B plane is the basis plane
    # with z fraction 0 (origin is chosen to put it at first_b).
    pb = _plane_xy(spec.lattice_style_b, 0.0, nb, w)
    def wrap(d: float) -> float:          # minimum image across the periodic width
        return (d + w / 2) % w - w / 2

    dmin2 = min(wrap(xa - xb) ** 2 + wrap(ya - yb) ** 2 for xa, ya in pa for xb, yb in pb)
    r0 = INTERFACE_CONTACT * 0.5 * (NN_FRACTION[spec.lattice_style_a] * a_a
                                    + NN_FRACTION[spec.lattice_style_b] * a_b)
    gap = math.sqrt(max(r0 * r0 - dmin2, (0.5 * (d_a + d_b)) ** 2))
    first_b = top_a + gap
    return {"d_a": d_a, "d_b": d_b, "top_a": top_a, "first_b": first_b, "gap": gap,
            "closest_ab": math.sqrt(dmin2 + gap * gap), "r0": r0,
            "cut_a": top_a + 0.5 * d_a, "start_b": first_b - 0.5 * d_b,
            "origin_b": (first_b % a_b) / a_b}


RELAX_BLOCK = """\

# ---- relaxation -----------------------------------------------------------
# The cell is built on ONE in-plane lattice constant, so the whole lattice
# mismatch shows up as in-plane strain: 6.4 GPa of internal pressure in the
# Si/Ge case, against ~0 for a relaxed crystal. That stress shifts phonon
# frequencies and therefore changes h_K directly, so an unrelaxed cell does
# not measure the interface it claims to.
#
# x and y are PERIODIC and can be barostatted. z cannot -- it is non-periodic
# (walls), and `fix npt` on a non-periodic dimension is a hard LAMMPS error.
# That is fine, because the mismatch strain is in-plane by construction.
# Relaxing x and y at zero pressure lets the shared in-plane constant settle
# where the net in-plane stress vanishes, splitting the mismatch between the
# two sides instead of putting all of it on the B side.
#
# `couple xy` (couple_xy, default on) scales x and y together, which is right
# for an in-plane isotropic surface (cubic (100)/(111), hexagonal (0001)). An
# anisotropic one -- (110) -- relaxes each axis on its own (couple_xy=False).
minimize        1.0e-6 1.0e-8 10000 100000
# minimize advances the step counter by its iteration count. Reset it, or any
# fix ave/time window below never lands on an output step and reads as zero.
reset_timestep  0
velocity        gmobile create {t_init:.2f} {seed} mom yes rot yes dist gaussian
fix             relax gmobile npt temp {temperature:.2f} {temperature:.2f} {damp_ps:.4f} \
                {couple}x 0.0 0.0 {pdamp_ps:.4f} y 0.0 0.0 {pdamp_ps:.4f}
# Sample often enough to SEE the box converge. Inheriting a coarse interval
# from an earlier stage left two samples across 30 000 steps, which cannot
# distinguish a converged box from one still drifting -- and the relaxed
# in-plane constant is the number everything downstream inherits.
thermo          {relax_thermo}
thermo_style    custom step temp press pxx pyy pzz lx ly
# The in-plane box oscillates under the barostat (period ~ps). It is set to
# its MEAN over the second half before the barostat comes off; stopping it
# mid-swing froze a ~0.1 % strain, ~0.2 GPa, into every later stage (open
# issue P1-13).
variable        lxv equal lx
variable        lyv equal ly
fix             boxav all ave/time 10 {nrep} {relax_steps} v_lxv v_lyv
{piston_on}run             {relax_steps}
unfix           relax
change_box      all x final $(xlo) $(xlo+f_boxav[1]) y final $(ylo) $(ylo+f_boxav[2]) remap units box
unfix           boxav
# The flux is power / area, and relaxation changes the area (Si/Ge: +5 %).
# The measurement reads THIS line, never the as-built cross-section.
print           "OPENKAPITZA_BOX lx $(lx:%.6f) ly $(ly:%.6f)"
{piston_off}thermo_style    custom step temp press pe ke etotal
"""

# The top wall as a rigid piston along z, so the cell relaxes to sigma_zz = 0.
# setforce zeroes x and y and leaves z alone (NULL); aveforce then gives every
# wall atom the group's MEAN z-force, so the wall translates as one body and
# stops when the net force on it vanishes. Viscous damping kills the
# oscillation (time constant {damp_ps} ps). Defined in this order on purpose:
# setforce runs first, aveforce averages what it leaves.
# (production) Pzz from the forces on the two frozen walls, their mean.
SZZ_NOTE = """\
# Pzz comes from the forces on the two frozen walls, not the virial, which
# also counts the stress locked inside those walls (KB 60).
"""
SZZ_FROM_WALLS = "0.5*(f_freeze_hi[3]-f_freeze_lo[3])/(lx*ly)*1602176.6"

PISTON_ON = """\
unfix           freeze
fix             freeze_lo gwall_lo setforce 0.0 0.0 0.0
fix             freeze_hi gwall_hi setforce 0.0 0.0 NULL
{piston_force}fix             piston gwall_hi aveforce NULL NULL {piston_fz}
fix             piston_nve gwall_hi nve
fix             piston_damp gwall_hi viscous {gamma:.6e}
variable        zwall equal bound(gwall_hi,zmin)
# The cell breathes along z (period ~10 ps for a 20 nm Si/Ge slab), so the
# wall is frozen at its MEAN position over the second half, not wherever the
# oscillation leaves it -- the latter left up to +/-0.3 GPa in the first test.
fix             zav all ave/time 10 {nrep} {relax_steps} v_zwall
# Mean Pzz over the same window, printed below so the measurement can judge
# whether the column had settled (NEMD_RELAX_UNSETTLED). Read as the force on
# the frozen bottom wall over the area, in bar (compression positive): the
# virial `pzz` also counts the stress locked inside the frozen walls, which
# shifted a 21 nm water cell by +0.30 GPa at zero load (KB 60).
variable        pzzv equal -f_freeze_lo[3]/(lx*ly)*1602176.6
fix             pzzav all ave/time 10 {nrep} {relax_steps} v_pzzv
thermo_style    custom step temp press pxx pyy pzz lx ly v_zwall
"""

PISTON_OFF = """\
# Set the wall to its mean position by stretching the WHOLE column, not by
# moving the wall alone: every mobile atom moves in proportion to its height
# between the frozen bottom wall and the top wall. Moving only the wall drove
# it 6.8 A into the atoms below in a 64 nm cell (lost atoms, KB 16); the ramp
# is safe for any correction and the same as before for a small one.
variable        wfix_dz equal $(f_zav-v_zwall)
variable        wfix_lo equal $(bound(gwall_lo,zmax))
variable        wfix_hi equal $(bound(gwall_hi,zmin))
print           "OPENKAPITZA_WALLFIX dz ${{wfix_dz}} pzz_mean_bar $(f_pzzav:%.2f) from wall"
displace_atoms  gmobile ramp z 0.0 ${{wfix_dz}} z ${{wfix_lo}} ${{wfix_hi}} units box
displace_atoms  gwall_hi move 0.0 0.0 ${{wfix_dz}} units box
unfix           pzzav
unfix           zav
unfix           piston_damp
unfix           piston_nve
unfix           piston
unfix           freeze_hi
velocity        gwall_hi set 0.0 0.0 0.0 units box
fix             freeze_hi gwall_hi setforce 0.0 0.0 0.0
group           gside_a type {types_a}
group           gside_b type {types_b}
print           "OPENKAPITZA_RELAXED wall_hi_zmin $(bound(gwall_hi,zmin):%.4f) top_a $(bound(gside_a,zmax):%.4f) bottom_b $(bound(gside_b,zmin):%.4f)"
# The structure actually measured: relaxation can close a gap or form bonds,
# so the interface chemistry is re-measured on this, not on the input.
write_data      relaxed.data
"""

# Uniaxial-strain loading (spot_pressure_mode="strain"): the in-plane box has
# just been relaxed with the piston UNLOADED and set to its mean; now hold it
# and load the piston. The equal-style pfz is redefined in place, so the
# aveforce already on the wall picks the load up. The wall's mean position is
# re-averaged over this stage only.
LOAD_STAGE = """\
# ---- uniaxial-strain load: in-plane box held at its unloaded size ----------
# Spot pressure {pressure:g} GPa; lateral stress builds to ~C12/C11 * P.
variable        pfz equal -{p:.8e}*lx*ly/count(gwall_hi)
unfix           zav
unfix           pzzav
fix             relax_load gmobile nvt temp {temperature:.2f} {temperature:.2f} {damp_ps:.4f}
fix             zav all ave/time 10 {nrep} {load_steps} v_zwall
fix             pzzav all ave/time 10 {nrep} {load_steps} v_pzzv
thermo          {load_thermo}
run             {load_steps}
unfix           relax_load
print           "OPENKAPITZA_LOADED mode strain pressure_GPa {pressure:g}"
"""

# The spot-pressure template that used to live here is deliberately gone, not
# commented out, so it cannot be re-enabled by deleting a guard. It emitted
#     fix ... npt temp ... z <P> <P> <Pdamp>
# which LAMMPS rejects outright ("Cannot use fix npt on a non-periodic z
# dimension"), and before that a literal backslash it read as an npt keyword.
# Correct approach when someone builds it: leave the bottom wall fixed, make
# the top wall mobile in z, and apply a force per wall atom summing to
# sigma*A, so the normal stress is imposed rather than barostatted. Until
# then build_input_deck raises NotImplementedError for spot_pressure_GPa.


# amu * A/ps^2 in eV/A: the mass-acceleration unit of LAMMPS `metal` units.
AMU_A_PS2_IN_EV_A = 1.0364269e-4


def headroom(spec: NEMDSpec) -> float:
    """Empty space above the built cell, in metres, for the piston to move into.

    The largest plausible expansion is the B side relaxing from the shared
    lattice constant to its own: |a_b/a_used - 1| of its length. Twice that,
    and never less than 0.5 nm.
    """
    vacuum = spec.ttm.vacuum_min_ang * 1e-10 if spec.ttm is not None else 0.0
    if not spec.relax_z:
        return vacuum
    g = spec.geometry
    if spec.heterostructure:
        sa, sb = spec.lattice_strain
        strain = abs(sa) + abs(sb) + 0.02      # plus z mismatch at the interface
    else:
        strain = abs(spec.lattice_b / spec.lattice_used - 1.0) + abs(
            spec.lattice_a / spec.lattice_used - 1.0)
    # Periodic z (TTM): the vacuum guard comes on top of the piston's travel.
    return max(0.5e-9, 2.0 * strain * (g.bulk_a_length + g.bulk_b_length)) + vacuum


def _relax_steps(spec: NEMDSpec) -> int:
    """Relaxation length, scaled with the column for a piston relaxation and
    rounded up to a multiple of 20, so the averaging windows (every 10 steps,
    over the second half) tile it exactly."""
    steps = spec.relax_steps
    if spec.relax_z and spec.relax_scale_with_length and spec.relax_ref_length > 0:
        column = spec.geometry.bulk_a_length + spec.geometry.bulk_b_length
        # whole multiples, so a load stage that divides relax_steps still divides it
        steps *= max(1, math.ceil(column / spec.relax_ref_length - 1e-9))
    return max(20, -(-steps // 20) * 20)


def anneal_steps(spec: NEMDSpec) -> tuple[int, int]:
    """(hot, cool) steps of the face anneal, each a whole multiple of the
    relaxation stage so the stage's averaging windows stay aligned (0, 0: none)."""
    if not spec.anneal_K or not spec.relax_structure:
        return 0, 0
    r = _relax_steps(spec)

    def whole(ps):
        n = ps * 1000.0 / spec.timestep_fs
        return max(1, int(-(-n // r))) * r
    return whole(spec.anneal_ps), whole(spec.anneal_cool_ps)


def relax_steps(spec: NEMDSpec) -> int:
    """The relaxation length the deck will actually run (0 without relaxation)."""
    return (_relax_steps(spec) + sum(anneal_steps(spec))) if spec.relax_structure else 0


GPA_TO_EV_A3 = 1.0 / 160.21766208


def _piston_load(spec: NEMDSpec) -> dict[str, str]:
    """The piston's per-atom z-force: zero, or the spot pressure.

    fix aveforce adds its value to EVERY wall atom after averaging, so the
    total load is that value times the wall atom count. For a compressive
    stress P on area lx*ly, each atom gets -P*lx*ly/N (downward: the wall
    pushes on the slab). Written as an equal-style variable so it follows the
    in-plane box as it relaxes.
    """
    if not spec.spot_pressure_GPa:
        return {"piston_force": "", "piston_fz": "0.0"}
    if spec.spot_pressure_mode == "strain":
        # Relax the in-plane box unloaded first; LOAD_STAGE applies the load.
        return {"piston_force": ("# Uniaxial strain: unloaded while the in-plane box relaxes.\n"
                                 "variable        pfz equal 0.0\n"),
                "piston_fz": "v_pfz"}
    p = spec.spot_pressure_GPa * GPA_TO_EV_A3
    return {
        "piston_force": (
            f"# Spot pressure {spec.spot_pressure_GPa:g} GPa as a load on the piston\n"
            f"# (uniaxial stress: in-plane barostat stays at zero).\n"
            f"variable        pfz equal -{p:.8e}*lx*ly/count(gwall_hi)\n"),
        "piston_fz": "v_pfz",
    }


def _load_steps(spec: NEMDSpec) -> int:
    """Loaded-stage length. fix ave/time fires on multiples of its Nfreq and
    the stage starts at step relax_steps, so it must divide relax_steps or the
    wall average is never evaluated where PISTON_OFF reads it."""
    relax = _relax_steps(spec)
    steps = max(20, -(-(spec.load_steps or relax) // 20) * 20)
    if relax % steps:
        raise ValueError(f"load_steps {steps} must divide relax_steps {relax} "
                         f"(the wall average fires on multiples of its window)")
    return steps


def _load_stage(spec: NEMDSpec) -> str:
    """The loaded stage of a uniaxial-strain run; empty otherwise."""
    if not (spec.spot_pressure_GPa and spec.spot_pressure_mode == "strain"):
        return ""
    steps = _load_steps(spec)
    return LOAD_STAGE.format(pressure=spec.spot_pressure_GPa,
                             p=spec.spot_pressure_GPa * GPA_TO_EV_A3,
                             temperature=spec.temperature,
                             damp_ps=spec.damping_fs * FS_TO_PS,
                             nrep=steps // 20, load_steps=steps,
                             load_thermo=max(1, steps // 20))


def _piston_gamma(spec: NEMDSpec) -> float:
    """Per-atom viscous coefficient giving a damping time of piston_damp_ps."""
    mass = spec.mass_b          # the top wall sits on side B
    return mass * AMU_A_PS2_IN_EV_A / spec.piston_damp_ps


def _pair_block_rest(block: str) -> str:
    """The pair_coeff (and pair_modify) lines of a pair block: everything after
    its leading pair_style line, which fills the template's pair_style slot."""
    lines = [ln for ln in block.strip().splitlines() if ln.strip()]
    if not lines[0].startswith("pair_style"):
        raise ValueError("pair_block must start with a pair_style line")
    return "\n".join(lines[1:])


EV_PER_PS_IN_W = 1.602176634e-7


def heat_power_ev_ps(spec: NEMDSpec, area_m2: float) -> float:
    """fix heat power (eV/ps) for the imposed flux over this cross-section."""
    if not spec.imposed_flux or spec.imposed_flux <= 0:
        raise ValueError(f"flux_mode {spec.flux_mode!r} needs a positive imposed_flux (W/m^2)")
    return spec.imposed_flux * area_m2 / EV_PER_PS_IN_W


def _reservoir_blocks(spec: NEMDSpec, area_m2: float) -> tuple[str, str]:
    """(reservoir fix lines, ehot/ecold variable lines) for the flux mode."""
    if spec.flux_mode == "langevin":
        d = spec.damping_fs * FS_TO_PS
        return (f"fix             hot  ghot  langevin {spec.t_hot:.2f} {spec.t_hot:.2f} {d:.4f} "
                f"{spec.seed + 1} tally yes\n"
                f"fix             cold gcold langevin {spec.t_cold:.2f} {spec.t_cold:.2f} {d:.4f} "
                f"{spec.seed + 2} tally yes",
                "variable        ehot  equal f_hot\nvariable        ecold equal f_cold")
    if spec.flux_mode in ("heat", "ehex"):
        if spec.ttm is not None:
            raise ValueError(f"flux_mode {spec.flux_mode!r} is not combined with TTM")
        f = heat_power_ev_ps(spec, area_m2)
        dt = spec.timestep_fs * FS_TO_PS
        style = spec.flux_mode
        note = ("" if style == "heat" else
                "# eHEX (Wirnsberger et al. 2015): HEX plus a coordinate correction\n"
                "# that removes its slow energy drift.\n")
        return (f"# Imposed flux {spec.imposed_flux:.4g} W/m^2 = {f:.6g} eV/ps over the\n"
                f"# cross-section: exact, so the flux carries no thermostat noise.\n"
                f"{note}"
                f"fix             hot  ghot  {style} 1 {f:.8g}\n"
                f"fix             cold gcold {style} 1 {-f:.8g}",
                # cumulative energy in and out, from the production clock
                f"variable        ehot  equal {f:.8g}*step*{dt!r}\n"
                f"variable        ecold equal {-f:.8g}*step*{dt!r}")
    raise ValueError(f"unknown flux_mode {spec.flux_mode!r}")


def _equil_blocks(spec: NEMDSpec) -> tuple[str, str]:
    d = spec.damping_fs * FS_TO_PS
    T = spec.temperature
    if not spec.presplit_K:
        return (f"fix             equil gmobile nvt temp {T:.2f} {T:.2f} {d:.4f}",
                "unfix           equil")
    zi = spec.geometry.interface_z * M_TO_ANG
    ta, tb = T + spec.presplit_K / 2, T - spec.presplit_K / 2
    return (f"# Pre-split: each side starts at its expected steady temperature.\n"
            f"region          eq_lo block INF INF INF INF INF {zi:.4f} units box\n"
            f"group           eq_lo_all region eq_lo\n"
            f"group           eq_a intersect eq_lo_all gmobile\n"
            f"group           eq_b subtract gmobile eq_a\n"
            f"fix             equil   eq_a nvt temp {ta:.2f} {ta:.2f} {d:.4f}\n"
            f"fix             equil_b eq_b nvt temp {tb:.2f} {tb:.2f} {d:.4f}",
            "unfix           equil\nunfix           equil_b")


def intermix_layers_plan(spec: NEMDSpec) -> list[tuple[float, int, float]]:
    """(layer z in A, type converted TO, fraction) for each mixed layer, bottom up."""
    n = spec.intermix_layers
    if n <= 0:
        return []
    if n % 2:
        raise ValueError("intermix_layers must be even (half on each side of the plane)")
    d = spec.lattice_used * M_TO_ANG / 4.0           # (100) layer spacing, diamond
    z_if = spec.geometry.interface_z * M_TO_ANG
    k_top_a = math.floor(z_if / d - 1e-6)
    if abs(k_top_a * d - z_if) < 1e-6:               # a layer exactly on the plane is B's
        k_top_a -= 1
    layers = [k_top_a - n // 2 + 1 + j for j in range(n)]
    out = []
    for j, k in enumerate(layers):
        c_ge = (j + 0.5) / n
        out.append((k * d, 2, c_ge) if j < n // 2 else (k * d, 1, 1.0 - c_ge))
    return out


def _side_regions(spec: NEMDSpec) -> str:
    """Region definitions of the two sides: flat, or a square-wave step."""
    g = spec.geometry
    z_if = g.interface_z * M_TO_ANG
    nz = g.total_length * M_TO_ANG
    if not spec.interface_steps:
        return SIDE_REGIONS_FLAT.format(interface_ang=z_if, nz_ang=nz)
    if spec.intermix_layers:
        raise ValueError("interface_steps and intermix_layers are not combined")
    h_layers, periods = spec.interface_steps
    d = spec.lattice_used * M_TO_ANG / 4.0
    h = h_layers * d
    W = spec.snapped_cross_section * M_TO_ANG
    cells = round(W / (spec.lattice_used * M_TO_ANG))
    if periods < 1 or cells % (2 * periods):
        raise ValueError(f"{periods} step periods do not divide the {cells}-cell width "
                         f"into whole-cell terraces")
    P = W / periods
    # Boundaries sit an eighth of a cell off the atom columns (diamond columns
    # are a/4 apart along x): a block region is inclusive, so a boundary ON a
    # column would put those atoms in both sides. The last high terrace wraps
    # across x = 0.
    off = spec.lattice_used * M_TO_ANG / 8.0
    a_parts, b_parts = [], []
    lines = [f"# Stepped interface: {periods} period(s) of {P:.3f} A along x; side A is",
             f"# {h_layers} (100) layers ({h:.3f} A) higher on half of each period (KB 33)."]
    for k in range(periods):
        x0, xm = k * P + off, k * P + P / 2 + off
        x1 = "INF" if k == periods - 1 else f"{(k + 1) * P + off:.4f}"
        segs = [("l", f"{x0:.4f}", f"{xm:.4f}", z_if), ("h", f"{xm:.4f}", x1, z_if + h)]
        if k == periods - 1:
            segs.append(("w", "INF", f"{off:.4f}", z_if + h))
        for tag, lo, hi, z in segs:
            lines += [f"region          sa{k}{tag} block {lo} {hi} INF INF INF {z:.4f} units box",
                      f"region          sb{k}{tag} block {lo} {hi} INF INF {z:.4f} {nz:.4f} "
                      f"units box"]
            a_parts.append(f"sa{k}{tag}")
            b_parts.append(f"sb{k}{tag}")
    lines += [f"region          side_a union {len(a_parts)} {' '.join(a_parts)}",
              f"region          side_b union {len(b_parts)} {' '.join(b_parts)}"]
    return "\n".join(lines) + "\n"


def _intermix_block(spec: NEMDSpec) -> str:
    plan = intermix_layers_plan(spec)
    if not plan:
        return ""
    if spec.heterostructure:
        raise ValueError("intermix_layers is implemented for the single-lattice build only")
    d = spec.lattice_used * M_TO_ANG / 4.0
    lines = [f"# Intermixed interface: {len(plan)} (100) layers, linear Ge fraction across",
             "# them (KB 30). Side groups are fixed geometrically BEFORE the swap, so",
             "# the relaxed plane is still located by where the atoms started.",
             "group           geo_a region side_a",
             "group           geo_b region side_b"]
    for i, (z, to, frac) in enumerate(plan):
        lines.append(f"region          mix{i} block INF INF INF INF {z - d / 2:.4f} {z + d / 2:.4f} "
                     f"units box")
        lines.append(f"set             region mix{i} type/ratio {to} {frac:.6f} "
                     f"{spec.intermix_seed + i}")
    return "\n".join(lines) + "\n"


TALLY_FILE = "interface_flux.dat"


def _tally_block(spec: NEMDSpec) -> str:
    """Production lines for the direct interfacial heat flow, or ''."""
    if not spec.interface_tally:
        return ""
    if not spec.pair_block or "lj/" not in spec.pair_block:
        raise ValueError("interface_tally needs a pairwise coupling across the interface "
                         "(a non-bonded cell); a Tersoff bond is many-body and is not tallied")
    ta = " ".join(str(t) for t in spec.types_a)
    tb = " ".join(str(t) for t in spec.types_b)
    n = max(1, spec.profile_every // 10)
    return (
        "# Direct interfacial heat flow (TALLY): Q into the first group from the\n"
        "# second, through pair forces only (no convective term), in eV/ps.\n"
        "#   q_into_b : into everything not on side A, from side A (the A face)\n"
        "#   q_into_bs: into side B's solid, from everything else (the B face)\n"
        "# With no gas layer the two are the same; with one, each face is seen.\n"
        f"group           tal_a type {ta}\n"
        "group           tal_nota subtract all tal_a\n"
        f"group           tal_b type {tb}\n"
        "group           tal_notb subtract all tal_b\n"
        "compute         q_into_b  tal_nota heat/flux/virial/tally tal_a\n"
        "compute         q_into_bs tal_b heat/flux/virial/tally tal_notb\n"
        f"fix             iflux all ave/time 10 {n} {n * 10} c_q_into_b c_q_into_bs "
        f"file {TALLY_FILE}\n")


GAS_MSD_FILE = "gas_msd.dat"


def _gas_block(spec: NEMDSpec) -> str:
    """Production lines recording the gas layer's mean-square displacement."""
    if not spec.gas_type:
        return ""
    return (
        "# Gas-layer mobility: mean-square displacement from the start of\n"
        "# production (unwrapped; centre-of-mass drift removed), in A^2.\n"
        f"group           ggas type {' '.join(map(str, spec.gas_type)) if isinstance(spec.gas_type, (tuple, list)) else spec.gas_type}\n"
        "compute         gmsd ggas msd com yes\n"
        f"fix             gasmsd all ave/time {spec.profile_every} 1 {spec.profile_every} "
        f"c_gmsd[1] c_gmsd[2] c_gmsd[3] file {GAS_MSD_FILE}\n")


def profile_window(spec: NEMDSpec) -> int:
    """Steps per temperature-profile frame (Nfreq of the production ave/chunk)."""
    return max(spec.profile_every,
               (spec.production_steps // spec.profile_frames // spec.profile_every)
               * spec.profile_every)


def checkpoint_every(spec: NEMDSpec) -> int:
    """Steps between production restart files; 0 when the deck writes none."""
    if spec.ttm is not None or getattr(spec, "checkpoint_frames", 0) <= 0:
        return 0
    return profile_window(spec) * spec.checkpoint_frames


def _build_input_deck_raw(spec: NEMDSpec) -> str:
    """Render the LAMMPS input deck for this run."""
    g = spec.geometry
    a = M_TO_ANG

    if not spec.types_a or not spec.types_b or set(spec.types_a) & set(spec.types_b):
        raise ValueError(f"types_a {spec.types_a} and types_b {spec.types_b} must be "
                         f"non-empty and disjoint: they define the two sides")
    if spec.structure_mode == "build" and (tuple(spec.types_a), tuple(spec.types_b)) != ((1,), (2,)):
        raise ValueError("built cells have one type per side: types_a=(1,), types_b=(2,)")

    relax_block = ""
    # Read-in structures (e.g. Si/a-SiO2 from md.structure.interface) relax the
    # same way; the data file must carry the piston headroom in its box.
    if spec.relax_structure:
        relax_block = RELAX_BLOCK.format(
            temperature=spec.temperature,
            t_init=2.0 * spec.temperature,
            seed=spec.seed,
            damp_ps=spec.damping_fs * FS_TO_PS,
            pdamp_ps=10 * spec.damping_fs * FS_TO_PS,
            couple="couple xy " if spec.couple_xy else "",
            relax_steps=_relax_steps(spec),
            # At least 20 samples, so a drifting box is visible.
            relax_thermo=max(1, _relax_steps(spec) // 20),
            nrep=_relax_steps(spec) // 20,
            piston_on=(PISTON_ON.format(damp_ps=spec.piston_damp_ps,
                                        gamma=_piston_gamma(spec),
                                        relax_steps=_relax_steps(spec),
                                        nrep=_relax_steps(spec) // 20,
                                        **_piston_load(spec))
                       if spec.relax_z else ""),
            piston_off=(_load_stage(spec) + PISTON_OFF.format(types_a=" ".join(map(str, spec.types_a)),
                                          types_b=" ".join(map(str, spec.types_b)))
                        if spec.relax_z else ""),
        )

    pressure_block = ""
    if spec.spot_pressure_mode not in ("stress", "strain"):
        raise ValueError(f"spot_pressure_mode must be 'stress' or 'strain', "
                         f"not {spec.spot_pressure_mode!r}")
    if spec.spot_pressure_GPa and not (spec.relax_structure and spec.relax_z):
        # The load is applied by the piston, so it needs the piston. (The
        # first implementation barostatted z with `fix npt`, which LAMMPS
        # rejects on a non-periodic dimension; it had never been run.)
        raise ValueError(
            "spot_pressure_GPa needs relax_structure=True and relax_z=True: the "
            "load is the force on the piston wall."
        )
    if spec.structure_mode == "build" and spec.heterostructure:
        na, nb = spec.lateral_cells
        w = spec.snapped_cross_section * M_TO_ANG
        sa, sb = spec.lattice_strain
        lay = hetero_layout(spec)
        structure_block = HETERO_BLOCK.format(
            style_a=spec.lattice_style_a, style_b=spec.lattice_style_b,
            na=na, nb=nb, strain_a=sa, strain_b=sb, cross_ang=w,
            headroom_ang=headroom(spec) * M_TO_ANG,
            box_z_ang=(g.total_length + headroom(spec)) * M_TO_ANG,
            sxa=w / na, sxb=w / nb,
            aza=spec.lattice_a * M_TO_ANG, azb=spec.lattice_b * M_TO_ANG,
            basis_a=_basis_lines(spec.lattice_style_a),
            basis_b=_basis_lines(spec.lattice_style_b),
            cut_a=lay["cut_a"], start_b=lay["start_b"], origin_b=lay["origin_b"],
            nz_ang=g.total_length * M_TO_ANG,
            mass_a=spec.mass_a, mass_b=spec.mass_b,
        )
    elif spec.structure_mode == "build":
        a_ang = spec.lattice_used * M_TO_ANG
        sa, sb = spec.lattice_strain
        structure_block = BUILD_BLOCK.format(
            side_regions=_side_regions(spec),
            lattice_ang=a_ang,
            cross_ang=spec.snapped_cross_section * M_TO_ANG,
            nz_ang=g.total_length * M_TO_ANG,
            box_z_ang=(g.total_length + headroom(spec)) * M_TO_ANG,
            headroom_ang=headroom(spec) * M_TO_ANG,
            interface_ang=g.interface_z * M_TO_ANG,
            mass_a=spec.mass_a, mass_b=spec.mass_b,
            strain_a=sa, strain_b=sb,
        )
        structure_block += _intermix_block(spec)
    elif spec.structure_mode == "read_data":
        structure_block = READ_DATA_BLOCK.format(data_file=spec.data_file)
    else:
        raise ValueError(f"unknown structure_mode {spec.structure_mode!r}")

    # Resolve the pair_coeff labels against the potential file whenever it is
    # readable. Falling straight back to the bare chemical symbols is what
    # produced `pair_coeff * * SiCGe.tersoff Si Ge` -- a deck LAMMPS rejects,
    # because that file's labels are Si(D) and Ge. The interrogation used to
    # live only in scripts/smoke_lammps.py, so anyone driving the library
    # directly got the invalid deck with nothing to warn them.
    pair_labels = spec.pair_elements
    if pair_labels is None:
        try:
            pair_labels = resolve_pair_elements(
                locate_potential(spec.pair_file, spec.potential_dir),
                spec.element_a, spec.element_b,
            )
        except (OSError, ValueError):
            # Unreadable (generating decks away from the potentials) or no
            # complete pair. Fall back to the bare symbols so deck generation
            # still works offline; check_spec raises the flag that says this
            # was not verified, and validate_deck cannot know either way.
            pair_labels = (spec.element_a, spec.element_b)

    # Emit several frames rather than one average over everything: the
    # extractor uses the last, and the earlier ones make drift visible if the
    # run had not actually reached steady state.
    window = max(
        spec.profile_every,
        (spec.production_steps // spec.profile_frames // spec.profile_every)
        * spec.profile_every,
    )
    n_samples = max(1, window // spec.profile_every)
    ckpt = checkpoint_every(spec)
    eq_fixes, eq_unfix = _equil_blocks(spec)
    res_fixes, res_vars = _reservoir_blocks(spec, (spec.snapped_area if spec.structure_mode == "build"
                                                   else g.area))
    if ckpt:
        checkpoint_on = (
            "# Checkpoints: a restart file at every profile-frame boundary, named by\n"
            "# timestep, so a killed run resumes (md/checkpoint.py) instead of\n"
            "# starting over. The job loop keeps the newest two.\n"
            f"restart         {ckpt} restart.*.bin\n")
        checkpoint_off = "restart         0\n"
    else:
        checkpoint_on = checkpoint_off = ""

    return DECK.format(
        checkpoint_on=checkpoint_on,
        szz_note=SZZ_NOTE if spec.relax_structure and spec.relax_z else "",
        szz=(SZZ_FROM_WALLS if spec.relax_structure and spec.relax_z else "pzz*v_slabf"),
        reservoir_fixes=res_fixes,
        equil_fixes=eq_fixes,
        equil_unfix=eq_unfix,
        reservoir_vars=res_vars,
        reservoir_thermo="f_hot f_cold" if spec.flux_mode == "langevin" else "v_ehot v_ecold",
        checkpoint_off=checkpoint_off,
        structure_block=structure_block,
        atom_style=spec.atom_style,
        molecular_block=(spec.molecular_block.rstrip("\n") + "\n") if spec.molecular_block else "",
        element_a=spec.element_a,
        element_b=spec.element_b,
        pair_style=(spec.pair_block.strip().splitlines()[0].split(None, 1)[1]
                    if spec.pair_block else spec.pair_style),
        pair_file=spec.pair_file,
        pair_coeff_line=(_pair_block_rest(spec.pair_block) if spec.pair_block else f"pair_coeff      * * {spec.coeff_args}" if spec.coeff_args
                         else f"pair_coeff      * * {spec.pair_file} "
                              f"{pair_labels[0]} {pair_labels[1]}"),
        timestep_ps=spec.timestep_fs * FS_TO_PS,
        damp_ps=spec.damping_fs * FS_TO_PS,
        z_wall_lo=g.wall_thickness * a,
        z_hot_end=g.z_bulk_a_start * a,
        z_cold_start=g.z_bulk_b_end * a,
        z_cold_end=g.z_cold_end * a,
        t_init=2.0 * spec.temperature,       # equipartition halves it
        temperature=spec.temperature,
        t_hot=spec.t_hot,
        t_cold=spec.t_cold,
        seed=spec.seed,
        seed_hot=spec.seed + 1,
        seed_cold=spec.seed + 2,
        equilibrate_steps=spec.equilibrate_steps,
        steady_steps=spec.steady_steps,
        production_steps=spec.production_steps,
        profile_every=spec.profile_every,
        n_profile_samples=n_samples,
        profile_window=window,
        bin_width=g.bin_width * a,
        area=(spec.snapped_area if spec.structure_mode == "build" else g.area),
        interface_ang=g.interface_z * a,
        pressure_block=pressure_block,
        relax_block=relax_block,
        boundary="p p p" if spec.ttm is not None else "p p f",
        boundary_note=("z is PERIODIC for fix ttm/thermal; a vacuum gap above the top wall "
                       "(checked below) stops heat crossing the z-boundary."
                       if spec.ttm is not None else
                       "z is NON-PERIODIC so heat cannot short-circuit around the box."),
        ttm_block=_ttm_block(spec, window),
        ttm_production=_ttm_production(spec, window, n_samples),
        tally_block=_tally_block(spec),
        gas_block=_gas_block(spec),
    )


def _anneal_block(spec: NEMDSpec, deck: str) -> str:
    """Insert the face anneal before the relaxation run (KB 45)."""
    hot, cool = anneal_steps(spec)
    if not hot:
        return deck
    m = re.search(r"^fix             relax gmobile npt temp (\S+) (\S+) (.*)$", deck, re.M)
    run = f"run             {_relax_steps(spec)}\nunfix           relax\n"
    if not m or run not in deck:
        raise ValueError("anneal_K: no relaxation stage to anneal in")
    T, rest, Th = m.group(1), m.group(3), f"{spec.anneal_K:.2f}"
    block = (f"# ---- face anneal (KB 45): {hot} steps at {Th} K, cooled over {cool}, under the\n"
             f"# same barostat and load, so the faces reconstruct before anything is set.\n"
             f"unfix           relax\n"
             f"fix             relax gmobile npt temp {Th} {Th} {rest}\n"
             f"run             {hot}\n"
             f"unfix           relax\n"
             f"fix             relax gmobile npt temp {Th} {T} {rest}\n"
             f"run             {cool}\n"
             f"unfix           relax\n"
             f"{m.group(0)}\n"
             f"print           \"OPENKAPITZA_ANNEALED {Th} K\"\n")
    return deck.replace(run, block + run, 1)


def build_input_deck(spec: NEMDSpec) -> str:
    """The LAMMPS input deck for one NEMD run."""
    deck = _anneal_block(spec, _build_input_deck_raw(spec))
    if spec.intermix_layers:
        old = ("group           gside_a type 1\n"
               "group           gside_b type 2\n")
        if old in deck:
            deck = deck.replace(old, "group           gside_a union geo_a\n"
                                     "group           gside_b union geo_b\n")
    return deck


def ttm_box_z(spec: NEMDSpec) -> float:
    """Box height in A that the electron grid divides (fixed after relaxation)."""
    if spec.structure_mode == "build":
        return (spec.geometry.total_length + headroom(spec)) * M_TO_ANG
    if spec.ttm.box_z_ang is None:
        raise ValueError("a read_data TTM cell needs ttm.box_z_ang (the data file's z extent)")
    return spec.ttm.box_z_ang


def _ttm_block(spec: NEMDSpec, window: int) -> str:
    if spec.ttm is None:
        return ""
    from . import ttm as ttm_mod
    if not spec.relax_structure:
        raise ValueError("TTM needs the relaxation stage: the box must be final before "
                         "fix ttm/thermal is defined")
    spec.ttm.resolved()
    return ttm_mod.deck_block(spec, spec.ttm, ttm_box_z(spec), out_every=window) + "\n"


def _ttm_production(spec: NEMDSpec, window: int, n_samples: int) -> str:
    if spec.ttm is None:
        return ""
    from . import ttm as ttm_mod
    return ttm_mod.production_block(spec, spec.ttm, ttm_box_z(spec), spec.profile_every,
                                    n_samples, window)


def ttm_properties(spec: NEMDSpec) -> str:
    """Contents of ttm_props.in for a TTM deck (write it beside nemd.in)."""
    from . import ttm as ttm_mod
    return ttm_mod.properties_file(spec, spec.ttm, ttm_box_z(spec))


def validate_deck(deck: str) -> list[str]:
    """Structural checks on a generated deck, returned as a list of problems.

    These are argument-order and consistency rules that LAMMPS enforces but
    only discovers at the offending line -- which, for a fix set up after
    equilibration, is minutes into a run. Checking the text costs
    microseconds.

    The rules here are the ones this package has actually got wrong:

    - `fix ave/chunk` takes the chunk ID after Nfreq and before the values.
      Omitting it makes LAMMPS read the first value as the chunk ID and fail
      with "No values from computes, fixes, or variables used".
    - Nfreq must be a multiple of Nevery, and Nevery*Nrepeat must not exceed
      Nfreq, or the averaging window does not fit.
    - z must be non-periodic, or heat short-circuits around the box and the
      measured conductance is meaningless rather than merely wrong.
    """
    problems: list[str] = []

    # LAMMPS continues a line with '&', not a backslash: a trailing '\' reaches
    # LAMMPS as an argument ("Unknown fix ave/time keyword \", KB 28).
    for ln in deck.splitlines():
        if ln.rstrip().endswith("\\"):
            problems.append(f"backslash continuation (LAMMPS uses '&'): {ln.strip()[:60]}")
    joined = deck.replace("&\n", " ")
    lines = [ln.split("#", 1)[0].strip() for ln in joined.splitlines()]
    lines = [ln for ln in lines if ln]

    chunk_ids = {
        parts[1]
        for parts in (ln.split() for ln in lines)
        if len(parts) > 3 and parts[0] == "compute" and "chunk/atom" in parts
    }

    for ln in lines:
        parts = ln.split()
        if parts[0] != "fix" or "ave/chunk" not in parts:
            continue
        i = parts.index("ave/chunk")
        tail = parts[i + 1:]
        if len(tail) < 4:
            problems.append(f"ave/chunk has too few arguments: {ln}")
            continue
        try:
            nevery, nrepeat, nfreq = (int(x) for x in tail[:3])
        except ValueError:
            problems.append(f"ave/chunk Nevery/Nrepeat/Nfreq not integers: {ln}")
            continue
        chunk_id = tail[3]
        if chunk_id not in chunk_ids:
            problems.append(
                f"ave/chunk chunk ID {chunk_id!r} is not a compute chunk/atom "
                f"(known: {sorted(chunk_ids) or 'none'}); the chunk ID must "
                f"come straight after Nfreq"
            )
        if len(tail) < 5 or tail[4] in ("file", "ave", "norm", "title1"):
            problems.append(f"ave/chunk names no value to average: {ln}")
        if nevery <= 0 or nfreq % nevery:
            problems.append(
                f"ave/chunk Nfreq ({nfreq}) must be a multiple of Nevery "
                f"({nevery})"
            )
        elif nevery * nrepeat > nfreq:
            problems.append(
                f"ave/chunk Nevery*Nrepeat ({nevery * nrepeat}) exceeds Nfreq "
                f"({nfreq}); the averaging window does not fit"
            )

    # An ave/chunk whose averaging window predates the fix writes nothing at
    # all -- the file is created with a header and left empty. Guard it by
    # requiring the clock to be reset before the fix is defined.
    chunk_at = next(
        (i for i, ln in enumerate(lines)
         if ln.startswith("fix") and "ave/chunk" in ln),
        None,
    )
    if chunk_at is not None:
        reset_before = any(
            ln.split()[:2] == ["reset_timestep", "0"] for ln in lines[:chunk_at]
        )
        if not reset_before:
            problems.append(
                "no 'reset_timestep 0' before the ave/chunk fix; on a non-zero "
                "starting timestep the averaging window reaches back before "
                "the fix existed and no frame is ever written"
            )

    for ln in lines:
        if ln.startswith("boundary"):
            parts = ln.split()
            ttm_ok = (len(parts) >= 4 and parts[3] == "p" and "ttm/thermal" in deck
                      and "OPENKAPITZA_VACUUM_GAP" in deck
                      and re.search(r'^if "\$\(v_zgap\) <', deck, re.MULTILINE))
            if len(parts) >= 4 and parts[3] != "f" and not ttm_ok:
                # Periodic z is allowed only for fix ttm/thermal (which requires
                # it) and only with the deck's own vacuum-gap guard.
                problems.append(
                    f"z boundary is {parts[3]!r}, not 'f'; a periodic "
                    f"transport direction lets heat bypass the interface"
                )

    if not any(ln.startswith("pair_coeff") for ln in lines):
        problems.append("no pair_coeff line")

    return problems


def check_spec(spec: NEMDSpec, flags: FlagSet) -> None:
    """Pre-flight checks that catch the usual ways a NEMD run is wasted."""
    g = spec.geometry
    if spec.ttm is not None:
        from . import ttm as ttm_mod
        ttm_mod.check(spec, spec.ttm, flags)

    if spec.spot_pressure_GPa:
        flags.add(
            Code.NEMD_SPOT_PRESSURE_MODEL,
            Severity.CAUTION,
            (f"Spot pressure {spec.spot_pressure_GPa:g} GPa is applied as UNIAXIAL "
             f"STRESS: sigma_zz = -P with the in-plane stress held at zero."
             if spec.spot_pressure_mode == "stress" else
             f"Spot pressure {spec.spot_pressure_GPa:g} GPa is applied as UNIAXIAL "
             f"STRAIN: the in-plane box is held at its unloaded size, so lateral "
             f"stress builds to ~C12/C11 * P."),
            remedy=(
                "Under a real asperity the material is partly constrained "
                "laterally by its surroundings, which lies between uniaxial "
                "stress and uniaxial strain. The two bracket the answer: run "
                "the other spot_pressure_mode too and report the bracket if "
                "h_K turns out pressure-sensitive."
            ),
            spot_pressure_GPa=spec.spot_pressure_GPa,
            spot_pressure_mode=spec.spot_pressure_mode,
        )

    bins_per_side = min(g.bulk_a_length, g.bulk_b_length) / g.bin_width
    if bins_per_side < 20:
        flags.add(
            Code.NEMD_FEW_BINS,
            Severity.WARNING,
            f"Only {bins_per_side:.0f} bins span the shorter bulk slab.",
            remedy=(
                "After excluding the near-interface region there will be too "
                "few left to fit. Lengthen the slabs or narrow the bins."
            ),
            bins_per_side=bins_per_side,
        )

    gradient_K_per_m = spec.delta_reservoir / (g.bulk_a_length + g.bulk_b_length)
    if gradient_K_per_m > 2e9:
        flags.add(
            Code.NEMD_FLUX_NONLINEAR,
            Severity.WARNING,
            f"The imposed gradient is {gradient_K_per_m:.2e} K/m, which is "
            f"very steep.",
            remedy=(
                "Steep gradients leave linear response and make h_K look "
                "flux dependent. Reduce the reservoir split or lengthen the "
                "slabs, and confirm with the flux-linearity convergence test."
            ),
            gradient=gradient_K_per_m,
        )

    if spec.delta_reservoir > 0.4 * spec.temperature:
        flags.add(
            Code.NEMD_FLUX_NONLINEAR,
            Severity.WARNING,
            f"Reservoir split of {spec.delta_reservoir:.0f} K is large against "
            f"a mean temperature of {spec.temperature:.0f} K.",
            remedy=(
                "Material properties vary appreciably across the slab, so the "
                "profile will not be linear and the extracted h_K is not a "
                "single-temperature quantity."
            ),
        )

    if spec.structure_mode == "build":
        sa, sb = spec.lattice_strain
        worst = max(abs(sa), abs(sb))
        if worst > 0.01:
            flags.add(
                Code.NEMD_LATTICE_STRAIN,
                Severity.WARNING,
                f"The built cell uses one lattice constant, so the sides carry "
                f"{sa:+.2%} and {sb:+.2%} in-plane strain.",
                remedy=(
                    "Strain of this size shifts phonon frequencies and changes "
                    "h_K. It is the usual simplification for a coherent "
                    "interface, but report it, and use the Phase-2 structure "
                    "module with a strain-minimising supercell when the "
                    "mismatch matters."
                ),
                strain=worst,
            )

    # --- the potential file must actually support the requested pair -------
    # LAMMPS reports a missing triple only when it reaches the pair_coeff
    # line, which for a deck set up after equilibration is minutes into a
    # run. Checking here costs microseconds.
    if spec.coeff_args or spec.pair_style not in ("tersoff", "sw", "tersoff/mod",
                                                   "tersoff/mod/c", "tersoff/zbl"):
        # Triple verification parses three-body parameter files only. Other
        # styles (MEAM, EAM) are gated by measuring a0 and C_ij instead.
        flags.add(
            Code.NEMD_POTENTIAL_UNVERIFIED,
            Severity.INFO,
            f"pair_style {spec.pair_style}: element labels are not parsed from "
            f"the file; the potential is checked by the elastic gate instead.",
            remedy="Run scripts/measure_potential_elastic.py on each side first.",
        )
        return
    try:
        triples = potential_triples(
            locate_potential(spec.pair_file, spec.potential_dir)
        )
    except OSError:
        flags.add(
            Code.NEMD_POTENTIAL_UNVERIFIED,
            Severity.WARNING,
            f"Could not read the potential file {spec.pair_file!r}, so the "
            f"pair_coeff labels were not verified against it.",
            remedy=(
                "This is expected when generating decks away from the LAMMPS "
                "potentials directory. Before submitting, re-run this check "
                "where the file exists -- a many-body file names its "
                "parameterisations in the label (Si(D), not Si) and may carry "
                "cross terms for only one of them."
            ),
            pair_file=str(spec.pair_file),
        )
    else:
        pairs = complete_pairs(triples, spec.element_a, spec.element_b)
        labels = sorted({lab for triple in triples for lab in triple})
        if not pairs:
            flags.add(
                Code.NEMD_POTENTIAL_INCOMPLETE,
                Severity.CRITICAL,
                f"{Path(spec.pair_file).name} has no complete set of triples "
                f"for {spec.element_a}/{spec.element_b}. Labels present: "
                f"{labels}.",
                remedy=(
                    "A two-element many-body system needs all eight ordered "
                    "triples over the two labels. LAMMPS will reject this "
                    "deck. Choose a potential that parameterises the pair; do "
                    "not hand-write a cross term."
                ),
                labels=labels,
            )
        elif spec.pair_elements is not None and tuple(spec.pair_elements) not in {
            tuple(p) for p in pairs
        }:
            flags.add(
                Code.NEMD_POTENTIAL_INCOMPLETE,
                Severity.CRITICAL,
                f"pair_elements {tuple(spec.pair_elements)} is not a complete "
                f"pairing in {Path(spec.pair_file).name}. Complete pairings: "
                f"{[tuple(p) for p in pairs]}.",
                remedy=(
                    "The requested labels exist but do not carry every "
                    "required triple -- this is the Si(B)/Si(D) trap, where "
                    "the first label matching 'Si' is not the one with the "
                    "cross terms. Use one of the complete pairings listed."
                ),
                requested=list(spec.pair_elements),
                complete=[list(p) for p in pairs],
            )

    if min(g.bulk_a_length, g.bulk_b_length) < 10e-9:
        flags.add(
            Code.NEMD_SIZE_LIMITED,
            Severity.CAUTION,
            f"Bulk slabs are {min(g.bulk_a_length, g.bulk_b_length) * 1e9:.1f} nm, "
            f"short against the phonon mean free paths in a crystalline solid.",
            remedy=(
                "The apparent conductivity will be size-limited and h_K may "
                "depend on slab length. Run the length convergence test and "
                "extrapolate rather than quoting one box."
            ),
        )


def read_chunk_frames(path: Path | str) -> list[tuple[int, np.ndarray]]:
    """Every frame of a `fix ave/chunk` file: (timestep, rows of coord, count, value).

    Coordinates are left in the file's units (Angstrom).
    """
    frames: list[tuple[int, list[tuple[float, float, float]]]] = []
    with open(Path(path), "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 3:           # frame header: timestep nchunks total
                frames.append((int(float(parts[0])), []))
                continue
            if len(parts) >= 4 and frames:
                frames[-1][1].append((float(parts[1]), float(parts[2]), float(parts[3])))
    return [(step, np.asarray(rows)) for step, rows in frames if rows]


def _profile_from_rows(rows: np.ndarray, geometry: NEMDGeometry,
                       flags: FlagSet) -> TemperatureProfile:
    coord = rows[:, 0] / M_TO_ANG                     # Angstrom -> m
    counts = rows[:, 1]
    temps = rows[:, 2]
    keep = counts > 0
    dropped = int((~keep).sum())
    if dropped:
        flags.add(
            Code.NEMD_FEW_BINS,
            Severity.CAUTION,
            f"{dropped} of {counts.size} bins were empty and have been dropped.",
            remedy=(
                "Empty bins usually mean the binning extends past the slab, or "
                "the structure has a gap. Check the geometry against the data "
                "file."
            ),
            dropped=dropped,
        )
    return TemperatureProfile(
        z=coord[keep],
        T=temps[keep],
        interface_z=geometry.interface_z,
        area=geometry.area,
        counts=counts[keep],
    )


def parse_profile_frames(
    path: Path | str, geometry: NEMDGeometry, flags: FlagSet
) -> list[tuple[int, TemperatureProfile]]:
    """One TemperatureProfile per frame, with the frame's end timestep."""
    frames = read_chunk_frames(path)
    if not frames:
        raise ValueError(f"no chunk data found in {path}")
    return [(step, _profile_from_rows(rows, geometry, flags)) for step, rows in frames]


def parse_profile(
    path: Path | str, geometry: NEMDGeometry, flags: FlagSet, *,
    frames: str = "all",
) -> TemperatureProfile:
    """Read a LAMMPS `fix ave/chunk` file into a TemperatureProfile.

    The format is three comment lines, then per-frame blocks of
    `chunk coord ncount value`.

    `frames="all"` (default) averages every frame, weighted by atom count.
    The deck uses `fix ave/chunk` WITHOUT `ave running`, so each frame is an
    INDEPENDENT average over its own slice of the production window, and
    together they cover exactly the window the flux is measured over.

    This used to keep only the last frame, on the stated belief that earlier
    frames were running averages carrying the transient. They are not: with
    the default `ave one` each frame is its own window. Keeping the last of
    four discarded 75 % of the profile statistics and measured the jump over
    a quarter of the window the flux came from. Whether the production window
    holds a transient is `check_flux_stationarity`'s question, asked of the
    same window. `frames="last"` keeps the old behaviour for comparison.
    """
    raw = read_chunk_frames(path)
    if not raw:
        raise ValueError(f"no chunk data found in {path}")
    if frames == "last":
        return _profile_from_rows(raw[-1][1], geometry, flags)
    if frames != "all":
        raise ValueError("frames must be 'all' or 'last'")
    shapes = {rows.shape for _, rows in raw}
    if len(shapes) != 1:
        raise ValueError(f"frames have different bin counts: {sorted(shapes)}")
    stack = np.stack([rows for _, rows in raw])        # frames x bins x 3
    counts = stack[:, :, 1]
    total = counts.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        temp = np.where(total > 0, (stack[:, :, 2] * counts).sum(axis=0) / total, 0.0)
    rows = np.column_stack([stack[:, :, 0].mean(axis=0), total / len(raw), temp])
    return _profile_from_rows(rows, geometry, flags)


def parse_relaxed_positions(path: Path | str) -> dict[str, float] | None:
    """The piston relaxation's printed positions (Angstrom), or None.

    Keys: wall_hi_zmin, top_a, bottom_b. Present only when relax_z ran.
    """
    import re
    pat = re.compile(r"^OPENKAPITZA_RELAXED wall_hi_zmin (\S+) top_a (\S+) bottom_b (\S+)")
    try:
        with open(Path(path), "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = pat.match(line.strip())
                if m:
                    return {"wall_hi_zmin": float(m.group(1)), "top_a": float(m.group(2)),
                            "bottom_b": float(m.group(3))}
    except OSError:
        return None
    return None


def parse_relax_settle(path: Path | str) -> dict[str, float] | None:
    """How settled the piston relaxation was: the wall correction dz (A) and,
    from decks that print it, the mean Pzz over the averaging window (bar).

    Older decks did not print OPENKAPITZA_WALLFIX; for them dz is read from
    the echoed `displace_atoms gwall_hi move 0.0 0.0 <dz>` line.
    """
    import re
    new = re.compile(r"^OPENKAPITZA_WALLFIX dz (\S+) pzz_mean_bar (\S+)( from wall)?")
    old = re.compile(r"^displace_atoms\s+gwall_hi\s+move\s+0\.0\s+0\.0\s+(-?[\d.eE+-]+)\s+units")
    found = None
    try:
        with open(Path(path), "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                t = line.strip()
                m = new.match(t)
                if m:
                    return {"dz": float(m.group(1)), "pzz_mean_bar": float(m.group(2)),
                            **({"pzz_from_wall": 1.0} if m.group(3) else {})}
                m = old.match(t)
                if m and found is None:
                    try:
                        found = {"dz": float(m.group(1))}
                    except ValueError:
                        pass
    except OSError:
        return None
    return found


def parse_relaxed_box(path: Path | str) -> tuple[float, float] | None:
    """(lx, ly) in Angstrom after relaxation, or None if the deck did not relax."""
    import re
    pat = re.compile(r"^OPENKAPITZA_BOX lx (\S+) ly (\S+)")
    try:
        with open(Path(path), "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = pat.match(line.strip())
                if m:
                    return float(m.group(1)), float(m.group(2))
    except OSError:
        return None
    return None


def parse_log_thermo(path: Path | str) -> list[dict[str, float]]:
    """Thermo rows from a LAMMPS log, as dicts keyed by column name.

    A thermo block is a header line beginning with "Step" followed by numeric
    rows, ending at "Loop time". Several blocks appear in one log, one per
    `run`; all are returned in order.
    """
    rows: list[dict[str, float]] = []
    headers: list[str] | None = None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "Step":
                headers = parts
                continue
            if headers is None:
                continue
            if len(parts) == len(headers) and all(_is_number(p) for p in parts):
                rows.append({h: float(v) for h, v in zip(headers, parts)})
            else:
                headers = None
    return rows


def last_thermo_block(rows: list[dict[str, float]]) -> list[dict[str, float]]:
    """The final thermo block only, split on a non-increasing Step column.

    `parse_log_thermo` flattens every `run` in the log into one list, and
    averaging across all of them mixes stages that describe different
    physics. With relaxation enabled the log now holds minimisation rows at
    6.5 GPa and 540 K alongside production rows at 1.5 GPa and 300 K, so a
    mean over everything described no state the run was ever in -- it
    reported 3.64 GPa for a cell sitting at 1.51 GPa.

    `reset_timestep 0` before production makes the boundary unambiguous.
    """
    if not rows:
        return []
    start = 0
    for i in range(1, len(rows)):
        if rows[i].get("Step", 0) <= rows[i - 1].get("Step", 0):
            start = i
    return rows[start:]


def check_run_health(
    rows: list[dict[str, float]],
    target_temperature: float,
    flags: FlagSet,
    *,
    temperature_tolerance: float = 0.08,
    max_pressure_GPa: float = 1.0,
    use_last_block: bool = True,
    expected_pzz_GPa: float = 0.0,
    lateral_constrained: bool = False,
) -> None:
    """Did the run actually do what the deck asked?

    Two things the first successful shakedown showed are worth checking
    automatically rather than reading off a log by eye.

    A mean temperature well away from the setpoint means equilibration did
    not finish; the system is still converting kinetic to potential energy
    and nothing measured on top of it is a steady state.

    A large internal pressure means the cell is strained. Building both
    sides on one lattice constant put 6.4 GPa into a Si/Ge cell -- the same
    4 % mismatch the strain flag describes, now with a magnitude. Pressure
    of that order shifts phonon frequencies enough to change h_K outright,
    so it is reported as a number rather than a caution.
    """
    if not rows:
        flags.add(
            Code.NEMD_UNEQUILIBRATED,
            Severity.CAUTION,
            "No thermo output could be read from the log, so the run could "
            "not be checked for equilibration or cell stress.",
            remedy="Confirm thermo_style and that the log was captured.",
        )
        return

    # Restrict to the production block: averaging across stages mixes
    # minimisation, relaxation and production, which describe different
    # states. See last_thermo_block.
    if use_last_block:
        rows = last_thermo_block(rows)

    temps = [r["Temp"] for r in rows if "Temp" in r]
    if temps:
        mean_T = sum(temps) / len(temps)
        drift = abs(mean_T - target_temperature) / target_temperature
        if drift > temperature_tolerance:
            flags.add(
                Code.NEMD_UNEQUILIBRATED,
                Severity.WARNING,
                f"Mean temperature over the run was {mean_T:.0f} K against a "
                f"{target_temperature:.0f} K setpoint ({drift * 100:.0f} % off).",
                remedy=(
                    "Equilibration has not finished: the system is still "
                    "relaxing, so the profile measured on top of it is not a "
                    "steady state. Lengthen the equilibration stage, and "
                    "check for stored strain energy draining into the "
                    "kinetic degrees of freedom."
                ),
                mean_T=mean_T,
            )

    # Check the stress COMPONENTS, not just the scalar pressure.
    #
    # `Press` is (Pxx+Pyy+Pzz)/3, so it averages away exactly the anisotropy
    # that matters here. Measured on a relaxed Si/Ge cell: Pxx = Pyy = 0.07
    # GPa but Pzz = 1.51 GPa, giving a mean of 0.55 GPa -- comfortably under a
    # 1 GPa threshold, no flag, while 1.5 GPa of uniaxial stress sits along
    # the TRANSPORT direction. In-plane relaxation cannot fix that, because z
    # is non-periodic and cannot be barostatted; the residual is real and it
    # is the component h_K is most sensitive to.
    #
    # So flag on the worst component when components are reported, and name
    # it. Fall back to the scalar when the thermo style did not include them.
    component_means: dict[str, float] = {}
    for key, slab in (("Pxx", "v_sxx"), ("Pyy", "v_syy"), ("Pzz", "v_szz")):
        # Prefer the slab-volume stress when the deck logged it (see deck).
        values = [r[slab] for r in rows if slab in r] or [r[key] for r in rows if key in r]
        if values:
            component_means[key] = (sum(values) / len(values)) / 1e4
    # Under an applied spot pressure Pzz is SUPPOSED to sit at the load
    # (LAMMPS: positive = compressive). Judge the residual about it.
    if "Pzz" in component_means and expected_pzz_GPa:
        component_means["Pzz"] -= expected_pzz_GPa
    # Uniaxial strain: the in-plane box is held, so sigma_xx, sigma_yy are
    # SUPPOSED to follow the load (~C12/C11 * P; Si(100) ~0.39). Not a residual:
    # check it is physical (same sign, smaller than the load) instead.
    if lateral_constrained and expected_pzz_GPa:
        for key in ("Pxx", "Pyy"):
            if key not in component_means:
                continue
            ratio = component_means.pop(key) / expected_pzz_GPa
            if not 0.0 < ratio < 1.0:
                flags.add(
                    Code.NEMD_CELL_STRESS,
                    Severity.WARNING,
                    f"Under uniaxial strain {key} / P = {ratio:+.2f}; a loaded, "
                    f"laterally held crystal sits between 0 and 1 (~C12/C11).",
                    remedy=("The load stage did not reach the state it claims: "
                            "check that the in-plane box was fixed and the "
                            "load stage long enough for the piston to settle."),
                    **{f"lateral_ratio_{key}": ratio},
                )

    if component_means:
        worst_key = max(component_means, key=lambda k: abs(component_means[k]))
        worst = component_means[worst_key]
        if abs(worst) > max_pressure_GPa:
            detail = ", ".join(f"{k} {v:+.2f}" for k, v in component_means.items())
            along_transport = (
                " This is the transport direction, so h_K is directly "
                "affected." if worst_key == "Pzz" else ""
            )
            flags.add(
                Code.NEMD_CELL_STRESS,
                Severity.WARNING,
                f"Residual stress of {worst:+.2f} GPa along {worst_key[1:]} "
                f"({detail} GPa"
                + (f", Pzz relative to the applied {expected_pzz_GPa:.2f}"
                   if expected_pzz_GPa else "")
                + "); a relaxed crystal sits near zero."
                f"{along_transport}",
                remedy=(
                    "z is non-periodic and cannot be barostatted, but the "
                    "piston relaxation (relax_z=True, the default) removes a z "
                    "residual by letting the top wall find sigma_zz = 0. A "
                    "residual with relax_z on means the relaxation was too "
                    "short or the cell was not built by this package."
                ),
                **{f"stress_{k}": v for k, v in component_means.items()},
            )

    presses = [r["Press"] for r in rows if "Press" in r]
    if presses and not component_means:
        mean_P_GPa = (sum(presses) / len(presses)) / 1e4   # bar -> GPa
        if abs(mean_P_GPa) > max_pressure_GPa:
            flags.add(
                Code.NEMD_CELL_STRESS,
                Severity.WARNING,
                f"Mean internal pressure was {mean_P_GPa:.2f} GPa; a relaxed "
                f"crystal at this temperature sits near zero.",
                remedy=(
                    "The cell is strained, almost always from building both "
                    "sides on one lattice constant. Stress of this magnitude "
                    "shifts phonon frequencies and changes h_K directly, so "
                    "the result is not the unstrained interface. Use a "
                    "strain-minimising supercell, or relax the cell before "
                    "imposing the gradient."
                ),
                pressure_GPa=mean_P_GPa,
            )


def parse_reservoir_series(
    path: Path | str,
) -> tuple[list[float], list[float], list[float]]:
    """The reservoir accumulators as time series: (t s, E_hot J, E_cold J).

    `parse_reservoir_energy` collapses this to last-minus-first, which is the
    right thing for the flux but throws away the information needed to tell
    whether the run was at steady state while that flux was measured.
    """
    EV_TO_J = 1.602176634e-19
    PS_TO_S = 1e-12
    t: list[float] = []
    hot: list[float] = []
    cold: list[float] = []
    with open(Path(path), "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                values = [float(p) for p in parts[:3]]
            except ValueError:
                continue
            t.append(values[0] * PS_TO_S)
            hot.append(values[1] * EV_TO_J)
            cold.append(values[2] * EV_TO_J)
    return t, hot, cold


def check_flux_stationarity(
    path: Path | str,
    flags: FlagSet,
    *,
    tolerance: float = 0.15,
    n_windows: int = 10,
) -> dict[str, float]:
    """Is the reservoir power actually constant across the averaging window?

    WHY THIS EXISTS. A 20 ps and a 60 ps run of the same cell returned
    h_K = 17453 and 1348 MW/m^2K -- a factor of 13 -- while raising the
    IDENTICAL set of eleven flags between them. `NEMD_UNEQUILIBRATED` existed
    but never fired, because it compares mean temperature against the
    setpoint, and temperature equilibrating is NOT the same as heat flow
    reaching steady state.

    HOW (see `md.stationarity`). A trend test on the window-mean reservoir
    power whose standard error comes from the data's own scatter, so the
    verdict distinguishes three cases the first version conflated:
    drifting (WARNING, NEMD_UNEQUILIBRATED), stationary to within
    `tolerance` (no flag), and unresolved -- the data cannot show drift below
    the tolerance (CAUTION, NEMD_STATIONARITY_UNRESOLVED). The first version
    compared two half-window slopes against a fixed 15 %, and on a real
    400 ps run that ratio's own noise was 36 %, so it reported every run as
    not steady (open issue P1-1).

    Returns the measured relative drift per reservoir.
    """
    from .stationarity import Verdict, analyse_drift

    t, hot, cold = parse_reservoir_series(path)
    if len(t) < 4 * 3:
        flags.add(
            Code.NEMD_UNEQUILIBRATED,
            Severity.WARNING,
            f"Only {len(t)} reservoir-energy samples, too few to test whether "
            f"the heat flow was stationary.",
            remedy=(
                "Write the reservoir accumulators more often, or lengthen the "
                "production run. Without this test an unconverged run can "
                "return a plausible-looking h_K that is wrong by an order of "
                "magnitude."
            ),
            n_samples=len(t),
        )
        return {}

    results = {}
    for name, series in (("hot", hot), ("cold", cold)):
        try:
            results[name] = analyse_drift(t, series, tolerance=tolerance,
                                          n_windows=n_windows)
        except ValueError:
            continue
    drifts = {k: abs(r.drift) for k, r in results.items()}

    def _fmt(names):
        return ", ".join(
            f"{k} {results[k].drift * 100:+.0f} +/- {results[k].drift_se * 100:.0f} %"
            for k in sorted(names))

    drifting = [k for k, r in results.items() if r.verdict is Verdict.DRIFTING]
    unresolved = [k for k, r in results.items() if r.verdict is Verdict.UNRESOLVED]
    if drifting:
        flags.add(
            Code.NEMD_UNEQUILIBRATED,
            Severity.WARNING,
            f"Reservoir power is still drifting across the averaging window "
            f"({_fmt(drifting)}, significant against its own noise); the run "
            f"was not at steady state while the flux was measured.",
            remedy=(
                "h_K from a non-stationary run is not a measurement -- it can "
                "be wrong by an order of magnitude while every other "
                "diagnostic looks unremarkable. Lengthen the steady-state "
                "stage before production, then re-run."
            ),
            **{f"drift_{k}": results[k].drift for k in drifting},
            **{f"drift_se_{k}": results[k].drift_se for k in drifting},
        )
    elif unresolved:
        worst = max(results[k].resolution for k in unresolved)
        flags.add(
            Code.NEMD_STATIONARITY_UNRESOLVED,
            Severity.CAUTION,
            f"No significant drift in reservoir power ({_fmt(unresolved)}), but "
            f"the data can only resolve drift down to {worst * 100:.0f} %, above "
            f"the {tolerance * 100:.0f} % tolerance. Steady state is plausible, "
            f"not shown.",
            remedy=(
                "This is a statistics limit, not a transient: lengthen the "
                "PRODUCTION window or widen the cross-section to cut the "
                "power noise. A longer equilibration will not help."
            ),
            resolution=worst,
        )
    return drifts


def parse_reservoir_energy(path: Path | str) -> tuple[float, float, float]:
    """Read the reservoir accumulators: (E_hot J, E_cold J, duration s).

    LAMMPS `metal` units give energy in eV and time in ps. The values are
    cumulative, so the usable quantity is the change across the production
    window, taken as last minus first.
    """
    EV_TO_J = 1.602176634e-19
    PS_TO_S = 1e-12
    rows = []
    with open(Path(path), "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                rows.append(tuple(float(p) for p in parts[:3]))
    if len(rows) < 2:
        raise ValueError(f"need at least two samples in {path}, got {len(rows)}")

    t0, h0, c0 = rows[0]
    t1, h1, c1 = rows[-1]
    return (
        abs(h1 - h0) * EV_TO_J,
        abs(c1 - c0) * EV_TO_J,
        (t1 - t0) * PS_TO_S,
    )
