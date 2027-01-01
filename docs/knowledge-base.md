# OpenKapitza knowledge base

Retrieval corpus for the agent layer. Every entry below is something that was
actually got wrong in this project and cost a debugging cycle, or a physics
correction that changes the answer rather than merely refining it.

**How to use.** Each entry is self-contained so a single retrieved chunk is
actionable without its neighbours. Headings carry the literal error text where
one exists, so lexical and semantic retrieval both hit. Before generating a
LAMMPS deck, choosing a potential, interpreting a result or explaining a flag,
retrieve against this file first.

**How to extend.** Add an entry the moment a failure is diagnosed, in the same
Symptom / Cause / Fix / Verify shape. An entry that records only the fix and
not the symptom is not retrievable by the person who next hits it.

---

## 1. LAMMPS errors with a literal message

### ERROR: Potential file is missing an entry for: Si Si Si

**Symptom.** `pair_coeff * * SiCGe.tersoff Si Ge` fails immediately after the
potential file is read. The box has already been built and atoms created.

**Cause.** The element label passed to `pair_coeff` is not a label the file
uses. LAMMPS distinguishes parameterisations in the label itself: the Tersoff
silicon entries are written `Si(B)`, `Si(C)`, `Si(D)`, never bare `Si`.

**Fix.** Read the labels out of the file instead of assuming the chemical
symbol. `openkapitza.md.nemd.potential_elements()` parses them; entries begin
with three labels followed by numeric parameters and may wrap across lines, so
a continuation is recognised by its first token parsing as a float.
`match_species()` maps `Si` onto `Si(D)` by ignoring the parenthesised tag.

**Verify.** The chosen labels are printed before the run; check them against
`grep -v '^#' <file> | head`.

---

### ERROR: Potential file is missing an entry for: Si(B) Si(B) Ge

**Symptom.** As above but with a correct-looking label. The silicon label
exists in the file and so does `Ge`, yet the pair fails.

**Cause.** A file may carry several parameterisations of one element while
providing cross-species terms for only one of them. `SiCGe.tersoff` has three
silicon fits; the Si–Ge cross terms exist for exactly one. A two-element
many-body system needs all **eight** ordered triples over the two labels.

**Fix.** Validate completeness before writing the deck.
`potential_triples()` returns every `(el1, el2, el3)` entry; `complete_pairs()`
returns only label pairs for which all eight required triples are present. Never
select on label existence alone.

**Verify.** `complete_pairs(potential_triples(f), "Si", "Ge")` returns a
non-empty list. An empty list means that file cannot do that pair, whatever
labels it contains.

---

### ERROR: No values from computes, fixes, or variables used in fix ave/chunk command

**Symptom.** Fails minutes into a run, after equilibration, at the line setting
up the profile fix.

**Cause.** `fix ave/chunk` takes the **chunk ID** between `Nfreq` and the
values:

```
fix ID group ave/chunk Nevery Nrepeat Nfreq chunkID value ... keyword args
```

Omitting it makes LAMMPS consume the first value as the chunk ID and find
nothing left to average.

**Fix.** Name the `compute ... chunk/atom` ID explicitly:

```
compute layers gmobile chunk/atom bin/1d z lower 4.0 units box
fix profile gmobile ave/chunk 100 150 15000 layers temp file temperature_profile.dat
```

**Verify.** `validate_deck()` checks this without running anything.

---

## 2. Silent failures — no error is raised

### temperature_profile.dat contains only its header; LAMMPS exits 0

**Symptom.** The run completes, prints its final marker, exits 0. The profile
file exists, carries its three `#` header lines, and holds no data. No warning
anywhere in the log.

**Cause.** `fix ave/chunk` writes on multiples of `Nfreq` and averages
*backwards* over `Nevery*Nrepeat` steps. If production starts at a non-zero
timestep, the window for the first candidate output reaches back before the fix
was defined. Concretely: production started at step 12000 with `Nfreq=60000`;
the only candidate output step inside the run was 60000, whose window spanned
steps 100–60000, requiring 119 samples that never existed. LAMMPS wrote nothing
and said nothing.

**Fix.** `reset_timestep 0` immediately before the production block, so every
averaging window falls inside the run being measured. Recreate the reservoirs
*after* the reset so their accumulators cover the production window only.

**Fix, second part.** Set `Nfreq = production / frames` (default 4 frames)
rather than the whole run. The extractor uses the last frame; the earlier ones
make drift visible when a run has not reached steady state, which a single
whole-run average hides completely.

**Verify.** `validate_deck()` rejects an `ave/chunk` with no preceding
`reset_timestep 0`.

---

### A SIGKILLed job reports RUNNING forever and the waiting loop hangs

**Symptom.** On macOS or BSD, a job killed with SIGKILL never reaches a
terminal state. A polling loop spins until its deadline. On Linux the same code
is fine.

**Cause.** An unreaped child becomes a **zombie**, and `os.kill(pid, 0)`
succeeds on a zombie. The original detection read `/proc/{pid}/stat`, which does
not exist outside Linux, so the check silently degraded to the broken
`os.kill` path. The path is reachable because SIGKILL cannot be trapped, so the
wrapper's `EXIT` trap writes no sentinel file.

**Fix.** Three steps, because no single one is portable: reap with
`waitpid(WNOHANG)` when this process is the parent; then read `/proc` on Linux
or `ps -o state= -p PID` on macOS/BSD, where `Z` means zombie; then fall back to
`os.kill`.

**Verify.** The regression test asserts a terminal state within 15 s, so a
recurrence fails fast instead of consuming the timeout.

---

### A command containing `exit N` leaves no exit status

**Symptom.** A job that plainly finished is reported as failed or unknown; no
sentinel file is written.

**Cause.** The wrapper script writes the exit status on its last line. A
submitted command containing `exit N` terminates the wrapper before that line
runs.

**Fix.** Run the command in a subshell and write the sentinel from a `trap ...
EXIT`, so it is written even when the script dies on a trappable signal.

---

### Lattice matching on the conventional cell misses the primitive surface cells

The first rectangular-supercell matcher enumerated in-plane vectors as integer
combinations of the CONVENTIONAL cubic vectors. For diamond and fcc that lattice
is missing the centring translations a/2⟨110⟩, so the smallest Si(100) cell it
could find was 5.43 × 5.43 Å instead of the primitive 3.84 × 3.84 Å, and Si(111)
was 2× too large. Every match was then found on supercells too big by 2-4× in
area, and some good ones (Si/Al(100) at 8.59 Å, 0.04 %) not at all. Nothing
failed: the matches it did report were valid, only not minimal. Fix:
`Crystal.centring()` derives the pure translations from the basis (any shift
mapping every atom onto a same-species atom), so a conventional cell with any
basis is enumerated as its true lattice. Test: Si(100) primitive length
a/√2, Si(111) a/√2 × a√(3/2), GaN(0001) a × a√3.

### A side group built from one type misses the other species on that side

`PISTON_OFF` grouped side B as `type 2`. On a Si/a-SiO₂ cell (types 1 crystal
Si, 2 glass Si, 3 O) that group is the glass Si only, so `bottom_b` — and the
relaxed interface plane every measurement bins against — ignored the oxygen,
which at a strongly bonded interface is the species closest to the crystal.
Both saved Si/SiO₂ decks carried it. Nothing errors. Now `NEMDSpec.types_a` /
`types_b` list every type per side (Si/SiO₂: (1,) and (2, 3); SiC/GaN: (1, 2)
and (3, 4)), are checked disjoint, and the decks were regenerated.

## 3. Physics corrections that change the answer

### h_K and h_c are per different areas — the naive series sum is wrong by 1/ξ

**Symptom.** None. The number looks plausible and is wrong by two to three
orders of magnitude in the interfacial term.

**Cause.** `h_c` from CMY or Mikic is a conductance per unit **apparent** area
and already contains the constriction resistance of the discrete contact spots.
`h_K` from MD is per unit **real contact** area — an atomically flat patch where
the solids actually touch. Adding `1/h_c + 1/h_K` treats them as the same
quantity.

**Fix.**

```
R_solid = 1/h_c + 1/(ξ · h_K)      series: spots, then the interface
h_joint = 1/R_solid + h_g           parallel: solid path and gas path
```

with ξ = A_real/A_apparent, which is `P/H_c` on the plastic branch and
`√2·P/(m·E')` on the elastic branch. Typical ξ is 10⁻³–10⁻², so the naive sum
understates the Kapitza contribution by that factor.

**Verify.** `R_kapitza / R_kapitza_raw == 1/ξ` exactly; pinned by test.

---

### NEMD must be run at the spot pressure, not the apparent contact pressure

**Symptom.** None in the output. The simulated cell is simply not the physical
state of a contact spot.

**Cause.** Inside a plastically deforming contact spot the local normal stress
is of order the contact microhardness H_c — GPa. The apparent contact pressure
is MPa. They differ by three orders of magnitude, and the apparent pressure's
only role is setting the area fraction ξ.

**Fix.** Apply `H_c` as the NEMD cell pressure; `NetworkResult.spot_pressure`
reports it. Offer a pressure sweep, since h_K(σ) is of interest in itself.

**Caveat found later.** A cell already carrying lattice-mismatch strain is under
GPa-scale stress before any pressure is applied (see *6.4 GPa* below).
Deliberate spot pressure and accidental mismatch strain then confound. Relax the
cell, or use a strain-minimising supercell, before loading it.

---

### Plastic CMY is not the default branch; check the plasticity index

**Symptom.** A hard, smooth, low-slope pair returns a contact conductance that
can be off by a large factor.

**Cause.** The plastic Cooper–Mikic–Yovanovich correlation assumes the
asperities yield. Two hard polished surfaces deform elastically. Polished Si/Ge
sits at ψ ≈ 0.12 — firmly elastic, not borderline.

**Fix.** ψ = E'·m/H_c, with 1/E' = (1−ν₁²)/E₁ + (1−ν₂²)/E₂.
ψ ≳ 3 plastic, ψ ≲ 0.33 elastic, in between compute **both** branches and report
both. The thresholds are Mikic's published values, written here in the
reciprocal convention (γ = 1/ψ) so larger means more plastic. Deformation mode
is set by material properties and asperity shape, not by applied load, so ψ does
not move with pressure.

---

### Where the constant 1.62 sits in the Song-Yovanovich relation

**Symptom.** Two published transcriptions disagree. One reads
`P/H_c = [P/(1.62·c1·(σ/m)^c2)]^(1/(1+0.071·c2))` with 1.62 outside the power;
the other has the group as `H_b·(1.62·σ/(m·d_b))^c0`, with it inside.

**Resolution.** Inside. Both sources also give the implicit system the explicit
form approximates; solving it settles the question numerically. Across SS 304
and Ni 200 fits at 0.5–8 MPa, the inside reading tracks the implicit solution
to 0.5–1.4 %, and the outside reading is uniformly 45 % low.

**Rule.** Do not change a verified formula on the strength of a PDF text
extraction. Tables and equations extract badly; the prose around them, and any
implicit definition given alongside, are more reliable. Where an implicit
definition exists, solve it and compare.

**Verify.** `TestSongYovanovichAgainstTheImplicitSystem` pins both directions:
the implementation agrees within 2 %, and the rejected reading is asserted to
be badly wrong so nobody "corrects" it back.

---

### Contact microhardness EXCEEDS bulk Vickers at light load

**Symptom.** Substituting a handbook Vickers number for H_c biases the contact
conductance high, not low.

**Cause.** The indentation size effect. The Vickers exponent c2 is negative, so
`HV = c1·(d_V/d0)^c2` rises as the indent shrinks. At the light loads of a real
joint the microcontacts are small and H_c is therefore larger than the bulk
number. For SS 304 at 2 MPa the fitted value is 3.41 GPa against a bulk 2.0.

**Consequence.** The fallback UNDERestimates H_c, so it OVERestimates P/H_c and
h_c. An earlier version of this project's own flag text asserted the opposite
direction, and the error survived because every material in the database had
null coefficients, so the Song-Yovanovich path never executed.

**Rule.** A code path that no test data exercises is not verified, however
carefully it was written. Check which branches your fixtures actually reach.

---

### H_c is not the handbook Vickers hardness

**Symptom.** A systematic bias in h_c, usually low.

**Cause.** Contact microhardness is load dependent, hence depends on pressure
and topography. A bulk Vickers number overestimates H_c, which understates
P/H_c, and h_c goes as `(P/H_c)^0.95` — the error passes through almost
linearly.

**Fix.** Song–Yovanovich:
`P/H_c = [P / (c₁·(1.62·σ/m [µm])^c₂)]^(1/(1+0.071·c₂))`, with c₁ and c₂ fitted
to load-dependent indentation data on the actual surfaces, H_c from the
**softer** material. When c₁/c₂ are unavailable, fall back to bulk Hv and flag
it loudly — do not guess the coefficients.

---

### `fix indent` reports load, not hardness — and the load is not monotonic

**Symptom.** Expecting `examples/indent` to give a hardness, or a load that
rises steadily with depth.

**Cause.** The fix exposes the force on the indenter (`f_ID[1..3]`) and an
interaction energy. Nothing in it computes contact area, so nothing in it is a
hardness. And materials yield: running the official `in.indent.min` with the
load printed gives 0.049 → 0.150 → 0.135 → 0.185 → 0.128 → 0.136 as the
indenter goes deeper. The drops are pop-in events.

**Fix.** Compute contact area separately (from indenter radius and depth, or
from atoms in contact), and report the whole load–depth curve, because a
single "hardness" depends on where the curve is read. The official example is
2D Lennard-Jones in reduced units — a mechanics template, not a material.

**Never use the result to fill c₁, c₂.** Those come from Vickers microhardness
over micron-scale indents; MD indents nanometres of perfect crystal at extreme
strain rates and typically returns several times the microhardness. Compare
against nanoindentation instead. See §11 of the agent instruction.

### MD thermal conductivity of a metal is the phonon part only

Classical MD has no electrons. In metals the electrons carry most of the heat:
a Wiedemann–Franz estimate gives roughly 60 % in SS 304 and roughly 90 % in
nickel. An MD k for a metal is therefore a lattice-only lower bound and must
never stand in for the total k in kₛ. (For nickel, WF with the Sommerfeld
Lorenz number actually overshoots the measured total — nickel's Lorenz number
is below the ideal value — which is itself a reminder that WF is an estimate.)

### LAMMPS already provides facilities this project called "not modelled"

Searching the official examples beyond the thermal path turned up three
capabilities the project had written off or hand-rolled. Recorded here because
each changes a plan, not just a detail. All are in `docs/lammps-rag.md`.

**1. Accommodation coefficients — `fix wall/reflect/stochastic`.** Styles
`diffusive`, `maxwell` and `ccl` (Cercignani–Lampis) take accommodation
coefficients directly as arguments
(`pos temp velx vely velz accomx accomy accomz`), with `examples/wall`
shipping one script per model. Be precise about what this does and does not
give:

- It is the **forward** model: impose a known α and get the resulting
  gas–surface energy exchange. That is useful for the gap path directly.
- It does **not measure** α. The reflection is from an idealised wall, not a
  real atomistic surface. Measuring α still means firing gas atoms at a real
  slab and comparing incident with reflected energy against the wall
  temperature. There is no canned example for that.

So the unbuilt Phase-0 item changes from "no facility exists" to "the forward
model is built in; the measurement needs a custom script".

**2. Electron–phonon coupling — `fix ttm` / `fix ttm/mod`.** The spec flags
Si/Al as a metal–semiconductor interface where electron–phonon coupling
carries part of the heat and states that nothing in the workflow models it.
LAMMPS implements a two-temperature model, and `examples/ttm` ships an Si
parameterisation (`Si.ttm_mod`) plus `in.ttm.thermal`. The caveat can become a
plan rather than a disclaimer.

**3. Elastic constants — `examples/ELASTIC`.** The official method is
`change_box ... remap units box` followed by `minimize`, applied at plus and
minus the strain, which is the method used in
`scripts/measure_potential_elastic.py` — so that measurement was done the
right way. The official script adds a check this project did not fully meet:
"it is important to verify that the minimization of energy w.r.t atom
positions in the deformed cell is fully converged. One indication of this is
that the elastic constants are insensitive to the choice of `${up}`." Our
measurement used one strain set with a residual check; repeating at a second
magnitude would close that. `compute born/matrix` is the modern alternative
that avoids finite differences entirely.

Also noted: `examples/vashishta` ships a real SiO2 parameterisation and a
quartz data file, which is the Si/SiO2 amorphous path's starting point.

### Two differences from the official LAMMPS thermal scripts

`docs/lammps-thermal-rag.md` holds the official `examples/KAPPA` scripts and
command pages. Reading them against our deck turned up two places where we
differ. Neither is a defect, and both are worth knowing.

**1. Slab thermostatting: static group vs `compute temp/region`.** The manual's
idiom is to apply `fix langevin` and point it at a region-restricted
temperature compute:

```lammps
compute Thot all temp/region hot
fix     hot all langevin ${thi} ${thi} 1.0 59804 tally yes
fix_modify hot temp Thot
```

`fix_langevin.rst` confirms this restricts the thermostat to that region:
"to apply the thermostat only to atoms within a spatial region ... This is not
done by default, but only if the fix_modify command is used to assign a
temperature compute to this fix that includes such a bias term."

We instead use a static group (`group ghot region hot`). For a crystalline
solid the two are near-equivalent, because atoms vibrate about lattice sites
and do not migrate between slabs, and a static group has the advantage of a
**fixed** DOF count — `compute_temp_region.rst` warns that a region
temperature "should probably not be used with Nose-Hoover style fixes ... if
the degrees of freedom included in the computed temperature vary with time."
For a liquid, where atoms cross slab boundaries, the official idiom is the
correct one and ours would be wrong.

**2. `fix ave/chunk` with `units box` and a changing box.** From
`fix_ave_chunk.rst`: "If its *units* keyword is set to *box* or *lattice*,
then the number of bins and size of each bin will be fixed over the Nfreq time
window, which can affect **which atoms are discarded** if the simulation box
size changes."

We use `units box`, and we now run an NPT relaxation that changes the box. We
are safe only because the relaxation finishes before production and the box is
fixed thereafter. Anything that barostats *during* production would silently
drop atoms from the profile. This is also the likely companion to the
`NEMD_FEW_BINS` report of "5 of 53 bins empty" — bins that extend past the
slab. Worth re-checking if a barostat is ever added to the production stage.

### A potential can nail the lattice constant and still invert the stiffness

**Symptom.** The relaxed shared in-plane constant of a coherent Si/Ge cell
came out 5.5968 Å — 73 % of the way from Si (5.432) to Ge (5.657). Si is the
stiffer material, so the compromise should sit *nearer Si*, around 42 %.

**First hypothesis, and it was wrong.** That the potential's own lattice
constants differ from the experimental values the geometry is built from, so
part of the "mismatch" being relaxed away is an artifact. Measured:
Si(D) 5.4320 Å against 5.431, Ge 5.6567 Å against 5.658 — agreement to
0.02 %. The potential is not the problem *there*.

**Actual cause.** The elastic constants, which nobody had checked:

| | a0 | C₁₁ | C₁₂ |
|---|---|---|---|
| Si(D) potential | 5.4320 | 142.5 | 75.4 |
| Si experiment | 5.431 | 165.7 | 63.9 |
| Ge potential | 5.6567 | 138.5 | 44.4 |
| Ge experiment | 5.658 | 128.5 | 48.3 |

Biaxial modulus M = C₁₁ + C₁₂ − 2C₁₂²/C₁₁ — the stiffness that decides how
strain shares between coherently bonded layers — is Si 138 / Ge 154 GPa from
the potential against Si 180 / Ge 141 from experiment. **The potential makes
Ge the stiffer of the two when Si is.** Si/Ge ratio 0.89 against 1.28.

Using the potential's own constants moves the prediction from 42 % to 51 %
toward Ge, in the observed direction. (The remaining gap to 73 % is a separate
question — nonlinear elasticity at ±2–4 % strain, and whether the box had
converged.)

**Fix.** `scripts/measure_potential_elastic.py` measures a0 and C_ij for a
potential and flags an inverted ordering explicitly. Run it before trusting
any strain-dependent result.

**Correction to the first version of this fix.** It originally said "build
geometry from reference elastic constants rather than the potential's". That
cannot work: a relaxed MD cell partitions strain by the *potential's* C_ij no
matter how the starting geometry was built, and a cell built off the
potential's own a0 just starts prestrained. Build MD cells on the potential's
own a0. When its C_ij are known wrong, the honest options are to report that
strain-dependent results inherit the error, or to change potential. Geometry
cannot paper over a potential's physics.

**The general lesson.** Checking a0 alone is not validating a potential. A0 is
the quantity everyone checks and the easiest to fit; this potential reproduces
it to 0.03 % while getting the quantity that actually decides the answer
qualitatively wrong. Validate the property your result depends on, not the
property that is conventional to quote — and h_K moves by a factor of two with
cell strain, so strain partitioning is exactly that property here.

**Scope.** The spec gated only Tier-2 machine-learned potentials on elastic
constants, on the assumption that an established classical potential needs no
checking. It does. The gate now applies to Tier 1.

### DMM needs an elastic cutoff at the softer material's slowest branch

**Symptom.** A Debye-DMM estimate several times larger than published values.
For Si/Ge at 300 K the error is a factor of ~4.5: 1896 against 334 MW/m²·K.

**Cause.** Scattering is elastic, so a phonon can only cross if its frequency
exists on **both** sides. Phonons above the softer material's maximum frequency
have no states to transmit into. Only about a fifth of silicon's spectrum lies
below germanium's transverse cutoff.

**Fix.** Stop the frequency integral at the highest frequency common to all
branches in both solids, set by the slowest branch of the softer material. Take
each branch's cutoff from its own zone boundary, `k_D = (6π²n)^(1/3)`,
`ω = v·k_D`.

**Verify.** **Detailed balance**: h(A→B) must equal h(B→A) exactly. The
pre-fix formula was weighted by one side's heat capacity and failed this
outright. It is the sharpest available check on a DMM implementation.

**Residual caveat.** Even correct, Debye-DMM systematically **over**-predicts:
the Debye construction overestimates each branch's maximum frequency, inflating
the incident flux. It also omits optical branches, which can carry over 40 % of
the conductance for Ge/Si at 300 K.

---

### Never difference adjacent bins to get the interfacial temperature jump

**Symptom.** h_K too low, and the error grows with applied flux — so it
masquerades as physical flux dependence and survives a careless convergence
check.

**Cause.** The bins either side of the interface sit a finite distance from it,
so their difference contains the real jump **plus** the bulk gradient across
that distance: `ΔT_naive = ΔT_true + q·(dz_A/k_A + dz_B/k_B)`. Both terms are
positive.

**Fix.** Fit the linear region on each side and extrapolate **both fits to the
interface plane**. Exclude the thermostatted reservoirs and a near-interface
zone where the phonon distribution is out of local equilibrium.

**Measured on synthetic profiles with a planted 8.000 K jump:** extrapolated fit
+0.00 % clean, +3.6 % with interface curvature; adjacent bins +0.20 % and
+33.8 %. Across a flux sweep the fit error stays flat while the naive error
holds near +22 % and climbs.

**Verify.** Pass the slab bounds explicitly (`bulk_a`, `bulk_b`) rather than
guessing the fit window as a fraction. A reservoir thicker than the guess leaves
thermostatted bins in the fit and biases the jump low while R² collapses.

---

### The equilibrium cross-check is the temperature-fluctuation method, not Green–Kubo

**Symptom.** Implementing "Green–Kubo" for an interface gives bulk κ, not R_K.

**Cause.** Standard Green–Kubo heat-flux autocorrelation is a bulk-conductivity
estimator. It is not an interfacial one.

**Fix.** Autocorrelate ΔT(t) between the two slabs. It decays as exp(−t/τ) with
τ = [C₁C₂/(C₁+C₂)]/(A·h_K). Name it correctly in code and documentation, or
someone will implement the bulk estimator.

---

### Quantum correction: report the uncorrected value as primary

**Symptom.** A "corrected" result that moves the wrong way.

**Cause.** Below roughly 0.5·θ_D classical MD overpopulates high-frequency modes
and overestimates heat capacity. The usual remedy — rescaling the MD temperature
so classical and quantum total energies match, then scaling by
dT_q/dT_c — is not variationally justified and is unreliable for transport.

**Fix.** Report the uncorrected value as the primary result; offer the
correction only as an explicitly labelled bracket. Debye temperatures: Si 645 K,
SiO₂ 470 K (not strictly meaningful for a glass — use only for this screen,
never for transport), Al 428 K, Ge 374 K. **Si/Ge at 300 K is already below
silicon's threshold.**

### The lumped gap form underpredicts, worst in the continuum limit

> **Superseded 7 Nov 2026 by §29:** the trend below is a specimen
> confound, not a continuum-limit bias. Kept as the record of the first
> reading.

**Symptom.** `h_g = k_g/(Y + M)` agrees with measurement in the rarefied
regime but falls short as gas pressure rises, reaching ~32 % low at
`M/Y < 0.1`. Raising the accommodation coefficients to compensate makes the
rarefied end worse.

**Cause.** Not the accommodation coefficients, and the direction proves it:
as `M → 0` the rarefaction term drops out and `h_g → k_g/Y`, so a
continuum-limit shortfall cannot come from `M` or from `a1`/`a2` at all. It
comes from the uniform-gap assumption. Local gap thickness is Gaussian about
`Y` with spread `σ`, local conductance goes as `1/(t + M)`, and `1/x` is
convex, so the true area average **exceeds** the value at the mean thickness:

    E[1/(t+M)] > 1/(E[t]+M)

The gain is largest when `M` is small, because then nothing softens the `1/t`
convexity. The lumped form therefore has a pressure-dependent bias, not a
constant offset — which is why a single fudge factor cannot fix it.

**Fix.** `gap_conductance_integral` evaluates the area average directly,

    h_g = k_g * ∫₀^∞ φ((t−Y)/σ)/σ · dt/(t + M)

integrating only over `t > 0` and **not** renormalising, because the `t <= 0`
region is contact area already carried by `h_c`; leaving it out is what
correctly weights `h_g` by the gap's share of the apparent area. Numerically,
substitute `w = ln(u + M/σ)`: the `1/(u+M)` factor cancels exactly against
`du`, the integrand becomes bounded by 1, and the otherwise logarithmic
divergence as `M → 0` needs no hand-placed cutoff.

**Verify.** `σ → 0` must collapse to `k_g/(Y + M)` (a delta at `Y`). Note the
accessible range is narrow: `mean_plane_separation` ties `Y/σ` to `P/H_c`, so
across the whole CMY validity window `Y/σ` only spans ~2.2–5.8.

**Status.** Opt-in, **not** the default — the evidence is digitised figure
data with a documented bias, and ~25 % of the discrepancy is unexplained. See
`tests/benchmarks/SOURCES.md`.

---

## 4. Run-quality diagnostics

### Internal pressure of 6.4 GPa in a Si/Ge cell

**Symptom.** `Press` in the thermo table reads ~64000 bar. A relaxed crystal at
300 K sits near zero.

**Cause.** Building both sides on one lattice constant. Si and Ge differ by
4.01 %, and forcing Ge onto silicon spacing stores that as stress.

**Why it matters.** Stress of this order shifts phonon frequencies enough to
change h_K outright. It is a first-order problem, not a caveat — a converged
number from a strained cell is a converged wrong number.

**Fix.** A strain-minimising supercell (Phase 2), or relax the cell before
imposing the gradient. Until then, report the strain and the pressure alongside
any h_K.

**Verify.** `check_run_health()` flags mean |P| above 1 GPa automatically.

---

### A stationarity test needs a noise floor, or it never passes

**Symptom.** `check_flux_stationarity` reported "not steady" for a 60 ps run,
and still reported it for a relaxed 294 ps run. Every window, every time.

**The tell.** The drift did not *decay*. On the completed 400 ps run, fitting
drift against window index over all 23 windows gives a slope of
**−0.41 ± 1.15 % per window (t = −0.35)** — no trend. A decaying transient
trends clearly and negatively. So the run was not failing to equilibrate; the
metric was failing to resolve. Quantified: drift spans 3.4–152.7 %, mean 46 %,
standard deviation 36 %, so a 15 % tolerance sits 0.9 standard deviations
*below* the mean and is unreachable by construction.

**A second lesson, from getting this wrong once.** The same analysis on a
truncated 294 ps trace gave **+3.81 ± 1.86 %/window (t = +2.04)**, which reads
as a real upward trend and was reported as one. The final 106 ps removed it.
The drift metric is a ratio of two fitted slopes — precisely the kind of
quantity whose apparent trend moves when the tail of the data arrives. Do not
quote a fitted trend from a run still in progress; quote it with its standard
error, or wait.

**Cause.** The drift metric is a ratio of two fitted slopes, each from half a
window of reservoir power. With 4,787 atoms and a 2.2 nm cross-section that
power fluctuates enough that the metric's own statistical uncertainty exceeds
the 15 % tolerance. The test is then unsatisfiable regardless of physics, and
no run length fixes it.

**Fix.** Compare the drift against its own uncertainty rather than a fixed
threshold — bootstrap or block-average the two half-window slopes and ask
whether their difference is significant — and/or widen the cross-section,
since the noise falls as the atom count rises. A fixed tolerance is only
meaningful once the metric's resolution is known to be better than it.

**The general lesson.** A diagnostic that fires on everything is as useless as
one that fires on nothing, and it is more dangerous because it looks
conservative. Before trusting a threshold, measure the metric's noise floor on
data you believe is good. The companion entry below is the opposite failure —
a flag set that could not distinguish a 13x error — and the two together are
the same mistake: a threshold chosen without knowing the metric's resolution.

**What it did catch.** Relaxation genuinely improved the energy balance:
imbalance reached 2–6 % in several windows of the relaxed run, against a floor
of 21 % unrelaxed. The balance check has a usable noise floor; the drift check
does not.

### Identical flags, a 13x different answer

**Symptom.** Two runs of the same cell differing only in duration returned
h_K = 1348 MW/m²·K (60 ps) and 17453 MW/m²·K (20 ps). Between them they
raised the **identical set of eleven flags**. Neither the extraction nor
`check_run_health` distinguished them. Nothing said the second number was
meaningless.

**Cause.** `NEMD_UNEQUILIBRATED` existed as a flag code and never fired,
because it compares mean temperature against the setpoint. **Temperature
equilibrating is not the same as heat flow reaching steady state.** The
Langevin reservoirs reach their setpoints quickly; the thermal profile between
them keeps developing for much longer. While it does, the reservoir power is
still changing, the measured flux is inflated, and ΔT has not opened up — so
h_K = q/ΔT is wrong in both numerator and denominator, in the same direction.

The 20 ps run reported flux 2.925e10 W/m² against the 60 ps run's
1.757e10 W/m² for the same thermostats. A flux that depends on how long you
watch is the tell.

**Fix.** `check_flux_stationarity()` tests the thing that must actually hold
at steady state: dE/dt constant in each reservoir. Fit the rate over the
first and second half of the averaging window and compare. Measured drifts:

| run | hot | cold |
|---|---|---|
| 60 ps | 19 % | 97 % |
| 20 ps | 76 % | 169 % |

It flags both, which is right — neither was stationary. The 60 ps number was
never trustworthy either; it merely had the decency to be the right order of
magnitude.

**Verify.** A synthetic series with constant dE/dt must pass, including with
noise; one with an exponentially decaying rate must fail; too few samples must
flag rather than silently pass. Default tolerance 15 %.

**Generalisation.** A flag set that does not change when the answer changes by
13x is not measuring the thing that went wrong. When two runs disagree, check
whether any diagnostic separates them — if none does, that absence is the
defect, not the disagreement.

### Mean temperature well below the setpoint

**Symptom.** Thermo shows ~268 K against a 300 K target through the production
run.

**Cause — CORRECTED 22 Oct 2026.** This entry used to say "equilibration did
not finish". It was a measurement artefact all along: LAMMPS's default thermo
temperature averages over EVERY atom, including the frozen walls at 0 K. The
walls are 2 nm of a 21 nm cell, 9.5 % of the atoms, and 0.905 × 300 = 271.5 K
— the 268–272 K seen on every run. The mobile atoms were at 300 K.

**Fix.** The deck reports `compute temp` on `gmobile` (`thermo_modify temp
tmobile`, re-applied after the barostat stage, which overrides it). A mean
temperature off the setpoint is meaningful again only on decks with this
line. Lesson: check what a diagnostic measures before explaining what it
says.

**Verify.** `check_run_health()` flags a mean temperature more than 8 % from
the setpoint.

---

### Hot and cold reservoir fluxes disagree

**Symptom.** `flux_from_reservoirs` reports an imbalance above 5 %; 15 % was
seen on a 60 ps run.

**Cause.** At steady state the energy added at one end must equal that removed
at the other. Disagreement means the averaging window includes transient, the
run is too short for the accumulators to converge, or something else is
exchanging energy.

**Fix.** Average longer, start after the transient, confirm the walls are truly
fixed and no other fix adds or removes energy. Take the flux from the measured
accumulators, never from the nominal setpoint.

---

### Apparent conductivity far below bulk

**Symptom.** The fitted gradient implies k = 11 W/m·K for silicon against a
bulk 148 (ratio 0.07).

**Cause.** Expected, not a bug. The slab is shorter than the dominant phonon
mean free paths, so transport is partly ballistic and the apparent conductivity
is size-limited. Silicon is affected more than germanium because its mean free
paths are longer — the observed ordering (0.07 for Si vs 0.36 for Ge) is the
right way round.

**Implication.** The near-interface region is affected too, so h_K is
length-dependent. Run the length convergence series and extrapolate in 1/L
rather than quoting one box.

---

### R² is the wrong gate for fit quality on a shallow gradient

**Symptom.** Good fits rejected; `NEMD_POOR_FIT` firing on valid runs.

**Cause.** When the bulk gradient is shallow against bin-to-bin scatter — common
at low flux, which is exactly where you want to be for linear response — R² is
low even though the slope is well determined. R² measures signal-to-noise, not
linearity.

**Fix.** Gate on the **standard error of the extrapolated value** at the
interface, `se = s·√(1/n + (z₀−z̄)²/Sxx)`. It grows with the distance
extrapolated, which correctly penalises a fit window stopping far short of the
interface, and it yields an honest uncertainty on h_K instead of a pass/fail.

---

### The stationarity test, fixed: judge drift against its own noise

The entry above found the fixed 15 % drift tolerance unreachable (metric
noise 36 %). Fixed in `md/stationarity.py` (open issue P1-1): window powers by
least squares in 20 windows, a linear trend whose error comes from successive
differences of the window powers, and three verdicts — drifting (significant
AND above tolerance), stationary (drift + 2σ inside tolerance), unresolved
(new `NEMD_STATIONARITY_UNRESOLVED`: a statistics limit, fixed by a longer
production window or a wider cross-section, not by equilibrating longer).

**A second trap, inside the fix.** The first replacement took the noise from
residuals about the fitted line. A decaying transient is curved; its
curvature landed in the residuals, inflated the noise, and hid the transient
itself — an exponential decay was caught only 30 % of the time. Successive
differences of a smooth trend are small whatever its shape, so the
von Neumann estimate stays honest: 100 % at moderate noise. Monte Carlo
calibration is pinned in `tests/test_stationarity_stats.py`.

### Profile frames are independent windows, not running averages

`parse_profile` kept only the last of four `fix ave/chunk` frames, on the
stated belief that earlier frames were running averages carrying the
transient. Without `ave running` they are not: each frame averages its own
slice of the production window. Keeping one threw away 75 % of the profile
and measured the jump over a quarter of the window the flux came from. The
default is now the count-weighted mean of all frames; whether the window
holds a transient is the stationarity test's question, asked of the same
window. A test had pinned the wrong belief ("only the last frame is used").

The frames are also the cheapest honest error bar: `measure_kapitza` extracts
the jump per frame and reports a jackknife error on mean(q)/mean(ΔT). On a
real short run it was 2.8x the fit error, which treats bins and time as
independent.

### Two ways a block estimate goes wrong on real data

Both found on the first real run through `measure_kapitza`, both invisible on
clean synthetic data:

- **A short frame can have a negative jump.** `extract_kapitza` rightly
  refuses ΔT ≤ 0 as a final answer, and the per-frame loop caught that
  ValueError and dropped the whole block error *silently*, leaving the
  optimistic fit error as if it were complete. Per-frame jumps are now taken
  unguarded (`raw_delta_T`), averaged, and any failure is flagged with its
  reason.
- **Per-window |ΔE| inflates a noisy flux.** Over a short window the net
  reservoir transfer can be smaller than the tally's noise; taking each
  window's magnitude made the frame fluxes average 2.6x the full-window flux.
  The sign comes from the whole run now, and frame fluxes average exactly to
  the total. The test was rewritten until it failed on the old code (the
  first version's noise was too small to discriminate).

### The clamped cell: frozen walls at the built length put Pzz into the cell

Open issue P1-2: the relaxed in-plane constant sat 73 % of the way from Si to
Ge where the potential's own C_ij predicted 51 %, with Pzz = +1.51 GPa.

**Cause.** The cell is built on one lattice constant (Si's) in all three
directions and both walls are frozen, so its total length is clamped. The Ge
half is compressed along z with nowhere to go, and Poisson coupling pushes the
shared in-plane constant toward Ge. Linear elasticity with the potential's
own constants predicts σzz = −1.63 GPa for the clamp. Measured
(`scripts/test_inplane_relaxation.py`, periodic bilayer):

| | 0 K | 300 K | NEMD cell, 300 K |
|---|---|---|---|
| z clamped | 66.8 %, Pzz 1.46 GPa | 74.0 %, Pzz 1.61 GPa | 73.3 %, Pzz 1.51 GPa |
| z free | 55.9 % | 61.0 % | 62 % with the piston |

The rest of the gap to 51.8 % is temperature (+5 points) and nonlinear
elasticity (+4).

**Fix.** `relax_z` (default on): during relaxation the top wall is a rigid
piston (`setforce 0 0 NULL` + `aveforce NULL NULL 0` + `nve` + viscous
damping), frozen afterwards at its *mean* position over the second half —
the cell breathes with a ~10 ps period, and freezing it mid-swing left up to
±0.3 GPa. Production then has Pzz ≈ Pxx ≈ Pyy. The same piston, loaded with
−P·A/N per wall atom, is how `spot_pressure_GPa` now works; the earlier
`fix npt ... z` version could never run on a non-periodic z.

### Flux linearity is a validity test, not a convergence test

**Cause.** `h_K = q/ΔT` only means something if ΔT is proportional to q
*through the origin*. A significant intercept means a flux-independent
temperature offset that is not the interface.

**Note.** This test alone will **not** catch the naive adjacent-bin error,
whose bias is itself proportional to q — it inflates the slope while leaving the
intercept near zero. Extract correctly rather than relying on this to notice.

---

### Mixing-rule gas–metal wells reach chemisorption strength

**Symptom.** The first accommodation run, Ar on a Ni(100) EAM slab with a
Lorentz–Berthelot gas–solid Lennard-Jones term, condensed: coverage climbed
from 66 to 202 atoms on 72 surface sites, and Ni atoms were lifted out of the
surface as adatoms.

**Cause.** The pair well looks modest (73 meV for Ar–Ni, 21 meV for He–Ni),
but a gas atom in a surface hollow feels many metal atoms at once. A static
scan over a lateral grid of sites gives SUMMED adsorption energies of
**528 meV for Ar and 124 meV for He**, against physisorption energies of
order 80 meV and 6 meV. That is chemisorption strength, from a mixing rule
whose metal LJ parameters were fitted to cohesion, not to physisorption.

**Fix.** `calibrate_well_depth`: one static scan of a single atom over a grid
of lateral sites finds the deepest site, and because LJ energy is linear in ε
at fixed σ, ε_cal = ε_scan × E_target / E_ads. Calibrated wells: 1.04 meV
(He), 11.1 meV (Ar). An uncalibrated run is flagged
`MD_ACCOMMODATION_UNCALIBRATED`; coverage above 0.1 per site is flagged
`MD_ACCOMMODATION_COVERAGE`.

**The general lesson.** A pair parameter is not a binding energy. Check the
summed quantity the physics depends on before trusting a mixing rule.

### A small difference of noisy means: pair the events

**Symptom.** Calibrated He on Ni gave α = 0.076 ± 0.144 from 750 events —
an error twice the value.

**Cause.** α = (E_r − E_i)/(E_s − E_i). For a gas that barely accommodates,
E_r − E_i is a few meV while each energy scatters by ~50 meV. Averaging the
incident and reflected streams separately throws away the fact that each
reflection is strongly correlated with that same atom's incidence.

**Fix.** Pair each incident segment with the same atom's next reflected one
and average E_out − E_in per collision. Same estimand, much less noise: the
same trajectory gave **0.045 ± 0.048**, a 3x smaller error (≈10x fewer
events for a given precision). Incidents that start in the last 10 % of the
run are not counted, and the fraction of the rest left unpaired (trapped
atoms, the well-accommodated ones) is flagged above 1 %. The unpaired
estimate is kept as a cross-check and a >3σ disagreement is a WARNING.

**Validated** against `fix wall/reflect/stochastic` walls with imposed α:
diffusive 0.9947 ± 0.0046, specular exactly 0 (each atom returns its own
energy), Maxwell 0.4 → 0.4015 ± 0.0059, Maxwell 0.8 → 0.8062 ± 0.0056.

### Classical MD over-estimates helium accommodation

Helium (and neon) exchange energy with a surface mainly through elastic and
single-phonon scattering, which classical dynamics does not reproduce. Fan
& Manson (arXiv:0804.2269) find classical theory agrees with data for the
HEAVIER rare gases (Ar, Kr, Xe on W), and state in Sec. III that "the present
calculations predict accommodation coefficient values that are much too large
for He and Ne" (checked against the full text, 23 Oct 2026 — it is in the body,
not the abstract). A classical He value is therefore an UPPER estimate for the
clean surface, flagged `MD_ACCOMMODATION_QUANTUM_GAS`.
Technical surfaces (oxides, adsorbates) sit higher still: uncleaned W and Pt
filaments give roughly 0.15–0.2 for He and 0.5–0.7 for Ar (Caltech thesis,
thesis.caltech.edu/578).

### Bulk k from short NEMD cells: noise, not physics, sets the limit

**Symptom.** SW-Si at 500 K, 400 ps production: k = 13.7, 46.5, 85.7 W/mK at
8.7, 17.4, 34.8 nm. 1/k is far from linear in 1/L; three points give a
negative intercept and the longest two give k_inf = 545 ± 3500.

**Cause.** In the 34.8 nm cell the two halves of the periodic box gave 49.5
and 122 W/mK from the same run. A long cell with a fixed reservoir split has
a shallow gradient, and 400 ps of a 4×4-cell cross-section does not resolve
it. The extrapolation amplifies that noise: 1/k at the longest length is the
point the intercept leans on.

**Fix.** Two guards now in code: an intercept ≤ 0 raises, and an
extrapolated error above half the value is CRITICAL ("undetermined"). The
physics fix is compute: ns-scale production and a wider cross-section for
the long cells, or Green–Kubo. Check the two-halves agreement before
trusting any length; it is the cheapest convergence test the layout gives.

### The flux used the as-built area; relaxation changes it

`measure_kapitza` divided reservoir power by the as-built cross-section, but
the in-plane barostat changes lx, ly during relaxation (Si/Ge: 21.72 → 22.29
Å, +5 % area), so every h_K from a relaxed cell read ~5 % high. The deck now
prints `OPENKAPITZA_BOX lx ly` after relaxation and the flux uses it. Found
while wiring read-in structures, where the built area is not even defined.

### a-SiO₂: the local geometry comes right before the network does

A 10¹⁴ K/s melt-quench with the Munetoh Tersoff already gives the right
Si–O / O–O / Si–Si distances (1.63 / 2.63 / 3.13 Å) and angles (145°, 109°),
yet only 73 % of Si is fourfold (15 % fivefold, 11 % threefold) and the
density is 6 % high. Bond lengths and angles alone would have passed this
glass; coordination and density are what reject it. Check all of them.

### Munetoh Tersoff a-SiO₂ keeps ~14 % fivefold Si

At 10¹³ K/s the glass has 80 % fourfold Si (14 % five-, 7 % threefold) and
2.31 g/cm³; a further 100 ps at 2000 K and re-cooling gives 81 % and 2.35.
A tenfold change in quench rate and an anneal near Tg barely move the
defect fraction, which points at the potential rather than the protocol.
**10¹² K/s glass (27 Dec 2026, Mac, 5.7 ns quench, 3.5 h):** 85 % fourfold
Si (10.9 % five-, 3.9 % threefold), 2.257 g/cm³, r(Si–O) 1.65 Å; the 10¹³ K/s
glass built beside it has 79 % (14.7 % five-, 6.5 % threefold), 2.268 g/cm³.
Ten times slower buys 6 points, so the rate matters a little, but the 95 %
target would need far slower quenches than MD reaches, if this potential
reaches it at all. Both glasses fail two checks, fourfold Si and the
Si–O length (1.61 ± 0.04 Å); density and angles pass. Every Si/SiO₂ h_K on
this potential states the defect content.

### Interface bonding: an anneal can leave the interface weakly coupled

Si(100)/a-SiO₂ joined with a 1.6 Å gap and annealed at 1200 K for 20 ps
ended with 2.8 Si(crystal)–O bonds per nm², 20 % of full oxidation
(13.6 per nm²), and 88 % of the top Si layer with no O neighbour — the
weakly coupled class, whose h_K Chen, Zhang & Li (2012, arXiv:1210.0354) find
5x lower than the strongly coupled one with a Tersoff-type potential at the same
quench rate. The builder
now reports coverage and class for every interface, and flags a preset that
missed its class.

### A strain-mode load stage must tile the relaxation window

The uniaxial-strain spot pressure (P1-10) adds a loaded stage after the
in-plane relaxation, with its own `fix ave/time` for the wall position.
`ave/time` fires only on timesteps that are multiples of its Nfreq, and the
stage starts at step `relax_steps` (the counter is not reset), so unless
`load_steps` divides `relax_steps` the average is never evaluated at the end
of the stage and `f_zav` is read stale. `_load_steps` refuses such a length.

## 5. Environment facts

### `minimize` advances the timestep counter

A `fix ave/time` with Nfreq = N defined after a `minimize` never outputs if
the following run ends on minimize_iterations + N rather than a multiple of
N; reading it then returns 0 with no error. Hit twice in one day. Put
`reset_timestep 0` after `minimize` whenever a later fix keys off step
multiples.

### `fix print` writes a step-0 line

At the start of a run, `fix print` writes the current values (here
`0 0 0` for freshly created tallies after `reset_timestep 0`). Code that
assumed the first sample was at step N was off by one sample. Align series
from the LAST sample, which is always the final step of the run.

### Three-body throughput is ~3-4x lower than first assumed

Measured: Tersoff 4.1e5 (macOS arm64) and 5.6e5 (cloud x86) atom-steps per
core-second; Stillinger–Weber 5.0e5. The cost model had 1.5e6 and 2.0e6 —
more than its 2x walltime safety factor, so cluster jobs would have hit the
wall and lost everything. Corrected in `compute/resources.py`; re-measure
with one short run on any new machine.

### What LAMMPS actually ships

`SiGe.sw` **does not exist** in the distribution. Present for this family:
`Si.sw`, `Si.tersoff`, `SiCGe.tersoff`, `GaN.sw`, `CdTe.sw`. Verify a file
exists before naming it; do not infer a filename from the element pair.

### Mass-mismatch model interface

When no cross-species fit is available, a legitimate fallback is one species'
potential with a different mass on the second atom type — `pair_coeff * * Si.sw
Si Si` with `mass 2` set to germanium's. There is no real chemistry across the
junction, only an acoustic mismatch. It is a standard model system and it
exercises the full pipeline with a genuine temperature jump, **but it is not
Si/Ge** and must not be compared against Si/Ge literature.

### Published Si/Ge reference values at 300 K

NEMD 315–368 MW/m²·K; AEMD sharp interface Si→Ge ~266; a cited DMM prediction
~417. The corrected Debye-DMM in this package returns 334. Use these for
orientation only — they are for unstrained, converged cells.

### Periodic cross-section must be a whole number of unit cells

x and y are periodic, so a box that is not an integer number of cells leaves a
seam where the images meet. Snap the cross-section, and compute the flux from
the **snapped** area — a 5.000 nm request becomes 4.888 nm, a 4.4 % area
difference that otherwise passes straight into h_K.

---

### Benchmark data may be buried in a thesis appendix, not the papers

**Symptom.** The papers that fit a correlation show agreement only as
nondimensionalised plots. PDF table extraction returns empty cells. The
primary dissertations are not openly available.

**Where to look instead.** A later thesis that *validates a model against*
those datasets often tabulates them in full, because the author needed the
numbers. Bahrami's 2004 Waterloo thesis, Appendix A.2, carries 207 conforming-
contact points from Hegazy (1985) as force and measured resistance, plus a
metadata table giving σ, m, the Vickers coefficients, k_s at the test
temperature and the specimen radius.

**Unit traps when using such a table.** Resistance is quoted in K/W, not per
unit area, so the specimen size is needed: `P = F/A`, `h = 1/(R·A)`. Check
whether the quoted radius is radius or diameter by reconstructing the pressure
range and comparing against the range the source states elsewhere — here
treating b_L as the radius gives 0.41–8.89 MPa against a published
0.459–8.769, and as the diameter gives 1.6–35.5.

**Rule.** Benchmark against the properties the source used, not your own
database. These tests ran at 110–145 °C where stainless conductivity is
~19 W/m·K against 16.2 at 300 K; using the database value puts ~19 % into
h_c and the suite grades the database instead of the correlation.

---

## 6. Working rules

### Do not fabricate data to make something run

Applies to potential parameters, hardness coefficients and benchmark values
alike. A fabricated potential produces numbers that look entirely reasonable and
mean nothing, which is worse than failing to run. In this project: `c1`/`c2` are
`null` in `materials.yaml`, `tests/benchmarks/` ships empty, and no `SiGe.sw`
was written. Say what is missing and stop.

### Interrogate files; do not assume their contents

Three consecutive failures in this project were the same error narrowing: a
filename, then an element label, then *which* label. Each was fixed as a
specific instance before the general lesson landed. Read the file and refuse
combinations that cannot be verified.

### ERROR: Cannot use fix npt on a non-periodic z dimension

**Symptom.** A deck dies immediately at the barostat line. Before that, it may
die even earlier with `ERROR: Unknown fix npt keyword: \`.

**Cause.** Two independent bugs in the same never-executed block.

1. The template wrote `\\` in a Python string, which renders as a **literal
   backslash** in the deck. LAMMPS continuation is `&`, not `\`, so the
   backslash was parsed as an `npt` keyword. The neighbouring block used a
   single `\` — a Python line-continuation that joins the lines before LAMMPS
   ever sees them — which is why one worked and the other did not.
2. `fix npt` requires every barostatted dimension to be **periodic**. In this
   workflow z is deliberately non-periodic (`boundary p p f`, walls at both
   ends) so heat cannot short-circuit around the box. Barostatting z is
   therefore always an error here.

**Fix.** For relaxation, barostat the **in-plane** dimensions only:
`couple xy x 0 0 Pdamp y 0 0 Pdamp`. That is not a workaround — the lattice
mismatch strain *is* in-plane, because the cell is built on one shared
in-plane constant. For a **normal load** (spot pressure) there is no barostat
answer: leave the bottom wall fixed, make the top wall mobile in z, and apply
a force per wall atom summing to sigma*A.

**Why it survived.** `spot_pressure_GPa` defaults to None and no fixture ever
set it, so the block was never rendered, let alone run — including by a
576-configuration deck audit whose grid left it at the default. **A config
option nobody exercises is untested code, however many tests surround it.**
Widen audit grids along the option axes, not just the numeric ones.

### A test that asserts deck text can lock in a broken deck

The spot-pressure block above had a dedicated passing test. It asserted that
setting `spot_pressure_GPa` put `"npt"` and the pressure in bar into the deck
— both true — and so it passed for as long as the feature was completely
non-functional. Deck text is not behaviour. A string assertion proves the
generator wrote what the author expected; only the engine can say whether what
the author expected is valid. Where a feature cannot be exercised against the
engine in CI, say so in the test name and treat the feature as unverified
rather than tested.

### A fix that lives in a script is not a fix

`potential_elements`, `potential_triples`, `complete_pairs` and
`match_species` were written to close three defects about potential-file
contents, were unit-tested, and were then called from exactly one place:
`scripts/smoke_lammps.py`. The library never called them. `build_input_deck`
fell back to the bare chemical symbols, so anyone driving the library directly
still got `pair_coeff * * SiCGe.tersoff Si Ge` — the invalid deck the helpers
existed to prevent — and `check_spec` never looked at the potential file at
all.

The defect was *recorded as fixed* in this very file while the library could
still emit it. The shakedown script passed because the script was the thing
holding the fix.

**How it was found.** Running the helpers against a real LAMMPS potentials
directory, then grepping for callers. The grep is the step that matters:
`grep -rn "complete_pairs" openkapitza/` returned nothing.

**Rule.** After fixing a defect, grep for the fix's callers and confirm the
path a user actually takes goes through it. A helper that only the test and
the demo call has not changed the product's behaviour. When a verification
script and the library both need a check, the check belongs in the library and
the script should call it.

**Also.** `match_species` is a trap for this specific job: it returns the
*first* label whose stem matches, which for "Si" in `SiCGe.tersoff` is
`Si(B)` — the parameterisation with **no** Ge cross terms. Use
`resolve_pair_elements`, which returns only a pairing carrying all eight
required triples. Measured against the real file: Si(B) 2/8, Si(C) 2/8,
Si(D) 8/8.

### Verify on a second platform before trusting a test suite

144 passing tests, an independent numerical audit and synthetic-profile
validation all ran on Linux against code written against the same assumptions.
The first run on macOS with real LAMMPS found six defects, including one — the
`/proc` zombie check — that no amount of re-reading the code would have
surfaced.

### Check the deck as text before spending compute

`validate_deck()` catches argument-order and alignment errors in microseconds
that LAMMPS reports only on reaching the offending line — which, for a fix set
up after equilibration, is minutes into a run.

### Run the cheap path first and say whether the expensive one would change the answer

The continuum calculation takes milliseconds; NEMD takes days. Sweep h_K across
its plausible band and report how far the joint conductance moves. If the span
is under ~5 %, the joint is constriction- or gap-limited and no MD campaign can
change the result. Never start a simulation campaign without showing that number
first.

### A result and its caveats are one object

Flags are structured, carry stable codes, and are rendered — never invented,
never suppressed. A number quoted without its flags is a different claim from
the one the calculation supports.

### When a test fails, suspect the invariant before the code

Developing the Gaussian gap integral, two successive "obvious" invariants
failed while the implementation was correct:

1. *Plain Jensen*, `I >= k_g/(Y+M)` — failed in 40 of 105 cases. The Gaussian
   is deliberately **not** renormalised over `t > 0`, because the `t <= 0` tail
   is contact area belonging to `h_c`. Jensen's inequality requires a
   normalised probability measure, so it simply does not apply.
2. *Jensen after dividing by the gas-covered area fraction* — still failed,
   min 0.825. Truncating at `t > 0` removes the low tail, so the truncated
   mean `E[t | t > 0]` is **larger** than `Y`; the bound has to use that larger
   mean, not `Y`.

The true invariant — Jensen on the normalised measure against the truncated
mean, `I/Φ(Y/σ) >= k_g/(E[t|t>0] + M)` — held in 540 of 540 cases with a
minimum ratio of exactly 1.00000, and an independent Monte Carlo agreed with
the quadrature to 0.009 %. Two wrong invariants in a row nearly triggered a
"fix" to correct code. Before editing, write down *why* the invariant should
hold; if the derivation needs an assumption the code deliberately breaks, the
test is wrong. Pin the corrected reasoning in the test docstring so the next
reader does not reach for the same wrong bound.

### Digitised figure data is a diagnostic, never a validation

113 points extracted from Song & Yovanovich's gap figures gave a geometric
mean model/measured of 0.885 with 99 % inside 2×. It would have been easy to
report that as "the gap model is validated". It is not, for two reasons that
must travel with any such number:

- **Known extraction bias.** Upper bounds recovered within 1–3.5 %, but lower
  gas pressures came out 25–45 % high because the extractor loses the dense
  overlapping low-pressure cluster — precisely the rarefied regime of
  interest. Quote the bias next to the statistic, keep digitised points in a
  separate file from exact tabulated ones, and exclude them from the headline.
- **Conditioning.** `h_g` was recovered as `h_j − h_c`, a difference of two
  larger numbers. That is well-conditioned only where `h_g` is comparable to
  or larger than `h_c`, i.e. at high gas pressure. The low-pressure end is
  doubly weak: biased extraction *and* an ill-conditioned subtraction.

What digitised data *is* good for: exposing a **trend**. The ratio fell
monotonically from 1.05 (rarefied) to 0.68 (continuum), and that shape — not
the aggregate number — is what identified a real modelling deficiency. Use
figure extraction to find structure, then demand exact numbers before changing
a default.

### `pgrep -f` in a wait loop matches the loop itself

`until ! pgrep -f job.py; do sleep 5; done` never exits: the loop's own
command line contains "job.py". Wait on an artefact the job writes on exit
(`echo done >> job.log`) instead.

### Long runs checkpoint, or they are lost

A 3-hour quench died at 68 % with a container restart and left nothing to
resume from. Anything longer than about an hour now writes restart files at
stage boundaries with a progress marker, and its runner resumes from the
last completed stage (`structure.amorphous.run_quench`). The same protects
against cluster walltime limits. A ramp must be split so each segment ramps
between its own end temperatures, or a resumed run would restart the ramp.

### Do not change a specified default to chase a residual

The continuum-limit shortfall above is real and physically explained, and the
gap integral demonstrably improves it. It was still added as **opt-in**, with
a test asserting the lumped `k_g/(Y+M)` remains the default, because the only
evidence is digitised data with a documented bias at one end and ~25 % of the
discrepancy is still unexplained. A model change justified by biased data can
be worse than the error it fixes, since it also destroys the agreement that
was previously honest. Implement the alternative, document the evidence, keep
the specified form until exact data settles it.

## 7. Electron–phonon transport at metal/non-metal interfaces (P1-14 survey, 23 Oct 2026)

Survey of the LAMMPS documentation and source, recent papers, and GitHub,
before building a two-temperature (TTM-MD) treatment. Values below are
quoted from the sources named; nothing here is from memory.

### LAMMPS `fix ttm` family — verified in the source of our build (30 Sep 2026)

Variants: `ttm`, `ttm/grid` (distributed grid), `ttm/mod` (file parameters,
T_e-dependent C_e, vacuum), `ttm/cascade`, and `ttm/thermal` (per-cell
properties file: `ix iy iz C_vol kappa_e gamma_p eta`). All in EXTRA-FIX,
which both our builds include.

- **Periodic in all three dimensions, or a hard error.** `fix_ttm.cpp`:
  "Cannot use non-periodic boundares with fix ttm". Our NEMD deck is
  `boundary p p f`. A TTM run must use `p p p` with a vacuum gap above the
  top wall wider than the potential cutoff, so the slab does not interact
  with its own z-image. The electron grid's diffusion is also periodic, so
  the electron-free cells (below) must separate the metal from its image.
- **No box change while the fix exists** ("Cannot use fix ttm/thermal with
  changing box shape, size, or sub-domains"). Define it after the in-plane
  relaxation and `change_box`; no `fix npt` afterwards. Orthogonal boxes only.
- **Electron-free cells.** In `ttm/thermal` a cell with `kappa_e = 0` and
  `gamma_p = 0` exchanges no heat with its neighbours (the face conductivity
  is the harmonic mean 2ab/(a+b), zero if either side is zero) and applies no
  force to its atoms. `C_vol` must stay > 0: the update divides by it. The
  initial T_e must be > 0 everywhere (`set`, `infile`), so the "zero-T_e
  vacuum" convention of `ttm/mod` is not reachable from input in `ttm/thermal`;
  use k_e = γ_p = 0 instead. The documentation page and the source disagree
  on the property checks (doc: "> 0"; source: "< 0 is an error"); the source
  is what runs.
- **Heat source:** `source P` times per-cell `eta` (≥ 0) heats the electrons
  directly. It cannot be a sink.
- **Tallies:** `f_ID[1]` electronic energy, `f_ID[2]` energy moved electrons →
  atoms on the step (extensive); `outfile N file` writes the T_e grid
  (`ttm`, `ttm/mod`, `ttm/thermal`; not `ttm/grid`). The documentation notes a
  half-step lag between the two energies.
- **gamma_p** is a friction coefficient in mass/time units (metal: g/mol/ps),
  per Duffy & Rutherford: γ_i = m_i g / (3 n k_B) with n the atom number
  density (Wang et al. 2012). Results depend on processor count through the
  random numbers (statistically equivalent).
- Shipped examples (`examples/ttm`): `in.ttm.thermal` with `props.in` (bcc Fe,
  fully periodic, uniform properties); nothing with an interface.

### Physics and methods

- **TTM-NEMD at a metal/non-metal interface** (Wang, Ruan & Roy, PRB 85,
  205311, 2012): electrons on the metal side only; heat injected and removed
  by PHONON thermostats; electron grid adiabatic at its ends. Pure Cu:
  TTM-MD κ = 415 ± 11 W/mK against ~401 measured; plain NEMD 13.6 (phonons
  only). Si/Cu: TTM-MD interface resistance ≥ 25 % above phonon-only MD.
  Adding R_ep in series to R_pp **over-predicts** the full TTM-MD result by
  6 % (g = 2.6e17) and 15 % (g = 5.5e16). Their R_ep carries a factor
  (κ_e/(κ_e+κ_p))^{3/2}, ≈ 1 for good metals. Requirements they state: >
  ~1000 atoms per electron cell; electron cells shorter than the cooling
  length; metal longer than the cooling length so a linear region exists.
  Potential caveat: their Si–Cu Morse cross term is not validated for
  transport.
- **Cooling length** (the decay length of T_e − T_p near the interface):
  l = (g/κ_e + g/κ_p)^(-1/2) ≈ √(κ_p/g) when κ_e ≫ κ_p (Li, Wang, Zhou, Ren
  & Li, arXiv:1412.2465). With the values below: Al √(8–17 / 2.45e17) ≈ 6–8
  nm; Cu √(17.6 / 5.5e16–8.3e16) ≈ 15–18 nm. The metal slab must be several
  cooling lengths long: tens of nm for Cu. Note h_ep = √(g κ_p) = κ_p / l.
- **Cross-interface electron–phonon coupling** (metal electrons straight into
  non-metal phonons): a parallel channel. Lu, Wang & Ruan, PRB 93, 064302
  (2016), Cu/Si TTM-MD with an added interfacial coupling G_ei set equal to
  G_ep (arbitrary, stated as such): TBR 2.8 → 2.29 × 10⁻⁹ m²K/W (−18 %).
  Sadasivam, Waghmare & Fisher (arXiv:1501.02763, first principles, TiSi₂/Si):
  electron coupling to interfacial modes is of the same order as to bulk
  metal phonons, and its conductance comparable to the phonon–phonon one.
  Li et al. (arXiv:1412.2465): the series–parallel network
  σ = 1/(R_m^e + R_ep) + 1/(R_m^p + R_pp); for some pairs (Pb/diamond) the
  interfacial channel dominates. **Status: real but unquantified for our
  pairs; no reliable way to predict G_ei.** Not modelled; to be flagged.
- **Rough interfaces:** Wu, Li, Huang & Tang, PRB 112, 035306 (2025),
  "electron density-corrected" TTM-MD for Cu/GaN with fractal roughness;
  validated against Cu/diamond, Cu/BN, Al/GaN experiments better than plain
  NEMD. Abstract only (paywalled).
- **Spatially varying TTM in LAMMPS for NEMD** (Baer & Walker, J. Mol. Model.
  31, 220, 2025; the per-cell-property approach behind `ttm/thermal`, whose
  face conductivity cites Baer): Ni, frozen ends + Langevin, 1×1×M grid with
  ~1600 atoms per cell, 0.5 fs. Lessons they report: TTM coupling LOWERS the
  MD lattice conductivity (~30 % at κ_e = 0), so the coupled phonon κ is not
  the uncoupled one; short systems need separate electron and lattice
  gradients (a single Fourier fit is wrong); steady state took 0.4–1 ns;
  interface temperature jumps were noisy (some negative) and they prefer a
  series-resistance method including the non-equilibrium region. They quote
  a ~700 Å electron–phonon equilibration length for Ni, far longer than
  √(κ_p/g) ≈ 7 nm from the same inputs; unresolved here.

### Input values, ~300 K (sourced)

| Metal | g (W/m³K) | κ_p lattice (W/mK) | κ_e (W/mK) | C_e |
|---|---|---|---|---|
| Al | 2.45e17 (Lin, Zhigilei & Celli, PRB 77, 075133, 2008) | 10.7 p-p only / **8.1** with p-e (Tong et al., arXiv:1907.01364); literature 5.8–21.1 quoted there; 17.0 MEAM Green–Kubo (Yang et al.) | 225.8 (DFT, Tong et al.) | — |
| Cu | 5.5e16 (Lin et al. 2008, ab initio); 8.31e16 (Zhang et al., arXiv:2202.03089, T_e = 315 K); 2.6e17 (Eesley 1986, as quoted by Wang et al.) | 19.6 / **17.6** (Tong et al.); 13.6 EAM NEMD (Wang et al.) | 360.9 (DFT, Tong et al.); 401 total, Wiedemann–Franz (Lu et al.) | 96.8·T J/m³K (Wang et al.); 5.26e4 J/m³K at 300 K (Lu et al.) |

Tong et al. also list Au, Ag, Ni, Pt, Ti (λ_ep, κ_p, κ_e) and report the
dimensionless λ_ep, not g. T_e-dependent g, C_e, κ_e for many metals and
semiconductors: XTANT-3 data set (github.com/N-Medvedev/XTANT-3_coupling_data,
GPL-3.0, Medvedev & Milov, PRB 102, 064302, 2020 for metals); lowest T_e per
file not yet checked.

**Consequences.** (1) κ_p for the estimate should be the REAL lattice value
(with phonon–electron scattering), not the MD one: MD has no electrons, and
the MEAM Al value (17.0) is 2× the first-principles 8.1, which moves h_ep by
√2. (2) Cu's g spans ~5× → h_ep ~2.2×. Report the estimate as a band.

### Validation targets (300 K)

- Al/Si: phonon-only MEAM NEMD 0.47 GW/m²K, series 0.37 (Yang et al.,
  arXiv:1401.5550). TDTR: 0.35 (Minnich et al.), 0.22 (Zhang et al., Carbon 64,
  61), and Hopkins et al. (PRB 82, 085307, 2010, Table I, now in
  `tests/benchmarks/kapitza_measured.csv`): 0.158–0.193 with the native oxide
  stripped, 0.115–0.144 with it, falling with roughness in both classes.
  Experiment includes oxide and roughness: a bracket, not a test.
- Al/diamond (no electrons in the model): MTP-NEMD 284 ± 22 MW/m²K; TDTR
  21–390 depending on surface (Adnan, Neupane & Feng, IJHMT 235, 126227, 2024).
- Cu/Si: TTM-MD only (Wang 2012; Lu 2016), both on an unvalidated Morse
  cross potential. No direct Cu/Si experiment found in this pass.

### GitHub

No public TTM-MD interface workflow found (the GitHub search API is blocked
from this environment; web search only). Useful: the XTANT-3 parameter set
above. The LAMMPS examples are bulk-only.

### Design decisions taken from this survey

1. Keep the series estimate, but take κ_p from first principles (with p-e
   scattering) by default, report g and κ_p as ranges → an h_ep band; flag
   that the series form over-predicts the coupled resistance by ~6–15 %.
2. TTM-MD deck: `ttm/thermal`, electrons on the metal side only (k_e = γ_p = 0
   elsewhere), electron-free buffer cells at both ends of the metal so the
   periodic electron grid is broken, `boundary p p p` with vacuum headroom,
   fix defined after relaxation. Heat in and out through the existing phonon
   Langevin reservoirs (Wang 2012); electron source as an option later.
   Separate T_e and T_p profiles → R_ep and R_pp separately.
3. Metal slab ≥ several cooling lengths: Al ≳ 30 nm, Cu ≳ 60–90 nm. That is a
   cluster-size cell; here only plumbing.
4. Cross-interface coupling: not modelled; raise a flag with every metal h_K.


### 7.x TTM-NEMD as built (`md/ttm.py`, 23 Oct 2026)

- **Deck.** `NEMDSpec(ttm=TTMSpec("Al"))`: `boundary p p p`; headroom gets the
  vacuum guard (default 12 Å) on top of the piston's travel; after relaxation
  the deck prints `OPENKAPITZA_VACUUM_GAP` and `quit`s if the gap is below the
  guard. `fix twotemp gmetal ttm/thermal` is defined after equilibration (box
  final), on the mobile metal atoms including those in the reservoir.
  `ttm_props.in` (written by `nemd.ttm_properties`, and by `write_campaign`):
  1×1×Nz grid, metal cells with C_vol, κ_e, γ_p; others κ_e = γ_p = 0.
- **Parameters (Al, 300 K):** C_e = 135 J/m³K² × T (Kittel), κ_e 225.8 W/mK,
  g 2.45e17 → γ_p = 2.65 g/mol/ps (electron–lattice time 10 ps). Cooling length
  √(κ_p/g) with the p-p-only κ_p (10.7): 6.6 nm; fit exclusion 3 l_c = 20 nm.
  Cu: 46 nm. **A converged Al cell needs ≳ 30 nm of metal; Cu ≳ 60 nm.**
- **Electron temperature is thermodynamically noisy; never read a snapshot.**
  Equilibrium bulk-Al check (1024 atoms, periodic, no gradient): lattice
  ~292 K, electron snapshots every 2 ps ranged 243–369 K with mean 289 K — no
  bias, but δT_e ≈ T/√(C_e V/k_B) ≈ 40 K, because the electrons' heat capacity
  is ~60x the lattice's smaller and k_e couples the whole metal into one small
  reservoir. In an interface cell with ~20 nm³ of metal that is ~±27 K per
  snapshot, larger than the whole metal-side gradient. The first interface run
  read its snapshots as "electrons 20–40 K hot" before this check. The deck
  now averages the metal's mean T_e in production (`T_e_mean.dat`, from
  `f_twotemp[1]` minus the fixed electron-free cells) on the same windows as
  the lattice profile.
- **Measurement.** `measure_kapitza` starts the metal-side bulk fit
  `exclusion_lc` cooling lengths from the interface. `compare_runs` turns a
  phonon-only/TTM pair of the same cell into h_ep = 1/(1/h_TTM − 1/h_pp) with
  errors in quadrature, and declines to quote it when not resolved.
- **First interface pair (plumbing, 23 Oct 2026).** Si(100)/Al hetero cell, 5,901
  atoms, 1.6 nm wide, 14 nm Al, MEAM, 6 ps relax + 6 ps equilibration + 20 ps
  steady + 40 ps production, exclusion 1 l_c, 2 nm electron cells (~320 atoms).
  Both decks ran end to end; vacuum gap after relaxation 22.3 Å (guard 12).
  Neither run was steady: hot and cold reservoir fluxes differ by 85 % (pp)
  and 102 % (TTM), the jump trends +101 % across production (pp). h_K: pp 340
  ± 99, TTM 1207 ± 917 MW/m²K; `compare_runs` correctly refused to quote h_ep
  (1/h_TTM − 1/h_pp = −2.1 ± 1.1 × 10⁻⁹ m²K/W, wrong sign, not resolved).
  Electrons vs lattice in production: mean of 8 T_e snapshots over the metal
  292.4 K, metal lattice mean 288.6 K — equal within the snapshot noise
  (±27/√8 ≈ ±10 K), so the 315–331 K seen during the steady stage was noise,
  as the bulk check predicted. Steady state needs ~0.4–1 ns (Baer & Walker
  2025), ~10x this run: cluster.
- **Checks raised by `check_spec`:** cross-interface channel not modelled
  (always); metal shorter than 2·exclusion; < 1000 metal atoms per electron
  cell (Wang et al.); electron cell longer than the cooling length; reduced
  exclusion.

### Lessons

- **Check a citation's author list against the paper.** arXiv:1401.5550 is
  N. Yang, T. Luo, ..., G. Chen; this repository called it "Liang et al." in
  five places, and attributed its g to the paper rather than to Lin et al.
  2008.
- **A back-solved input that reproduces a published number is not a check.**
  The estimate's "reproduction" of 0.37 GW/m²K used k_p = 12.3, chosen to hit
  0.37 from 0.47. The paper's own inputs (G_pp 0.46, k_p 17.0) give 0.375 —
  the test now uses those.

## 8. Literature survey across all topics (23 Oct 2026)

Extends §7 to every topic covered so far. Each entry: what the source says,
then what it changes here. Numbers are quoted from the sources named; where
only an abstract was reachable, it says so.

### 8.1 Contact conductance

- **Our constants are the published ones.** Yovanovich, Bahrami & Culham
  (HT2005-72850, 2005): plastic CMY h_c σ/(k_s m) = 1.25 (P/H_c)^0.95; Mikic
  elastic h_e = 1.55 k_s (m/σ)(P/H_e)^0.94 with H_e = E′m/√2; plasticity index
  γ = H_mic/(E′m), γ ≥ 3 predominantly elastic, γ ≤ 0.33 predominantly
  plastic ("for most engineering surfaces the asperity deformation mode is
  plastic"). `contact/regime.py` uses ψ = 1/γ with the same thresholds. Song &
  Yovanovich (J. Thermophys. 2, 43, 1988): the 1.25/0.95 correlation is valid
  for 10⁻⁶ ≤ P/H_c ≤ 2.3×10⁻²; measured pressure exponents 0.94–0.97.
- **CMY under-predicts at LIGHT loads, the packaging regime.** Milanez, Culham
  & Yovanovich (AIAA 2002-0787): bead-blasted SS 304 in vacuum, 16 kPa–3 MPa;
  the Gaussian (CMY) model under-predicts first-loading data by ~40 % (σ =
  0.72 µm) to ~70 % (σ = 1.31 µm) at light loads. Cause: real surfaces lack the
  tallest Gaussian asperities (truncation), so the mean-plane separation is
  smaller than CMY assumes. Milanez, Yovanovich & Mantelli (AIAA Thermophysics
  2003): a truncated-Gaussian model cuts the RMS error from 21–48 % to 5–18 %;
  fitted truncation 3.5–4.2 σ; profilometer R_p/σ is NOT a reliable estimate
  of it; at 15.8 kPa, z_trunc 4.1 → 3.3 changes h_c by ~150 %. Heat-sink
  mounting pressures in electronics are 0.07–0.17 MPa (Electronics Cooling,
  "Calculating interface resistance", web version 2023), i.e. inside this regime.
  **Consequence:** flag CMY below ~0.5 MPa as a likely under-estimate
  (tracker P0-7); a truncated-Gaussian option needs the paper's correlation,
  which was garbled in the retrieved text.
- **Our own benchmark shows the same bias, and where it starts.** Binned by
  Y/σ (Yovanovich separation), measured/predicted over the 207 points: 0.90
  (< 2.8), 0.91 (2.8–3.0), 0.93 (3.0–3.2), 1.05 (3.2–3.4), 1.23 (> 3.4); by
  pressure, 1.36 below 0.5 MPa. The crossover sits just below the fitted
  truncation levels (3.5–4.2σ), as the mechanism predicts. `light_load_check`
  uses these thresholds.
- **Asperity models vs. full theory.** Afferrante, Bottiglione, Putignano,
  Persson & Carbone (Tribol. Lett. 66, 2018): GW-type asperity models
  "cannot correctly capture" contact area and separation; interacting-asperity
  models and Persson theory agree with boundary-element results. Mechanics
  only, no conductance comparison. Komvopoulos (Front. Mech. Eng. 6:36, 2020)
  likewise rejects GW for multiscale (fractal) surfaces. **Consequence:** CMY
  stays (it is calibrated on thermal data, which these are not), but a
  Persson-type alternative is the natural Phase-0 extension if light-load
  errors matter.
- **In electronics, the gap often dominates a bare joint.** Electronics
  Cooling (2023), Al 6063 heat sink on alumina in air: joint resistance
  2.67 → 1.90 cm²K/W over 0.007–0.35 MPa, gap-dominated; silicone grease
  lowers it ~10x (0.34 → 0.21 cm²K/W). Supports P0-1 (filled joints).
- Multiscale TCR for packaging exists (Cui, Li, Xuan & Zhang, Int. J. Therm.
  Sci. 83, 16, 2014: lattice Boltzmann on measured profiles + finite
  differences), but none found that bridges MD Kapitza to CMY as this project
  does.

### 8.2 Gap conductance and accommodation

- **Clean machined/polished surfaces accommodate He far less than technical
  ones.** Trott, Rader, Castañeda, Torczynski & Gallis (AIAA 2007-4039; SAND
  reports 2004-5329, 2005-6084): 304 SS, ±0.02: Ar 0.87, N₂ 0.80 (finish-
  independent), He 0.36 machined / 0.40 polished. Our default He on SS 304 is
  0.63 (Song & Yovanovich 1989, bead-blasted, air-exposed). Both are
  measurements; the spread is surface state.
- **The extracted α depends on the analysis model.** The same Trott data give
  Ar 0.87 (Sherman–Lees) vs 0.94 (GTR), He 0.36 vs 0.38. An α is only
  transferable together with the gap model it was fitted with; ours is the
  Song–Yovanovich form, matching our default's source.
- **Recommendation from the rarefied-gas side** (Roohi, arXiv:2606.14039,
  2026 review): accommodation is uncertain at "several-percent-to-tens-of-
  percent" depending on surface state; report a band, and MD on pristine
  surfaces can predict a real wall worse than a fitted Maxwell α.
  **Consequence:** propagate an α band through h_g by default for He (tracker
  P0-8); keep MD α as compare-only.
- P0-3 (exact tabulated h_j(P_gas) data to settle the continuum-limit
  shortfall): not found in this pass.

### 8.3 NEMD interfacial conductance

- **NEMD and equilibrium MD measure different conductances.** Merabia &
  Termentzidis (arXiv:1209.3485): for LJ interfaces NEMD exceeds EMD by ~5x
  typically, by >10x near mass ratio 1, and they estimate ~3x for Si/Ge. EMD
  gives the Landauer (equilibrium-distribution) conductance and agrees with
  DMM; NEMD agrees with a generalised AMM that accounts for non-equilibrium
  distributions. Use NEMD for steady-state experiments (3ω), EMD for transient
  pump–probe (their suggestion). **Consequence:** P1-8's closing criterion
  ("agree within joint uncertainty") is wrong in principle; change it.
- **Converged Si/Ge is above our quoted band.** Feng, Zhong, Shi & Ruan (PRB
  99, 045301, 2019): Tersoff, Ge lattice-matched to Si (no strain), Langevin
  ±30 K, 0.5 ps damping; G nearly converged at 152 nm total length; 28Si/73Ge
  4.5×10⁸ W/m²K at 300 K; high inelastic share. Our §5 band (NEMD 315–368)
  came from shorter cells. **Consequence:** add 450 to the P1-4 reference set
  with its length, and note our cells (≤ 20 nm) sit on the steep part.
- **Reservoir length is a convergence axis.** Wei et al. (Chin. Phys. B 34,
  116301, 2025): Si/Ge ITR linear in 1/L_sys AND 1/L_bath, extrapolable;
  coupling τ negligible below ~5 ps; size effects from phonons < ~6 THz.
  Balasubramanian & Puri (APL 99, 013116, 2011): R_K falls steeply from 1 to
  40 nm, then levels. **Consequence:** add L_bath to the P1-3 campaign.
- **Spectral and quantum corrections.** Xu, Yang & Zhou (arXiv:2206.05403):
  per-frequency correction with dn_BE/dT on an MD-derived transmission; LJ
  system, 1–40 K only. Rajabpour et al. (arXiv:2407.15404) apply the same
  Landauer-type weighting at 300 K for Si/diamond. Our rule (§3: report
  uncorrected as primary, correction as a labelled bracket) stands; a
  spectral (frequency-resolved) correction is the defensible form to offer.
- **Pressure.** Hohensee, Wilson & Cahill (Nat. Commun. 6, 6578, 2015):
  metal/diamond TDTR to 50 GPa; conductance increases weakly or saturates;
  pressure suppresses extrinsic (weak-bonding) effects. Relevant to P1-9/P1-10:
  expect a strong pressure effect only where the as-built interface is weakly
  bonded.

### 8.4 Interatomic potentials and Tier-2 MLIPs

- **Empirical potentials can be off by ~3x for interface conductance.**
  Rajabpour, Mortazavi, Mirchi, El Hajj, Guo, Zhuang & Merabia
  (arXiv:2407.15404): moment-tensor potential for Si/diamond, trained with
  interface configurations and active learning, gives the infinite-length
  ITC within ~10 % of experiment; Tersoff and Brenner over-estimate by "a
  factor of about 3" (stiffer interface bonding, over-predicted group
  velocities). Interface-localised modes (8–12 THz) carry ~40 % of the ITC.
- **GaN/SiC: MD ~2x experiment.** Mu et al. (arXiv:1905.04171): bonded
  GaN-SiC TDTR 169 MW/m²K as-bonded (3 nm amorphous layer), 229 after
  1000 °C anneal; MBE/MOCVD with AlN 189–200; cited MD ~500. NEP-MLIP work
  on Ga₂O₃/SiC (Liu et al., arXiv:2605.05620) gives 550–700 against
  measurements of 140–162 for real (SiOₓ-containing) interfaces — the gap is
  interface structure, not only the potential.
- **Foundation models are not yet reliable for thermal transport.** Anam et
  al. (arXiv:2509.03401), 2,429 OQMD structures: lattice-k log₁₀ MAE vs DFT
  0.17 (EquiformerV2 fine-tuned) to 1.0 (MACE-MP-0a); dynamic stability 81 %
  (EqV2-FT), 53 % (MACE), 48 % (CHGNet); force RMSE does not predict phonon
  quality. **Consequence:** Tier 2 means a potential trained or fine-tuned on
  the interface, passed through our elastic / phonon / bulk-k gate — never a
  foundation model as shipped.
- **LAMMPS access.** MACE via `pair_style mliap unified` (ML-IAP + KOKKOS +
  Python, GPU only, beta, LAMMPS develop branch; mace-docs). NEP: fastest of
  NEP/DP/MACE/NequIP on GPU (NEP review, arXiv:2501.11191); in LAMMPS
  through the NEP_CPU interface. **Consequence:** the cluster build needs GPU
  nodes for MACE; NEP runs on CPU.
- **Validate MLIPs on interface force constants, not only bulk** (Wyant,
  Rohskopf & Henry, Ge/GaAs SNAP, Comput. Mater. Sci. 2021): interface IFC2s
  return to bulk-like within ~1 nm; mixing rules are unlikely to work.

### 8.5 a-SiO₂ and Si/SiO₂

- **Attribution corrected.** The 0.83 ± 0.25 / 4.27 ± 1.78 × 10⁻⁹ m²K/W
  strong/weak targets are Chen, Zhang & Li (arXiv:1210.0354): Tersoff Si with
  a Tersoff-type SiO₂ set, α-quartz melted at 3000 K, 10¹³ K/s; classes set by
  the join gap L₀/N_c (N_c = 20 strong, 2 weak). Lampin et al. are their
  ref. 45 (0.4 × 10⁻⁹ at 500 K). Fixed in code and docs.
- **Tersoff SiO₂ densities are off; COMB3 is closer.** France-Lanord,
  Soukiassian, Glattli & Wimmer (arXiv:1510.05416): Tersoff α-quartz 2.446 vs
  2.649 g/cm³; COMB3 (variable charge) near experiment, a-SiO₂ k 1.455 vs
  1.3–1.5 measured; a ~1 nm sub-oxide layer reproduces experiment better than
  a sharp interface; Si/SiO₂ resistance halves from 300 to 900 K. COMB3 needs
  charge equilibration (cost) and small timesteps. Consistent with P2-2's
  hypothesis that the potential, not the rate, sets our defects.
- **Open Si/SiOₓ MLIP.** Cvitkovich et al. (J. Chem. Phys. 161, 144706,
  2024): GAP (SOAP) for thermal oxidation of Si; oxide 2.5 g/cm³ (exp.
  2.24–2.36), interface 2.37 (exp. 2.36–2.41), roughness 0.79 Å (exp.
  0.4–0.9), mostly fourfold Si; potential, structures and data on GitHub
  (lukas-cvitkovich/MLFF-SiOx). No thermal validation. A Tier-2 candidate for
  P2-2 / P2-3, after our gate.
- **Modal picture.** Gordiz, Muraleedharan & Henry (arXiv:1807.06633,
  Tersoff): ~650 MW/m²K at 600 K; interfacial modes ~3 % of states but ~18 %
  of conductance; TDTR/FDTR/3ω barely resolve the Si/SiO₂ interface
  resistance, so experiment is weakly constraining.

### 8.6 Lattice matching and interface building

- pymatgen `ZSLGenerator` / `CoherentInterfaceBuilder` (Zur–McGill): general
  (not orthogonal) supercells, strain on the film only, terminations
  enumerated (`termination_ftol`), default gap 2.0 Å. Our matcher deliberately
  differs: rectangular only (the NEMD box stays orthogonal, and `fix ttm`
  requires orthogonal), mismatch split between the sides, registry-based gap.
- **Registry, measured here (23 Oct 2026).** `scan_registry` on Si(100)/Al(100)
  (8.59 Å matched cell, MEAM, 4×4 shifts, thin slabs, box-fixed minimisation):
  relaxed interface energies span 8.6 meV/Å² (~0.14 J/m²); minimum at
  (0, 2.15) Å. Unrelaxed (`run 0`) energies correlate only weakly with the
  relaxed ones (r = 0.37), and the geometric hollow score (mean lateral
  clearance) anti-correlates (r = −0.38) — geometry is not a proxy for
  bonding here. On Si(111)/Al(111) (11.5 × 20 Å cell) the clearance is the
  same at every shift: many atoms per plane average the registry out, as for
  an incommensurate interface. Rule: choose registry by relaxed energy with
  the production potential; use clearance spread only to ask whether it can
  matter.
- **Registry is a separate search.** Tang & Butler (arXiv:2608.19933,
  RegFGW): after ZSL, an optimal-transport score plus Bayesian optimisation
  over the in-plane shift; ZSL "considers only geometric commensurability".
  Ours sets the gap from the registry it is given but does not search
  registries. **Consequence:** add a registry scan (static energy over a
  lateral grid) to P2-1's open items.

### 8.7 MD inputs and LAMMPS

- **Bulk k (5c):** Dong, Fan, Shi, Harju & Ala-Nissila (arXiv:1805.00269),
  Tersoff Si 300 K: Green–Kubo 250 ± 10; NEMD 1/κ–1/L linear only for
  L > 200 nm (260 ± 10); fitting L < 200 nm gives 220. Our 8.7–34.8 nm SW
  cells are an order of magnitude short of the linear regime — consistent with
  P5-1's CRITICAL guard. Their caveat: the heat current for many-body
  potentials must be implemented correctly. LAMMPS `compute heat/flux` says
  the stress/atom route gives "unphysical values" for angle-type terms and
  `compute centroid/stress/atom` was "implemented specifically for such
  cases". **Consequence:** any Green–Kubo path for Tersoff/SW/MEAM uses
  centroid/stress/atom.
- **Nanohardness (5d):** Yang, Zhang, Xiao, Wang & Bai (Sci. Rep. 7, 16053,
  2017): Cu hardness rises then falls with depth below ~100 nm because of tip
  roundness; MD loads are higher (strain rate, contact-area definition); a
  sharp-tip MD gave hardness ~100x experiment. Abram, Chrobak & Nowak (PRL 118,
  095502, 2017): Si pop-ins at ~9–10 nm from extruded Si-III/XII. Supports
  5d staying compare-only.
- **LAMMPS 30 Sep 2026 stable (our build):** C++17 and CMake ≥ 3.20 (KOKKOS:
  C++20); format strings for thermo, `fix ave/time`, `fix ave/chunk` are now
  checked against the data (our decks set none); removed ATC, AWPMD, POEMS,
  ML-RANN, VTK (none used); new `fix baoab`; KOKKOS styles more than doubled.
  4 Jul 2026 feature release: restart-format changes for `fix gjf`,
  `fix press/berendsen` (not used); no changes to ttm, MEAM or heat flux.

### 8.8 Lessons from the survey itself

- **Three citations in this repository were wrong** and two shaped targets:
  "Liang et al." for Yang et al. (§7), "Lampin et al." for Chen, Zhang & Li
  (§8.5), and a verbatim Fan & Manson quote that is not in the abstract and
  could not be checked at the time (the full text, read 23 Oct, confirms it:
  §8.2). Rule: before a source enters code or a target, check the author list
  on the abstract page, and quote only text actually read.

## 9. Filled and bonded joints (P0-1, 23 Oct 2026)

Survey and design for joints that are not bare contact: thermal interface
materials (grease, gel, pad, PCM, adhesive) and bonds (solder, sintered Ag,
die attach). Built as `network/stack.py`; `build_joint(..., fill=tim_fill(...)
| bond_fill(...))` routes `run_continuum` through it.

### Sources

- **Model form.** R_TIM = BLT/k_TIM + R_c1 + R_c2: bulk plus two boundary
  resistances (Mahajan, "Thermal Interface Materials: A Brief Review of Design
  Characteristics and Materials", Electronics Cooling, Feb 2004; Xing, Xu,
  Song & Deng, Nanomaterials 12, 3365, 2022). R_c comes from the real contact
  area of the TIM on rough surfaces: pressure, capillarity, trapped air
  (Prasher). The equations were images on the pages read, so only the form is
  used.
- **BLT** depends on the TIM's yield stress and pressure, with a size-
  dependent yield stress (Prasher, IEEE TCPT 28, 230, 2005; abstract only).
  Not modelled: BLT is an input.
- **Class ranges of the TOTAL R_TIM** (Blazej, Electronics Cooling, Nov 2003,
  K cm²/W): grease 0.2–1 (traditional ~1, newest ~0.2), elastomeric pad 1–3
  (~0.25 mm, ~700 kPa), tape 1–4, PCM 0.3–0.7, gel 0.4–0.8, adhesive < 1 (best
  0.15), solder < 0.05. Worked example there: 0.1 mm grease is 56 % of 0.4
  K cm²/W, so its two boundaries carry ~17 mm²K/W; 0.2 mm pad 90 % of 1.7.
  Datasheets often use K in²/W (× 6.45 → K cm²/W).
- **Bond layers.** SAC (all variants) ≈ 60 W/mK at 25 °C, AuSn 80/20 57 W/mK;
  rule-of-mixtures estimates for solders "can lead to significant errors"
  (Wilson, "Thermal Conductivity of Solders", Electronics Cooling, Aug 2006).
  Pressure-less sintered Ag 80–190 W/mK depending on porosity (17–55 %) and
  sintering (Murali et al., IMAPS 2023; laser-flash 223.9 W/mK at 1–17 %
  porosity quoted there); the data are not monotonic in porosity, so no
  porosity correlation is used. Intermetallic (Cu₆Sn₅, Cu₃Sn) conductivities:
  no source read; user input.
- **Voids.** No closed form. Alavi, De Ceuninck & Daenen (Electronics 13, 2188,
  2024, IGBT solder layer, FE + ML): small voids (10–50 µm) negligible (< 0.05 %
  change); one large void raises R_th more than several small ones of the
  same area; from 5 % void area some layouts, from 7.5 % all, exceed a 20 %
  R_th increase. Shape barely matters (< 1 %).
- **Degradation** (NREL/DuPont, NREL/CP-5400-68014): greases lose performance
  through pump-out and dry-out over −40/125 °C cycling. Not modelled.

### Design

- Filled: bulk t/k per layer plus measured R_c1 + R_c2, or a measured total at
  the working pressure. Missing R_c → bulk only, `STACK_INCOMPLETE` WARNING,
  h_joint an upper bound; the class check is skipped (a partial R against a
  total range would mislead). BLT < 2σ_eff → `STACK_THIN_TIM` (asperities
  bridge the TIM; the parallel solid path is not modelled).
- Bonded: t/(k(1 − f)) per layer, plus the two atomic faces at full contact
  (Kapitza, UNSCALED — xi = 1). h_K from the user/MD, else DMM when both
  neighbours are in `materials.yaml`. A missing face is graded by what it
  could do at 100 MW/m²K (low end of the measured solid–solid interfaces in
  §7–8): > 5 % of R → WARNING and upper bound, else INFO. A 30 µm solder: INFO;
  a 200 nm metal film: WARNING — the thin-film case where this project's MD
  matters directly (P0-5).
- Voids: area-reduction estimate with the direction of its error stated
  (`STACK_VOIDS`, WARNING above 5 %).
- Output: a `StackResult` and, for existing consumers, a `NetworkResult` view
  (xi = 1, no constriction, no gas path); Monte Carlo over layer t, k, R_c,
  R_measured, h_K with stated uncertainties; report section of its own.

## 10. Material data verification (P0-6, 23 Oct 2026)

`materials.yaml` is now sourced PER FIELD (`sources:` under each entry). What
was checked, against what, and what changed:

| Material | Field | Old → new | Source |
|---|---|---|---|
| Si | E, ν | 160 GPa, 0.22 → 162.5, 0.223 | George, EMIS Datareview 1997, Hall's C_ij: Voigt 165.6/0.218, Reuss 159.4/0.228; Hill mean |
| Si | v_L, v_T | 8433, 5843 (kept) | = √(C₁₁/ρ), √(C₄₄/ρ): [100] values, not isotropic averages (Hill isotropic would be ~8950 / 5340) |
| Si, Ge, Al, Cu, Ni | θ_D | kept | Kittel 8th ed.: 645, 374, 428, 343, 450 K |
| SS304 | θ_D | 477 → 470 | no 304 value found; Fe (Kittel) as proxy |
| Si, Ge, Al, Cu | k | 148 → 149, 60 → 60.2, kept, kept | elements data page (CRC/WebElements columns) |
| SiO₂ | k, ρ, E, ν | 1.38 → 1.30, 2200 → 2201, 73 → 72.7, 0.17 → 0.16 | Corning HPFS datasheet, 25 °C |
| SiO₂ | Hv | 8.9 → 5.12 GPa | Corning: KNOOP 522 kg/mm² at 100 g; 8.9 GPa is a nanoindentation-scale hardness, wrong for a microhardness field |
| Cu | E, Hv | 120 → 117 GPa, 0.6 → 0.36 GPa | Aurubis C10100 datasheet (117 GPa; soft ≥ 35 HV; k 391 for OFE at 20 °C); Samsonov via data page: 343–369 MPa |
| Al, Cu, SS304(L) | v_L, v_T, ρ, ν | Al 6420/3040 → 6350/3100, ρ 2710; Cu 4760/2325 → 4680/2260, ν 0.35; SS 5790/3100 → 5640/3070, ρ 7900 | Coppens & Wilson, NPS-61-79-004 (1978), Table 1, after Ewing, Jardetzky & Press (1957) |
| Al | Hv | 0.35 kept | Samsonov 160–350 MPa: top of the range |
| Ni 200 | k, ρ, E, ν | 70 → 70.3, kept, 207 → 205, 0.31 → 0.29 | Special Metals SMC-061 (2006) |

DMM h_K moved by +5 % (Si/Al), −7 % (Si/Cu), −8 % (Al/Cu); Si/Ge unchanged.
The contact benchmark is unaffected (it carries its own properties).

Not found in this pass: Vickers hardness of single-crystal Si and Ge as
numbers (Si: ⟨100⟩ 10–15 % softer than ⟨111⟩, Vabishchevich 2017; instrumented
indentation unreliable for phase-transforming Si, Haberl et al. 2012); SS304
and Ni 200 Vickers (datasheets give HRB/HB only, and a conversion would be our
number, not theirs); SiO₂ θ_D. The rule held: a field gets a citation only if
the cited page states that number.

## 11. Equilibrium (temperature-fluctuation) cross-check as built (P1-8, 23 Oct 2026)

`md/emd_kapitza.py`: the NEMD deck up to the end of equilibration (same cell,
relaxation, piston), then NVE with no reservoirs, logging each slab's kinetic
temperature and total energy. τ from the autocorrelation of ΔT gives
h = C_r/(A τ), C_r = C_aC_b/(C_a+C_b), C = 3Nk_B.

- **Use slab ENERGY, not kinetic temperature.** First Si/Ge run (1,184 mobile
  atoms, 2.5 nm slabs, SiCGe.tersoff, 1 ns): the kinetic-temperature ACF fell
  to ~0.3 within 0.05 ps — each slab swaps energy between its own kinetic and
  potential parts on vibrational time scales — and the interfacial decay was
  buried. Total slab energy (ke/atom + pe/atom) moves only through the
  interface (frozen walls do no work): its ACF decays smoothly.
- **It decays in two stages.** Energy-based run: a fast partial drop
  (τ₁ = 0.87 ps, 42 % of the variance; most likely the per-atom potential-
  energy split across the interface jittering) and the slow interfacial
  relaxation (τ₂ = 32 ps). A single exponential fitted between 1.0 and 0.5
  ACF(0) mixed them (9.5 ps). `h_from_series(model="biexp")` fits both (grid
  over τ₁, τ₂ with linear least squares for the amplitudes; no SciPy) and
  takes τ₂.
- **Statistics.** Synthetic Ornstein–Uhlenbeck checks: τ reads low by ~10 %
  with 143 τ of data and ~5 % with 714 τ; `check` flags series shorter than
  500 τ. The 1 ns local run is 31 τ₂ long: h = 77 ± 269 MW/m²K, unresolved;
  NEMD/EMD 7.5 against the old 577 MW/m²K NEMD value means nothing yet. The
  cluster job (`sige_emd`) runs 16 ns.
- **Comparison.** NEMD and EMD measure different conductances (Merabia &
  Termentzidis): the test is NEMD/EMD inside 1–10 (≈3 expected for Si/Ge),
  not agreement.

## 12. Papers supplied by the user (23 Oct 2026)

Seven full texts that the earlier surveys could not reach. What each changed:

### 12.1 Truncated Gaussian at light load (P0-7) — built

Milanez, Yovanovich & Mantelli, "Thermal Contact Conductance at Low Contact
Pressures", JTHT 18(1), 2004 (AIAA 2003). Built as `contact/truncated.py`,
opt-in through `build_joint(z_trunc=...)`. Equations as printed (pages read as
images; the text layer is garbled):

- h_c = 1.25 k_s (m/σ)(P/H_c)^0.95 (1 + 1/f)^0.9289 √(1 − 1/(1+f)),
  f = (P/H_c) √(2π) z_t exp(z_t²/2)   (Eqs. 10–11)
- P/H_c = [(P/H_c)_G^−p + (P/H_c)_TG^−p]^(−1/p), p = 3.9 + 52 exp(10 c₂);
  (P/H_c)_TG = {P/(c₁(2.178 σ/m)^c₂) · erfc(z_t/√2)^(0.4289 c₂)}^(1/(1+0.5c₂))
  (Eqs. 14–15). The text says Eq. 15 "goes to zero" as z_t → ∞; with c₂ < 0 it
  diverges and its −p power goes to zero, which is what makes Eq. 14 → Eq. 12.

Checks: Table 1's twelve H_c values within 2.2 % (using the combined σ, m
printed on their Figs 3–8 — S3's table values are σ 3.9/m 0.100, its figure
3.07/0.070; the figure values reproduce the table H_c); Fig. 2 sweep 8.4 →
22.6 W/m²K against "approximately 8 to 20"; their S1 data, tabulated in
Bahrami's thesis (A.63), RMS 20.8 → 15.5 % against their 25.3 → 16.1 %.

Findings worth keeping:
1. The Eq. 10 correlation is within 4 % of the exact model only for
   P/H_c ≥ 1e-5; at 1e-6 it is 7 % LOW (exact erfc here; they likely compared
   against Yovanovich's erfc approximations). Their z_t were fitted with Eq. 10,
   so Eq. 10 stays the default.
2. "f > 40 → < 1 %": it is 1.1 % at f = 40.
3. **z_t is not a surface property on its own** — it was fitted together with
   their c₁/c₂ (SS 304: 10.67 GPa/−0.37). With Bahrami's 6.27/−0.23 for the
   same S1 data, plain CMY is already 14.7 % RMS and TG over-corrects to 22.4 %.
   The reference lookup now says so (INFO flag).
4. On Hegazy's 26 light-load points (Y/σ > 3.4, not bead-blasted as far as the
   thesis says, σ/m mostly outside their range) the reference z_t cuts the bias
   1.23 → 1.14 and removes it at Y/σ 3.2–3.4 (1.05 → 1.00); overall RMS
   unchanged. Partial, as expected without the right z_t.
5. Carrying the TG separation (Eq. 9) into the gap model is ours; the paper is
   vacuum-only. It raises h_g; no gas data test it yet (P0-3).

### 12.2 Hardness (P0-6) — Bahrami, Yovanovich & Culham, AIAA 2004-0989

- Table 3 confirms the c₁/c₂ in `materials.yaml` (SS 304 6.271/−0.229, Ni 200
  6.304/−0.264). Bahrami's 2004 thesis rounds both to 6.3/−0.26.
- Al 6061-T6 (Nho): c₁ 1.123 GPa, c₂ −0.0079 (Table 10), Brinell 915 MPa
  (Table 9). c₂ ≈ 0: almost no indentation-size effect, unlike SS and Ni.
- Hot hardness (Nho, Tables 10–13): c₁(T)/c₁(T_rm) = exp[C_T(T − T_rm)],
  C_T = −1.372, −1.675, −1.190 × 10⁻³ /°C (Ni 200, SS 304, Al 6061), valid to
  ~186–190 °C; c₂ independent of T. **Not applied:** on Hegazy's joints at
  110–145 °C, room-temperature c₁ gives pred/meas 1.03 and the softened c₁
  1.19. Either the asperity contact hardness does not follow bulk hot hardness,
  or the thesis's per-row k_s and c₁ already absorb it; we report it as an INFO
  (`HARDNESS_TEMPERATURE`, ≈ +19 % at 137 °C for SS 304) rather than correct.
- c₁, c₂ from bulk Brinell hardness (Sridhar, Eqs. 53–55): c₁/3.178 = 4.0 −
  5.77Z + 4.0Z² − 0.61Z³, c₂ = −0.57 + Z/1.22 − Z²/2.42 + Z³/16.58, Z =
  H_B/3.178 GPa, valid 1.30 ≤ H_B ≤ 7.60 GPa (c₁ RMS 5.3 %, c₂ 20.8 %). Not
  built: the soft packaging metals (Cu, pure Al) are below its range.

### 12.3 Extended benchmark — Bahrami 2004 thesis, Appendix A.2

The thesis (supplied in full) tabulates 36 conforming vacuum pairs; we used 9.
Added `tests/benchmarks/joint_conductance_ext.csv` (174 points, 158 usable
after excluding rows printed too coarsely — R to 2 decimals reaches ±50 % at
0.01 K/W): Antonetti Ni 200, Milanez and McWaid SS 304, Nho Ni 200, Al 6061-T6
and Al/Ni. Parsed from the text and checked against each row's printed %
column. Our CMY reproduces Bahrami's own model column within 3 % for every
same-material set (transcription and area confirmed). Against measurement:
0.950, RMS 13.3 %, all within 2×; Al-containing 0.951, 11.1 %. The light-load
trend repeats on these independent data: meas/pred 1.03 below Y/σ 3.2, 1.15
above. Nho's ground surfaces are anisotropic (outside CMY's assumption).

### 12.4 Bolted joints — Yeh et al., ETFS 25, 349 (2001)

Bolted Al 6061-T6 blocks (63.5 mm square, 4 or 8 bolts, 1–10 N·m), in air,
contact pressure from Fuji film, σ 0.25–0.4 and 1.27 µm, no slopes or
hardness. Results as correlations only: h_c = 1.35 + 0.21 P_c^2.8 (4 bolts),
9.04 + 0.1 P_c^3.79 (8 bolts), kW/m²K with P_c in MPa (2–5 MPa), and 8 bolts
beat 4 at the same mean pressure. CMY at their mean pressure (σ_eff 0.50 µm, m
0.05–0.095, H 1.12 GPa) gives 50–190 kW/m²K against their 3–28: **5–35×
over**. The P^2.8–3.8 dependence and the bolt-count effect say the real
contact is confined near the bolts — flatness and waviness, not asperities,
control it. For screwed heat sinks and lids, the apparent-area pressure into
CMY is the wrong input; a flatness (macro-contact) model or a measured h is
needed. Their Al/RTV/Al data (0.2 mm RTV, k 0.31: 1.16 kW/m²K) imply 2.2 ×
10⁻⁴ m²K/W of boundary resistance for both faces.

### 12.5 Al/Si interface conductance — Hopkins et al., PRB 82, 085307 (2010)

Table I: eight Al(80 nm)/Si(100) interfaces by TDTR at room temperature;
roughness 1.4–10.6 nm by AFM; native oxide stripped (BOE) or regrown.
158–193 MW/m²K clean, 115–144 with oxide; h falls with roughness in both
classes; the oxide adds ~1.74 × 10⁻⁹ m²K/W by their Eq. 4 fit (≈ 2.2 nm of
SiO₂; the plain pairwise difference here is 1.91 × 10⁻⁹). Their sine-
dispersion DMM is ~230; our Debye DMM is 321, i.e. 1.66× the best real
interface and 2.2× the as-received one — the DMM placeholder is an upper
estimate for a real die metallisation. Benchmark in
`tests/benchmarks/kapitza_measured.csv`.

### 12.6 Grease TIMs — DeVoto et al., NREL/CP-5400-68014 (ITherm 2017)

ASTM D5470 at 139 kPa, Ni-plated polished blocks, BLT 29–266 µm set by
measured glass spheres (95th-percentile diameter). Five commercial greases fit
R = BLT/k + R_c with R² 0.991–0.998: k 0.7–3.8 W/mK, R_c (both faces)
4.2–28.3 mm²K/W. The stack's TIM form is exactly this regression. Good greases
reach 12–18 mm²K/W at 29–50 µm, below Blazej's 2003 grease floor (20); the
class range now starts at 10. Pump-out after −40/125 °C cycling is shown as
acoustic images only — no resistance numbers to build a degradation model on.

### 12.7 Accommodation — Fan & Manson, arXiv:0804.2269

Full text read: classical theory with trapping–desorption fits Ar, Kr, Xe on
clean W; "much too large for He and Ne" (Sec. III). §8.2 corrected; our flag's
direction (classical He = upper estimate) stands.

### 12.8 Out-of-flatness as built (P0-9)

From the same thesis, Ch. 3–4: a crowned flat is an equivalent sphere ρ =
b_L²/2δ (δ = combined max out-of-flatness); the macro-contact radius follows
a_L = 1.80 a_H √(α + 0.31τ^0.056)/τ^0.028 (Eq. 3.30) with a_H = (3Fρ/4E′)^⅓,
α = σρ/a_H², τ = ρ/a_H, and the whole face touches above F_c (Eq. 4.23). R_L =
(1 − a_L/b_L)^1.5/(2k_s a_L) adds in series; the micro term is independent of
curvature (Eq. 4.30), so our CMY network stays as the micro part. Reproduces
the thesis's α, τ, B, R_L for all 205 crowned points (A.3–A.38); our CMY + R_L
gives 1.03 / 15.3 % RMS on R_exp. The size of the effect is the lesson: on
those joints plain CMY predicts R at 0.14× measured (h ~7× too high), down to
0.008× — the same direction and order as Yeh's bolted joints (§12.4). A
"flat" joint in the thesis's sense is B ≥ 0.8, roughly δ/σ ≤ 3–30.

Choices: the macro term is applied only when flatness AND joint size are
given; otherwise an INFO flag (CAUTION when bolted) says flat contact was
assumed. In gas, the open macro gap's gas conduction is not modelled, so h_g
is over-estimated there (stated in the flag). For filled joints the crown is
absorbed by the fill; a bond line thinner than δ is warned.

### 12.9 Found while building the agent (P3-1)

Running the scripted heat-sink case end to end exposed two physics defects
that the unit tests had not: (1) the accommodation band re-combined the
network without the macro term, so in air with a crowned face the band read
67 kW/m²K against a 12.6 headline; (2) the gas path was computed for the
asperity gap over the whole face, so a 25 µm crown left 75 % of the heat in a
gas film that is really tens of µm thick. Fixed: the band passes R_macro, and
`crowned_gap_conductance` averages k_g/(y + M) over the crown profile (closed
form; our first-order extension). Same case after the fix: 6.4 kW/m²K, gas
51 %, band 6.35–6.38. Lesson: an end-to-end case through the user-facing path
is a test class of its own — it combines options (gas + flatness + bolted)
that unit tests exercise one at a time.

Also: a bonded layer with no material key gets no face estimate; the planner
first read that as "no interface, MD not needed" while the stack flag said the
faces could carry 99 % of R. The planner now uses the flag's pessimistic share.

### 12.10 Jobs must describe themselves (P3-1, MD ingestion)

Re-measuring the 22 Oct Si/Al plumbing run needed its NEMDSpec, which lived in
a throwaway script. The deck generator had changed since (new comments, a
mobile-atom thermo compute), so the spec could not be recovered by regenerating
decks and comparing; it was rebuilt from the deck's own numbers (geometry from
the region lines, stage lengths from the `run` lines, frames from `ave/chunk`)
and reproduced the recorded 444.6 ± 173.3 MW/m²K exactly. Rule now: every job
written by `prepare_cluster` or `plan_campaign` carries `spec.json`
(`md.campaign.write_spec` / `read_spec`), and `agent.ingest` refuses a folder
without one rather than guessing.

### 12.11 Copper Vickers coefficients — searched, none found (P0-6)

Copper is the most common packaging metal and every Cu joint falls back to
bulk hardness (HARDNESS_FALLBACK). Searched 23 Oct: Song & Yovanovich 1988
(mhtl88-8, Table 2: Zr-4, Zr-2.5Nb, Ni 200, SS 304 only), Yovanovich 2005
review (Table VI: the same four metals), Bahrami et al. 2004 (Tables 3, 10:
those plus Al 6061-T6), Sridhar & Yovanovich 1996 (Wear; fits c₁, c₂ to Brinell
1.30–7.60 GPa, above soft Cu). The one open copper indentation-size-effect
study (Crystals 14, 913, 2024) is 97 % Cu, unannealed, ~100 HV, with Meyer
n ≈ 2.0–2.1 (almost no size effect; HV not even monotonic over 10–100 gf) —
not the annealed packaging copper in materials.yaml (0.36 GPa), so not used.
Two candidates could not be reached: Phil. Mag. A 82(10) (2002), grain-size
effect on the indentation hardness of high-purity Cu and Al; and an "analysis
of indentation size effect in copper and its alloys" study (academia.edu,
venue unverified). Instead of a number, the path for measured data: `Hv_*`,
`c1_*`, `c2_*` overrides in `build_joint` and the agent.

### 12.12 Unloading as built (P0-10)

Mikic's unloading model with the truncated geometry, Milanez et al. Eqs.
16–19, read from page images. Transcription checked analytically before
coding: with u = λ_max + X², I(0) = erfc(λ_max/√2)/2, so the model starts at
the first-loading point; Eq. 19 + Eq. 2 reproduce Eq. 8 and Eq. 1 reproduces
Eq. 6. Two reading errors on the way, both caught by physics: the first factor
of Eq. 18 is exp(−u²), not exp(−u²/2) (with /2 the spot density went negative
immediately); and the printed bracket {λ_max − …} must be {λ_max + X² − …} —
deriving Eq. 18 as the spots lost between λ_max and λ_max + Z² gives that
form, which integrates to n*(λ_max + Z²) and reaches zero when all contacts
open; the printed one keeps ~60 %. The truncated version has an edge where
A_r/A_a = I(Z) − erfc(z_t/√2)/2 reaches zero; the root search is bracketed
inside it. Hysteresis on S1: 1.4× at 1.5 MPa to 2.6–3.1× at 30 kPa. No
tabulated unloading data were available, so magnitudes are untested.

### Still missing

Marmier et al. 1997 (N₂ on Cu, P5-4), Song's 1988 thesis (tabulated gas-gap
data, P0-3), Prasher 2005 (BLT rheology, P0-1), Vandeperre et al. 2007 (Si/Ge
hardness), an elastic-regime dataset (P0-4), and the Ioffe pages (Si/Ge
properties).

## 13. Retrieval (`lookup`) as built (24 Oct 2026)

Pure-Python BM25 (`openkapitza/rag/`), no new dependencies. Chunks are
document sections (Markdown headings 1–4, manual-page sections), one per
LAMMPS error/warning message, one per example script, one per paper note.
Each carries path, line range, section path, version and, for manual pages,
the docs.lammps.org URL. Field weights: title ×3, keywords ×3 (`.. index::`
entries, commands and styles in example scripts, paper topics), body ×1;
k1 1.2, b 0.75. Tokens keep compounds and their parts (`ave/chunk`, `si(d)`,
`NEMD_UNEQUILIBRATED`), `Eq. 18` → `eq18`, crude plural and -ing/-ed folding.
A pasted query found verbatim in a chunk gets +0.6 × the top score.

Corpus: our docs + `papers.yaml` + `lammps-rag.md` = 335 chunks, indexed from
the working tree at each start (0.4 s). Full manual of LAMMPS 30 Sep 2026
(commit 8de817dd): 1,073 pages + 1,005 example files = 10,638 chunks, built in
8 s to a 4.6 MB cache, never committed (GPL text, size).

Question set: 86 questions in `tests/data/rag_questions.yaml`, written before
the search code, phrased as a user would ask. A hit counts if its source (and
section, where given) matches.

| set | n | R@1 | R@3 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|---|
| repo (manual loaded) | 48 | 0.90 | 0.98 | 0.98 | 0.98 | 0.93 |
| repo (no manual) | 48 | 0.92 | 1.00 | 1.00 | 1.00 | 0.95 |
| curated (manual loaded) | 12 | 0.67 | 0.83 | 0.92 | 1.00 | 0.76 |
| curated (no manual) | 12 | 0.92 | 1.00 | 1.00 | 1.00 | 0.96 |
| manual | 26 | 0.54 | 0.73 | 0.81 | 0.85 | 0.65 |

What changed the manual numbers (first build: R@5 0.73, MRR 0.48):
- **Error entries over-ranked.** Each is one line, so BM25 length
  normalisation rewards it ("Stillinger-Weber pair style" returned five error
  messages). Fix: ×0.6 unless the query matches the message verbatim.
- **Example scripts have almost no prose.** Fix: each `in.*` gets its
  directory README's opening words, plus "example"/"input script", as
  keywords; ×1.4 when the query asks for an example.
- **Howto pages** get "howto / how to / overview" keywords.
- Exact command named ("fix langevin") → that page ×1.3.
- **Rejected, measured:** priors favouring our docs or the curated subset over
  the manual (×1.1–1.2). Manual R@5 fell 0.73 → 0.62–0.65 and repo gained
  nothing; the curated subset repeats manual content, so a prior just puts the
  duplicate first.

Remaining misses at 5 (the case for or against semantic search):
- repo — "how do I build LAMMPS with the packages this project needs": the
  manual's Build pages outrank the runbook. Fair answers, wrong file.
- manual — "hold atoms fixed by setting their force to zero" (`fix setforce`)
  and "thermo output columns pxx pyy pzz custom style" (`thermo_style`): no
  shared words. **Semantic search would likely fix these.**
- manual — "Stillinger-Weber pair style": rank 7, still behind error entries.
- manual — melt/quench and two-temperature example scripts: `examples/melt`
  and `examples/ttm` have no README and the scripts never say "melt" or
  "two-temperature". Our own melt-quench notes and the curated TTM section
  rank first instead: useful answers. Semantic search would not help either:
  the words are not there.

Thresholds in `tests/test_rag.py` sit just under these numbers (repo
0.95/0.88, curated 0.83/0.70, manual 0.75/0.58 for R@5/MRR). The weights were
tuned on this same question set, so the numbers are optimistic. A held-out
set is the honest next check before any further tuning.

## 14. The job loop and the LLM front end (24 Oct 2026)

### The rule: retry what the cluster broke, never what the input or physics broke

`openkapitza/agent/jobs.py`. A stopped job is classified from its scheduler
state, `log.lammps`, stderr and outputs:

- **infrastructure** (TIMEOUT, NODE_FAIL, PREEMPTED, out of memory, killed by
  a signal): resubmitted automatically, at most 3 attempts; a timeout gets
  1.5× the walltime (cap 72 h).
- **input** (a LAMMPS `ERROR:` line): reported with the best two `lookup`
  passages. On the knowledge base's own error the top hit is §1's entry.
- **physics** (lost atoms, NaN in a thermo row): fixes proposed, never applied.
  A smaller timestep or another structure changes what is measured.
- **output** (exit 0 without `OPENKAPITZA_DONE`, or a header-only profile):
  the silent failure of §2.

The decks write no restart files, so a retried job starts over. Restart from a
checkpoint is the obvious next step for multi-day runs.

### Checked end to end on a real run

The Si/Al MEAM plumbing deck was run through the Session with the real LAMMPS
build: `jobs DIR`, `submit sial_pp local`, `watch 20`. It ran 1,840 s serial
(6,680 atoms), was classified "finished; output present", and was ingested
automatically: h_K = 444.6 ± 173 MW/m²K. That is identical to the committed
fixture from 23 Oct, because the deck and seeds are the same. The joint
re-ran from 858 to 905 kW/m²K with the MD caveats attached: 39 % error,
single cell, mean T 260 K against 300 K. The loop is verified; the number is
still a plumbing number, not a converged one.

### Measured on the user's Apple M3 Pro (28 Oct)

`scripts/benchmark_local.py`: 5 performance + 6 efficiency cores, 18 GB,
LAMMPS stable_30Sep2026 built with Homebrew and Open MPI. The rates in
atom-steps per second are total, with per core in brackets:

| potential | np = 4 | np = 5 | np = 8 |
|---|---|---|---|
| Tersoff (Si/Ge, 35,840 atoms) | 4.2e6 (1.05e6) | **5.2e6** (1.04e6) | 3.6e6 (4.5e5) |
| MEAM (Si/Al, 28,836 atoms) | 4.5e5 (1.12e5) | 5.7e5 (1.13e5) | **6.2e5** (7.7e4) |

- **Scaling from 4 to 5 ranks is perfect.** Adding efficiency cores (np = 8)
  makes Tersoff 31 % slower, because every rank waits for the slowest. MEAM,
  with more work per atom, gains 9 %.
- **One M3 performance core is 2.3× the cost model's Tersoff figure** and
  1.5× a cloud container core, for both potentials.
- **Sizes of all 22 prepared jobs here:**
  - Every Tersoff job, including the whole Si/Ge campaign: 0.3–5.3 h each,
    ~33 h in total.
  - Si/Al phonon-only: ~40 h. Si/Al two-temperature: ~40 h, more with the
    TTM fix.
  - Si/Cu: ~51 h.
  - Everything: ~164 h, about a week of continuous running.
- **The job loop launched every local job at once.** With 16 campaign rungs
  that is 80 ranks on 11 cores. Fixed: local jobs queue and run one at a
  time (`LOCAL_SLOTS`).
- Sustained runs may be slower than the 30–130 s benchmark if the laptop
  throttles; the first long job's log will show it.

### Four defects found building it

- **`tests/test_rag.py` broke the documented test command.** It was written
  for pytest; `python3 -m unittest discover` (the README's command, and the
  only runner in a bare install) failed on `import pytest`. Rewritten as
  unittest. Every test file is unittest-style.
- **The walltime increase keyed on wording.** It tested for "timeout" in a
  summary that said "walltime limit", so timeouts were resubmitted with the
  same walltime. Diagnoses now carry a `cause` code. Caught by the fake-SLURM
  test.
- **`LocalRunner` overwrote the prepared `run.sh`.** Its wrapper used the same
  name as the script `prepare_cluster` writes for manual runs. Renamed to
  `job_wrapper.sh`; regression test added.
- **Finished local jobs were never reaped through their `Popen`.** `poll()`
  read the `job.done` sentinel and `_pid_alive` reaped with `os.waitpid`, so
  each job's `Popen` kept believing its process was running. That leaks one
  object per job over a campaign and shows as `ResourceWarning: subprocess N
  is still running` at exit. `poll()` now lets the `Popen` reap its own child.

### MCP server notes

- The installed `mcp` is 2.x: `FastMCP` is now
  `mcp.server.mcpserver.MCPServer`, and `mcp.Client(server)` connects
  in-process for tests. A `ToolError` message reaches the model as the tool
  result, so validation errors read as the agent's own ("must be greater than
  0 um").
- What is enforced is in the server: unit parsing, ranges, choices, physics,
  flags. The instructions (pass on every `must_report` item, say which values
  were defaulted, never invent inputs, confirm before spending compute) are
  guidance to the model, not enforcement. The guide says so.

## 15. ML for interface resistance, and the measured-data check (28 Oct 2026)

### Survey: is an ML quick-estimate layer worth having?

Two families (notes in `docs/papers.yaml`):

- **Descriptor regressions on tables** (Zhan 2017; Wu 2019; Foss & Aksamija
  2023). Good in-distribution. Held out by material, error grows several-fold
  (Foss: RMSE < 5 → 20–30 MW/m²K, failing at descriptor extremes). That is
  exactly the case where OpenKapitza would want a quick estimate.
- **Machine-learned potentials inside MD** (Rajabpour 2024 Si/diamond: Tersoff
  ~3× high, MTP within 10 % of experiment; Khot 2025 Al/Si: DeePMD 380 ± 33
  against ~350–379 measured, a 2NN MEAM 20–30 % high). The evidence for
  accuracy is here.

Two cautions decided the design:

- **Measured and simulated values are different quantities.** A measurement
  includes oxide, roughness, interdiffusion and adhesion layers; ideal-interface
  MD does not. Al/Si: 115–193 MW/m²K on as-prepared surfaces (Hopkins 2010),
  ~350–380 for clean ones. Ga₂O₃/SiC: 550–700 (NEP, ideal) against 140–162
  measured (Liu 2026), so an accurate potential is still 4× off a real
  interface. A surrogate trained on measurements and an MD answer for an ideal
  interface must not be mixed silently.
- **The Kapitza term is often small in the joints this package targets** (14–19 %
  in the Si/Al run of §14). The quick estimate matters mostly for the
  MD/no-MD decision and for bonded faces.

Decision: no separate "ML agent". Three steps in order:
1. A measured-data check in the core (built, below).
2. A Tier-2 potential route for Si/Al (P4-1).
3. A regression surrogate only if it beats the DMM in a leave-one-pair-out
   test on the measured table (pending the data).

### The check as built

`md/measured.py`, called from `run_continuum` for every bare joint:

- **Matching.** Database keys map to measured names (`Al6061` → Al with a note,
  `Ni200` → Ni). Raw table names are normalised (`Si(100)` → Si, `sapphire` →
  Al2O3). Rows with a deliberate interlayer (Ti, Cr...) are left out; native
  oxides are kept and counted.
- **Temperature.** Only points within ±50 K are used; if none, all
  temperatures are used and the summary says so.
- **Outcomes.**
  - Within 1.25× of the measured extremes: INFO.
  - Above: CAUTION. An ideal interface usually conducts better, so it
    over-states a real joint.
  - Below: WARNING. An ideal interface conducting worse than real ones points
    at the model.
  - A user's own h_K is only noted.
- **Remedy, never substitution:** `set h_K_MW=<median>`.
- **Potential bias:** a caution when the MD potential has a published bias for
  the pair (Al/Si MEAM → Khot 2025). Reported, never corrected.
- **MCP:** `must_report` now carries cautions as well as warnings, so the
  model passes the check on.

On the Si/Al joint: the DMM (321 MW/m²K) is 1.7× the highest of the eight
Hopkins points. The MEAM plumbing run (445) is 2.3×, plus the MEAM bias
caution. With only Hopkins' as-prepared surfaces in the table, "highest
measured" is 193; the cleaner ~350–380 measurements arrive with the NIMS
import. The summary names its source count, so it does not overclaim.

### The NIMS dataset, imported

Wu et al., Sci. Data 7, 36 (2020); Zenodo 10.5281/zenodo.3564173; CC BY 4.0.
The user supplied the files (Zenodo is not reachable from this workspace).
`ITR_dataset.xlsx` imports as 1,322 rows over 119 pairs into
`openkapitza/data/itr_measured.csv`; the attribution and the changes made are
in its header. Four facts from the real file, none visible in the paper's
Table 1:

- **The `interlayer` column is a 0/1 flag.** The layer materials are inside
  the `Interface` string (`Au/Ti/a-SiO2/Si`): film first, substrate last,
  interlayers between.
- **SiO₂ often marks a native oxide.** Hopkins 2010's as-received samples are
  "Al/SiO2/Si". An oxide of a neighbour is kept and counted as oxide. Any other
  layer (Ti, Ge, GaN/AlN, polymers: 481 rows) is recorded but left out of the
  pair's range.
- **Some samples were deliberately damaged** (proton irradiation down to 26
  MW/m²K for Al/Si; 20 rows). They are marked `modified` and left out. The
  "non-irradiated" controls stay.
- **Hopkins 2010 is in both tables.** The repeat (same pair, h within 0.5 %,
  T within 5 K, and the same article number) is dropped, so it is not counted
  twice. One row's substrate column contradicts its Interface string (Al/Si
  with substrate "Al"); the Interface string is used.

Si/Al at 300 ± 50 K is now 35–380 MW/m²K: 40 values from 11 papers; clean
35–380 (n = 20), with an oxide 50–191 (n = 20); 65 with other layers and 16
damaged left out. The DMM (321) and the MEAM run (445, 1.17× the top) are
within the 1.25× band. The MEAM bias caution still applies. Part of the spread
is the measurement itself: Ma et al.'s values rise 172 → 218 MW/m²K with the
TDTR pump spot size alone.

### The surrogate test: not worth adding (28 Oct)

`scripts/evaluate_itr_surrogate.py` fits a Gaussian process (Matérn 5/2 +
white noise, standardised descriptors) and boosted trees to the authors'
training table (692 rows, 66 pairs, 35 descriptors), in log10 h:

| model | random 5-fold | leave-pair-out |
|---|---|---|
| Gaussian process | rms 0.18, within 2× 92 % | rms 0.28, within 2× 74 % |
| boosted trees | rms 0.17, within 2× 92 % | rms 0.25, within 2× 80 % |
| training median | — | rms 0.49, within 2× 39 % |

Holding out the pair raises the error by half, as Foss & Aksamija found. That
is the regime OpenKapitza would use it in. Against our Debye DMM, on the rows
our database can compute (Al/Si, Ge/Si; same-material bonded wafers
excluded):

| rows | DMM | GP leave-pair-out |
|---|---|---|
| all (178) | rms 0.39, within 2× 37 % | rms 0.22, within 2× 85 % |
| no interlayer (56) | rms 0.33, within 2× 64 % | rms 0.33, within 2× 59 % |

The GP wins overall only by learning the interlayer flag ("oxide present →
lower"). On clean interfaces, the quantity DMM and MD describe, it is no
better. The measured check already reports the oxide effect with real data for
the pair, so the surrogate adds nothing for the pairs this package can run.
DMM sits a median 1.6× above clean measurements (2.1× with oxides), consistent
with its role as an upper estimate. **Decision: no surrogate.** Revisit if the
material database grows to materials without Debye data (DMM cannot run, a
descriptor model could), or if oxide/bonded interfaces are modelled
explicitly. The training table is not committed; the script reads it from the
Zenodo files.

## 16. The piston relaxation must settle before the wall is set (29 Oct 2026)

**Symptom.** In the Si/Ge campaign on the M3 Pro, the 64 nm rung (r07,
126,336 atoms) died on the first equilibration step with `ERROR: Lost atoms:
original 126336 current 126012`. The 32 nm rung (r06) finished, but at
528 MW/m²K, 9 % above the 8–16 nm rungs (478–503).

**Cause.** The decks let the top wall float as a piston for a fixed 50 ps,
then set it to its mean position over the second half. The column breathes
with a period that grows with its length, so a long column was still
swinging when the window ended:
- In r07 the wall went 1330 → 1343 → 1340 → 1356 Å, and Pzz swung between
  +1.5 and −0.2 GPa.
- The deck moved **only the wall** to the mean position, −6.8 Å, into the
  atoms below. Overlapping atoms, exploding forces, 324 atoms out of the box.

The wall correction against column length, from the logs:

| column | 16 nm (r05) | 32 nm (r00–r04) | 64 nm (r06) | 128 nm (r07) |
|---|---|---|---|---|
| wall correction | +0.01 Å | −0.13 to −0.15 Å | +0.77 Å | −6.8 Å |
| Pzz at the end | +0.14 GPa | +0.03 to +0.07 GPa | −0.13 GPa | — |

r06 therefore entered the gradient under about −0.13 GPa of tension. Part of
its 9 % excess is this artefact, not the length dependence. The laptop's
sleep in transit was unrelated: the run had already restarted cleanly
before the failure.

**Fix** (decks from 29 Oct):
1. **Relaxation scales with column length**, by whole multiples of
   `relax_steps` per 32 nm of column (`relax_ref_length`): 64 nm → 2×,
   128 nm → 4×. It never shortens. Whole multiples keep a strain-mode load
   stage that divides `relax_steps` valid.
2. **The wall is set by an affine ramp of the whole column**: `displace_atoms
   gmobile ramp z 0 dz z <bottom wall top> <top wall bottom>`, then the wall
   by dz. That is safe for any correction and equivalent to the old move for
   a small one. Checked with LAMMPS stable_30Sep2026: it runs to
   OPENKAPITZA_DONE.
3. **Guard.** The deck prints `OPENKAPITZA_WALLFIX dz … pzz_mean_bar …` (mean
   Pzz over the averaging window, re-averaged over the load stage in strain
   mode). `measure_kapitza` raises `NEMD_RELAX_UNSETTLED` (WARNING) if
   |dz| > 0.5 Å or |mean Pzz − applied load| > 0.2 GPa. For older logs, dz
   comes from the echoed `displace_atoms` line: on the campaign it flags r06
   only. The first Pzz threshold, 0.05 GPa, was not calibrated and flagged
   every settled cell. The settled 16 nm cells read +0.065 to +0.084 GPa
   (whole-box Pzz, walls and headroom included; ~0.05 % strain). 0.2 GPa is
   ~2.5× that, and the production gate stays at 1 GPa on the slab stress.
4. **A re-run sets aside every output** of its predecessor (profile, energy
   log, relaxed structure), not only the log, so it is never measured from
   the old run's files.

On the 16 nm and shorter decks the relaxation length is unchanged; only the
ramp and the report are added.

## 17. First campaign results: Si/Ge, Si/SiO₂, EMD (M3 Pro, 28–30 Oct 2026)

18 of 22 prepared jobs ran locally (5 ranks, Apple M3 Pro). Not run: r07
(failed, §16) and the three MEAM jobs. The r06/r07 re-runs on the fixed
decks are pending. Measured with `agent.ingest` on the staged outputs.

**Si/Ge, Tersoff (SiCGe), 300 K** (MW/m²K; base cell r00 = 483 ± 20):

| axis | values | verdict (5 % tolerance) |
|---|---|---|
| cross-section 2.2 / 3.3 / 4.3 / 5.4 / 6.5 nm | 493, 493, 483, 478, 503 | unresolved: 5.0 ± 4.1 % |
| length 8 / 16 / 32 / 64 nm | 499, 483, 518 ± 34 (re-run), 729 ± 84 all frames / ≈600–640 after the transient (re-run, NEMD_UNEQUILIBRATED) | rising beyond 16 nm; 64 nm not at steady state (see below) |
| duration 250 / 500 / 1000 ps | 482, 483, 489 | unresolved: 1.1 ± 4.7 % |
| ΔT 20 / 40 / 60 K | 485 ± 35 (re-run 31 Oct: 400 ps steady, 1 ns production; was 402, NEMD_UNEQUILIBRATED), 483, 465 | linear within noise (±4 %); the earlier FLUX_NONLINEAR came from the unsteady 20 K run |
| reservoir 1 / 2 / 4 nm | 505, 483, 514 | unresolved: 6.3 ± 7.6 % |
| spot pressure 2 GPa, stress / strain | 485, 523 | — |

- **"Unresolved" is honest, not a failure.** Every change is inside its
  noise, but ±4–8 % errors cannot certify 5 %. The error bars are probably
  understated 2–3× as well (NEMD_ERROR_UNDERSTATED on most rungs).
- **Like for like it is close to the literature.** h_K ≈ 485 at 16 nm
  against Feng et al. (PRB 99, 045301, 2019): 450 at ~152 nm with the same
  Tersoff potential on lattice-matched Ge. That is +8 % with a
  relaxed-mismatch cell. The 266–368 range comes from other potentials and
  methods; comparing against it (as said on 29 Oct) mixes potentials.
- **The 20 K run did not reach steady state** (the jump trends +71 ± 13 %
  across production). At half the temperature difference the signal is half;
  it needs a longer steady stage to count.
- **Spot pressure.** Relaxation Pzz over the slab: 1.89 (stress) and 1.87
  (strain) GPa under 2 GPa. The relax guard first judged the whole-box value
  (1.76) and flagged both. The headroom above the piston dilutes it by
  5–7 %; fixed, it is now judged over the slab.

**Length re-runs (31 Oct, fixed decks of §16).** Both finished with no lost
atoms; the wall corrections were −0.50 Å (r06) and −0.82 Å (r07), just over
the 0.5 Å guard but ≈0.1 % strain of their 64 and 128 nm columns, with slab
Pzz 0.05 and 0.03 GPa.
- **r06, 32 nm per side:** 518 ± 34 MW/m²K, jump flat across frames
  (567 from the last half).
- **r07, 64 nm per side:** 729 ± 84 over all frames, but the jump rises from
  7.7 K to 16.3 K over the first five of eight frames and then holds (16.5,
  16.3, 16.3 K): the 100 ps steady stage is too short for a 128 nm column.
  The last three frames give ≈600 (frame h 615, 630, 552), the last half
  639. Not quotable until re-run with a longer steady stage (≥ 400 ps).
- **Reading.** h is flat from 8 to 16 nm and rises beyond (≈+7 % at 32 nm,
  ≈+25–30 % at 64 nm), as expected when longer cells carry more
  long-wavelength phonons. At 128 nm of column we are 35–40 % above Feng et
  al.'s 450 at 152 nm, so the earlier "+8 % against Feng" compared a short
  cell with a long reference. The cells also differ: ours strains Ge by
  −4.0 % onto the Si lattice, Feng's uses lattice-matched Ge. Not a
  like-for-like check until both are aligned.
- **Steady stage.** The campaign's 100 ps is enough at 16 nm and not at 64
  nm. r10 (ΔT 20 K) is re-run with 400 ps steady and 1 ns production.

**EMD cross-check (sige_emd).** It completed (16 M steps, 5.4 h); the job
loop first called it a failure because the diagnosis expected the NEMD end
marker (fixed: per-kind marker and output). The two-exponential fit, slow
time taken as the interface, gives h = 32 ± 9 MW/m²K, so NEMD/EMD = 15.6,
outside the expected 1–10 (~3 for Si/Ge, Merabia & Termentzidis).

*Re-analysis (30 Oct).* The number is not determined by this run:
- **Two decays, neither clearly the interface.** τ_fast = 1.3 ps (23 % of
  the variance, h = 1.86 GW/m²K) and τ_slow = 77 ps (73 %, h = 32 MW/m²K).
  The NEMD value, 485 MW/m²K, implies τ = C_r/(hA) = 5.1 ps, between the two.
  A single exponential gives h from 575 (fit over the first 10 % of the
  decay) to 20 MW/m²K (whole tail), depending only on the window.
- **The fluctuations have the canonical size.** var(ΔT) = 28.9 K² against
  k_BT²/C_r = 25.4 K² (ratio 1.14), so the series is an equilibrium one and
  the extra slow variance is not a drift or a heating artefact.
- **Not energy leakage.** E_a + E_b is conserved to 0.16 K (σ), and its
  autocorrelation is 0.14 by 1 ps. The kinetic-temperature ΔT shows the same
  slow shape at about half the amplitude.
- **Reproducible.** The normalised ACF at 50 ps is 0.28, 0.35, 0.41, 0.38 in
  the four 4 ns quarters; beyond ~100 ps it is noise (209 slow times in the
  run gives ±0.07).
- **Leading suspect: slow phonon modes spanning both slabs.** The mobile
  slabs are 2.5 nm each (4,736 atoms). The lumped model assumes each slab is
  internally at one temperature and exchanges energy only through the
  interface. A long-wavelength mode extended across both slabs carries a
  fixed share of its energy on each side, so its amplitude fluctuations move
  ΔT and decay at the mode's anharmonic lifetime (tens to hundreds of ps for
  low-frequency acoustic modes in Si at 300 K), not at C_r/(hA). This is a
  hypothesis, not a measurement.

*What changed.* `check()` now raises EMD_TWO_TIMESCALES (WARNING) when the
two decays are more than 10× apart and each carries more than 15 % of the
variance, reporting the h bracket rather than the slow-component value; the
ingest result carries h_fast and the slow weight. *Diagnostic, if wanted:*
the same run with slabs twice as long (≈10 h on the M3 Pro). An interface
time doubles with the slab heat capacity; a mode lifetime does not. Until
then EMD is a cross-check that did not resolve, and the NEMD numbers stand on
their own convergence evidence.

**Si/a-SiO₂ (Tersoff, 4 nm cells).**
- **Strong bonding:** 1.17 ± 0.25 GW/m²K, inside Chen, Zhang & Li's 2012
  bracket (≈1.2, strong).
- **Weak bonding:** 1.06 ± 0.29 against ≈0.23 for weak. Bonding checked
  in `relaxed.data` (30 Oct): interface O coverage went from 0 % as built to
  21 % after relaxation (22 of 25 dangling O bonded across), while the
  strong cell stayed at 116 % (117 % built). So relaxation partly bonds the
  weak cell, but 21 % is still far from strong, and the two cells conduct
  alike. **The 4 nm cells cannot resolve bonding:** the a-SiO₂ slab's own
  resistance (~3 × 10⁻⁹ m²K/W) is comparable to the interface's, the jump is
  ~6 K ± 15 %, and the fit uses ~8 bins. Fix: the 8 nm glass quenched at
  10¹² K/s (P2-5 commands).
- **Both runs:** NEMD_FLUX_INCONSISTENT (hot/cold fluxes 13–15 % apart);
  the weak run also has NEMD_POOR_FIT. Small cells; not yet quotable.

## 18. Checkpointed production: a killed run resumes (30 Oct 2026)

The 40–50 h MEAM jobs (sial_pp, sicu_pp) are too long to restart from zero
after a reboot, a crash or a walltime limit, so NEMD production now
checkpoints and the job loop resumes from the newest checkpoint.

**Deck.** Production writes `restart.<step>.bin` at every profile-frame
boundary (`NEMDSpec.checkpoint_frames = 1`; 0 turns it off): eight per run
at the default eight frames. Not for TTM decks, whose electron grid the
restart file does not hold.

**Resume** (`md/checkpoint.py`). `prepare_resume` takes the newest restart
file whose step is in `reservoir_energy.dat`, cuts the outputs back to it
(whole profile frames up to the step, energy rows up to and including it),
and writes `resume.in`, which:
- reads the restart file and re-issues what LAMMPS does not store: pair
  coefficients, regions, computes, the fixes alive at production, the
  variables they use, thermo settings. They are found by replaying the
  original deck's commands (fix/unfix, compute/uncompute) up to its
  production `run`, so it works for any deck the builder writes;
- appends to the output files (`append`, not `file`) and to log.lammps
  (`log ... append`; LAMMPS is started with `-log none`);
- offsets the Langevin tallies by their checkpoint values, since a re-created
  fix starts its tally at zero, and writes time as step·dt, because `time`
  restarts at zero after `read_restart` (both measured);
- runs one step before defining the output fixes, so the checkpoint row kept
  from the killed run is not written twice, then `run N upto`;
- gives the reservoirs fresh random seeds.

**Job loop.** An infrastructure failure (timeout, node, killed) resubmits
from the checkpoint when one is usable, else from the start, and says which.
`resubmit <job>` after such a failure also resumes; `resubmit <job> fresh`
starts over. Running jobs keep the newest two restart files; a finished job
keeps none. On SLURM the resume uses `resume.sbatch`, a copy of
`submit.sbatch` pointed at `resume.in`.

**Checked with LAMMPS** (Si/Ge, 5,216 atoms, 8,000 production steps):
killed after the 4,000-step checkpoint, resumed, then measured. The energy
series is continuous with no repeated rows, all eight frames are present,
and `measure_kapitza` reads it like an uninterrupted run. The trajectories
differ after the checkpoint (fresh Langevin seeds), so h differs within noise.
This is tests/test_checkpoint.py's end-to-end case; it runs when
OPENKAPITZA_TEST_LMP and OPENKAPITZA_TEST_POTENTIALS are set.

**Known limits.**
- Only production is protected. Relaxation, equilibration and the steady
  stage are 41 % of a sial_pp run (≈16 h on the M3 Pro); a run killed there
  starts over.
- After a resume, the run-health checks see only the resumed part of the
  production thermo, because LAMMPS buffers its log and the killed part's
  production rows are often missing from it.
- Decks prepared before this change have no checkpoints: regenerate them
  (scripts/prepare_cluster.py) before submitting.

## 19. Non-bonded and gas-layer interfaces: first look (31 Oct 2026)

Cells from `structure/nonbonded.py` (§ module docstring): Si/Ge column of
2.2 nm cross-section and 6 nm per side, one Tersoff per side, UFF
Lennard-Jones across, optionally an Ar monolayer (36 atoms) in the gap.
50 ps steady, 150 ps production, 40 K drive, serial on this container.

| cell | contact load | interface jump | h (MW/m²K) | flux mismatch hot/cold |
|---|---|---|---|---|
| bonded (reference) | 0 | 22–31 K | 429 ± 47 | 21 % |
| van der Waals only | 0 | 29–59 K | 16 ± 35 | 144 % |
| van der Waals only | 1 GPa | 17–32 K | 87 ± 68 | 53 % |
| Ar monolayer | 1 GPa | 19–41 K | 46 ± 21 | 108 % |

**What it shows.** The order is physical and the effects are large:
removing the cross-interface bond costs ~25× at zero load. A 1 GPa contact
pressure, the order of the stress at a real asperity contact, brings it back
up ~5×. An adsorbed Ar layer at the same load halves it again. In these
resistive cells nearly the whole 40 K drive drops at the interface.

**Why the numbers are not yet quotable.** The interface jump is well
resolved, but the heat flux is not. It is read from the Langevin
reservoirs' energy tallies, whose noise does not shrink with the flux. At
5–25× less flux than the bonded cell, the hot and cold tallies disagree by
50–140 %, and per-frame h even goes negative. Running longer helps only as
√t: matching the bonded cell's flux precision would take ~100× the time.

**Fix: impose the flux instead of measuring it.** A constant-flux NEMD
(`fix ehex`, or Müller-Plathe velocity swaps) adds and removes a set power
exactly, so q has no noise and only the large ΔT is measured. That is the
right method for any interface well below the bonded one (S-5 to S-8).
Next: a flux-imposed mode in the NEMD deck, then the sweeps on the M3 Pro:
LJ strength ×¼, ×1, ×4 at 0 / 0.5 / 1 / 2 GPa; Ar, N₂, He at full and
half coverage at 1 GPa.

**Imposed-flux check (31 Oct, same small cells, `fix heat`).**

| cell | Langevin (tally flux) | imposed flux | verdict |
|---|---|---|---|
| van der Waals, 1 GPa | 87 ± 68 | **71 ± 7**, jump 20–37 K | agree; error 10× smaller |
| bonded | 429 ± 47, jump 22–31 K | 152 ± 16, jump 54 → 95 K and still rising (NEMD_UNEQUILIBRATED) | disagree |

At the bonded cell's flux the hot side kept heating: by its heat capacity
(~1,900 atoms) at 0.3 K/ps, only about half the imposed power crossed the
interface at a 75 K jump. Each side stayed flat (no internal gradient):
these 6 nm slabs are near-ballistic. HEX rescales the velocities already
present and so pumps the modes the reservoir holds without re-thermalising
them. Langevin's random force does re-thermalise them, acting as the
scattering a short cell lacks. When the interface is the bottleneck (van der
Waals), modes have time to relax and the two drives agree. When the
interface conducts well, an imposed-flux run in a short cell measures mode
non-equilibrium, not the interface. That is a known reservoir dependence of
NEMD in small cells. Mean temperature: steady within 0.2 K (bonded), and
+3.5 K over 150 ps in the loaded van der Waals cell (settling or HEX drift).
The sweep watches it.

**Rule adopted.** Imposed flux for interfaces well below the bonded one
(S-5 to S-8), Langevin for bonded ones. The sweep carries a Langevin
van der Waals case with 2 ns of production at the full cell size, to check
the agreement there.

## 20. LAMMPS thermal-transport reference (manual of 30 Sep 2026 = our build)

Read from the manual sources of the release we build (`doc/src` at the
stable_30Sep2026 tag; the online manual reports the same version) and, where
the manual is silent, from `src/`. Covers every command that drives, measures
or analyses heat flow, with what it means for this project. Earlier notes
stay where they are: thermostat idiom and `ave/chunk units box` (§3, "Two
differences from the official LAMMPS thermal scripts"); `fix ttm` family (§7).

### The five ways LAMMPS drives or measures a heat flow

`Howto_kappa.rst` names four methods; `examples/KAPPA` ships five scripts (an
LJ fluid, κ = 3.29 / 3.55 / 3.45 / 3.41 / 3.88 by the five, against Evans'
≈3.4). For an interface the same machinery gives h_K = q/ΔT_K instead of
κ = q/(dT/dz).

| method | command | imposed / measured | output | package | in our build | our use |
|---|---|---|---|---|---|---|
| thermostatted reservoirs | `fix langevin ... tally yes` (or nvt, temp/rescale) | ΔT imposed, q measured from the tally | cumulative energy, `f_ID` | core | yes | default NEMD drive |
| HEX | `fix heat N eflux` | q imposed, ΔT measured | scalar = velocity scale factor only | core | yes | `flux_mode="heat"` (KB 19) |
| eHEX | `fix ehex N F` | q imposed, ΔT measured | — | **RIGID** | **no** | the drift-free replacement for HEX |
| reverse NEMD (Müller-Plathe) | `fix thermal/conductivity N edim Nbin` | q imposed by velocity swaps | cumulative swapped KE | core | yes | not usable in a walled cell (below) |
| Green–Kubo | `compute heat/flux` + `fix ave/correlate` | equilibrium J(t) autocorrelation | J vector (6) | core | yes | not used: many-body flux caveat (below) |

### Imposed flux: `fix heat` (HEX) and `fix ehex` (eHEX)

- `eflux` / `F` is energy per time **for the whole group** (metal: eV/ps),
  not per atom. It may be an equal-style variable (time-dependent), or for
  `fix heat` an atom-style variable (per-atom, intensive). With N > 1, each
  call adds N·dt·eflux; the resulting profile is the same.
- It adds non-translational KE only, so it conserves the group's momentum.
  It does not integrate: `fix nve` must also act on those atoms. It must not
  act on atoms another thermostat controls. `region` restricts it to atoms
  that are also inside a region, like `temp/region` for thermostats.
- If heat is removed so fast that the group's KE would go to zero, LAMMPS
  halts. A cold reservoir of a few hundred atoms at a large flux is the risk.
- Nothing is written to restart files. The energy added is not tallied
  either: `fix heat`'s scalar is the scale factor. Our heat-mode deck writes
  the cumulative energy as eflux·step·dt, which is exact by construction.
- **Energy drift, measured in the shipped data** (`examples/HEAT`, LJ, 2,000
  atoms, 700,000 steps; Wirnsberger et al. JCP 143, 124104, 2015): total
  energy −8215.46 → −8252.20 with HEX against −8215.16 → −8215.17 with eHEX.
  The manual says HEX's drift limits runs "to a few nanoseconds" and eHEX
  cuts it by ≥100×. Our M3 Pro sweep uses HEX for 1.4 ns per case (ehex is
  not built), so it watches the mean temperature. The van der Waals check
  moved +3.5 K in 150 ps, which is not yet separated from settling.
- `fix ehex ... hex` reproduces HEX inside the same fix, so a build with
  RIGID can run both from one deck for a direct comparison.

### Reverse NEMD (`fix thermal/conductivity`)

Swaps the hottest atom of layer 1 with the coldest of layer Nbin/2+1 every
N steps (Nbin even). Its geometry is the periodic sandwich, with heat
flowing both ways, so the flux is halved ("LAMMPS is simply tallying kinetic
energy", the manual notes; KAPPA divides by 2). Our cells are `p p f` between
frozen walls, so this fix does not fit them without a mirrored, periodic cell
with two interfaces. The manual's linear-response check applies to every
imposed-flux method: "if the temperature gradient you observe is not linear,
then you are likely swapping energy too frequently". For an interface the
analogue is the jump growing with the flux (`NEMD_FLUX_NONLINEAR`).

### Langevin reservoirs (`fix langevin`)

- `tally yes` gives the cumulative energy exchanged with the reservoir, the
  flux source of every Langevin run here. The random force acts on every
  thermostatted atom, so the tally's noise does not shrink with the flux.
  That is the low-h limit found in KB 19.
- `zero yes` removes the net random force, so a system with zero initial
  momentum does not random-walk. Worth adding to our reservoirs; the frozen
  walls already pin the column, so the effect is small.
- The RNG state is not in restart files, so a restart is statistically, not
  exactly, equivalent (our resume deck re-seeds deliberately).
- The *gjf* keyword was removed (22 Jul 2025) and is now `fix gjf`.
- The manual's KAPPA idiom applies the thermostat to `all` plus
  `fix_modify ... temp` with a `compute temp/region`. For a crystal our
  static-group form is equivalent and keeps a fixed DOF count (§3).

### Heat-flux computes

**`compute heat/flux ke-ID pe-ID stress-ID`**: J = Σ e_i v_i − Σ S_i v_i.
- The result is **extensive** (energy·velocity). Divide by the volume of the
  atoms included. Use `stress/atom NULL virial`, so the kinetic term is not
  counted twice.
- Green–Kubo: κ = V/(k_B T²) ∫⟨J_x(0) J_x(t)⟩dt, computed with
  `fix ave/correlate` and `variable ... trap()`. The page's solid-Ar example
  gives ≈0.29 W/m·K.
- **The many-body caveat decides our method.**
  - `compute stress/atom` assigns a three-body (Tersoff) virial in equal
    thirds to the three atoms.
  - `compute centroid/stress/atom` is the form the manual recommends for
    correct heat flux, but it "does not support pair styles with many-body
    interactions (EAM is an exception)".
  - So for Tersoff and MEAM, the only heat flux LAMMPS offers rests on the
    equal-share virial. The literature documents that this misrepresents the
    heat current of many-body potentials (Fan et al., PRB 92, 094301, 2015;
    not in the manual).
  - Hence our equilibrium cross-check uses slab-energy fluctuations (§3, KB
    17), not a Green–Kubo heat flux. Do not switch to `compute heat/flux` for
    Tersoff or MEAM interfaces without that literature correction.

**`compute heat/flux/virial/tally group2`** (TALLY package): the heat flow
*into group 1 from group 2*,
Q = ½ Σ_{i∈1} Σ_{j∈2} F_ij·(v_i + v_j). In the manual's words, it is "the
total heat flux over control surfaces, when there are no particles crossing
over, such as is often in solid–solid and solid–liquid interfaces ...
identical to the method of planes". It is limited to pairwise interactions
(a warning, not an error, with a many-body style). For our **non-bonded
cells** (`structure/nonbonded.py`), every force across the interface is
Lennard-Jones, and the Tersoff instances never pair across it. So the
interfacial heat flow can be measured **directly at the interface**, with no
reservoir tally and no imposed-flux assumption:

```lammps
pair_modify     pair tersoff 1 compute/tally no      # the manual's own example form
pair_modify     pair tersoff 2 compute/tally no
compute         qAB gside_b heat/flux/virial/tally gside_a
variable        qint equal c_qAB/(lx*ly)             # eV/ps/A^2; x 1.602e13 for W/m^2
```

The result is a third, independent flux for S-5 and S-6, which checks both
the HEX and Langevin numbers of KB 19. It needs TALLY in the build. For gas
layers, the gas atoms do cross the planes, so the tally must be taken solid
to gas on one side (`gside_a` to the gas group). It does not apply to bonded
Tersoff or MEAM interfaces.

### Measuring temperature

- `fix ave/chunk ... temp`: KE = (DOF/2) k_B T with DOF = N·adof + cdof,
  default adof = 3 and cdof = 0. No DOF are removed for constraints or bias.
  With `norm all` (default), KE and DOF are summed separately over the whole
  Nfreq window before dividing. That is what our profile frames are.
- Frozen-wall atoms have zero velocity. A bin holding them reads low, which
  is why the extractor fits only the unthermostatted bulk ranges.
- The default `thermo` temperature is over all atoms, including frozen
  walls. Our decks redefine it with `thermo_modify temp tmobile` (§4, "Mean
  temperature well below the setpoint"). `compute_modify extra/dof`
  (default 3) applies to global temperature computes, not to `ave/chunk`.
- The number of chunks must stay fixed within an averaging window. With
  `units box` bins, a box that changes size changes which atoms are dropped
  (§3).

### Correlation and spectral tools

- `fix ave/correlate` (core) and `fix ave/correlate/long` (EXTRA-FIX, in our
  build). The long form uses a multiple-τ correlator: windows of
  (nlen−1)·ncount^(ncorr−1) steps, so 15·2¹⁹ ≈ 7.9 M steps with defaults,
  at little cost. It could compute the EMD ΔT autocorrelation on the fly
  over the full run, instead of post-processing a 0.8 M-row file.
- `fix phonon` (PHONON + a KSPACE FFT) builds the dynamical matrix from
  displacement fluctuations at temperature. `dynamical_matrix` (PHONON)
  does it by finite differences. Either gives the real dispersion of a
  potential, the input a non-Debye DMM or an AGF calculation needs.
  Neither package is in our build.

### Quantum corrections (S-11)

- `fix qtb` (QTB package): a quantum thermal bath. Coloured noise gives each
  mode the quantum oscillator energy ħω/2 + ħω/(e^{ħω/kT}−1). Use it with
  `fix nve` or `fix nph`.
- `fix gle` with `noneq` (EXTRA-FIX, in our build): a generalised Langevin
  thermostat. Its non-equilibrium covariance can mimic zero-point energy
  (Ceriotti). Matrices come from GLE4MD. It integrates the equations itself,
  so it must not be combined with `fix nve` on the same atoms.
- Neither has been validated for NEMD interface conductance, and their use
  there is debated. The policy stands: report the classical value as primary
  and any correction as a separate, labelled number (§3).

### What this changes

1. **Build:** add `PKG_RIGID=yes` (for `fix ehex`) and `PKG_TALLY=yes` (for
   `compute heat/flux/virial/tally`). Both are small and pure C++.
   `scripts/mac_setup_lammps.sh` and the cluster runbook now list them.
   PHONON and QTB are optional, for when a real-dispersion DMM or a quantum
   bath is wanted.
2. **Resistive interfaces:** once RIGID is built, switch `flux_mode="heat"`
   from `fix heat` to `fix ehex` (same arguments). Run one case both ways
   (`ehex ... hex`) to measure the HEX drift that the current sweep can only
   watch.
3. **Non-bonded cells:** log the direct interfacial heat flow from
   `heat/flux/virial/tally` in every run, as an independent flux.
4. **Do not use** `compute heat/flux` Green–Kubo for Tersoff or MEAM
   interfaces. Keep the slab-energy EMD.
5. **Optional:** `zero yes` on the Langevin reservoirs, and
   `fix ave/correlate/long` for the EMD autocorrelation.

## 21. The official LAMMPS tutorials, read for thermal analysis (31 Oct 2026)

Source: the tutorials page, https://www.lammps.org/documentation/tutorials/.

**What is on it, and what is thermal.**
- **ICTP 2014, Plimpton: "Modeling Thermal Transport and Viscosity with
  MD".** The only thermal tutorial on the page; read in full.
- **Society of Rheology 2013:** of its twelve decks, "Common Equilibrium" and
  "Common Non-Equilibrium Calculations" and their hands-on sessions mention
  heat flow. The hands-on non-equilibrium session is viscosity only. The
  equilibrium deck gives the Green–Kubo heat-flux form, but garbled in
  extraction; use `compute_heat_flux.rst` (§20) for the formula.
- **Gravelle et al., eight LiveCoMS tutorials (2025):** LJ fluid, nanotube
  pulling, polymer in water, nanosheared electrolyte, reactive SiO₂, water
  adsorption in silica, free energy, reactive MD. None is about heat
  transport.
- **Not read from here:** Tschopp's CAVS tutorials and the HPC-Carpentry
  LAMMPS lesson are outside this session's network allowlist. Their titles
  name no thermal tutorial.

**What the thermal tutorial adds beyond §20.**

1. **The scatter between methods on an easy system.** On the same LJ liquid
   (ρ* = 0.6, T* = 1.35, r_c = 2.5σ), the tutorial reports κ = 3.41
   (thermostats), 3.45 (Müller-Plathe), 3.39 (fix heat), 3.78 (Green–Kubo),
   against Evans' ≈3.3. The `examples/KAPPA` README, another run of the same
   scripts, gives 3.29 / 3.41 / 3.55 / 3.88. So the NEMD methods agree within
   about ±5 % of each other, run to run, on a homogeneous fluid, and
   Green–Kubo runs 10–15 % high at that length. *For us:* when two drives
   disagree by more than this on one cell, the cause is physical or
   methodological, not noise. That is the case for the bonded Si/Ge cell in
   KB 19: Langevin 429 against HEX 152.
2. **"Factors of 2 are easy to miss."** The tutorial's NEMD formula is
   κ = ΔQ/(2·A·Δt)·Δz/ΔT. The 2 is there because a periodic cell carries the
   flux both ways. *For us:* our cells are walled (`p p f`), so heat flows
   one way and there is no factor 2. `flux_from_reservoirs` takes the mean of
   the hot input and the cold output, not their sum, which is the correct
   one-way form. Any periodic two-interface cell (for Müller-Plathe, or a
   future mirrored design) must reintroduce the 2.
3. **Electrons are not in the model.** "If electrons make large contribution
   to κ, won't see it." This is the classical-potential form of our P1-14 and
   S-3 caveat; the remedy is §7 (series e-ph band, TTM).
4. **Gradients are unphysical.** NEMD needs "unphysically large temperature
   gradients and heat fluxes ... orders of magnitude larger than expt."
   *For us:* 40 K across ~40 nm is ~10⁹ K/m. The ΔT axis of the campaign
   (20 / 40 / 60 K: 485 / 483 / 465, KB 17) is the check that h_K is still in
   linear response. It is: within ±4 %.
5. **Small systems have boundary effects; Green–Kubo convergence is hard to
   judge.** Both are already built in: the length axis (still rising past
   16 nm per side) and the EMD two-timescale flag (KB 17).
6. **Command drift.** The tutorial profiles with `fix ave/spatial`, which
   later releases replaced by `compute chunk/atom` + `fix ave/chunk` (what
   our decks use). Old forum and tutorial scripts using `ave/spatial` do not
   run on our build.

**From the SoR decks.**
- "Instantaneous kinetic temperature: not the thermodynamic temperature."
  This is the reason our EMD uses slab *energy* fluctuations rather than the
  kinetic-temperature difference (KB 17: the kinetic ΔT autocorrelation
  drops to ~0.4 at 1 ps).
- The sample output's warning "Temperature for thermo pressure is not for
  group all" comes from `thermo_modify temp <mobile compute>`. Every one of
  our NEMD logs prints it, by design, because the thermo temperature excludes
  the frozen walls. It is harmless. The pressure columns our health check
  reads (`v_sxx`, `v_syy`, `v_szz`) come from the virial, rescaled to the
  slab volume.

**Net.** Nothing in the tutorials contradicts the decks. The useful
additions are three calibrations: method-to-method agreement of about
±5 % for NEMD on a clean system, the factor-2 rule for periodic cells, and
the electrons and gradient caveats. The manual (§20) remains the reference.

## 22. Literature review: potential limits, accuracy and methodology (31 Oct 2026)

A second pass at the MD literature (the first is §8.3–8.4), aimed at three
questions. How far are MD interface conductances from experiment, and why?
What do the methods themselves get wrong? What does that mean for our
numbers? Paper notes are in `docs/papers.yaml` (keys in brackets). Most
sources were read as abstracts or open text (`status: partial`), and
numbers are as those sources state them.

### How far MD sits from experiment, and why

- **Overall: MD of ideal interfaces runs high.** A 2023 critical review of
  wide-bandgap interfaces [feng2023review] puts it plainly: MD results are
  "consistently higher than the available experimental data".
  - GaN/SiC: ~520 by NEMD against a measured record of ~230 MW/m²K.
  - GaN/AlN: 1150–1300 against ~620.
  - Si/diamond: ~380 against ~64 measured for a flat interface.
  - Causes it names:
    - mixing-rule potentials, not validated against DFT;
    - perfect interfaces without voids, defects or disorder;
    - small domains;
    - missing inelastic and electron–phonon channels.
- **The potential alone can move h_K several-fold.** GaN/AlN with three
  potentials gave 496, 2,440 and 1,933 MW/m²K [feng2023review]. Tersoff
  over-estimates Si/diamond about 3× against an interface-trained MTP
  [rajabpour2024]. Fan, Surblys and others show the heat-current definition
  itself differs for many-body potentials (below).
- **Al/Si, our MEAM pair:**
  - 2NN-MEAM NEMD gives 470 phonon-only and ~370 with electron–phonon
    coupling [yang2014alsi].
  - A DeePMD potential trained on AIMD of bulk Al, bulk Si and the interface
    gives 420 ± 39 phonon-only. With electron–phonon coupling (−9.5 %) it
    gives 380 ± 33, against an experimental consensus near 350 (379 for an
    atomically sharp interface) [khot2025].
  - The same paper states 2NN-MEAM "overestimate[s] the ITC by 20%–30%".
  - Spectrally resolved TDTR measures 280 ± 10 on clean Al/Si, with
    transmission near the maximum allowed below ~4–6 THz and near zero above
    ~10 THz [hua2017transmission].
  - *For us:* expect `sial_pp` (Jelinek MEAM, not 2NN-MEAM) to sit 20–30 %
    or more above experiment. Phase 4's DeePMD recipe is now concrete
    (DeePot-SE, 6 Å cutoff, AIMD of both bulks plus the interface).
- **What an MLIP buys when it is trained on the interface.** A NEP4
  potential for Si/Ti silicides gives 4.26 ± 0.1 m²K/GW for an amorphous
  TiSiₓ interlayer, against 4.1 ± 0.4 by TDTR on the same structure
  [singh2025siti]. That is a near-match, but the TDTR fit has its own
  layer-model assumptions. Training included 1500 K AIMD, to sample disorder.

**What this means for our numbers.** An empirical-potential h_K for an
*ideal* interface is an upper estimate for a real contact spot, where
roughness, oxide and intermixing lower it:
- a 2 nm intermixed layer doubles the Si/Ge resistance by AEMD
  [hahn2015aemd];
- a native oxide lowers Al/Si [hua2017transmission];
- as-bonded GaN/SiC runs well below MD [mu2019; feng2023review].

Our reports should say this explicitly whenever an MD h_K enters a joint.

### Si/Ge: what the literature gives, and why ours is higher

| source | potential, method | h (MW/m²K), 300 K | note |
|---|---|---|---|
| Landry & McGaughey 2009 (via [hahn2015aemd]) | SW, NEMD | ≈320 (R = 3.1×10⁻⁹) | finite cells |
| Hahn, Puligheddu & Colombo 2015 [hahn2015aemd] | Tersoff, AEMD | ≈266 (R∞ = 3.76×10⁻⁹) | R = R∞(1 + λ/L), λ = 167 nm |
| Zhan et al. 2015 [zhan2015sige] | SW, NEMD | (figure only) | TBR lower in the longer cell; length, not cross-section, matters |
| Feng, Zhong, Shi & Ruan 2019 [feng2019] | Tersoff, NEMD | ≈450 at 152 nm | **Ge potential rescaled to the Si lattice: no strain** |
| Lu, Shi & Ruan 2019 [lu2019mtm] | multi-temperature model | 375 vs 397 conventional | branch non-equilibrium lowers h by 5.4 % |
| **ours (KB 17)** | Tersoff, NEMD | 483 ± 20 at 16 nm per side; ≈600–640 at 64 nm | **Ge strained −4 % onto Si** |

- **The direction of our length trend is right.** Resistance falls with
  length (AEMD's λ > 0, Zhan's larger cell), so h rises toward a converged
  value from below.
- **Our level is high.** Converged literature values span ≈266–450, and ours
  exceed that range at every length. The leading suspect is the −4 % strain
  our single-lattice build puts on Ge. Compressed Ge stiffens and its
  spectrum moves up toward Si's, which is exactly the overlap that raises h.
  Feng avoided this by rescaling the Ge potential's length scale; AEMD used a
  different construction again.
- *Action:* add a strain-free Si/Ge cell (Ge potential rescaled to a_Si, as
  Feng did, or a commensurate supercell from `structure/crystalline.py`)
  and quantify the strain effect before quoting any Si/Ge number against
  the literature (tracker P1-16).
- **Interfacial modes and inelastic transport carry a large share.**
  - Six localised interface modes at 12–13 THz, above Ge's ~10 THz cutoff,
    carry ~15 % of the conductance, and the interface is ~23 % anharmonic
    against <7 % in the bulk [gordiz2016].
  - Phonons above the Ge cutoff carry ~45 % [feng2019].
  - Harmonic models (DMM, AGF) miss these channels by construction. That is
    one more reason the DMM placeholder is not even a bound: the 2023 review
    calls DMM/AMM "elastic limits", not upper limits.

### Methodology: what the methods themselves get wrong

**Thermostats decide part of the answer.**
- *Langevin vs global thermostats.* Langevin gives a **larger** ITC than
  Nosé-Hoover [hu2022thermostat]. Under Nosé-Hoover, reservoir phonons are
  not thermalised: acoustic modes lag optical ones, the low-to-mid-frequency
  flux is suppressed, and ITC shows a strong reservoir-size effect. Bigger
  reservoirs and rough walls help but do not fully fix it. In graphene,
  Langevin also controls temperature better, and a global Nosé-Hoover chain
  over- and undershoots near fixed boundaries [li2019thermostat].
  - *This is our KB 19 result.* HEX rescales velocities deterministically,
    like a global thermostat, and gave 152 against Langevin's 429 on the
    bonded cell. The literature mechanism is the one we inferred. The rule
    (Langevin for bonded interfaces; imposed flux only where the interface
    is the bottleneck) stands, now with references.
- *Langevin damping.* Too short a damping time inflates ITC: by up to 40 %
  for a polarisable gold–water interface, converging once the damping
  exceeds the solid's heat-flux relaxation time [olarteplata2022]. The
  recommended windows:
  - 0.1–1 ps [li2019thermostat];
  - Feng used 0.5 ps, with <0.01 ps unstable and >10 ps failing to set up a
    gradient [feng2019].
  - **Ours is 0.1 ps, the short edge.** *Action:* add a damping axis
    (0.1 / 0.5 / 1 ps) to the Si/Ge campaign (tracker P1-17).

**Heat flux for many-body potentials.**
- LAMMPS's stress-based heat flux (equal-share virial) under-estimates
  Green–Kubo κ systematically for Tersoff and SW:
  - ~60 % low for graphene;
  - ~45 % for hBN;
  - ~20 % for SW TMDs;
  - about right for c-Si [poulos2025heatflux; fan2015heatcurrent].
- The thermostat energy-exchange rate is the exact reference, which is what
  our NEMD reads. *Confirms §20:* no Green–Kubo `compute heat/flux` for
  Tersoff or MEAM interfaces. Our tally-flux NEMD and slab-energy EMD avoid
  the problem.

**Finite size.**
- Length scales to convergence:
  - Si/Ge λ ≈ 167 nm (AEMD);
  - ~150 nm (Feng);
  - Al/Si extrapolated as 1/G(L) = 1/G∞ + C/L [yang2014alsi];
  - NEP Si/Ti converged beyond 20 nm [singh2025siti], so softer and
    disordered interfaces converge sooner.
- *Action:* once the 64 nm run is steady, fit 1/h against 1/L on 8–64 nm
  and extrapolate, rather than waiting for a plateau. The GPU makes 100+ nm
  feasible.

**Phonon non-equilibrium at the interface.**
- For Si/Ge it is modest: about −5 %, partly cancelling between LA and TA
  [lu2019mtm]. Extract the jump from the linear bulk sections, not from a
  lattice temperature at the plane (what our extractor does).
- At Al/Si, modal temperatures show the LA modes of the two sides
  equalising near the interface, the channel that carries heat
  [khot2025].
- Spectral temperatures are the diagnostic to add if a number looks
  anomalous.

**Quantum corrections.**
- A whole-system correction does not improve classical κ for c-Si; above
  ~200 K the uncorrected value is closer [turney2009quantum].
- For interfaces, the 12–13 THz modes keep ~12 % of Si/Ge h after
  correction [gordiz2016].
- With a spectral correction, classical Si/Al ITC matches experiment down to
  low T, and uncorrected MD over-estimates below ~200 K [xu2025roughsial].
- *Policy unchanged (§3):* classical value primary at 300 K. A spectral
  (frequency-resolved) correction is the defensible form below ~200 K.

### Weak interfaces and pressure: validation targets for the S-5 sweep

- **Stiffness controls weak interfaces.** Phonon transmission rises with
  interfacial stiffness and saturates at the acoustic-mismatch limit once
  bonding is strong [shen2011bonding].
- **Pressure.** An Al/graphene/SiC interface goes from ≈30 to ≈200 MW/m²K
  between ambient and 10 GPa. The rise is roughly linear in pressure at
  first, consistent with MD, and above ~8 GPa it approaches the clean,
  strongly bonded interface. Pressure matters little for strong interfaces
  [hsieh2011pressure; hohensee2015 in §8.3].
- **Chemistry.** Au on a thiol-terminated monolayer (covalent) gives 68
  MW/m²K; a methyl-terminated one (van der Waals only) gives 36
  [losego2012bonding]. That is about 2× from bonding alone.
- **Our first look (KB 19):** van der Waals Si/Ge 16 at 0 GPa and 71–87 at
  1 GPa, against 429 bonded.
  - The direction and the order of the pressure effect match.
  - The 27× zero-load gap is larger than the experiments' 2× (but those
    compare bonded to van der Waals through a molecular layer, not two bare
    crystals).
  - *The sweep should show:* h rising about linearly with load at first;
    saturation toward the bonded value at high load (2 GPa is the top of
    the sweep, below the 8 GPa saturation seen experimentally); and a
    bonding-strength (LJ ×¼ / ×1 / ×4) response that flattens at the strong
    end.

### Actions taken into the tracker

1. **P1-16:** a strain-free Si/Ge cell, to quantify the −4 % Ge strain
   effect, the likely reason we sit above the literature.
2. **P1-17:** a Langevin damping axis (0.1 / 0.5 / 1 ps); ours is at the
   short edge.
3. **Length:** extrapolate 1/h against 1/L once the 64 nm run is steady.
4. **Reporting:** an MD h_K for an ideal interface is an upper estimate for a
   real contact; say so in the joint answer.
5. **Phase 4 Si/Al:** DeePMD with the Khot et al. recipe. Treat Jelinek-MEAM
   `sial_pp` as likely 20–30 % or more high.
6. **S-5 sweep:** check against the pressure-linearity and bonding-saturation
   trends above.

## 23. Third review round: strain, the EMD procedure, metals, oxide, and ballistic contact spots (31 Oct 2026)

Aimed at the gaps the first two rounds (§8, §22) left: what strain does to
h_K, how others actually run the equilibrium method, what metal/metal and
Si/SiO₂ interfaces look like, and one question about the package itself.
Does the macroscopic constriction formula still hold when contact spots are
no bigger than the phonon mean free path?

### Strain and lattice mismatch (for P1-16)

- **Coherent strained cells over-predict.** Li & Yang (PRB 86, 054305, 2012)
  made "Ge-like" Tersoff materials that differ from Ge only in lattice
  constant, relaxed the mismatched interface by MD, and computed
  transmission by AGF [li2012mismatch].
  - Mismatch lowers transmission: the disorder left by relaxation outweighs
    mode conversion. h falls roughly linearly with adhesion energy.
  - At 8 % mismatch the relaxed interface is ~6.8 % below lattice-matched,
    and annealing at 1000 K takes another ~3 % off.
  - Their stated implication: models that strain one side to fit the other
    ignore reconstruction and **may over-predict h for real interfaces**.
- **Two separate effects, both pushing our number up.** Our single-lattice
  build (1) compresses Ge by 4 %, stiffening it and moving its spectrum
  toward Si's, and (2) forbids any misfit relaxation. Feng et al. remove (1)
  by rescaling the Ge length scale; Li & Yang quantify (2) at a few percent.
  So (1) is the larger, untested one.
- **P1-16, refined.** Three cells, in order of cost:
  - *rescaled Ge* (Feng's approach; same cell size as now, laptop);
  - *strained Ge* (now);
  - *relaxed incoherent*, with ~24 Si cells on ~23 Ge cells for 4 %. That is
    ~13 nm on a side, a few hundred thousand atoms at 16 nm per side: a GPU
    job.

  The first against the second isolates the strain effect; the third bounds
  the reconstruction effect.

### Debye DMM against full dispersion

A full-dispersion DMM for Si/Ge gives R ≈ 2.72×10⁻⁹ m²K/W (h ≈ 370 MW/m²K)
(arXiv:1005.2578) [dispersion2010sige]. The same work finds the measured
short-period superlattice resistance 3–5× below DMM, pointing to DMM
over-predicting the resistance at epitaxial Si/Ge. Our placeholder is
Debye DMM with the elastic cutoff (§3). Its value for any pair is an
order-of-magnitude marker only. A full-dispersion DMM would need the
potential's or DFT's dispersion (`fix phonon` / `dynamical_matrix`, §20, or
Phonopy), and a measured or MD h_K replaces it anyway.

### How others run the equilibrium method (for the KB 17 EMD puzzle)

Merabia & Termentzidis (arXiv:1209.3485) [merabia], read in detail:
- **What is correlated:** the energy autocorrelation of each solid's
  mechanical energy, in a fully periodic cell with two interfaces (hence a
  factor 2). That is what our slab-energy ΔT does, with one interface
  between walls.
- **Where they fit:** a single exponential from about **5 ps** until the
  correlation has fallen **tenfold**, which excludes the fast initial drop.
  That is our "slow" component. By their procedure our run gives
  h ≈ 32 MW/m²K, and the 1.3 ps part is not the interface.
- **Size:** EMD conductance decreases with length,
  G(L) = G∞[1 + c(ξ/L)^{3/2}], and "for large systems, the EACF decays very
  slowly, since the mode relaxation times scale with system length". Long-
  wavelength modes slow the decay, the effect we suspected. Their slabs were
  10–50 lattice constants; ours are ~5 (2.5 nm).
- **Heat-flux Green–Kubo across the interface** (Puech) gave no clean
  plateau even with 30 configurations, which is why they used the energy
  correlation.
- **Expected NEMD/EMD:** about 3 for Si/Ge, 4–10 typical, and more than 10
  for similar solids.

*So for us:* the slow-component reading of our run follows the published
procedure, and the 15× ratio is probably not an EMD failure alone. Our NEMD
is likely inflated by the strain (above), and the EMD slabs are smaller than
anything Merabia ran. The next EMD run should use the strain-free cell with
slabs ≥ 10 lattice constants (≥ 5.4 nm). Then compare the ratio with ~3,
fitting from ~5 ps to the tenfold drop. The `EMD_TWO_TIMESCALES` flag stays:
it marks exactly the case where the fit window decides the answer.

### Si/a-SiO₂

- Interface conductance modal analysis with Tersoff gives ~650 MW/m²K at
  600 K. Extended modes carry ~74 %, localised interfacial modes ~18 % from
  ~3 % of the states [gordiz2019sio2].
- **Experiments barely see this interface.** TDTR, FDTR and 3ω showed "almost
  no sensitivity" to the Si/SiO₂ boundary resistance in that work. An
  experimental validation of P2-3 is not available, so Chen, Zhang & Li's MD
  bracket remains the comparison.
- In a joint the native-oxide boundary (~1–2×10⁻⁹ m²K/W) is negligible next
  to constriction, so P2-3 matters for accuracy claims, not for joint totals.

### Metal/metal interfaces (S-4)

- Al/Cu conducts "an order of magnitude" above phonon-mediated
  metal/dielectric interfaces, ~4 GW/m²K. An electronic DMM reproduces the
  magnitude and the linear T dependence [gundrum2005].
- Newer TDTR [li2023metalmetal]:
  - Al/Cu 7–21 GW/m²K, most likely ~8.5–8.8;
  - Al/Ag 4.2;
  - Al/Ni 1.7–2.6, against an electronic DMM of 11.3: the free-electron DMM
    over-predicts transition metals by ~5×.
- **S-4 band:** clean metal/metal 2–20 GW/m²K, i.e. a boundary resistance of
  0.05–0.5×10⁻⁹ m²K/W. That is negligible against constriction in any joint,
  so it is stated, not simulated. Intermetallic layers (Cu₆Sn₅, Cu₃Sn) enter
  through their bulk conductivity, not a Kapitza term.

### Ballistic contact spots: a gap in the package

- **The issue.** CMY treats each contact spot as a diffusive constriction,
  R_spot = 1/(2 k_s a). Prasher (Nano Lett. 5, 2155, 2005)
  [prasher2005constriction]: constriction resistance of nanosized contacts is
  "much higher than those predicted using macroscopic approaches". For
  like materials the controlling parameter is the Knudsen number
  Kn = λ/a (mean free path over spot radius); for unlike materials, a
  microscopic Biot number built on the boundary resistance.
- **How long silicon's mean free paths are.**
  - ~40 ± 5 % of Si's conductivity at 311 K comes from phonons with MFP
    > 1 µm, by broadband FDTR [regner2013mfp].
  - First-principles puts it at "almost half", with MFPs "well beyond 10
    microns" [esfarjani2011si].
  - Metals carry heat by electrons, with MFP of order 10–40 nm at 300 K.
- **How big our spots are.** The package already computes the mean spot
  radius (`contact/hardness.py`, Yovanovich):
  a = (σ/m)·√(8/π)·e^{λ²/2}·erfc(λ/√2), with λ = √2·erfc⁻¹(2P/H_c).
  - a/(σ/m) = 0.32, 0.38 and 0.48 at P/H_c = 10⁻⁴, 10⁻³ and 10⁻².
  - A lapped metal (σ/m ≈ 10–30 µm) has spots of 4–11 µm.
  - A polished semiconductor die (σ/m ≈ 1–3 µm) has spots of 0.4–1.1 µm,
    the length of silicon's heat-carrying phonons.
- **Size of the effect.** A simple estimate (ours, not from Prasher): add
  the ballistic (Sharvin-type) resistance of an orifice, 4/(C v π a²) for a
  gray phonon gas, to the diffusive one. Then R/R_diff ≈ 1 + (8/3π)·Kn with
  λ = 3k/(Cv).
  - For Si the gray λ is ~40 nm. With it, polished spots (a ≈ 0.4 µm) gain
    ~9 %.
  - Taking λ ≈ 1 µm for the long-MFP half of the spectrum gives ~3× at
    a ≈ 0.4 µm and ~1.75× at 1.1 µm.
  - The truth lies between. A spectral calculation (MFP accumulation against
    the 1 + (8/3π)λ/a kernel) is the right estimate.
  - Metals (λ ≈ 40 nm) are affected only at a ≲ 0.4 µm, i.e. σ/m ≲ 1 µm.
- **Consequence.** For smooth semiconductor-to-semiconductor contacts (die
  stacking, wafer bonding gone wrong, polished die on a spreader), the
  package can under-estimate the constriction resistance by tens of percent
  to ~2× today, with no flag. Tracker P0-11: compute Kn per side from the
  spot radius and a per-material λ (phonon spectral for non-metals, electron
  for metals), raise a CAUTION above Kn ≈ 0.1, and report the corrected
  band.

### What changed

- Tracker:
  - P1-16 refined (three cells);
  - P1-8 (next EMD run: strain-free, ≥ 5.4 nm slabs, the Merabia fit
    window);
  - S-4 band (2–20 GW/m²K);
  - new **P0-11** (ballistic contact-spot check).
- Paper notes for every source above.

## 24. Fourth review round: the macro scale and the electron contribution (31 Oct 2026)

Builds on §8.1–8.2 (contact and gap), §7 (electron–phonon) and §12
(benchmarks); only what is new is recorded here.

### Contact conductance: what the slope really measures

- **The slope is a property of the instrument as much as of the surface.**
  Persson, Lorenz & Volokitin (EPJE 2010, arXiv:0908.3941) [persson2010heat]:
  - The rms slope "is dominated by the shortest-wavelength roughness", which
    makes slope-based theories ill-defined unless the measurement bandwidth
    is fixed. Using the true (short-wavelength) slope of order 1 in a
    CMY-like formula gives coefficients ~100× too large.
  - In their elastic theory, contact conductance is set by the
    long-wavelength roughness, through the rms height and E*. At low load it
    is linear in nominal pressure, α ≈ p₀κ/(E*u₀), with u₀ of order the rms
    roughness. One decade of wavevectors already gives the result within
    ~10 % for Hurst exponent ~0.8.
  - Contact area and contact resistance are not directly related: the real
    area tends to zero as more roughness decades are resolved.
  - Plasticity and adhesion act at short scales and matter little for
    conduction.
- **Why CMY still works.** CMY's 1.25/0.95 constants were fitted to slopes
  measured with stylus profilometers on ~1 cm traces. Bahrami et al. averaged
  eight 1 cm traces and found ~6 % scatter [bahrami2004scale]. So CMY's
  slope is a calibrated, instrument-specific quantity. The same surface
  profiled by AFM or high-resolution optics reports a several-times larger
  m, and since h_c ∝ m, a several-times larger h_c.
  - *Done:* the `CMY_SLOPE_ESTIMATED` flag and the agent's slope question now
    say "stylus profilometer, ~1 cm traces, not AFM/optical", and name the
    reason.
  - *Open (P0-12):* record the instrument with the slope, and flag a slope
    that comes from a high-resolution method.
- **Two slope correlations disagree.**
  - Antonetti et al., m = 0.125 σ^0.402 (σ in µm, fitted 0.216–9.6 µm), as
    given by Yovanovich, Culham & Teertstra (Electronics Cooling 1997)
    [yovanovich1997calc]. It is the one in `schema/inputs.py`; the citation
    is now verified and the code no longer says "NEEDS VERIFICATION".
  - Bahrami et al. 2004 used m ≈ 0.076 σ^0.52 for data sets without
    measured slope [bahrami2004scale].
  - At σ = 1 µm they differ 1.64× (0.125 vs 0.076); at 0.4 µm, 1.8×. The
    flag now reports both and the ratio as the h_c uncertainty when the
    slope is estimated.
- **Multiscale asperity models do not escape the bandwidth question.** In
  Jackson, Bhavnani & Ferguson's Fourier-level model (J. Heat Transfer 130,
  081301, 2008), TCR is "significantly affected" by which frequency levels
  are included, and two plausible TCR definitions differ greatly
  [jackson2008multiscale]. With alleviation factors it lands near the
  Yovanovich microhardness correlation. Scale-dependent yield strength
  matters more than scale-dependent spreading. It is untested beyond nickel
  and has no direct TCR validation.
- **A scale-analysis cross-check.** Bahrami's model,
  R_s = 0.565 H*(σ/m)/(k_s F) plus the macro term, reproduces >880 points at
  13.8 % RMS. It agrees with CMY for 10⁻⁴ ≤ P/H ≤ 2×10⁻², and at light loads
  predicts more resistance than the data, the truncation effect again (§12.1)
  [bahrami2004scale].

**Consequence.** Keep CMY, which is thermally calibrated, but treat its
slope input as a protocol, not a material property. A Persson-type model
(roughness power spectrum in, conductance out, slope-free) remains the
natural alternative for surfaces characterised by PSD (e.g. AFM on polished
dies), where CMY's slope is undefined. Tracker P0-12.

### Very smooth contacts: near-field radiation and the gap

For MEMS-smooth surfaces, Persson et al. estimate that evanescent-wave
radiation across nanometre gaps reaches ~2 MW/m²K at d = 1 nm (SiO₂). The
gas, radiative and solid-contact paths can be comparable there. For
engineering roughness (σ ≳ 0.1 µm) radiation stays negligible, which matches
Yovanovich's guidance. It becomes relevant only alongside the
ballistic-spot issue (P0-11), i.e. for polished semiconductor contacts.

### Validation data for metal joints in air (the README's open item)

Singhal, Litke, Black & Garimella (IJHMT 48, 5446, 2005)
[singhal2005tcc]: Al 6061-T6, brass, Cu 110 and SS 304, Ra = 1–15 µm, up to
~6 MPa, **in air**, i.e. exactly the "Cu or Al joints in air" case the
README lists as unvalidated. Their own model is within 2 % (Al, 1 µm) to
26 % (Al, 15 µm). Measurement uncertainty averaged 15 % (3–70 %). The data
are in figures only, so digitising them would give a diagnostic, not a
validation (§6, "Digitised figure data"). Asking the authors for the tables
is the route to a real benchmark.

### Electrons

**Series electron–phonon resistance on the metal side: how big for Al/Si.**
Three independent estimates of the e-ph penalty:

| source | method | penalty on h |
|---|---|---|
| Yang et al. 2014 | TTM-MD, ΔT from the lattice fit | −4 % |
| Yang et al. 2014 | TTM-MD with electron ΔT, and the series formula | −21 to −23 % |
| Khot et al. 2025 [khot2025] | DeePMD NEMD + e-ph | −9.5 % |

Wang et al. 2012 found the series formula over-predicts the full TTM-MD
resistance by 6–15 % (§7). Our `series_band` (Al/Si 460 → 347, −25 %) is
therefore at or beyond the pessimistic end. It is correctly flagged as a
lower bound on h; the likely penalty for Al is ~5–20 %. No change to the
code; the KB now states the spread.

**Direct metal-electron to semiconductor-phonon coupling.**
- First principles for TiSi₂/Si: electron coupling to interfacial modes is
  of the same order as to bulk metal phonons, and its conductance is
  comparable to the phonon–phonon one. So the series picture "may not be a
  valid approximation in general" and the channel acts in parallel
  [sadasivam2015].
- The 2023 ACS Nano review [giri2023review]: several near-equilibrium
  experiments rule the mechanism out, and the direct hot-electron-to-phonon
  interaction "has still yet to be directly experimentally observed".
- Policy unchanged (§7): not modelled, flagged as a possible parallel channel
  that would *raise* h. It is most plausible at silicide/Si and ohmic
  interfaces.

**Electrons in semiconductors.**
- In Si the electronic conductivity stays below 1 W/mK even above 10²⁰ cm⁻³
  (Wiedemann–Franz on measured σ) [liao2015dopedsi].
- Heavy doping does matter through electron–phonon scattering of the
  *lattice* conductivity: negligible below ~10¹⁸ cm⁻³, significant above
  10¹⁹, up to −42 % for p-type at ~10²¹.
- *For us:* a degenerately doped Si die or substrate has a lower k_s for the
  constriction, not a different Kapitza term. Tracker P0-13: a doping input
  (or flag) for Si that lowers k from handbook values above 10¹⁹ cm⁻³.
- Electron–electron transfer across metal/semiconductor needs carrier
  densities of ~10¹⁹–10²⁰ in a high-mobility semiconductor (Au/doped CdO,
  ballistic injection) [giri2023review]. It is not a factor for Si packaging
  joints.

**Electrons at metal/metal contacts.**
- The interfacial conductance is electronic, 2–20 GW/m²K (§23).
- The constriction through metal contact spots is carried by electrons too,
  so the k_s CMY uses must be the full (electronic) conductivity, as it is.
  Electron mean free paths are tens of nm, so ballistic spots arise only for
  σ/m ≲ 1 µm (§23).
- Clean metal contacts obey Holm's electrical–thermal analogy: per spot, the
  thermal conductance equals L·T times the electrical conductance
  (Wiedemann–Franz). A measured electrical contact resistance is then a
  cheap in-situ estimate of the thermal one.
  - The analogy fails when oxide or tarnish films cover the spots. A film
    blocks electrons (tunnelling) far more than it blocks phonons, so the
    electrical method over-predicts the thermal resistance.
  - (Textbook contact physics, Holm, *Electric Contacts*; not re-read for
    this survey.)

### Actions

- **Done (code):**
  - the slope flag cites its verified source, gives the alternative
    correlation and the resulting uncertainty, and tells the user to use a
    stylus profilometer, not AFM or optics;
  - the agent's slope question says the same.
- **Tracker:**
  - new **P0-12**: slope instrument and a PSD-based (Persson-type)
    alternative for polished surfaces;
  - new **P0-13**: doping-dependent k for Si;
  - P1-14 notes the e-ph penalty spread (−4 to −23 %; our series band is the
    pessimistic end).
- **Validation candidate:** Singhal et al. 2005 (metal joints in air). Ask
  for the tables.

## 25. A sleeping Mac runs no MD (2 Nov 2026)

**Symptom.** The non-bonded sweep on the M3 Pro took 19–28 h per job that
the benchmark sized at 1.6–3 h. LAMMPS's own "% CPU use" line, CPU time over
wall time per rank, read 47.9 % (bonded_ref), 13.6 % (lj1_p1_langevin),
5.7 % (lj0.25_p0) and 4.0 % (lj0.25_p0.5). Production rates were 0.19–0.63
M atom-steps/s against the benchmark's 5.2 M.

**Cause.** macOS idle-sleeps when the display is off, and the job runner did
nothing to prevent it. Wall time kept running through the sleeps, CPU time
did not. The runs are not wrong, only slow: sleep pauses the integration,
and the results (KB 19 and the sweep) are unaffected.

**Fix.** `LocalRunner`'s wrapper now starts `caffeinate -ims -w $$` on macOS.
It holds idle and disk sleep off, and system sleep on mains power, for
exactly as long as the job lives. The display may still sleep, which costs
nothing. Where `caffeinate` does not exist the line does nothing (test:
`tests/test_jobs.py::TestKeepAwake`).

**Limits.**
- Closing the lid on battery still sleeps the Mac; `caffeinate` cannot stop
  that.
- For long campaigns: mains power, lid open (or clamshell with an external
  display), and System Settings → Battery → Options → "Prevent automatic
  sleeping on power adapter when the display is off".
- Jobs already running were launched by the old wrapper. Cover them with
  `caffeinate -ims` in a separate terminal until they finish.

**Check.** The "% CPU use" line in every LAMMPS log is the quickest test.
Near 100 % with np = 5 on 5 P-cores is healthy; well below means sleep or
contention.

## 26. Non-bonded sweep: all 20 cases (6 Nov 2026)

Cells: Si/Ge, 4.3 nm cross-section, 8 nm per side (20,864 atoms), 300 ps
steady, 1 ns production. Imposed flux (HEX) unless marked. h in MW/m²K;
errors are the frame-to-frame standard error. Data:
`docs/figures/data/nonbonded_sweep.json`; figure: README, "What the interface
is made of".

| cross-interface LJ | 0 GPa | 0.5 GPa | 1 GPa | 2 GPa |
|---|---|---|---|---|
| ×¼ | 5.0 ± 0.2 | 16.7 ± 0.8 | 21.3 ± 0.7 | 36.3 ± 1.2 |
| ×1 | 18.1 ± 1.0 | 37.0 ± 1.6 | 41.1 ± 0.8 | 51.9 ± 1.0 |
| ×4 | 93 ± 15 | 134 ± 3 | 141 ± 4 | 139 ± 3 |

Other cases:
- bonded (Langevin): **493 ± 18**;
- gas layer at 1 GPa (bare contact at the same LJ ×1, 1 GPa: 41.1 ± 0.8):

  | gas | full monolayer | half coverage |
  |---|---|---|
  | Ar | 31.6 ± 1.2 | 44.2 ± 1.5 |
  | N₂ (sphere) | 36.3 ± 1.5 ¹ | 43.0 ± 1.8 |
  | He | 68.1 ± 10.2 | 67.4 ± 5.8 |

  ¹ NEMD_UNEQUILIBRATED: the mean T drifted 310 → 317 K in production.

- LJ ×1 at 1 GPa with Langevin reservoirs: **65.9 ± 3.4** (flux mismatch
  9.6 %).

**The trends are physical and match §22's targets.**
- At zero load, h rises steeply with bond strength: ×16 in ε gives ×19 in h.
- Load raises weak interfaces strongly: ×7 for LJ ×¼ between 0 and 2 GPa,
  ×3 for ×1. The strongest one saturates by 0.5 GPa: ×4 holds 134–141 from
  0.5 to 2 GPa. This is the "stiffness controls weak interfaces, saturating
  toward the strongly bonded limit" picture of Shen et al. and Hsieh et al.
- A full Ar monolayer at 1 GPa costs 23 % against the bare van der Waals
  contact (41.1), a full N₂ layer 12 %. Half coverage costs nothing
  measurable for either (44.2, 43.0; within ~2σ of 41.1), so a sparse
  adsorbate does not insulate. The N₂ ordering follows its weaker well
  (95 K vs 120 K); as a sphere it has no rotational channel.
- The strongest van der Waals contact still conducts 3.5× less than the
  bonded interface.

**The He anomaly.** Both He layers read ~1.65× the bare contact, against the
expectation (weakest gas–solid well: He–Si ε ≈ 4 meV vs Ar–Si 13 meV) that
they would read lowest. Not explained yet. What we know:
- *Not quantum breakdown.* At 300 K the thermal de Broglie wavelength of He
  is 0.50 Å, 0.2σ; classical He is a fair first approximation here (unlike
  at cryogenic T).
- *Not the flux guess.* The He h guess was 30, so q = 6×10⁸ W/m² and the
  jump is ~9 K. That is half the target jump, so HEX noise weighs more
  (errors 9–15 %, against 2–4 % elsewhere), but it does not bias h upward
  by 65 %.
- *Coverage does not matter* (68.1 vs 67.4), unlike Ar and N₂. A layer whose
  conductance is independent of how many atoms it has is not conducting
  through a sparse bridge.
- *Candidate 1, a light, mobile layer:* He's well (≈ 10 K) is far below
  300 K, so the layer is a dense 2-D fluid, not an adsorbed solid, and its
  atoms are 3.2× faster than Ar's. Energy picked up at one face is carried to
  the other by the atom itself. *Test:* the same He layer with argon's mass
  (`he_mass40`, KB 28). If h falls toward Ar's, mass/speed is the cause.
  (Corrected 7 Nov: the direct interface tally does **not** separate this
  channel. The gas never crosses into a solid, so every joule entering it
  passes through gas–solid pair forces, and the tally sees it all.)
- *Candidate 2, geometry:* the built gap is 6.4 Å for He vs 7.3 Å for Ar, so
  more of the direct Si–Ge LJ tail survives across the He layer. *Test:* the
  He and Ar layers with the Si–Ge LJ switched off (`he_nodirect`,
  `ar_nodirect`, KB 28).
Until one of these is settled, **do not use the He result**. It is the case
the KB 28 mass and no-direct runs are designed to resolve.

**But the two drives disagree on the absolute level.** At LJ ×1 and 1 GPa,
Langevin gives 65.9 ± 3.4 and HEX 41.1 ± 0.8: 1.6× apart, well beyond
error. In the small cell of §19 they had appeared to agree (87 ± 68 vs
71 ± 7), but that "agreement" was inside the Langevin noise. The literature
direction (§22) is that global or deterministic drives (Nosé-Hoover; HEX is
of that kind) under-thermalise reservoir phonons and read *low*, while short
Langevin damping (ours is 0.1 ps) can read *high*. So the HEX sweep's
*relative* trends are internally consistent, but its absolute values may be
low by up to ~1.6×.
- *Revised rule (§19):* HEX is not a validated drive for absolute h, even
  for resistive interfaces at this cell size.
- *Arbitration, after the RIGID + TALLY rebuild (H-4):* run LJ ×1 at 1 GPa
  with the direct interfacial heat flow (`heat/flux/virial/tally`, exact
  for an LJ-only interface) under both drives, plus Langevin damping 0.5 ps
  (P1-17).

**HEX drift is visible.** The mean temperature rose during production in
every HEX case: by 2–6 K typically, 12 K for LJ ×4 at 0 GPa. It started
2–18 K above 300 K after the steady stage. The manual's warning (§20)
applies: runs of ~1.4 ns are at its limit. h is only weakly T-dependent
here, so the effect on h is small, but eHEX (RIGID) should replace HEX.

**Compute note.** These runs were launched before the keep-awake fix (§25).
CPU use was 4–14 % in the final stage of most overnight runs. The last
four (N₂, He) ran after it, at 99.9 % CPU throughout.

## 27. Three contact-model checks built (6 Nov 2026)

From the review rounds of §23 and §24, now in the code. All three only
**flag**; none changes the primary answer.

**Ballistic contact spots** (`contact/ballistic.py`, `CONTACT_BALLISTIC`,
P0-11).
- *Spot size:* the mean spot radius comes from the CMY/Yovanovich model at
  the run's own P/H_c.
- *Carrier paths, per side:*
  - non-metals: the gray kinetic phonon path, λ = 3k/(Cv), from the Debye
    heat capacity at T and the mean sound speed (Si ≈ 40 nm at 300 K);
  - metals: a tabulated electron path (Gall 2016: Cu 39.9, Al 18.9,
    Ni 5.87 nm; marked VERIFY in `materials.yaml`; Al6061 and SS304 are
    labelled estimates).
- *Bounds:*
  - low: everything at the gray path;
  - high: the material's long-path share. For Si that is 40 % of k at 1 µm
    (Regner 2013), treated as parallel groups,
    F = 1/Σ fᵢ/(1 + (8/3π)λᵢ/a).
- *Weighting:* the two sides weight by 1/k, their share of the diffusive
  1/(2k_s a).
- *Reporting:* CAUTION above +10 % (with the corrected h_c band), INFO from
  +2 %.
- *Examples at 1 MPa:*
  - polished Si/Si (σ = 20 nm, m = 0.02): a = 320 nm, spot resistance
    +11–53 %;
  - Si/Al, σ = 0.1/0.5 µm: a ≈ 1.9 µm, +1–10 % (INFO);
  - lapped Cu/Cu and SS304: nothing.

**Slope instrument** (`SurfaceSpec.slope_instrument`, `SLOPE_INSTRUMENT`,
P0-12). The values are stylus / optical / afm / unknown. The agent asks
whenever a slope is given (default "unknown", no flag). Optical or AFM gives
a WARNING that h_c is likely over-predicted, possibly several-fold.
`build_joint(slope_instrument=...)` applies it to both faces.

**Doped silicon** (`doping_a_cm3` / `doping_b_cm3`,
`DOPED_SI_CONDUCTIVITY`, P0-13). At ≥ 10¹⁹ cm⁻³ on a Si side the check
issues a CAUTION that the undoped k over-states the constriction
conductance (up to −42 %, p-type near 10²¹; Liao 2015). There is no
correction, because no sourced k(n, type) table is here.

Tests: `tests/test_contact_checks.py`. The agent guide lists the new fields,
and the scripted heat-sink example answers the new question.

## 28. After the rebuild: eHEX, the interface tally and the weekend set (7 Nov 2026)

**Mac build.** `mac_setup_lammps.sh` on 7 Nov: stable_30Sep2026 with
EXTRA-COMPUTE, EXTRA-FIX, MANYBODY, MEAM, ML-IAP, ML-PACE, ML-SNAP, OPENMP,
RIGID and TALLY (Homebrew, OpenMP yes). Homebrew's `pkgconf` reinstall failed
on outdated Command Line Tools; the build did not need it.

**New in the code.**
- `flux_mode="ehex"`: the imposed flux through `fix ehex` (RIGID), HEX plus
  the coordinate correction that removes its drift (§20). Same energy
  bookkeeping as "heat".
- `interface_tally=True`: `compute heat/flux/virial/tally` across the
  interface, written to `interface_flux.dat` (eV/ps, two columns: into
  everything that is not side A, and into side B's solid; with no gas layer
  they are equal). `measure_kapitza` reports the mean flux and the h_K each
  gives with the same jump. It is refused for a Tersoff-bonded interface
  (many-body forces are not tallied). On resume the file is truncated and
  appended like the others.
- `md/rescale_tersoff.py`: one element's Tersoff lengths × s, cross terms
  re-mixed with Tersoff's 1989 rules (they reproduce SiCGe.tersoff to
  1.5×10⁻⁴ with s = 1). LAMMPS check: Ge relaxes to 5.6567 Å with the
  original file and 5.4298 Å rescaled by 5.431/5.658, as designed.
- `validate_deck` now rejects a trailing backslash: LAMMPS continues lines
  with `&`. (The template's own backslashes are Python line joins; one emitted
  from an f-string reached LAMMPS as an argument and stopped the first smoke
  test.)

**What the tally can and cannot do.** Short smoke runs (4 ps production, LJ
×1 and He at 1 GPa, imposed 1.0 and 1.4 GW/m²) gave a row-to-row spread of
34–40 GW/m² on 0.1 ps averages, about 35× the signal, with lag-1
autocorrelation 0.2–0.4. *(Withdrawn by §38: measured over 2 ns of steady state the
error is ±4 %.)* Projected standard error over 1 ns is ≈ 0.4–0.6
GW/m², i.e. **±40–60 % of the flux**. So at this cell size the tally is a
sign-and-magnitude check on the drives, not the 10 % arbiter H-4 hoped for.
The arbitration rests instead on the drive comparison itself (Langevin 0.1
vs 0.5 ps, eHEX vs HEX on the same cell); the tally rides along because it
is nearly free. Two LAMMPS warnings come with it: "incompatible pair style"
(the hybrid has Tersoff substyles; only the LJ cross terms are tallied,
which is what is wanted) and "Stress was not tallied by pair style",
issued every call because the hybrid's own flag is not set although its
lj/cut substyle does tally (the two columns differ for a gas layer as they
should). The second floods the log and LAMMPS mutes all warnings after 100.

**Also corrected (§26):** the tally does not separate a convective gas
channel. A confined layer's atoms never enter the solids, so every joule
crosses a gas–solid pair force and the tally sees all of it. The He tests
are now a mass swap and a no-direct-coupling cell.

**The weekend set** (`scripts/prepare_weekend.py`, ROOT/weekend/, run in
this order; awake-Mac estimates from the He runs, ≈ 1.6 h per Mstep at 21 k
atoms):

| case | cell | drive | question | est. |
|---|---|---|---|---|
| arb_langevin_d0.1 | LJ ×1, 1 GPa | Langevin 0.1 ps, 2 ns | repeat of 65.9, with tally | 3.9 h |
| arb_langevin_d0.5 | same | Langevin 0.5 ps, 2 ns | does short damping inflate h? (P1-17) | 3.9 h |
| arb_ehex | same | eHEX 1 GW/m² | drift-free imposed flux | 2.3 h |
| arb_hex | same | HEX 1 GW/m² | the sweep's drive, same q | 2.3 h |
| sige_ge_rescaled | bonded r00 | Langevin 0.1 ps | strain removed (P1-16) | 1.4 h |
| sige_damp0.5 / 1.0 | bonded r00 | Langevin 0.5 / 1 ps | damping on the bonded value (P1-17) | 2.8 h |
| ar_ehex, he_ehex | gas, 1 GPa | eHEX | the two gases under eHEX | 4.6 h |
| he_mass40 | He LJ, Ar mass | eHEX | is it He's light, fast atoms? | 2.3 h |
| he_nodirect, ar_nodirect | gas, no Si–Ge LJ | eHEX | is it the direct Si–Ge tail? | 4.6 h |

Total ≈ 28 h. Rescaling Ge raises its frequencies by 1/s ≈ 4 %, against
roughly 12 % for 4 % compression, so `sige_ge_rescaled` vs r00 brackets the
strain effect rather than removing every spectral shift.

## 29. P0-3 re-diagnosed: the gap model's "continuum bias" was a specimen confound (7 Nov 2026)

**Question.** Is `h_g = k_g/(Y + M)` ~32 % low near the continuum limit
(1 atm), as the digitised Song & Yovanovich comparison suggested (§3)?

**What changed the answer.** Splitting the 113 digitised points by specimen
(`scripts/compare_gap_digitised.py`, now printed):

| exp | material | σ (µm) | h_g model/measured | within-specimen slope vs P_g | vacuum h_c measured/model |
|---|---|---|---|---|---|
| 1 | SS 304 | 1.53 | 1.21 | +0.048 | 1.29 |
| 2 | SS 304 | 4.83 | 0.91 | −0.061 | 1.58 |
| 3 | Ni 200 | 2.32 | 0.95 | +0.021 | 0.91 |
| 4 | Ni 200 | 11.8 | 0.63 | −0.108 | 1.84 |

- M/Y is small where Y is large, i.e. on the roughest specimen. Experiment 4
  supplies most of the `M/Y < 0.1` band and reads low at **every** gas
  pressure (Ar 0.57 even at 23–68 torr). The band trend is Simpson's
  paradox: specimen offsets, not a pressure dependence.
- Within each specimen the pressure slope is small and changes sign. The
  aggregate −0.05 is mostly between-specimen.
- Experiment 4 is also 1.84× above our contact model in **vacuum**. Both
  paths conduct more than its stated σ = 11.8 µm implies, so its effective
  gap is probably smaller than 3.5σ (waviness inside the profilometer σ, or
  a non-Gaussian blasted surface). A single σ error does not explain all four
  specimens (experiments 1 and 2 would then over-correct), so it is not
  "fixed" by rescaling.
- Gas properties are not the cause: our k_g at 445 K is within 2–6 % of
  Song's table, and mean free paths within ~10 % (§29 sources).
- Independent check: Bahrami, Yovanovich & Culham (JTHT 2004) compare the
  same lumped form with ~350 exact (not digitised) Song points: 8.1 % RMS
  over the full pressure range. Against the Gaussian integral model it
  differs by 10–24 % only at M/Y = 0.001.

**Decision.** Lumped form stays the default. It is no longer described as
biased low near 1 atm (agent instruction §7, SOURCES.md, the integral's
docstring all updated). The Gaussian integral stays opt-in as a bracket for
M/Y ≲ 0.01. Stated accuracy of the gas path: about ±25 % specimen to
specimen, sign unknown. Very rough or blasted surfaces (σ ≳ 10 µm): the
stated σ may overstate the gap; one measured joint settles it.

**Lesson.** A trend across a derived variable (M/Y) that is itself set by a
specimen property (Y ∝ σ) must be checked within specimens before it is
read as physics. The Jensen argument was correct mathematics applied to an
effect the data did not show.

## 30. Intermixed Si/Ge interface (S-9, 7 Nov 2026)

**Why.** Grown Si/Ge interfaces are graded over a few atomic layers, not
sharp. Green's-function studies disagree with the intuition that disorder
lowers conductance: Tian, Esfarjani & Chen (PRB 86, 235304, 2012; DFT force
constants) find atomic mixing can **raise** phonon transmission; Song & Chen
(AGF, Stillinger–Weber, 4 and 8 mixed layers) find little net change in the
transmission function, with the maximum conductance at 4 mixed layers,
because added diffuse transmission is offset by added diffuse reflection.
Neither is an MD number for our cell; the jobs below measure it.

**Built.** `NEMDSpec.intermix_layers = n` (even; built single-lattice cells
only). The n (100) layers nearest the plane, n/2 per side, get a linear Ge
fraction c_j = (j + ½)/n, bottom up: side-A layers have that fraction of Si
turned to Ge, side-B layers 1 − c_j of Ge turned to Si (`set region ...
type/ratio`, exact counts per layer; layer bands are centred on the
diamond (100) planes at k·a/4). The groups that locate the relaxed plane
(`gside_a/b`) are fixed **geometrically** before the swap; with type-based
groups a swapped Si atom deep in B would be taken as "top of A".
Checked in LAMMPS (small cell, n = 4): relaxed layer compositions 0.125,
0.375, 0.625, 0.875 Ge, 32 atoms each, pure beyond; the relaxed-position
print finds the plane between the 0.375 and 0.625 layers.

**Jobs** (`scripts/prepare_disorder.py`, renamed with §33): mix2, mix4, mix8 on the r00 cell
(16 nm per side, 4.3 nm, Langevin 0.1 ps, 35,060 atoms, 0.75 Mstep, ~1.4 h
each on the M3 Pro). Compare with r00 (483 ± 20). They share r00's −4 %
Ge strain; if the weekend shows strain matters, repeat on the rescaled-Ge
potential.

## 31. A quantum bracket for classical-MD h_K (S-11, 7 Nov 2026)

**Rule kept** (§3, "Quantum correction"): the classical MD value stays the
primary result; temperature-rescaling corrections are unreliable for
transport and are not applied.

**What is now offered.** `md/quantum.py`: weight the phonons that cross by
their quantum heat capacity relative to k_B, assuming no strong spectral
preference in transmission up to a cutoff θ_c. The factor is the Debye
heat-capacity fraction, f(T, θ_c) = 3/x_c³ ∫₀^x_c x⁴eˣ/(eˣ − 1)² dx with
x_c = θ_c/T. The cutoff is uncertain, so it is a band:
- softer side's θ (elastic transmission ends there): the mild end;
- stiffer side's θ (inelastic exchange, which classical MD allows freely):
  the strong end.

**Where it shows.** The `QUANTUM_EFFECTS` flag carries the band whenever
both Debye temperatures are known; when the h_K in use came from MD
(`source == "md"`, i.e. ingested), the pipeline now runs the check on that
value and states the bracketed numbers. Before this, the check ran only on
the DMM placeholder path, which is already quantum (Bose–Einstein), and an
ingested MD value got no quantum flag at all. Measured (`user`) values are
left alone.

**Numbers.** Si/Ge at 300 K (θ 645 / 374 K): ×0.80–0.93, so 485 → 389–449
MW/m²K. At 100 K: ×0.23–0.54. Note that the published MD values we compare
against (266–450) are classical too: compare classical with classical, and
quote the band only against experiment.

**Threshold (aligned with the agent instruction, §9 "below the Debye
temperature, warn").** For an MD value the flag now fires below θ_D
(CAUTION), below ½θ_D (WARNING) and below ¼θ_D (CRITICAL); Si/Ge at 400 K
gets a CAUTION with ×0.88–0.96. The DMM placeholder path, which is already
quantum and only forecasts what MD would face, keeps the ½θ_D screen so the
continuum answer is not cluttered.

## 32. Stage checkpoints before production (H-3, 7 Nov 2026)

**Why.** Production restart files (§18) protect only production; on sial_pp
41 % of the run comes before it, and a laptop that sleeps or reboots then
loses hours.

**What.** The deck writes `stage.equilibrated.bin` after equilibration and
`stage.steady.bin` after the steady stage. `prepare_resume` uses a usable
production checkpoint first; failing that, the later stage file
(`build_stage_resume_deck`): `read_restart`, the state at that point
replayed (regions, pair section, computes, live fixes with fresh Langevin
seeds, the variables anything still uses, thermo settings), then the rest
of the original deck **verbatim**. Production therefore starts afresh and
overwrites its outputs. The job loop reports "resumed from the end of the
steady stage".

**Not covered, on purpose.** Relaxation: right after it the deck reads the
relax run's running averages (`f_zav`, `f_pzzav`) to correct the wall
position, and a restart file does not keep a fix's accumulated average, so
a resume there would place the wall wrongly. TTM decks: electron state is
not in the restart file.

**Checked.** Small Si/Ge cell in LAMMPS (serial build here): full run, then
production outputs and checkpoints deleted and `job.done` removed to fake a
kill; resumed from `stage.steady.bin` and, separately, from
`stage.equilibrated.bin`; both finished with `OPENKAPITZA_DONE`, wrote all
profile frames, and the log still parses (relaxed positions and box from
the first run, production from the resume). Cost: two restart files per job.

## 33. Stepped Si/Ge interface (S-9, 7 Nov 2026)

**What.** `NEMDSpec.interface_steps = (height_layers, periods)`: the plane is
a square wave along x. In half of each period side A ends `height` (100)
layers higher (`height × a/4`). Built single-lattice cells only, and not
combined with intermixing. h_K stays **per projected area** (the cell's
cross-section), so a rougher plane can read higher simply because the real
interface area is larger; that is the quantity the contact model needs.

**Construction.** Each side is a union of block regions, two per period.
The x boundaries sit a/8 off the atom columns (diamond columns are a/4
apart): block regions are inclusive, and a boundary on a column would put
those atoms in both sides. The last high terrace wraps across x = 0. The
period count must divide the width into whole-cell terraces (8 cells: 1, 2
or 4 periods).

**Checked in LAMMPS** (small cell, 4 cells wide, height 4 layers, 2
periods): 1,728 Si + 1,600 Ge, the same total as the flat cell; after
relaxation the Si top is at 67.1 Å on the low terraces and 72.6 Å on the
high ones, alternating every 5.4 Å as built; closest pair near the
interface 2.21 Å (no overlaps). The relaxed-position print then reports
top_a on the high terrace and bottom_b on the low one, so the plane used
for the extrapolation is their mean, the mean plane of the step.

**Jobs** (`scripts/prepare_disorder.py`): step4_p2 (0.54 nm high, 1.09 nm
terraces) and step8_p1 (1.09 nm high, 2.17 nm terraces) on the r00 cell.

## 34. Incoherent Si/Ge cell for the cluster (P1-16, 7 Nov 2026)

**Why.** The third P1-16 cell: neither side strained, the misfit carried by
the interface itself, as in a relaxed real heterojunction. Together with
the rescaled-Ge cell (§28) it separates the strain effect from the misfit
reconstruction.

**Built** with the existing heterostructure path (`NEMDSpec.supercell`): 25
Si cells (135.78 Å) against 24 Ge cells (135.79 Å), each side on its own
lattice, ±0.006 % in-plane. 13.6 nm wide, 16 nm per side, ~330,000 atoms,
steady stage 400 ps: `sige_incoherent` in `scripts/prepare_cluster.py`.
Too big for the laptop (~16 h on the M3 Pro by the measured rate).

**Smoke test** (same cross-section, 2 nm per side, 69,756 atoms, 400 relax
steps, serial): runs to `OPENKAPITZA_DONE`, no lost atoms. The interface
reconstructs at once: the last Si plane and first Ge plane each spread over
~0.5 Å and close to 0.5 Å apart; closest Si–Ge pair 2.03 Å, 159 pairs under
2.3 Å (bond length ~2.4 Å). So bonds form across the misfit, as they
should, but 0.4 ps is far too short to say whether a misfit network
forms. **Before trusting its h_K:** check the relaxed interface's
coordination (`structure/analysis.py`) and, if it is still a disordered
seam, add an anneal (e.g. 600–800 K) before equilibration.

## 35. Gas-layer mobility diagnostic (the He question, 7 Nov 2026)

**Why.** Candidate 1 for the He anomaly (§26) is a light, mobile layer: a
2-D fluid rather than an adsorbed solid. The mass-swap run tests it
indirectly; this measures the mobility directly.

**What.** When a cell has a gas layer (`NEMDSpec.gas_type`, set to 3 by
`structure/nonbonded.py`), production records the layer's mean-square
displacement (`compute msd com yes`, unwrapped, centre-of-mass drift
removed) every profile interval to `gas_msd.dat`. `measure_kapitza`
reports `gas`: the in-plane diffusion coefficient D_xy from the slope of
the late half (MSD_xy = 4 D t) and the normal rms amplitude z_rms. A liquid
is ~10⁻⁹ m²/s; an adsorbed solid has a flat in-plane MSD.

**Plumbing check** (He and Ar layers, 1 GPa, 5 ps production, serial):
in-plane MSD after 5 ps 3.6 Å² for He and 2.3 Å² for Ar; z_rms 0.65 and
0.39 Å. Five picoseconds only shows cage rattling, not diffusion; the
slopes it gives (1.4 and 0.5 × 10⁻⁹ m²/s) are not diffusion coefficients.
The 1 ns runs will tell.

**Weekend set.** The five gas-layer jobs had not started, so the same four
lines were added to their `nemd.in` on the Mac (originals kept as
`nemd.in.before-gasmsd`); nothing else in those decks changed.

## 36. Tier-2 MLIP plumbing (P4-1, 7 Nov 2026)

**Scope, honestly.** Phase 4 needs a machine-learned potential trained on
the interface. None ships with LAMMPS for any pair we study: the Si and Ge
SNAPs of Zuo et al. (2020) are single-element fits, and a Si/Ge model built
here without reference data would be exactly the "fabricated potential"
that `nemd.py` forbids. What is built is everything around the model, so a
trained model drops in.

**`md/mlip.py`.**
- `MLIPModel` (or a YAML file, `examples/mlip/`): kind (snap, pace, mace,
  deepmd, nequip, allegro), model files, elements in type order, what it
  was trained on, foundation or not, citation, and its gate results.
- `pair_block(model)`: the LAMMPS pair section. It goes into
  `NEMDSpec.pair_block` unchanged, so the deck, validation, checkpoints,
  measurement and agent loop are the same as for Tier 1.
- `check_model(model, el_a, el_b, flags)`: the agent instruction's §4 rules
  as flags.
  - `MLIP_TRAINING_COVERAGE` (WARNING): no configurations of this interface
    in the training set, so the model is extrapolating where h_K is decided.
    CRITICAL if an element is missing.
  - `MLIP_FOUNDATION` (CAUTION): a universal model; screening only, softens
    at high temperature (melt-quench check).
  - `MLIP_UNGATED` (WARNING): phonon DOS, elastic constants and bulk k not
    all passed; production is not to be quoted.
  - `MLIP_NEEDS_GPU` (WARNING): MACE, DeePMD and NequIP/Allegro run inside
    LAMMPS on CUDA GPUs in practice; an Apple GPU cannot. SNAP and ACE run
    on CPUs (the Mac build has ML-SNAP, ML-IAP, ML-PACE).

**`scripts/prepare_mlip.py`** writes the campaign's base Si/Ge cell (r00)
with a given model, so a Tier-2 h_K is directly comparable with the Tersoff
483 ± 20; it prints every flag first and stops on a CRITICAL one (e.g. the
Ge SNAP offered for Si/Ge). `examples/mlip/sige_model_template.yaml` lists
what a real model's description must say.

**End-to-end check with a real MLIP** (the shipped Ge SNAP on a
mass-mismatch "light Ge"/Ge cell, 2,048 atoms, serial): relax, piston,
equilibration, eHEX-free Langevin production all ran to `OPENKAPITZA_DONE`;
the measurement then refused the cell as too short to fit (5 bins a side),
as it should. Cost: 4.5×10³ atom-steps per core-second, about 100× Tersoff.

**A costing bug this exposed.** `estimate_cost` keyed on the pair style and
fell back to the Stillinger–Weber rate for any style it did not know, so an
MLIP deck (`snap`, `pace`, `mliap`, ...) was costed 100–200× too cheap and
escaped the "not a laptop job" warning. Fixed: MLIP styles cost as `mlip`
(SNAP at its measured rate) and are subject to the local-run warning. The
base Si/Ge cell (35k atoms, 0.75 Mstep) on 5 cores: 4.6 h with Tersoff,
~460 h with SNAP, ~1,000 h at the generic MLIP rate on CPU, which is why
the GPU route is the real one.

**Next, when a model exists:** run the gate against references (the elastic
part exists as `scripts/measure_potential_elastic.py`; phonon DOS and bulk
k scripts are still to write), record it in the model file, then the
r00-comparable run and the length axis on a GPU.

## 37. Phonon part of the potential gate (7 Nov 2026)

**What.** `md/phonon_dos.py` and `scripts/measure_potential_phonons.py`:
the third leg of the instruction's gate (§4: phonon DOS, elastic constants,
bulk k), for any potential, classical or machine-learned. A 512-atom
crystal is relaxed to the potential's own lattice constant, equilibrated at
300 K and run NVE for 10 ps with velocities dumped every 4 fs. The DOS is
their power spectrum (Hann window, summed over atoms and directions). The
gate compares two features with measurements: the optical peak (highest
strong maximum) with the zone-centre Raman frequency, within 5 %, and the
TA peak (strongest maximum below a third of the band top) with the
neutron-derived DOS, within 10 %. About 15 s per crystal, serial.

**First results** (300 K):

| potential | optical (THz) | vs ref | TA (THz) | vs ref | gate |
|---|---|---|---|---|---|
| SiCGe.tersoff, Si(D) | 15.4 | −1.3 % (15.6) | 4.6 | +2 % (4.5) | pass |
| SiCGe.tersoff, Ge | 9.2 | +2.2 % (9.0) | 3.2 | **+33 %** (2.4) | **fail** |
| Si.sw (Stillinger–Weber) | 16.8 | **+7.7 %** | 4.6 | +2 % | **fail** |

- The SW optical band sits too high, the familiar SW defect.
- Tersoff Ge places its TA peak a third too high, so Ge's acoustic band is
  stiffer than real Ge. That shifts it toward Si's and should **raise** the
  Si/Ge overlap, and hence h_K. It points the same way as the −4 % strain
  (§22) and the elastic-constant inversion (P1-5): three reasons the Tersoff
  Si/Ge value reads high.
- The spectra are noisy (one 10 ps run, 512 atoms), but two more seeds per
  crystal moved the peaks by at most 0.3 THz (Ge optical 8.9–9.2, Si optical
  15.3–15.4; TA unchanged), well inside the tolerances and far from the 33 %
  Ge TA error. For a model gate, still use several seeds.

## 38. Weekend set, first result: Langevin 0.1 ps, and the tally measured (7 Nov 2026)

**arb_langevin_d0.1** (LJ ×1, 1 GPa, Langevin 0.1 ps, 2 ns production):
**h = 65.9 ± 3.4 MW/m²K**, bit-for-bit the earlier `lj1_p1_langevin` run
(same deck apart from the tally, same seed, same machine: a deterministic
replay, not an independent sample). Same flags: hot and cold reservoir
fluxes 2.29 and 2.52 GW/m² (9.6 % apart), per-frame jumps 33.5–39.2 K
without a significant trend.

**The interface tally works, and better than §28 predicted.** Over 2 ns
in steady state it gives q = **2.45 ± 0.10 GW/m²** (block error over 8
frames) on both faces, against the reservoirs' mean 2.40: agreement within
2 %, ±4 % precision. §28's "±40–60 % over 1 ns" was extrapolated from a
4 ps smoke run that had not reached steady state, and is withdrawn. So:
- the Langevin flux is right (the 9.6 % hot/cold mismatch averages out);
- the 1.6× Langevin/HEX difference at this cell is therefore in the
  **temperature jump** each drive produces, not in a mis-measured flux;
- the tally is a usable arbiter of q for pairwise-coupled interfaces after
  all. The eHEX and HEX runs carry it too.

**arb_langevin_d0.5** (same cell, damping 0.5 ps): **h = 65.4 ± 2.4**,
ratio to 0.1 ps 0.99 ± 0.06. Tally 2.36 ± 0.07 GW/m² against the
reservoirs' 2.39 (agree within 1 %). **The Langevin damping time does not
move h_K at this cell** (P1-17 for the non-bonded cell: answered), so the
1.6× gap to HEX is not a short-damping artefact. Left: eHEX and HEX on the
same cell, both with the tally (running next).

**Operational lesson.** The queue only advances when the agent polls
(`jobs` or `watch`); after `submit` nothing was polling, and the Mac sat
idle from 13:25. Run `watch` after a multi-job `submit`.

## 39. The local queue moves by itself (7 Nov 2026)

**Symptom.** The first weekend job finished at 13:25; the next did not
start until 13:40, when `watch` was typed. The queue advanced only when
something polled, and after `submit` nothing did.

**Fix.**
- A finishing local job's wrapper polls the folder itself: the EXIT trap
  writes `job.done`, then runs `python -m openkapitza.agent.jobs refresh
  DIR` in the background (same interpreter; output to `DIR/queue.log`). That
  diagnoses the finished job, resubmits it if the machine killed it, and
  starts the next queued one.
- Two processes can now poll at once (that background refresh and an open
  agent), so every book operation runs under a folder lock (`.jobs.lock`,
  `fcntl`) and starts from the state on disk, not the copy in memory; two
  polls can no longer both start the same queued job.
- An unattended poll does not report: its events (finished, failed with the
  diagnosis, resubmitted) are kept in `jobs.json` and returned first by the
  next `jobs`/`watch`, which also measures finished runs then. Without this
  the agent would never have seen a job that finished between its polls.

**Verify** (`tests/test_jobs.py`, TestSelfAdvancingQueue): two jobs
submitted with one slot, nobody polling; the second starts and ends on its
own; the next poll reports both, once. `OPENKAPITZA_NO_QUEUE_CHAIN=1`
switches the chaining off (used by the other job tests, where a background
poll would race the temporary folder's cleanup). Jobs submitted before this
change keep their old wrappers; the running weekend queue still needs
`watch`.

## 40. The potential gate in one command (7 Nov 2026)

**What.** `scripts/gate_potential.py`: elastic constants (§3 gate,
`md/elastic.py`), phonons (§37) and, with `--with-k`, bulk k (hours; reported,
not passed or failed, since classical k below θ_D has no clean pass line),
for a Tier-1 set (`--set sicge`) or a Tier-2 model YAML per element
(`--model`, `md/mlip.cubic_spec_for`). `--write` sets the model's `gate:`
block (pass only if every element passes) and keeps the numbers in
`gate_detail:`; `md/mlip.check_model` then reads it before a run.

**SiCGe.tersoff fails on both sides** (30 s for both crystals):
- Si(D): elastic FAIL (C11 −14.0 %, C12 +18.0 %, C44 −13.3 %); phonons pass.
- Ge: elastic pass (C11 +7.8 %, C12 −8.1 %); phonons FAIL (TA +33 %).
The agent's Si/Ge route caveat now says this (planner `MD_ROUTES`).

**The shipped Ge SNAP (Zuo et al. 2020) through the Tier-2 path** (`--quick`,
216 atoms, 7 min serial): a0 +2.0 %, C11 −21 %, C12 −16 %, C44 −19 %; optical
peak 6.5 THz (−28 %), TA 1.83 THz (−24 %): **fails**, and the verdicts were
written into the model file as designed. The direction (too soft, lattice
too large) is that of its PBE training data, but −28 % on the optical peak
is more than PBE softening usually gives, so a full-length phonon run should
confirm it before the potential is blamed; the quick run is a plumbing
check.

## 41. Weekend set: all 12 results (9 Nov 2026)

Table: `python3 scripts/analyze_weekend.py` (data `docs/figures/data/weekend.json`,
figure `weekend-*.png`). Errors 1σ; a difference is called beyond 2σ.

**A. Which drive (LJ ×1, 1 GPa).**

| run | h_K | q (GW/m²) | tally q | jump ΔT |
|---|---|---|---|---|
| Langevin 0.1 ps | 65.9 ± 3.4 | 2.40 | 2.45 ± 0.10 | 36.4 K |
| Langevin 0.5 ps | 65.4 ± 2.4 | 2.39 | 2.36 ± 0.07 | 36.5 K |
| eHEX | 38.0 ± 0.9 | 0.94 | 0.88 ± 0.09 | 24.8 K |
| HEX | 40.7 ± 1.8 | 0.94 | 0.95 ± 0.05 | 23.2 K |

- eHEX = HEX (1.07 ± 0.05): HEX's drift is not the issue.
- Damping does not matter (§38).
- Every flux is confirmed by the tally, so all four runs measure h_K
  correctly *for their own drive*. Langevin/imposed = 0.58 ± 0.03.
- **But the drives were not matched:** the Langevin runs carried 2.5× the
  flux and a 36 K jump against ~24 K. For a weak, anharmonic (van der Waals)
  contact, h_K can rise with the jump: the hot face runs hotter and couples
  more strongly. So this may be a **drive-amplitude** effect, not a method
  difference. *Decisive next run:* imposed flux at 2.4 GW/m² (or Langevin
  with a 15 K drive) on the same cell. If h follows q, report h_K(ΔT) for
  weak contacts and use small drives; if not, the method itself differs.

**B. Strain (bonded, 16 nm).** Ge rescaled to a_Si: **525.7 ± 33.8**, against
r00 (−4 % strain) 483 ± 20: ratio 1.09 ± 0.08, no significant change.
**Removing the misfit strain does not lower h_K**, so strain is not why our
Si/Ge value sits above the literature range (§22's leading hypothesis is
not supported). Caveat: rescaling raises Ge's frequencies by ~4 %, which
could offset a strain-removal decrease; the incoherent cell (§34, cluster)
is the clean test. The remaining suspects are the potential's Ge phonons
(TA +33 %, §37) and Si elastic constants (§40).

**C. Langevin damping (bonded).** 0.1 ps 483 ± 20; 0.5 ps 512 ± 23 (same);
**1.0 ps 387 ± 17 (−20 %, 4.1σ)**, with the reservoirs carrying 20 % less
flux at the same 23.5 K jump. One run each; with a weak thermostat the
2 nm reservoirs no longer hold their set temperatures, so 1 ps is past
where this geometry is reliable. 0.1–0.5 ps is a plateau; keep 0.1 ps.
A replicate at 1.0 ps (other seed) before generalising.

**D. The He anomaly: solved, it is the mass.** eHEX, full monolayer, 1 GPa:

| run | h_K | D_xy (m²/s) | in-plane MSD in 1 ns |
|---|---|---|---|
| Ar layer | 28.5 ± 2.2 | 2.8 × 10⁻¹² | 1.3 Å² (an adsorbed solid) |
| He layer | **89.9 ± 7.2** | 4.6 × 10⁻⁹ | 1,446 Å² (a 2-D fluid) |
| He's LJ, Ar's mass | 32.0 ± 1.5 | 1.0 × 10⁻⁹ | 332 Å² (still fluid) |

- He/Ar = 3.15 ± 0.35; He(mass 40)/He = 0.36 ± 0.03. Giving He argon's mass
  brings h_K down to argon's level **while the layer stays fluid**, so it is
  the atom's lightness, not the layer's mobility, that carries the heat.
- The ratios follow √(m_Ar/m_He) = 3.16 and its inverse: the energy a
  light atom shuttles between the faces scales with its thermal speed
  (∝ m^-½), as in gas-kinetic conduction.
- So the He result is physical within classical MD. Classical treatment of
  He at 300 K is adequate (thermal wavelength 0.2σ, §26). Real He layers at
  contacts are rarely this dense, but the trend (light gas conducts better
  per atom) is the same one that makes He the best gap gas in the continuum
  model.

**D, completed (9 Nov, 13:40): the direct Si–Ge tail is the second part.**
With the Si–Ge LJ switched off, so that heat must pass through the gas:

| run | h_K | change | D_xy (m²/s) |
|---|---|---|---|
| He layer, no Si–Ge LJ | 54.8 ± 2.0 | 0.61 ± 0.05 of He (−7.3σ) | 1.5 × 10⁻⁸ |
| Ar layer, no Si–Ge LJ | 21.0 ± 0.7 | 0.74 ± 0.06 of Ar (−4.3σ) | 2.6 × 10⁻¹² |

- The direct solid–solid attraction across the layer carries a real share:
  ≈ 35 ± 8 MW/m²K of He's 90, ≈ 7.5 ± 2.3 of Ar's 28.5 (differences; the
  two paths are not strictly additive). He's share is larger because the He
  layer is thinner, so the faces sit closer (candidate 2, partly confirmed).
- Through the gas alone, **He/Ar = 2.61 ± 0.13**, still far above 1 and
  below √(m_Ar/m_He) = 3.16. So the full 3.15 is mostly the mass, with He's
  larger direct-tail share adding the rest. The mass result stands
  (He with Ar's mass ≈ Ar).
- Caveat: removing the LJ also changes the layer. The He layer becomes 3×
  more mobile (D_xy 4.6 → 15 × 10⁻⁹) and the faces are no longer pulled
  together, so "no direct" is not purely "minus one path".
- **For the model:** a gas-layer h_K from MD is gas transport plus a direct
  solid–solid term that falls with layer thickness. Both should be
  reported. A He-filled package gains over Ar on both counts.

All 12 weekend runs are measured; figure `weekend-*.png` is complete.


## 42. The rented-machine set: one folder, smoke-run before paying (9 Nov 2026)

**Context.** No university cluster: the CPU jobs still needed run on one
rented machine (AWS c7a.48xlarge, 192 Zen 4 cores, spot ≈ $2.8/h), and the
GPU work starts on a free Colab T4. A failure discovered on the rented
machine costs money and a day, so every deck is run to the end beforehand.

**The set** (`scripts/prepare_cloud.py`, 14 jobs, written with the current
code: stage checkpoints, the tally where the cell has one):

| group | jobs | question |
|---|---|---|
| heavy | sial_pp, sial_ttm, sicu_pp (MEAM); sige_incoherent (25:24, ~330k atoms); r07_rerun (64 nm per side, steady 400 ps) | P1-6/P1-14 die pairs; P1-16 the clean strain test; P1-3 the length axis (§24: 100 ps steady was too short) |
| followup | arb_hex_q2.4, arb_ehex_q2.4 (imposed 2.4 GW/m²), arb_langevin_dT27 (27 K drive) | §41 A: does h_K follow the drive amplitude? The imposed runs now carry the Langevin flux; the Langevin run gets the imposed runs' jump |
| followup | sige_damp1.0_s2 | §41 C: the 1.0 ps damping drop, other seed |
| disorder | mix2, mix4, mix8, step4_p2, step8_p1 | S-9 intermixed and stepped Si/Ge (§30, §33) |

Estimated 10.5 h on 4 slots × 48 ranks (Si/Cu sets it), ≈ 2,000 core-hours
at the cost model's rates; the smoke run on the machine replaces this with a
measured speed (`--core-rate`).

**Four things that would have gone wrong on the day, fixed before it:**
1. *Side-by-side MPI runs on the same cores.* Each `mpirun` binds its ranks
   starting from core 0, so four 48-rank jobs would share 48 cores and run
   4× slower. With `slots > 1` the launcher gets `--bind-to none`
   (`run_smoke.py --parallel` too).
2. *A spot stop leaves "running" jobs that never finish.* After a restart the
   recorded pids are dead or, worse, reused by other processes, so a job
   could show as running for ever. Launch now records the boot id; a pid
   from another boot is dead, diagnosed "the machine restarted"
   (infrastructure) and resumed from its checkpoint automatically.
3. *`resubmit all` after a stop would have re-run finished jobs and
   duplicated running ones* (resubmit bypassed both checks). A group
   resubmit (`all`, a prefix) now restarts only jobs that died; a named job
   still re-runs on request.
4. *`set -o pipefail` with `lmp -h | grep -q`*: grep exits at the first
   match, lmp gets SIGPIPE, the pipeline fails, so the setup script would
   rebuild LAMMPS every time or report a missing package (seen in the
   end-to-end test of `cloud_setup.sh` here). The help text is read whole.
   The Mac script had the same pattern in its package check.

**Smoke test here** (full CPU package set, serial; every stage cut to a few
hundred steps; `scripts/run_smoke.py` checks exit 0, OPENKAPITZA_DONE, no
ERROR, no lost atoms, finite temperatures, both stage checkpoints, and that
`measure_kapitza` reads the output): **14/14 pass.** Light decks ~75 s each; r07 377 s, Si/Al 857 and 854 s,
Si/Cu 1,219 s, incoherent Si/Ge 581 s (serial). A fifth would-be failure was
the checker itself: on 10 of the 14, `measure_kapitza` read the files and
then rejected a temperature jump of the wrong sign, as it should after 400
steps that are nowhere near a steady state. The first version counted that as a
failure, which would have stopped `cloud_setup.sh` on the rented machine with
10 false FAILs. Physics rejections are now accepted in a smoke run; a
measurement that cannot read the files still fails. Serial speed here was
1.48× the cost model's per-core rates; the figure that matters is the one
measured on the machine.

**GPU (Colab).** `notebooks/colab_mlip_gpu.ipynb`: KOKKOS-CUDA + ML-IAP +
PYTHON build cached on Drive; MACE-MP-0 small converted with
`mace_create_lammps_model --format=mliap` on the GPU (the MACE docs require
the target architecture); a bulk-Si energy check; the r00 Si/Ge deck
smoke-run with `-k on g 1 -sf kk -pk kokkos newton on neigh half`; Tersoff/kk
on the same cell for comparison. Written without a GPU to test on: each
cell checks its own result. MACE-MP-0 is a foundation model with no Si/Ge
interface in its training set and is ungated (check_model flags both), so the
run tests plumbing and speed only.

## 43. The Mac light set: drive amplitude, damping replicate, disordered interfaces (13 Nov 2026)

Nine jobs from the cloud set (§42) run on the M3 Pro instead (5 ranks, one at
a time, 1.4–3.2 h each; the cost model's 4.6–9 h was ~3× pessimistic for
this machine). All exited 0 and measured cleanly; data in
`docs/figures/data/light_set.json` (measured with `analyze_weekend.measure`).

**A. The Langevin/imposed-flux gap is not a drive-amplitude effect.** Same
LJ ×1, 1 GPa cell as §41:

| drive | q (GW/m²) | jump (K) | h_K | same drive at the §41 amplitude |
|---|---|---|---|---|
| eHEX | 2.27 | 62 | 36.7 ± 0.6 | 38.0 ± 0.9 at 0.94 (ratio 0.97 ± 0.03) |
| HEX | 2.27 | 56 | 40.7 ± 0.5 | 40.7 ± 1.8 at 0.94 (1.00 ± 0.05) |
| Langevin 0.1 ps, 27 K drive | 1.69 | 25 | 67.9 ± 5.6 | 65.9 ± 3.4 at 40 K (1.03 ± 0.10) |

The imposed runs now carry more than the Langevin flux, and the Langevin run
now has the imposed runs' original jump; each method gives the same h_K as
before, and the tally confirms each run's own flux (2.27/2.25/1.70). The
1.7× gap is a property of the methods on this cell, not of how hard they
drive it. (The Langevin run again carries NEMD_FLUX_INCONSISTENT and, at the
smaller drive, NEMD_UNEQUILIBRATED; neither changes the conclusion.)
**Open (S-5):** which absolute level is right. Candidates: the two drives
leave different non-equilibrium phonon populations next to the interface,
so the "jump" they extrapolate differs. Arbitration needs a method that
does not depend on a drive: equilibrium Green–Kubo on this cell, or both
drives at two or three column lengths (the gap should shrink with length if
it is a reservoir-proximity effect).

**C. The 1.0 ps damping drop is replicated.** Second seed 423.1 ± 24.7
(first 386.5 ± 17.0; the seeds agree, 1.2σ). Combined 398 ± 14, i.e.
0.82 ± 0.05 of 0.1 ps (−3.9σ), with 0.5 ps (512 ± 23) on the 0.1 ps value.
So the plateau ends between 0.5 and 1.0 ps on this 16 nm cell: the weakly
coupled reservoirs no longer pin their temperatures (flux 9.1–9.5 against
12 GW/m²). **Kept: 0.1 ps** (P1-17 closed).

**S-9. Disorder raises Si/Ge h_K** (r00 cell, abrupt 483 ± 20; single seed
each, and seed scatter on this cell is ~±5 %, about the quoted errors):

| interface | thickness | h_K | ratio to abrupt |
|---|---|---|---|
| graded, 2 layers | 0.27 nm | 564.8 ± 34.7 | 1.17 ± 0.09 (1.9σ) |
| graded, 4 layers | 0.54 nm | 599.9 ± 20.2 | **1.24 ± 0.07 (3.6σ)** |
| graded, 8 layers | 1.09 nm | 522.9 ± 22.1 | 1.08 ± 0.06 (1.3σ) |
| steps 0.54 nm high, 1.09 nm terraces | | 562.5 ± 23.4 | 1.16 ± 0.07 (2.4σ) |
| steps 1.09 nm high, 2.17 nm terraces | | 592.4 ± 34.4 | 1.23 ± 0.09 (2.6σ) |

- **Grading:** up then down, with the maximum at 4 mixed layers (mix8 below
  mix4 by 2.6σ). That is the shape Song & Chen report from AGF (maximum
  conductance at 4 mixed layers, §30) and the sign Tian, Esfarjani & Chen
  report (mixing can raise transmission). Hahn et al. (AEMD, Tersoff) find
  R almost unchanged at 0.5 nm and higher by 16 % at 1 nm; our 1 nm value is
  still above abrupt. Their alloy layer is random, ours a linear grade; the
  direction at 1 nm is a real difference, not explained here.
- **Steps:** both raise h_K by about a fifth. Both square waves have the same
  area factor, 1 + height/terrace = 1.5, so the gain is well below the
  real-area increase: per real area the stepped interface conducts less
  than the flat one. h_K is quoted per projected area (§33), which is what
  the contact model uses.
- **For the model:** an abrupt, perfect Si/Ge interface is the low end of the
  MD range, not a typical one. A grown interface (graded over a few layers,
  stepped) would be expected 10–25 % higher in classical Tersoff MD. Both
  are on the −4 % strained cell; §41 showed strain does not move h_K, so no
  repeat on the rescaled potential is needed.

**Cloud set:** these nine are removed from `prepare_cloud.py`'s default
(`--all` brings them back); the rented machine runs the five heavy jobs, and
the wall-time estimate is unchanged (Si/Cu, ~10.5 h, sets it).

## 44. A drive-free check of the non-bonded contact (S-5, 13 Nov 2026)

**Question.** On the LJ ×1, 1 GPa contact, Langevin reservoirs read h_K ≈ 66
and imposed flux (HEX, eHEX) ≈ 37–41, whatever the drive amplitude (§41,
§43). Which level is right?

**Method.** The same cell with no drive: the equilibrium slab-energy
fluctuation method (§11, §23; `md/emd_kapitza.py`). The deck is the NEMD deck
up to the end of equilibration: same structure, LJ contact, 1 GPa piston
relaxation, then the load removed and the walls frozen in place, so NVE
conserves the slab energies' sum. Then 20 ns of NVE. Slabs of 2 and 4 nm per
side (`scripts/prepare_drive_check.py`; 6,656 and 10,496 atoms; ~8 and ~13 h
on the M3 Pro). Expected τ = C_r/(A h) ≈ 40–70 ps on the 2 nm cell, so the
series spans ~300–500 τ (2 nm) and ~150–250 τ (4 nm). The interface
dominates the decay by a wide margin: 1/h ≈ 2×10⁻⁸ m²K/W against a slab's
L/k of ~10⁻¹⁰, unlike the bonded Si/Ge cell, where they were comparable and
the decay split in two (§17).

**What it can decide** (`scripts/analyze_drive_check.py`):
- *Bound:* a correctly measured NEMD conductance is at least the
  equilibrium one. If EMD reads near 60, the imposed-flux runs read low.
- *Expectation, not a bound:* on a low-transmission contact the
  non-equilibrium correction is small, so NEMD/EMD should be near 1. If EMD
  reads near 40, the imposed-flux level is favoured; Langevin at 1.7× is
  then allowed by the bound but disfavoured.
- *Slab length:* an interface time scales with slab length, so h must agree
  between 2 and 4 nm; if not, the check is inconclusive.

**Fit choice, found on synthetic data.** A two-exponential fit to a clean
single decay invents a fast component (85–98 % slow weight) and inflates the
block error about 4× (±10 against ±2.5–4 MW/m²K at 600 τ). The analysis
therefore uses one exponential unless the two-timescale rule of §17 holds
(times ≥ 10× apart, each ≥ 15 % of the variance). On synthetic series with
h = 40, the single fit recovers 39–43 (±6–10 %), enough to separate 40 from 66.

**Smoke-tested here:** both decks run to OPENKAPITZA_EMD_DONE (full CPU
package set) and `read_emd` reads the output.

## 45. The non-bonded contact faces were still reconstructing (14 Nov 2026)

**Found in the drive-free check (§44).** The 2 nm equilibrium run conserved
the two slabs' total energy to ±0.5 eV over 20 ns, yet their temperature
rose from 297 to ~380 K in the first 2 ns and then held. Energy stored in
the structure turned into heat.

**Cause: the contact faces reconstruct.** The van der Waals contact is
built from bare, bulk-terminated (100) faces. In `relaxed.data` (after the
50 ps relaxation) only **22 % (Si face) and 20 % (Ge face)** of the top-layer
atoms have a neighbour closer than 2.8 Å (a dimer); the face against the
frozen wall, the bulk-terminated reference, has 0 %
(`scripts/check_faces.py`). The remaining ~80 % pair up over nanoseconds.
Energy check: a +83 K rise in 4,480 mobile atoms is ~92 eV of potential
energy released, ≈ 4.9 eV/nm² of contact, ≈ 0.9 eV per new dimer (about
100 of them), the size of a (2×1) dimer bond in Tersoff. Unverified on the
final structure (not dumped), but the start state and the energy agree.

**It was in the driven runs too.** Mean temperature over the 1 ns production
on the LJ ×1, 1 GPa cell, which no thermostat holds:

| run | rise |
|---|---|
| HEX (0.94 and 2.27 GW/m²) | +13 and +7 K |
| eHEX (0.94 and 2.27) | +6 and +1 K |
| He layer, eHEX | +10 K |
| Langevin runs | none (the reservoirs remove it) |
| bonded Si/Ge (r00 family) | none (no free faces) |

The equilibrium run implies ≈ 0.4 GW/m² released near the plane during its
first 2 ns; arb_ehex's rise ≈ 0.27 GW/m², i.e. 10–30 % of the imposed flux,
on an interface whose structure changes while it is measured.

**What it does and does not explain.**
- It probably does **not** explain the 1.7× Langevin/imposed gap: a heat
  source of fixed size biases h by a fraction that falls as the flux
  rises, and the imposed runs read the same at 0.94 and 2.27 GW/m² (§43).
- It does mean every non-bonded value so far (the contact sweep §26, the
  gas layers §35/§41, the drive comparison §41/§43) was measured on faces
  20–100 % reconstructed and changing. Whether h moves once the faces
  are settled is untested.
- The 2 nm equilibrium run after the warm-up (4–20 ns) reads
  **36.8 ± 4.9 MW/m²K** with one exponential, near the imposed-flux level,
  but at ~380 K, with a decay that a two-exponential fit splits, and with
  halves of 34.4 and 43.7: suggestive only.

**The fix: a face anneal** (`NEMDSpec.anneal_K`, `anneal_ps`,
`anneal_cool_ps`). Before the normal relaxation run, the cell runs at
anneal_K for anneal_ps and cools to T over anneal_cool_ps, under the same
barostat and 1 GPa piston, so the box, the wall position and everything
after are set on settled faces. Steps are whole multiples of the relaxation
stage, so its averaging windows stay aligned.

**Plan.**
1. Calibrate (`prepare_drive_check.py --calibrate`, ~3 h on the M3 Pro):
   anneals of 300 ps at 500 K and at 700 K, each followed by 1 ns of NVE.
   Pass: both faces ≥ 90 % dimerised and NVE drift < 2 K/ns
   (`analyze_drive_check.py --calibrate`).
2. On the anneal that passes (`--anneal-K T`, ~26 h): the 2 nm equilibrium
   run at 300 K, plus HEX and Langevin on the same annealed cell. That
   answers both whether the method gap survives and whether the non-bonded
   h moves.
3. If h moves, the non-bonded sweep and the gas-layer runs are re-run with
   the anneal.

The 4 nm equilibrium run (§44) was stopped: it went through the same
warm-up.

**Calibration (14 Nov, M3 Pro, 45 min each): both anneals stop the heating.**

| anneal (300 ps, then 100 ps cool, 1 GPa) | faces dimerised (A / B) | 1 ns NVE at 300 K | total E |
|---|---|---|---|
| none (§44) | 22 % / 20 % | +40 K/ns (297 → 380 K in 2 ns) | |
| 500 K | 78 % / 83 % | 301.1 → 301.0 K (−0.1 K/ns) | −18,311.9 eV |
| **700 K** | **83 % / 86 %** | 300.4 → 300.3 K (−0.1 K/ns) | −18,317.5 eV |

- The face count first used a ±0.6 Å layer, which misses the lower atom of a
  buckled (tilted, ~0.7 Å) dimer and read 49–81 %. It now uses ±1.0 Å, still
  short of the second layer (a/4 = 1.36 Å down, whose bonds to the top layer
  would count as false dimers). The unannealed faces read the same either
  way (22/20 %): they were genuinely unreconstructed.
- The heat test decides; a face of this incommensurate cell does not reach
  100 %. The pass rule is now NVE drift < 2 K/ns and both faces ≥ 75 %
  (it was ≥ 90 %, a guess, measured with the thin layer).
- **700 K chosen:** same heat result, ~5.6 eV lower energy, the more
  settled faces. The main set (`--anneal-K 700`) is running.

## 46. Annealed faces: the drive question is settled (S-5; runs 15–16 Nov, analysed 18 Dec 2026)

**The runs.** The main set of §45, plan step 2, on the LJ ×1, 1 GPa contact
with both faces annealed at 700 K for 300 ps (`~/ok_jobs/drive_annealed`,
M3 Pro, np = 5): HEX at 0.94 GW/m² and Langevin 0.1 ps, each with the
interface tally, and the 2 nm equilibrium run for 20 ns. All three finished
(15 Nov 05:27, 15 Nov 17:40, 16 Nov 03:27) and were not analysed until now.
`scripts/analyze_drive_check.py` now measures any `nemd_*` job in the same
folder and uses those values for the ratios instead of the §41/§43 table.
Results: `docs/figures/data/drive_annealed.json`.

**The faces stayed settled.** 83–89 % / 84–86 % dimerised (A / B) in every
`relaxed.data`. The equilibrium run drifted **+0.02 K/ns over 20 ns**
(300.3 → 300.6 K), against +40 K/ns unannealed. Neither driven run moved
its mean temperature.

| | unannealed (§41, §43) | **annealed** |
|---|---|---|
| HEX, 0.94 GW/m² | 40.7 ± 0.5 | **43.7 ± 1.4** (tally 42.7, flux 0.92 vs 0.94 GW/m²) |
| Langevin 0.1 ps | 66.4 ± 2.4 | **72.7 ± 2.5** (tally 73.7, flux 2.68 vs 2.64 GW/m²) |
| EMD, 2 nm, one exponential | 36.8 ± 4.9 (warm, 4–20 ns only) | **41.0 ± 3.0** (354 τ, τ = 56.5 ps) |
| Langevin / HEX | 1.63 | 1.66 |

h in MW/m²K. EMD halves: 41.8 ± 9.2 and 40.6 ± 4.8; quarters 34–48, all
within their errors. The two-exponential fit splits off a 6.6 ps part with
13 % of the variance, below the §17 rule (≥ 15 % each), so one exponential is
quoted.

**Verdict.**
- **NEMD/EMD: HEX 1.07 ± 0.09, Langevin 1.77 ± 0.14.** Both satisfy the
  bound (NEMD ≥ EMD). On a contact that conducts ~10× less than the bonded
  interface the non-equilibrium correction should be small, so the
  imposed-flux level is the one the equilibrium run supports, and Langevin
  0.1 ps reads ~1.7× high here. EMD_SHORT (354 τ < 500) means the EMD value,
  if anything, reads 5–10 % high, which strengthens this.
- The tally confirms each drive's own flux to 1–2 %, so the gap is in the
  jump each drive sets up, not in the flux it reports (as §38 found).
- **For non-bonded and gas-layer contacts, imposed flux (HEX/eHEX) is the
  drive for absolute h.** This replaces the §26 rule "HEX is not a validated
  drive for absolute h". Langevin stays the default for bonded interfaces,
  where the campaign, the damping axis (§43) and the literature comparison
  were all made with it.
- **Annealing moved h by +7 % (HEX) and +9 % (Langevin)**, each ~2σ, the
  same in both drives. The §26 sweep and the gas-layer values (§35, §41) were
  measured unannealed: their trends stand, and their absolute values are
  treated as ~5–10 % low (stated, not re-run; plan step 3 of §45 is not
  triggered by a shift this size).

**Not done.** The 4 nm slab-length check was stopped in §45 and not re-run on
the annealed cell. The 2 nm halves agree, the drift is clean and one decay
carries the variance, so it is listed as a confirmation, not a blocker.

## 47. Metal/metal faces: the electronic estimate replaces the phonon DMM (S-4, 18 Dec 2026)

**What was wrong.** Every bare joint took its interface term from the Debye
(phonon) DMM, metal/metal pairs included: Ni 200/Ni 200, SS 304, Al 6061. The
flag then read "a Debye-DMM placeholder ... run the Phase-1 NEMD calculation",
and on a smooth Al 6061 pair the planner recommended MD (the phonon DMM's
factor-2.5 band moved h by ~14 %). Across a metal/metal face the heat is
carried by electrons (§23): phonon MD is the wrong tool and the recommendation
could not be acted on.

**Now** (`md/electron_dmm.py`, `interface_conductance`): when both sides carry
an `electron:` entry in `materials.yaml`, the face uses
- the electronic DMM of Gundrum, Cahill & Averback (PRB 72, 245426, 2005),
  h = Z_a Z_b / (4 (Z_a + Z_b)), Z = γ T v_F, when both sides have
  free-electron data (γ per volume from Kittel Table 6.3 over the molar
  volume; v_F from Kittel Table 6.1);
- otherwise (transition metals, alloys: Ni 200, SS 304) the lowest measured
  class, **2 GW/m²K**, because the free-electron model over-predicts Al/Ni by
  ~5× (Li & Feser, arXiv:2311.11220: 1.7–2.6 measured vs 11.3).

Factor-2 band either way; flag `KAPITZA_ELECTRONIC` (INFO), which states the
measured 1.7–21 GW/m²K range and that oxide films are not included. The
planner says "not needed: metal/metal contact, electrons carry the heat" for
these pairs whatever the share. Metal/semiconductor faces (Si/Al, Si/Cu) keep
the phonon DMM and the MD routes, with the electron–phonon band of §7.

| pair, 300 K | h_K (GW/m²K) | measured |
|---|---|---|
| Al/Cu | 7.4 (EDMM) | ~4 (Gundrum); 7–21, likely 8.5–8.8 (Li & Feser) |
| Al/Al | 10.3 | grain boundary, no measured target |
| Cu/Cu | 5.8 | — |
| Ni 200, SS 304, Al/Ni | 2.0 (measured class) | Al/Ni 1.7–2.6 |

h is linear in T, as Gundrum measured. Inputs: Al γ = 1.35 mJ/mol K² over
9.96 cm³/mol = 135 J/m³K², v_F 2.03×10⁶ m/s; Cu 0.695 / 7.09 = 98 J/m³K²,
1.57×10⁶ m/s; Al 6061 takes pure-Al values (alloying scatters electrons but
barely changes γ or v_F).

**Effect on the benchmark: none.** 207 points, geometric mean 1.030, spread
1.13, unchanged, because the interface term is ≤ 1 % of these joints'
resistance either way. The change is in what the package says and plans.
Tests: `tests/test_electron_dmm.py` (range, formula, linear T, fallback,
metal/semiconductor untouched); the agent test that expected MD for a smooth
Al 6061 joint now expects "not needed".

## 48. Papers supplied 18 Dec 2026: four items closed, two re-scoped

Seven PDFs: Mahammed et al. (HEFAT 2010), Milanez's thesis (UFSC 2003), Mikic
(1974), Bahrami, Yovanovich & Marotta (2006), Liao et al. (PRL 2015), Asheghi
et al. (2002), Marmier et al. (1997). Notes in `docs/papers.yaml`.

**P0-10 unloading: closed.** Milanez's thesis tabulates every point of the
six tests his paper only plots (App. 3; 184 points, `unloading_milanez.csv`).
On the 58 first-unloading points, model started from its own first-loading
point at each test's P_max:

| model | all 58 | P ≥ 400 kPa (19) |
|---|---|---|
| Mikic, fully Gaussian | 1.05×, 25 % RMS | 1.02×, 12 % |
| truncated Gaussian | 1.29×, 46 % | 1.04×, 13 % |

The truncated version over-predicts deep unloading by 1.3–1.5×, as the paper
said qualitatively; the existing caution below 400 kPa now quotes it.
Anchoring the model at the measured P_max point instead changes little
(1.04× / 1.26×), so the error is in the unloading shape, not the start.

**P0-2 Cu/Al in air: closed.** Mahammed et al. give raw temperatures for
brass/Al (G1) and Al/Al (G2) flats in air at 1 atm, with σ, m, out-of-flatness
(5–40 µm on 25 mm faces) and bulk hardness (`mahammed_air.csv`). Their Eq. 58
reproduces their quoted resistances (0.2661 → 0.0744 K/W, 0.45 → 0.3145 K/W).
Hardness from Sridhar & Yovanovich's correlation on the bulk Brinell value, as
they did; brass and their Al enter with their own k, E, ν.

| model | pred/meas |
|---|---|
| CMY + air gap + macro constriction (P0-9) | 0.87–1.26 on 8 points, 1.06×, 14 % RMS; first G1 point 1.97× |
| same, vacuum | 0.37–0.92 (air carries 30–60 %) |
| same, no flatness | 3.1–6.5× |

The first G1 point (1071 N) reads 3× the resistance of the next load, a jump
the model does not have; it is kept and reported, not dropped. This is the
first check of the air path on a crowned metal joint, and the macro
constriction is what makes it work.

**P0-13 doped Si: closed.** Liao et al.'s Fig. 4 (300 K, first principles)
digitised at 300 dpi: undoped 145.8 W/mK; n-type 144.5 / 138.0 / 122.0 / 91.3,
p-type 140.6 / 124.5 / 102.7 / 79.3 at 10¹⁸ / 10¹⁹ / 10²⁰ / 10²¹ cm⁻³. The
ratio now scales Si's k in `build_joint` (`doping_a_cm3`, new
`doping_type_a` n/p; unstated → p-type with the n-type value as the band), and
`DOPED_SI_CONDUCTIVITY` reports what was applied. **Bug found on the way:**
the agent asked for `doping_a/b_cm3` but never passed them to `build_joint`,
so the old flag could not fire from a session; fixed and tested. Asheghi et
al. (3 µm films) were not used for the bulk correction: at 300 K their
boundary scattering is mixed in.

**P5-4 N₂ on Cu: input sourced.** Marmier et al.: measured isosteric heat of
the N₂ monolayer on Cu(110) 88 ± 4 meV; their LJ model gives 86 meV for one
molecule and ~32 meV of lateral energy. Calibration target 86 meV (range
56–92) is in `PHYSISORPTION_MEV`. The MD accommodation run itself remains
(laptop, short).

**P0-4 elastic branch: stays open, re-scoped.** Bahrami et al. 2006 apply
Mikic's plasticity index to every polymer specimen in the Marotta–Fletcher
and Fuller–Marotta sets: γ = 0.17–1.78, plastic or transitional. Polymer/metal
joints are therefore *not* the elastic test this item assumed, and Fuller &
Marotta (not supplied) would not supply one either. Their data are in figures
only. An elastic check needs hard, smooth pairs (polished ceramics, Si/Si).

**Mikic 1974 confirms the elastic branch at source:** prefactor 1.55, exponent
0.94 (Eq. 23), A_elastic = A_plastic/2, and γ = H/(E′ tan θ) with elastic above
3 and plastic below 1/3, exactly the constants in `contact/cmy.py` and
`contact/regime.py`.

## 49. Blank & Weber 2019 supplement: the Cu/Si target (P1-6, 18 Dec 2026)

Supplied: the Supplementary Information of Blank & Weber, J. Appl. Phys. 125,
095302 (2019). Table S2 holds their own room-temperature TDTR on Si and on
sapphire for 12 metals (Ag, Al, Au, Cu, Cr, Ir, Mo, Ni, Pd, Pt, Ta, W), next to
literature values and Debye and sine-type DMM. All 24 rows are now project rows
(`BLA19-*`) in `tests/benchmarks/kapitza_measured.csv` and
`openkapitza/data/itr_measured.csv`, so `md/measured.py` has a Cu/Si reference
for the first time.

| Pair | Measured (MW/m²K) | Our Debye DMM | Ratio |
|---|---|---|---|
| Cu/Si | 269 | 201 | 0.75 |
| Al/Si | 363 | 321 | 0.88 |
| Cu/sapphire | 175 | — | — |
| Al/sapphire | 160 | — | — |

**Caveats, stated rather than resolved:**
- S2 does not say which Si preparation its "TBC Si" column is. The main text
  tested HF-cleaned and RF-etched Si and says RF-etched is always lower for
  abrupt interfaces; S2's footnote drops literature on O-plasma-cleaned Si for
  having an oxide. The column is taken as HF-cleaned (oxide-free), marked
  "inferred" in the rows.
- Temperature is room temperature; 300 K assumed. Film thickness is not given.
- Al/Si 363 agrees with Minnich et al. (360) but is 1.9× Hopkins' best 193
  (BOE-stripped). The measured Al/Si range is genuinely wide (clean 35–380 in
  the full table); our Debye DMM sits inside it, not above it as the Hopkins-only
  comparison suggested. The DMM stays a placeholder, not a bound.
- Table S1's column labels for transverse and longitudinal sound speed are
  swapped (Al lists 6360 as "transverse"). Not used.

P1-6 now has measured targets for both die pairs: Al/Si (Hopkins; Blank &
Weber) and Cu/Si 269. Converged MEAM runs remain on the cloud batch.

## 50. Cloud batch results: Si/Cu, Si/Al (± TTM), incoherent Si/Ge, 64 nm Si/Ge (24–25 Dec 2026)

Ran on one AWS c7a.48xlarge (on-demand, Ohio; 4 slots × 48 ranks): the four
heavy jobs from `scripts/prepare_cloud.py` plus the r07 re-run. Wall time about
23 h, cost about $230: the machine ran at 0.67× the cost model, which the dry run
had already shown. Re-measured from the copied files with `md/measure.py`
(all frames, block error). Every value is a single run, and convergence is
untested.

| Job | h_K (MW/m²K) | Measured | Verdict |
|---|---|---|---|
| `sicu_pp` Cu/Si, MEAM, phonons | **237 ± 9** (late half 220 ± 8) | 269 (BLA19) | 0.82–0.88×; **not at steady state** |
| `sial_pp` Al/Si, MEAM, phonons | **471 ± 18** | 158–193 (HOP10), 363 (BLA19) | steady state plausible |
| `sial_ttm` Al/Si, MEAM + TTM | **476 ± 25** | same | same as phonon-only |
| `sige_incoherent` Si/Ge 25:24, Tersoff | **487 ± 5** | 236–244 (CHE21) | ~2× |
| `r07_rerun` Si/Ge 64 nm, Tersoff | **593 ± 30** | same | relax unsettled |

**Cu/Si.** This is the first MD value that lands near a measurement. The run was
still drifting, though. Hot-reservoir power rose 32 ± 8 % across the averaging
window, and the temperature jump rose 18 ± 5 % across the production frames
(22.5 → 27.8 K). h_K was therefore still falling. The last four frames give
220 ± 8, and the converged value is probably at or below that. A longer
production run (≥ 2 ns) is needed before quoting a number. Interface
restructuring (Cu–Si intermixing under MEAM) is the first suspect and has not
been checked.

**Al/Si: electrons change nothing measurable.** TTM 476 ± 25 against
phonon-only 471 ± 18 is a difference of +1 ± 7 %. This is consistent with the
small end of the published e–ph penalty (−4 to −23 %, KB §24), and the series
band (−25 %, P1-14) is too pessimistic for this MEAM cell. MEAM Al/Si reads 2.5×
Hopkins' oxide-free TDTR but only 1.3× Blank & Weber's 363. The measured spread
is wider than the MD error.

**Si/Ge: misfit and strain are ruled out.** The relaxed 25:24 interface is fully
bonded: 2.3 % (Si side) and 3.8 % (Ge side) of interface-plane atoms are not
4-coordinated (2.75 Å cutoff), against 0.8 % in the bulk. There is no
disordered layer and no open misfit network. All three cells agree: coherent
483 ± 20, rescaled-Ge 526 ± 34 and incoherent 487 ± 5. The 2× gap to Cheng
2021 is the potential (Tersoff transmission), or a real interface that is
rougher or more intermixed than the abrupt MD one, not the cell construction.

**Length trend (Tersoff Si/Ge):** 483 (16 nm), 518 (32 nm), 593 ± 30 (64 nm).
It is still rising with length, the opposite of converging toward the measurement.
The 64 nm value carries NEMD_RELAX_UNSETTLED (the piston wall moved −0.82 Å
after the relaxation), so it is low confidence. (28 Dec: a second seed gives
547 ± 15; the mean is 570 ± 25 and the rise is 2.6σ, see §59.)

## 51. Temperature dependence of Tersoff Si/Ge, 300–400 K (S-11, 25 Dec 2026)

Ran on Aria's Mac (M3 Pro, 5 MPI ranks, about 1.4 h each) from
`scripts/prepare_temperature.py`. The cell is the 16 nm base rung, 35k atoms;
only the thermostat and reservoir temperatures change. Measured with
`md/measure.py`. No run carries a steady-state or health warning above
severity 1.

| T (K) | h_K (MW/m²K) |
|---|---|
| 300 (base rung r00) | 483 ± 20 |
| 350 | 463 ± 16 |
| 400, seed 1 | 461 ± 30 |
| 400, seed 2 | 502 ± 26 |
| 400, mean of seeds | 482 ± 21 |

The two 400 K seeds differ by 41 (1.0σ combined), so seed-to-seed scatter is
about the size of the quoted block error. The block error is honest here.

**Result:** h_K is flat from 300 to 400 K within ±5 %. Classical Tersoff MD
already includes full anharmonicity and equipartition, and inelastic channels
do not grow enough over this range to show. The 2× excess over Cheng 2021 is
therefore not a temperature artefact, and service temperatures up to 400 K
need no temperature correction in the MD term beyond the quantum bracket
below θ_D (KB §31), which narrows as T rises.

## 52. Surface-spectrum slope model: the stylus-equivalent (σ, m) (P0-12, 26 Dec 2026)

**Problem.** CMY's constants were fitted to (σ, m) read off stylus traces.
For a self-affine surface the profile PSD falls as q^-(1+2H), so σ is set by
the longest wavelengths an instrument keeps and the rms slope by the shortest
(Persson et al. 2010, KB §24; Jacobs, Junge & Pastewka 2017, Eq. 8). The slope
"of a surface" therefore has no value without a bandwidth. An AFM slope fed to
CMY over-predicts h_c by the ratio of slopes, which is easily 3–100×.

**Model** (`contact/psd.py`):
1. Form the profile (line-scan) PSD from a line profile, from a height map (rows,
   plus columns when square), or from a table (`psd_from_table`, which also takes
   the Jacobs 2017 convention: 2π times ours), or use a parametric self-affine
   spectrum (`self_affine_psd`).
2. Choose the stylus band from ISO 4288 Table 1 (λ_c from Ra) and ISO 3274
   Table 1 (λ_s = 2.5 µm up to λ_c = 0.8 mm, then 8 and 25 µm). Ra is computed in
   the band itself, iterated to a fixed point.
3. Weight the PSD by the ISO 16610-21 Gaussian filters (amplitude 50 % at λ_c and
   at λ_s, power weight squared) and integrate: σ² = 2∫w C dq and
   slope_rms² = 2∫w q² C dq. Then m = √(2/π)·slope_rms, the mean absolute slope
   for Gaussian slopes.
4. Where the band reaches past the data: above q_max, a power law fitted to the
   last decade below 2π/λ_s (this also gives H); below q_min, a flat spectrum.
   The flat low end makes σ (and m) a **lower bound**, so h_c is too high in
   proportion. A second pass continues the first decade's power law instead
   (no roll-off, exponent clamped to the self-affine range) and is reported as
   the upper bound (`m_upper`, `sigma_upper`). Data that never reach λ_s
   (≥ 95 % of the slope extrapolated) are CRITICAL: no number is usable.
   The share of each moment that comes from outside the data is reported.
   SLOPE_FROM_PSD is INFO below 20 %, CAUTION from 20 %, WARNING from 50 %.

**Use.** Call `build_joint(topography_a=<file or ProfilePSD>, ...)`. In the
agent, it is the `topography_a/_b` question, asked when that side's slope is left
blank. Explicit numbers win. **The recommended split for AFM data is σ from a
stylus trace (typed in) and m from the AFM spectrum**, because an AFM scan
(10–100 µm) cannot see the waviness that sets σ in a 0.08–0.8 mm band. Files
read: two columns (x, z), one column (z, with `topography_dx_um`), a matrix
(height map, e.g. a Gwyddion text export), or `.npy`.

**Checks** (`tests/test_psd.py`, synthetic random-phase surfaces with H = 0.8,
0.5 µm rms):

| Data | m vs band truth | σ vs band truth |
|---|---|---|
| stylus-like trace, 4 mm at 0.5 µm | within 5 % (0.1 % in the dev run) | within 8 % |
| AFM-like scan, 40 µm at 20 nm | within 15 % (raw AFM slope 2.5× high) | low (flagged lower bound) |
| coarse trace, 4 µm pitch (above λ_s) | within 20 %, H recovered ±0.1 | — |

A polished-Si case (σ = 50 nm over the full spectrum, H = 0.85, AFM 10 µm at
20 nm) gives a stylus-equivalent m = 0.035 against a band truth of 0.036, while
the raw AFM slope is **8× higher**. This is the error the model removes.

**Not modelled:** the tip's own mechanical filtering (a 2 µm tip follows
wavelengths down to about 2π√(R h_rms), below 2.5 µm for sub-micron roughness;
Jacobs 2017 Eq. 16), AFM tip-convolution artefacts, non-Gaussian slope
distributions, and anisotropic finishes (turned or lapped lay). For a lay,
measure across it, as stylus practice does.

**Real-data check (26 Dec): polished UNCD on Si** (Gujrati et al., Surf. Topogr.
Metrol. Prop. 9, 014003 (2021); data doi:10.57703/ce-wcqj3, CC BY 4.0; copied to
`~/ok_jobs/topography/puncd_wcqj3` on the Mac, not in the repo). The surface was
measured with a KLA Alpha-Step IQ stylus (5 µm tip; 0.5–5 mm traces at 0.1 µm),
a Dimension V AFM (100 nm–5 µm maps, 512²) and a TEM. **Reference:** the eight
stylus traces through the ISO band (Ra ≈ 0.7 nm → λ_c = 0.08 mm, λ_s = 2.5 µm)
give m = 0.00064–0.00103, 0.00066 pooled from the 5 mm traces, with
σ = 0.86 nm. **Prediction from the AFM maps alone:**

| AFM scan | stylus-equivalent m (lower – upper) | ÷ stylus | raw AFM m ÷ stylus |
|---|---|---|---|
| 5 µm, tip 19 | 0.00076 – 0.00096 | 1.15–1.45 | 39× |
| 5 µm, tip 20 | 0.00076 – 0.00091 | 1.16–1.38 | 43× |
| 5 µm, tip 18 | 0.00191 – 0.00288 | 2.9–4.4 | 54× |
| ≤ 1 µm (8 maps) | not usable | — | flagged CRITICAL |

The model turns a 40–55× slope error into 1.15–1.45× on two of three 5 µm maps
and about 3× on the third, which reads higher everywhere (another spot, or
tip wear). Scans shorter than the 2.5 µm cutoff cannot see the band, and the
code now says so (CRITICAL) instead of returning a number. The upper bound
(power-law continuation below the data, no roll-off) brackets nothing better
than the flat lower bound here. The lower bound is the default and stays so.
**Caveat on the reference:** the stylus PSD in the band is flat to rising
(fitted H < 0), so at 0.9 nm rms the Alpha-Step is near its noise floor, and
Gujrati et al. note a stylus artefact on this sample. The true band slope may
be below 0.00066, which would make the AFM predictions read slightly higher
still.

**Second check: as-grown UNCD** (same paper; data doi:10.57703/ce-8sc7t, CC BY 4.0;
`~/ok_jobs/topography/uncd_8sc7t`). It is 8× rougher (σ ≈ 7 nm in the band), so
the stylus is well above its floor. **Reference:** 20 stylus traces (0.3–10 mm
at 0.1 µm) through the ISO band (λ_c = 0.08 mm) give m = 0.0061–0.0074,
median 0.0065 for traces ≥ 1 mm. Trace length barely matters, as it should.

| AFM map | stylus-equivalent m (lower – upper) | ÷ stylus | raw AFM m ÷ stylus |
|---|---|---|---|
| 50 µm | 0.0067 | **1.03** | 12× |
| 25 µm | 0.0068 | **1.05** | 13× |
| 10 µm | 0.0076 – 0.0078 | **1.17–1.21** | 20× |
| 5 µm | 0.0085 – 0.0114 | **1.31–1.76** | 34× |

The model recovers the stylus slope within 5 % from AFM maps ≥ 25 µm, and the
error grows smoothly as the scan shrinks toward λ_s, as the extrapolated share
(0 → 57 %) and the flag severity say. Across both surfaces, **use AFM maps of
at least 10–25 µm; 5 µm maps give a usable bracket; maps under 2.5 µm give
nothing.**

**Third and fourth checks: NCD and MCD** (same paper; doi:10.57703/ce-cjy6s and
ce-mz7z5; `~/ok_jobs/topography/{ncd_cjy6s,mcd_mz7z5}`). These are rougher
again (σ 56 and 72 nm, Ra in the 0.25 mm λ_c class). Only 5 µm AFM maps exist.
Six stylus traces each give m = 0.041–0.045 (NCD) and 0.050–0.054 (MCD).

| Surface | σ (band) | 5 µm AFM, model ÷ stylus (lower bound) | raw AFM ÷ stylus |
|---|---|---|---|
| polished UNCD | 0.9 nm | 1.15, 1.16, 2.9 | 39–54× |
| UNCD | 7 nm | 1.31 (25/50 µm maps: 1.05/1.03) | 34× |
| NCD | 56 nm | 1.06, 1.38, 1.50 | 8–10× |
| MCD | 72 nm | 1.08, 1.08, 1.39 | 6–8× |

**Across four surfaces and 13 maps of ≥ 5 µm: the lower bound (the default `m`)
lands at 1.03–1.50× the stylus slope in 12 of 13 maps (one outlier at 2.9×),
against 6–54× for the raw AFM slope.** It errs high, never low, because a 5 µm
map leaves about 55 % of the band's slope² to the flat extension. The upper
bound (no roll-off) is 3–5× high on these films and is a loose ceiling only.
Practical rule: quote `m` from maps ≥ 25 µm as within ~5 %; from 5–10 µm maps,
as 1.0–1.5× high.

**Wider check, 26 Dec: eight more contact.engineering datasets** (all CC BY or
CC0; copied to `~/ok_jobs/topography/ce-*`). Five had a usable stylus reference
plus maps. Ratios are the model slope ÷ the median stylus-band slope.

| Dataset | Surface, σ in band | Maps | Model ÷ stylus | Raw ÷ stylus |
|---|---|---|---|---|
| ce-whc88 | e-beam sinusoids on Si, 3.8 nm | AFM 20 µm ×3 | **1.15–1.16** | 18–22× |
| ce-juks5 (A54) | smooth CrN, 7 nm (stylus spread 2.5×) | optical 96/288 µm | **1.10–1.12** | 5–12× |
| | | AFM 5 µm / 20 µm | 1.41 / 2.94 | 16–30× |
| ce-n79yw (C53) | smooth CrN, 17 nm | confocal 283 µm ×2 | **1.57–1.64** | 15× |
| | | AFM 10 µm ×10 (two instruments) | **0.11–3.6** (8 of 10 at 0.1–0.45) | 3.5–200× |
| ce-zduxj (T23) | rough CrN, 1.1 µm | AFM 10/25/50 µm | 0.24 / 0.61 / 0.84 (upper 0.59 / 1.02 / 1.18) | 0.8–0.9× |
| ce-y2cwn, ce-c8qsu | binder-jet Inconel 625, 15–16 µm | WLI 10× (472 µm) ×6 | **1.38–2.44** | 70–90× |
| | | WLI 50× (95 µm) ×6 | 2.1–4.3 | 260–410× |

Not usable: ce-bkdm3 (its "profilometry" reference is a Keyence confocal map),
ce-rptba (SEM cross-sections only), and AFM-only or optical-only sets (ce-nc8r6,
brkvb, nx6qs, yx68s, 2t94p, 66ke3, v36zj, gk6rh, 9mvps, c3dby).

**What the wider set says, stated plainly:**
1. **The correction is always in the right direction and large.** The raw slope
   misses by 4–400×; the model brings every map except one AFM set to within
   0.25–4.3×, most within 1.1–1.8×.
2. **Clean, well-sampled maps of ≥ 20 µm work: 1.10–1.64×** (sinusoids, optical
   on CrN, 10× WLI on Inconel, the diamond films).
3. **AFM data quality dominates when it is poor.** On C53, eight of ten 10 µm
   AFM maps under-predict (0.1–0.45×) while the confocal maps of the same
   sample give 1.6×. The likely cause is processing (line-by-line flattening
   or plane fits remove the long-wavelength power the band needs) or drift.
   On A54 a single 20 µm map reads 2.9×. The model cannot detect this from one
   map. **Two or more maps, preferably from two instruments, should be required
   before a slope is trusted**, and their spread reported.
4. **Rough surfaces with a long roll-off (T23, σ 1.1 µm) are under-predicted by
   AFM maps:** the flat lower bound is 0.24–0.84× and the upper bound 0.6–1.2×,
   so the truth sits near the upper bound at 25–50 µm. For σ above ~0.5 µm the
   band (λ_c = 0.8 mm) is far longer than any AFM scan, and an optical or stylus
   measurement is needed anyway.
5. **High-magnification WLI on very rough metal (Inconel, σ 15 µm) over-predicts
   2–4×**, probably from optical spikes and dropouts at steep porous walls. The
   10× maps are 1.4–2.4×.

**Multi-map rule, built 26 Dec (`stylus_equivalent_multi`).** Each side can take
several maps. They go through one band; maps with ≥ 95 % of the slope
extrapolated are dropped; the median-slope map is used and the half-range is
added to the uncertainty. One map raises CAUTION; a spread > 2× raises WARNING.
On the real sets: C53's ten AFM maps 0.40× ± 1.7 with a 32× spread (WARNING),
C53 confocal 1.57× (1.0× spread), A54 optical 1.10×, sinusoid AFM 1.16×.

The honest summary is that the model removes the instrument-bandwidth error,
which is the large and systematic part. It does not remove instrument and
processing artefacts, which leave a factor of about 1.5–3 on typical data.

Still untested: an engineering metal finish (ground, lapped, bead-
blasted) with σ in the 0.1–1 µm CMY range, where the band is 0.8 mm wide. The
Surface-Topography Challenge CrN set (Pradhan et al., Tribol. Lett. 73, 110
(2025)) is the next candidate.

## 53. Elastic branch checked against an exact elastic contact solver (P0-4, 26 Dec 2026)

**Why a numerical reference.** Measured thermal contact data in the elastic
regime on hard, smooth pairs are scarce. The searches of 7 Nov, 18 Dec and
26 Dec found none tabulated: Garcia-Poulin & Bahrami 2019 (polished AlN and
Al₂O₃ on SS304) are plastic on the steel side (γ 0.19–0.22) and give the data only
in figures; Bahrami, Yovanovich & Culham 2005 and Milanez et al. 2003 are
metals near the elastic–plastic boundary; Mikic & Rohsenow 1966 (MIT HTL
TR-041) is plastic. For purely elastic half-spaces, however, the conductance
follows exactly from the mechanics (Barber, Proc. R. Soc. A 459, 2003):
h_c = (k_s/E*)·(−dp/dū). So an exact elastic contact solution is a reference
for Mikic's correlation on any surface.

**Solver** (`contact/bem.py`): periodic FFT boundary elements, Polonsky–Keer
constrained conjugate gradient (Wear 231, 1999), stiffness by a centred
difference of the mean gap. Checks (`tests/test_bem.py`): Westergaard wavy
contact width exact to one pixel; h_c changes < 0.3 % from 256² to 1024² for
the same surface at 8 px per shortest wavelength; h_c ∝ k_s/E*.

**Synthetic Gaussian self-affine surfaces** (512², λ_s = 8 px, 4 seeds each,
p/(E*·∇h_rms) = 10⁻³–3×10⁻², real area 0.3–7 %). Ratio is BEM h_c ÷ Mikic h_c
with σ and m (mean absolute profile slope) taken from the same map:

| H | q_r/q_L | BEM ÷ Mikic over the four loads | area ÷ Mikic group |
|---|---|---|---|
| 0.5 | 2 | 0.63, 0.65, 0.74, 0.83 | 0.88–0.93 |
| 0.5 | 8 | 0.95, 0.88, 0.83, 0.83 | 0.96–1.11 |
| 0.8 | 2 | 0.85, 0.59, 0.68, 0.77 | 0.86–0.89 |
| 0.8 | 8 | 0.96, 0.90, 0.83, 0.83 | 0.94–1.07 |

Mikic over-predicts by 5–40 % (typically ~20 %), and the BEM load exponent
is close to 1 where Mikic has 0.94. Its real-area group √2P/(mE′) is within
15 % of the BEM area. The scatter (±0.1 at the lightest load) is from the few
contacts in one map.

**Measured maps** (AFM maps from KB §52, plane-fitted, mirrored to periodic,
≤ 512²; the 2× coarser grid changes the ratio by < 0.05 except as noted):

| Map | σ, m | skew | BEM ÷ Mikic | area ÷ group |
|---|---|---|---|---|
| UNCD 10 µm | 14 nm, 0.117 | +0.55 | 0.63–0.65 | 1.05–1.13 |
| UNCD 25 µm | 12 nm, 0.069 | +0.57 | 0.58 | 1.04–1.12 |
| NCD 5 µm | 106 nm, 0.43 | +0.32 | 0.72–0.82 | 0.96–1.02 |
| MCD 5 µm | 116 nm, 0.38 | +0.21 | 0.90–1.01 | 1.13–1.21 |
| polished UNCD 5 µm | 1.9 nm, 0.023 | −0.75 | 1.13–1.21 | 3.4–4.1 |
| polished UNCD 5 µm | 12 nm, 0.028 | −0.67 (max 1.5 σ) | 2.0–3.5 (coarse 2.2–3.9) | 2.3–3.0 |

Optical maps (CrN, Inconel) were not used: their height spikes (kurtosis
> 600) stall the solver and would need despiking first.

**Conclusions.**
1. On Gaussian and as-grown (positively skewed) surfaces Mikic's elastic
   correlation is within 0.58–1.0× of the exact elastic result: it
   over-predicts h_c by up to 1.7×, typically 1.2×. That bias is now stated with the
   elastic branch.
2. On polished surfaces (negative skew, peaks truncated at 1.5–3 σ) it
   **under-predicts by 1.1–3.5×**, and the real area by 2–4×. This is the
   elastic version of the truncated-Gaussian effect (P0-7, KB 8.1): with no
   tall-asperity tail, load spreads over many plateaus. For polished hard pairs,
   the Mikic number is a lower bound.
3. This is a check of the correlation against exact elastic mechanics, not
   against a thermal measurement: the half-space model, the composite-surface
   reduction and the absence of adhesion are shared by both. A measured
   elastic data set (polished ceramics or Si/Si in vacuum) is still wanted.

### 53.1 Measured check: Si₃N₄ on Si₃N₄ in vacuum (Aikawa & Winer 1994)

The first measured hard-pair data set (Wear 177, 25–32; supplied by Aria,
digitised from Figs. 3–4 into `tests/benchmarks/si3n4_aikawa1994.csv`).
Sintered Si₃N₄ disks, 25.4 mm, vacuum, 360–370 K, 0.1–11 MPa, first loading.
E′ = 164.5 GPa, H = 14.7 GPa (bulk Vickers), k = 28 W/mK. Combined m from the
paper's profile moments m₂ (10 mm stylus traces). σ is uncertain: the paper's
m₀ gives 1.6–5× the σ that its Rₐ implies (Rₐ/0.8), so both are used.

| Pairs | ψ = E′m/H | regime | measured ÷ CMY | measured ÷ Mikic | log-log slope |
|---|---|---|---|---|---|
| A, B, C semi-fine (σ 0.38–0.78 µm, m 0.11–0.12) | 1.26–1.38 | transition (both) | 1.16–1.42 (Rₐ σ), 1.73–2.05 (m₀ σ) | 0.78–0.94 (Rₐ σ), 1.17–1.48 (m₀ σ) | 0.67–0.84 |
| D fine (σ 0.018–0.094 µm, m 0.013) | 0.15 | elastic | 0.57 (Rₐ), 3.1 (m₀) | **0.05 (Rₐ), 0.26 (m₀)** | 1.22 |

(geometric means over each set's points.)

**Semi-fine:** the measurements lie between the two branches the tool reports
in the transition band, nearer Mikic. With the Rₐ-based σ, Mikic is 1.06–1.28×
high, the same bias as against the elastic BEM (§53).

**Fine (the elastic case):** the flat-face Mikic prediction is 4–20× too high,
and h rises as P^1.22. Slopes above 1 are the signature of a macro-contact
that grows with load. The paper gives no flatness, but a combined flatness of
1.1 µm (fitted; typical of a lapped 25 mm disk) in this package's macro model
(Bahrami 2004) brings Mikic plus R_L within 1.8× rms of every point (CMY plus
R_L with 0.6 µm: 1.4×). For σ ~ 10–100 nm, conforming flats would need a
flatness within 0.05–3 µm, which few real faces meet. **Change:** with no
flatness given and combined σ < 0.1 µm, `FLATNESS_ASSUMED` is now a WARNING
saying h_c is an upper bound (`contact/macro.py`, `SMOOTH_SIGMA`).

**Limits of this check.** It uses one paper, digitised from figures. The
semi-fine set is in the transition band, not purely elastic. The fine set is
elastic, but its result depends on a flatness the paper does not report. The
authors attribute some irreversibility to a soft surface oxide. A hard-pair set
that reports flatness is still wanted.

## 54. Spikes and multi-instrument stitching (D-2, D-1, 26 Dec 2026)

**Despiking (`contact/psd.despike`).** A point is a spike when it departs
from its local median (5 px, then 9 px) by more than 6 robust standard
deviations of those departures and by more than 3 robust height spreads.
The second test keeps the steep walls of rough surfaces. NaN dropouts are
filled with the local median. Line profiles with gaps are now interpolated
instead of joined end to end, which used to shift the pitch. Numpy only.

On the real maps (KB §52), the fraction replaced was 0.01–0.05 % on the
Inconel 10× maps and the AFM maps, 0.4–2.5 % on the Inconel 50× maps (mostly
dropouts), and 0.6–0.7 % on the CrN A54 optical maps (kurtosis 635–830).
The slope changed only on A54 (1.12 → 0.39× and 1.10 → 0.70× the stylus value)
and on one C53 AFM map (1.30 → 0.47×). The Inconel 50× over-prediction (2–4×)
is not caused by spikes.

The A54 case shows the limit. PVD CrN carries droplets (macroparticles) that
a stylus also rides over, so the "spikes" may be real, and the near-perfect
1.1× agreement before despiking suggests they are. **Default behaviour:**
maps are kept as measured. The despiked spectrum is computed alongside, and
when the two slopes differ by more than 20 % the tool reports both
(CAUTION) and widens the uncertainty to span them. `clean=True` removes the
spikes and `clean=False` skips the check.

**Stitching (`contact/psd.stitch_psds`).** Each spectrum is cut to its
reliable window: from its first retained bin up to half its Nyquist
wavenumber. The windows are merged on a log grid, and where they overlap log C
is averaged with weights that fall to near zero at each window's edges. The
median power ratio between instruments in an overlap is reported, and above
3× it is a WARNING. Builder: `topography_combine="stitch"`. Agent:
`topography_combine`, and `path@dx_um` gives each file its own pixel size.

Real sets. Ratios are the model value ÷ the stylus band value:

| Surface | instruments | best single m (σ) | stitched m (σ) | overlap mismatch |
|---|---|---|---|---|
| UNCD | AFM 10/25/50 µm | 1.01 (0.85) | 1.04 (0.86) | 1.4× INFO |
| A54 CrN | optical 288/96 µm + AFM 20/5 µm | 1.12 (0.99) | 0.92 (0.90) | 6.6× WARNING |
| C53 CrN | confocal 283 µm + AFM 10 µm | 1.64 (0.82) | 1.09 (0.74) | 16.9× WARNING |
| Si sinusoid | optical 5×/10× + AFM 20 µm | 0.57–1.15 (0.36–0.64) | 0.74 (0.51) | 4.0× WARNING |
| Inconel 625 | WLI 10× + 50× | 1.75 (0.50) | 1.90 (0.53) | 4.0× WARNING |

Synthetic check (`tests/test_psd.py::Stitch`): a 4 mm "optical" profile and a
40 µm "AFM" scan of one surface, stitched, give the band m and σ within 15 %
with < 5 % extrapolated, while the AFM alone extrapolates > 30 % of σ².

**What it does and does not do.** Stitching removes the extrapolation and the
need to pick an instrument. It cannot make inconsistent instruments agree.
On four of the five real sets the instruments disagree by 4–17× in their
overlap, and the tool now says so instead of quietly using one of them.

## 55. Elastic conductance from a measured map (D-3, 26 Dec 2026)

**What it does.** `build_joint(contact_map_a=..., contact_map_b=...)` (agent
field `contact_map`, `path@pixel_um`) takes a 2-D height map of one side, or
of both. Two maps are resampled onto one grid and summed into the composite
surface; one map is treated as one rough side against a flat. The map is
despiked (§54), cropped square, block-averaged to ≤ 160 px, plane-levelled and
mirrored to periodic. If the joint's elastic branch is used, the exact elastic
contact (§53) is solved on the map at the joint's P/E*. The ratio of that
result to Mikic on the same map's σ and m is a **shape factor**. The elastic
branch then uses Mikic with the user's (stylus-equivalent) σ and m times that
factor. The real-area fraction is corrected the same way. So the map supplies
the surface's shape, and its σ and m do not replace the stylus band values.

**Guards.** If fewer than 100 pixels of the map touch at the working load,
the map is not used and Mikic alone is kept (CAUTION). A factor outside
0.67–1.5 is a CAUTION. Plastic joints ignore the map (INFO). The factor is
cached per map and reused within ±30 % of P/E*, so the uncertainty sampling
does not re-solve: a joint run with a map takes about 1 s instead of 0.5 s.
Grid check: 160 px gives 1.398 against 1.412 at 256 px on a synthetic map.

**Factors on the real maps** at p/(E*·∇h_rms) = 3×10⁻³, 10⁻², 3×10⁻²:

| Map | factor | contact px |
|---|---|---|
| UNCD AFM 25 µm | 0.56, 0.58, 0.64 | 151–1412 |
| polished UNCD AFM 5 µm (two) | 3.9, 2.2, 1.4 / 1.2, 1.1, 1.5 | 413–3318 |
| NCD AFM 5 µm | 0.84, 0.72, 0.74 | 136–1195 |
| CrN A54 optical 288 µm (0.58 % despiked) | 0.78, 0.81, 1.06 | 364–4018 |
| CrN C53 confocal 283 µm | 0.19, 0.34, 0.80 | 69–2715 |
| Si sinusoid AFM 20 µm | 1.04, 0.79, 0.83 | 180–1500 |
| Inconel WLI 10× 472 µm | 0.34, 0.28, 0.57 | 169–2195 |

The optical maps, which stalled the solver before despiking (§53), now solve
in 5–25 s. At light load the correction depends strongly on the surface:
0.2× for C53 and 3.9× for one polished UNCD map. For those surfaces a map is
worth giving.

## 56. Water and hydrocarbon films at the contact (S-7 / D-4, 26 Dec 2026)

Surfaces assembled in air carry adsorbed water and adventitious
hydrocarbons, typically 0.3–1 nm. `structure/contamination.py` puts such a
film between the two solids of the non-bonded column (§26: one Tersoff per
side, so no bond forms across) and writes the NEMD job;
`scripts/prepare_contamination.py` writes the sweep.

**Force fields (published, nothing fitted here).**

- Water: SPC/E (Berendsen et al. 1987), rigid by SHAKE. Electrostatics by
  damped shifted force (Fennell & Gezelter 2006, α = 0.2 Å⁻¹, 12 Å),
  because z is non-periodic and Ewald would need a slab correction.
  `coulomb="cut"` falls back to a plain cut-off when LAMMPS lacks EXTRA-PAIR.
- Alkane: TraPPE-UA (Martin & Siepmann 1998), n-decane by default, with
  harmonic bonds at 1.54 Å in place of fixed lengths, the TraPPE angle and
  the OPLS-form torsion. United atoms: no C–H modes, which sit far above the
  0–15 THz solid phonons that carry the heat.
- Solid–film: UFF for the solid, Lorentz–Berthelot mixing, H without LJ.
  The solid is uncharged, so water feels it only through LJ: this is a
  **bare, weakly wetting face**. An OH-terminated (hydrophilic) oxide face,
  where water bonds strongly and h is higher, is not modelled.

**Cell.** Atom types 1 = A, 2 = B, 3–4 = film (O/H or CH₃/CH₂). The gap
is the solid–film LJ distance on each face plus the film thickness. Water
sits on a lattice at liquid density (fill 1.00, ρ = 1.00 g/cm³ for 3, 6
and 10 Å); decane chains lie flat (ρ 0.72–0.76 g/cm³). The deck minimises
the as-built film before SHAKE switches on, then runs the usual relax /
equilibrate / steady / production stages. The film's MSD is written to
`gas_msd.dat`, so a frozen film shows up.

**Faces start dimerised (added 27 Dec).** The first version put the film on
bulk-terminated (100) faces. Those pair up over nanoseconds and release
~5 eV/nm² as heat while h is measured (§45: +40 K/ns in a dry cell with no
thermostat). In the full-size decks they were still 0–5 % paired after the
shortened relaxation. The 700 K anneal of §45 would boil the film, so
`dimerize_face` builds the (2×1) pairs into the start structure
(`FilmSpec.dimerized`, default on). The dry reference for comparison is
therefore the annealed contact of §46 (43.7 ± 1.4 MW/m²K, HEX, 1 GPa); the
dry sweep of §26 was unannealed and reads about 7 % low. Checked in LAMMPS
on a 13–15 k atom cell (4 ps relaxation): built-in pairs stay 100 % on both
faces (water held and at 1 GPa, decane), while bare faces under water had
already gone from 0 to 17 % (Si) and 8 % (Ge). After equilibration the
paired water cell sat 177 eV lower than the bare one, 4.7 eV/nm² of contact
face: the heat §45 estimated (4.9), now not released during the run.

**Smoke test (container, serial LAMMPS stable, 4.4–4.7 k atoms, short
stages).** Both decks run to `OPENKAPITZA_DONE` with no error. The water
film moves like a liquid (MSD ≈ 1.8 Å² per axis in 2 ps); decane is
slower (0.4–0.6 Å²). Cost per step against a dry non-bonded cell of the
same size: decane 1.0×, water 1.6–2× (Coulomb pairs out to 12 Å).
LAMMPS warns "manybody potential with bonds… and special_bond
exclusions": harmless here, since the Tersoff atoms carry no bonds.

**Sweep (written, not run).** Same Si/Ge column and imposed-flux drive as
the non-bonded sweep, so the dry LJ contacts there (lj1_p0, lj1_p1) are the
reference: water 3, 6 and 10 Å with the gap held, water 6 Å under 1 GPa
(confined, since the film cannot escape sideways in a periodic cell), and
decane 6 Å. Expected cost on the M3 Pro: about 2× a dry case for water
(3–6 h each), 1× for decane, so 15–25 h for the five.

**What is not covered.** Dissociative adsorption and surface hydroxyls
(needs ReaxFF or an MLIP, as S-8), capillary necks between asperities
(a continuum effect for the gap model), and polar organics (flux residue).

## 57. Native oxide on aluminium at the contact (S-8 / D-5, 26 Dec 2026)

Aluminium in air grows 2–4 nm of amorphous oxide within minutes, so a
pressed Al joint touches oxide to oxide at every spot.
`structure/oxide.py` builds that column, `scripts/prepare_oxide.py` writes
the sweep.

**Charges (rebuilt 27 Dec 2026).** The first decks solved the charges every
50 steps with the solver's default damping. Both were wrong, and neither
shows in a run that merely ends cleanly. Checked by NVE total energy:

- *Damping.* `fix qeq/slater … coul/streitz` takes the element parameters from
  the pair style but not its Wolf α: it uses 0.20 Å⁻¹ unless told, while the
  pair runs 0.31 (LAMMPS source; its shipped streitz example leaves it out
  too). α-alumina, 1.8 k atoms: mismatched, the energy rises ~40 eV/ps;
  matched (`alpha 0.31 wolf`), the drift is 0.05 eV/ps.
- *Interval.* Matched, a solve every 5 steps still loses ~200 eV/ps, every 10
  more. It has to be every step.
- With both right the crystal is good: 4.01 g/cm³ (measured 3.99), charges
  +2.87 / −1.92 e, C33 ≈ 480 GPa (measured 498).
- *The quenched oxide is still unstable.* Next to the metal the charges run
  away within 1–2 ps (mean O −1.98 → −2.32 e, single O to −3.9), atoms collapse
  and are lost, also when the glass was made with fixed charges first. A
  charge-bounded form exists in LAMMPS (`coul/ctip`), but with a different
  short-range form and no Al–O set.

**So the oxide now runs with fixed charges** (`OxideSpec.charges="fixed"`):
Al +2.87, O −1.91, metal 0, neutral by construction. Quenched cell, 1.3 k
atoms, NVE for 4 ps: stable. The printed total energy wanders by up to 0.5 eV,
at any time step, and that is bookkeeping, not heat. The Al–Al pair energy in
`AlO.eam.alloy` ends at 3.7 × 10⁻⁴ eV instead of zero at the 8.41 Å cutoff, so
the energy steps each time a metal pair crosses it, while the forces do not.
Counting those pairs explains the wander to 0.006 eV, which leaves
under 0.002 eV/ps (about 0.01 eV/ps in a full 10 k-atom deck, against an
imposed 0.15). **To check an oxide run for heating, correct for the pair count
or compare the hot and cold fluxes; do not read etotal directly.** The three
full-size decks (pressed 2 × 2 nm and 2 × 3 nm, fused) ran start to end with
short stages. The price is stiffness: C33 740 GPa, 50 % too high, so
sound along c is ~20 % too fast. **An oxide R from this model is an estimate**,
to be quoted beside the measured 1.7–1.9 × 10⁻⁹ m²K/W of a native-oxide Al/Si
boundary, not instead of it.

**Potential.** Streitz–Mintmire (Phys. Rev. B 50, 11996, 1994): EAM plus
Coulomb with the charges above (Wolf sum, α = 0.31 Å⁻¹, 10 Å, since z is
non-periodic). It is the one classical potential shipped with LAMMPS that
was fitted to Al and alumina together, so metal, oxide and the boundary
come from one fit. Files `AlO.eam.alloy` and `AlO.streitz` come with
LAMMPS. ReaxFF (no Al–O set ships with LAMMPS) and COMB3 were the
alternatives; MLIPs are v2.

**Cell.** `[Al A][oxide A] | contact | [oxide B][Al B]`, Al fcc (100) at
4.05 Å, six atom types (metal, oxide Al and oxide O per side). The oxide
starts as random stoichiometric Al₂O₃ at 3.05 g/cm³. In the deck the
overlaps are pushed apart with a soft repulsion, the charges are solved,
and the oxide is melted (3000 K, 10 ps) and quenched (default 5×10¹³ K/s)
with the metal held still. `contact="pressed"` melts the two skins apart
on either side of a wall at the plane, then closes the gap to 2.2 Å (skin B
moves the full distance, side B's metal is stretched linearly to zero at
the cold reservoir, so the reservoir and wall stay put), and the piston
load presses two solid oxides together.
`contact="fused"` melts one oxide of twice the thickness: a sintered or
cold-welded spot, the upper bound. The bulk fits stop at the metal
(`NEMDSpec.interface_film_ang`, used by `md/measure.py`), so the measured R
covers both skins, the contact and both metal/oxide boundaries.

**Smoke test of the first version, with the wrong charges** (container, serial,
3.9 k atoms, 1.2 nm skins, 1000–2000
steps per stage). All stages ran without error. After the quench the oxide
charges were +2.25 / −2.02 e (Al / O), the metal ±0.09 e. The oxide had
mixed about 4 Å into the first metal layers, and the skins had shrunk
6–10 Å apart, which is why the closing step was added (checked on the
quenched cell: 7.3 Å closed, 3.0 Å after minimising). The 4.5 nm smoke cell
is too short to fit once the oxide is excluded (6 bins; the measurement
refuses it, as it should). Cost:
0.1 s per step, about 26 µs per atom-step, roughly 20× a Tersoff cell.
82 % of that is the pair term; charge solves every 50 steps add little.

**The wall between the skins (fixed 27 Dec).** It was a `wall/region`
harmonic of 1 eV/Å² reaching 1.5 Å, i.e. 2.25 eV at the plane. In the
full-size 20 Å pressed deck the ions' attraction across the plane beat that
at 3000 K; an atom crossed and LAMMPS stopped ("Particle outside surface of
region"). The 1.2 nm smoke cell with a shorter melt had not shown it. It is
now `fix indent` with K = 20 eV/Å³ on planes 1.5 Å either side: 22 eV at the
plane, and an atom that does cross is pushed back instead of ending the run.
Checked: a full 10 ps melt on a 1.3 k atom cell left the skins 6.6 Å apart
with nothing across the plane, and the full-size 20 and 30 Å decks (melt and
quench shortened) came out of the 1 GPa relaxation 2.3 and 3.0 Å apart.

**Cost of the sweep** (three cases, 10–11 k atoms with 8 nm of metal to fit
per side, about 1.6 M steps each at 0.5 fs): about 4 days serial per case, so about a day per case on the M3
Pro (5 ranks), or a few hours on one 64-core cloud machine. That is why
the sweep is written but not run.

**Limits.**
- Phonons only. In aluminium the electrons carry the heat, and at the
  metal/oxide boundary electron–phonon coupling adds a series term (S-3,
  `md/electron_phonon.py`) that this run does not see. The MD R is the
  phonon path, a lower bound on the joint's R.
- The 1994 SM fit is to bulk phases. The quench is fast (open issue P2 on
  quench rate applies here too).
- Measured target: Hopkins et al. 2010 put a native-oxide Al/Si boundary
  near 1.7–1.9 × 10⁻⁹ m²K/W. That is Al/oxide/Si, not this Al/Al cell, so
  it is an order-of-magnitude check only.

## 58. Si/a-SiO₂ at 8 nm: first run, and a time step that made heat (27 Dec 2026)

**First run** (Mac, 1e12 K/s glass, strong bonding, 8.5 k atoms, 0.5 fs,
1 ns, 83 min): **1.42 ± 0.54 GW/m²K**, R = 0.70 × 10⁻⁹ m²K/W, inside Chen,
Zhang & Li's strong class (0.83 ± 0.25). The bonding held through
relaxation (16.0 → 16.1 Si–O bonds/nm², 119 %). Preliminary, for two
reasons:

- **Error.** The jump is 3 K, and frame-to-frame scatter gives 38 %.
- **The reservoirs disagree by 31 %** (3.57 against 4.90 GW/m²). The cell
  gave up 61 eV more to the cold side than it took from the hot side, in a
  nearly straight line over 1 ns, at constant mean temperature.

**Cause: the time step.** NVE from the relaxed cell at 300 K, total energy:

| time step | drift |
|---|---|
| 1.0 fs | +1.0 eV/ps |
| 0.5 fs | +0.03 to +0.06 eV/ps |
| **0.25 fs** | none seen (< 0.003 eV/ps over 8 ps) |

The 0.5 fs drift is the size of the reservoir mismatch (0.06 eV/ps, against a
flux of 0.15–0.22). So the glass makes heat. The 13–15 % mismatch of the 4 nm
cells (30 Oct) has the same cause in all likelihood. The bundled 4 nm decks
keep 0.5 fs, the step they were run with.

**Change.** `build_si_sio2.nemd_spec` now uses 0.25 fs.
`scripts/prepare_sio2_long.py ROOT` rewrites the three built cells at 0.25 fs
with 4 ns of production (about 9 h each on the Mac), as `sc/<case>/long`, no
new quench. Four times the data should halve the error.

**Checked for the same fault:** the water cell (SPC/E, SHAKE, 1 fs, 1 GPa)
drifts 0.001 eV/ps, decane under 0.002, against an imposed 0.12: no change needed.

**Rerun of the strong cell (30 Dec 2026, 0.25 fs, 4 ns, about 17 h):
1.06 ± 0.11 GW/m²K, R = 0.95 ± 0.10 × 10⁻⁹ m²K/W.** This replaces the first
value; both sit inside Chen's strong class (0.83 ± 0.25).

- The heat balance is fixed: 829 eV in, 833 eV out over 4 ns, 0.5 %
  apart (31 % before). Mean T 304–306 K, no trend.
- The jump is 4.3 K, flat over the eight frames (−15 ± 32 %), and h stays
  within 1.04–1.13 however many early frames are dropped.
- Bonding after relaxation: 16.1 Si–O/nm², 119 % oxidised, no dangling O.
- Limits: one glass (85 % fourfold Si, fewer than real silica), one seed, a
  2.7 nm cross-section, and the Munetoh potential. The error is block
  scatter only.

**The weak cell (31 Dec 2026, same glass, 0.25 fs, 4 ns, about 20 h):
1.25 ± 0.23 GW/m²K, R = 0.80 ± 0.15 × 10⁻⁹ m²K/W: no weaker than the strong
one.** Chen's weak class is 4.27 ± 1.78 at 5.6 nm cell length.

- **The comparison does not hang on the extrapolated jump.** Both cells have the
  same glass, size and reservoir temperatures, so the flux compares the
  whole stacks: 4.62 ± 0.11 against 4.51 ± 0.10 GW/m². Weak minus strong is
  −0.2 ± 0.3 × 10⁻⁹ m²K/W; Chen's classes differ by +3.4.
- **"Weak" names the cell as built, not as run.** It was built with a gap and
  no bonds; the relaxation at zero load closed the gap. At the start of
  production it had 2.5 Si–O bonds/nm² (18 % oxidised) **and 2.2 direct Si–Si
  bonds/nm²**, which `interface_chemistry.py` did not count until now: 4.7
  bonds/nm² against 16.4 in the strong cell. 12 % of the bare Si face had
  dimerised.
- **Whether more bonds formed during the run is not known.** The cell gave up
  20 eV net over 4 ns at constant mean T (strong: 4 eV; the heat balance is
  2.3 % off). That alone proves nothing: the strongly bonded 10¹³ K/s cell
  below did the same, so slow relaxation of the glass is enough. The atoms at
  the end were not saved; decks now write `final.data`.
- **Chen's weak cells were probably more open.** They are joined at a 2.7 Å
  gap and held at temperature for 100 ps; no closing load is described.
  Their weak value spreads from sample to sample (3.84 and 1.71 at 19.2 nm)
  and falls with length (1.93 ± 1.04 at 76.8 nm).
- **What it supports:** with this potential, about a quarter of the full bond
  count already conducts like a fully bonded joint. It does not test an
  unbonded joint, and one sample is not a class average. The 4 nm pair
  of 30 Oct (1.17 and 1.06) said the same with less certainty.

**The 10¹³ K/s glass, strong bonding (31 Dec 2026, 0.25 fs, 4 ns, 9 h):
1.11 ± 0.31 GW/m²K, R = 0.90 ± 0.25 × 10⁻⁹ m²K/W.** Cooling the glass ten
times faster makes no difference this pair can resolve.

- Whole stacks, fast minus slow: 4.32 ± 0.09 against 4.51 ± 0.10 GW/m², so
  +0.4 ± 0.3 × 10⁻⁹ m²K/W. The sign fits the glass itself, which has more
  defects (79 % against 85 % fourfold Si) and conducts slightly less: k =
  1.10 ± 0.04 against 1.20 ± 0.03 W/mK from the slope between 11 and 17 nm
  (measured silica: about 1.4).
- Heat balance 786 eV in, 805 eV out, 2.5 %; mean T 304–306 K, no trend.
  Bonding 16.5 Si–O/nm², 122 % oxidised, no dangling O.
- The error is large because one frame's jump is 9.6 K and the rest lie between
  1.5 and 5.1 K. Dropping the first two frames gives 1.5 ± 0.3; that is the
  same scatter, not a better value.

**All three 8 nm cells together** (1.06 ± 0.11, 1.25 ± 0.23, 1.11 ± 0.31):
about **1.1 ± 0.1 GW/m²K, R ≈ 0.9 × 10⁻⁹ m²K/W**, in Chen's strong class
and above the measured lower bound (0.6 GW/m²K, Kimling). Neither the quench rate
nor the built bonding moves it beyond the error. One seed each.

## 59. Si/Ge: second 64 nm run, and what 2 ns at 16 nm says about every 500 ps run (28 Dec 2026)

Ran on Aria's Mac overnight 27–28 Dec (4 ranks). Tersoff, 300 K, ΔT 40 K.

| Run | h_K (MW/m²K) | Notes |
|---|---|---|
| `sb/r07b_64nm`, 64 nm per side, seed 2, relaxation 2× longer | **547 ± 15** | hot and cold flux agree to 4 %; the relax warning of the first run is gone |
| `r07_rerun`, same length, seed 1 (§50) | 593 ± 30 | relax unsettled |
| **64 nm, mean of the two** | **570 ± 25** | they differ by 46 |
| `sd/r00_equil`, 16 nm, 2 ns in 40 frames | 501 ± 16; **489 ± 18 without the first 100 ps** | the best 16 nm value; §17's 483 ± 20 agrees |

**Equilibration time (P1-12).** The 16 nm run went into production only 20 ps
after the reservoirs came on, on purpose. The jump rises to its plateau of
22.8 ± 0.5 K with a time constant of **48 ± 13 ps**; from the third 50 ps
frame on it is flat. So 100 ps steady, the old placeholder, costs about 1 %
of h in a 500 ps average, and 200 ps (four time constants) removes it.
`plan_campaign.py` now uses 200 ps for the base cell. Longer cells need more
(the first 64 nm run showed 100 ps to be too short there, §17);
keep ≥ 400 ps at 64 nm. The power-based test of `find_equilibration_time.py`
cannot settle it: it stays unresolved over all 2 ns.

**A 500 ps run is less certain than its error bar.** After the transient, the
jump of the 2 ns run wanders slowly between 17 and 29 K. Averaged over any
500 ps of it, h runs from **451 to 555**, a spread of ±34 (7 %). The block
errors quoted for 500 ps runs (15–30) come from inside one window and miss
that. Two consequences:

- **Read every single 500 ps Si/Ge value as ±35 or more**, whatever its block
  error says. Two seeds, or 2 ns, are the way to do better.
- **The jump-trend test cries wolf on 8 short frames.** In a stationary
  stretch of the 2 ns run, eight 50 ps frames show a trend of ±19 % (1σ) by
  chance. The 64 nm run's NEMD_UNEQUILIBRATED flag (−15 ± 4 %, a falling jump,
  where a missing steady state would make it rise) is inside that. It is
  reported, not trusted.

**Length axis, with honest errors:** 499 ± 35 (8 nm), 489 ± 18 (16), 518 ± 35
(32), 570 ± 25 (64). The rise from 16 to 64 nm is 81 ± 31, 2.6σ. A length-free
constant fits with χ² = 7.4 for 3 degrees of freedom (p ≈ 0.06). So h
**probably** rises with length; §50's "not in doubt" was too strong. 1/h
against 1/L gives 562 ± 26 for infinite length from all four points and
597 ± 36 without the 8 nm cell: **low confidence**, the 128 nm run (S-B) is
what would settle it. None of this closes the 2× gap to the measured 236–244
(§50).

## 60. The Pzz a deck printed was wrong: stress locked in the frozen walls (28 Dec 2026)

**Symptom.** The water cell `water3A_p0`, relaxed at zero load, reported +0.30
GPa over the piston stage and +0.21 GPa through production.

**Cause.** LAMMPS's `pzz` is the virial of every atom in the box, the frozen
walls included. The top wall is rigid Ge at the Si in-plane spacing and the as-built
height, so it carries about 5 GPa of its own. No force on the piston feels
that, but the average does. Split by group on the relaxed water cell: bottom
wall −1,543 bar, top wall +4,579, sum **+3,035**; the piston stage had printed
**+3,035**. The mobile cell itself was at zero, as asked. The offset scales as
wall over column: 0.3 GPa at 21 nm, hidden (0.01 GPa) in the 128 nm column.

**What it did not affect.** The dynamics: the piston works on forces, so every
load applied so far was the load asked for, and no h_K changes. Only the
printed Pzz, and the flags that read it (NEMD_RELAX_UNSETTLED above 0.2 GPa,
the production stress check), were off.

**Real state of that cell.** 0.21 − 0.30 = −0.09 GPa in production, a slight
tension; four 8 ps runs from the relaxed cell give −0.05 and −0.14 GPa on the
two walls. Freezing a breathing cell at its mean height is good to about 0.1 GPa.

**Change.** Decks with a piston now print Pzz from the force on the frozen
walls over the area. Checked on 6 nm Si/Ge cells: the piston
stage reads 0.99 GPa under 1 GPa and −0.01 at zero load. In production, once
the wall is frozen, both cells sit 0.16–0.20 GPa lower than the load: at 6 nm
that is 0.05 Å of wall height, so it shrinks as the column grows.

**Decks already queued on the Mac** (contamination, Si/SiO₂ long, oxide) print
the old value. Correct them with the wall virial of `relaxed.data` before
reading a stress flag. The strained-wall origin also applies to old Pzz
readings in §16–§17.

## 61. Water and decane films between Si and Ge (29 Dec 2026)

Mac runs from `scripts/prepare_contamination.py` (HEX drive, 1 ns production).
Dry references, same drive: the ×1 LJ contact of §26, 18.1 ± 1.0 MW/m²K at 0
GPa and 41.1 ± 0.8 at 1 GPa (43.7 ± 1.4 annealed, §46).

| Film | Load | **h (MW/m²K)** | Dry contact |
|---|---|---|---|
| water 3, 6, 10 Å | 0 | **15 ± 1.5** (one value for all three) | 18.1 ± 1.0 |
| decane 6 Å | 0 | **14 ± 2** | 18.1 ± 1.0 |
| water 6 Å | 1 GPa | **43 ± 3** | 41–44 |

**In short: a nanometre of water or oil does not add a resistance worth
modelling to a van der Waals contact.** It takes the place of the dry contact
and conducts about the same, at both loads. Pressure matters three times over;
the film does not. This holds for bare, unreactive faces only.

**Zero-load water in detail:**

| Film | ΔT over production | h, last 500 ps | h, exponential fit |
|---|---|---|---|
| water 3 Å | 45 → 60 K | 16.0 | 15.2 ± 0.7 |
| water 6 Å | 40 → 63 K | 15.8 | 15.4 ± 0.4 |
| water 10 Å | 44 → 61 K | 16.3 | 13.9 (time constant not resolved) |

**Value to use: 15 ± 1.5 for all three.** The jump had not quite levelled
off. The mean of the three curves fits 15.2 with a free time constant (350 ±
90 ps) and 13.5 with the 760 ps that classical heat capacities give, so the
error is the extrapolation, not the noise. The 1 ns averages (17.2, 17.1,
17.8) are high: NEMD_UNEQUILIBRATED is right here. The deck was sized for h =
50, so the start split (20 K) was a third of the real jump, and a joint this
resistive fills slowly (C·L/2h). `prepare_contamination.py` now starts from the measured values.

**Reading.**
- Three times the film changes nothing. Water this thin adds about 0.5–1.5 ×
  10⁻⁹ m²K/W of its own (0.6–0.8 W/m·K), against 65 × 10⁻⁹ for the joint: the
  resistance sits at the two water–solid faces, not in the water.
- At zero load a thin water film conducts about as well as the dry contact it
  replaces, within about 2σ. This is a bare, weakly wetting face (§56); an
  OH-covered face would be better coupled.
- The film is a liquid (in-plane D = 2.5 × 10⁻⁹ m²/s, the bulk SPC/E value),
  spread evenly with no dry patches. Both faces stayed fully dimerised.
- The relax warnings (+0.30, +0.34, +0.54 GPa) are the frozen-wall offset of
  §60: 0.30, 0.30 and 0.46 GPa from the relaxed cells. Corrected, all three
  sat at −0.09 to −0.11 GPa in production.
- **Decane at zero load** was still rising at the end (30 → 46 K over 1 ns,
  still climbing in the last frame): 16.1 over the last 500 ps, 14.3 from the
  heat-capacity fit. Low confidence beyond "similar to water". It is a liquid
  too (in-plane D = 1.0 × 10⁻⁹ m²/s).
- **Water at 1 GPa** is settled (no trend, −6 ± 8 %): 42.7 ± 1.3 by block
  error, ± 3 with the window-to-window spread of §59. The gap closes from 12.9
  to 9.5 Å, the film stays even, and it flows 3.7× slower (D = 0.68 × 10⁻⁹):
  squeezed, not frozen. In real contacts such a film would partly squeeze out
  sideways, which a periodic cell cannot show.
- Errors against the dry contacts: the §26 dry cells had undimerised faces
  (about 7 % low, §56), so differences under 10 % mean nothing here.
