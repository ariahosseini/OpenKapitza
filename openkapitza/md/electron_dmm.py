"""Metal/metal interfaces: the electronic estimate of h_K (S-4, KB 23 and 47).

Across a clean metal/metal interface the heat is carried by electrons, and
phonon MD or the phonon DMM is the wrong tool. The measured conductances are
1.7-21 GW/m^2K (Gundrum et al. 2005; Li & Feser 2023), a boundary resistance
of 0.05-0.6e-9 m^2K/W: negligible next to constriction in any joint. So it is
estimated and stated, never simulated.

Estimate (Gundrum, Cahill & Averback, PRB 72, 245426, 2005): the electronic
diffuse mismatch model,

    h = Z_a Z_b / (4 (Z_a + Z_b)),   Z = gamma * T * v_F,

with gamma the electronic heat-capacity coefficient per volume (C_e = gamma T)
and v_F the Fermi velocity. It reproduces Al/Cu's magnitude and its linear T
dependence. For transition metals the free-electron v_F is not defined and the
model over-predicts by ~5x (Al/Ni measured 1.7-2.6 against 11.3, Li & Feser,
arXiv:2311.11220), so any pair with a transition-metal or alloy side without
free-electron data falls back to the lowest measured class, 2 GW/m^2K, with
the same factor-of-2 band.
"""

from __future__ import annotations

from ..schema.flags import Code, FlagSet, Severity
from ..schema.inputs import MaterialSpec
from ..schema.quantities import Confidence, Provenance, Quantity, make_derived

# Factor-of-N band: Al/Cu EDMM vs TDTR spans 4 (Gundrum) to 8.5-8.8 (Li & Feser).
EDMM_UNCERTAINTY_FACTOR = 2.0
# Transition metals / alloys without free-electron data: the measured Al/Ni class.
TRANSITION_FALLBACK_W = 2.0e9
MEASURED_BAND_GW = (1.7, 21.0)


def is_metal(m: MaterialSpec) -> bool:
    return bool(m.electron)


def _z(m: MaterialSpec, T: float) -> float | None:
    e = m.electron or {}
    if e.get("transition") or e.get("gamma_J_m3K2") is None or e.get("v_F_m_s") is None:
        return None
    return float(e["gamma_J_m3K2"]) * T * float(e["v_F_m_s"])


def electron_dmm_conductance(a: MaterialSpec, b: MaterialSpec, temperature: Quantity,
                             flags: FlagSet):
    """h_K for a metal/metal face, per unit REAL contact area."""
    from .dmm import KapitzaEstimate
    T = temperature.si
    za, zb = _z(a, T), _z(b, T)
    if za is not None and zb is not None:
        h = za * zb / (4.0 * (za + zb))
        how = (f"electronic DMM (Gundrum 2005): Z = gamma T v_F = {za:.3g} / {zb:.3g} "
               f"W/m^2K")
        source = "edmm"
    else:
        h = TRANSITION_FALLBACK_W
        sides = [m.key for m, z in ((a, za), (b, zb)) if z is None]
        how = (f"measured transition-metal class (Al/Ni 1.7-2.6 GW/m^2K, Li & Feser 2023): "
               f"no free-electron data for {', '.join(sides)}, where the electronic DMM "
               f"over-predicts ~5x")
        source = "edmm_measured_class"
    flags.add(
        Code.KAPITZA_ELECTRONIC, Severity.INFO,
        f"Metal/metal face: h_K = {h / 1e9:.1f} GW/m^2K from the {how}. Electrons carry "
        f"the heat across, so phonon MD does not apply and none is planned.",
        remedy=(f"Measured clean metal/metal interfaces span {MEASURED_BAND_GW[0]:g}-"
                f"{MEASURED_BAND_GW[1]:g} GW/m^2K; at these values the boundary term is "
                f"negligible next to constriction. Oxide or tarnish films on the spots are "
                f"not included and dominate when present; intermetallic layers (Cu6Sn5, "
                f"Cu3Sn) enter a bonded stack through their bulk conductivity."),
        h_K_GW=h / 1e9, method=source,
    )
    q = Quantity(si=h, unit="MW/m2K", uncertainty=h * (EDMM_UNCERTAINTY_FACTOR - 1.0),
                 provenance=Provenance.PLACEHOLDER, confidence=Confidence.LOW, name="h_K",
                 note=f"{source}; per unit REAL contact area")
    return KapitzaEstimate(
        h_K=q,
        transmission=make_derived(float("nan"), unit="-", inputs=[temperature],
                                  confidence=Confidence.LOW,
                                  provenance=Provenance.PLACEHOLDER, name="transmission"),
        source=source,
    )


def interface_conductance(a: MaterialSpec, b: MaterialSpec, temperature: Quantity,
                          flags: FlagSet):
    """The right placeholder for the pair: electronic for metal/metal, else Debye DMM."""
    from .dmm import dmm_conductance
    if is_metal(a) and is_metal(b):
        return electron_dmm_conductance(a, b, temperature, flags)
    return dmm_conductance(a, b, temperature, flags)
