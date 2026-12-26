"""Convenience constructor for JointInputs.

This is the IO boundary: the one place where values arrive in human units and
leave in SI. Everything downstream is SI. Keyword names carry their unit
(`sigma_a_um`, `pressure_MPa`) so a caller cannot pass the right number in the
wrong unit without it being visible at the call site.
"""

from __future__ import annotations

import math

from .schema import (
    FlagSet,
    JointInputs,
    Provenance,
    Quantity,
    SurfaceSpec,
    load_gas,
    load_material,
)


def build_joint(
    material_a: str,
    material_b: str,
    *,
    sigma_a_um: float | None = None,
    sigma_b_um: float | None = None,
    pressure_MPa: float,
    temperature_K: float,
    slope_a: float | None = None,
    slope_b: float | None = None,
    gas: str | None = None,
    gas_pressure_kPa: float | None = None,
    accommodation_a: float | None = None,
    accommodation_b: float | None = None,
    regime_override: str | None = None,
    # relative (1-sigma) uncertainties; None means "unquantified, held fixed"
    sigma_rel_unc: float | None = 0.10,
    slope_rel_unc: float | None = 0.20,
    pressure_rel_unc: float | None = 0.05,
    hardness_rel_unc: float | None = 0.30,
    label: str = "",
    flags: FlagSet | None = None,
    fill=None,
    z_trunc: float | str | None = None,
    z_trunc_unc: float | None = None,
    flatness_um: float | None = None,
    joint_radius_mm: float | None = None,
    joint_area_mm2: float | None = None,
    clamping: str | None = None,
    flatness_rel_unc: float | None = 0.25,
    max_pressure_MPa: float | None = None,
    Hv_a_GPa: float | None = None,
    Hv_b_GPa: float | None = None,
    c1_a_GPa: float | None = None,
    c2_a: float | None = None,
    c1_b_GPa: float | None = None,
    c2_b: float | None = None,
    slope_instrument: str | None = None,
    doping_a_cm3: float | None = None,
    doping_b_cm3: float | None = None,
    doping_type_a: str | None = None,
    doping_type_b: str | None = None,
    topography_a=None,
    topography_b=None,
    topography_dx_um: float | None = None,
    topography_height_unit: str = "um",
    topography_length_unit: str = "um",
    topography_combine: str = "median",
    contact_map_a=None,
    contact_map_b=None,
) -> JointInputs:
    """Assemble a JointInputs from values in laboratory units.

    `gas=None` means vacuum. Default relative uncertainties reflect typical
    experimental scatter: profilometry roughness to ~10 %, slope to ~20 %,
    load cell to ~5 %, and microhardness to ~30 % because it varies with
    indentation load and surface preparation. Pass None for any of them to
    hold that quantity fixed instead.

    `z_trunc` switches the plastic branch to the truncated-Gaussian light-load
    model (open issue P0-7): a number is the truncation level in units of
    sigma, fitted to light-load data on your surfaces; "reference" takes the
    published bead-blasted SS 304 / Ni 200 value at this sigma/m (needs both
    slopes; it was fitted with THEIR c1/c2, so it can over-correct with a
    different hardness fit -- see contact.truncated). `z_trunc_unc` is its
    1-sigma, propagated in the Monte Carlo.

    `flatness_um` is the COMBINED maximum out-of-flatness of the two faces
    (their deltas add); with it give the joint size as `joint_radius_mm` or
    `joint_area_mm2`, and the out-of-flatness constriction (Bahrami 2004) is
    added in series. `clamping` is "uniform" (press, centred spring, dead
    weight), "bolted" (screws or bolts) or "unknown"; "bolted" raises a
    warning because the mean pressure misrepresents a bolted face.

    `max_pressure_MPa` is the highest pressure the joint carried before; when
    above `pressure_MPa` (a relaxed clamp, or assembled high and run low), the
    plastic branch follows Mikic's unloading curve (contact.unloading) and the
    conductance stays above the first-loading value.

    `Hv_*_GPa` replaces a side's bulk Vickers hardness; `c1_*_GPa` with `c2_*`
    gives that side's own Vickers correlation HV = c1 (d/1 um)^c2, fitted to
    load-dependent indentation (10-200 gf) on YOUR surfaces. Measured values
    beat the database: hardness is its least reliable field, and Cu and pure
    Al have no published c1/c2 at all (knowledge base 12.11).

    `topography_*` is a side's measured profile or height map (a file path for
    `contact.psd.load_topography`, a `ProfilePSD`, or a list of them for several maps
    of the same surface: median slope, spread flagged; a (path, dx_um) pair
    gives a file its own pixel size). `contact_map_*` is a 2-D height map of a
    side (path, (path, dx_um), or (array in m, dx in m)) used to solve the
    elastic contact exactly (contact/bem.py, KB 55): the elastic branch is
    then Mikic times that map's correction for its non-Gaussian shape. One map
    is one rough side on a flat; two are summed. `topography_combine="stitch"` instead
    merges the files' spectra into one (different instruments, KB 54). Its spectrum is passed
    through the ISO stylus band to give the stylus-equivalent sigma and slope
    CMY was calibrated on (P0-12, KB 52). Numbers given explicitly win: a
    measured `sigma_*_um` is kept and only the slope is taken from the
    spectrum, which is the recommended split for AFM data (an AFM scan is too
    short to see the waviness that sets sigma).
    """
    flags = flags if flags is not None else FlagSet()
    a = load_material(material_a, flags)
    b = load_material(material_b, flags)
    for mat, hv, c1, c2, side in ((a, Hv_a_GPa, c1_a_GPa, c2_a, "a"),
                                  (b, Hv_b_GPa, c1_b_GPa, c2_b, "b")):
        if hv is not None:
            if hv <= 0:
                raise ValueError(f"Hv_{side}_GPa must be positive")
            mat.Hv = Quantity.parse(hv, "GPa", provenance=Provenance.USER_MEASURED, name="Hv")
        if (c1 is None) != (c2 is None):
            raise ValueError(f"give c1_{side}_GPa and c2_{side} together (one fit)")
        if c1 is not None:
            if c1 <= 0 or not -0.5 <= c2 <= 0.1:
                raise ValueError(f"c1_{side}_GPa must be > 0 and c2_{side} in [-0.5, 0.1] "
                                 "(measured fits: -0.37 to ~0)")
            mat.c1 = Quantity.parse(c1, "GPa", provenance=Provenance.USER_MEASURED, name="c1")
            mat.c2 = Quantity.parse(c2, "-", provenance=Provenance.USER_MEASURED, name="c2")

    # P0-13: degenerately doped silicon conducts less (Liao et al. 2015, Fig. 4).
    from .schema.inputs import doped_si_factor
    factors = []
    for mat, n, t, side in ((a, doping_a_cm3, doping_type_a, "a"),
                            (b, doping_b_cm3, doping_type_b, "b")):
        if t is not None and t not in ("n", "p"):
            raise ValueError(f'doping_type_{side} must be "n" or "p"')
        f = None
        if n is not None and mat.key == "Si":
            f, lo, hi = doped_si_factor(n, t)
            if f < 0.99:
                mat.k = mat.k.with_(si=mat.k.si * f,
                                    uncertainty=max(mat.k.uncertainty or 0.0,
                                                    mat.k.si * max(hi - f, 0.05)),
                                    note=f"doped {n:.1e} cm^-3: x{f:.2f} (Liao et al. 2015)")
        factors.append(f)

    if hardness_rel_unc is not None:
        a.Hv = a.Hv.with_(uncertainty=a.Hv.si * hardness_rel_unc)
        b.Hv = b.Hv.with_(uncertainty=b.Hv.si * hardness_rel_unc)

    def topo(source, side: str):
        if source is None:
            return None
        from .contact.psd import (ProfilePSD, load_topography, stitch_psds,
                                  stylus_equivalent, stylus_equivalent_multi)
        srcs = [source] if isinstance(source, (str, ProfilePSD)) or (
            isinstance(source, tuple) and len(source) == 2
            and isinstance(source[1], (int, float))) else list(source)

        def one(item):
            if isinstance(item, ProfilePSD):
                return item
            path, dx = (item if isinstance(item, tuple) else (item, topography_dx_um))
            return load_topography(path, dx_um=dx, height_unit=topography_height_unit,
                                   length_unit=topography_length_unit)

        psds = [one(x) for x in srcs]
        if topography_combine == "stitch" and len(psds) > 1:
            return stylus_equivalent(stitch_psds(psds, flags, side=side.upper()), flags,
                                     side=side.upper(), instrument=slope_instrument)
        if topography_combine not in ("median", "stitch"):
            raise ValueError("topography_combine must be 'median' or 'stitch'")
        return stylus_equivalent_multi(psds, flags, side=side.upper(),
                                       instrument=slope_instrument)

    topo_a, topo_b = topo(topography_a, "a"), topo(topography_b, "b")
    for sig, t, side in ((sigma_a_um, topo_a, "a"), (sigma_b_um, topo_b, "b")):
        if sig is None and t is None:
            raise ValueError(f"surface {side}: give sigma_{side}_um or topography_{side}")

    def surf(sigma_um: float | None, slope: float | None, t=None) -> SurfaceSpec:
        if sigma_um is not None:
            s = Quantity.parse(
                sigma_um, "um", rel_uncertainty=sigma_rel_unc,
                provenance=Provenance.USER_MEASURED, name="sigma",
            )
        else:
            s = t.sigma
        m = None
        inst = slope_instrument
        if slope is not None:
            m = Quantity.parse(
                slope, "-", rel_uncertainty=slope_rel_unc,
                provenance=Provenance.USER_MEASURED, name="m",
            )
        elif t is not None:
            m = t.m
            inst = "stylus-equivalent (PSD)"
        return SurfaceSpec(sigma=s, m=m, slope_instrument=inst)

    gas_spec = None
    if gas is not None:
        if gas_pressure_kPa is None:
            raise ValueError(
                "gas_pressure_kPa is required when a gas is specified; the "
                "mean free path, and hence the rarefaction correction, depends "
                "on it directly"
            )
        gas_spec = load_gas(gas, gas_pressure_kPa * 1e3, flags)

    def acc(v: float | None) -> Quantity | None:
        if v is None:
            return None
        return Quantity.parse(
            v, "-", provenance=Provenance.USER_MEASURED, name="accommodation"
        )

    flat_q = radius_q = None
    if flatness_um is not None:
        if (joint_radius_mm is None) == (joint_area_mm2 is None):
            raise ValueError("flatness_um needs the joint size: give exactly one of "
                             "joint_radius_mm or joint_area_mm2")
        if flatness_um <= 0:
            raise ValueError("flatness_um must be positive (use None for 'not measured')")
        r_mm = joint_radius_mm if joint_radius_mm is not None else (joint_area_mm2 / math.pi) ** 0.5
        flat_q = Quantity.parse(flatness_um, "um", rel_uncertainty=flatness_rel_unc,
                                provenance=Provenance.USER_MEASURED, name="flatness")
        radius_q = Quantity.parse(r_mm, "mm", provenance=Provenance.USER_MEASURED,
                                  name="joint_radius")
    if clamping is not None and clamping not in ("uniform", "bolted", "unknown"):
        raise ValueError('clamping must be "uniform", "bolted" or "unknown"')

    z_q = None
    if z_trunc == "reference":
        sa = sigma_a_um if sigma_a_um is not None else topo_a.sigma.si * 1e6
        sb = sigma_b_um if sigma_b_um is not None else topo_b.sigma.si * 1e6
        ma = slope_a if slope_a is not None else (topo_a.m.si if topo_a else None)
        mb = slope_b if slope_b is not None else (topo_b.m.si if topo_b else None)
        if ma is None or mb is None:
            raise ValueError('z_trunc="reference" needs slope_a and slope_b: the '
                             "published truncation levels are tabulated against sigma/m")
        from .contact.truncated import reference_truncation
        som = (sa ** 2 + sb ** 2) ** 0.5 / (ma ** 2 + mb ** 2) ** 0.5
        look = reference_truncation(material_a, som, flags) or reference_truncation(
            material_b, som, flags)
        if look is None:
            raise ValueError(f"No published truncation level for {material_a} or "
                             f"{material_b} (only bead-blasted SS304, Ni200); pass a "
                             "number fitted to your own light-load data")
        z_q = look.z_trunc
        if z_trunc_unc is not None:
            z_q = z_q.with_(uncertainty=z_trunc_unc)
    elif z_trunc is not None:
        z_q = Quantity.parse(float(z_trunc), "-", uncertainty=z_trunc_unc,
                             provenance=Provenance.USER_MEASURED, name="z_trunc")

    extra = {}
    if contact_map_a is not None or contact_map_b is not None:
        import numpy as _np
        from .contact.bem import composite_map, prepare_map, read_height_map

        def cmap(item):
            if isinstance(item, tuple) and isinstance(item[0], _np.ndarray):
                return _np.asarray(item[0], float), float(item[1])
            path, dx = (item if isinstance(item, tuple) else (item, topography_dx_um))
            if dx is None:
                raise ValueError("a contact map needs its pixel size: (path, dx_um) "
                                 "or topography_dx_um")
            return read_height_map(path, dx_um=dx, height_unit=topography_height_unit)

        raw = [cmap(x) for x in (contact_map_a, contact_map_b) if x is not None]
        Zc, dxc = composite_map(raw)
        Z, dx, meta = prepare_map(Zc, dxc)
        extra["contact_map"] = (Z, dx, meta)

    return JointInputs(
        extra=extra,
        material_a=a,
        material_b=b,
        surface_a=surf(sigma_a_um, slope_a, topo_a),
        surface_b=surf(sigma_b_um, slope_b, topo_b),
        pressure=Quantity.parse(
            pressure_MPa, "MPa", rel_uncertainty=pressure_rel_unc,
            provenance=Provenance.USER_MEASURED, name="P",
        ),
        temperature=Quantity.parse(
            temperature_K, "K", provenance=Provenance.USER_MEASURED, name="T"
        ),
        gas=gas_spec,
        accommodation_a=acc(accommodation_a),
        accommodation_b=acc(accommodation_b),
        regime_override=regime_override,
        fill=fill,
        z_trunc=z_q,
        max_pressure=(None if max_pressure_MPa is None else Quantity.parse(
            max_pressure_MPa, "MPa", rel_uncertainty=pressure_rel_unc,
            provenance=Provenance.USER_MEASURED, name="P_max")),
        flatness=flat_q,
        joint_radius=radius_q,
        clamping=clamping,
        label=label or f"{material_a}/{material_b}",
        doping_a_cm3=doping_a_cm3,
        doping_b_cm3=doping_b_cm3,
        doping_type_a=doping_type_a,
        doping_type_b=doping_type_b,
        doping_factor_a=factors[0],
        doping_factor_b=factors[1],
    )


def tim_fill(blt_um: float, k_W_mK: float, *, tim_class: str | None = None,
             R_c_mm2K_W: float | None = None, R_measured_mm2K_W: float | None = None,
             label: str = "TIM", rel_unc: float | None = 0.10):
    """A filled joint in lab units: BLT (um), k (W/mK), boundaries/total in mm^2K/W."""
    from .network.stack import FillSpec, Layer
    q = lambda v, u, n: Quantity.parse(v, u, rel_uncertainty=rel_unc,
                                       provenance=Provenance.USER_MEASURED, name=n)
    return FillSpec(
        kind="tim",
        layers=[Layer(label, q(blt_um, "um", "BLT"), q(k_W_mK, "W/mK", "k_TIM"))],
        tim_class=tim_class,
        R_c_total=None if R_c_mm2K_W is None else q(R_c_mm2K_W * 1e-6, "m2K/W", "R_c"),
        R_measured=None if R_measured_mm2K_W is None else q(R_measured_mm2K_W * 1e-6, "m2K/W", "R_TIM"),
    )


def bond_fill(layers: list[tuple], *, h_K_a_MW: float | None = None,
              h_K_b_MW: float | None = None, rel_unc: float | None = 0.10):
    """A bonded joint: layers as (label, thickness_um, k_W_mK[, void_fraction[, material_key]]),
    from material_a to material_b; optional face conductances in MW/m^2K."""
    from .network.stack import FillSpec, Layer
    q = lambda v, u, n: Quantity.parse(v, u, rel_uncertainty=rel_unc,
                                       provenance=Provenance.USER_MEASURED, name=n)
    out = []
    for spec in layers:
        lab, t, k, *rest = spec
        f = rest[0] if rest else 0.0
        mk = rest[1] if len(rest) > 1 else None
        out.append(Layer(lab, q(t, "um", "t"), q(k, "W/mK", "k"), f, mk))
    hk = lambda v: None if v is None else q(v * 1e6, "W/m2K", "h_K")
    return FillSpec(kind="bond", layers=out, h_K_a=hk(h_K_a_MW), h_K_b=hk(h_K_b_MW))
