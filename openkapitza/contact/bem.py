"""Elastic rough-contact reference: an FFT boundary-element solver.

Purpose (open issue P0-4, knowledge base 53). The elastic branch of the
contact model (Mikic's correlation in `cmy.py`) has no measured check: elastic
thermal-contact data on hard, smooth pairs are scarce and none we found are
tabulated. For purely elastic contact, though, the conductance follows exactly
from the mechanics, so a numerical solution of the contact problem is a
reference the correlation can be tested against on any surface, synthetic or
measured.

Mechanics. A rigid rough surface (the composite topography h = h_a + h_b)
presses on a flat elastic half-space of contact modulus E*,
1/E* = (1 - nu_a^2)/E_a + (1 - nu_b^2)/E_b. The domain is periodic; the
surface displacement is u(q) = 2 p(q) / (E* |q|) (Johnson 1985; Stanley &
Kato 1997). Frictionless, non-adhesive contact (p >= 0, gap >= 0, p * gap = 0)
at a given mean pressure is solved with the constrained conjugate-gradient
method of Polonsky & Keer (Wear 231, 1999).

Conductance. For elastic half-spaces the thermal contact conductance per unit
apparent area equals the incremental normal stiffness times k_s / E*
(Barber, Proc. R. Soc. A 459, 2003):

    h_c = (k_s / E*) * (-dp / d u_bar)

with u_bar the mean gap and k_s = 2 k_a k_b / (k_a + k_b). One circular spot
checks it: stiffness 2 a E*, constriction conductance 2 a k_s. The relation
is exact within the half-space approximation for any contact geometry; it
needs no asperity model. That is what makes it a reference.

Resolution. Contact spots must span several grid points. Synthetic surfaces
here have their short cutoff at >= 8 pixels, and the conductance is checked
for convergence by halving the grid (`tests/test_bem.py`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _kernel(shape: tuple[int, int], dx: float, dy: float, E_star: float) -> np.ndarray:
    """Fourier multiplier taking pressure to surface displacement (q = 0 set to 0)."""
    ny, nx = shape
    qx = 2 * np.pi * np.fft.rfftfreq(nx, d=dx)
    qy = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
    q = np.hypot(qx[None, :], qy[:, None])
    G = np.zeros_like(q)
    G[q > 0] = 2.0 / (E_star * q[q > 0])
    return G


@dataclass
class ElasticContact:
    """Converged solution at one mean pressure."""

    pressure: float          # mean (apparent) pressure, Pa
    area_fraction: float     # real / apparent area
    mean_gap: float          # mean separation u_bar, m
    p_field: np.ndarray
    gap_field: np.ndarray
    iterations: int
    converged: bool


def solve_elastic_contact(h: np.ndarray, dx: float, E_star: float, p_mean: float, *,
                          dy: float | None = None, tol: float = 1e-8,
                          max_iter: int = 5000, p0: np.ndarray | None = None
                          ) -> ElasticContact:
    """Polonsky-Keer CG for a rigid periodic rough surface `h` (heights up) on a
    flat elastic half-space at mean pressure `p_mean`."""
    h = np.asarray(h, float)
    h = h - h.mean()
    dy = dx if dy is None else dy
    G = _kernel(h.shape, dx, dy, E_star)

    def disp(p):
        return np.fft.irfft2(np.fft.rfft2(p) * G, s=h.shape)

    n = h.size
    target = p_mean * n
    if p0 is not None:
        p = np.asarray(p0, float) * (target / max(p0.sum(), 1e-300))
    else:
        p = np.full(h.shape, p_mean)
    t = np.zeros_like(p)
    G_old = 1.0
    delta = 0.0
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        g = disp(p) - h                       # gap up to a constant
        Ic = p > 0
        g = g - g[Ic].mean()
        G_norm = float(np.sum(g[Ic] ** 2))
        t[Ic] = g[Ic] + delta * (G_norm / G_old) * t[Ic]
        t[~Ic] = 0.0
        G_old = G_norm
        r = disp(t)
        r = r - r[Ic].mean()
        denom = float(np.sum(r[Ic] * t[Ic]))
        tau = float(np.sum(g[Ic] * t[Ic])) / denom if denom != 0 else 0.0
        p_old = p.copy()
        p[Ic] -= tau * t[Ic]
        p[p < 0] = 0.0
        Iol = (p == 0) & (g < 0)
        if Iol.any():
            delta = 0.0
            p[Iol] -= tau * g[Iol]
        else:
            delta = 1.0
        p *= target / p.sum()
        err = float(np.abs(p - p_old).sum()) / target
        if err < tol:
            converged = True
            break
    g = disp(p) - h
    Ic = p > 0
    g = g - g[Ic].mean()          # zero gap on the contact set
    g = np.maximum(g, 0.0)
    return ElasticContact(pressure=p_mean, area_fraction=float(Ic.mean()),
                          mean_gap=float(g.mean()), p_field=p, gap_field=g,
                          iterations=it, converged=converged)


@dataclass
class ElasticConductance:
    pressure: float
    h_c: float                # W/m^2K
    stiffness: float          # -dp/du_bar, Pa/m
    area_fraction: float
    mean_gap: float
    converged: bool


def elastic_conductance(h: np.ndarray, dx: float, E_star: float, k_s: float,
                        pressures, *, dy: float | None = None, rel_step: float = 0.05,
                        tol: float = 1e-9) -> list[ElasticConductance]:
    """h_c(P) from the stiffness of the elastic contact (Barber 2003).

    The stiffness is a centred difference of the mean gap between
    P (1 - rel_step) and P (1 + rel_step); each solve is warm-started.
    """
    out = []
    p_prev = None
    for P in sorted(float(x) for x in pressures):
        lo = solve_elastic_contact(h, dx, E_star, P * (1 - rel_step), dy=dy, tol=tol, p0=p_prev)
        mid = solve_elastic_contact(h, dx, E_star, P, dy=dy, tol=tol, p0=lo.p_field)
        hi = solve_elastic_contact(h, dx, E_star, P * (1 + rel_step), dy=dy, tol=tol,
                                   p0=mid.p_field)
        p_prev = hi.p_field
        K = (2 * rel_step * P) / (lo.mean_gap - hi.mean_gap)
        out.append(ElasticConductance(pressure=P, h_c=k_s * K / E_star, stiffness=K,
                                      area_fraction=mid.area_fraction, mean_gap=mid.mean_gap,
                                      converged=lo.converged and mid.converged and hi.converged))
    return out


def surface_parameters(h: np.ndarray, dx: float, dy: float | None = None) -> dict:
    """sigma, areal rms gradient, and the CMY/Mikic slope m of a map.

    m is the mean absolute PROFILE slope, the quantity the correlations were
    fitted on: for an isotropic Gaussian surface the profile rms slope is the
    areal rms gradient / sqrt(2), and m = sqrt(2/pi) * profile rms slope.
    Gradients are spectral, so they match the half-space kernel's resolution.
    """
    h = np.asarray(h, float) - np.mean(h)
    dy = dx if dy is None else dy
    ny, nx = h.shape
    H = np.fft.fft2(h)
    qx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    qy = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
    gx = np.real(np.fft.ifft2(1j * qx[None, :] * H))
    gy = np.real(np.fft.ifft2(1j * qy[:, None] * H))
    sx2, sy2 = float(np.mean(gx ** 2)), float(np.mean(gy ** 2))
    grad = math.sqrt(sx2 + sy2)
    prof = math.sqrt((sx2 + sy2) / 2)
    return dict(sigma=float(h.std()), rms_gradient=grad, profile_rms_slope=prof,
                m=SQRT_2_OVER_PI * prof)


def self_affine_map(n: int, L: float, H: float, h_rms: float, *, q_r_over_qL: float = 4.0,
                    q_s_over_qL: float | None = None, seed: int = 0) -> np.ndarray:
    """Random-phase isotropic self-affine map (periodic, Gaussian heights).

    The short cutoff defaults to n/16 q_L, so the smallest features span 16
    pixels: fine enough for converged contact stiffness at the loads used.
    """
    rng = np.random.default_rng(seed)
    q_s_over_qL = n / 16 if q_s_over_qL is None else q_s_over_qL
    qL = 2 * np.pi / L
    k = np.fft.fftfreq(n, d=1.0 / n)
    q = qL * np.hypot(k[None, :], k[:, None])
    q_r, q_s = q_r_over_qL * qL, q_s_over_qL * qL
    C = np.where(q < q_r, 1.0, (np.where(q > 0, q, q_r) / q_r) ** (-2 * (1 + H)))
    C[(q > q_s) | (q == 0)] = 0.0
    amp = np.sqrt(C)
    phase = np.exp(2j * np.pi * rng.random((n, n)))
    z = np.real(np.fft.ifft2(amp * phase))
    z -= z.mean()
    return z * (h_rms / z.std())


def mikic_elastic(sigma: float, m: float, P: float, E_star: float, k_s: float) -> float:
    """Mikic's elastic correlation as used in `cmy.contact_conductance_elastic`."""
    from .cmy import _MIKIC_EXPONENT, _MIKIC_PREFACTOR
    return (_MIKIC_PREFACTOR * k_s * (m / sigma)
            * (math.sqrt(2.0) * P / (m * E_star)) ** _MIKIC_EXPONENT)


# --------------------------------------------------------------------------
# Measured maps (D-3, KB 55)
# --------------------------------------------------------------------------

def read_height_map(path, *, dx_um: float, height_unit: str = "um"):
    """(Z in m, dx in m) from an .npy map or a numeric text matrix (Gwyddion export)."""
    from pathlib import Path
    from .psd import _UNITS
    p = Path(path)
    hs = _UNITS[height_unit]
    if p.suffix.lower() == ".npy":
        Z = np.load(p)
    else:
        rows = []
        for line in p.read_text(errors="replace").splitlines():
            s = line.strip()
            if not s or s[0] in "#;" or s[0].isalpha():
                continue
            try:
                rows.append([float(v) for v in s.replace(",", " ").replace(";", " ").split()])
            except ValueError:
                continue
        width = max(set(len(r) for r in rows), key=[len(r) for r in rows].count)
        Z = np.array([r for r in rows if len(r) == width], float)
    Z = np.asarray(Z, float)
    if Z.ndim != 2 or min(Z.shape) < 32:
        raise ValueError(f"{p.name}: an elastic contact solve needs a 2-D map of >= 32 x 32")
    return Z * hs, dx_um * 1e-6


def _block_mean(Z: np.ndarray, s: int) -> np.ndarray:
    n0, n1 = (Z.shape[0] // s) * s, (Z.shape[1] // s) * s
    return Z[:n0, :n1].reshape(n0 // s, s, n1 // s, s).mean((1, 3))


def prepare_map(Z: np.ndarray, dx: float, *, n_max: int = 160, clean: bool = True
                ) -> tuple[np.ndarray, float, dict]:
    """A measured map made ready for the periodic solver.

    Spikes and dropouts removed (`psd.despike`: a single optical spike would
    carry the whole load), cropped square, block-averaged to <= n_max pixels,
    plane-levelled, and mirrored to 2n x 2n so it is periodic without an edge
    step. Mirroring doubles the area but adds no new wavelengths.
    """
    from .psd import despike
    Z = np.array(Z, float)
    frac = 0.0
    if clean:
        Z, frac = despike(Z)
    elif not np.isfinite(Z).all():
        Z[~np.isfinite(Z)] = np.nanmean(Z)
    n = min(Z.shape)
    Z = Z[:n, :n]
    s = max(1, int(math.ceil(n / n_max)))
    if s > 1:
        Z = _block_mean(Z, s)
        dx *= s
    yy, xx = np.mgrid[:Z.shape[0], :Z.shape[1]]
    A = np.c_[xx.ravel(), yy.ravel(), np.ones(xx.size)]
    c = np.linalg.lstsq(A, Z.ravel(), rcond=None)[0]
    Z = Z - (A @ c).reshape(Z.shape)
    Z = np.block([[Z, Z[:, ::-1]], [Z[::-1, :], Z[::-1, ::-1]]])
    return Z, dx, dict(despiked_fraction=frac, block=s, size=n * dx / s * s)


def composite_map(maps) -> tuple[np.ndarray, float]:
    """Sum of two sides' maps on a common grid (the composite rigid surface).

    The second map is linearly resampled onto the first's pitch over their
    common area, and its heights are flipped (it faces the other way).
    One map alone is taken as one rough side against a flat.
    """
    maps = list(maps)
    if len(maps) == 1:
        return maps[0]
    (Za, dxa), (Zb, dxb) = maps
    La = min(Za.shape) * dxa
    Lb = min(Zb.shape) * dxb
    L = min(La, Lb)
    n = int(L / dxa)
    Za = Za[:n, :n]
    x = np.arange(n) * dxa
    xb = np.arange(Zb.shape[1]) * dxb
    yb = np.arange(Zb.shape[0]) * dxb
    tmp = np.array([np.interp(x, xb, row) for row in Zb])            # along x
    Zb2 = np.array([np.interp(x, yb, col) for col in tmp.T]).T       # along y
    return Za - Za.mean() - (Zb2 - Zb2.mean()), dxa


@dataclass
class MapElastic:
    """Elastic contact of a measured surface at one pressure, and Mikic on the same map."""

    h_c: float               # W/m^2K for the map itself
    area_fraction: float
    sigma: float             # the prepared map's
    m: float
    mikic: float             # Mikic with the map's own sigma and m
    shape_factor: float      # h_c / mikic: the correction carried to the stylus inputs
    area_factor: float       # BEM area / Mikic group sqrt(2) P / (m E*), same map
    converged: bool
    n: int


_CACHE: dict = {}


def map_elastic(Z: np.ndarray, dx: float, E_star: float, k_s: float, P: float, *,
                key=None) -> MapElastic:
    """Barber/BEM elastic h_c for a prepared map, with Mikic on the same map.

    The ratio of the two (`shape_factor`) is what the map says about Mikic's
    Gaussian assumption for this surface; it depends on P / E* only and
    slowly, so with a `key` it is reused within +-30 % of P / E* (the
    uncertainty sampling would otherwise re-solve for every sample).
    """
    sk = ("sp", key)
    if key is not None and sk in _CACHE:
        sp = _CACHE[sk]
    else:
        sp = surface_parameters(Z, dx)
        if key is not None:
            _CACHE[sk] = sp
    x = P / E_star
    hit = None
    if key is not None:
        for (k0, x0), val in _CACHE.items():
            # the factor varies slowly with load: reuse it within +-30 % of P/E*
            if k0 == key and k0 != "sp" and isinstance(x0, float) \
                    and abs(math.log(x / x0)) < math.log(1.3):
                hit = val
                break
    ck = None if key is None else (key, x)
    if hit is not None:
        f, A, conv = hit
    else:
        # dimensionless solve: E* = 1, k_s = 1, then scale by k_s / E* (exact)
        r = elastic_conductance(Z, dx, 1.0, 1.0, [x], rel_step=0.1)[0]
        hm = mikic_elastic(sp["sigma"], sp["m"], x, 1.0, 1.0)
        f, A, conv = r.h_c / hm, r.area_fraction, r.converged
        if ck is not None:
            _CACHE[ck] = (f, A, conv)
    hm = mikic_elastic(sp["sigma"], sp["m"], P, E_star, k_s)
    group = math.sqrt(2.0) * x / sp["m"]
    return MapElastic(h_c=f * hm, area_fraction=A, sigma=sp["sigma"], m=sp["m"],
                      mikic=hm, shape_factor=f, area_factor=A / group,
                      converged=conv, n=Z.shape[0])
