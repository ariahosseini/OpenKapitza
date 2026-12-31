"""Surface-spectrum (PSD) route to the CMY roughness and slope (open issue P0-12).

CMY's constants were fitted to (sigma, m) pairs read off stylus profilometer
traces. Both numbers depend on the band of wavelengths the instrument passes:
for a self-affine surface the profile PSD falls as q^-(1+2H), so sigma is set
by the longest wavelengths kept and the rms slope by the shortest
(Persson et al. 2005, 2010; Jacobs, Junge & Pastewka 2017). An AFM map of a
polished die therefore reports a slope several times what a stylus would,
and feeding it to CMY over-predicts h_c in proportion.

This module takes any height data (a line profile, a height map, or a
parametric self-affine spectrum), forms the profile (line-scan) PSD, and
integrates it through the stylus bandwidth of ISO 3274 / ISO 4288 with the
ISO 16610-21 Gaussian filters. The result is the "stylus-equivalent" (sigma,
m) pair, the one CMY was calibrated on, reported next to the unfiltered
values so the instrument effect is visible.

Conventions. All spectra here are PROFILE (1D) PSDs, one-sided in q >= 0,
normalised so that

    h_rms^2     = 2 * integral_0^inf C1(q) dq
    slope_rms^2 = 2 * integral_0^inf q^2 C1(q) dq

with q = 2 pi / lambda in rad/m and C1 in m^3 (Jacobs, Junge & Pastewka 2017,
Eq. 2, use a PSD 2 pi times this one; `psd_from_table` converts). For an
isotropic surface the
line-scan PSD is the same in every direction, so averaging the rows (and
columns) of a map gives the spectrum a stylus trace would see. CMY's m is the
mean ABSOLUTE profile slope; for Gaussian slopes m = sqrt(2/pi) * slope_rms.

What is not modelled: the stylus tip's own mechanical filtering (ISO 3274
sizes lambda_s so that the filter, not the tip, sets the short cutoff; a
2 um tip follows wavelengths down to ~2 pi sqrt(R_tip h_rms), Jacobs et al.
2017 Eq. 16, which is below 2.5 um for sub-micron roughness), tip
convolution artefacts in AFM data, and non-Gaussian slope distributions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..schema import Confidence, FlagSet, Provenance, Quantity, Severity
from ..schema.flags import Code

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 has only trapz

# ISO 16610-21 Gaussian profile filter: transmission of the mean line at
# wavelength lambda is exp(-pi (alpha lambda_c / lambda)^2), alpha = sqrt(ln2/pi),
# so 50 % of the amplitude passes at the cutoff.
ALPHA = math.sqrt(math.log(2.0) / math.pi)
MEAN_ABS_OVER_RMS = math.sqrt(2.0 / math.pi)
RA_OVER_RQ = math.sqrt(2.0 / math.pi)     # Gaussian heights

# ISO 4288 Table 1 (non-periodic profiles): Ra range (um) -> lambda_c (mm);
# ISO 3274 Table 1: lambda_c -> lambda_s (um) and maximum tip radius (um).
ISO_BANDS = (
    # Ra_lo,  Ra_hi,  lambda_c mm, lambda_s um, r_tip um
    (0.0,     0.02,   0.08,        2.5,         2.0),
    (0.02,    0.1,    0.25,        2.5,         2.0),
    (0.1,     2.0,    0.8,         2.5,         2.0),
    (2.0,     10.0,   2.5,         8.0,         5.0),
    (10.0,    math.inf, 8.0,       25.0,        10.0),
)


@dataclass(frozen=True)
class StylusBand:
    """A stylus measurement bandwidth: Gaussian high-pass at lambda_c, low-pass at lambda_s."""

    lambda_c: float        # m, long-wavelength cutoff (roughness / waviness split)
    lambda_s: float        # m, short-wavelength cutoff
    tip_radius: float      # m, ISO 3274 maximum tip radius for this band (reported only)
    source: str = "ISO 4288 / ISO 3274"

    def power_weight(self, q: np.ndarray) -> np.ndarray:
        """Fraction of PSD power the band passes at wavenumber q (amplitude transmission squared)."""
        q = np.asarray(q, float)
        lam = np.where(q > 0, 2 * np.pi / np.maximum(q, 1e-300), np.inf)
        high = 1.0 - np.exp(-np.pi * (ALPHA * self.lambda_c / lam) ** 2)
        low = np.exp(-np.pi * (ALPHA * self.lambda_s / lam) ** 2)
        return (high * low) ** 2

    @property
    def q_lo(self) -> float:
        """Wavenumber below which the band passes < 1 % of the power."""
        return 2 * np.pi / self.lambda_c * 0.12

    @property
    def q_hi(self) -> float:
        """Wavenumber above which the band passes < 1e-6 of the power."""
        return 2 * np.pi / self.lambda_s * 2.5


def iso_band_for_Ra(Ra_um: float) -> StylusBand:
    """The ISO 4288 / 3274 stylus band for a profile of arithmetic roughness Ra (um)."""
    for lo, hi, lc_mm, ls_um, tip_um in ISO_BANDS:
        if lo < Ra_um <= hi or (Ra_um <= 0 and lo == 0.0):
            return StylusBand(lc_mm * 1e-3, ls_um * 1e-6, tip_um * 1e-6)
    lo, hi, lc_mm, ls_um, tip_um = ISO_BANDS[-1]
    return StylusBand(lc_mm * 1e-3, ls_um * 1e-6, tip_um * 1e-6)


# --------------------------------------------------------------------------
# Spectra
# --------------------------------------------------------------------------

@dataclass
class ProfilePSD:
    """A tabulated one-sided profile PSD C1(q) on q > 0, with optional power-law tails.

    `tail_lo` / `tail_hi` are (C_ref, q_ref, exponent) power laws used outside
    the tabulated range when integration needs it; None means zero there.
    """

    q: np.ndarray
    C: np.ndarray
    source: str = ""
    tail_lo: tuple[float, float, float] | None = None
    tail_hi: tuple[float, float, float] | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        q = np.asarray(self.q, float)
        C = np.asarray(self.C, float)
        keep = (q > 0) & np.isfinite(C) & (C > 0)
        order = np.argsort(q[keep])
        self.q, self.C = q[keep][order], C[keep][order]
        if self.q.size < 4:
            raise ValueError("a PSD needs at least 4 positive points")

    @property
    def q_min(self) -> float:
        return float(self.q[0])

    @property
    def q_max(self) -> float:
        return float(self.q[-1])

    def evaluate(self, q: np.ndarray) -> np.ndarray:
        """C1 at q: log-log interpolation inside, power-law tails (or 0) outside."""
        q = np.asarray(q, float)
        out = np.zeros_like(q)
        inside = (q >= self.q_min) & (q <= self.q_max)
        out[inside] = np.exp(np.interp(np.log(q[inside]), np.log(self.q), np.log(self.C)))
        for tail, mask in ((self.tail_lo, q < self.q_min), (self.tail_hi, q > self.q_max)):
            if tail is not None and mask.any():
                C0, q0, p = tail
                out[mask] = C0 * (q[mask] / q0) ** p
        return out

    def fit_power_law(self, q_lo: float | None = None, q_hi: float | None = None
                      ) -> tuple[float, float, float]:
        """Least-squares log-log line over [q_lo, q_hi]: returns (exponent, C at q_hi, q_hi).

        A self-affine profile has exponent -(1 + 2H).
        """
        q_lo = q_lo or self.q_min
        q_hi = q_hi or self.q_max
        m = (self.q >= q_lo) & (self.q <= q_hi)
        if m.sum() < 4:
            raise ValueError("fewer than 4 PSD points in the fit range")
        lq, lC = np.log(self.q[m]), np.log(self.C[m])
        p, b = np.polyfit(lq, lC, 1)
        return float(p), float(np.exp(b + p * math.log(q_hi))), float(q_hi)

    def hurst(self, q_lo: float | None = None, q_hi: float | None = None) -> float:
        p, _, _ = self.fit_power_law(q_lo, q_hi)
        return (-p - 1.0) / 2.0


def psd_from_table(q, C, *, convention: str = "openkapitza", source: str = "table") -> ProfilePSD:
    """A tabulated profile PSD, e.g. exported from contact.engineering or Gwyddion.

    `convention="jacobs2017"` takes the one-sided 1D PSD of Jacobs, Junge &
    Pastewka (2017), Eq. 2 (h_rms^2 = (1/pi) integral_0 C dq, C = |h~|^2 / L),
    which is 2 pi times ours; "openkapitza" is the module's own convention.
    q in rad/m, C in m^3.
    """
    C = np.asarray(C, float)
    if convention == "jacobs2017":
        C = C / (2 * np.pi)
    elif convention != "openkapitza":
        raise ValueError('convention must be "openkapitza" or "jacobs2017"')
    return ProfilePSD(np.asarray(q, float), C, source=source,
                      meta=dict(convention=convention))


def self_affine_psd(*, H: float, h_rms: float, q_r: float, q_s: float,
                    q_L: float | None = None, n: int = 2000) -> ProfilePSD:
    """Parametric self-affine profile PSD: flat below the roll-off q_r, then q^-(1+2H) up to q_s.

    `h_rms` is the rms height of the whole spectrum (q_L to q_s); q_L (default
    q_r / 10) is the longest wavelength present. This is the 1D (line-scan)
    convention; a 2D spectrum C2 ~ q^-2(1+H) gives the same H.
    """
    if not 0.0 < H < 1.0:
        raise ValueError("Hurst exponent must be in (0, 1)")
    if not 0 < q_r < q_s:
        raise ValueError("need 0 < q_r < q_s")
    q_L = q_L or q_r / 10.0
    q = np.geomspace(q_L, q_s, n)
    shape = np.where(q < q_r, 1.0, (q / q_r) ** (-(1.0 + 2.0 * H)))
    h2_unit = 2.0 * _trapz(shape, q)
    C = shape * h_rms ** 2 / h2_unit
    return ProfilePSD(q, C, source=f"self-affine H={H:g}",
                      meta=dict(H=H, q_r=q_r, q_s=q_s, q_L=q_L, h_rms=h_rms))


def _detrend(z: np.ndarray) -> np.ndarray:
    x = np.arange(z.size, dtype=float)
    a, b = np.polyfit(x, z, 1)
    return z - (a * x + b)


def psd_from_profiles(profiles, dx: float, *, source: str = "profile") -> ProfilePSD:
    """Average one-sided PSD of one or more equally spaced line profiles (heights in m).

    Each profile is detrended (linear) and Hann-windowed; the window's power
    loss is corrected so that 2 * sum(C dq) equals the detrended variance.
    The zero and Nyquist bins and the lowest non-zero bin (window leakage)
    are dropped.
    """
    if isinstance(profiles, np.ndarray) and profiles.ndim == 1:
        profiles = [profiles]
    acc = None
    count = 0
    N0 = None
    for z in profiles:
        z = np.asarray(z, float)
        ok = np.isfinite(z)
        if ok.sum() < 16 or ok.mean() < 0.9:
            continue                  # mostly missing: skip the line
        if not ok.all():              # fill dropouts in place, keeping the pitch
            i = np.arange(z.size)
            z = np.interp(i, i[ok], z[ok])
        if N0 is None:
            N0 = z.size
        if z.size != N0:
            z = z[:N0] if z.size > N0 else None
            if z is None:
                continue
        zd = _detrend(z)
        w = np.hanning(N0)
        W = np.mean(w ** 2)
        F = np.fft.rfft(zd * w)
        P = (dx / (2 * np.pi * N0 * W)) * np.abs(F) ** 2
        acc = P if acc is None else acc + P
        count += 1
    if acc is None:
        raise ValueError("no usable profile (need >= 16 finite points)")
    acc /= count
    q = 2 * np.pi * np.fft.rfftfreq(N0, d=dx)
    sl = slice(2, -1)                 # drop DC, first (leaky) bin, Nyquist
    return ProfilePSD(q[sl], acc[sl], source=source,
                      meta=dict(dx=dx, n_points=N0, n_profiles=count,
                                length=N0 * dx))


def psd_from_map(Z: np.ndarray, dx: float, dy: float | None = None, *,
                 source: str = "map") -> ProfilePSD:
    """Line-scan PSD of a height map (m): rows along x, plus columns along y when the pitch matches.

    Isotropy is assumed (and checked loosely: rows and columns are averaged
    only when dy == dx; otherwise rows alone are used).
    """
    Z = np.asarray(Z, float)
    if Z.ndim != 2:
        raise ValueError("a height map must be 2-D")
    dy = dx if dy is None else dy
    rows = list(Z)
    if math.isclose(dx, dy, rel_tol=1e-6) and Z.shape[0] == Z.shape[1]:
        rows += list(Z.T)
    psd = psd_from_profiles(rows, dx, source=source)
    psd.meta.update(map_shape=Z.shape)
    return psd


# --------------------------------------------------------------------------
# Cleaning: spikes and dropouts (D-2, KB 54)
# --------------------------------------------------------------------------

DESPIKE_K = 6.0          # residual threshold in robust standard deviations
HEIGHT_K = 3.0           # ... and in robust height spreads


def _median_filter(Z: np.ndarray, w: int) -> np.ndarray:
    """Local median over a w (1-D) or w x w (2-D) window, edges reflected; numpy only."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    h = w // 2
    if Z.ndim == 1:
        return np.median(swv(np.pad(Z, h, mode="reflect"), w), axis=-1)
    P = np.pad(Z, h, mode="reflect")
    out = np.empty_like(Z)
    rows = max(1, 4_000_000 // (Z.shape[1] * w * w))       # bound the memory
    for r0 in range(0, Z.shape[0], rows):
        r1 = min(Z.shape[0], r0 + rows)
        win = swv(P[r0:r1 + 2 * h], (w, w))
        out[r0:r1] = np.median(win.reshape(win.shape[0], win.shape[1], -1), axis=-1)
    return out


def despike(Z: np.ndarray, *, k: float = DESPIKE_K, window: int = 5,
            passes: int = 2) -> tuple[np.ndarray, float]:
    """Remove isolated spikes and fill dropouts in a profile or height map.

    Optical profilers (white-light, confocal) return single-pixel or
    small-cluster spikes at steep walls and on dust, and NaN dropouts where no
    signal came back; one spike of 100 sigma carries more slope^2 than the rest
    of the map. A point is a spike when it departs from the local median
    (`window` points, or `window` x `window` pixels) by more than `k` robust
    standard deviations (1.4826 x MAD) of all such departures AND by more than
    3 robust height spreads, so the steep walls of a rough surface survive. Spikes and NaNs
    are replaced by the local median; two passes with a growing window catch
    small clusters. Real pits and peaks wider than the window are kept.

    Returns the cleaned array and the fraction of points replaced.
    """
    Z = np.array(Z, float)
    bad_total = ~np.isfinite(Z)
    if bad_total.all():
        raise ValueError("no finite heights")
    if bad_total.any():
        Z[bad_total] = np.nanmedian(Z)
    spread = 1.4826 * np.median(np.abs(Z - np.median(Z)))
    w = window
    for _ in range(passes):
        med = _median_filter(Z, w)
        r = Z - med
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        if mad <= 0:
            break
        # a spike must stand out both locally and against the height spread,
        # so steep but real walls of a rough surface are kept
        spikes = (np.abs(r) > k * mad) & (np.abs(r) > HEIGHT_K * spread)
        if not spikes.any():
            break
        Z[spikes] = med[spikes]
        bad_total |= spikes
        w = 2 * w - 1
    # dropouts first set to the global median: replace by the local median now
    if bad_total.any():
        med = _median_filter(Z, w)
        Z[bad_total] = med[bad_total]
    return Z, float(bad_total.mean())


# --------------------------------------------------------------------------
# Stitching spectra from several instruments (D-1, KB 54)
# --------------------------------------------------------------------------

STITCH_MISMATCH_WARN = 3.0     # C ratio between instruments in their overlap


def reliable_window(psd: ProfilePSD, *, low_bins: int = 0, high_fraction: float = 0.5
                    ) -> tuple[float, float]:
    """q range where a measured spectrum is trusted.

    Low end: the first retained bin (`psd_from_profiles` already drops the
    leaky lowest one), or `low_bins` further in. High end: half the Nyquist wavenumber, where pixel averaging,
    the optical transfer function or the tip begin to cut the spectrum
    (Jacobs, Junge & Pastewka 2017 discuss the tip limit). A spectrum from a
    table or model is trusted over its whole range.
    """
    if "dx" not in psd.meta:
        return psd.q_min, psd.q_max
    q_lo = psd.q[min(low_bins, psd.q.size - 1)]
    q_hi = max(q_lo * 1.5, high_fraction * np.pi / psd.meta["dx"])
    return float(q_lo), float(min(q_hi, psd.q_max))


def stitch_psds(psds, flags: FlagSet | None = None, *, side: str = "",
                n_per_decade: int = 40) -> ProfilePSD:
    """One spectrum from several instruments' spectra of the same surface.

    Each spectrum is cut to its reliable window and the windows are merged on a
    common log-spaced grid; where windows overlap, log C is averaged with
    weights that fall to near zero at each window's edges. The
    overlap is also where instruments can be compared: a median C ratio beyond
    3x between two of them is flagged (calibration, filtering, or a scan that
    flattened away its long wavelengths). The stitched spectrum then gives the
    stylus band with far less extrapolation than any single instrument.
    """
    flags = flags if flags is not None else FlagSet()
    psds = list(psds)
    if len(psds) < 2:
        raise ValueError("stitching needs two or more spectra")
    wins = [reliable_window(p) for p in psds]
    lo, hi = min(w[0] for w in wins), max(w[1] for w in wins)
    n = max(8, int(n_per_decade * math.log10(hi / lo)) + 1)
    q = np.geomspace(lo, hi, n)
    logs = np.full((len(psds), n), np.nan)
    wts = np.zeros((len(psds), n))
    for i, (p, (a, b)) in enumerate(zip(psds, wins)):
        m = (q >= a) & (q <= b)
        logs[i, m] = np.log(p.evaluate(q[m]))
        # trust falls toward a window's edges (leakage below, smoothing above):
        # weight by log-distance to the nearer edge, so transitions are smooth
        wts[i, m] = np.minimum(np.log(q[m] / a), np.log(b / q[m])) + 0.05
    cover = np.isfinite(logs).sum(0)
    keep = cover > 0
    C = np.exp(np.nansum(np.nan_to_num(logs[:, keep]) * wts[:, keep], axis=0)
               / wts[:, keep].sum(0))
    worst = 1.0
    pair = None
    for i in range(len(psds)):
        for j in range(i + 1, len(psds)):
            both = np.isfinite(logs[i]) & np.isfinite(logs[j])
            if both.sum() >= 3:
                r = float(np.exp(abs(np.median(logs[i, both] - logs[j, both]))))
                if r > worst:
                    worst, pair = r, (psds[i].source, psds[j].source)
    gaps = int(((cover == 0) & (q > lo) & (q < hi)).sum())
    names = ", ".join(p.source or f"#{k}" for k, p in enumerate(psds))
    out = ProfilePSD(q[keep], C, source=f"stitched({names})",
                     meta=dict(stitched=len(psds), windows=wins, mismatch=worst,
                               gap_points=gaps,
                               length=max(p.meta.get("length", 0) for p in psds),
                               despiked_fraction=max(p.meta.get("despiked_fraction", 0.0)
                                                     for p in psds)))
    sev = Severity.WARNING if worst > STITCH_MISMATCH_WARN else Severity.INFO
    flags.add(
        Code.SLOPE_FROM_PSD, sev,
        f"Surface {side}: spectra of {len(psds)} instruments stitched "
        f"({2 * np.pi / hi * 1e6:.3g} um to {2 * np.pi / lo * 1e6:.3g} um wavelength)."
        + (f" Where they overlap they differ by up to {worst:.1f}x in power "
           f"({pair[0]} vs {pair[1]}), so at least one is mis-scaled or over-filtered."
           if pair and sev > Severity.INFO else "")
        + (f" {gaps} grid points between the windows are bridged by interpolation."
           if gaps else ""),
        remedy=("Check each instrument's calibration and processing (plane or line "
                "flattening, filters); drop the outlying one or give the stylus trace."
                if sev > Severity.INFO else None),
        side=side, n_instruments=len(psds), mismatch=worst)
    return out


# --------------------------------------------------------------------------
# Moments and the stylus-equivalent pair
# --------------------------------------------------------------------------

def band_moments(psd: ProfilePSD, band: StylusBand | None = None, *,
                 n: int = 4000) -> dict:
    """h_rms and slope_rms passed by `band` (None: unfiltered) and the share from the tails.

    Integrates on a log grid from below q_min (or the band's floor) to above
    q_max (or the band's ceiling). Outside the tabulated range the PSD uses its
    tails if set, else zero; the share of each moment that came from outside
    the data is returned so the caller can flag extrapolation.
    """
    lo = min(psd.q_min, band.q_lo) if band else psd.q_min
    hi = max(psd.q_max, band.q_hi) if band else psd.q_max
    if band:
        lo = max(lo, band.q_lo * 1e-2)
        hi = min(hi, band.q_hi * 4)
    q = np.geomspace(lo, hi, n)
    C = psd.evaluate(q)
    w = band.power_weight(q) if band else np.ones_like(q)
    outside = (q < psd.q_min) | (q > psd.q_max)
    h2 = 2 * _trapz(w * C, q)
    s2 = 2 * _trapz(w * C * q ** 2, q)
    h2_out = 2 * _trapz(np.where(outside, w * C, 0.0), q)
    s2_out = 2 * _trapz(np.where(outside, w * C * q ** 2, 0.0), q)
    return dict(h_rms=math.sqrt(max(h2, 0.0)), slope_rms=math.sqrt(max(s2, 0.0)),
                h_extrapolated=h2_out / h2 if h2 > 0 else 0.0,
                slope_extrapolated=s2_out / s2 if s2 > 0 else 0.0)


@dataclass
class StylusEquivalent:
    """Result of `stylus_equivalent`: CMY inputs plus what the instrument saw."""

    sigma: Quantity                 # rms height in the stylus band, m
    m: Quantity                     # mean absolute profile slope in the stylus band
    band: StylusBand
    sigma_full: float               # rms height of the data as given, m
    m_full: float                   # mean absolute slope of the data as given
    hurst: float | None
    slope_extrapolated: float       # share of the band's slope^2 from outside the data
    height_extrapolated: float
    m_upper: float | None = None    # with a roll-off-free (power-law) low end: upper bound
    sigma_upper: float | None = None
    m_each: tuple[float, ...] = ()  # per-map slopes when several maps were combined
    sigma_each: tuple[float, ...] = ()

    @property
    def n_maps(self) -> int:
        return max(len(self.m_each), 1)

    @property
    def m_spread(self) -> float:
        """Largest over smallest per-map slope (1.0 for a single map)."""
        if len(self.m_each) < 2 or min(self.m_each) <= 0:
            return 1.0
        return max(self.m_each) / min(self.m_each)

    @property
    def slope_ratio(self) -> float:
        """Unfiltered over stylus-equivalent slope: the over-prediction CMY would suffer."""
        return self.m_full / self.m.si if self.m.si > 0 else math.inf

    def summary(self) -> str:
        H = f"H = {self.hurst:.2f}, " if self.hurst is not None else ""
        return (f"stylus-equivalent sigma = {self.sigma.si * 1e6:.4g} um, "
                f"m = {self.m.si:.4g} (band {self.band.lambda_s * 1e6:g} um - "
                f"{self.band.lambda_c * 1e3:g} mm); as measured sigma = "
                f"{self.sigma_full * 1e6:.4g} um, m = {self.m_full:.4g} "
                f"({self.slope_ratio:.2f}x); {H}"
                f"{self.slope_extrapolated:.0%} of the band's slope extrapolated")


def _attach_tails(psd: ProfilePSD, band: StylusBand, low: str = "flat"
                  ) -> tuple[ProfilePSD, float | None]:
    """Give `psd` power-law tails where the band reaches past the data; return it and H.

    H is fitted over the last decade of data below the band's short cutoff
    2 pi / lambda_s (or the data's end, if sooner): that is the decade that
    sets the slope, and it keeps an instrument noise floor or a spectrum cut
    off above lambda_s out of the fit.
    """
    q_top = min(psd.q_max, 2 * np.pi / band.lambda_s)
    q_bot = max(psd.q_min, q_top / 10.0)
    H = None
    p = None
    if ((psd.q >= q_bot) & (psd.q <= q_top)).sum() >= 4:
        p, Cref, qref = psd.fit_power_law(q_bot, q_top)
        H = (-p - 1.0) / 2.0
    tail_hi = tail_lo = None
    if band.q_hi > psd.q_max and p is not None:
        Cend = float(psd.evaluate(np.array([psd.q_max]))[0])
        tail_hi = (Cend, psd.q_max, p)
    if band.q_lo < psd.q_min:
        # Below the data nothing is known. "flat" holds the spectrum flat (as if
        # the roll-off sat at the data's longest wavelength): the smallest
        # moments consistent with the data, a LOWER bound. "power" continues the
        # first decade's power law, clamped to the self-affine range
        # (exponent -1 to -3): no roll-off at all, an UPPER bound. Slope barely
        # depends on this end unless the data start near or above lambda_s.
        C_start = float(psd.C[:3].mean())
        expo = 0.0
        if low == "power":
            q_hi_fit = min(psd.q_max, psd.q_min * 10.0)
            try:
                pl, _, _ = psd.fit_power_law(psd.q_min, q_hi_fit)
            except ValueError:
                pl = -1.0
            expo = float(np.clip(pl, -3.0, -1.0))
        tail_lo = (C_start, psd.q_min, expo)
    out = ProfilePSD(psd.q, psd.C, source=psd.source, tail_lo=tail_lo,
                     tail_hi=tail_hi, meta=dict(psd.meta))
    return out, H


def stylus_equivalent(psd: ProfilePSD, flags: FlagSet | None = None, *,
                      band: StylusBand | None = None, side: str = "",
                      instrument: str | None = None) -> StylusEquivalent:
    """The (sigma, m) a stylus profilometer would report for this surface, for CMY.

    With no `band`, the ISO 4288 band is chosen from the surface's own Ra,
    iterating because Ra itself depends on the band (converges in 2-3 steps).
    Where the band reaches past the data, the PSD is extended with a power
    law fitted to its last decade and the extrapolated share is flagged.
    """
    flags = flags if flags is not None else FlagSet()
    full = band_moments(psd, None)
    chosen = band
    if chosen is None:
        chosen = iso_band_for_Ra(full["h_rms"] * RA_OVER_RQ * 1e6)
        for _ in range(5):
            ext, _ = _attach_tails(psd, chosen)
            mom = band_moments(ext, chosen)
            nxt = iso_band_for_Ra(mom["h_rms"] * RA_OVER_RQ * 1e6)
            if nxt == chosen:
                break
            chosen = nxt
    ext, H = _attach_tails(psd, chosen)
    mom = band_moments(ext, chosen)
    up = band_moments(_attach_tails(psd, chosen, low="power")[0], chosen)

    m_band = mom["slope_rms"] * MEAN_ABS_OVER_RMS
    m_full = full["slope_rms"] * MEAN_ABS_OVER_RMS
    xs, xh = mom["slope_extrapolated"], mom["h_extrapolated"]
    conf = Confidence.MEDIUM if max(xs, xh) < 0.2 else Confidence.LOW
    rel_unc = 0.15 + 0.5 * xs        # PSD scatter + extrapolation
    note = (f"PSD route ({psd.source}); band lambda_s = {chosen.lambda_s * 1e6:g} um, "
            f"lambda_c = {chosen.lambda_c * 1e3:g} mm ({chosen.source})")
    sigma_q = Quantity(si=mom["h_rms"], unit="m", uncertainty=mom["h_rms"] * (0.10 + 0.5 * xh),
                       provenance=Provenance.COMPUTED, confidence=conf,
                       citation="ISO 4288 / ISO 3274 band, ISO 16610-21 Gaussian filter",
                       note=note, name="sigma")
    m_q = Quantity(si=m_band, unit="-", uncertainty=m_band * rel_unc,
                   provenance=Provenance.COMPUTED, confidence=conf,
                   citation="Persson et al. 2005; Jacobs, Junge & Pastewka 2017 (slope from PSD moments)",
                   note=note + "; mean |slope| = sqrt(2/pi) * rms (Gaussian slopes)",
                   name="asperity_slope")
    res = StylusEquivalent(sigma=sigma_q, m=m_q, band=chosen,
                           sigma_full=full["h_rms"], m_full=m_full, hurst=H,
                           slope_extrapolated=xs, height_extrapolated=xh,
                           m_upper=up["slope_rms"] * MEAN_ABS_OVER_RMS,
                           sigma_upper=up["h_rms"])

    sev = Severity.INFO
    if xs >= 0.95:
        sev = Severity.CRITICAL
    elif max(xs, xh) >= 0.5:
        sev = Severity.WARNING
    elif max(xs, xh) >= 0.2:
        sev = Severity.CAUTION
    flags.add(
        Code.SLOPE_FROM_PSD, sev,
        (f"Surface {side}: the data ({2 * np.pi / psd.q_min * 1e6:.3g} um long) do not "
         f"reach the stylus band's {chosen.lambda_s * 1e6:g} um short cutoff, so the slope "
         f"is almost entirely extrapolated and is not usable. " if xs >= 0.95 else "")
        + f"Surface {side} roughness and slope taken from its spectrum through a "
        f"stylus band: {res.summary()}."
        + (f" The data reach only {2 * np.pi / psd.q_min * 1e6:.3g} um of wavelength, short of "
           f"the band's {chosen.lambda_c * 1e3:g} mm cutoff, so {xh:.0%} of sigma^2 is "
           f"extrapolated and sigma is a lower bound (h_c too high in proportion)."
           if xh >= 0.2 else "")
        + (f" Without a roll-off below the data (power-law continuation) the band would "
           f"give sigma = {res.sigma_upper * 1e6:.3g} um and m = {res.m_upper:.3g}: the "
           f"true values lie between."
           if max(xs, xh) >= 0.2 and res.m_upper else "")
        + (f" The data stop above the band's short cutoff, so {xs:.0%} of the slope^2 comes "
           f"from a power law fitted to the last decade (H = {H:.2f})."
           if xs >= 0.2 and H is not None else ""),
        remedy=("Give sigma from a stylus trace (>= 5 lambda_c long) and keep the slope from "
                "this spectrum, or stitch AFM and profilometer spectra, so nothing is "
                "extrapolated."
                if sev > Severity.INFO else None),
        side=side, instrument=instrument, slope_ratio=res.slope_ratio,
        slope_extrapolated=xs, height_extrapolated=xh, hurst=H,
        lambda_c=chosen.lambda_c, lambda_s=chosen.lambda_s)
    if res.slope_ratio > 2.0:
        flags.add(
            Code.SLOPE_INSTRUMENT, Severity.INFO,
            f"Surface {side}: the data as measured have a slope {res.slope_ratio:.1f}x the "
            f"stylus-equivalent one. Using the measured slope directly in CMY would "
            f"over-predict h_c by about that factor; the stylus-equivalent value is used.",
            instrument=instrument, slope_ratio=res.slope_ratio)
    clean = psd.meta.get("clean_psd")
    if clean is not None:
        mc = stylus_equivalent(clean, None, band=chosen).m.si
        frac = psd.meta.get("spike_fraction", 0.0)
        change = mc / res.m.si if res.m.si > 0 else 1.0
        if abs(math.log(change)) > math.log(1.2):
            res.m = res.m.with_(uncertainty=math.hypot(res.m.uncertainty or 0.0,
                                                       abs(res.m.si - mc)))
            flags.add(
                Code.SLOPE_FROM_PSD, Severity.CAUTION,
                f"Surface {side}: {frac:.2%} of the map's points are spikes or dropouts, "
                f"and they carry much of its slope: with them m = {res.m.si:.3g}, without "
                f"them m = {mc:.3g} ({change:.2f}x). They may be artefacts (optical "
                f"spikes at steep walls, noise) or real particles a stylus would also "
                f"touch; the data cannot tell. The uncertainty now spans both.",
                remedy="Look at the map: isolated one-pixel needles are artefacts (reload "
                       "with clean=True); rounded bumps several pixels wide are real.",
                side=side, spike_fraction=frac, m_despiked=mc)
    frac = psd.meta.get("despiked_fraction", 0.0)
    if frac > 0.001:
        flags.add(
            Code.SLOPE_FROM_PSD, Severity.CAUTION if frac > 0.05 else Severity.INFO,
            f"Surface {side}: {frac:.1%} of the height points were spikes or dropouts and "
            f"were replaced by the local median before the spectrum was taken."
            + (" That much repair means the measurement struggled (steep walls, low "
               "reflectivity); the slope is less certain." if frac > 0.05 else ""),
            remedy=("Use a lower magnification or a stylus trace for this surface."
                    if frac > 0.05 else None),
            side=side, despiked_fraction=frac)
    if H is not None and not 0.0 < H < 1.0:
        flags.add(
            Code.SLOPE_FROM_PSD, Severity.CAUTION,
            f"Surface {side}: the fitted spectral slope gives H = {H:.2f}, outside the "
            f"self-affine range (0, 1). The tail extrapolation may be unreliable (noise "
            f"floor, tip artefacts or a periodic finish).",
            remedy="Check the high-q end of the PSD for a noise floor and trim it.",
            hurst=H)
    return res


# Validation (KB 52): clean maps >= 20 um land within 1.1-1.6x of the stylus
# slope, but single AFM maps of the same sample scatter 0.1-3.6x from scan
# processing and drift, which no single spectrum can reveal.
MULTI_MAP_SPREAD_WARN = 2.0


def stylus_equivalent_multi(psds, flags: FlagSet | None = None, *,
                            band: StylusBand | None = None, side: str = "",
                            instrument: str | None = None) -> StylusEquivalent:
    """Stylus-equivalent (sigma, m) from one or more maps of the same surface.

    All maps go through one band (given, or the ISO band most of them choose).
    Maps whose band slope is almost all extrapolated are dropped when others
    remain. The result is the map with the median slope, with the per-map
    values, their spread and an uncertainty widened to cover them. A single
    map is flagged: on real data one map can be off by 3x for reasons its
    spectrum does not show.
    """
    flags = flags if flags is not None else FlagSet()
    psds = list(psds) if isinstance(psds, (list, tuple)) else [psds]
    if not psds:
        raise ValueError("no topography given")
    if len(psds) == 1:
        res = stylus_equivalent(psds[0], flags, band=band, side=side, instrument=instrument)
        flags.add(
            Code.SLOPE_FROM_PSD, Severity.CAUTION,
            f"Surface {side}: the slope comes from a single map. On real surfaces "
            f"measured both ways, single AFM maps differed from the stylus slope by "
            f"0.1-3.6x (scan processing, drift, tip), while clean maps of 20 um or "
            f"more agreed within 1.1-1.6x; one map cannot tell which case it is.",
            remedy="Give two or more maps from different sites, ideally from two "
                   "instruments (e.g. AFM and optical), so their spread can be checked.",
            side=side, n_maps=1)
        return res
    if band is None:
        from collections import Counter
        bands = [stylus_equivalent(p, None).band for p in psds]
        band = Counter(bands).most_common(1)[0][0]
    trial = [stylus_equivalent(p, FlagSet(), band=band) for p in psds]
    keep = [i for i, r in enumerate(trial) if r.slope_extrapolated < 0.95] or list(range(len(psds)))
    dropped = len(psds) - len(keep)
    ms = np.array([trial[i].m.si for i in keep])
    pick = keep[int(np.argsort(ms)[(len(keep) - 1) // 2])]
    res = stylus_equivalent(psds[pick], flags, band=band, side=side, instrument=instrument)
    m_each = tuple(float(trial[i].m.si) for i in keep)
    s_each = tuple(float(trial[i].sigma.si) for i in keep)
    half = (max(m_each) - min(m_each)) / 2
    res.m = res.m.with_(uncertainty=math.hypot(res.m.uncertainty or 0.0, half),
                        note=(res.m.note or "") + f"; median of {len(keep)} maps "
                        f"(m {min(m_each):.3g}-{max(m_each):.3g})")
    hs = (max(s_each) - min(s_each)) / 2
    res.sigma = res.sigma.with_(uncertainty=math.hypot(res.sigma.uncertainty or 0.0, hs))
    res.m_each, res.sigma_each = m_each, s_each
    spread = res.m_spread
    sev = Severity.WARNING if spread > MULTI_MAP_SPREAD_WARN else Severity.INFO
    flags.add(
        Code.SLOPE_FROM_PSD, sev,
        f"Surface {side}: slope from {len(keep)} maps, median m = {res.m.si:.3g}, "
        f"range {min(m_each):.3g}-{max(m_each):.3g} ({spread:.1f}x)."
        + (f" {dropped} map(s) too short for the band were left out." if dropped else "")
        + (" The maps disagree by more than 2x, so at least one is unreliable "
           "(processing, drift or an unrepresentative site); h_c carries that range."
           if sev > Severity.INFO else ""),
        remedy=("Check the outlying maps' processing (plane or line flattening removes "
                "long-wavelength power), or add a map from a second instrument."
                if sev > Severity.INFO else None),
        side=side, n_maps=len(keep), m_spread=spread)
    return res


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------

_UNITS = {"m": 1.0, "mm": 1e-3, "um": 1e-6, "µm": 1e-6, "nm": 1e-9, "pm": 1e-12}


def load_topography(path: str | Path, *, dx_um: float | None = None,
                    height_unit: str = "um", length_unit: str = "um",
                    clean: bool | None = None) -> ProfilePSD:
    """Read a profile or height map and return its line-scan PSD.

    Supported, by content:
    - two numeric columns: position, height (a stylus or optical line profile);
    - one numeric column: heights at a constant pitch `dx_um`;
    - a numeric matrix (> 2 columns): a height map with pixel size `dx_um`
      (AFM, optical profiler, Gwyddion "export as text").
    - `.npy`: 1-D profile or 2-D map, pitch `dx_um`.
    Lines starting with '#', ';' or a letter are treated as header and skipped.
    Units: `height_unit` and `length_unit` from m, mm, um, nm, pm.
    Spikes (`despike`): `clean=True` removes them, `clean=False` leaves the
    data alone, and the default (None) keeps the data as measured but, for
    maps, also attaches the despiked spectrum as `meta["clean_psd"]`.
    `stylus_equivalent` then reports both slopes when they differ: a spike
    can be an optical artefact or a real particle (PVD droplets, dust) that a
    stylus would also feel, and the data alone cannot tell which (KB 54).
    """
    p = Path(path)
    hs = _UNITS[height_unit]
    ls = _UNITS[length_unit]
    if p.suffix.lower() == ".npy":
        data = np.load(p)
        if dx_um is None:
            raise ValueError("an .npy file needs dx_um (pixel / sample pitch)")
        dx = dx_um * 1e-6
        if data.ndim == 1:
            return _profile(data * hs, dx, p.name, clean)
        return _map(data * hs, dx, p.name, clean)

    rows = []
    for line in p.read_text(errors="replace").splitlines():
        s = line.strip()
        if not s or s[0] in "#;" or s[0].isalpha():
            continue
        parts = s.replace(",", " ").replace(";", " ").replace("\t", " ").split()
        try:
            rows.append([float(v) for v in parts])
        except ValueError:
            continue
    if not rows:
        raise ValueError(f"no numeric data in {p.name}")
    width = max(set(len(r) for r in rows), key=[len(r) for r in rows].count)
    arr = np.array([r for r in rows if len(r) == width], float)
    if width == 1:
        if dx_um is None:
            raise ValueError("a single-column profile needs dx_um (sample pitch)")
        return _profile(arr[:, 0] * hs, dx_um * 1e-6, p.name, clean)
    if width == 2:
        x = arr[:, 0] * ls
        dxs = np.diff(x)
        if not np.all(dxs > 0) or np.std(dxs) > 0.01 * np.mean(dxs):
            raise ValueError(f"{p.name}: positions must increase at a constant pitch")
        return _profile(arr[:, 1] * hs, float(np.mean(dxs)), p.name, clean)
    if dx_um is None:
        raise ValueError(f"{p.name} looks like a height map; give dx_um (pixel size)")
    return _map(arr * hs, dx_um * 1e-6, p.name, clean)


def _profile(z, dx, name, clean):
    if not clean:
        return psd_from_profiles(z, dx, source=name)
    z, frac = despike(z)
    psd = psd_from_profiles(z, dx, source=name)
    psd.meta["despiked_fraction"] = frac
    return psd


def _map(Z, dx, name, clean):
    if clean is False:
        return psd_from_map(Z, dx, source=name)
    Zc, frac = despike(Z)
    if clean:
        psd = psd_from_map(Zc, dx, source=name)
        psd.meta["despiked_fraction"] = frac
        return psd
    psd = psd_from_map(Z, dx, source=name)
    if frac > 0:
        psd.meta["clean_psd"] = psd_from_map(Zc, dx, source=name + " (despiked)")
        psd.meta["spike_fraction"] = frac
    return psd
