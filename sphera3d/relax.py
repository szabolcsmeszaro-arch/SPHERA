"""Relaxation of a 3D model: diagnostics sampled during the run, the relaxation criteria, the end-of-run report, the
run-until-relaxed stop test and the relaxation pages (PNG, <= 3 x 2 panels each) drawn with the frames.

A model is relaxed when, over a test window, nothing in it drifts any more:

* Teff has no trend: the drift of a straight-line fit across the window and the difference between the means of
  its two halves are within relax_trend_sigma (2.5) times their statistical errors, or within the tolerance:
  relax_teff_tol x Teff for the halves and twice that for the drift (a steady linear trend changes the series by
  twice the halves' difference across the window), whichever is larger. Statistical errors use the number of
  independent samples N_eff = window / integrated autocorrelation time of the series (granulation makes
  neighbouring samples correlated). Every steadiness test below uses the same pair of limits, with 2 sigma unless
  stated otherwise. (Monte Carlo of steady red noise like these series: a nominal 2 sigma test fails 11-36% of the
  time by chance, because N_eff is overestimated and two tests are combined; 2.5 sigma about half as often.)
* Teff is known well enough: its error of the mean over the window is <= relax_teff_error x Teff.
* box in a star - energy flux constant with depth: the window-averaged total flux F_rad + F_enth + F_kin of the
  horizontal planes deviates from the flux leaving the top by <= relax_flux_tol everywhere between the bottom
  heating layer and the top. F_rad(z) = F_top + int_z^top <Q_rad> dz (energy conservation of the radiation,
  periodic sides), F_enth = <rho v_z h> - <rho v_z> <h> (h = e + P / rho; independent of the zero point of e),
  F_kin = <rho v^2 v_z / 2>. This is the strongest test: unrelaxed layers still heat or cool.
* box in a star - mean structure steady: <T> on surfaces of constant tau_Ross (log tau = -4, -2, -1, 0, 1, 2, where
  the box covers them; tau_Ross from the opacity bins, calibrated as in export1d.py): halves within
  max(relax_trend_sigma sigma, relax_structure_tol x T), drift within max(relax_trend_sigma sigma, 2 x that).
* box in a star - entropy steady: the mean entropy just above the bottom heating layer (deep adiabat) and the
  minimum of the mean entropy profile (top of the superadiabatic layer): halves within
  max(2 sigma, relax_entropy_tol x the entropy jump s_deep - s_min), drift within max(2 sigma, 2 x that). (Until
  2026-12-21 the tolerance was a fraction of s itself, which depends on the EOS's arbitrary entropy zero point;
  the jump does not, and it is what drives the convective flux. relax_entropy_tol = 0.008 of the jump keeps the
  former 0.001 of s for the Sun.)
* velocities steady: v_rms (and the surface v_z,rms): halves within max(2 sigma, relax_vrms_tol x v), drift within
  max(2 sigma, 2 x that).
* box in a star - radial oscillation decayed: the rms of the horizontally averaged v_z at the surface, in the
  louder of the window's two halves, is <= relax_pmode_tol (0.03) x the surface v_z,rms (settled Sun runs
  0.005-0.024; the first turnover after the start 0.03-0.05; the start-up 0.16-0.3).
* star in a box - energy balance and size: the mean radiated luminosity equals the energy the core supplies within
  relax_flux_tol, L and R* do not drift (halves within max(2 sigma, relax_flux_tol / relax_radius_tol)).
* mass steady: no trend of the mass in the box: drift across the window within max(2 sigma, relax_mass_tol), halves
  within max(2 sigma, relax_mass_tol / 2). (Until 2026-12-23 the last sample of the window was compared with the
  first one. The mass of a relaxed open box wanders by about the tolerance itself - Arcturus +-0.1% - so that
  test passed or failed by chance.)
* long enough: the window spans >= relax_window_turnovers convective turnover times and the run before it
  >= relax_skip_turnovers (the start-up transient). Turnover time t_turn = D / v, the time of a one-way crossing
  of the convective part of the box at the rms velocity: box in a star D = depth below the surface (-z_bottom),
  v = v_z,rms over the layers below the surface; star in a box D = R1 - core radius, v = v_rms of the box. The
  number of turnovers is integrated over the run, N = int dt / t_turn. Ratio max(relax_window_turnovers / turnovers
  since the last re-centring (or the start), relax_skip_turnovers / turnovers before the window): it keeps falling
  below 1 as the run goes on (before 2026-12-21 it used the window's own length, which never exceeds
  relax_window_turnovers, so it stopped at 1).

Every criterion is reduced to a ratio value / allowed (<= 1: met), which the pages plot over time. Window: at the
end of a normal run the Teff averaging window (last teff_average_fraction); with run_until_relaxed (and for the
curves on the pages) the last relax_window_turnovers turnovers.

Averaging phase (run_until_relaxed with average_turnovers > 0, since 2026-12-23): when all criteria are met for the first
time the run goes on for average_turnovers turnovers, and only these are averaged (Teff, <3D> model, 1D files): the
window that passed the test still contains the drift the tolerances allow, and the first pass can be a lucky moment. The
box is not re-centred any more. At the end of the phase the criteria are evaluated over it, each with its limit times
average_margin (what happens during the phase has no effect). Not met: the run goes on and the averaging window moves
along (always the last average_turnovers turnovers; nothing starts over) until it passes, for at most average_max_extra
more turnovers; the average is made in any case, with a warning if it did not pass.
"""

import math
from typing import Dict, List, Optional

import numpy as np

SIGMA_SB = 5.670374419e-5
TAU_SUBSTEPS = 4                  # opacity look-ups per layer for tau_Ross (BoxSampler.log_tau_3d)
LOG_TAU_LEVELS = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0)

# criteria: key -> label (pages and report)
CRIT_BOX = (("teff_trend", "Teff: no trend"), ("teff_error", "Teff: error of the mean"),
            ("flux", "total flux constant with depth"), ("structure", "<T>(tau) steady"),
            ("entropy", "entropy (deep, minimum) steady"), ("vrms", "v_rms steady"),
            ("pmode", "radial oscillation decayed"), ("mass", "mass steady"), ("duration", "turnovers covered"))
CRIT_GLOBAL = (("teff_trend", "Teff: no trend"), ("teff_error", "Teff: error of the mean"),
               ("energy", "L radiated = L supplied by the core"), ("luminosity", "L steady"),
               ("radius", "R* steady"), ("vrms", "v_rms steady"), ("mass", "mass steady"),
               ("duration", "turnovers covered"))


# ====================================================================== statistics
def autocorr_samples(y) -> float:
    """Integrated autocorrelation time of y in samples, 1 + 2 sum_k rho_k up to the first negative rho_k (>= 1)."""
    y = np.asarray(y, dtype=np.float64)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 4:
        return float(max(n, 1))
    y = y - y.mean()
    v = float(np.dot(y, y)) / n
    if v <= 0.0:
        return 1.0
    s = 1.0
    for k in range(1, n // 2):
        r = float(np.dot(y[:-k], y[k:])) / ((n - k) * v)
        if r <= 0.0:
            break
        s += 2.0 * r
    return min(s, float(n))


def mean_error(y) -> float:
    """Standard error of the mean of the correlated series y. The scatter and the autocorrelation measured within the
    window miss the variance of the window mean itself, which matters when only a few independent samples fit in:
    that variance is added back to both (self-consistently). Until 2026-12-25 it was left out and the linear trend was
    removed before the autocorrelation: errors too small by ~20% (correlation time 1/8 of the window) and more."""
    y = np.asarray(y, dtype=np.float64)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 4:
        return float("nan")
    y = y - y.mean()
    f = np.fft.rfft(y, 2 * n)
    c = np.fft.irfft(f * np.conj(f), 2 * n)[:max(n // 2, 2)] / (n - np.arange(max(n // 2, 2)))
    if not c[0] > 0.0:
        return 0.0
    vm = 0.0                                                # variance of the mean
    for _ in range(6):
        r = (c + vm) / (c[0] + vm)
        neg = np.nonzero(r[1:] <= 0.0)[0]
        m = int(neg[0]) + 1 if len(neg) else len(r)
        vm = (c[0] + vm) * min(1.0 + 2.0 * float(np.sum(r[1:m])), 0.5 * n) / n
    return math.sqrt(vm)


def series_stats(t, y) -> Dict[str, float]:
    """Mean, scatter, independent samples, error of the mean, linear drift across the window (with its error) and
    the difference of the means of the two halves (with its error) of the series y(t)."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(t)
    t, y = t[ok], y[ok]
    n = len(y)
    nan = float("nan")
    if n < 3:
        return {"n": n, "mean": float(np.mean(y)) if n else nan, "std": nan, "n_eff": float(n), "sem": nan,
                "drift": nan, "drift_err": nan, "halves": nan, "halves_err": nan}
    W = float(t[-1] - t[0])
    b, a = np.polyfit(t - t[0], y, 1) if W > 0 else (0.0, float(np.mean(y)))
    res = y - (a + b * (t - t[0]))
    std = float(np.std(y))
    std_r = float(np.std(res))
    n_eff = max(1.0, n / autocorr_samples(res))
    sem = mean_error(y)
    if not math.isfinite(sem):
        sem = std / math.sqrt(n_eff)
    h = n // 2
    m1, m2 = float(np.mean(y[:h])), float(np.mean(y[h:]))
    return {"n": n, "mean": float(np.mean(y)), "std": std, "sem": sem,
            "n_eff": min(float(n), max(1.0, (std / sem) ** 2)) if sem > 0.0 else n_eff,
            "drift": float(b * W), "drift_err": std_r * math.sqrt(12.0 / n_eff),
            "halves": m2 - m1, "halves_err": 2.0 * std_r / math.sqrt(n_eff)}


def _steady_limits(st, floor, n_sigma=2.0):
    """(drift limit, halves limit) of a steadiness test: n_sigma x the statistical error of each, or the tolerance
    floor, whichever is larger. The floor is the allowed difference between the means of the two halves; a steady
    linear trend changes the series by twice that across the window, so the drift (the change across the window)
    is allowed 2 x floor. (Until 2026-12-21 the drift had the same floor as the halves, which made every tolerance
    act as half of its documented value whenever it, and not the noise, set the limit.)"""
    return max(n_sigma * st["drift_err"], 2.0 * floor), max(n_sigma * st["halves_err"], floor)


def _steady_now_need(st, floor, unit="", fmt=".1f", scale=1.0, n_sigma=2.0):
    """('drift +x, halves +y unit', '|drift| <= a, |halves| <= b unit'): the current trend of a series and the limits
    it must stay within to count as steady (_steady_limits)."""
    if not (math.isfinite(st["drift"]) and math.isfinite(st["halves"])):
        return "too few samples", "-"
    ld, lh = (v * scale for v in _steady_limits(st, floor, n_sigma))
    return (f"drift {st['drift'] * scale:+{fmt}}, halves {st['halves'] * scale:+{fmt}}{unit}",
            f"|drift| \u2264 {ld:{fmt}}, |halves| \u2264 {lh:{fmt}}{unit}")


def _steady_ratio(st, floor, n_sigma=2.0) -> float:
    """max(|drift| / drift limit, |halves| / halves limit) (_steady_limits): <= 1 when the series has no detectable
    trend."""
    ld, lh = _steady_limits(st, floor, n_sigma)
    r1 = abs(st["drift"]) / max(ld, 1e-300)
    r2 = abs(st["halves"]) / max(lh, 1e-300)
    return float(max(r1, r2)) if math.isfinite(r1) and math.isfinite(r2) else float("nan")


# ====================================================================== samplers
class BoxSampler:
    """Relaxation diagnostics of one state of a box-in-a-star model (backend arrays; only plane averages and a few
    scalars go to the host)."""

    def __init__(self, xp, opa_dev, opa_host, eos_tab, ref, z, dz, g_top, k_surf, k_eval0, mass0, R1=None):
        from .export1d import _kappa_correction, _reference_profiles

        self.xp = xp
        self.opa = opa_dev
        self.z = np.asarray(z, dtype=np.float64)
        self.dz = np.asarray(dz, dtype=np.float64)
        self.dz_d = xp.asarray(self.dz)[:, None, None]
        self.z_d = xp.asarray(self.z)
        self.dzc_d = xp.asarray(np.diff(self.z))[:, None, None]
        self.g_top = float(g_top)
        self.k_surf = int(k_surf)
        self.k_eval0 = int(k_eval0)
        self.mass0 = float(mass0)
        # (R1: spherical RT. The flux balance stays Cartesian even then: the box hydro conserves energy per unit
        # horizontal area, d(F_conv + F_kin)/dz = <Q>, so F_top + int_z^top <Q> dz + F_conv + F_kin is what is
        # constant with depth in a steady state; weighting the fluxes with (r / r_top)^2 made it decay downwards)
        self.R1 = R1
        # flux referred to R1: spherical RT gives the top flux diluted by (R1 / r_top)^2, while the Cartesian box
        # carries per unit area the flux at R1 (the convective flux below the photosphere ~ F_top (r_top / R1)^2):
        # F_rad, the flux test and its reference use F_top x dil (until 2026-12-21 the diluted F_top, which made
        # F_rad too small in the convection zone and the flux test (r_top / R1)^2 stricter); dil = 1 plane-parallel
        self.dil = ((R1 + float(self.z[-1])) / R1) ** 2 if R1 else 1.0
        self.cz = self.z < 0.0                                  # convective part of the box (below the surface)
        corr = _kappa_correction(opa_host, _reference_profiles(ref))
        self.corr = (xp.asarray(corr[0]), xp.asarray(corr[1]))
        self.lnB = xp.asarray(np.ascontiguousarray(opa_host.ln_B, dtype=np.float64))
        self.lT_B0 = float(opa_host.lT_B[0])
        self.lT_Bdxi = 1.0 / float(opa_host.lT_B[1] - opa_host.lT_B[0])
        self.nTB = len(opa_host.lT_B)
        self.eos = eos_tab
        self.s_tab = xp.asarray(np.asarray(eos_tab.s, dtype=np.float64)) if eos_tab.s is not None else None

    def _entropy_planes(self, rho, e):
        """Horizontal mean of the specific entropy of every plane (NaN where the table has none)."""
        xp, eos = self.xp, self.eos
        if self.s_tab is None:
            return xp.full(rho.shape[0], xp.nan)
        lr, le = eos.lrho, eos.le
        x = xp.clip((xp.log10(xp.maximum(rho, 1e-300)) - lr[0]) / (lr[1] - lr[0]), 0.0, len(lr) - 1.000001)
        y = xp.clip((xp.log10(xp.maximum(e + eos.e_off, 1.0)) - le[0]) / (le[1] - le[0]), 0.0, len(le) - 1.000001)
        i, j = x.astype(xp.int64), y.astype(xp.int64)
        fx, fy = x - i, y - j
        t = self.s_tab
        s = ((1.0 - fx) * ((1.0 - fy) * t[i, j] + fy * t[i, j + 1]) + fx * ((1.0 - fy) * t[i + 1, j] + fy * t[i + 1, j + 1]))
        return xp.nanmean(s, axis=(1, 2))

    def _kappa_ross(self, rho, T, P, chi, S):
        """Calibrated Rosseland opacity [cm^2/g] of the bins (chi = rho kappa_b, S = B_b(T)), arrays of any shape."""
        xp = self.xp
        xB = xp.clip((xp.log10(xp.maximum(T, 1.0) * 1.001) - self.lT_B0) * self.lT_Bdxi, 0.0, self.nTB - 1.000001)
        iB = xB.astype(xp.int64)
        fB = xB - iB
        num = xp.zeros_like(T)
        den = xp.zeros_like(T)
        for b in range(chi.shape[0]):                      # Rosseland mean of the bins, one bin at a time
            lnb = self.lnB[b]
            dB = xp.maximum(xp.exp((1.0 - fB) * lnb[iB] + fB * lnb[iB + 1]) - S[b], 0.0)
            num += dB
            den += dB * rho / xp.maximum(chi[b], 1e-300)
        kap = xp.where(num > 0.0, num / xp.maximum(den, 1e-300),
                       xp.mean(chi, axis=0) / xp.maximum(rho, 1e-300))
        return kap * xp.exp(xp.interp(xp.log(xp.maximum(P, 1e-300)), self.corr[0], self.corr[1]))

    def log_tau_3d(self, rho, T, P, chi, S):
        """Calibrated log10(tau_Ross) on the full 3D interior grid (nz, nx, ny), decreasing with k (upwards).

        Between two cells ln T, ln P and ln rho are linear in z, with the opacity looked up at TAU_SUBSTEPS steps, as in
        the radiative transfer (ray_tables.py). With the plain trapezoid (until 2026-12-25) the opaque cell below the
        steep front of a giant counted for half of the step above it: tau = 1 too high up, in gas ~60 K too cool."""
        xp = self.xp
        nz = T.shape[0]
        kap = self._kappa_ross(rho, T, P, chi, S)
        kr = kap * rho
        tau = xp.empty_like(kr)
        tau[-1] = kap[-1] * P[-1] / self.g_top
        d = 0.5 * (kr[:-1] + kr[1:])
        for k0 in range(0, nz - 1, 16):                    # blocks of layers: small arrays on the GPU
            a, b = slice(k0, min(k0 + 16, nz - 1)), slice(k0 + 1, min(k0 + 17, nz))
            lT0, lP0, lr0 = xp.log(T[a]), xp.log(P[a]), xp.log(rho[a])
            dT, dP, dr = xp.log(T[b]) - lT0, xp.log(P[b]) - lP0, xp.log(rho[b]) - lr0
            for j in range(1, TAU_SUBSTEPS):
                f = j / TAU_SUBSTEPS
                Ts, Ps, rs = xp.exp(lT0 + f * dT), xp.exp(lP0 + f * dP), xp.exp(lr0 + f * dr)
                d[a] += rs * self._kappa_ross(rs, Ts, Ps, rs[None] * self.opa.kappa(xp, Ts, Ps), self.opa.planck(xp, Ts))
        d *= self.dzc_d / TAU_SUBSTEPS
        tau[:-1] = tau[-1][None] + xp.cumsum(d[::-1], axis=0)[::-1]
        return xp.log10(xp.maximum(tau, 1e-300))

    def _T_on_tau(self, rho, T, P, chi, S):
        """<T> on the surfaces log10 tau_Ross = LOG_TAU_LEVELS (NaN where fewer than half of the columns reach),
        followed by the mean height of the tau_Ross = 1 surface [cm] (the photosphere; re-centring of the box)."""
        xp = self.xp
        lt = self.log_tau_3d(rho, T, P, chi, S)
        nz = lt.shape[0]
        out = []
        for L in LOG_TAU_LEVELS:
            cnt = xp.sum(lt > L, axis=0)                     # levels below the surface tau = 10^L
            ok = (cnt >= 1) & (cnt <= nz - 1)
            k = xp.clip(cnt - 1, 0, nz - 2)
            l0 = xp.take_along_axis(lt, k[None], axis=0)[0]
            l1 = xp.take_along_axis(lt, (k + 1)[None], axis=0)[0]
            T0 = xp.take_along_axis(T, k[None], axis=0)[0]
            T1 = xp.take_along_axis(T, (k + 1)[None], axis=0)[0]
            w = xp.clip((l0 - L) / xp.where(l0 - l1 != 0, l0 - l1, 1.0), 0.0, 1.0)
            Tl = T0 + w * (T1 - T0)
            n_ok = xp.sum(ok)
            out.append(xp.where(n_ok > 0.5 * ok.size, xp.sum(xp.where(ok, Tl, 0.0)) / xp.maximum(n_ok, 1), xp.nan))
            if L == 0:                                       # height of the tau = 1 surface of every column
                zd = self.z_d
                z0 = zd[k]
                zl = z0 + w * (zd[k + 1] - z0)
                z_tau1 = xp.where(n_ok > 0.5 * ok.size, xp.sum(xp.where(ok, zl, 0.0)) / xp.maximum(n_ok, 1), xp.nan)
        out.append(z_tau1)
        return xp.stack(out)

    def sample(self, prims, Q, F, chi, S, teff):
        """Dict of host scalars and plane profiles of the state prims (interior arrays: rho, vx, vy, vz, e, P, T, ...)
        with its radiative heating Q, top flux map F and bin opacities chi = rho kappa_b, source functions S."""
        from .backend import to_numpy

        xp = self.xp
        rho, vx, vy, vz, e, P, T = prims[:7]
        mean = lambda a: xp.mean(a, axis=(1, 2))           # noqa: E731
        h = e + P / rho
        mf = rho * vz
        v2 = vx * vx + vy * vy + vz * vz
        rows = xp.stack([mean(mf * h) - mean(mf) * mean(h), mean(0.5 * rho * v2 * vz), mean(Q), mean(rho),
                         mean(rho * v2), mean(vz * vz), mean(mf), self._entropy_planes(rho, e)])
        tau_T = self._T_on_tau(rho, T, P, chi, S)
        host = to_numpy(xp.concatenate([rows.ravel(), tau_T, xp.stack([xp.mean(F)])]))
        nz = len(self.z)
        F_conv, F_kin, Qm, rho_m, rv2_m, vz2_m, mf_m, s_m = (host[i * nz:(i + 1) * nz] for i in range(8))
        tau_T = host[8 * nz:8 * nz + len(LOG_TAU_LEVELS)]
        z_tau1 = float(host[8 * nz + len(LOG_TAU_LEVELS)])
        F_top = float(host[-1]) * self.dil              # referred to R1 (= sigma Teff^4 of the run)
        # radiative flux of every plane from the heating: dF_rad/dz = -<Q_rad> (cell centres; Cartesian, as the box's
        # energy conservation, also with spherical RT)
        qdz = Qm * self.dz
        above = np.concatenate([np.cumsum(qdz[::-1])[::-1][1:], [0.0]])
        # F_top is the flux at the top cell's centre z[-1]: integrate the heating from z_k to z[-1], i.e. without the
        # upper half of the top cell (until 2026-12-21 F_rad included it: the integral ran to the top edge)
        F_rad = F_top + above + 0.5 * qdz - 0.5 * qdz[-1]
        ks = self.k_surf
        mass = float(np.sum(rho_m * self.dz)) * (prims[0].shape[1] * prims[0].shape[2])
        v_cz = math.sqrt(max(float(np.sum(vz2_m[self.cz] * self.dz[self.cz]) / np.sum(self.dz[self.cz])), 0.0))
        k0 = self.k_eval0
        s_ok = np.isfinite(s_m[k0:])
        return {"scal": {"teff": float(teff), "F_top": F_top,
                         "vrms": math.sqrt(max(float(np.sum(rv2_m * self.dz) / np.sum(rho_m * self.dz)), 0.0)),
                         "vz_rms_surf": math.sqrt(max(float(vz2_m[ks]), 0.0)),
                         "vz_mean_surf": float(mf_m[ks] / rho_m[ks]),
                         "mass": mass / self.mass0, "v_turn": v_cz,
                         "s_deep": float(s_m[k0]),
                         "s_min": float(np.min(s_m[k0:][s_ok])) if s_ok.any() else float("nan"),
                         "z_tau1": z_tau1,
                         **{f"T_tau{L:+.0f}": float(v) for L, v in zip(LOG_TAU_LEVELS, tau_T)}},
                "prof": {"F_rad": F_rad, "F_conv": F_conv, "F_kin": F_kin,
                         "vz_mean": mf_m / np.maximum(rho_m, 1e-300)}}


# ====================================================================== tracker
class RelaxTracker:
    """Diagnostics of the run sampled every sample_every seconds, the integrated number of convective turnovers,
    the relaxation criteria over a window, their history (for the pages) and the report."""

    def __init__(self, model: str, cfg, depth: float, sample_every: float, z: Optional[np.ndarray] = None,
                 k_eval0: int = 0):
        self.model = model                                  # "box-in-star" or "star-in-box"
        self.crit = CRIT_BOX if model == "box-in-star" else CRIT_GLOBAL
        self.depth = float(depth)
        self.sample_every = float(sample_every)
        self.z = None if z is None else np.asarray(z, dtype=np.float64)
        self.k_eval0 = int(k_eval0)
        self.teff_in = float(cfg.teff)
        self.eval_label = ("boundary cells (open bottom)" if getattr(cfg, "bottom_boundary", "closed") == "open"
                           else "bottom heating layer")             # the layers below k_eval0
        self.tol = {k: float(getattr(cfg, "relax_" + k)) for k in (
            "teff_tol", "teff_error", "flux_tol", "structure_tol", "entropy_tol", "vrms_tol", "pmode_tol",
            "mass_tol", "radius_tol", "window_turnovers", "skip_turnovers", "trend_sigma")}
        # averaging phase after the relaxation (run_until_relaxed; see the head of this file)
        self.avg_turn = float(getattr(cfg, "average_turnovers", 0.0)) if cfg.run_until_relaxed else 0.0
        self.avg_margin = float(getattr(cfg, "average_margin", 1.5))
        self.avg_extra = float(getattr(cfg, "average_max_extra", 2.0))
        self.avg_z_tol = None                               # [cm] allowed |mean z(tau_Ross = 1)| (box, re-centring on)
        self.avg_t0 = self.avg_n0 = float("nan")            # start of the phase: time, turnovers
        self.avg_moved = False                              # the first test failed: the window moves along
        self.fixed_window = (None if cfg.run_until_relaxed else      # a run of fixed length: its Teff averaging window
                             ((1.0 - float(cfg.teff_average_fraction)) * float(cfg.t_end), float(cfg.t_end)))
        self.t: List[float] = []
        self.scal: Dict[str, List[float]] = {}
        self.prof: Dict[str, List[np.ndarray]] = {}
        self.n_turn_at: List[float] = []                    # N_turn at every sample
        self.t_turn_at: List[float] = []
        self.metric_t: List[float] = []                     # times of the trailing-window evaluations
        self.metrics: Dict[str, List[float]] = {k: [] for k, _ in self.crit}
        self.teff_win_mean: List[float] = []
        self.n_turn = 0.0
        self.t_turn = float("inf")
        self.next_sample = 0.0
        self.last_eval = None
        self.t_reset = -math.inf                            # last re-centring of the box: test windows start after it
        self.reset_by = "re-centring"                       # ... or "entropy change" (Teff matching, teff_match.py)

    # ---------------------------------------------------------------- sampling
    def due(self, t: float) -> bool:
        return t >= self.next_sample - 1e-9 * max(1.0, abs(t))

    def advance(self, dt: float) -> None:
        """Integrate the number of turnovers over a step of length dt."""
        if math.isfinite(self.t_turn) and self.t_turn > 0.0:
            self.n_turn += dt / self.t_turn

    def add(self, t: float, sample: dict) -> None:
        self.t.append(float(t))
        for k, v in sample["scal"].items():
            self.scal.setdefault(k, [float("nan")] * (len(self.t) - 1)).append(float(v))
        for k, v in sample.get("prof", {}).items():
            arr = np.asarray(v, dtype=np.float64)
            if k not in self.prof:
                self.prof[k] = [np.full_like(arr, np.nan) for _ in range(len(self.t) - 1)]
            self.prof[k].append(arr)
        v = sample["scal"].get("v_turn", float("nan"))
        self.t_turn = self.depth / v if (math.isfinite(v) and v > 0.0) else float("inf")     # one-way crossing
        self.n_turn_at.append(self.n_turn)
        self.t_turn_at.append(self.t_turn)
        while self.next_sample <= t + 1e-9 * max(1.0, abs(t)):
            self.next_sample += self.sample_every
        ev = self.evaluate(self.trailing_window())
        self.last_eval = ev
        self.metric_t.append(float(t))
        for k, _ in self.crit:
            self.metrics[k].append(ev["crit"][k]["ratio"])
        self.teff_win_mean.append(ev.get("teff_mean", float("nan")))

    # ---------------------------------------------------------------- averaging phase
    @property
    def averaging(self) -> bool:
        """The model was relaxed and the run is in its averaging phase."""
        return self.avg_turn > 0.0 and math.isfinite(self.avg_n0)

    def averaging_window(self):
        """(t0, t1) [s] of the time average as known so far, for the plots: the last teff_average_fraction of a run of
        fixed length, else the averaging phase up to now; None before it."""
        if self.fixed_window is not None:
            return self.fixed_window
        if not self.averaging:
            return None
        t0, t1 = self.trailing_window(self.avg_turn)
        return max(t0, self.avg_t0), t1

    def averaging_done(self) -> float:
        """Turnovers since the start of the averaging phase."""
        return self.n_turn - self.avg_n0

    def evaluate_average(self) -> dict:
        """The criteria over the averaging window (the last average_turnovers turnovers), limits x average_margin."""
        win = self.trailing_window(self.avg_turn)
        ev = self.evaluate(win, need_w=self.avg_turn)
        c = ev["crit"]["duration"]
        if abs(c["ratio"] - 1.0) < 1e-6:                    # the window is exactly this long, up to rounding
            c["ratio"] = 1.0
        if self.avg_z_tol and "z_tau1" in self.scal:
            z1 = np.asarray(self.scal["z_tau1"])[self._sel(win)]
            z1 = float(np.nanmean(z1)) if np.isfinite(z1).any() else float("nan")
            ev["crit"]["photosphere"] = {
                "ratio": abs(z1) / self.avg_z_tol, "now": "", "need": "", "parts": {},
                "text": f"mean height of tau_Ross = 1 {z1 / 1e5:+.4g} km (allowed +/- {self.avg_z_tol / 1e5:.4g} km; "
                        "no re-centring during the averaging)"}
        for c in ev["crit"].values():
            c["ok"] = bool(math.isfinite(c["ratio"]) and c["ratio"] <= self.avg_margin)
        ev["relaxed"] = all(c["ok"] for c in ev["crit"].values())
        ev["margin"] = self.avg_margin
        return ev

    def _over(self, ev, limit: float) -> str:
        """'label (1.7x), ...' of the criteria above limit x their allowed value."""
        lab = dict(self.crit, photosphere="photosphere at z = 0")
        return ", ".join(f"{lab[k]} ({c['ratio']:.2g}x)" for k, c in ev["crit"].items() if not c["ratio"] <= limit)

    def check_stop(self, t_str: str):
        """run_until_relaxed, after every sample: (stop now?, message or None)."""
        if self.avg_turn <= 0.0:                            # no averaging phase: stop at the first pass
            if not self.last_eval["relaxed"]:
                return False, None
            return True, (f"Relaxed at t = {t_str} after {self.n_turn:.2f} turnovers: all criteria met over the test "
                          "window; the run stops after this step")
        if not self.averaging:
            if not self.last_eval["relaxed"]:
                return False, None
            self.avg_t0, self.avg_n0 = self.t[-1], self.n_turn
            return False, (f"Relaxed at t = {t_str} after {self.n_turn:.2f} turnovers: all criteria met over the test "
                           f"window; the averaging phase of {self.avg_turn:g} turnovers starts (no re-centring in it)")
        done = self.averaging_done()
        if done < self.avg_turn - 1e-9:
            return False, None
        ev = self.evaluate_average()
        if ev["relaxed"]:
            return True, (f"Averaging phase finished at t = {t_str} after {done:.2f} turnovers: still relaxed over the "
                          f"last {self.avg_turn:g} (limits x {self.avg_margin:g}); the run stops after this step")
        if done >= self.avg_turn + self.avg_extra - 1e-9:
            return True, (f"WARNING: Averaging phase stopped at t = {t_str} after {done:.2f} turnovers (limit "
                          f"average_max_extra = {self.avg_extra:g}), not relaxed over the last {self.avg_turn:g}: "
                          + self._over(ev, self.avg_margin))
        if self.avg_moved:
            return False, None
        self.avg_moved = True
        return False, (f"Averaging phase at t = {t_str}: beyond {self.avg_margin:g} x the limit over its "
                       f"{self.avg_turn:g} turnovers: {self._over(ev, self.avg_margin)}. The run goes on and the averaging "
                       f"window moves along until it passes, for at most {self.avg_extra:g} more turnovers")

    def final_evaluation(self, stopped: bool, max_factor: float):
        """(evaluation over the window to be averaged, description) at the end of a run_until_relaxed run; stopped:
        by check_stop, else at the limit of max_factor x the automatic run length."""
        cap = "" if stopped else f"; stopped at the limit of {max_factor:g} x the automatic run length"
        if not self.averaging:
            return self.evaluate(self.trailing_window()), "run until relaxed" + cap
        return self.evaluate_average(), f"run until relaxed, averaging phase of {self.averaging_done():.2f} turnovers" + cap

    def average_note(self) -> str:
        """What follows the relaxation, for the line at the start of the run."""
        return (f" and an averaging phase of {self.avg_turn:g} more turnovers has followed (criteria at its end within "
                f"{self.avg_margin:g} x the limits, else up to {self.avg_extra:g} more)" if self.avg_turn > 0.0 else "")

    def progress(self) -> str:
        """The relaxation state for the step lines of the log."""
        if not self.last_eval:
            return f"{self.n_turn:.2f} turnovers, no sample yet"
        n_ok = sum(c["ok"] for c in self.last_eval["crit"].values())
        avg = f", averaging {self.averaging_done():.2f}/{self.avg_turn:g}" if self.averaging else ""
        return f"{self.n_turn:.2f} turnovers, {n_ok}/{len(self.crit)} criteria{avg}"

    def leave_averaging(self) -> None:
        """Back to the relaxation test (a finished or averaging run continued with Teff matching switched on)."""
        self.avg_t0 = self.avg_n0 = float("nan")
        self.avg_moved = False

    # ---------------------------------------------------------------- windows
    def trailing_window(self, turnovers: Optional[float] = None):
        """(t0, t1) of the last turnovers (default relax_window_turnovers), from the start if the run is shorter."""
        if not self.t:
            return (0.0, 0.0)
        N = np.asarray(self.n_turn_at)
        target = N[-1] - (self.tol["window_turnovers"] if turnovers is None else turnovers)
        t0 = self.t[0] if target <= N[0] else float(np.interp(target, N, np.asarray(self.t)))
        return (min(max(t0, self.t_reset), self.t[-1]), self.t[-1])

    def next_snapshot_mark(self, per_turnover: float) -> int:
        """Index k of the next restart snapshot: it is due when n_turn x per_turnover reaches k."""
        return math.floor(self.n_turn * float(per_turnover) + 1e-9) + 1

    def snapshot_due(self, k_snap: int, per_turnover: float) -> bool:
        return self.n_turn * float(per_turnover) >= k_snap - 1e-9

    def reset(self, t: float, by: str = "re-centring") -> None:
        """The box was re-centred (or its entropy changed) at t: the test window may only start after it (needs a full
        window again)."""
        self.t_reset = float(t)
        self.reset_by = by

    def _sel(self, win):
        t = np.asarray(self.t)
        return (t >= win[0] - 1e-9 * max(1.0, abs(win[0]))) & (t <= win[1] + 1e-9 * max(1.0, abs(win[1])))

    def turnovers_in(self, win):
        N = np.asarray(self.n_turn_at)
        t = np.asarray(self.t)
        if len(t) == 0:
            return 0.0, 0.0
        n0 = float(np.interp(win[0], t, N))
        n1 = float(np.interp(win[1], t, N))
        return n1 - n0, n0

    # ---------------------------------------------------------------- criteria
    def evaluate(self, win, need_w: Optional[float] = None) -> dict:
        """The criteria over the window win; need_w: turnovers it must span (default relax_window_turnovers)."""
        sel = self._sel(win)
        t = np.asarray(self.t)[sel]
        S = {k: np.asarray(v)[sel] for k, v in self.scal.items()}
        tol = self.tol
        nan = float("nan")
        crit = {}

        def put(key, ratio, text, now="", need="", parts=None):
            """text: the report line; now / need: the current value and the value it must reach to count as relaxed
            (the relaxation pages); parts: the same per series {label: (now, need)}."""
            crit[key] = {"ratio": float(ratio) if ratio is not None else nan, "ok": bool(ratio is not None and
                         math.isfinite(ratio) and ratio <= 1.0), "text": text, "now": now, "need": need,
                         "parts": parts or {}}

        st_T = series_stats(t, S["teff"])
        Tm = st_T["mean"]
        ns = tol["trend_sigma"]            # T_eff trend and <T>(tau): noise limit n_sigma (the other tests: 2)
        ld, lh = _steady_limits(st_T, tol["teff_tol"] * self.teff_in, ns)
        put("teff_trend", _steady_ratio(st_T, tol["teff_tol"] * self.teff_in, ns),
            f"drift {st_T['drift']:+.1f} K, halves {st_T['halves']:+.1f} K (allowed {ld:.1f} / {lh:.1f} K: "
            f"{ns:g} sigma or {2 * tol['teff_tol'] * self.teff_in:.1f} / {tol['teff_tol'] * self.teff_in:.1f} K)",
            *_steady_now_need(st_T, tol["teff_tol"] * self.teff_in, " K", n_sigma=ns))
        put("teff_error", st_T["sem"] / (tol["teff_error"] * self.teff_in) if math.isfinite(st_T["sem"]) else None,
            f"Teff = {Tm:.1f} +/- {st_T['sem']:.1f} K (scatter {st_T['std']:.1f} K, {st_T['n_eff']:.1f} independent "
            f"samples; allowed +/- {tol['teff_error'] * self.teff_in:.1f} K)",
            f"Teff {Tm:.1f} \u00b1 {st_T['sem']:.1f} K (error of the mean)",
            f"error of the mean \u2264 {tol['teff_error'] * self.teff_in:.1f} K")
        if self.model == "box-in-star":
            prof = {k: np.asarray(v)[sel] for k, v in self.prof.items()}
            Ftop = float(np.mean(S["F_top"])) if len(t) else nan
            if len(t) and Ftop > 0:
                Ftot = np.mean(prof["F_rad"] + prof["F_conv"] + prof["F_kin"], axis=0)
                dev = Ftot[self.k_eval0:] / Ftop - 1.0
                i = int(np.argmax(np.abs(dev)))
                put("flux", abs(dev[i]) / tol["flux_tol"],
                    f"max |F_tot/F_top - 1| = {abs(dev[i]):.3f} at z = {self.z[self.k_eval0 + i] / 1e8:.3g} Mm "
                    f"(allowed {tol['flux_tol']:.3f})",
                    f"max |F_tot/F_top \u2212 1| = {abs(dev[i]):.3f} (at z = {self.z[self.k_eval0 + i] / 1e8:.3g} Mm)",
                    f"\u2264 {tol['flux_tol']:.3f} at every depth above the {self.eval_label}")
            else:
                put("flux", None, "no flux data")
            worst, wtxt, wnn, parts = nan, "", ("-", "-"), {}
            for L in LOG_TAU_LEVELS:
                y = S.get(f"T_tau{L:+.0f}")
                if y is None or not np.isfinite(y).sum() >= 3:
                    continue
                st = series_stats(t, y)
                r = _steady_ratio(st, tol["structure_tol"] * st["mean"], ns)
                nn = _steady_now_need(st, tol["structure_tol"] * st["mean"], " K", n_sigma=ns)
                parts[f"{L:+.0f}"] = nn
                if math.isfinite(r) and not (r <= worst):
                    worst, wtxt = r, f"log tau {L:+.0f}: drift {st['drift']:+.1f} K, halves {st['halves']:+.1f} K"
                    wnn = (f"log tau {L:+.0f} (worst level): " + nn[0], nn[1])
            put("structure", worst if math.isfinite(worst) else None,
                (wtxt or "no tau levels") + f" (allowed {ns:g} sigma or {100 * tol['structure_tol']:.2g}% of T between the halves, twice that"
                f" across the window)",
                *wnn, parts=parts)
            r_s, parts, wnn = [], {}, ("-", "-")
            jump = abs(float(np.nanmean(S["s_deep"] - S["s_min"]))) if len(t) else nan
            jump = jump if math.isfinite(jump) and jump > 0.0 else nan
            for k in ("s_deep", "s_min"):
                st = series_stats(t, S[k])
                r_s.append(_steady_ratio(st, tol["entropy_tol"] * jump))
                # in % of the entropy jump (as the panel)
                nn = _steady_now_need(st, tol["entropy_tol"] * jump, " % of the jump", ".2f",
                                      100.0 / jump if math.isfinite(jump) else nan)
                parts[k] = nn
                if r_s[-1] == max(r_s):
                    wnn = (f"{k}: " + nn[0], nn[1])
            put("entropy", max(r_s) if all(math.isfinite(r) for r in r_s) else None,
                f"s_deep {np.nanmean(S['s_deep']):.5e}, s_min {np.nanmean(S['s_min']):.5e} erg/g/K, jump "
                f"{np.nanmean(S['s_deep'] - S['s_min']):.4g} (allowed 2 sigma or {100 * tol['entropy_tol']:.2g}% of the jump between the halves, twice"
                f" that across the window)",
                *wnn, parts=parts)
            vr, parts, wnn = [], {}, ("-", "-")
            for k in ("vrms", "vz_rms_surf"):
                st = series_stats(t, S[k])
                vr.append(_steady_ratio(st, tol["vrms_tol"] * float(np.nanmean(S[k]))))
                nn = _steady_now_need(st, tol["vrms_tol"] * float(np.nanmean(S[k])), " km/s", ".3f", 1e-5)
                parts[k] = nn
                if vr[-1] == max(vr):
                    wnn = (("v_rms: " if k == "vrms" else "surface v_z,rms: ") + nn[0], nn[1])
            put("vrms", max(vr) if all(math.isfinite(r) for r in vr) else None,
                f"v_rms {np.nanmean(S['vrms']) / 1e5:.3f} km/s, surface v_z,rms {np.nanmean(S['vz_rms_surf']) / 1e5:.3f} "
                f"km/s (allowed 2 sigma or {100 * tol['vrms_tol']:.2g}% between the halves, twice that across the window)",
                *wnn, parts=parts)
            if len(t) >= 4:
                # the larger of the two halves' rms: an oscillation excited late in the window (e.g. by a
                # re-centring) is not diluted by a quiet first half
                vm = np.asarray(S["vz_mean_surf"], dtype=np.float64)
                h = len(vm) // 2
                amp = float(max(np.sqrt(np.mean(vm[:h] ** 2)), np.sqrt(np.mean(vm[h:] ** 2))))
                ref = float(np.mean(S["vz_rms_surf"]))
                put("pmode", amp / max(tol["pmode_tol"] * ref, 1e-300),
                    f"rms of the mean surface v_z (larger half of the window) {amp / 1e5:.3f} km/s = "
                    f"{amp / max(ref, 1e-300):.3f} x v_z,rms (allowed {tol['pmode_tol']:.2g})",
                    f"rms of <v_z> {amp / 1e5:.3f} km/s (larger half)",
                    f"\u2264 {tol['pmode_tol']:.2g} \u00d7 v_z,rms = {tol['pmode_tol'] * ref / 1e5:.3f} km/s")
            else:
                put("pmode", None, "too few samples")
        else:
            st_L = series_stats(t, S["L_ratio"])
            Lc = float(np.nanmean(S["Lcore_ratio"])) if len(t) else nan
            Lm = st_L["mean"]
            put("energy", abs(Lm / Lc - 1.0) / tol["flux_tol"] if (Lc > 0 and math.isfinite(Lm)) else None,
                f"L_out = {Lm:.4f} L_1D, L_core = {Lc:.4f} L_1D (allowed {100 * tol['flux_tol']:.2g}% apart)",
                f"L_out {Lm:.4f}, L_core {Lc:.4f} L_1D (|L_out/L_core \u2212 1| = {abs(Lm / Lc - 1.0):.3f})"
                if Lc > 0 else "-", f"|L_out/L_core \u2212 1| \u2264 {tol['flux_tol']:.3f}")
            put("luminosity", _steady_ratio(st_L, tol["flux_tol"] * abs(Lm)),
                f"L drift {st_L['drift']:+.4f}, halves {st_L['halves']:+.4f} L_1D",
                *_steady_now_need(st_L, tol["flux_tol"] * abs(Lm), " L_1D", ".4f"))
            st_R = series_stats(t, S["R_ratio"])
            nn = _steady_now_need(st_R, tol["radius_tol"] * abs(st_R["mean"]), " R1", ".4f")
            put("radius", _steady_ratio(st_R, tol["radius_tol"] * abs(st_R["mean"])),
                f"R*/R1 = {st_R['mean']:.4f}, drift {st_R['drift']:+.4f}, halves {st_R['halves']:+.4f}",
                f"R*/R1 {st_R['mean']:.4f}, " + nn[0], nn[1])
            st_v = series_stats(t, S["vrms"])
            nn = _steady_now_need(st_v, tol["vrms_tol"] * abs(st_v["mean"]), " km/s", ".3f", 1e-5)
            put("vrms", _steady_ratio(st_v, tol["vrms_tol"] * abs(st_v["mean"])),
                f"v_rms {st_v['mean'] / 1e5:.3f} km/s, halves {st_v['halves'] / 1e5:+.3f} km/s",
                f"v_rms {st_v['mean'] / 1e5:.3f} km/s, " + nn[0], nn[1])
        if len(t) >= 3:
            # relax_mass_tol is the change across the window, i.e. twice the floor of _steady_limits
            st_m = series_stats(t, S["mass"])
            ld, lh = _steady_limits(st_m, 0.5 * tol["mass_tol"])
            put("mass", _steady_ratio(st_m, 0.5 * tol["mass_tol"]),
                f"mass drift {100 * st_m['drift']:+.3g}%, halves {100 * st_m['halves']:+.3g}% (allowed {100 * ld:.2g} / "
                f"{100 * lh:.2g}%: 2 sigma or {100 * tol['mass_tol']:.2g} / {50 * tol['mass_tol']:.2g}%)",
                *_steady_now_need(st_m, 0.5 * tol["mass_tol"], " %", ".3f", 100.0))
        else:
            put("mass", None, "too few samples")
        n_win, n_before = self.turnovers_in(win)
        need_w, need_s = tol["window_turnovers"] if need_w is None else need_w, tol["skip_turnovers"]
        # the trailing window holds at most need_w turnovers, so its own length cannot show a surplus: credit it with
        # all the turnovers since the last re-centring (or the start), which it could span. Then the ratio keeps
        # falling below 1 as the run goes on (met exactly as before: window full and enough turnovers before it)
        n_w, since = n_win, ""
        if self.t and tuple(win) == tuple(self.trailing_window()):
            n_w = self.turnovers_in((max(self.t_reset, self.t[0]), win[1]))[0]
            if math.isfinite(self.t_reset):
                since = f"; {n_w:.2f} since the last {self.reset_by}"
        put("duration", max(need_w / max(n_w, 1e-3), need_s / max(n_before, 1e-3) if need_s > 0 else 0.0),
            f"window {n_win:.2f} turnovers (need {need_w:g}), before it {n_before:.2f} (need {need_s:g}){since}; "
            f"t_turn = {np.nanmean(np.asarray(self.t_turn_at)[sel]) if sel.any() else nan:.4g} s",
            f"{n_win + n_before:.2f} turnovers ({n_before:.2f} before + {n_win:.2f} in the window)"
            + (f", {n_w:.2f} since {self.reset_by}" if since else ""),
            f"\u2265 {need_s + need_w:g} ({need_s:g} before + {need_w:g} in the window)")
        return {"window": (float(win[0]), float(win[1])), "crit": crit,
                "relaxed": all(c["ok"] for c in crit.values()), "teff_mean": Tm, "teff_sem": st_T["sem"],
                "teff_std": st_T["std"], "n_turn_window": n_win, "n_turn_before": n_before}

    # ---------------------------------------------------------------- report
    def report_lines(self, ev, mode: str) -> List[str]:
        w0, w1 = ev["window"]
        n_ok = sum(c["ok"] for c in ev["crit"].values())
        head = (f"[3D] Relaxation ({mode}; window t = {w0:.4g} - {w1:.4g} s, {ev['n_turn_window']:.2f} turnovers; "
                f"{n_ok}/{len(ev['crit'])} criteria met"
                + (f" within {ev['margin']:g} x their limits" if "margin" in ev else "") + "): "
                + ("RELAXED" if ev["relaxed"] else "NOT RELAXED"))
        lines = [head]
        if "margin" in ev and ev["relaxed"] and self._over(ev, 1.0):
            lines.append(f"[3D]   Slightly above the limit (accepted, marked ~): {self._over(ev, 1.0)}")
        elif "margin" in ev and not ev["relaxed"]:
            lines.append("[3D]   WARNING: the model was not steady while it was averaged: " + self._over(ev, self.avg_margin))
        for k, label in (*self.crit, ("photosphere", "photosphere at z = 0")):
            if k not in ev["crit"]:
                continue
            c = ev["crit"][k]
            r = c["ratio"]
            lines.append(f"[3D]   [{('ok' if r <= 1.0 else ' ~') if c['ok'] else '--'}] {label:38s} {('%.3g' % r) if math.isfinite(r) else '  - '}"
                         f" of allowed: {c['text']}")
        if not ev["relaxed"] and not ev["crit"]["duration"]["ok"] and self.t:
            tt = np.asarray(self.t_turn_at)
            tt = tt[np.isfinite(tt)]
            if len(tt):
                need = (self.tol["window_turnovers"] + self.tol["skip_turnovers"]) * float(np.mean(tt[len(tt) // 2:]))
                lines.append(f"[3D]   The run would need ~{need:.4g} s ({need / max(self.t[-1], 1e-300):.2g} x this run) "
                             "to cover the required turnovers (raise run_time_factor or set run_until_relaxed = True)")
        return lines

    def summary(self, ev, mode: str) -> dict:
        return {"mode": mode, "relaxed": ev["relaxed"], "window_s": list(ev["window"]),
                "turnovers_window": ev["n_turn_window"], "turnovers_before_window": ev["n_turn_before"],
                "turnovers_total": self.n_turn,
                "turnover_time_s_last": self.t_turn if math.isfinite(self.t_turn) else None,
                "criteria": {k: {"met": c["ok"], "ratio_to_allowed": c["ratio"] if math.isfinite(c["ratio"]) else None,
                                 "detail": c["text"]} for k, c in ev["crit"].items()},
                "averaging_phase": {"start_s": self.avg_t0, "turnovers_asked": self.avg_turn,
                                    "turnovers_run": self.averaging_done(), "window_moved": self.avg_moved,
                                    "margin": self.avg_margin, "relaxed": ev["relaxed"],
                                    "above_margin": self._over(ev, self.avg_margin),
                                    "above_limit": self._over(ev, 1.0)} if "margin" in ev else None,
                "tolerances": dict(self.tol), "samples": len(self.t)}

    # ---------------------------------------------------------------- restart
    def state(self) -> dict:
        """Arrays for the restart snapshot (keys rx_*)."""
        out = {"rx_t": np.asarray(self.t), "rx_nturn": np.asarray(self.n_turn_at), "rx_tturn": np.asarray(self.t_turn_at),
               "rx_mt": np.asarray(self.metric_t), "rx_teffwin": np.asarray(self.teff_win_mean),
               "rx_state": np.asarray([self.n_turn, self.t_turn, self.next_sample]),
               "rx_treset": np.asarray(self.t_reset), "rx_reset_by": np.asarray(self.reset_by),
               "rx_avg": np.asarray([self.avg_t0, self.avg_n0, float(self.avg_moved)]),
               "rx_scal_keys": np.asarray(list(self.scal.keys())),
               "rx_scal": np.asarray([self.scal[k] for k in self.scal]) if self.scal else np.zeros((0, 0)),
               "rx_metric_keys": np.asarray(list(self.metrics.keys())),
               "rx_metrics": np.asarray([self.metrics[k] for k in self.metrics])}
        for k, v in self.prof.items():
            out["rx_prof_" + k] = np.asarray(v)
        return out

    def load(self, sn) -> bool:
        """Continue from a restart snapshot (False if it has no relaxation history)."""
        if "rx_t" not in sn.files:
            return False
        self.t = [float(v) for v in sn["rx_t"]]
        self.n_turn_at = [float(v) for v in sn["rx_nturn"]]
        self.t_turn_at = [float(v) for v in sn["rx_tturn"]]
        self.metric_t = [float(v) for v in sn["rx_mt"]]
        self.teff_win_mean = [float(v) for v in sn["rx_teffwin"]]
        self.n_turn, self.t_turn, self.next_sample = (float(v) for v in sn["rx_state"])
        if "rx_treset" in sn.files:
            self.t_reset = float(sn["rx_treset"])
        if "rx_reset_by" in sn.files:
            self.reset_by = str(sn["rx_reset_by"])
        if "rx_avg" in sn.files:                            # (absent before 2026-12-23)
            self.avg_t0, self.avg_n0 = (float(v) for v in sn["rx_avg"][:2])
            self.avg_moved = bool(sn["rx_avg"][2])
        self.scal = {str(k): [float(x) for x in row] for k, row in zip(sn["rx_scal_keys"], sn["rx_scal"])}
        mk = [str(k) for k in sn["rx_metric_keys"]]
        for k, row in zip(mk, sn["rx_metrics"]):
            if k in self.metrics:
                self.metrics[k] = [float(x) for x in row]
        for f in sn.files:
            if f.startswith("rx_prof_"):
                self.prof[f[8:]] = [np.asarray(r) for r in sn[f]]
        return True

    # ---------------------------------------------------------------- pages
    def page_data(self) -> dict:
        """Copies of everything the pages draw (plain NumPy, picklable)."""
        ev = self.last_eval
        d = {"model": self.model, "t": np.asarray(self.t), "scal": {k: np.asarray(v) for k, v in self.scal.items()},
             "n_turn": np.asarray(self.n_turn_at), "t_turn": np.asarray(self.t_turn_at),
             "metric_t": np.asarray(self.metric_t), "metrics": {k: np.asarray(v) for k, v in self.metrics.items()},
             "teff_win": np.asarray(self.teff_win_mean), "crit": self.crit, "tol": dict(self.tol),
             "teff_in": self.teff_in, "window": ev["window"] if ev else (0.0, 0.0),
             "status": {k: dict(v) for k, v in ev["crit"].items()} if ev else {}, "relaxed": bool(ev and ev["relaxed"]),
             "averaging": (self.averaging_done(), self.avg_turn) if self.averaging else None}
        if self.model == "box-in-star" and self.prof.get("F_rad") and ev:
            sel = self._sel(ev["window"])
            Ftop = float(np.mean(np.asarray(self.scal["F_top"])[sel]))
            d["flux_prof"] = {k: np.mean(np.asarray(self.prof[k])[sel], axis=0) / Ftop
                              for k in ("F_rad", "F_conv", "F_kin") if k in self.prof}
            d["flux_inst"] = self._flux_dev_series()
            d["z"] = self.z
            d["k_eval0"] = self.k_eval0
            d["k_eval0_label"] = self.eval_label
        return d

    def hovmoller_data(self) -> Optional[dict]:
        """Compact copy of time-height (box) or time-radius (global) profiles for the Hovmöller movie."""
        if len(self.t) < 2:
            return None
        if self.model == "box-in-star":
            if not self.prof.get("F_rad"):
                return None
            out = {
                "t": np.asarray(self.t, dtype=np.float64),
                "F_top": np.asarray(self.scal["F_top"], dtype=np.float64),
                "z_tau1": np.asarray(self.scal.get("z_tau1", [np.nan] * len(self.t)), dtype=np.float64),
                "F_rad": np.asarray(self.prof["F_rad"], dtype=np.float64),
                "F_conv": np.asarray(self.prof["F_conv"], dtype=np.float64),
                "F_kin": np.asarray(self.prof["F_kin"], dtype=np.float64),
            }
            if "vz_mean" in self.prof and len(self.prof["vz_mean"]) == len(self.t):
                out["vz_mean"] = np.asarray(self.prof["vz_mean"], dtype=np.float64)
            return out
        if not self.prof.get("L_rad"):
            return None
        out = {
            "t": np.asarray(self.t, dtype=np.float64),
            "L_ratio": np.asarray(self.scal.get("L_ratio", [np.nan] * len(self.t)), dtype=np.float64),
            "R_ratio": np.asarray(self.scal.get("R_ratio", [np.nan] * len(self.t)), dtype=np.float64),
            "Rc_ratio": np.asarray(self.scal.get("Rc_ratio", [np.nan] * len(self.t)), dtype=np.float64),
            "L_rad": np.asarray(self.prof["L_rad"], dtype=np.float64),
            "L_conv": np.asarray(self.prof["L_conv"], dtype=np.float64),
            "L_kin": np.asarray(self.prof["L_kin"], dtype=np.float64),
        }
        if "vr_mean" in self.prof and len(self.prof["vr_mean"]) == len(self.t):
            out["vr_mean"] = np.asarray(self.prof["vr_mean"], dtype=np.float64)
        return out

    def _flux_dev_series(self):
        """max |F_tot / F_top - 1| of every sample (instantaneous) over the evaluation range."""
        k0 = self.k_eval0
        out = []
        for Fr, Fc, Fk, Ft in zip(self.prof["F_rad"], self.prof["F_conv"], self.prof["F_kin"], self.scal["F_top"]):
            out.append(float(np.max(np.abs((Fr + Fc + Fk)[k0:] / Ft - 1.0))) if Ft > 0 else float("nan"))
        return np.asarray(out)

    @property
    def n_pages(self) -> int:
        return 3 if self.model == "box-in-star" else 2


def global_sample(hist, prof: Optional[Dict[str, np.ndarray]] = None) -> dict:
    """Relaxation sample of a star-in-a-box model from its latest history entry (and optional radial shell profiles)."""
    g = lambda k: float(hist[k][-1]) if hist.get(k) else float("nan")    # noqa: E731
    out = {"scal": {"teff": g("teff"), "teff_c": g("teff_c"), "L_ratio": g("L_ratio"), "Lcore_ratio": g("Lcore_ratio"),
                    "R_ratio": g("R_ratio"), "Rc_ratio": g("Rc_ratio"), "vrms": g("vrms"), "mass": g("mass"),
                    "v_turn": g("vrms")}}
    if prof:
        out["prof"] = prof
    return out


# ====================================================================== pages
_RX_BG = "#FFFFFF"
_RX_FG = "#1A202C"
_RX_SUB = "#4A5568"
_RX_GRID = "#DCE2EC"
_RX_SPINE = "#A0AEC0"
_RX_RED = "#C0392B"
_RX_NAVY = "#1B2A4A"
_RX_BLUE = "#2471A3"
_RX_TEAL = "#148F77"
_RX_AMBER = "#D97706"
_RX_PLUM = "#7D3C98"
_RX_OK = "#1E8449"
_RX_WIN = "#64748B"
_RX_PALETTE = (_RX_RED, "#E67E22", _RX_NAVY, _RX_BLUE, _RX_PLUM, _RX_TEAL, "#D81B60", "#6D4C41", "#2E7D32")
_RX_STYLES = ("-", "-", "-", "--", "-", "-", "--", ":", ":")


def _grid_axes(fig, nrows, ncols, top=7.55, bottom=0.62, left=0.92, right=15.65, hgap=0.75, vgap=0.5):
    """Panel axes on the 16 x 9 inch canvas of viz._canvas, rows x cols (<= 3 x 2), fixed positions."""
    from .viz import _axes

    w = (right - left - (ncols - 1) * hgap) / ncols
    h = (top - bottom - (nrows - 1) * vgap) / nrows
    return [[_axes(fig, left + c * (w + hgap), top - (r + 1) * h - r * vgap, w, h) for c in range(ncols)]
            for r in range(nrows)]


LEGEND_MAX_ROWS = 3


def _legend(ax, fontsize=9.5, loc="best", compact=False, **kw):
    """Legend with at most LEGEND_MAX_ROWS rows (more entries go into further columns; compact: tighter spacing)."""
    n = len(ax.get_legend_handles_labels()[0])
    if n:
        ncol = kw.pop("ncol", max(1, math.ceil(n / LEGEND_MAX_ROWS)))
        ax.legend(fontsize=fontsize, loc=loc, ncol=ncol, frameon=True, framealpha=0.92,
                  columnspacing=0.6 if compact else 1.0, handlelength=1.9 if compact else 1.8,
                  handletextpad=0.4 if compact else 0.7, borderaxespad=0.35, **kw)


def _style_time_ax(ax, ylabel: str, w0: float, w1: float, t_unit: str, show_window: bool = True,
                   show_xlabel: bool = True) -> None:
    if show_window and math.isfinite(w0) and math.isfinite(w1) and w1 > w0:
        ax.axvspan(w0, w1, color=_RX_WIN, alpha=0.08, zorder=0)
        ax.axvline(w0, color=_RX_WIN, ls=":", lw=0.85, alpha=0.65, zorder=1)
    ax.set_ylabel(ylabel)
    if show_xlabel:
        ax.set_xlabel(f"Time [{t_unit}]")
    ax.grid(color=_RX_GRID, lw=0.6)
    ax.margins(x=0.015)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _ratio_str(d, k) -> str:
    c = d["status"].get(k)
    r = c["ratio"] if c else float("nan")
    return (f"{r:.2g}×") if math.isfinite(r) else "–"


def _now(a) -> float:
    """Last finite value of a series (nan if empty)."""
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a[-1]) if a.size else float("nan")


def _metric_plot(ax, d, unit_s, keys=None):
    mt = d["metric_t"] / unit_s
    ax.axhspan(1e-2, 1.0, color=_RX_OK, alpha=0.10, lw=0, zorder=0)
    ax.axhline(1.0, color=_RX_OK, ls="--", lw=1.4, zorder=2)
    ax.text(0.02, 0.03, "RELAXED ZONE (ratio ≤ 1)", transform=ax.transAxes,
            fontsize=8.8, fontweight="bold", color=_RX_OK, alpha=0.85)
    for i, (k, label) in enumerate(d["crit"]):
        if keys is not None and k not in keys:
            continue
        y = np.asarray(d["metrics"][k], dtype=np.float64)
        y = np.where(np.isfinite(y) & (y > 0), y, np.nan)
        ls = _RX_STYLES[i] if i < len(_RX_STYLES) else "-."
        ax.plot(mt, y, lw=1.7 if ls == ":" else 1.5, color=_RX_PALETTE[i % len(_RX_PALETTE)],
                ls=ls, label=f"{label}: {_ratio_str(d, k)}")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 2e2)


def _status_scorecard(ax, d):
    from matplotlib.patches import FancyBboxPatch

    ax.set_xlim(-0.012, 1.012)
    ax.set_ylim(-0.008, 1.015)
    ax.axis("off")

    st = d["status"]
    n_tot = len(d["crit"])
    n_met = sum(1 for k, _ in d["crit"] if st.get(k, {}).get("ok", False))
    all_ok = bool(d["relaxed"])

    banner_fc = "#E8F8F0" if all_ok else "#FDEDEC"
    banner_ec = _RX_OK if all_ok else _RX_RED
    status_hdr = f"RELAXED  ({n_met}/{n_tot} met)" if all_ok else f"NOT RELAXED YET  ({n_met}/{n_tot} criteria met)"
    if d.get("averaging"):                                  # relaxed before; the averaging phase is running
        banner_fc, banner_ec = "#E8F8F0", _RX_OK
        status_hdr = f"AVERAGING  {d['averaging'][0]:.2f} / {d['averaging'][1]:g} turnovers  ({n_met}/{n_tot} met now)"
    ax.add_patch(FancyBboxPatch((0.0, 0.922), 1.0, 0.076, boxstyle="round,pad=0.004,rounding_size=0.014",
                                fc=banner_fc, ec=banner_ec, lw=1.3))
    ax.text(0.025, 0.960, status_hdr, color=banner_ec, fontsize=13.0, fontweight="bold", va="center")
    ax.text(0.975, 0.960,
            f"window: last {d['tol']['window_turnovers']:g} turnovers (after {d['tol']['skip_turnovers']:g})",
            color=_RX_SUB, fontsize=9.5, va="center", ha="right")

    bar_x0, bar_w = 0.565, 0.335
    lo_log, hi_log = math.log10(0.05), math.log10(50.0)

    def ratio_to_x(r):
        lr = math.log10(min(max(r, 0.05), 50.0))
        return bar_x0 + bar_w * (lr - lo_log) / (hi_log - lo_log)

    x_one = ratio_to_x(1.0)
    ax.text(0.01, 0.892, "CRITERION", fontsize=8.4, fontweight="bold", color=_RX_SUB, va="center")
    for rv, rlbl in ((0.1, "0.1×"), (1.0, "1× (limit)"), (10.0, "10×")):
        ax.text(ratio_to_x(rv), 0.892, rlbl, fontsize=8.1,
                fontweight="bold" if rv == 1.0 else "normal",
                color=_RX_OK if rv == 1.0 else _RX_SUB, ha="center", va="center")
    ax.text(0.99, 0.892, "RATIO", fontsize=8.4, fontweight="bold", color=_RX_SUB, ha="right", va="center")

    ax.plot([x_one, x_one], [0.025, 0.870], color=_RX_OK, ls="--", lw=1.1, alpha=0.85, zorder=4)

    row_top = 0.862
    row_h = 0.84 / max(n_tot, 1)
    for idx, (k, label) in enumerate(d["crit"]):
        c = st.get(k)
        if c is None:
            continue
        r = c["ratio"]
        is_ok = bool(c["ok"])
        y_top = row_top - idx * row_h
        y_mid = y_top - 0.33 * row_h
        y_sub = y_top - 0.72 * row_h

        if idx % 2 == 0:
            ax.add_patch(FancyBboxPatch((0.0, y_top - row_h + 0.008), 1.0, row_h - 0.010,
                                        boxstyle="round,pad=0.002,rounding_size=0.008",
                                        fc="#F5F7FA", ec="none", zorder=0))

        if is_ok:
            pill_fc, pill_txt, bar_col = _RX_OK, "MET", _RX_OK
        elif math.isfinite(r) and r <= 2.0:
            pill_fc, pill_txt, bar_col = _RX_AMBER, "NEAR", _RX_AMBER
        else:
            pill_fc, pill_txt, bar_col = _RX_RED, "NOT", _RX_RED

        ax.add_patch(FancyBboxPatch((0.008, y_mid - 0.016), 0.068, 0.032,
                                    boxstyle="round,pad=0.002,rounding_size=0.008",
                                    fc=pill_fc, ec="none", zorder=2))
        ax.text(0.042, y_mid, pill_txt, color="#FFFFFF", fontsize=7.8, fontweight="bold",
                ha="center", va="center", zorder=3)

        ax.text(0.090, y_mid, label, color=_RX_FG, fontsize=9.6, fontweight="bold", va="center", ha="left")

        bh = 0.022
        ax.add_patch(FancyBboxPatch((bar_x0, y_mid - bh / 2), bar_w, bh,
                                    boxstyle="round,pad=0.0,rounding_size=0.005",
                                    fc="#E2E8F0", ec="none", zorder=1))
        ax.add_patch(FancyBboxPatch((bar_x0, y_mid - bh / 2), x_one - bar_x0, bh,
                                    boxstyle="round,pad=0.0,rounding_size=0.005",
                                    fc="#D5F5E3", ec="none", zorder=1.5))
        if math.isfinite(r) and r > 0:
            xr = ratio_to_x(r)
            ax.add_patch(FancyBboxPatch((bar_x0, y_mid - bh / 2), max(xr - bar_x0, 0.008), bh,
                                        boxstyle="round,pad=0.0,rounding_size=0.005",
                                        fc=bar_col, ec="none", alpha=0.88, zorder=2.5))

        r_lbl = f"{r:.2g}×" if math.isfinite(r) else "–"
        ax.text(0.992, y_mid, r_lbl, color=bar_col, fontsize=9.8, fontweight="bold", ha="right", va="center")

        now_s = c.get("now") or c["text"]
        need_s = c.get("need") or ""
        detail = f"{now_s}   |   need: {need_s}" if need_s else now_s
        if len(detail) > 118:
            detail = detail[:115] + "..."
        ax.text(0.090, y_sub, detail, color=_RX_SUB, fontsize=7.9, va="center", ha="left")


def _mass_panel(ax, tt, S, d, w0, w1, t_unit, show_xlabel):
    """Box mass relative to its mean over the test window, with the linear trend across the window that the mass
    criterion tests and the steepest trends it allows (the shaded wedge). The mass itself may leave the wedge."""
    m = np.asarray(S["mass"], dtype=np.float64)
    eps = 1e-9 * max(1.0, abs(w1)) if math.isfinite(w1) else 0.0
    sel = np.isfinite(m) & (tt >= w0 - eps) & (tt <= w1 + eps)
    st = series_stats(tt[sel], m[sel])
    m_ref = st["mean"] if math.isfinite(st["mean"]) else 1.0
    dm_pct = 100.0 * (m - m_ref)                            # (m is in units of the initial mass, like the criterion)
    if math.isfinite(st["drift"]) and math.isfinite(st["drift_err"]) and w1 > w0:
        lim = 100.0 * _steady_limits(st, 0.5 * d["tol"]["mass_tol"])[0]
        drift = 100.0 * st["drift"]
        tm = float(np.mean(tt[sel]))                        # the fit passes through the mean there
        x = np.array([w0, tm, w1])
        f = (x - tm) / (w1 - w0)
        ax.fill_between(x, -lim * np.abs(f), lim * np.abs(f), color=_RX_OK, alpha=0.18, lw=0,
                        label=rf"allowed trend ($\pm {lim:.2g}\%$ across the window)")
        ax.plot(x, drift * f, color=_RX_FG, lw=1.4, ls="--",
                label=f"trend ({drift:+.2g}% across the window)")
    ax.axhline(0.0, color=_RX_SPINE, lw=0.8)
    ax.plot(tt, dm_pct, color="#8D5524", lw=1.5,
            label=f"box mass relative to its window mean (now {_now(dm_pct):+.2g}%)")
    if len(tt):
        ax.scatter([tt[-1]], [dm_pct[-1]], color="#8D5524", s=22, zorder=5)
    _style_time_ax(ax, "Mass change [%]", w0, w1, t_unit, show_xlabel=show_xlabel)
    _legend(ax, loc="best")


def _recent_mean(y) -> float:
    """Mean of the finite values in the last quarter of y, else of all its finite values, else NaN (no warning: a
    log tau level the box does not reach for a while - e.g. -4 while the start-up lifts the photosphere - is NaN
    there, and np.nanmean of an all-NaN slice warned at every page)."""
    y = np.asarray(y, dtype=np.float64)
    for part in (y[-max(len(y) // 4, 1):], y):
        f = part[np.isfinite(part)]
        if f.size:
            return float(np.mean(f))
    return float("nan")


def _hold_to_frame_time(d: dict, t: float) -> dict:
    """page_data with all time series continued to the frame time t with their last sample (samples can be further
    apart than the frames: the time axes then advanced only every 2-3 frames)."""
    ts = np.asarray(d["t"], dtype=np.float64)
    if not len(ts) or not t > ts[-1]:
        return d

    def hold(a, end=None):
        a = np.asarray(a, dtype=np.float64)
        return np.append(a, a[-1] if end is None else end) if len(a) else a

    out = dict(d)
    out["t"], out["metric_t"] = hold(d["t"], t), hold(d["metric_t"], t)
    for k in ("n_turn", "t_turn", "teff_win", "flux_inst"):
        if k in d:
            out[k] = hold(d[k])
    for k in ("scal", "metrics"):
        out[k] = {n: hold(v) for n, v in d[k].items()}
    if d["window"][1] >= ts[-1] > 0.0:                      # shaded test window: up to now
        out["window"] = (d["window"][0], t)
    return out


def render_relax_page(path: str, page: int, d: dict, t: float, title: str, width: int, height: int,
                      t_unit_s: float, t_unit: str, subtitle: str = "") -> None:
    """One relaxation page (page 1..n_pages) at time t."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .viz import _canvas, _rc_theme, _save_png, _title

    with plt.rc_context(_rc_theme(dark=False, font_size=11.0)):
        fig, dpi = _canvas(width, height, facecolor=_RX_BG)
        d = _hold_to_frame_time(d, t)
        tt = np.asarray(d["t"], dtype=np.float64) / t_unit_s
        mt = np.asarray(d["metric_t"], dtype=np.float64) / t_unit_s
        S = d["scal"]
        w0, w1 = float(d["window"][0]) / t_unit_s, float(d["window"][1]) / t_unit_s
        n_pages = 3 if d["model"] == "box-in-star" else 2
        teff_now = _now(S["teff"]) if len(S.get("teff", [])) else float("nan")

        if page == 1:
            name = "time series"
            A = _grid_axes(fig, 3, 2, right=15.65 if d["model"] == "box-in-star" else 14.9, vgap=0.62)

            # (0,0) Teff
            ax = A[0][0]
            tw = np.asarray(d["teff_win"], dtype=np.float64)
            tw_now = _now(tw)
            ax.axhspan(d["teff_in"] * 0.99, d["teff_in"] * 1.01, color=_RX_WIN, alpha=0.11, zorder=0)
            ax.axhline(d["teff_in"], color=_RX_WIN, ls="--", lw=0.95,
                       label=rf"1D nominal ({d['teff_in']:.0f} K, $\pm 1\%$)")
            ax.plot(tt, S["teff"], color=_RX_RED, lw=1.1, alpha=0.80,
                    label=rf"$T_\mathrm{{eff}}$ (now {teff_now:.1f} K)")
            if len(mt):
                ax.plot(mt, tw, color=_RX_NAVY, lw=2.0, label=rf"test-window mean ({tw_now:.1f} K)")
            if "teff_c" in S:
                ax.plot(tt, S["teff_c"], color=_RX_AMBER, lw=1.0, alpha=0.8,
                        label=r"$T_\mathrm{eff}$ (continuum photosphere)")
            if len(tt) and math.isfinite(teff_now):
                ax.scatter([tt[-1]], [S["teff"][-1]], color=_RX_RED, s=22, zorder=5)
            _style_time_ax(ax, r"$T_\mathrm{eff}$ [K]", w0, w1, t_unit, show_xlabel=False)
            _legend(ax, loc="best")
            if math.isfinite(w0) and math.isfinite(w1) and w1 > w0:
                ax.text(0.5 * (w0 + w1), 0.05, "test window", transform=ax.get_xaxis_transform(),
                        fontsize=8.2, color=_RX_SUB, style="italic", ha="center", va="bottom")

            if d["model"] == "box-in-star":
                # (0,1) Velocities
                ax = A[0][1]
                vr = np.asarray(S["vrms"], dtype=np.float64) / 1e5
                vzs = np.asarray(S["vz_rms_surf"], dtype=np.float64) / 1e5
                ax.plot(tt, vzs, color=_RX_TEAL, lw=1.6,
                        label=rf"$v_{{z,\mathrm{{rms}}}}$ surface (now {_now(vzs):.2f} km s$^{{-1}}$)")
                ax.fill_between(tt, 0.0, vzs, color=_RX_TEAL, alpha=0.08)
                ax.plot(tt, vr, color=_RX_BLUE, lw=1.6,
                        label=rf"$v_\mathrm{{rms}}$ box (now {_now(vr):.2f} km s$^{{-1}}$)")
                ax.fill_between(tt, 0.0, vr, color=_RX_BLUE, alpha=0.08)
                if len(tt):
                    ax.scatter([tt[-1], tt[-1]], [vzs[-1], vr[-1]], color=[_RX_TEAL, _RX_BLUE], s=22, zorder=5)
                ax.set_ylim(bottom=0.0)
                _style_time_ax(ax, r"Velocity [km s$^{-1}$]", w0, w1, t_unit, show_xlabel=False)
                _legend(ax, loc="lower right")

                # (1,0) Radial mode <v_z>
                ax = A[1][0]
                vzm = np.asarray(S["vz_mean_surf"], dtype=np.float64) / 1e5
                band = d["tol"]["pmode_tol"] * vzs
                ax.fill_between(tt, -band, band, color=_RX_OK, alpha=0.14, lw=0, label="allowed rms envelope")
                ax.axhline(0.0, color=_RX_SPINE, lw=0.8)
                ax.plot(tt, vzm, color=_RX_PLUM, lw=1.35, label=r"$\langle v_z\rangle$ surface (radial mode)")
                _style_time_ax(ax, r"$\langle v_z\rangle$ [km s$^{-1}$]", w0, w1, t_unit, show_xlabel=False)
                _legend(ax, loc="best")

                # (1,1) Mass change
                _mass_panel(A[1][1], tt, S, d, w0, w1, t_unit, show_xlabel=False)

                ax_n = A[2][0]
                ax_t = A[2][1]
                tturn = np.asarray(d["t_turn"], dtype=np.float64) / t_unit_s
                ax_t.plot(tt, tturn, color=_RX_BLUE, lw=1.6,
                          label=rf"turnover time $D/v$ (now {_now(tturn):.2f} {t_unit})")
                ax_t.fill_between(tt, 0.0, tturn, color=_RX_BLUE, alpha=0.08)
                ax_t.set_ylim(bottom=0.0)
                _style_time_ax(ax_t, rf"$t_\mathrm{{turn}}$ [{t_unit}]", w0, w1, t_unit, show_xlabel=True)
                _legend(ax_t, loc="upper right")
            else:
                # star-in-a-box
                ax = A[0][1]
                ax.axhline(1.0, color=_RX_WIN, ls=":", lw=1.0)
                ax.plot(tt, S["L_ratio"], color=_RX_AMBER, lw=1.5,
                        label=rf"$L_\mathrm{{rad}} / L_\mathrm{{1D}}$ (now {_now(S['L_ratio']):.4f})")
                ax.plot(tt, S["Lcore_ratio"], color=_RX_OK, lw=1.2, alpha=0.85,
                        label=rf"$L_\mathrm{{core}} / L_\mathrm{{1D}}$ (now {_now(S['Lcore_ratio']):.4f})")
                _style_time_ax(ax, r"$L / L_\mathrm{1D}$", w0, w1, t_unit, show_xlabel=False)
                _legend(ax, loc="best")

                ax = A[1][0]
                ax.plot(tt, S["R_ratio"], color=_RX_BLUE, lw=1.5,
                        label=rf"$R^* / R_1$ (now {_now(S['R_ratio']):.4f})")
                ax.plot(tt, S["Rc_ratio"], color=_RX_PLUM, lw=1.3,
                        label=rf"$R_c / R_1$ (now {_now(S['Rc_ratio']):.4f})")
                _style_time_ax(ax, r"$R / R_1$", w0, w1, t_unit, show_xlabel=False)
                _legend(ax, loc="best")

                ax = A[1][1]
                vr = np.asarray(S["vrms"], dtype=np.float64) / 1e5
                ax.plot(tt, vr, color=_RX_BLUE, lw=1.6,
                        label=rf"$v_\mathrm{{rms}}$ (now {_now(vr):.3f} km s$^{{-1}}$)")
                ax.fill_between(tt, 0.0, vr, color=_RX_BLUE, alpha=0.08)
                ax.set_ylim(bottom=0.0)
                _style_time_ax(ax, r"$v_\mathrm{rms}$ [km s$^{-1}$]", w0, w1, t_unit, show_xlabel=False)
                _legend(ax, loc="best")

                _mass_panel(A[2][0], tt, S, d, w0, w1, t_unit, show_xlabel=True)

                ax_n = A[2][1]

            # Turnovers N (shared)
            nt = np.asarray(d["n_turn"], dtype=np.float64)
            need_s, need_w = d["tol"]["skip_turnovers"], d["tol"]["window_turnovers"]
            need_tot = need_s + need_w
            nt_fin = nt[np.isfinite(nt)]
            nt_max = float(np.max(nt_fin)) if nt_fin.size else 0.0
            ax_n.axhspan(need_tot, max(need_tot * 1.4, nt_max * 1.12), color=_RX_OK, alpha=0.09, lw=0)
            ax_n.axhline(need_tot, color=_RX_OK, ls="--", lw=1.2,
                         label=f"needed ({need_s:g} skip + {need_w:g} window)")
            ax_n.plot(tt, nt, color=_RX_AMBER, lw=1.9,
                      label=f"convective turnovers $N$ (now {_now(nt):.2f})")
            ax_n.fill_between(tt, 0.0, nt, color=_RX_AMBER, alpha=0.10)
            ax_n.set_ylim(bottom=0.0)
            _style_time_ax(ax_n, "Turnovers $N$", w0, w1, t_unit, show_xlabel=True)
            _legend(ax_n, loc="best")
            if d["model"] != "box-in-star":
                ax2 = ax_n.twinx()
                ax2.plot(tt, np.asarray(d["t_turn"], dtype=np.float64) / t_unit_s,
                         color=_RX_BLUE, lw=1.0, alpha=0.75)
                ax2.set_ylabel(rf"$t_\mathrm{{turn}}$ [{t_unit}]", color=_RX_BLUE)
                ax2.spines["top"].set_visible(False)

        elif page == 2 and d["model"] == "box-in-star":
            name = "flux, structure, entropy"
            A = _grid_axes(fig, 3, 2, vgap=0.62)

            # (0,0) Flux imbalance vs time
            ax = A[0][0]
            tol_f = d["tol"]["flux_tol"]
            ax.axhspan(1e-4, tol_f, color=_RX_OK, alpha=0.10, lw=0)
            ax.axhline(tol_f, color=_RX_OK, ls="--", lw=1.2, label=f"allowed ({tol_f:.3f})")
            if "flux_inst" in d:
                ax.plot(tt, d["flux_inst"], color="#94A3B8", lw=0.9,
                        label=f"each sample (now {_now(d['flux_inst']):.3f})")
            fw = np.asarray(d["metrics"]["flux"], dtype=np.float64) * tol_f
            if len(mt):
                ax.plot(mt, fw, color=_RX_NAVY, lw=1.9, label=f"test-window avg (now {_now(fw):.3f})")
            ax.set_yscale("log")
            fw_pos = fw[np.isfinite(fw) & (fw > 0)]
            y_bot = max(1e-3, min(tol_f * 0.25, float(np.min(fw_pos)) * 0.7)) if fw_pos.size else max(1e-3, tol_f * 0.25)
            ax.set_ylim(bottom=y_bot)
            _style_time_ax(ax, r"$\max\,|F_\mathrm{tot}/F_\mathrm{top} - 1|$", w0, w1, t_unit, show_xlabel=False)
            _legend(ax, fontsize=9.5, loc="best")

            # (0,1) Flux profile vs z
            ax = A[0][1]
            if "flux_prof" in d:
                zz = np.asarray(d["z"], dtype=np.float64) / 1e8
                fp = d["flux_prof"]
                tot = fp["F_rad"] + fp["F_conv"] + fp["F_kin"]
                ax.axhspan(1.0 - tol_f, 1.0 + tol_f, color=_RX_OK, alpha=0.12, lw=0,
                           label=rf"$1 \pm {tol_f:g}$ target")
                ax.axhline(1.0, color=_RX_WIN, ls=":", lw=1.0)
                ax.axvline(0.0, color=_RX_SPINE, ls=":", lw=0.85)
                if d.get("k_eval0", 0) > 0:
                    ax.axvspan(zz[0], zz[d["k_eval0"]], color="#CBD5E0", alpha=0.45, lw=0,
                               label=d.get("k_eval0_label", "bottom heating layer"))
                ax.plot(zz, fp["F_rad"], color=_RX_BLUE, lw=1.5, label=r"$F_\mathrm{rad}$")
                ax.plot(zz, fp["F_conv"], color=_RX_RED, lw=1.5, label=r"$F_\mathrm{enth}$")
                ax.plot(zz, fp["F_kin"], color=_RX_TEAL, lw=1.4, label=r"$F_\mathrm{kin}$")
                ax.plot(zz, tot, color=_RX_NAVY, lw=2.2, label=r"$F_\mathrm{tot}$")
                ax.set_xlabel(r"$z$ [Mm]  (test-window average)")
                ax.set_ylabel(r"Flux / $F_\mathrm{top}$")
                ax.grid(color=_RX_GRID, lw=0.6)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                _legend(ax, fontsize=9.5, loc="upper left", bbox_to_anchor=(0.03, 0.97), ncol=2)

            # (1,0) <T>(tau) - recent mean (perceptually ordered shallow -> deep)
            ax = A[1][0]
            cmap_tau = plt.cm.plasma(np.linspace(0.08, 0.85, len(LOG_TAU_LEVELS)))
            ax.axhline(0.0, color=_RX_SPINE, lw=0.8)
            for col, L in zip(cmap_tau, LOG_TAU_LEVELS):
                y = S.get(f"T_tau{L:+.0f}")
                if y is None or not np.isfinite(y).any():
                    continue
                ref = _recent_mean(y)
                ax.plot(tt, y - ref, lw=1.3, color=col, label=rf"$\log\tau = {L:+.0f}$ ({ref:.0f} K)")
            _style_time_ax(ax, r"$\langle T\rangle(\tau) - \overline{T}_\mathrm{recent}$ [K]",
                           w0, w1, t_unit, show_xlabel=False)
            _legend(ax, fontsize=9.5, loc="best", ncol=2)

            # (1,1) Key steadiness ratios
            ax = A[1][1]
            ax.axhspan(1e-3, 1.0, color=_RX_OK, alpha=0.10, lw=0)
            ax.axhline(1.0, color=_RX_OK, ls="--", lw=1.2)
            for key, col, lab in (("structure", _RX_BLUE, r"$\langle T\rangle(\tau)$ steady"),
                                  ("entropy", _RX_AMBER, "entropy steady"),
                                  ("vrms", _RX_TEAL, r"$v_\mathrm{rms}$ steady")):
                if len(mt):
                    ax.plot(mt, d["metrics"][key], color=col, lw=1.6, label=f"{lab}: {_ratio_str(d, key)}")
            ax.set_yscale("log")
            ax.set_ylim(3e-2, 1e2)
            _style_time_ax(ax, "Value / allowed  (≤ 1: met)", w0, w1, t_unit, show_xlabel=False)
            _legend(ax, fontsize=9.5, loc="best")

            # (2,0) Entropy drift
            ax = A[2][0]
            tol_s = 100.0 * d["tol"]["entropy_tol"]
            ax.axhspan(-tol_s, tol_s, color=_RX_OK, alpha=0.12, lw=0,
                       label=rf"allowed ($\pm {tol_s:g}\%$ of the jump)")
            ax.axhline(0.0, color=_RX_SPINE, lw=0.8)
            jmp = np.asarray(S["s_deep"], dtype=np.float64) - np.asarray(S["s_min"], dtype=np.float64)
            jref = _recent_mean(jmp)
            for key, col, lab in (("s_deep", _RX_RED, r"$s_\mathrm{deep}$ (adiabat)"),
                                  ("s_min", _RX_BLUE, r"$s_\mathrm{min}$ (superadiabatic top)")):
                y = np.asarray(S[key], dtype=np.float64)
                if not np.isfinite(y).any() or not (math.isfinite(jref) and jref > 0.0):
                    continue
                ref = _recent_mean(y)
                if math.isfinite(ref):
                    exp_r = int(math.floor(math.log10(abs(ref)))) if ref != 0.0 else 0
                    ax.plot(tt, 100.0 * (y - ref) / jref, color=col, lw=1.5,
                            label=rf"{lab}: ${ref / (10.0 ** exp_r):.4f}\times 10^{{{exp_r}}}$")
            _style_time_ax(ax, r"$(s - \overline{s})$ / jump [%]", w0, w1, t_unit, show_xlabel=True)
            _legend(ax, fontsize=9.5, loc="best")

            # (2,1) Entropy jump (scaled dynamically by power of 10 so matplotlib never adds a floating offset)
            ax = A[2][1]
            ds = np.asarray(S["s_deep"], dtype=np.float64) - np.asarray(S["s_min"], dtype=np.float64)
            ds_fin = ds[np.isfinite(ds) & (ds > 0)]
            if ds_fin.size:
                exp_d = int(math.floor(math.log10(float(np.median(ds_fin)))))
                scale_d = 10.0 ** exp_d
                ds_s = ds / scale_d
                ax.plot(tt, ds_s, color=_RX_PLUM, lw=1.6,
                        label=rf"$s_\mathrm{{deep}} - s_\mathrm{{min}}$ (now {_now(ds_s):.3f} $\times 10^{{{exp_d}}}$)")
                ax.fill_between(tt, float(np.nanmin(ds_s)) * 0.96, ds_s, color=_RX_PLUM, alpha=0.08)
                ylab_d = rf"Entropy jump [$10^{{{exp_d}}}\ \mathrm{{erg\,g^{{-1}}\,K^{{-1}}}}$]"
            else:
                ax.plot(tt, ds, color=_RX_PLUM, lw=1.6, label=r"$s_\mathrm{deep} - s_\mathrm{min}$")
                ylab_d = r"Entropy jump [erg g$^{-1}$ K$^{-1}$]"
            _style_time_ax(ax, ylab_d, w0, w1, t_unit, show_xlabel=True)
            _legend(ax, fontsize=9.5, loc="best")

        else:
            name = "relaxation criteria"
            ax_l = fig.add_axes([0.90 / 16.0, 0.72 / 9.0, 6.45 / 16.0, 6.65 / 9.0])
            ax_r = fig.add_axes([7.85 / 16.0, 0.62 / 9.0, 7.75 / 16.0, 6.85 / 9.0])
            _metric_plot(ax_l, d, t_unit_s)
            _style_time_ax(ax_l, "Value / allowed  (≤ 1: met)", w0, w1, t_unit, show_xlabel=True)
            ax_l.set_title("Criterion trajectories over trailing test window", fontsize=12.0, fontweight="bold", pad=8)
            _legend(ax_l, fontsize=9.5, loc="best", ncol=2, compact=True)
            _status_scorecard(ax_r, d)

        _title(fig, f"{title}   Relaxation {page}/{n_pages}: {name}", t, t_unit_s, t_unit, teff_now, d["teff_in"],
               subtitle, dark=False)
        _save_png(fig, path, dpi=dpi, facecolor=_RX_BG)
        plt.close(fig)
