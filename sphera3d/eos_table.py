"""Tabulated equation of state for the 3D hydrodynamics: (rho, e) -> T, P, Gamma_1.

Built once per composition from SPHERA's EOS (``sphera.eos_chemistry.EOSSolver``: Saha ionisation, 60 molecules,
negative ions, internal energy including ionisation/dissociation energies), then inverted:

  (log T, log P)  --SPHERA EOS-->  rho, e, Gamma_1
  (log T, log P)  --interpolate at fixed T-->   (log T, log rho)
  (log T, log rho) --invert e(T) at fixed rho-->  (log rho, log(e + e_off))

The hydro code looks up T, P and Gamma_1 by bilinear interpolation in (log rho, log(e + e_off)); ``e_off`` shifts
e (which can be negative where molecules form, since dissociation energies are counted) onto a positive axis.

Specific entropy s [erg/g/K] (for the bottom-entropy boundary condition): SPHERA's EOS has no entropy, so it is
integrated from T ds = de + P d(1/rho) on the native (T, P) grid - along the isotherm T = 4000 K, then along every
isobar - using only converged EOS points, and transferred to (rho, e) like the other quantities. Zero point: at
T = 4000 K, P = 1 dyn/cm^2 (neutral atomic gas) s equals the ideal-gas Sackur-Tetrode entropy of H (g = 2) and He
(g = 1) atoms, nuclear spins excluded; metals and free electrons (~1e-4 of the particles there) are neglected, so
the zero point is good to ~0.1%. Other codes use other zero points: compare entropy differences, not absolute values.
"""

import hashlib
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass
class EOSTable:
    lrho: np.ndarray      # log10 rho [g/cm^3], uniform
    le: np.ndarray        # log10(e + e_off) [erg/g], uniform
    e_off: float          # [erg/g]
    T: np.ndarray         # (n_rho, n_e) [K]
    logP: np.ndarray      # (n_rho, n_e) log10 P_gas [dyn/cm^2]
    gamma1: np.ndarray    # (n_rho, n_e)
    s: Optional[np.ndarray] = None   # (n_rho, n_e) specific entropy [erg/g/K] (host array; NaN where unknown)
    logne: Optional[np.ndarray] = None   # (n_rho, n_e) log10 electron density [cm^-3] (host array; for snapshots)

    # ------------------------------------------------------------------ device copies + lookup
    def to_device(self, xp: Any) -> "EOSTable":
        """Return a copy whose tables live on the array backend ``xp``."""
        return EOSTable(self.lrho, self.le, self.e_off, xp.asarray(self.T), xp.asarray(self.logP), xp.asarray(self.gamma1),
                        self.s, self.logne)

    # ------------------------------------------------------------------ electron density (host side)
    def electron_density(self, rho, e):
        """Electron number density n_e [cm^-3] at (rho, e) (NumPy, bilinear in log n_e like ``lookup``), or None if
        the table has none (built before 2026-12-21)."""
        if self.logne is None:
            return None
        rho = np.asarray(rho, dtype=np.float64)
        e = np.asarray(e, dtype=np.float64)
        x = np.clip((np.log10(np.maximum(rho, 1e-300)) - self.lrho[0]) / (self.lrho[1] - self.lrho[0]), 0.0, len(self.lrho) - 1.000001)
        y = np.clip((np.log10(np.maximum(e + self.e_off, 1.0)) - self.le[0]) / (self.le[1] - self.le[0]), 0.0, len(self.le) - 1.000001)
        i, j = x.astype(np.int64), y.astype(np.int64)
        fx, fy = x - i, y - j
        t = self.logne
        return 10.0 ** ((1.0 - fx) * ((1.0 - fy) * t[i, j] + fy * t[i, j + 1]) + fx * ((1.0 - fy) * t[i + 1, j] + fy * t[i + 1, j + 1]))

    # ------------------------------------------------------------------ entropy (host side)
    def entropy(self, rho, e):
        """Specific entropy [erg/g/K] at (rho, e) (NumPy, bilinear like ``lookup``)."""
        if self.s is None:
            raise ValueError("this EOS table has no entropy (rebuild it)")
        rho = np.asarray(rho, dtype=np.float64)
        e = np.asarray(e, dtype=np.float64)
        x = np.clip((np.log10(np.maximum(rho, 1e-300)) - self.lrho[0]) / (self.lrho[1] - self.lrho[0]), 0.0, len(self.lrho) - 1.000001)
        y = np.clip((np.log10(np.maximum(e + self.e_off, 1.0)) - self.le[0]) / (self.le[1] - self.le[0]), 0.0, len(self.le) - 1.000001)
        i, j = x.astype(np.int64), y.astype(np.int64)
        fx, fy = x - i, y - j
        t = self.s
        return ((1.0 - fx) * ((1.0 - fy) * t[i, j] + fy * t[i, j + 1]) + fx * ((1.0 - fy) * t[i + 1, j] + fy * t[i + 1, j + 1]))

    def e_at_temperature(self, T_target: float) -> np.ndarray:
        """Specific internal energy e(rho) [erg/g] at temperature T_target for every log rho of the table, from the
        table's own T(rho, e) (which continues beyond each density's computed range, so T_target below a row's
        computed range is still found there; the row's lowest e only below the whole table)."""
        T_tab = np.asarray(self.T.get() if hasattr(self.T, "get") else self.T, dtype=np.float64)
        e_axis = 10.0 ** self.le - self.e_off
        out = np.empty(len(self.lrho))
        for ir in range(len(self.lrho)):
            row = np.maximum.accumulate(T_tab[ir])
            out[ir] = np.interp(T_target, row, e_axis)
        return out

    def e_on_adiabat(self, s_target: float) -> np.ndarray:
        """Specific internal energy e(rho) [erg/g] on the adiabat s = s_target, for every log rho of the table
        (NaN where the table's entropy range at that density does not contain s_target)."""
        if self.s is None:
            raise ValueError("this EOS table has no entropy (rebuild it)")
        out = np.full(len(self.lrho), np.nan)
        e_axis = 10.0 ** self.le - self.e_off
        for ir in range(len(self.lrho)):
            row = self.s[ir]
            m = np.isfinite(row)
            if m.sum() < 4:
                continue
            sr, er = row[m], e_axis[m]
            sr = np.maximum.accumulate(sr)                 # s increases with e at fixed rho (ds/de = 1/T)
            if sr[0] <= s_target <= sr[-1]:
                out[ir] = np.interp(s_target, sr, er)
        return out

    def lookup(self, xp: Any, rho: Any, e: Any):
        """Bilinear (log rho, log(e + e_off)) interpolation -> (T, P, Gamma_1); inputs/outputs are backend arrays."""
        from .gpu_ops import eos_lookup, is_cupy

        if is_cupy(xp):
            rho, e = xp.broadcast_arrays(xp.asarray(rho, dtype=xp.float64), xp.asarray(e, dtype=xp.float64))
            return eos_lookup(self, rho, e)
        from . import cpu_numba
        if cpu_numba.available() and max(np.size(rho), np.size(e)) >= cpu_numba.MIN_CELLS:
            return cpu_numba.eos_lookup(self, rho, e)        # multi-core
        x = (xp.log10(xp.maximum(rho, 1.0e-300)) - self.lrho[0]) / (self.lrho[1] - self.lrho[0])
        y = (xp.log10(xp.maximum(e + self.e_off, 1.0)) - self.le[0]) / (self.le[1] - self.le[0])
        nx, ny = len(self.lrho), len(self.le)
        x = xp.clip(x, 0.0, nx - 1.000001)
        y = xp.clip(y, 0.0, ny - 1.000001)
        i = x.astype(xp.int32)
        j = y.astype(xp.int32)
        fx = x - i
        fy = y - j
        def interp(tab):
            return ((1.0 - fx) * ((1.0 - fy) * tab[i, j] + fy * tab[i, j + 1])
                    + fx * ((1.0 - fy) * tab[i + 1, j] + fy * tab[i + 1, j + 1]))
        return interp(self.T), 10.0 ** interp(self.logP), interp(self.gamma1)

    def dTde(self, xp: Any, rho: Any, e: Any):
        """dT/de of the table's interpolant at (rho, e) (bilinear in log rho, log(e + e_off)): the slope of the e
        interval, at and beyond the table ends that of the end interval. c_v = 1 / dTde. (A forward difference
        T(e + de) - T(e) was 0 at the hot end of the table, c_v ~ 1e7 x too large, and the implicit radiative
        relaxation off for exactly the overheated cells; until 2026-12-21.)"""
        x = (xp.log10(xp.maximum(rho, 1.0e-300)) - self.lrho[0]) / (self.lrho[1] - self.lrho[0])
        ee = xp.maximum(e + self.e_off, 1.0)
        dy = float(self.le[1] - self.le[0])
        y = (xp.log10(ee) - self.le[0]) / dy
        nx, ny = len(self.lrho), len(self.le)
        x = xp.clip(x, 0.0, nx - 1.000001)
        y = xp.clip(y, 0.0, ny - 1.000001)
        i = x.astype(xp.int32)
        j = y.astype(xp.int32)
        fx = x - i
        T = self.T
        dTdy = (1.0 - fx) * (T[i, j + 1] - T[i, j]) + fx * (T[i + 1, j + 1] - T[i + 1, j])
        return dTdy / (dy * math.log(10.0) * ee)

    def save(self, path: str) -> None:
        tmp = path + ".tmp.npz"
        extra = {} if self.s is None else {"s": self.s}
        if self.logne is not None:
            extra["logne"] = self.logne
        np.savez(tmp, lrho=self.lrho, le=self.le, e_off=self.e_off, T=self.T, logP=self.logP, gamma1=self.gamma1, **extra)
        os.replace(tmp, path)

    @staticmethod
    def load(path: str) -> "EOSTable":
        with np.load(path) as z:
            return EOSTable(z["lrho"], z["le"], float(z["e_off"]), z["T"], z["logP"], z["gamma1"],
                            z["s"] if "s" in z.files else None, z["logne"] if "logne" in z.files else None)


def build_eos_table(
    abund,
    cache_dir: Optional[str] = None,
    logT_range=(3.30, 5.00), dlogT=0.01,
    logP_range=(-4.0, 10.5), dlogP=0.04,
    logrho_range=(-13.0, -1.0), n_rho=601, n_e=1201,
) -> EOSTable:
    """Build (or load from ``cache_dir``) the (rho, e) EOS table for the abundance table ``abund``."""
    from sphera.eos_chemistry import EOSSolver
    from sphera.version import EOS_TABLE_VERSION

    key_src = (np.asarray(abund.ratio_to_h, dtype=np.float64).tobytes()
               + repr((logT_range, dlogT, logP_range, dlogP, logrho_range, n_rho, n_e, EOS_TABLE_VERSION)).encode())
    key = hashlib.sha1(key_src).hexdigest()[:16]
    path = os.path.join(cache_dir, f"eos3d_{key}.npz") if cache_dir else None
    if path and os.path.exists(path):
        return EOSTable.load(path)

    t0 = time.time()
    eos = EOSSolver(abund)
    lT = np.arange(logT_range[0], logT_range[1] + 0.5 * dlogT, dlogT)
    lP = np.arange(logP_range[0], logP_range[1] + 0.5 * dlogP, dlogP)
    TT, PP = np.meshgrid(10.0 ** lT, 10.0 ** lP, indexing="ij")
    sts = eos.solve_batch(TT.ravel(), PP.ravel(), with_thermo=True, raise_on_fail=False)
    shape = TT.shape
    # converged points are kept even where the EOS clamped a derivative (thermo_clamped: e.g. Gamma_1 < 1.05 in
    # low-pressure ionisation / dissociation zones): rho and e come from the converged solution; Gamma_1 is then the
    # clamped value, used only for the hydro's signal speeds (the pressure comes from the table's P(rho, e))
    ok = np.array([s.converged for s in sts]).reshape(shape)
    rho = np.array([s.rho for s in sts]).reshape(shape)
    u = np.array([s.u_spec for s in sts]).reshape(shape)
    g1 = np.array([s.gamma_1 for s in sts]).reshape(shape)
    lne = np.log10(np.maximum(np.array([s.n_e for s in sts], dtype=np.float64).reshape(shape), 1e-300))
    ok &= np.isfinite(rho) & np.isfinite(u) & np.isfinite(g1) & (rho > 0) & (g1 > 1.0)
    s_TP = _entropy_on_TP(lT, lP, rho, u, ok, abund)

    # (log T, log P) -> (log T, log rho): at fixed T, rho increases monotonically with P
    lrho_t = np.linspace(logrho_range[0], logrho_range[1], n_rho)
    lP_tr = np.full((len(lT), n_rho), np.nan)
    u_tr = np.full((len(lT), n_rho), np.nan)
    g1_tr = np.full((len(lT), n_rho), np.nan)
    ne_tr = np.full((len(lT), n_rho), np.nan)
    s_tr = np.full((len(lT), n_rho), np.nan)
    for it in range(len(lT)):
        m = ok[it]
        if m.sum() < 4:
            continue
        lr = np.log10(rho[it, m])
        o = np.argsort(lr)
        lr, lpp, uu, gg, nn = lr[o], lP[m][o], u[it, m][o], g1[it, m][o], lne[it, m][o]
        inside = (lrho_t >= lr[0]) & (lrho_t <= lr[-1])
        lP_tr[it, inside] = np.interp(lrho_t[inside], lr, lpp)
        u_tr[it, inside] = np.interp(lrho_t[inside], lr, uu)
        g1_tr[it, inside] = np.interp(lrho_t[inside], lr, gg)
        ne_tr[it, inside] = np.interp(lrho_t[inside], lr, nn)
        ms = np.isfinite(s_TP[it, m][o])
        if ms.sum() >= 2:
            lrs, ss = lr[ms], s_TP[it, m][o][ms]
            ins = (lrho_t >= lrs[0]) & (lrho_t <= lrs[-1])
            s_tr[it, ins] = np.interp(lrho_t[ins], lrs, ss)

    # (log T, log rho) -> (log rho, log(e + e_off)): at fixed rho, e increases monotonically with T
    u_min = np.nanmin(u_tr)
    e_off = float(max(0.0, -u_min) + 1.0e9)
    le_all = np.log10(u_tr + e_off)
    le_t = np.linspace(np.nanmin(le_all), np.nanmax(le_all), n_e)
    T_tab = np.empty((n_rho, n_e))
    lP_tab = np.empty((n_rho, n_e))
    g1_tab = np.empty((n_rho, n_e))
    ne_tab = np.empty((n_rho, n_e))                     # log10 n_e (snapshots: for spectral synthesis codes)
    s_tab = np.full((n_rho, n_e), np.nan)
    lT_lo, lT_hi = float(lT[0]) - 0.3, float(lT[-1]) + 0.3        # bounds of the continuation beyond the columns
    for ir in range(n_rho):
        m = np.isfinite(le_all[:, ir])
        if m.sum() < 4:  # density outside the computed range: copy the nearest valid column later
            T_tab[ir] = np.nan
            continue
        le_c = le_all[m, ir]
        lT_c = lT[m]
        lP_c = lP_tr[m, ir]
        g_c = g1_tr[m, ir]
        le_c = np.maximum.accumulate(le_c)  # guard tiny non-monotonic noise
        lT_row = np.interp(le_t, le_c, lT_c)
        lP_row = np.interp(le_t, le_c, lP_c)
        # beyond the column's computed e range: continue log T and log P linearly in log(e + e_off) with the slopes
        # of the column's end (not flat: a flat T made c_v = de / dT infinite there, switching the implicit
        # radiative coupling off and putting the temperature floor at the wrong e)
        for side in (0, 1):
            k = np.arange(min(4, len(le_c))) if side == 0 else np.arange(len(le_c) - min(4, len(le_c)), len(le_c))
            k0, k1 = k[0], k[-1]
            dle = le_c[k1] - le_c[k0]
            dlT = lT_c[k1] - lT_c[k0]
            if dle <= 0.0 or dlT <= 0.0:
                continue
            bT = max(dlT / dle, 1.0e-3)
            out = le_t < le_c[0] if side == 0 else le_t > le_c[-1]
            ke = 0 if side == 0 else len(le_c) - 1
            lT_row[out] = np.clip(lT_c[ke] + bT * (le_t[out] - le_c[ke]), lT_lo, lT_hi)
            # P from the (bounded) T continuation at fixed rho with a bounded d log P / d log T (ideal gas: 1; the
            # slope in log(e + e_off) alone is unbounded where e_off >> e, e.g. 1e-31 dyn/cm^2 at 1000 K)
            bPT = float(np.clip((lP_c[k1] - lP_c[k0]) / dlT, 0.5, 5.0))
            lP_row[out] = lP_c[ke] + bPT * (lT_row[out] - lT_c[ke])
        T_tab[ir] = 10.0 ** np.clip(lT_row, lT_lo, lT_hi)
        lP_tab[ir] = lP_row
        g1_tab[ir] = np.interp(le_t, le_c, g_c)                # Gamma_1: the column's end values beyond it
        ne_tab[ir] = np.interp(le_t, le_c, ne_tr[m, ir])        # log n_e: likewise
        s_c = s_tr[m, ir]
        ms = np.isfinite(s_c)
        if ms.sum() >= 2:                                  # entropy: no clamping outside the known e range
            le_s = le_c[ms]
            ins = (le_t >= le_s[0]) & (le_t <= le_s[-1])
            s_tab[ir, ins] = np.interp(le_t[ins], le_s, s_c[ms])
    bad = ~np.isfinite(T_tab[:, 0])
    if bad.any():
        good = np.where(~bad)[0]
        for ir in np.where(bad)[0]:
            src = good[np.argmin(np.abs(good - ir))]
            T_tab[ir], lP_tab[ir], g1_tab[ir] = T_tab[src], lP_tab[src] + (lrho_t[ir] - lrho_t[src]), g1_tab[src]
            ne_tab[ir] = ne_tab[src] + (lrho_t[ir] - lrho_t[src])    # n_e ~ rho at a fixed ionisation

    table = EOSTable(lrho_t, le_t, e_off, T_tab, lP_tab, g1_tab, s_tab, ne_tab)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        table.save(path)
    print(f"[3D-EOS] Built (rho, e) EOS table {n_rho}x{n_e} from {ok.sum():,} SPHERA EOS points in {time.time() - t0:.1f}s")
    return table


def _entropy_on_TP(lT, lP, rho, u, ok, abund, T_anchor=4000.0, P_anchor=1.0):
    """Specific entropy [erg/g/K] on the (log T, log P) grid from T ds = du + P d(1/rho) (trapezoidal steps between
    converged neighbouring points): first along the isotherm T_anchor, then along every isobar. Zero point: the
    Sackur-Tetrode entropy of neutral atomic H (g = 2) + He (g = 1) at (T_anchor, P_anchor)."""
    from sphera.constants import H_PLANCK, K_BOLTZ, M_U

    T = 10.0 ** lT
    P = 10.0 ** lP
    V = 1.0 / rho
    s = np.full(rho.shape, np.nan)
    ia = int(np.argmin(np.abs(lT - np.log10(T_anchor))))
    ipa = int(np.argmin(np.abs(lP - np.log10(P_anchor))))
    if not ok[ia, ipa]:
        raise RuntimeError("EOS not converged at the entropy anchor point")
    # Sackur-Tetrode zero point
    n_h = rho[ia, ipa] / (abund.mu_h * M_U)
    s0 = 0.0
    for ratio, m_amu, g in ((1.0, 1.00794, 2.0), (float(abund.ratio_to_h[2]), 4.002602, 1.0)):
        n = ratio * n_h
        lam3 = (2.0 * np.pi * m_amu * M_U * K_BOLTZ * T[ia] / H_PLANCK ** 2) ** 1.5
        s0 += n * K_BOLTZ * (np.log(lam3 * g / n) + 2.5)
    s[ia, ipa] = s0 / rho[ia, ipa]

    def walk(line_idx, fixed_T):
        """Integrate s along an ordered list of (it, ip) grid points that starts at a point with known s."""
        last = line_idx[0]
        for cur in line_idx[1:]:
            if not ok[cur]:
                continue
            Tm = T[last[0]], T[cur[0]]
            dsdu = 0.5 * (1.0 / Tm[0] + 1.0 / Tm[1])
            if fixed_T:     # along the isotherm: int P dV = d(P V) - int P V d ln P (P V varies little, trapezoid
                            # in ln P; the plain trapezoid <P> dV erred by ~7e-4 of each step, one-sided). The
                            # d(P V) term matters where the mean molecular weight changes (H2 formation at 4000 K)
                PV0, PV1 = P[last[1]] * V[last], P[cur[1]] * V[cur]
                PdV = (PV1 - PV0) - 0.5 * (PV0 + PV1) * np.log(P[cur[1]] / P[last[1]])
            else:           # along an isobar P dV is exact
                PdV = P[cur[1]] * (V[cur] - V[last])
            s[cur] = s[last] + dsdu * ((u[cur] - u[last]) + PdV)
            last = cur

    nP = len(lP)
    walk([(ia, ip) for ip in range(ipa, nP)], True)
    walk([(ia, ip) for ip in range(ipa, -1, -1)], True)
    for ip in range(nP):
        if not np.isfinite(s[ia, ip]):
            continue
        walk([(it, ip) for it in range(ia, len(lT))], False)
        walk([(it, ip) for it in range(ia, -1, -1)], False)
    return s
