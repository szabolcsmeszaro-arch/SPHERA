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

    # ------------------------------------------------------------------ device copies + lookup
    def to_device(self, xp: Any) -> "EOSTable":
        """Return a copy whose tables live on the array backend ``xp``."""
        return EOSTable(self.lrho, self.le, self.e_off, xp.asarray(self.T), xp.asarray(self.logP), xp.asarray(self.gamma1),
                        self.s)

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
        """Specific internal energy e(rho) [erg/g] at temperature T_target for every log rho of the table (the
        row's lowest tabulated e where T_target is below the row's range)."""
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

    def save(self, path: str) -> None:
        tmp = path + ".tmp.npz"
        extra = {} if self.s is None else {"s": self.s}
        np.savez(tmp, lrho=self.lrho, le=self.le, e_off=self.e_off, T=self.T, logP=self.logP, gamma1=self.gamma1, **extra)
        os.replace(tmp, path)

    @staticmethod
    def load(path: str) -> "EOSTable":
        with np.load(path) as z:
            return EOSTable(z["lrho"], z["le"], float(z["e_off"]), z["T"], z["logP"], z["gamma1"],
                            z["s"] if "s" in z.files else None)


def build_eos_table(
    abund,
    cache_dir: Optional[str] = None,
    logT_range=(3.30, 5.00), dlogT=0.01,
    logP_range=(-4.0, 10.5), dlogP=0.04,
    logrho_range=(-13.0, -1.0), n_rho=601, n_e=601,
) -> EOSTable:
    """Build (or load from ``cache_dir``) the (rho, e) EOS table for the abundance table ``abund``."""
    from sphera.eos_chemistry import EOSSolver

    key_src = (np.asarray(abund.ratio_to_h, dtype=np.float64).tobytes()
               + repr((logT_range, dlogT, logP_range, dlogP, logrho_range, n_rho, n_e, "eos3d_v2")).encode())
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
    ok = np.array([s.converged and not s.thermo_clamped for s in sts]).reshape(shape)
    rho = np.array([s.rho for s in sts]).reshape(shape)
    u = np.array([s.u_spec for s in sts]).reshape(shape)
    g1 = np.array([s.gamma_1 for s in sts]).reshape(shape)
    ok &= np.isfinite(rho) & np.isfinite(u) & np.isfinite(g1) & (rho > 0) & (g1 > 1.0)
    s_TP = _entropy_on_TP(lT, lP, rho, u, ok, abund)

    # (log T, log P) -> (log T, log rho): at fixed T, rho increases monotonically with P
    lrho_t = np.linspace(logrho_range[0], logrho_range[1], n_rho)
    lP_tr = np.full((len(lT), n_rho), np.nan)
    u_tr = np.full((len(lT), n_rho), np.nan)
    g1_tr = np.full((len(lT), n_rho), np.nan)
    s_tr = np.full((len(lT), n_rho), np.nan)
    for it in range(len(lT)):
        m = ok[it]
        if m.sum() < 4:
            continue
        lr = np.log10(rho[it, m])
        o = np.argsort(lr)
        lr, lpp, uu, gg = lr[o], lP[m][o], u[it, m][o], g1[it, m][o]
        inside = (lrho_t >= lr[0]) & (lrho_t <= lr[-1])
        lP_tr[it, inside] = np.interp(lrho_t[inside], lr, lpp)
        u_tr[it, inside] = np.interp(lrho_t[inside], lr, uu)
        g1_tr[it, inside] = np.interp(lrho_t[inside], lr, gg)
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
    s_tab = np.full((n_rho, n_e), np.nan)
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
        T_tab[ir] = 10.0 ** np.interp(le_t, le_c, lT_c)      # clamps outside the column's e range
        lP_tab[ir] = np.interp(le_t, le_c, lP_c)
        g1_tab[ir] = np.interp(le_t, le_c, g_c)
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

    table = EOSTable(lrho_t, le_t, e_off, T_tab, lP_tab, g1_tab, s_tab)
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
            Pm = 0.5 * (P[last[1]] + P[cur[1]])
            s[cur] = s[last] + dsdu * ((u[cur] - u[last]) + Pm * (V[cur] - V[last]))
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
