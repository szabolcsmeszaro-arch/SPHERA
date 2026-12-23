"""1D model atmosphere (MARCS .mod and ATLAS9 .atm) from a finished 3D model: the <3D> average.

The 3D structure is averaged over surfaces of constant Rosseland optical depth (<3D>_tau, as for the Stagger and
CO5BOLD grids; Magic et al. 2013) and over the snapshots of the Teff averaging window (the second half of the run
by default):

* box in a star: tau_Ross is integrated down every vertical column from the top of the box; T, P_gas, rho,
  kappa_Ross, the height z, v_z^2 and the turbulent pressure rho v_z^2 are interpolated onto a common log tau_Ross
  grid and averaged horizontally over the columns that reach each level (the 3D range ends where half of the
  columns end: near the top, hot shock-heated columns stop at a larger tau than cool ones); the convective (enthalpy + kinetic) flux is averaged over planes of constant
  height and mapped to the mean log tau_Ross of each plane;
* star in a box: the same quantities averaged over spherical shells around the centre, with tau_Ross integrated
  radially inwards from the edge of the box (a shell rather than a tau surface average: the photosphere of the
  global model is not resolved well enough for column-by-column optical depths).

Rosseland opacities come from the opacity bins (1 / kappa_R = sum_b dB_b/dT / kappa_b / sum_b dB_b/dT), calibrated
with the 1D reference model's own Rosseland opacity as a function of the gas pressure (the bins reproduce it only
approximately in the photosphere). Where the box does not cover the standard depth grid (above its top, or below
its bottom), the 1D reference model is joined on with the ratios of the 3D average to the reference model at the
edge of the box. The 3D code has no radiation pressure: P_rad and g_rad follow the grey Eddington approximation.

The files are written by the 1D code's own writers (sphera.marcs_io, sphera.atlas9_io) from an AtmosphereModel
built here; afterwards the header lines are relabelled as a 3D average and the MARCS Pturb column is filled with
<rho v_z^2>.
"""

import glob
import math
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

SIGMA_SB = 5.670374419e-5
C_LIGHT = 2.99792458e10
G_GRAV = 6.67430e-8
M_SUN = 1.989e33


def rosseland_bins(opa, T, P):
    """Rosseland mass opacity [cm^2/g] from the binned table (host arrays of any shape)."""
    T = np.asarray(T, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    k = opa.kappa(np, T, P)
    # weights dB_b/dT of the table's interpolant (at and beyond its ends the end interval's slope); a forward
    # difference B(1.001 T) - B(T) was 0 above the Planck table, which gave a zero opacity (until 2026-12-21)
    dB = opa.dBdT(np, T, opa.planck(np, T))
    return np.sum(dB, axis=0) / np.maximum(np.sum(dB / np.maximum(k, 1e-300), axis=0), 1e-300)


def _reference_profiles(ref):
    """The 1D reference model sorted by log tau_Ross (top first), with its Rosseland mass opacity (the model's own,
    else tau |d ln tau / dz| / rho: d tau / dz of 10^lt on the log-spaced grid was 20-27% off at the ends)."""
    o = np.argsort(ref.log_tau_ross)
    lt = np.asarray(ref.log_tau_ross, dtype=np.float64)[o]
    z = np.asarray(ref.z, dtype=np.float64)[o]
    T = np.asarray(ref.T, dtype=np.float64)[o]
    P = np.asarray(ref.P_gas, dtype=np.float64)[o]
    rho = np.asarray(ref.rho, dtype=np.float64)[o]
    tau = 10.0 ** lt
    if getattr(ref, "chi_ross", None) is not None and len(ref.chi_ross) == len(lt):
        kap = np.asarray(ref.chi_ross, dtype=np.float64)[o]
    else:
        kap = tau * np.abs(np.gradient(lt * math.log(10.0), z)) / rho
    return {"lt": lt, "z": z, "T": T, "P": P, "rho": rho, "kap": kap}


def _kappa_correction(opa, refp):
    """(ln P grid, ln correction) so that the binned Rosseland opacity matches the 1D model's along its
    structure; applied as a function of ln P_gas, clamped at the ends."""
    kb = rosseland_bins(opa, refp["T"], refp["P"])
    lnc = np.log(np.maximum(refp["kap"], 1e-300) / np.maximum(kb, 1e-300))
    lnP = np.log(refp["P"])
    o = np.argsort(lnP)
    ok = np.isfinite(lnc[o])
    return lnP[o][ok], np.clip(lnc[o][ok], -3.0, 3.0)


def _kappa(opa, corr, T, P):
    return rosseland_bins(opa, T, P) * np.exp(np.interp(np.log(np.maximum(P, 1e-300)), corr[0], corr[1]))


def _snapshots(snap_dir: str, t_from: float) -> List[str]:
    files = sorted(glob.glob(os.path.join(snap_dir, "snap_*.npz")))
    sel = []
    for f in files:
        with np.load(f, allow_pickle=False) as d:
            if float(d["t"]) >= t_from - 1e-6:
                sel.append(f)
    return sel or files[-1:]


def _interp_columns(lt_col, q_col, grid):
    """Interpolate each column (axis 0 = depth, increasing log tau) of q onto grid; returns (len(grid), ncol)."""
    out = np.empty((len(grid), lt_col.shape[1]))
    for j in range(lt_col.shape[1]):
        out[:, j] = np.interp(grid, lt_col[:, j], q_col[:, j])
    return out


def average_box(snap_files, opa, corr, g_of_z, dlt: float = 0.05) -> Dict[str, Any]:
    """<3D>_tau average of box-in-a-star snapshots (arrays [z, x, y], z increasing upwards)."""
    acc: Dict[str, Any] = {}
    grids = []
    per_snap = []
    for f in snap_files:
        with np.load(f, allow_pickle=False) as d:
            z = np.asarray(d["z"], dtype=np.float64)
            T, P, rho, vx, vy, vz, e = (np.asarray(d[k], dtype=np.float64)
                                        for k in ("T", "P", "rho", "vx", "vy", "vz", "e"))
        nz = len(z)
        v2c = (vx * vx + vy * vy + vz * vz).reshape(nz, -1)
        Tc = T.reshape(nz, -1)
        Pc = P.reshape(nz, -1)
        rc = rho.reshape(nz, -1)
        vc = vz.reshape(nz, -1)
        kap = _kappa(opa, corr, Tc, Pc)
        # tau from the top (last index) downwards; above the top an isothermal column: tau_top = kappa P / g
        g_top = float(g_of_z(z[-1]))
        tau = np.empty_like(kap)
        tau[-1] = kap[-1] * Pc[-1] / g_top
        for k in range(nz - 2, -1, -1):
            tau[k] = tau[k + 1] + 0.5 * (kap[k] * rc[k] + kap[k + 1] * rc[k + 1]) * (z[k + 1] - z[k])
        lt = np.log10(np.maximum(tau, 1e-300))[::-1]            # increasing log tau (top first)
        # convective flux on planes of constant z: enthalpy flux (mass-flux corrected) + kinetic energy flux
        h = (e + P / rho).reshape(nz, -1)
        mf = rc * vc
        Fc = np.mean(mf * h, axis=1) - np.mean(mf, axis=1) * np.mean(h, axis=1) + np.mean(0.5 * rc * v2c * vc, axis=1)
        lt_plane = np.mean(lt[::-1], axis=1)                     # mean log tau of each z plane (bottom first)
        # depth range reached by at least half of the columns; each tau level is averaged over the columns that
        # reach it (near the top hot, shock-heated columns end at a larger tau than the cool ones)
        lo, hi = float(np.percentile(lt[0], 50)), float(np.percentile(lt[-1], 50))
        grids.append((lo, hi))
        per_snap.append((lt, Tc[::-1], np.log(Pc[::-1]), rc[::-1], kap[::-1], (z[:, None] + 0 * Tc)[::-1],
                         (rc * vc * vc)[::-1], (vc * vc)[::-1], lt_plane, Fc))
    lo = max(g[0] for g in grids)
    hi = min(g[1] for g in grids)
    grid = np.arange(math.ceil(lo / dlt) * dlt, math.floor(hi / dlt) * dlt + 1e-9, dlt)
    sums = None
    for (lt, Tq, lnP, rq, kq, zq, pt, v2, lt_plane, Fc) in per_snap:
        reach = (grid[:, None] >= lt[0][None, :]) & (grid[:, None] <= lt[-1][None, :])     # (n_grid, n_col)
        w = reach / np.maximum(reach.sum(axis=1, keepdims=True), 1)
        vals = [np.sum(_interp_columns(lt, q, grid) * w, axis=1) for q in (Tq, lnP, rq, kq, zq, pt, v2, Tq * Tq)]
        o = np.argsort(lt_plane)
        vals.append(np.interp(grid, lt_plane[o], Fc[o]))
        sums = vals if sums is None else [a + b for a, b in zip(sums, vals)]
    n = float(len(per_snap))
    T_m, lnP_m, rho_m, kap_m, z_m, pt_m, v2_m, T2_m, Fc_m = (s / n for s in sums)
    return {"lt": grid, "T": T_m, "P": np.exp(lnP_m), "rho": rho_m, "kap": kap_m, "z": z_m, "P_turb": pt_m,
            "v_conv": np.sqrt(np.maximum(v2_m, 0.0)), "F_conv": Fc_m, "n_snap": len(per_snap),
            "T_sd": np.sqrt(np.maximum(T2_m - T_m * T_m, 0.0)),        # horizontal + temporal rms of T
            "kind": "<3D> average over surfaces of constant tau_Ross"}


def _fibonacci_dirs(n: int) -> np.ndarray:
    """n nearly evenly spread unit vectors (Fibonacci sphere), (n, 3)."""
    i = np.arange(n) + 0.5
    mu = 1.0 - 2.0 * i / n
    phi = math.pi * (1.0 + 5.0 ** 0.5) * i
    s = np.sqrt(1.0 - mu * mu)
    return np.stack([s * np.cos(phi), s * np.sin(phi), mu], axis=1)


GLOBAL_RAYS = 512           # radial rays of the star-in-a-box average


def average_global(snap_files, opa, corr, GM_of_r, dx: float, dlt: float = 0.05, n_dir: int = GLOBAL_RAYS) -> Dict[str, Any]:
    """<3D>_tau average of star-in-a-box snapshots (arrays [x, y, z], star at the centre), as for the box in a star:
    tau_Ross integrated inwards along GLOBAL_RAYS radial rays from the inscribed sphere's edge (trilinear samples
    every dx / 2), then T, ln P, rho, kappa, r, rho v_r^2 and v_r^2 averaged over the rays on surfaces of constant
    tau (each level over the rays that reach it), then over the snapshots. The convective flux is the shell average
    at the rays' mean radius of each level. (Until 2026-12-21 tau came from the shell average <kappa rho>, the mean
    over the columns' optical depths, which the dense, opaque columns dominate: tau = 1 too far out, and the
    structure on it a mean over different depths.)"""
    from scipy.ndimage import map_coordinates

    D = _fibonacci_dirs(int(n_dir))
    per_snap = []
    for f in snap_files:
        with np.load(f, allow_pickle=False) as d:
            c = np.asarray(d["x_R1"], dtype=np.float64)
            T, P, rho, vx, vy, vz, e = (np.asarray(d[k], dtype=np.float64) for k in ("T", "P", "rho", "vx", "vy", "vz", "e"))
        N = len(c)
        cc = (np.arange(N) + 0.5 - 0.5 * N) * dx                 # cm
        X, Y, Z = np.meshgrid(cc, cc, cc, indexing="ij")
        r = np.sqrt(X * X + Y * Y + Z * Z)
        vr = (vx * X + vy * Y + vz * Z) / np.maximum(r, 1e-30)
        kap = _kappa(opa, corr, T, P)
        # shells: the convective flux (as before)
        r_max = 0.5 * N * dx                                      # inscribed sphere
        dr = 0.5 * dx
        ish = np.floor(r / dr).astype(np.int64).ravel()
        nsh = int(r_max / dr)
        m = ish < nsh
        ish = ish[m]
        cnt_raw = np.bincount(ish, minlength=nsh).astype(np.float64)
        cnt = np.maximum(cnt_raw, 1.0)
        full = cnt_raw > 0

        def sh(q):
            return (np.bincount(ish, np.asarray(q).ravel()[m], minlength=nsh) / cnt)[full]

        rs = sh(r)
        h = e + P / rho
        mf = rho * vr
        Fc_sh = sh(mf * h) - sh(mf) * sh(h) + sh(0.5 * rho * (vx * vx + vy * vy + vz * vz) * vr)
        # rays: samples every dx / 2 out to one cell inside the inscribed sphere
        rr = np.arange(0.5 * dr, r_max - dx, dr)
        pos = D[:, None, :] * rr[None, :, None]                  # (n_dir, n_r, 3)
        idx = (pos / dx + 0.5 * N - 0.5).reshape(-1, 3).T
        def samp(a):
            return map_coordinates(a, idx, order=1, mode="nearest").reshape(len(D), len(rr))
        kr = samp(kap * rho)
        Ts, lPs, rhos = samp(T), samp(np.log(P)), samp(rho)
        pts, v2s, kaps = samp(rho * vr * vr), samp(vr * vr), samp(kap)
        g_top = GM_of_r(rr[-1]) / rr[-1] ** 2
        tau = np.empty_like(kr)
        tau[:, -1] = kaps[:, -1] * np.exp(lPs[:, -1]) / g_top
        tau[:, :-1] = tau[:, -1:] + np.cumsum((0.5 * (kr[:, 1:] + kr[:, :-1]) * dr)[:, ::-1], axis=1)[:, ::-1]
        lt = np.log10(np.maximum(tau, 1e-300))                    # decreasing outwards
        per_snap.append((lt, Ts, lPs, rhos, kaps, rr, pts, v2s, rs, Fc_sh))
    # common log tau grid: the range reached by at least half of the rays in every snapshot
    lo = max(float(np.percentile(p[0][:, -1], 50)) for p in per_snap)
    hi = min(float(np.percentile(p[0][:, 0], 50)) for p in per_snap)
    grid = np.arange(math.ceil(lo / dlt) * dlt, math.floor(hi / dlt) * dlt + 1e-9, dlt)
    sums = None
    for (lt, Ts, lPs, rhos, kaps, rr, pts, v2s, rs, Fc_sh) in per_snap:
        acc = [np.zeros(len(grid)) for _ in range(8)]
        nrc = np.zeros(len(grid))
        for j in range(lt.shape[0]):
            l = lt[j, ::-1]                                       # increasing inwards... reversed: increasing
            reach = (grid >= l[0]) & (grid <= l[-1])
            if not reach.any():
                continue
            vals = (Ts[j, ::-1], lPs[j, ::-1], rhos[j, ::-1], kaps[j, ::-1], rr[::-1], pts[j, ::-1], v2s[j, ::-1],
                    Ts[j, ::-1] ** 2)
            for a, q in zip(acc, vals):
                a += np.where(reach, np.interp(grid, l, q), 0.0)
            nrc += reach
        nrc = np.maximum(nrc, 1.0)
        T_m, lnP_m, rho_m, kap_m, r_m, pt_m, v2_m, T2_m = (a / nrc for a in acc)
        o = np.argsort(rs)
        Fc_m = np.interp(r_m, rs[o], Fc_sh[o])                     # shell flux at the level's mean radius
        vals = [T_m, lnP_m, rho_m, kap_m, r_m, pt_m, v2_m, T2_m, Fc_m]
        sums = vals if sums is None else [a + b for a, b in zip(sums, vals)]
    n = float(len(per_snap))
    T_m, lnP_m, rho_m, kap_m, r_m, pt_m, v2_m, T2_m, Fc_m = (s_ / n for s_ in sums)
    return {"lt": grid, "T": T_m, "P": np.exp(lnP_m), "rho": rho_m, "kap": kap_m, "r": r_m, "P_turb": pt_m,
            "v_conv": np.sqrt(np.maximum(v2_m, 0.0)), "F_conv": Fc_m, "n_snap": len(per_snap),
            "T_sd": np.sqrt(np.maximum(T2_m - T_m * T_m, 0.0)),        # rms of T over the rays and snapshots
            "kind": f"<3D>_tau average over {int(n_dir)} radial rays (tau_Ross integrated inwards from the box edge)"}


def _join(lt_out, lt3, q3, lt_ref, q_ref, log=True):
    """3D profile on lt_out inside its range; outside it the reference profile scaled to meet it at the edge."""
    f3 = np.log if log else (lambda a: a)
    fi = np.exp if log else (lambda a: a)
    a3 = np.interp(lt_out, lt3, f3(q3))
    ar = np.interp(lt_out, lt_ref, f3(q_ref))
    top = lt_out < lt3[0]
    bot = lt_out > lt3[-1]
    d_top = f3(q3[0]) - np.interp(lt3[0], lt_ref, f3(q_ref))
    d_bot = f3(q3[-1]) - np.interp(lt3[-1], lt_ref, f3(q_ref))
    a = np.where(top, ar + d_top, np.where(bot, ar + d_bot, a3))
    return fi(a)


def column_mass(tau, P_hold, g_r, kap) -> np.ndarray:
    """Column mass RHOX [g/cm^2] above every level (tau increasing inwards) from hydrostatic equilibrium,
    dRHOX = dP_hold / g(r), with RHOX = P_hold / g at the first level (the gas above it in hydrostatic equilibrium at
    constant g). P_hold: the pressure that holds the gas up (P_gas + P_turb, plus P_rad - PRADK where radiation
    pressure is included); g_r: the local gravity. Where P_hold does not increase inwards (an averaged structure need
    not be exactly hydrostatic, e.g. a drop of P_turb), the step is int dtau / kappa (kappa: Rosseland opacity per
    gram) instead, so RHOX is strictly increasing."""
    tau, P_hold, g_r, kap = (np.asarray(a, dtype=np.float64) for a in (tau, P_hold, g_r, kap))
    inv_k = 1.0 / np.maximum(kap, 1.0e-300)
    m0 = P_hold[0] / g_r[0]
    if not (np.isfinite(m0) and m0 > 0.0):
        m0 = tau[0] * inv_k[0]
    dm = np.diff(P_hold) * 2.0 / (g_r[1:] + g_r[:-1])
    dm_tau = 0.5 * (inv_k[1:] + inv_k[:-1]) * np.diff(tau)
    dm = np.where(np.isfinite(dm) & (dm > 0.0), dm, dm_tau)
    return m0 + np.concatenate([[0.0], np.cumsum(dm)])


def build_model(avg, ref, refp, cfg, abund, eos_solver, teff: float, logg: float, R1: float, mass_msun: float,
                r_of_lt, alpha_mlt: Optional[float] = None, fconv_cartesian: bool = False,
                plane_parallel: bool = False):
    """AtmosphereModel (sphera.solver) of the averaged structure, on the 1D reference model's depth grid
    (extended to the MARCS range log tau_Ross = -5 ... +2 if needed)."""
    from sphera.convection_hse import ALPHA_MLT
    from sphera.solver import AtmosphereModel

    lt_ref = refp["lt"]
    lt_out = np.unique(np.concatenate([lt_ref[(lt_ref >= -6.0) & (lt_ref <= 2.5)], np.arange(-5.0, 2.0001, 0.25)]))
    T = np.maximum(_join(lt_out, avg["lt"], avg["T"], lt_ref, refp["T"]), 100.0)
    P = _join(lt_out, avg["lt"], avg["P"], lt_ref, refp["P"])
    kap = _join(lt_out, avg["lt"], avg["kap"], lt_ref, refp["kap"])
    vconv = np.interp(lt_out, avg["lt"], avg["v_conv"])
    # P_turb as its ratio to P, continued at the end values beyond the 3D range (until 2026-12-21 it dropped to 0
    # above the 3D range while v_conv was continued, and P_gas + P_turb could step)
    pturb = P * np.interp(lt_out, avg["lt"], avg["P_turb"] / avg["P"])
    tau = 10.0 ** lt_out
    r = r_of_lt(lt_out)
    states = []
    for Tk, Pk in zip(T, P):
        st = eos_solver.solve(float(Tk), float(Pk), with_thermo=True)
        if not st.converged:
            eos_solver._warm_x = eos_solver._warm_T = eos_solver._warm_P = None
            st = eos_solver.solve(float(Tk), float(Pk), with_thermo=True, x_init=None)
        states.append(st)
    rho = np.array([s.rho for s in states])
    g = 10.0 ** logg
    F = SIGMA_SB * teff ** 4
    area = (R1 / r) ** 2
    # flux dilution: F (R1 / r)^2 in spherical geometry; none with plane-parallel radiative transfer, whose flux is
    # constant with height (run.py takes the Teff from the top flux undiluted there; until 2026-12-21 the export
    # diluted F, F_conv and g_rad also for plane-parallel boxes, by up to (R1 / r_top)^2 in extended giants).
    # Gravity g(r) = g (R1 / r)^2 in either case (the box's own gravity).
    f_area = np.ones_like(area) if plane_parallel else area
    F_r = F * f_area
    F_conv = np.clip(np.interp(lt_out, avg["lt"], avg["F_conv"], left=0.0), 0.0, None)
    if fconv_cartesian:          # box in a star: the Cartesian box's F_conv is per unit area at R1 (it does not
        F_conv = F_conv * f_area  # dilute with r): the flux at r is F_conv (R1 / r)^2, as F (R1 / r)^2
    F_conv = np.minimum(F_conv, F_r)
    F_rad = F_r - F_conv
    g_rad = kap * F_rad / C_LIGHT                               # radiative flux only (was the total F)
    # grey Eddington radiation pressure, dP_rad = F_rad(r) / c dtau as g_rad: P_rad = PRADK + int F_rad / c dtau,
    # PRADK = (2/3) F_rad(r_top) / c. Until 2026-12-22 with the total flux, ~10x too large at tau = 100 in the
    # convective Sun (210 instead of ~22 dyn/cm^2); until 2026-12-21 also with the undiluted flux at R1
    pradk = 2.0 / 3.0 * F_rad[0] / C_LIGHT
    P_rad = pradk + F_rad[0] * tau[0] / C_LIGHT + np.concatenate(
        [[0.0], np.cumsum(0.5 * (F_rad[1:] + F_rad[:-1]) * np.diff(tau))]) / C_LIGHT
    # column mass from hydrostatic equilibrium with the local gravity g(r) = g (R1 / r)^2 (column_mass): the weight
    # of the gas is held by P_gas + P_turb + (P_rad - PRADK) - the radiation pressure at the surface, PRADK, pushes
    # on nothing above it (ATLAS9 has it as a separate PRADK card; the 1D code's RHOX is int dtau / kappa). Until
    # 2026-12-21 P_rad itself was used, which added PRADK / g(top) to every RHOX (+1% at log tau = -6 in a 32^3
    # Sun, more in hotter stars and supergiants), and flat steps where P_tot fell made RHOX non-increasing, which
    # the MARCS / ATLAS9 validators reject; before that (P + P_turb) / g with the surface g
    g_r = g * area
    rhox = column_mass(tau, P + pturb + (P_rad - pradk), g_r, kap)
    model = AtmosphereModel(
        teff=float(teff), logg=float(logg), mass_msun=float(mass_msun), abund=abund, vmicro_kms=float(cfg.vmicro),
        molecules=list(cfg.molecules), log_tau_ross=lt_out, tau_ross=tau, r=r, R1=float(R1), rhox=rhox, T=T,
        P_gas=P, P_e=np.array([s.P_e for s in states]), n_e=np.array([s.n_e for s in states]), rho=rho,
        chi_ross=kap, g_rad=g_rad, F_rad_mid=F_rad, F_conv_mid=F_conv, F_conv_layer=F_conv,
        v_conv_layer=vconv, v_sound=np.array([s.v_sound for s in states]), pradk=float(pradk),
        P_rad=P_rad, n_iterations=0, max_flux_err_pct=0.0, max_div_err_pct=0.0, wl_nm=np.zeros(0),
        H_surf_lam=np.zeros(0), eos_states=states, converged=True,
        alpha_mlt=float(alpha_mlt) if alpha_mlt is not None else ALPHA_MLT, plane_parallel=bool(plane_parallel))
    return model, pturb


def _relabel(marcs_path, atlas_path, label, model, pturb):
    """Mark the files as a 3D average, fill the MARCS Pturb column with <rho v_z^2> and replace its RHOX column
    (the writer's (Pg + Prad) / g_surf) by the model's hydrostatic column mass (build_model), as in the ATLAS9 file."""
    from scipy.interpolate import PchipInterpolator
    from sphera.solar_abundances import DEFAULT_SOLAR_MIXTURE
    stamp = datetime.now().strftime("%Y%m%d")
    ab = model.abund
    non_default = getattr(ab, "solar_mixture", DEFAULT_SOLAR_MIXTURE) != DEFAULT_SOLAR_MIXTURE   # as the 1D writers
    with open(marcs_path, encoding="ascii") as fh:
        lines = fh.read().split("\n")
    lines[1] = (f"{model.teff:6.0f}.      Teff [K]   SPHERA-3D {label}; yyyymmdd={stamp}"
                + (f"; solar abundances {ab.solar_label}" if non_default else ""))
    try:
        k0 = next(i for i, s in enumerate(lines) if s.startswith(" k lgTauR  lgTau5"))
        pt_of = PchipInterpolator(model.log_tau_ross, pturb)
        for i in range(k0 + 1, k0 + 57):
            s = lines[i]
            lt = float(s[3:9])
            lines[i] = s[:-12] + f"{max(float(pt_of(lt)), 0.0):12.4E}"
        k2 = next(i for i, s in enumerate(lines) if s.startswith(" k lgTauR    KappaRoss"))
        lrx_of = PchipInterpolator(model.log_tau_ross, np.log(model.rhox))      # monotonic
        for i in range(k2 + 1, k2 + 57):
            s = lines[i]
            lt = float(s[3:9])
            lines[i] = s[:-14] + f"{float(np.exp(lrx_of(lt))):14.6E}"
    except (StopIteration, ValueError, IndexError):
        pass
    with open(marcs_path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines))
    with open(atlas_path, encoding="ascii") as fh:
        lines = fh.read().split("\n")
    lines[1] = (f"TITLE  SPHERA-3D [M/H]={ab.m_h:+.2f} [A/M]={ab.alpha_m:+.2f} [C/M]={ab.c_m:+.2f} "
                f"[O/M]={ab.o_m:+.2f} {label}" + (f" SOL={ab.solar_label}" if non_default else ""))
    with open(atlas_path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines))


def write_average_files(out_dir: str, run_name: str, model, pturb, label: str) -> Dict[str, str]:
    from sphera.atlas9_io import parse_and_validate_atlas9, write_atlas9_model
    from sphera.marcs_io import parse_and_validate_marcs, write_marcs_model

    mod = os.path.join(out_dir, f"{run_name}_3d_average.mod")
    atm = os.path.join(out_dir, f"{run_name}_3d_average.atm")
    write_marcs_model(model, mod)
    write_atlas9_model(model, atm)
    _relabel(mod, atm, label, model, pturb)
    parse_and_validate_marcs(mod)
    parse_and_validate_atlas9(atm, expected_layers=len(model.T))
    return {"marcs": mod, "atlas9": atm}


def export_box(cfg, out_dir, snap_dir, ref, opa, abund, eos_solver, g_of_z, teff_3d: float,
               alpha_mlt: Optional[float] = None) -> Dict[str, Any]:
    """Average a finished box-in-a-star run and write <run>_3d_average.mod / .atm."""
    refp = _reference_profiles(ref)
    corr = _kappa_correction(opa, refp)
    files = _snapshots(snap_dir, (1.0 - cfg.teff_average_fraction) * cfg.t_end)
    avg = average_box(files, opa, corr, g_of_z)
    z0 = float(np.interp(0.0, avg["lt"], avg["z"]))               # height of <tau_Ross> = 1 in the 3D average
    R1 = float(ref.R1)

    def r_of_lt(lt):
        zr = np.interp(lt, refp["lt"], refp["z"])
        z3 = np.interp(lt, avg["lt"], avg["z"]) - z0
        top, bot = lt < avg["lt"][0], lt > avg["lt"][-1]
        z = np.where(top, zr - np.interp(avg["lt"][0], refp["lt"], refp["z"]) + avg["z"][0] - z0,
                     np.where(bot, zr - np.interp(avg["lt"][-1], refp["lt"], refp["z"]) + avg["z"][-1] - z0, z3))
        return R1 + z

    t0 = float(np.load(files[0])["t"]); t1 = float(np.load(files[-1])["t"])
    label = (f"<3D>_tau average, box in a star, {avg['n_snap']} snapshot(s) t={t0:.0f}-{t1:.0f} s, "
             f"3D log tau_R {avg['lt'][0]:+.2f}..{avg['lt'][-1]:+.2f}")
    # for the comparison plot (compare1d.py): radius and gravity of every averaged level, radius of <tau_Ross> = 1
    avg.update(r_abs=R1 + avg["z"], R_tau1=R1 + z0, g=np.asarray(g_of_z(avg["z"]), dtype=np.float64),
               t_window=(t0, t1))
    try:                                   # the plot is still drawn when the files cannot be written
        model, pturb = build_model(avg, ref, refp, cfg, abund, eos_solver, teff_3d, float(cfg.logg), R1,
                                   float(cfg.mass_msun), r_of_lt, alpha_mlt, fconv_cartesian=True,
                                   # plane-parallel RT (log g >= 4): the MARCS plane-parallel convention, as the 1D
                                   # code's own models (was always spherical until 2026-12-21)
                                   plane_parallel=getattr(cfg, "rt_geometry", "spherical") != "spherical")
        paths = write_average_files(out_dir, cfg.run_name, model, pturb, label)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "_avg": avg}
    return {**paths, "n_snapshots": avg["n_snap"], "log_tau_3d": [float(avg["lt"][0]), float(avg["lt"][-1])],
            "teff_K": teff_3d, "logg": float(cfg.logg), "R1_cm": R1, "_avg": avg}


def export_global(cfg, out_dir, snap_dir, ref, opa, abund, eos_solver, GM: float, GM_point: float, dx: float,
                  L_erg_s: float, alpha_mlt: Optional[float] = None) -> Dict[str, Any]:
    """Average a finished star-in-a-box run and write <run>_3d_average.mod / .atm. R = radius of
    <tau_Ross> = 1 of the average, Teff = (L / 4 pi sigma R^2)^1/4, log g = log(G M / R^2)."""
    refp = _reference_profiles(ref)
    corr = _kappa_correction(opa, refp)
    files = _snapshots(snap_dir, (1.0 - cfg.teff_average_fraction) * cfg.t_end)
    avg = average_global(files, opa, corr, lambda r: GM, dx)
    if not (avg["lt"][0] <= 0.0 <= avg["lt"][-1]):
        raise ValueError(f"the shell average does not reach tau_Ross = 1 inside the box (log tau "
                         f"{avg['lt'][0]:+.2f}..{avg['lt'][-1]:+.2f})")
    R = float(np.interp(0.0, avg["lt"], avg["r"]))
    teff = (L_erg_s / (4.0 * math.pi * SIGMA_SB * R * R)) ** 0.25
    logg = math.log10(GM / (R * R))

    def r_of_lt(lt):
        r3 = np.interp(lt, avg["lt"], avg["r"])
        zr = np.interp(lt, refp["lt"], refp["z"])
        top, bot = lt < avg["lt"][0], lt > avg["lt"][-1]
        return np.where(top, avg["r"][0] + zr - np.interp(avg["lt"][0], refp["lt"], refp["z"]),
                        np.where(bot, avg["r"][-1] + zr - np.interp(avg["lt"][-1], refp["lt"], refp["z"]), r3))

    t0 = float(np.load(files[0])["t"]); t1 = float(np.load(files[-1])["t"])
    label = (f"shell average, star in a box, {avg['n_snap']} snapshot(s) t={t0 / 86400:.0f}-{t1 / 86400:.0f} d, "
             f"3D log tau_R {avg['lt'][0]:+.2f}..{avg['lt'][-1]:+.2f}")
    avg.update(r_abs=avg["r"], R_tau1=R, g=GM / avg["r"] ** 2, t_window=(t0, t1))   # for compare1d.py
    try:                                   # the plot is still drawn when the files cannot be written
        model, pturb = build_model(avg, ref, refp, cfg, abund, eos_solver, teff, logg, R, float(cfg.mass_msun),
                                   r_of_lt, alpha_mlt)
        paths = write_average_files(out_dir, cfg.run_name, model, pturb, label)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "_avg": avg}
    return {**paths, "n_snapshots": avg["n_snap"], "log_tau_3d": [float(avg["lt"][0]), float(avg["lt"][-1])],
            "teff_K": teff, "logg": logg, "R_cm": R, "_avg": avg}
