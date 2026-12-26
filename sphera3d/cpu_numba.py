"""Multi-core CPU kernels (Numba) for the 3D code: the CPU counterpart of the fused CUDA kernels.

Without a GPU the 3D code used to run as NumPy array code, which uses one CPU core whatever ``cpu_cores`` says
(NumPy runs element-wise array operations on one thread). The kernels here follow the CUDA kernels of
gpu_hydro.py, gpu_hydro_weno.py, gpu_rt.py and gpu_ops.py line by line - the same expressions in the same order -
but as Numba ``prange`` loops, so they use the ``cpu_cores`` threads (NUMBA_NUM_THREADS) and need no large
temporary arrays. Results agree with the NumPy and GPU paths to rounding.

  hydrodynamics (closed bottom)  primitives, hydrostatic ghost cells, EOS; MUSCL-Hancock predictor + HLLC update;
                                 WENO5-Z + HLLC-LM fluxes in x, y, z and the SSP-RK3 update
  radiative transfer             box in a star, plane-parallel and spherical rays: the sweeps along every ray
                                 family, the heating rate (J - S / div F blend), the emergent flux
  table lookups                  EOS (T, P, Gamma_1), bin opacities, bin Planck functions, the implicit
                                 radiative-relaxation rate

Parallel loops run over rows (k, ix) or (bin, ix) of the grid with the innermost loop along y (contiguous in
memory); per-row scratch arrays are allocated once per row. Of a star in a box only the WENO5 step (hydro_global_weno.py)
has kernels here; its MUSCL-Hancock step and its radiative transfer (rt_global.py) use the NumPy array code.

``available()`` says whether Numba can be used; set the environment variable SPHERA3D_NUMBA=0 to switch the
kernels off (NumPy array code, e.g. to compare)."""

import math
import os

import numpy as np

try:
    from numba import njit, prange

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - Numba is a dependency of the 1D code
    _HAVE_NUMBA = False

NG = 2
FACE_FLOOR = 0.1   # as hydro.FACE_FLOOR: face density / pressure >= this x the cell's value
MA_LIMIT = 0.1
STEEP = 3.0        # as hydro_global_weno.STEEP
PI = math.pi
# below this many cells a NumPy lookup is used (Numba's thread start-up costs more than it saves)
MIN_CELLS = 4096


def available() -> bool:
    return _HAVE_NUMBA and os.environ.get("SPHERA3D_NUMBA", "1").strip().lower() not in ("0", "false", "no", "off")


def n_threads() -> int:
    """Threads the Numba kernels use (NUMBA_NUM_THREADS, set from cpu_cores in example_3d.py)."""
    try:
        import numba

        return int(numba.get_num_threads())
    except Exception:
        return 1


def cpu_threads_line(hydro_ok: bool, rt_ok: bool) -> str:
    """Report line on the CPU code path of a run without GPU."""
    if hydro_ok and rt_ok:
        return (f"[3D] CPU: multi-core Numba kernels (hydrodynamics, radiative transfer, table lookups) on "
                f"{n_threads()} thread(s) (cpu_cores)")
    if not available():
        why = ("Numba switched off (SPHERA3D_NUMBA=0)" if _HAVE_NUMBA else "Numba not installed")
        return f"[3D] CPU: NumPy array code on one core ({why})"
    parts = [n for n, ok in (("hydrodynamics", hydro_ok), ("radiative transfer", rt_ok)) if not ok]
    return (f"[3D] CPU: Numba kernels on {n_threads()} thread(s); NumPy array code (one core) for the "
            f"{' and the '.join(parts)} (open bottom boundary)")


def _flat(a):
    """Contiguous 1-D view (a copy only if a is not contiguous)."""
    return np.ascontiguousarray(a, dtype=np.float64).reshape(-1)


if _HAVE_NUMBA:
    jit = njit(cache=True, fastmath=False, error_model="numpy")
    pjit = njit(parallel=True, cache=True, fastmath=False, error_model="numpy")
    ijit = njit(cache=True, fastmath=False, error_model="numpy", inline="always")

    # ================================================================== table lookups
    @ijit
    def _eos_w(rho, e, x0, dxi, y0, dyi, e_off, nxe, nye):
        x = (math.log10(max(rho, 1.0e-300)) - x0) * dxi
        y = (math.log10(max(e + e_off, 1.0)) - y0) * dyi
        x = min(max(x, 0.0), nxe - 1.000001)
        y = min(max(y, 0.0), nye - 1.000001)
        ii = int(x)
        jj = int(y)
        fx = x - ii
        fy = y - jj
        a = ii * nye + jj
        return a, a + nye, (1.0 - fx) * (1.0 - fy), (1.0 - fx) * fy, fx * (1.0 - fy), fx * fy

    @ijit
    def _eos_pg(rho, e, tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye):
        a, b, w00, w01, w10, w11 = _eos_w(rho, e, x0, dxi, y0, dyi, e_off, nxe, nye)
        P = 10.0 ** (w00 * tlP[a] + w01 * tlP[a + 1] + w10 * tlP[b] + w11 * tlP[b + 1])
        G = w00 * tG[a] + w01 * tG[a + 1] + w10 * tG[b] + w11 * tG[b + 1]
        return P, G

    @ijit
    def _eos_p(rho, e, tlP, x0, dxi, y0, dyi, e_off, nxe, nye):
        a, b, w00, w01, w10, w11 = _eos_w(rho, e, x0, dxi, y0, dyi, e_off, nxe, nye)
        return 10.0 ** (w00 * tlP[a] + w01 * tlP[a + 1] + w10 * tlP[b] + w11 * tlP[b + 1])

    @pjit
    def k_eos_lookup(rho, e, tT, tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye, T, P, G):
        for i in prange(rho.size):
            a, b, w00, w01, w10, w11 = _eos_w(rho[i], e[i], x0, dxi, y0, dyi, e_off, nxe, nye)
            T[i] = w00 * tT[a] + w01 * tT[a + 1] + w10 * tT[b] + w11 * tT[b + 1]
            P[i] = 10.0 ** (w00 * tlP[a] + w01 * tlP[a + 1] + w10 * tlP[b] + w11 * tlP[b + 1])
            G[i] = w00 * tG[a] + w01 * tG[a + 1] + w10 * tG[b] + w11 * tG[b + 1]

    @pjit
    def k_kappa(T, P, tab, x0, dxi, y0, dyi, out):
        """out[b, q] = exp(bilinear ln kappa_b at (log T_q, log P_q)); tab (n_bin, nT, nP)."""
        nb, nT, nP = tab.shape
        npts = T.size
        nrow = (npts + 255) // 256
        for r in prange(nrow):
            q0 = r * 256
            q1 = min(q0 + 256, npts)
            for q in range(q0, q1):
                x = (math.log10(T[q]) - x0) * dxi
                y = (math.log10(max(P[q], 1.0e-30)) - y0) * dyi
                x = min(max(x, 0.0), nT - 1.000001)
                y = min(max(y, 0.0), nP - 1.000001)
                ii = int(x)
                jj = int(y)
                fx = x - ii
                fy = y - jj
                for b in range(nb):
                    out[b, q] = math.exp((1.0 - fx) * ((1.0 - fy) * tab[b, ii, jj] + fy * tab[b, ii, jj + 1])
                                         + fx * ((1.0 - fy) * tab[b, ii + 1, jj] + fy * tab[b, ii + 1, jj + 1]))

    @pjit
    def k_planck(T, tab, x0, dxi, out):
        nb, nTB = tab.shape
        npts = T.size
        nrow = (npts + 255) // 256
        for r in prange(nrow):
            q0 = r * 256
            q1 = min(q0 + 256, npts)
            for q in range(q0, q1):
                x = (math.log10(T[q]) - x0) * dxi
                x = min(max(x, 0.0), nTB - 1.000001)
                ii = int(x)
                f = x - ii
                for b in range(nb):
                    out[b, q] = math.exp((1.0 - f) * tab[b, ii] + f * tab[b, ii + 1])

    @ijit
    def _radlam_col(col, T, chi, S, dz, tab, x0, dxi, plane, cxy, tau, out):
        """sum_b k_b dB_b/dT of every cell of column col (gpu_ops 'radlam'), from the top down: k_b = chi_b esc_b
        (esc = (1 - exp(-dtau)) / dtau, dtau = chi_b dz), below the surface (optical depth above tau_a, weight
        1 - exp(-tau_a / 0.3)) at most the diffusion rate (2 / (3 chi_b)) (1/dx^2 + 1/dy^2 + 1/dz^2) = cxy + ...;
        tau: (n_bin,) scratch. chi, S: (n_bin, cells)."""
        nb, nTB = tab.shape
        nz = dz.size
        for b in range(nb):
            tau[b] = 0.0
        for k in range(nz - 1, -1, -1):
            i = k * plane + col
            Ti = T[i]
            x = (math.log10(Ti) - x0) * dxi
            x = min(max(x, 0.0), nTB - 1.000001)
            ii = int(x)
            sl = dxi / (2.302585092994046 * Ti)       # d(table index) / dT: dB/dT of the table's interpolant
            dzk = dz[k]
            cdiff = (2.0 / 3.0) * (cxy + 1.0 / (dzk * dzk))
            acc = 0.0
            for b in range(nb):
                dBdT = S[b, i] * (tab[b, ii + 1] - tab[b, ii]) * sl
                ch = chi[b, i]
                dtau = ch * dzk
                esc = (-math.expm1(-dtau) / max(dtau, 1.0e-300)) if dtau > 1.0e-6 else 1.0
                kth = ch * esc
                kdf = cdiff / max(ch, 1.0e-300)
                w = math.exp(-tau[b] / 0.3)
                acc += dBdT * (w * kth + (1.0 - w) * min(kth, kdf))
                tau[b] += dtau
            out[i] = acc

    @pjit
    def k_radlam(T, chi, S, dz, tab, x0, dxi, plane, cxy, out):
        """sum_b k_b dB_b/dT per cell (gpu_ops 'radlam'; _radlam_col), one column per iteration."""
        nb = tab.shape[0]
        for col in prange(plane):
            tau = np.empty(nb)
            _radlam_col(col, T, chi, S, dz, tab, x0, dxi, plane, cxy, tau, out)

    # ================================================================== hydrodynamics: common
    @ijit
    def _hse_rho(A, B, e, r, tlP, x0, dxi, y0, dyi, e_off, nxe, nye):
        for _ in range(6):
            P0 = _eos_p(r, e, tlP, x0, dxi, y0, dyi, e_off, nxe, nye)
            P1 = _eos_p(r * 1.001, e, tlP, x0, dxi, y0, dyi, e_off, nxe, nye)
            dPdr = (P1 - P0) / (0.001 * r)
            f = P0 - A - B * r
            den = dPdr - B
            dr = -f / (den if abs(den) > 1e-300 else 1e-300)
            r = r * min(max(1.0 + dr / r, 0.5), 2.0)
        return r

    @ijit
    def _adiabat_rho(Pw, r0, adl, ade, tlP, x0, dxi, y0, dyi, e_off, nxe, nye):
        """(rho, e) on the inflow adiabat with P(rho, e_ad(rho)) = Pw (Hydro3D._adiabat_rho, same operations)."""
        a_lo = adl[0]
        a_hi = adl[adl.size - 1]
        lr = min(max(math.log10(r0), a_lo), a_hi)      # within the adiabat's range (Hydro3D._adiabat_rho)
        lPw = math.log(Pw)
        h = 1.0e-3
        for _ in range(6):
            e0 = _interp1(lr, adl, ade)
            e1 = _interp1(lr + h, adl, ade)
            P0 = _eos_p(10.0 ** lr, e0, tlP, x0, dxi, y0, dyi, e_off, nxe, nye)
            P1 = _eos_p(10.0 ** (lr + h), e1, tlP, x0, dxi, y0, dyi, e_off, nxe, nye)
            d = (math.log(P1) - math.log(P0)) / h
            if not d > 0.1:
                d = 2.3
            lr = min(max(lr + min(max(-(math.log(P0) - lPw) / d, -0.3), 0.3), a_lo), a_hi)
        return 10.0 ** lr, _interp1(lr, adl, ade)

    @ijit
    def _isentropic_rho(Pw, r0, e0, p0, g1, tlP, x0, dxi, y0, dyi, e_off, nxe, nye):
        """(rho, e) at the pressure Pw of gas (r0, e0, p0) compressed at constant entropy (Hydro3D._isentropic_rho,
        same operations)."""
        q = 1.0 / min(max(g1, 1.05), 2.0)
        a = p0 / r0
        r = r0 * (Pw / p0) ** q
        for _ in range(8):
            e = e0 + 0.5 * (a + Pw / r) * math.log(r / r0)
            r = r * (Pw / _eos_p(r, e, tlP, x0, dxi, y0, dyi, e_off, nxe, nye)) ** q
        return r, e0 + 0.5 * (a + Pw / r) * math.log(r / r0)

    @ijit
    def _isentropic_hse(A, B, r0, e0, p0, g1, tlP, x0, dxi, y0, dyi, e_off, nxe, nye):
        """(rho, e, P) with P = A + B rho of gas (r0, e0, p0) compressed at constant entropy (Hydro3D._isentropic_hse,
        same operations)."""
        gm = min(max(g1, 1.05), 2.0)
        a = p0 / r0
        r = r0 * (A / p0) ** (1.0 / gm)
        for _ in range(8):
            Pw = A + B * r
            e = e0 + 0.5 * (a + Pw / r) * math.log(r / r0)
            r = r * (Pw / _eos_p(r, e, tlP, x0, dxi, y0, dyi, e_off, nxe, nye)) ** (1.0 / max(gm - B * r / Pw, 0.5))
        Pw = A + B * r
        return r, e0 + 0.5 * (a + Pw / r) * math.log(r / r0), Pw

    @pjit
    def k_open_flux(W, MF, damp, nx, ny):
        """Open bottom, pass 1 (gpu_hydro 'hyd_open_flux'): the columns' continued mass flux MF (x damp for
        inflows)."""
        pl = nx * ny
        for c in prange(pl):
            ib = NG * pl + c
            vb = W[3, ib]
            MF[c] = W[0, ib] * vb * (damp if vb > 0.0 else 1.0)

    @pjit
    def k_open_bottom(W, MF, mp, mn, Pbot, ein, adl, ade, nad, nx, ny, tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye):
        """Open bottom, pass 2 (gpu_hydro 'hyd_open_bottom' = hydro.open_bottom_ghosts): ghost mass flux mg = MF x
        the scale of its direction (both scaled to the smaller of the totals mp, mn: zero net flux, nothing
        amplified), ghost density and e (total pressure P + mg^2 / rho_g = P_bot, 2 passes; inflows on the
        adiabat, outflows on the bottom cell's own adiabat), v_x, v_y, v_z = mg / rho_g."""
        pl = nx * ny
        ok = (mp > 0.0) and (mn > 0.0)
        mt = min(mp, mn)
        fa = mt / mp if ok else 0.0
        fb = mt / mn if ok else 0.0
        for c in prange(pl):
            ib = NG * pl + c
            rb = W[0, ib]
            vb = W[3, ib]
            eb = W[5, ib]
            inflow = vb > 0.0
            mg = MF[c] * (fa if MF[c] > 0.0 else fb)
            pb, g1b = _eos_pg(rb, eb, tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye)
            ro = rb
            eo = eb
            po = pb
            for m in range(1, NG + 1):
                i = (NG - m) * pl + c
                Pb = Pbot[NG - m]
                eg = eb
                rg = rb
                for _ in range(2):
                    Pw = max(Pb - mg * mg / rg, 0.5 * Pb)
                    if not inflow:
                        rg, eg = _isentropic_rho(Pw, ro, eo, po, g1b, tlP, x0, dxi, y0, dyi, e_off, nxe, nye)
                    elif nad > 0:
                        rg, eg = _adiabat_rho(Pw, rg, adl, ade, tlP, x0, dxi, y0, dyi, e_off, nxe, nye)
                    else:
                        eg = ein[NG - m]
                        rg = _hse_rho(Pw, 0.0, eg, rg, tlP, x0, dxi, y0, dyi, e_off, nxe, nye)
                ro = rg
                eo = eg
                po = Pw
                W[0, i] = rg
                W[5, i] = eg
                W[1, i] = 0.0 if inflow else W[1, ib]
                W[2, i] = 0.0 if inflow else W[2, ib]
                W[3, i] = mg / rg

    @pjit
    def k_prim(rho, mx, my, mz, E, W, e_floor):
        """Conserved -> primitive (every cell incl. ghosts). W: (6, cells) = rho, vx, vy, vz, P (not set), e."""
        n = rho.size
        nrow = (n + 511) // 512
        for r_ in prange(nrow):
            i0 = r_ * 512
            i1 = min(i0 + 512, n)
            for i in range(i0, i1):
                r = max(rho[i], 1.0e-30)
                vx = mx[i] / r
                vy = my[i] / r
                vz = mz[i] / r
                W[0, i] = r
                W[1, i] = vx
                W[2, i] = vy
                W[3, i] = vz
                W[5, i] = max(E[i] / r - 0.5 * (vx * vx + vy * vy + vz * vz), e_floor)

    @pjit
    def k_ghost(W, g, dz, nz, nx, ny, tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye):
        """Top (HSE at the top cell's e, velocities copied, v_z mirrored for inflows) and closed-bottom (HSE,
        mirrored v_z) ghost cells, one column per iteration (gpu_hydro 'hyd_ghost')."""
        pl = nx * ny
        kt = NG + nz - 1
        for c in prange(pl):
            it = kt * pl + c
            inflow = W[3, it] < 0.0
            for m in range(1, NG + 1):
                k = kt + m
                i = k * pl + c
                im = (k - 1) * pl + c
                imr = (kt - m + 1) * pl + c
                Pm = _eos_p(W[0, im], W[5, im], tlP, x0, dxi, y0, dyi, e_off, nxe, nye)
                hm = 0.5 * W[0, im] * g[k - 1] * dz[k - 1]
                if hm > 0.95 * Pm:       # cells of ~2 local H_p or more: isothermal exponential (hydro.THICK_CELL)
                    A = Pm * math.exp(-(hm / Pm) * (1.0 + dz[k] / dz[k - 1]))
                    B = 0.0
                else:
                    A = Pm - hm
                    B = -0.5 * g[k] * dz[k]
                W[0, i] = _hse_rho(A, B, W[5, it], W[0, im] * 0.8, tlP, x0, dxi, y0, dyi, e_off, nxe, nye)
                W[5, i] = W[5, it]
                W[1, i] = W[1, it]
                W[2, i] = W[2, it]
                W[3, i] = -W[3, imr] if inflow else W[3, it]
            kb = NG
            Pp, g1b = _eos_pg(W[0, kb * pl + c], W[5, kb * pl + c], tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye)
            for m in range(1, NG + 1):
                k = kb - m
                km = kb + m - 1
                i = k * pl + c
                ip = (k + 1) * pl + c
                imr = km * pl + c
                A = Pp + 0.5 * W[0, ip] * g[k + 1] * dz[k + 1]
                W[0, i], W[5, i], Pp = _isentropic_hse(A, 0.5 * g[k] * dz[k], W[0, ip], W[5, ip], Pp, g1b, tlP, x0, dxi,
                                                       y0, dyi, e_off, nxe, nye)
                W[1, i] = W[1, imr]
                W[2, i] = W[2, imr]
                W[3, i] = -W[3, imr]

    @pjit
    def k_eos_pc2(W, C2, tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye):
        """P (into W[4]) and c_s^2 of every cell."""
        n = C2.size
        nrow = (n + 511) // 512
        for r_ in prange(nrow):
            i0 = r_ * 512
            i1 = min(i0 + 512, n)
            for i in range(i0, i1):
                p, g1 = _eos_pg(W[0, i], W[5, i], tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye)
                W[4, i] = p
                C2[i] = g1 * p / W[0, i]

    @ijit
    def _vanleer(a, b):
        return (2.0 * a * b / (a + b + 1.0e-300)) if a * b > 0.0 else 0.0

    @ijit
    def _hllc(rL, uL, aL, bL, pL, EL, cL, rR, uR, aR, bR, pR, ER, cR):
        SL = min(uL - cL, uR - cR)
        SR = max(uL + cL, uR + cR)
        dL = rL * (SL - uL)
        dR = rR * (SR - uR)
        den = dL - dR
        Ss = (pR - pL + uL * dL - uR * dR) / (den if abs(den) > 1e-300 else 1e-300)
        if SL >= 0.0:
            return rL * uL, rL * uL * uL + pL, rL * uL * aL, rL * uL * bL, (EL + pL) * uL
        if Ss >= 0.0:
            f = dL / (SL - Ss)
            return (rL * uL + SL * (f - rL),
                    rL * uL * uL + pL + SL * (f * Ss - rL * uL),
                    rL * uL * aL + SL * (f * aL - rL * aL),
                    rL * uL * bL + SL * (f * bL - rL * bL),
                    (EL + pL) * uL + SL * (f * (EL / rL + (Ss - uL) * (Ss + pL / dL)) - EL))
        if SR > 0.0:
            f = dR / (SR - Ss)
            return (rR * uR + SR * (f - rR),
                    rR * uR * uR + pR + SR * (f * Ss - rR * uR),
                    rR * uR * aR + SR * (f * aR - rR * aR),
                    rR * uR * bR + SR * (f * bR - rR * bR),
                    (ER + pR) * uR + SR * (f * (ER / rR + (Ss - uR) * (Ss + pR / dR)) - ER))
        return rR * uR, rR * uR * uR + pR, rR * uR * aR, rR * uR * bR, (ER + pR) * uR

    @ijit
    def _hllc_lm(rL, uL, aL, bL, pL, EL, cL, rR, uR, aR, bR, pR, ER, cR):
        SL = min(uL - cL, uR - cR)
        SR = max(uL + cL, uR + cR)
        dL = rL * (SL - uL)
        dR = rR * (SR - uR)
        den = (dL - dR) if abs(dL - dR) > 1e-300 else 1e-300
        Ss = (pR - pL + uL * dL - uR * dR) / den
        FL0, FL1, FL2, FL3, FL4 = rL * uL, rL * uL * uL + pL, rL * uL * aL, rL * uL * bL, (EL + pL) * uL
        FR0, FR1, FR2, FR3, FR4 = rR * uR, rR * uR * uR + pR, rR * uR * aR, rR * uR * bR, (ER + pR) * uR
        if SL >= 0.0:
            return FL0, FL1, FL2, FL3, FL4
        if SR <= 0.0:
            return FR0, FR1, FR2, FR3, FR4
        # low-Mach HLLC (hydro_weno.py): HLLC star flux of the upwind side of the contact, F = S* U*_K + p*_LM D*;
        # only the star pressure is brought towards the mean with phi, the mass flux is plain HLLC
        if Ss >= 0.0:
            rK, uK, aK, bK, pK, EK, SK, dK = rL, uL, aL, bL, pL, EL, SL, dL
        else:
            rK, uK, aK, bK, pK, EK, SK, dK = rR, uR, aR, bR, pR, ER, SR, dR
        f = dK / (SK - Ss)
        ps = 0.5 * (pL + pR + dL * (Ss - uL) + dR * (Ss - uR))
        pa = (dL * pR - dR * pL) / den      # impedance-weighted mean: phi scales only the velocity jump
        Ma = max(abs(uL) / cL, abs(uR) / cR)
        phi = math.sin(min(1.0, Ma / MA_LIMIT) * (0.5 * 3.141592653589793))
        plm = pa + phi * (ps - pa)
        m = Ss * f
        return m, m * Ss + plm, m * aK, m * bK, m * (EK / rK + (Ss - uK) * (Ss + pK / dK)) + plm * Ss

    @ijit
    def _face(WL, WR, cL, cR, d, lm):
        """Flux (conserved order rho, mx, my, mz, E) from primitive face states WL, WR (6,) along d (0 x, 1 y, 2 z)."""
        iu = 1 + d
        ia = 2 if d == 0 else 1
        ib = 2 if d == 2 else 3
        rL, pL, eL, uL, aL, bL = WL[0], WL[4], WL[5], WL[iu], WL[ia], WL[ib]
        rR, pR, eR, uR, aR, bR = WR[0], WR[4], WR[5], WR[iu], WR[ia], WR[ib]
        EL = rL * (eL + 0.5 * (uL * uL + aL * aL + bL * bL))
        ER = rR * (eR + 0.5 * (uR * uR + aR * aR + bR * bR))
        if lm:
            o0, o1, o2, o3, o4 = _hllc_lm(rL, uL, aL, bL, pL, EL, cL, rR, uR, aR, bR, pR, ER, cR)
        else:
            o0, o1, o2, o3, o4 = _hllc(rL, uL, aL, bL, pL, EL, cL, rR, uR, aR, bR, pR, ER, cR)
        # momentum components back in (x, y, z) order
        if d == 0:
            return o0, o1, o2, o3, o4
        if d == 1:
            return o0, o2, o1, o3, o4
        return o0, o2, o3, o1, o4

    # ================================================================== MUSCL-Hancock + HLLC
    @pjit
    def k_muscl_predict(W, C2, g, dz, hz, WH, DX, DY, DZ, C, dx, dy, dt, N, nx, ny):
        """Van Leer slopes and the half-step predictor of every cell (gpu_hydro 'hyd_predict')."""
        pl = nx * ny
        for row in prange(N * nx):
            k = row // nx
            ix = row % nx
            xm_ = (ix - 1 + nx) % nx
            xp_ = (ix + 1) % nx
            w = np.empty(6)
            sx = np.empty(6)
            sy = np.empty(6)
            sz = np.empty(6)
            adv = np.empty(6)
            for j in range(ny):
                i = k * pl + ix * ny + j
                xm = k * pl + xm_ * ny + j
                xq = k * pl + xp_ * ny + j
                ym = k * pl + ix * ny + (j - 1 + ny) % ny
                yq = k * pl + ix * ny + (j + 1) % ny
                for n in range(6):
                    a0 = W[n, i]
                    w[n] = a0
                    sx[n] = _vanleer(a0 - W[n, xm], W[n, xq] - a0)
                    sy[n] = _vanleer(a0 - W[n, ym], W[n, yq] - a0)
                    if k == 0 or k == N - 1:
                        sz[n] = 0.0
                    else:
                        dlo = (a0 - W[n, i - pl]) / hz[k - 1]
                        dhi = (W[n, i + pl] - a0) / hz[k]
                        sz[n] = _vanleer(dlo, dhi) * dz[k]
                rg = W[0, i] * g[k]
                if k == 0 or k == N - 1:
                    sz[4] = -rg * dz[k]
                else:
                    rgm = W[0, i - pl] * g[k - 1]
                    rgp = W[0, i + pl] * g[k + 1]
                    dev_b = ((W[4, i] - W[4, i - pl]) + 0.5 * (rg * dz[k] + rgm * dz[k - 1])) / hz[k - 1]
                    dev_f = ((W[4, i + pl] - W[4, i]) + 0.5 * (rgp * dz[k + 1] + rg * dz[k])) / hz[k]
                    sz[4] = -rg * dz[k] + _vanleer(dev_b, dev_f) * dz[k]
                r, ux, uy, uz, p, ee, c2 = w[0], w[1], w[2], w[3], w[4], w[5], C2[i]
                dzk = dz[k]
                divv = sx[1] / dx + sy[2] / dy + sz[3] / dzk
                for n in range(6):
                    adv[n] = ux * sx[n] / dx + uy * sy[n] / dy + uz * sz[n] / dzk
                h = 0.5 * dt
                WH[0, i] = max(r - h * (adv[0] + r * divv), 1e-30)
                WH[1, i] = ux - h * (adv[1] + sx[4] / (r * dx))
                WH[2, i] = uy - h * (adv[2] + sy[4] / (r * dy))
                WH[3, i] = uz - h * (adv[3] + sz[4] / (r * dzk) + g[k])
                WH[4, i] = max(p - h * (adv[4] + r * c2 * divv), 1e-30)
                WH[5, i] = ee - h * (adv[5] + (p / r) * divv)
                for n in range(6):
                    DX[n, i] = sx[n]
                    DY[n, i] = sy[n]
                    DZ[n, i] = sz[n]
                C[i] = c2 * r / p                # Gamma_1 (as gpu_hydro 'hyd_predict')

    @ijit
    def _cface(c2, Wf, pr):
        """Sound speed of a face state (gpu_hydro_weno 'cface')."""
        return math.sqrt(c2 * max(1.0, (Wf[4] / Wf[0]) / pr))

    @ijit
    def _wall_p(p, r, u, c):
        """Closed-bottom wall pressure (hydro.wall_pressure)."""
        ps = p - r * c * u + (r * u * u if u < 0.0 else 0.0)
        return max(ps, FACE_FLOOR * p)

    @ijit
    def _muscl_face(WH, D, C, qL, qR, d, WL, WR):
        for n in range(6):
            WL[n] = WH[n, qL] + 0.5 * D[n, qL]
            WR[n] = WH[n, qR] - 0.5 * D[n, qR]
        for n in (0, 4):                                 # face positivity (hydro.FACE_FLOOR)
            WL[n] = max(WL[n], FACE_FLOOR * WH[n, qL])
            WR[n] = max(WR[n], FACE_FLOOR * WH[n, qR])
        cl = math.sqrt(C[qL] * max(WL[4] / WL[0], WH[4, qL] / WH[0, qL]))   # hydro.face_sound_speed (C = Gamma_1)
        cr = math.sqrt(C[qR] * max(WR[4] / WR[0], WH[4, qR] / WH[0, qR]))
        return _face(WL, WR, cl, cr, d, False)

    @pjit
    def k_muscl_update(rho, mx, my, mz, E, WH, DX, DY, DZ, C, g, dz, Q, dx, dy, dt, nz, nx, ny, closed):
        """HLLC fluxes through the 6 faces of every interior cell, update, gravity, Q_rad (gpu_hydro 'hyd_update';
        closed bottom)."""
        pl = nx * ny
        for row in prange(nz * nx):
            k = row // nx + NG
            ix = row % nx
            xm_ = (ix - 1 + nx) % nx
            xp_ = (ix + 1) % nx
            WL = np.empty(6)
            WR = np.empty(6)
            for j in range(ny):
                i = k * pl + ix * ny + j
                t = (k - NG) * pl + ix * ny + j
                xm = k * pl + xm_ * ny + j
                xq = k * pl + xp_ * ny + j
                ym = k * pl + ix * ny + (j - 1 + ny) % ny
                yq = k * pl + ix * ny + (j + 1) % ny
                fxp = _muscl_face(WH, DX, C, i, xq, 0, WL, WR)
                fxm = _muscl_face(WH, DX, C, xm, i, 0, WL, WR)
                fyp = _muscl_face(WH, DY, C, i, yq, 1, WL, WR)
                fym = _muscl_face(WH, DY, C, ym, i, 1, WL, WR)
                fzp = _muscl_face(WH, DZ, C, i, i + pl, 2, WL, WR)
                if closed and k == NG:            # wall face: no mass/energy flux, wall pressure only
                    pw = max(WH[4, i] - 0.5 * DZ[4, i], FACE_FLOOR * WH[4, i])
                    rw = max(WH[0, i] - 0.5 * DZ[0, i], FACE_FLOOR * WH[0, i])
                    fzm = (0.0, 0.0, 0.0, _wall_p(pw, rw, WH[3, i] - 0.5 * DZ[3, i],
                                                  math.sqrt(C[i] * max(pw / rw, WH[4, i] / WH[0, i]))), 0.0)
                else:
                    fzm = _muscl_face(WH, DZ, C, i - pl, i, 2, WL, WR)
                dzk = dz[k]
                rho[i] = rho[i] - dt * ((fxp[0] - fxm[0]) / dx + (fyp[0] - fym[0]) / dy + (fzp[0] - fzm[0]) / dzk)
                mx[i] = mx[i] - dt * ((fxp[1] - fxm[1]) / dx + (fyp[1] - fym[1]) / dy + (fzp[1] - fzm[1]) / dzk)
                my[i] = my[i] - dt * ((fxp[2] - fxm[2]) / dx + (fyp[2] - fym[2]) / dy + (fzp[2] - fzm[2]) / dzk)
                mz[i] = mz[i] - dt * ((fxp[3] - fxm[3]) / dx + (fyp[3] - fym[3]) / dy + (fzp[3] - fzm[3]) / dzk)
                E[i] = E[i] - dt * ((fxp[4] - fxm[4]) / dx + (fyp[4] - fym[4]) / dy + (fzp[4] - fzm[4]) / dzk)
                mz[i] = mz[i] - dt * WH[0, i] * g[k]
                E[i] = E[i] - dt * g[k] * 0.5 * (fzp[0] + fzm[0]) + dt * Q[t]
                rho[i] = max(rho[i], 1e-30)

    # ================================================================== WENO5-Z + HLLC-LM
    @ijit
    def _w5z(a, b, c, d, e):
        q0 = (2.0 * a - 7.0 * b + 11.0 * c) / 6.0
        q1 = (-b + 5.0 * c + 2.0 * d) / 6.0
        q2 = (2.0 * c + 5.0 * d - e) / 6.0
        s0 = a - 2.0 * b + c
        t0 = a - 4.0 * b + 3.0 * c
        s1 = b - 2.0 * c + d
        t1 = b - d
        s2 = c - 2.0 * d + e
        t2 = 3.0 * c - 4.0 * d + e
        b0 = 13.0 / 12.0 * (s0 * s0) + 0.25 * (t0 * t0)
        b1 = 13.0 / 12.0 * (s1 * s1) + 0.25 * (t1 * t1)
        b2 = 13.0 / 12.0 * (s2 * s2) + 0.25 * (t2 * t2)
        eps = 1.0e-40 + 2.0e-13 * (a * a + b * b + c * c + d * d + e * e)
        t5 = abs(b0 - b2)
        r0 = t5 / (b0 + eps)
        r1 = t5 / (b1 + eps)
        r2 = t5 / (b2 + eps)
        w0 = 0.1 * (1.0 + r0 * r0)
        w1 = 0.6 * (1.0 + r1 * r1)
        w2 = 0.3 * (1.0 + r2 * r2)
        return (w0 * q0 + w1 * q1 + w2 * q2) / (w0 + w1 + w2)

    @ijit
    def _w5_bad(S, ef, rc, pc):
        """Face state with rho or P below FACE_FLOOR x the cell's, or e below the floor (gpu_hydro_weno 'w5_bad')."""
        return (S[0] <= FACE_FLOOR * rc) or (S[4] <= FACE_FLOOR * pc) or (S[5] <= ef)

    @pjit
    def k_w5_flux_xy(W, C2, F, ef, d, nz, nx, ny):
        """Flux through the + face (x: d = 0, y: d = 1) of every interior cell (gpu_hydro_weno 'w5_flux_xy')."""
        pl = nx * ny
        for row in prange(nz * nx):
            k = row // nx + NG
            ix = row % nx
            base = k * pl
            q = np.empty(6, dtype=np.int64)
            WL = np.empty(6)
            WR = np.empty(6)
            for j in range(ny):
                for m in range(6):
                    o = m - 2
                    if d == 0:
                        q[m] = base + ((ix + o) % nx) * ny + j
                    else:
                        q[m] = base + ix * ny + (j + o) % ny
                for n in range(6):
                    WL[n] = _w5z(W[n, q[0]], W[n, q[1]], W[n, q[2]], W[n, q[3]], W[n, q[4]])
                    WR[n] = _w5z(W[n, q[5]], W[n, q[4]], W[n, q[3]], W[n, q[2]], W[n, q[1]])
                if _w5_bad(WL, ef, W[0, q[2]], W[4, q[2]]):
                    for n in range(6):
                        WL[n] = W[n, q[2]]
                if _w5_bad(WR, ef, W[0, q[3]], W[4, q[3]]):
                    for n in range(6):
                        WR[n] = W[n, q[3]]
                o0, o1, o2, o3, o4 = _face(WL, WR, _cface(C2[q[2]], WL, W[4, q[2]] / W[0, q[2]]),
                                           _cface(C2[q[3]], WR, W[4, q[3]] / W[0, q[3]]), d, True)
                i = q[2]
                F[0, i] = o0
                F[1, i] = o1
                F[2, i] = o2
                F[3, i] = o3
                F[4, i] = o4

    @ijit
    def _w5_H(W, g, dz, j, pl, c):
        return 0.5 * (W[0, j * pl + c] * g[j] * dz[j] + W[0, (j + 1) * pl + c] * g[j + 1] * dz[j + 1])

    @ijit
    def _w5z_nu(a, b, c, d, e, C, D):
        """WENO-Z with grid-specific coefficients C (9,), D (3,) (hydro_weno.weno5z_nu)."""
        q0 = C[0] * a + C[1] * b + C[2] * c
        q1 = C[3] * b + C[4] * c + C[5] * d
        q2 = C[6] * c + C[7] * d + C[8] * e
        s0 = a - 2.0 * b + c
        t0 = a - 4.0 * b + 3.0 * c
        s1 = b - 2.0 * c + d
        t1 = b - d
        s2 = c - 2.0 * d + e
        t2 = 3.0 * c - 4.0 * d + e
        b0 = 13.0 / 12.0 * (s0 * s0) + 0.25 * (t0 * t0)
        b1 = 13.0 / 12.0 * (s1 * s1) + 0.25 * (t1 * t1)
        b2 = 13.0 / 12.0 * (s2 * s2) + 0.25 * (t2 * t2)
        eps = 1.0e-40 + 2.0e-13 * (a * a + b * b + c * c + d * d + e * e)
        t5 = abs(b0 - b2)
        r0 = t5 / (b0 + eps)
        r1 = t5 / (b1 + eps)
        r2 = t5 / (b2 + eps)
        w0 = D[0] * (1.0 + r0 * r0)
        w1 = D[1] * (1.0 + r1 * r1)
        w2 = D[2] * (1.0 + r2 * r2)
        return (w0 * q0 + w1 * q1 + w2 * q2) / (w0 + w1 + w2)

    @ijit
    def _w5_state_z(W, g, dz, k, N, pl, c, side, ef, S, CP, DP, CM, DM):
        """z state of cell k of column c at k+1/2 (side = +1) or k-1/2 (side = -1) (gpu_hydro_weno 'w5_state_z')."""
        i = k * pl + c
        half = 0.5 * (W[0, i] * g[k]) * dz[k]
        if k >= 2 and k <= N - 3:
            im2 = i - 2 * pl
            im1 = i - pl
            ip1 = i + pl
            ip2 = i + 2 * pl
            for n in range(6):
                if n == 4:
                    continue
                if side > 0:
                    S[n] = _w5z_nu(W[n, im2], W[n, im1], W[n, i], W[n, ip1], W[n, ip2], CP[k], DP[k])
                else:
                    S[n] = _w5z_nu(W[n, ip2], W[n, ip1], W[n, i], W[n, im1], W[n, im2], CM[k], DM[k])
            Pk = W[4, i]
            Hm2 = _w5_H(W, g, dz, k - 2, pl, c)
            Hm1 = _w5_H(W, g, dz, k - 1, pl, c)
            H0 = _w5_H(W, g, dz, k, pl, c)
            Hp1 = _w5_H(W, g, dz, k + 1, pl, c)
            dm2 = W[4, im2] - (Pk + Hm1 + Hm2)
            dm1 = W[4, im1] - (Pk + Hm1)
            dp1 = W[4, ip1] - (Pk - H0)
            dp2 = W[4, ip2] - (Pk - H0 - Hp1)
            if side > 0:
                S[4] = Pk - half + _w5z_nu(dm2, dm1, 0.0, dp1, dp2, CP[k], DP[k])
            else:
                S[4] = Pk + half + _w5z_nu(dp2, dp1, 0.0, dm1, dm2, CM[k], DM[k])
            if not _w5_bad(S, ef, W[0, i], W[4, i]):
                return
        for n in range(6):
            S[n] = W[n, i]
        S[4] = max(W[4, i] - half, FACE_FLOOR * W[4, i]) if side > 0 else W[4, i] + half

    @pjit
    def k_w5_flux_z(W, C2, g, dz, F, ef, nz, nx, ny, closed, CP, DP, CM, DM):
        """z flux through the faces k+1/2, k = NG-1 .. NG+nz-1; the closed-bottom wall face k = NG-1."""
        pl = nx * ny
        N = nz + 2 * NG
        for row in prange((nz + 1) * nx):
            k = row // nx + NG - 1
            ix = row % nx
            WL = np.empty(6)
            WR = np.empty(6)
            for j in range(ny):
                c = ix * ny + j
                i = k * pl + c
                _w5_state_z(W, g, dz, k + 1, N, pl, c, -1, ef, WR, CP, DP, CM, DM)
                if closed and k == NG - 1:   # wall face: no mass/energy flux, wall pressure only
                    F[0, i] = 0.0
                    F[1, i] = 0.0
                    F[2, i] = 0.0
                    F[3, i] = _wall_p(WR[4], WR[0], WR[3], math.sqrt(C2[i + pl]))
                    F[4, i] = 0.0
                    continue
                _w5_state_z(W, g, dz, k, N, pl, c, 1, ef, WL, CP, DP, CM, DM)
                if k == NG - 1:                    # open bottom: the ghost's gas on its adiabat at the face pressure
                    rf = W[0, i] * (WL[4] / W[4, i]) ** (W[4, i] / (C2[i] * W[0, i]))       # (hydro_weno.py)
                    WL[5] = W[5, i] + 0.5 * (W[4, i] / W[0, i] + WL[4] / rf) * math.log(rf / W[0, i])
                    WL[0] = rf
                o0, o1, o2, o3, o4 = _face(WL, WR, _cface(C2[i], WL, W[4, i] / W[0, i]),
                                           _cface(C2[i + pl], WR, W[4, i + pl] / W[0, i + pl]), 2, True)
                F[0, i] = o0
                F[1, i] = o1
                F[2, i] = o2
                F[3, i] = o3
                F[4, i] = o4

    @pjit
    def k_w5_update(rho, mx, my, mz, E, U0, FX, FY, FZ, W, g, dz, Q, dx, dy, dt, c0, c1, nz, nx, ny):
        """Flux divergence, gravity, Q_rad and the Runge-Kutta combination (gpu_hydro_weno 'w5_update')."""
        pl = nx * ny
        for row in prange(nz * nx):
            k = row // nx + NG
            ix = row % nx
            xm_ = (ix - 1 + nx) % nx
            for j in range(ny):
                i = k * pl + ix * ny + j
                t = (k - NG) * pl + ix * ny + j
                xm = k * pl + xm_ * ny + j
                ym = k * pl + ix * ny + (j - 1 + ny) % ny
                dzk = dz[k]
                t0 = rho[i] - dt * ((FX[0, i] - FX[0, xm]) / dx + (FY[0, i] - FY[0, ym]) / dy
                                    + (FZ[0, i] - FZ[0, i - pl]) / dzk)
                t1 = mx[i] - dt * ((FX[1, i] - FX[1, xm]) / dx + (FY[1, i] - FY[1, ym]) / dy
                                   + (FZ[1, i] - FZ[1, i - pl]) / dzk)
                t2 = my[i] - dt * ((FX[2, i] - FX[2, xm]) / dx + (FY[2, i] - FY[2, ym]) / dy
                                   + (FZ[2, i] - FZ[2, i - pl]) / dzk)
                t3 = mz[i] - dt * ((FX[3, i] - FX[3, xm]) / dx + (FY[3, i] - FY[3, ym]) / dy
                                   + (FZ[3, i] - FZ[3, i - pl]) / dzk)
                t4 = E[i] - dt * ((FX[4, i] - FX[4, xm]) / dx + (FY[4, i] - FY[4, ym]) / dy
                                  + (FZ[4, i] - FZ[4, i - pl]) / dzk)
                t3 = t3 - dt * W[0, i] * g[k]
                t4 = t4 - dt * g[k] * 0.5 * (FZ[0, i] + FZ[0, i - pl]) + dt * Q[t]
                rho[i] = max(c0 * U0[0, t] + c1 * t0, 1e-30)
                mx[i] = c0 * U0[1, t] + c1 * t1
                my[i] = c0 * U0[2, t] + c1 * t2
                mz[i] = c0 * U0[3, t] + c1 * t3
                E[i] = c0 * U0[4, t] + c1 * t4

    # ------------------------------------------------------------------ star in a box (hydro_global_weno.py)
    @pjit
    def k_gw_prim(rho, mx, my, mz, E, lr0, W, C2, rho_floor, e_floor, M, tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye):
        """Primitives, ghost cells of the six box faces, P and c_s^2 of every cell (gpu_hydro_global 'gw_prim')."""
        for row in prange(M * M):
            s = (M * M, M, 1)
            ix = np.empty(3, dtype=np.int64)
            ed = np.empty(3, dtype=np.int64)
            v = np.empty(3)
            for l in range(M):
                i = row * M + l
                ix[0], ix[1], ix[2] = row // M, row % M, l
                c = 0
                for a in range(3):
                    ed[a] = min(max(ix[a], NG), M - 1 - NG)
                    c += ed[a] * s[a]
                r = max(rho[c], 1.0e-3 * rho_floor)
                v[0], v[1], v[2] = mx[c] / r, my[c] / r, mz[c] / r
                e = max(E[c] / r - 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), e_floor)
                for a in range(3):
                    if ix[a] != ed[a]:
                        g = c + (ix[a] - ed[a]) * s[a]
                        r = max(r * math.exp(min(max(lr0[g] - lr0[c], -50.0), 0.0)), rho_floor)
                        v[a] = -abs(v[a]) if ix[a] < ed[a] else abs(v[a])   # outflow continued, inflow mirrored
                        c = g
                p, g1 = _eos_pg(r, e, tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye)
                W[0, i], W[1, i], W[2, i], W[3, i], W[4, i], W[5, i] = r, v[0], v[1], v[2], p, e
                C2[i] = g1 * p / r

    @ijit
    def _gw_state(W, P0c, bgz, i, k, M, s, side, pf, ef, S):
        """State of cell i (index k along the axis, stride s) at its upper (side = +1) or lower (-1) face; pf:
        background pressure at that face (gpu_hydro_global 'gw_state')."""
        bz = bgz[i] != 0
        r0 = W[4, i] / P0c[i] if bz else 0.0
        if 2 <= k <= M - 3:
            d = side * s
            q0, q1, q3, q4 = i - 2 * d, i - d, i + d, i + 2 * d
            steep = False                 # rho or P differs from a neighbour by more than STEEP: limited linear slopes
            for n in (0, 4):
                for q in (q1, q3):
                    steep = steep or W[n, q] > STEEP * W[n, i] or W[n, i] > STEEP * W[n, q]
            for n in range(6):
                if not (n == 4 and bz):
                    if steep:
                        S[n] = W[n, i] + 0.5 * _vanleer(W[n, i] - W[n, q1], W[n, q3] - W[n, i])
                    else:
                        S[n] = _w5z(W[n, q0], W[n, q1], W[n, i], W[n, q3], W[n, q4])
            if bz:
                if not steep and P0c[q0] > 0.0 and P0c[q1] > 0.0 and P0c[q3] > 0.0 and P0c[q4] > 0.0:
                    x = _w5z(W[4, q0] / P0c[q0], W[4, q1] / P0c[q1], r0, W[4, q3] / P0c[q3], W[4, q4] / P0c[q4])
                else:
                    x = r0 + 0.5 * _vanleer(r0 - W[4, q1] / P0c[q1], W[4, q3] / P0c[q3] - r0)
                S[4] = pf * x
            if not _w5_bad(S, ef, W[0, i], W[4, i]):
                return
        for n in range(6):
            S[n] = W[n, i]
        if bz:
            S[4] = pf * r0

    @pjit
    def k_gw_flux(W, C2, P0c, bgz, P0F, F, ef, d, N):
        """Flux through the N + 1 faces along axis d of every interior line (gpu_hydro_global 'gw_flux')."""
        M = N + 2 * NG
        sa = (M * M, M, 1)
        b = 1 if d == 0 else 0
        c = 1 if d == 2 else 2
        s, sb, sc = sa[d], sa[b], sa[c]
        m1 = M - 1 if d == 1 else M                       # face array: M - 1 entries along d, M across
        m2 = M - 1 if d == 2 else M
        fa = (m1 * m2, m2, 1)
        for row in prange((N + 1) * N):
            f = row // N
            j = row % N
            k = NG - 1 + f
            WL = np.empty(6)
            WR = np.empty(6)
            for l in range(N):
                i = k * s + (j + NG) * sb + (l + NG) * sc
                i1 = i + s
                pf = P0F[k * fa[d] + (j + NG) * fa[b] + (l + NG) * fa[c]]
                _gw_state(W, P0c, bgz, i, k, M, s, 1, pf, ef, WL)
                _gw_state(W, P0c, bgz, i1, k + 1, M, s, -1, pf, ef, WR)
                o0, o1, o2, o3, o4 = _face(WL, WR, _cface(C2[i], WL, W[4, i] / W[0, i]),
                                           _cface(C2[i1], WR, W[4, i1] / W[0, i1]), d, True)
                t = row * N + l
                F[0, t], F[1, t], F[2, t], F[3, t], F[4, t] = o0, o1, o2, o3, o4

    @pjit
    def k_gw_div(F, G, D, dx, d, N):
        """Flux divergence along axis d and the work of gravity (gpu_hydro_global 'gw_div')."""
        pl = N * N
        m2 = N + 2
        for row in prange(pl):
            x = row // N
            y = row % N
            for z in range(N):
                t = row * N + z
                lo = (x * pl + y * N + z) if d == 0 else ((y * pl + x * N + z) if d == 1 else (z * pl + x * N + y))
                hi = lo + pl
                w = G[((x + 1) * m2 + y + 1) * m2 + z + 1] * 0.5 * (F[0, hi] + F[0, lo])
                if d == 0:
                    for n in range(5):
                        D[n, t] = -((F[n, hi] - F[n, lo]) / dx)
                    D[5, t] = w
                else:
                    for n in range(5):
                        D[n, t] -= (F[n, hi] - F[n, lo]) / dx
                    D[5, t] += w

    @pjit
    def k_gw_update(rho, mx, my, mz, E, U0, D, W, GX, GY, GZ, Q, dt, c0, c1, N):
        """Gravity, Q_rad and the Runge-Kutta combination (gpu_hydro_global 'gw_update')."""
        M = N + 2 * NG
        m2 = N + 2
        for row in prange(N * N):
            x = row // N
            y = row % N
            for z in range(N):
                t = row * N + z
                i = ((x + NG) * M + y + NG) * M + z + NG
                g = ((x + 1) * m2 + y + 1) * m2 + z + 1
                rho[i] = c0 * U0[0, t] + c1 * (rho[i] + dt * D[0, t])
                mx[i] = c0 * U0[1, t] + c1 * (mx[i] + dt * D[1, t] + dt * W[0, i] * GX[g])
                my[i] = c0 * U0[2, t] + c1 * (my[i] + dt * D[2, t] + dt * W[0, i] * GY[g])
                mz[i] = c0 * U0[3, t] + c1 * (mz[i] + dt * D[3, t] + dt * W[0, i] * GZ[g])
                E[i] = c0 * U0[4, t] + c1 * (E[i] + dt * D[4, t] + dt * (D[5, t] + Q[t]))

    @pjit
    def k_copy_interior(rho, mx, my, mz, E, U0, i0):
        n = U0.shape[1]
        nrow = (n + 511) // 512
        for r in prange(nrow):
            a = r * 512
            b = min(a + 512, n)
            for t in range(a, b):
                U0[0, t] = rho[i0 + t]
                U0[1, t] = mx[i0 + t]
                U0[2, t] = my[i0 + t]
                U0[3, t] = mz[i0 + t]
                U0[4, t] = E[i0 + t]

    @pjit
    def k_chi_S(rho, T, P, ktab, kx0, kdxi, ky0, kdyi, Btab, bx0, bdxi, chi, S):
        """chi_b = rho kappa_b(T, P) and S_b = B_b(T) of every cell in one pass (as kappa_lookup x rho and
        planck_lookup); chi, S: (n_bin, cells)."""
        nb, nT, nP = ktab.shape
        nTB = Btab.shape[1]
        npts = T.size
        nrow = (npts + 255) // 256
        for r in prange(nrow):
            q0 = r * 256
            q1 = min(q0 + 256, npts)
            for q in range(q0, q1):
                lT = math.log10(T[q])
                x = min(max((lT - kx0) * kdxi, 0.0), nT - 1.000001)
                y = min(max((math.log10(max(P[q], 1.0e-30)) - ky0) * kdyi, 0.0), nP - 1.000001)
                ii = int(x)
                jj = int(y)
                fx = x - ii
                fy = y - jj
                xb = min(max((lT - bx0) * bdxi, 0.0), nTB - 1.000001)
                ib = int(xb)
                fb = xb - ib
                rq = rho[q]
                for b in range(nb):
                    kap = math.exp((1.0 - fx) * ((1.0 - fy) * ktab[b, ii, jj] + fy * ktab[b, ii, jj + 1])
                                   + fx * ((1.0 - fy) * ktab[b, ii + 1, jj] + fy * ktab[b, ii + 1, jj + 1]))
                    chi[b, q] = kap * rq
                    S[b, q] = math.exp((1.0 - fb) * Btab[b, ib] + fb * Btab[b, ib + 1])

    @pjit
    def k_lambda(T, chi, S, dz, Btab, x0, dxi, plane, cxy, rho, e, tT, ex0, edxi, ey0, edyi, e_off, nxe, nye, lam):
        """Implicit radiative-relaxation rate of run.py in one pass: lam = 4 pi sum_b k_b dB_b/dT / (rho c_v)
        (k_b: _radlam_col), with 1 / c_v = dT/de of the EOS table's interpolant (EOSTable.dTde)."""
        nb = Btab.shape[0]
        nz = dz.size
        for col in prange(plane):
            tau = np.empty(nb)
            _radlam_col(col, T, chi, S, dz, Btab, x0, dxi, plane, cxy, tau, lam)
            for k in range(nz):
                i = k * plane + col
                a, bb, w00, w01, w10, w11 = _eos_w(rho[i], e[i], ex0, edxi, ey0, edyi, e_off, nxe, nye)
                fx = w10 + w11
                dTdy = (1.0 - fx) * (tT[a + 1] - tT[a]) + fx * (tT[bb + 1] - tT[bb])
                dTde = max(dTdy * edyi / (2.302585092994046 * max(e[i] + e_off, 1.0)), 0.0)
                lam[i] = 4.0 * 3.141592653589793 * lam[i] * dTde / rho[i]

    @pjit
    def k_step_diag(rho, vx, vy, vz, T, E, dz, T_lo, T_hi, nz, pl, out):
        """Per interior layer k: out[k] = (sum dm v^2, sum dm, cells at the table edges, non-finite E cells),
        dm = rho dz; rho ... T, E: interior cells (flat, layer-major)."""
        for k in prange(nz):
            o = k * pl
            dzk = dz[k]
            ke2 = 0.0
            m = 0.0
            ne = 0.0
            nf = 0.0
            for c in range(pl):
                i = o + c
                dm = rho[i] * dzk
                ke2 += dm * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i])
                m += dm
                if T[i] <= T_lo or T[i] >= T_hi:
                    ne += 1.0
                if not math.isfinite(E[i]):
                    nf += 1.0
            out[k, 0] = ke2
            out[k, 1] = m
            out[k, 2] = ne
            out[k, 3] = nf

    @pjit
    def k_q_eff(Q, lam, T, dt, T_floor, T_ceil):
        """Q <- Q / (1 + dt lam), no cooling below T_floor, no heating above T_ceil (in place)."""
        n = Q.size
        nrow = (n + 511) // 512
        for r in prange(nrow):
            i0 = r * 512
            i1 = min(i0 + 512, n)
            for i in range(i0, i1):
                q = Q[i] / (1.0 + dt * lam[i])
                if T[i] < T_floor:
                    q = max(q, 0.0)
                elif T[i] > T_ceil:
                    q = min(q, 0.0)
                Q[i] = q

    @pjit
    def k_specific_energy(rho, mx, my, mz, E, out):
        """Specific internal energy e = (E - (mx^2 + my^2 + mz^2) / (2 rho)) / rho of the cells (flat); the
        expression of rad_update.apply_after_step (NumPy array code there, one core: 6% of a 96^3 step at 16
        threads)."""
        n = out.size
        nrow = (n + 511) // 512
        for r in prange(nrow):
            i0 = r * 512
            i1 = min(i0 + 512, n)
            for i in range(i0, i1):
                out[i] = (E[i] - 0.5 * (mx[i] * mx[i] + my[i] * my[i] + mz[i] * mz[i]) / rho[i]) / rho[i]

    @pjit
    def k_rad_after_step(rho, mx, my, mz, E, e0, rho0, Q, lam, T, dt, T_floor, T_ceil, lr, efl, ece):
        """Energy-consistent radiative energy after the hydro step (rad_update.py), interior cells (flat):
        H = rho (e - e0) / dt (e0, rho0: at the start of the step), Q <- Q_eff = (Q - dt lam* H) / (1 + dt lam*),
        lam* = lam rho0 / rho, with the table-edge safety (sign, and not past e(T_floor), e(T_ceil) on the log10 rho
        grid lr), E += dt Q_eff."""
        n = Q.size
        nrow = (n + 511) // 512
        for r in prange(nrow):
            i0 = r * 512
            i1 = min(i0 + 512, n)
            for i in range(i0, i1):
                re = E[i] - 0.5 * (mx[i] * mx[i] + my[i] * my[i] + mz[i] * mz[i]) / rho[i]
                H = (re - rho[i] * e0[i]) / dt
                a = dt * lam[i] * (rho0[i] / rho[i])
                q = (Q[i] - a * H) / (1.0 + a)
                if T[i] < T_floor:
                    q = max(q, 0.0)
                elif T[i] > T_ceil:
                    q = min(q, 0.0)
                lrh = math.log10(rho[i])
                es = re / rho[i]
                e_fl = _interp1(lrh, lr, efl)
                e_ce = _interp1(lrh, lr, ece)
                # no cooling at or below e(T_floor), no heating at or above e(T_ceil): the lookup's T at e(T_floor)
                # is a hair above T_floor (e_at_temperature interpolates in e, lookup in log e), so a cell in that
                # gap passed both tests and was cooled, then refilled by the floor (until 2026-12-21)
                if q < 0.0:
                    q = max(q, min(rho[i] * (e_fl - es) / dt, 0.0))
                elif q > 0.0:
                    q = min(q, max(rho[i] * (e_ce - es) / dt, 0.0))
                Q[i] = q
                E[i] = E[i] + dt * q

    # ================================================================== per-step hydro helpers (Hydro3D)
    @ijit
    def _interp1(x, xp, fp):
        """np.interp for one value (xp increasing; clamped at the ends)."""
        n = xp.size
        if x <= xp[0]:
            return fp[0]
        if x >= xp[n - 1]:
            return fp[n - 1]
        lo = 0
        hi = n - 1
        while hi - lo > 1:                     # xp[lo] <= x < xp[hi]
            mid = (lo + hi) // 2
            if xp[mid] <= x:
                lo = mid
            else:
                hi = mid
        slope = (fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo])
        return slope * (x - xp[lo]) + fp[lo]

    @pjit
    def k_primitives(rho, mx, my, mz, E, e_floor, tT, tlP, tG, x0, dxi, y0, dyi, e_off, nxe, nye,
                     R, VX, VY, VZ, EE, P, T, G):
        """Hydro3D.primitives: rho, v, e (floored) and T, P, Gamma_1 of every cell (flat arrays)."""
        n = rho.size
        nrow = (n + 511) // 512
        for r_ in prange(nrow):
            i0 = r_ * 512
            i1 = min(i0 + 512, n)
            for i in range(i0, i1):
                r = max(rho[i], 1.0e-30)
                vx = mx[i] / r
                vy = my[i] / r
                vz = mz[i] / r
                e = max(E[i] / r - 0.5 * (vx * vx + vy * vy + vz * vz), e_floor)
                R[i] = r
                VX[i] = vx
                VY[i] = vy
                VZ[i] = vz
                EE[i] = e
                a, b, w00, w01, w10, w11 = _eos_w(r, e, x0, dxi, y0, dyi, e_off, nxe, nye)
                T[i] = w00 * tT[a] + w01 * tT[a + 1] + w10 * tT[b] + w11 * tT[b + 1]
                P[i] = 10.0 ** (w00 * tlP[a] + w01 * tlP[a + 1] + w10 * tlP[b] + w11 * tlP[b + 1])
                G[i] = w00 * tG[a] + w01 * tG[a + 1] + w10 * tG[b] + w11 * tG[b + 1]

    @pjit
    def k_max_rate(R, VX, VY, VZ, P, G, dz, dx, dy, k0, nz, nx, ny, rowmax):
        """Per interior row (k, ix): max over y of sum_i (|v_i| + c_s) / dx_i (Hydro3D.max_rate)."""
        pl = nx * ny
        for row in prange(nz * nx):
            k = row // nx + k0
            ix = row % nx
            m = -1.0
            for j in range(ny):
                i = k * pl + ix * ny + j
                c = math.sqrt(G[i] * P[i] / R[i])
                rate = (abs(VX[i]) + c) / dx + (abs(VY[i]) + c) / dy + (abs(VZ[i]) + c) / dz[k]
                if rate > m or rate != rate:   # NaN propagates (the run loop checks it)
                    m = rate
            rowmax[row] = m

    @pjit
    def k_temperature_floor(rho, mx, my, mz, E, dzi, flr, fle, k0, nz, pl, mass, energy):
        """Hydro3D.apply_temperature_floor, one interior layer per iteration: density floor (1e-2 x the layer mean,
        mass added at rest) then e >= e_min(rho); per-layer added mass and energy [per unit area]."""
        for kk in prange(nz):
            o = (kk + k0) * pl
            acc = 0.0
            for c in range(pl):
                acc += rho[o + c]
            rho_min = 1.0e-2 * (acc / pl)
            dzk = dzi[kk]
            dm = 0.0
            de_sum = 0.0
            for c in range(pl):
                i = o + c
                r = rho[i]
                m2 = mx[i] * mx[i] + my[i] * my[i] + mz[i] * mz[i]
                e = (E[i] - 0.5 * m2 / r) / r
                if r < rho_min:
                    dm += (rho_min - r) * dzk
                    r = rho_min
                    rho[i] = r
                    E_n = 0.5 * m2 / r + r * e
                    de_sum += (E_n - E[i]) * dzk          # energy of the added mass
                    E[i] = E_n
                de = max(_interp1(math.log10(r), flr, fle) - e, 0.0)
                E[i] = E[i] + r * de
                de_sum += r * de * dzk
            mass[kk] = dm
            energy[kk] = de_sum

    @pjit
    def k_relax_bottom(rho, mx, my, mz, E, w, dt_over_t, adl, ade, e_relax, use_adiabat, k0, nz, pl):
        """Hydro3D.relax_bottom: e -> target at rate w(z) / relax_time (target on the adiabat at the cell's density,
        or e_relax(z))."""
        for kk in prange(nz):
            f = min(w[kk] * dt_over_t, 1.0)
            if f == 0.0:
                continue
            o = (kk + k0) * pl
            for c in range(pl):
                i = o + c
                r = rho[i]
                ke = 0.5 * (mx[i] * mx[i] + my[i] * my[i] + mz[i] * mz[i]) / r
                e = E[i] / r - ke / r
                if use_adiabat:
                    target = _interp1(math.log10(r), adl, ade)
                else:
                    target = e_relax[kk]
                E[i] = E[i] + r * f * (target - e)

    @pjit
    def k_damp_radial(rho, mz, E, fdamp, k0, nz, pl):
        """Hydro3D._damp_radial: damp the horizontally averaged v_z of every layer (internal energy kept)."""
        for kk in prange(nz):
            o = (kk + k0) * pl
            smz = 0.0
            sr = 0.0
            for c in range(pl):
                smz += mz[o + c]
                sr += rho[o + c]
            vmean = smz / sr
            for c in range(pl):
                i = o + c
                rr = rho[i]
                ke_old = 0.5 * mz[i] * mz[i] / rr
                mz[i] = mz[i] + (-fdamp * rr * vmean)
                E[i] = E[i] + (0.5 * mz[i] * mz[i] / rr - ke_old)

    # ================================================================== radiative transfer
    @ijit
    def _wrap(i, o, n):
        """(i + o) mod n and its right neighbour for 0 <= i, o < n (offsets pre-wrapped by _shift_parts)."""
        a = i + o
        if a >= n:
            a -= n
        b = a + 1
        if b == n:
            b = 0
        return a, b

    @ijit
    def _shs(a, b, k, ix, iy, ox, oy, fx, fy, nx, ny):
        """Periodic bilinear sample of plane a[b, k] at (ix + ox + fx, iy + oy + fy); 0 <= ox < nx, 0 <= oy < ny."""
        x0, x1 = _wrap(ix, ox, nx)
        y0, y1 = _wrap(iy, oy, ny)
        return ((1.0 - fx) * ((1.0 - fy) * a[b, k, x0, y0] + fy * a[b, k, x0, y1])
                + fx * ((1.0 - fy) * a[b, k, x1, y0] + fy * a[b, k, x1, y1]))

    @ijit
    def _shs_log(a, b, k, ix, iy, ox, oy, fx, fy, nx, ny):
        """_shs in the logarithm (viz_extra._shift_log_dev)."""
        x0, x1 = _wrap(ix, ox, nx)
        y0, y1 = _wrap(iy, oy, ny)
        return math.exp((1.0 - fx) * ((1.0 - fy) * math.log(max(a[b, k, x0, y0], 1.0e-300))
                                      + fy * math.log(max(a[b, k, x0, y1], 1.0e-300)))
                        + fx * ((1.0 - fy) * math.log(max(a[b, k, x1, y0], 1.0e-300))
                                + fy * math.log(max(a[b, k, x1, y1], 1.0e-300))))

    @ijit
    def _shs3(a, b, ix, iy, ox, oy, fx, fy, nx, ny):
        x0, x1 = _wrap(ix, ox, nx)
        y0, y1 = _wrap(iy, oy, ny)
        return ((1.0 - fx) * ((1.0 - fy) * a[b, x0, y0] + fy * a[b, x0, y1])
                + fx * ((1.0 - fy) * a[b, x1, y0] + fy * a[b, x1, y1]))

    @ijit
    def _interval(c0, c1, h, mu):
        """exp(-dtau), phi = (1 - exp(-dtau)) / dtau and dtau of one ray interval (FP64), with one transcendental
        call: for dtau > 0.5, 1 - exp(-dtau) has no cancellation; below, exp(-dtau) = 1 + expm1(-dtau) has none.
        Equal to the GPU kernel's exp / expm1 pair to rounding."""
        lr = math.log(max(c1, 1.0e-300) / max(c0, 1.0e-300))    # chi exponential in space (gpu_rt 'interval')
        if abs(lr) < 1.0e-4:
            dt = 0.5 * (c1 + c0) * (h / mu) * (1.0 - lr * lr / 12.0)
        else:
            dt = (c1 - c0) * (h / mu) / lr
        if dt > 0.5:
            e = math.exp(-dt)
            return e, (1.0 - e) / dt, dt
        em1 = math.expm1(-dt)
        phi = (-em1 / max(dt, 1.0e-300)) if dt > 1.0e-6 else (1.0 - 0.5 * dt)
        return 1.0 + em1, phi, dt

    @pjit
    def k_rt_tau_wj(chi, ttop, hz, tau_blend, wJ):
        """wJ = exp(-tau_v / tau_blend) with tau_v the vertical optical depth of every bin from the top."""
        nb, nz, nx, ny = chi.shape
        for row in prange(nb * nx):
            b = row // nx
            ix = row % nx
            acc = np.zeros(ny)
            for j in range(ny):
                wJ[b, nz - 1, ix, j] = math.exp(-ttop[b, ix, j] / tau_blend)
            for k in range(nz - 2, -1, -1):
                for j in range(ny):
                    acc[j] += 0.5 * (chi[b, k + 1, ix, j] + chi[b, k, ix, j]) * hz[k]
                    wJ[b, k, ix, j] = math.exp(-(ttop[b, ix, j] + acc[j]) / tau_blend)

    @ijit
    def _rt_sweep_finish(b, ix, nz, ny, m, hz, q, st, tv, QU, EE, AB, qs, qd, fluxb):
        """Second half of a plane-parallel sweep, one row: emergent flux, downward sweep (EE = exp(-dtau), AB = A_dn of
        every interval), qs <- q_up + q_dn, qd <- d(q_up - q_dn)/dz. q: q_up at the top; st, tv: S and tau_top there."""
        kt = nz - 1
        for j in range(ny):
            s_top = st[j]
            tt = tv[j]
            ext = math.exp(-tt / m)
            fluxb[b, ix, j] = m * ((q[j] + s_top) - s_top * (1.0 - ext))
            qdn = -s_top * ext
            qup = QU[kt, j]
            qs[b, kt, ix, j] = qup + qdn
            QU[kt, j] = qup - qdn
            q[j] = qdn
        for k in range(nz - 2, -1, -1):
            for j in range(ny):
                qdn = q[j] * EE[k, j] + AB[k, j]
                qup = QU[k, j]
                qs[b, k, ix, j] = qup + qdn
                QU[k, j] = qup - qdn
                q[j] = qdn
        # column derivative of q_up - q_dn: 3-point Lagrange, one-sided 3-point at the top, at the bottom that of
        # the level above (rt.py)
        for k in range(1, nz - 1):
            h1 = hz[k - 1]
            h2 = hz[k]
            wa = -h2 / (h1 * (h1 + h2))
            wb = (h2 - h1) / (h1 * h2)
            wc = h1 / (h2 * (h1 + h2))
            for j in range(ny):
                qd[b, k, ix, j] = wa * QU[k - 1, j] + wb * QU[k, j] + wc * QU[k + 1, j]
        a1 = hz[nz - 3]
        a2 = hz[nz - 2]
        ta = a2 / (a1 * (a1 + a2))
        tb = -(a1 + a2) / (a1 * a2)
        tc = (2.0 * a2 + a1) / (a2 * (a1 + a2))
        for j in range(ny):
            qd[b, nz - 1, ix, j] = ta * QU[nz - 3, j] + tb * QU[nz - 2, j] + tc * QU[nz - 1, j]
            qd[b, 0, ix, j] = qd[b, 1, ix, j]

    @pjit
    def k_rt_sweep(chi, S, ttop, ox, oy, fx, fy, m, hz, z2, qs, qd, fluxb):
        """One plane-parallel ray family (gpu_rt 'rt_sweep'): per (bin, column of the sheared frame) the upward and
        downward sweeps of q = I - S; qs <- q_up + q_dn, qd <- d(q_up - q_dn)/dz; fluxb <- mu (I_out - I_in).
        q_up, exp(-dtau) and dS phi of the intervals stay in per-row scratch arrays (cache), so the full-size
        arrays are written once each."""
        nb, nz, nx, ny = chi.shape
        for row in prange(nb * nx):
            b = row // nx
            ix = row % nx
            QU = np.empty((nz, ny))          # q_up, later q_up - q_dn
            EE = np.empty((nz, ny))          # exp(-dtau) of interval k (k, k+1)
            AB = np.empty((nz, ny))          # (S_{k+1} - S_k) phi_k
            cc = np.empty(ny)
            sc = np.empty(ny)
            q = np.empty(ny)
            for j in range(ny):
                cp_ = _shs(chi, b, 0, ix, j, ox[0], oy[0], fx[0], fy[0], nx, ny)
                sp_ = _shs(S, b, 0, ix, j, ox[0], oy[0], fx[0], fy[0], nx, ny)
                c1 = _shs(chi, b, 1, ix, j, ox[1], oy[1], fx[1], fy[1], nx, ny)
                s1 = _shs(S, b, 1, ix, j, ox[1], oy[1], fx[1], fy[1], nx, ny)
                e, phi, dtau = _interval(cp_, c1, hz[0], m)
                qq = max(-(s1 - sp_) / max(dtau, 1.0), -sp_)    # diffusion at the bottom (rt.py)
                QU[0, j] = qq
                a = (s1 - sp_) * phi
                EE[0, j] = e
                AB[0, j] = a
                qq = qq * e - a
                QU[1, j] = qq
                q[j] = qq
                cc[j] = c1
                sc[j] = s1
            for k in range(2, nz):
                for j in range(ny):
                    cp_ = cc[j]
                    sp_ = sc[j]
                    ck = _shs(chi, b, k, ix, j, ox[k], oy[k], fx[k], fy[k], nx, ny)
                    sk = _shs(S, b, k, ix, j, ox[k], oy[k], fx[k], fy[k], nx, ny)
                    e, phi, dtau = _interval(cp_, ck, hz[k - 1], m)
                    a = (sk - sp_) * phi
                    EE[k - 1, j] = e
                    AB[k - 1, j] = a
                    q[j] = q[j] * e - a
                    QU[k, j] = q[j]
                    cc[j] = ck
                    sc[j] = sk
            for j in range(ny):
                cc[j] = _shs3(ttop, b, ix, j, ox[nz - 1], oy[nz - 1], fx[nz - 1], fy[nz - 1], nx, ny)
            _rt_sweep_finish(b, ix, nz, ny, m, hz, q, sc, cc, QU, EE, AB, qs, qd, fluxb)

    @pjit
    def k_rt_heat(chi, wJ, qs, qd, uox, uoy, ufx, ufy, wf, wmuf, Q, jms, want_jms):
        """Add one family's heating (un-sheared): Q += 4 pi sum_b [wJ chi w J-S - (1 - wJ) w mu dq/dz]."""
        nb, nz, nx, ny = chi.shape
        for row in prange(nz * nx):
            k = row // nx
            ix = row % nx
            for j in range(ny):
                qtot = 0.0
                for b in range(nb):
                    js = wf * _shs(qs, b, k, ix, j, uox[k], uoy[k], ufx[k], ufy[k], nx, ny)
                    dv = wmuf * _shs(qd, b, k, ix, j, uox[k], uoy[k], ufx[k], ufy[k], nx, ny)
                    wj = wJ[b, k, ix, j]
                    qtot += wj * chi[b, k, ix, j] * js - (1.0 - wj) * dv
                    if want_jms:
                        jms[b, k, ix, j] += js
                Q[k, ix, j] += 4.0 * 3.141592653589793 * qtot

    @pjit
    def k_rt_flux(fluxb, uox, uoy, ufx, ufy, wf, flux):
        """flux += w_f un-sheared 4 pi sum_b fluxb (top level offsets uox ... are scalars here)."""
        nb, nx, ny = fluxb.shape
        for ix in prange(nx):
            for j in range(ny):
                x0 = (ix + uox) % nx
                y0 = (j + uoy) % ny
                x1 = (x0 + 1) % nx
                y1 = (y0 + 1) % ny
                acc = 0.0
                for b in range(nb):
                    acc += ((1.0 - ufx) * ((1.0 - ufy) * fluxb[b, x0, y0] + ufy * fluxb[b, x0, y1])
                            + ufx * ((1.0 - ufy) * fluxb[b, x1, y0] + ufy * fluxb[b, x1, y1]))
                flux[ix, j] += wf * (4.0 * 3.141592653589793 * acc)

    @pjit
    def k_rt_oblique_intensity(chi, S, ttop, ox, oy, fx, fy, mus, hz, out):
        """Bolometric emergent intensity for n_mu inclined rays (sum_b max(I_b, 0)): matches gpu_rt
        'rt_oblique_intensity' and viz_extra._oblique_intensity_dev."""
        nb, nz, nx, ny = chi.shape
        nmu = mus.shape[0]
        for row in prange(nmu * nx):
            mi = row // nx
            ix = row % nx
            m = mus[mi]
            acc = np.zeros(ny)
            q = np.empty(ny)
            cc = np.empty(ny)
            sc = np.empty(ny)
            for b in range(nb):
                ox0, oy0, fx0, fy0 = ox[mi, 0], oy[mi, 0], fx[mi, 0], fy[mi, 0]
                ox1, oy1, fx1, fy1 = ox[mi, 1], oy[mi, 1], fx[mi, 1], fy[mi, 1]
                h0 = hz[0]
                for j in range(ny):
                    cp_ = _shs_log(chi, b, 0, ix, j, ox0, oy0, fx0, fy0, nx, ny)
                    sp_ = _shs_log(S, b, 0, ix, j, ox0, oy0, fx0, fy0, nx, ny)
                    c1 = _shs_log(chi, b, 1, ix, j, ox1, oy1, fx1, fy1, nx, ny)
                    s1 = _shs_log(S, b, 1, ix, j, ox1, oy1, fx1, fy1, nx, ny)
                    e, phi, dtau = _interval(cp_, c1, h0, m)
                    qq = max(-(s1 - sp_) / max(dtau, 1.0), -sp_)
                    q[j] = qq * e - (s1 - sp_) * phi
                    cc[j] = c1
                    sc[j] = s1
                for k in range(2, nz):
                    oxk, oyk, fxk, fyk = ox[mi, k], oy[mi, k], fx[mi, k], fy[mi, k]
                    hk = hz[k - 1]
                    for j in range(ny):
                        cp_ = cc[j]
                        sp_ = sc[j]
                        ck = _shs_log(chi, b, k, ix, j, oxk, oyk, fxk, fyk, nx, ny)
                        sk = _shs_log(S, b, k, ix, j, oxk, oyk, fxk, fyk, nx, ny)
                        e, phi, dtau = _interval(cp_, ck, hk, m)
                        q[j] = q[j] * e - (sk - sp_) * phi
                        cc[j] = ck
                        sc[j] = sk
                kt = nz - 1
                oxt, oyt, fxt, fyt = ox[mi, kt], oy[mi, kt], fx[mi, kt], fy[mi, kt]
                for j in range(ny):
                    tt = _shs_log(ttop, b, 0, ix, j, oxt, oyt, fxt, fyt, nx, ny)
                    ib = sc[j] + q[j] * math.exp(-tt / m)
                    if ib > 0.0:
                        acc[j] += ib
            for j in range(ny):
                out[mi, ix, j] = acc[j]

    @pjit
    def k_synth_lines(B, cc, eb, vw, vz, dz, v_grid, s_weak, s_strong, I_weak, I_strong, I_c):
        """Synthetic LTE vertical (mu = 1) weak + strong spectral lines and continuum on CPU cores
        (matches gpu_rt 'rt_synth_lines')."""
        nz, nx, ny = B.shape
        nv = v_grid.shape[0]
        for row in prange(nv * nx):
            iv = row // nx
            ix = row % nx
            vv = v_grid[iv]
            do_c = (iv == 0)
            qw = np.zeros(ny)
            qs = np.zeros(ny)
            qc = np.zeros(ny)
            cw0 = np.empty(ny)
            cs0 = np.empty(ny)
            for j in range(ny):
                u0 = (vv + vz[0, ix, j]) / vw[0, ix, j]
                p0 = math.exp(-min(u0 * u0, 40.0))
                c0 = cc[0, ix, j]
                eb0 = eb[0, ix, j] * p0
                cw0[j] = c0 + s_weak * eb0
                cs0[j] = c0 + s_strong * eb0
            for k in range(1, nz):
                h = dz[k - 1]
                for j in range(ny):
                    dB = B[k, ix, j] - B[k - 1, ix, j]
                    c1 = cc[k, ix, j]
                    u1 = (vv + vz[k, ix, j]) / vw[k, ix, j]
                    p1 = math.exp(-min(u1 * u1, 40.0))
                    eb1 = eb[k, ix, j] * p1
                    cw1 = c1 + s_weak * eb1
                    cs1 = c1 + s_strong * eb1
                    dtw = 0.5 * (cw0[j] + cw1) * h
                    if dtw > 0.5:
                        ew = math.exp(-dtw)
                        phiw = (1.0 - ew) / dtw
                    else:
                        em1 = math.expm1(-dtw)
                        ew = 1.0 + em1
                        phiw = (-em1 / max(dtw, 1.0e-300)) if dtw > 1.0e-6 else (1.0 - 0.5 * dtw)
                    qw[j] = qw[j] * ew - dB * phiw
                    dts = 0.5 * (cs0[j] + cs1) * h
                    if dts > 0.5:
                        es = math.exp(-dts)
                        phis = (1.0 - es) / dts
                    else:
                        em1 = math.expm1(-dts)
                        es = 1.0 + em1
                        phis = (-em1 / max(dts, 1.0e-300)) if dts > 1.0e-6 else (1.0 - 0.5 * dts)
                    qs[j] = qs[j] * es - dB * phis
                    if do_c:
                        dtc = 0.5 * (cc[k - 1, ix, j] + c1) * h
                        if dtc > 0.5:
                            ec = math.exp(-dtc)
                            phic = (1.0 - ec) / dtc
                        else:
                            em1 = math.expm1(-dtc)
                            ec = 1.0 + em1
                            phic = (-em1 / max(dtc, 1.0e-300)) if dtc > 1.0e-6 else (1.0 - 0.5 * dtc)
                        qc[j] = qc[j] * ec - dB * phic
                    cw0[j] = cw1
                    cs0[j] = cs1
            kt = nz - 1
            for j in range(ny):
                bt = B[kt, ix, j]
                I_weak[iv, ix, j] = max(qw[j] + bt, 0.0)
                I_strong[iv, ix, j] = max(qs[j] + bt, 0.0)
                if do_c:
                    I_c[ix, j] = max(qc[j] + bt, 0.0)

    @pjit
    def k_mono_intensities(T, chi0, H_top, dz, hnu_k, b_pref, op_fac, nsub, I_out, cf_rows):
        """Multi-wavelength vertical intensities + contribution functions with adaptive sub-stepping on CPU cores
        (matches gpu_rt 'rt_mono_intensities')."""
        nz, nx, ny = T.shape
        nlam = hnu_k.shape[0]
        for row in prange(nlam * nx):
            il = row // nx
            ix = row % nx
            hnk = hnu_k[il]
            bp = b_pref[il]
            ofac = op_fac[il]
            for j in range(ny):
                t0 = max(T[0, ix, j], 500.0)
                lt0 = math.log(t0)
                c0 = max(chi0[0, ix, j] * ofac, 1.0e-300)
                lc0 = math.log(c0)
                b0 = bp / math.expm1(min(max(hnk / t0, 1.0e-4), 200.0))
                q = 0.0
                for k in range(1, nz):
                    t1 = max(T[k, ix, j], 500.0)
                    lt1 = math.log(t1)
                    c1 = max(chi0[k, ix, j] * ofac, 1.0e-300)
                    lc1 = math.log(c1)
                    d = max(abs(lc1 - lc0) / 0.5, abs(lt1 - lt0) / 0.08)
                    ns = int(min(max(math.ceil(d), 1.0), float(nsub)))
                    hs = dz[k - 1] / ns
                    p_lc, p_c, p_b = lc0, c0, b0
                    for s in range(1, ns + 1):
                        w = s / ns
                        n_lc = (lc0 + w * (lc1 - lc0)) if s < ns else lc1
                        n_c = math.exp(n_lc) if s < ns else c1
                        n_t = math.exp(lt0 + w * (lt1 - lt0)) if s < ns else t1
                        n_b = bp / math.expm1(min(max(hnk / n_t, 1.0e-4), 200.0))
                        lr = n_lc - p_lc
                        if abs(lr) < 1.0e-4:
                            dt = 0.5 * (p_c + n_c) * (1.0 - lr * lr / 12.0) * hs
                        else:
                            dt = (n_c - p_c) / lr * hs
                        if dt > 0.5:
                            ex = math.exp(-dt)
                            phi = (1.0 - ex) / dt
                        else:
                            em1 = math.expm1(-dt)
                            ex = 1.0 + em1
                            phi = (-em1 / max(dt, 1.0e-300)) if dt > 1.0e-6 else (1.0 - 0.5 * dt)
                        q = q * ex - (n_b - p_b) * phi
                        p_lc, p_c, p_b = n_lc, n_c, n_b
                    lt0, lc0, c0, b0 = lt1, lc1, c1, p_b
                ttop = c0 * H_top[ix, j]
                I_out[il, ix, j] = max(q * math.exp(-ttop) + b0, 0.0)
                tau = ttop
                c_hi, lc_hi = c0, lc0
                cf_rows[il, ix, nz - 1] += b0 * c0 * math.exp(-min(tau, 80.0))
                for k in range(nz - 2, -1, -1):
                    tk = max(T[k, ix, j], 500.0)
                    ck = max(chi0[k, ix, j] * ofac, 1.0e-300)
                    lck = math.log(ck)
                    lr = lc_hi - lck
                    if abs(lr) < 1.0e-4:
                        dt = 0.5 * (ck + c_hi) * (1.0 - lr * lr / 12.0) * dz[k]
                    else:
                        dt = (c_hi - ck) / lr * dz[k]
                    tau += dt
                    if tau < 60.0:
                        bk = bp / math.expm1(min(max(hnk / tk, 1.0e-4), 200.0))
                        cf_rows[il, ix, k] += bk * ck * math.exp(-tau)
                    c_hi, lc_hi = ck, lck

    @jit
    def k_raycast_volume(vol_a, vol_b, mode_int, z0_frac, n_steps,
                         right, up, fwd, aspect, u0, du, v0, dv, bg_r, bg_g, bg_b, out_rgb):
        """Fast compiled front-to-back trilinear volume ray-caster with early ray termination (single-threaded
        @njit so background FrameWriter worker processes never oversubscribe CPU threads)."""
        nz, nx, ny = vol_a.shape
        H, W, _ = out_rgb.shape
        hx = 0.5 * aspect[0]
        hy = 0.5 * aspect[1]
        hz = 0.5 * aspect[2]
        inv_ax = 1.0 / aspect[0]
        inv_ay = 1.0 / aspect[1]
        inv_az = 1.0 / aspect[2]
        fx_d = fwd[0]
        fy_d = fwd[1]
        fz_d = fwd[2]
        inv_fx = (1.0 / fx_d) if abs(fx_d) > 1.0e-12 else 1.0e12
        inv_fy = (1.0 / fy_d) if abs(fy_d) > 1.0e-12 else 1.0e12
        inv_fz = (1.0 / fz_d) if abs(fz_d) > 1.0e-12 else 1.0e12
        rx, ry, rz = right[0], right[1], right[2]
        ux, uy, uz = up[0], up[1], up[2]
        nz1 = nz - 1
        nx1 = nx - 1
        ny1 = ny - 1
        inv_n = 1.0 / n_steps

        for py in range(H):
            vv = v0 + py * dv
            for px in range(W):
                uu = u0 + px * du
                rox = uu * rx + vv * ux - 1.5 * fx_d
                roy = uu * ry + vv * uy - 1.5 * fy_d
                roz = uu * rz + vv * uz - 1.5 * fz_d

                tx1 = (-hx - rox) * inv_fx
                tx2 = (hx - rox) * inv_fx
                ty1 = (-hy - roy) * inv_fy
                ty2 = (hy - roy) * inv_fy
                tz1 = (-hz - roz) * inv_fz
                tz2 = (hz - roz) * inv_fz
                tmin = max(min(tx1, tx2), max(min(ty1, ty2), min(tz1, tz2)))
                tmax = min(max(tx1, tx2), min(max(ty1, ty2), max(tz1, tz2)))
                if tmax <= tmin:
                    out_rgb[py, px, 0] = bg_r
                    out_rgb[py, px, 1] = bg_g
                    out_rgb[py, px, 2] = bg_b
                    continue

                dt = (tmax - tmin) * inv_n
                ar = 0.0
                ag = 0.0
                ab = 0.0
                tr = 1.0
                for s in range(n_steps):
                    ts = tmin + (s + 0.5) * dt
                    fx = (rox + ts * fx_d + hx) * inv_ax
                    fy = (roy + ts * fy_d + hy) * inv_ay
                    fz = (roz + ts * fz_d + hz) * inv_az
                    gx = min(max(fx * nx1, 0.0), nx1 - 1.0e-6)
                    gy = min(max(fy * ny1, 0.0), ny1 - 1.0e-6)
                    gz = min(max(fz * nz1, 0.0), nz1 - 1.0e-6)
                    ix0 = int(gx)
                    iy0 = int(gy)
                    iz0 = int(gz)
                    dx_ = gx - ix0
                    dy_ = gy - iy0
                    dz_ = gz - iz0
                    ox_ = 1.0 - dx_
                    oy_ = 1.0 - dy_
                    oz_ = 1.0 - dz_
                    ix1 = ix0 + 1
                    iy1 = iy0 + 1
                    iz1 = iz0 + 1

                    # Trilinear sample of vol_a and vol_b
                    va = (oz_ * (ox_ * (oy_ * vol_a[iz0, ix0, iy0] + dy_ * vol_a[iz0, ix0, iy1])
                                 + dx_ * (oy_ * vol_a[iz0, ix1, iy0] + dy_ * vol_a[iz0, ix1, iy1]))
                          + dz_ * (ox_ * (oy_ * vol_a[iz1, ix0, iy0] + dy_ * vol_a[iz1, ix0, iy1])
                                   + dx_ * (oy_ * vol_a[iz1, ix1, iy0] + dy_ * vol_a[iz1, ix1, iy1])))
                    vb = (oz_ * (ox_ * (oy_ * vol_b[iz0, ix0, iy0] + dy_ * vol_b[iz0, ix0, iy1])
                                 + dx_ * (oy_ * vol_b[iz0, ix1, iy0] + dy_ * vol_b[iz0, ix1, iy1]))
                          + dz_ * (ox_ * (oy_ * vol_b[iz1, ix0, iy0] + dy_ * vol_b[iz1, ix0, iy1])
                                   + dx_ * (oy_ * vol_b[iz1, ix1, iy0] + dy_ * vol_b[iz1, ix1, iy1])))

                    if mode_int == 0:
                        cold = min(max((-va - 0.85) / 2.2, 0.0), 1.0) * min(max((-vb - 0.3) / 4.0, 0.0), 1.0)
                        hot = (min(max((va - 0.65) / 1.8, 0.0), 1.0) * min(max((vb - 0.5) / 4.5, 0.0), 1.0)
                               if fz < z0_frac + 0.05 else 0.0)
                        dzs = (fz - z0_frac) / 0.012
                        surf = (math.exp(-dzs * dzs) * 0.08) if abs(dzs) < 3.5 else 0.0
                        a_c = (cold ** 1.35) * 0.24 if cold > 0.0 else 0.0
                        a_h = (hot ** 1.5) * 0.09 if hot > 0.0 else 0.0
                        alpha = a_c + a_h + surf
                        if alpha > 1.0e-5:
                            if alpha > 0.95:
                                alpha = 0.95
                            inv_den = 1.0 / (a_c + a_h + surf)
                            cr = (a_c * (0.10 + 0.35 * cold) + a_h * 1.00 + surf * 0.90) * inv_den
                            cg = (a_c * (0.68 + 0.30 * cold) + a_h * 0.52 + surf * 0.75) * inv_den
                            cb = (a_c * 1.00 + a_h * 0.14 + surf * 0.50) * inv_den
                            w = tr * alpha
                            ar += w * cr
                            ag += w * cg
                            ab += w * cb
                            tr *= (1.0 - alpha)
                            if tr < 0.015:
                                break
                    else:
                        vort = min(max((va - 1.6) / 3.2, 0.0), 1.0)
                        shk = min(max((vb - 1.10) / 1.4, 0.0), 1.0)
                        a_v = (vort ** 1.45) * 0.19 if vort > 0.0 else 0.0
                        a_s = (shk ** 1.35) * 0.28 if shk > 0.0 else 0.0
                        alpha = a_v + a_s
                        if alpha > 1.0e-5:
                            if alpha > 0.95:
                                alpha = 0.95
                            inv_den = 1.0 / (a_v + a_s)
                            cr = (a_v * (0.65 + 0.35 * vort) + a_s * 1.00) * inv_den
                            cg = (a_v * (0.25 + 0.55 * vort) + a_s * (0.22 + 0.55 * shk)) * inv_den
                            cb = (a_v * (0.98 - 0.30 * vort) + a_s * 0.18) * inv_den
                            w = tr * alpha
                            ar += w * cr
                            ag += w * cg
                            ab += w * cb
                            tr *= (1.0 - alpha)
                            if tr < 0.015:
                                break

                out_rgb[py, px, 0] = min(max(ar + tr * bg_r, 0.0), 1.0)
                out_rgb[py, px, 1] = min(max(ag + tr * bg_g, 0.0), 1.0)
                out_rgb[py, px, 2] = min(max(ab + tr * bg_b, 0.0), 1.0)

    @jit
    def k_raycast_isotherms(vol_lnT, iso_vals, col_rgb, alphas, n_steps,
                            right, up, fwd, aspect, u0, du, v0, dv, bg_r, bg_g, bg_b, out_rgb):
        """Fast compiled front-to-back trilinear ray-caster for translucent shaded 3D isosurfaces (<= 4 levels per
        panel, single-threaded @njit so background FrameWriter workers never oversubscribe CPU threads)."""
        nz, nx, ny = vol_lnT.shape
        H, W, _ = out_rgb.shape
        n_iso = iso_vals.shape[0]
        hx = 0.5 * aspect[0]
        hy = 0.5 * aspect[1]
        hz = 0.5 * aspect[2]
        inv_ax = 1.0 / aspect[0]
        inv_ay = 1.0 / aspect[1]
        inv_az = 1.0 / aspect[2]
        fx_d = fwd[0]
        fy_d = fwd[1]
        fz_d = fwd[2]
        inv_fx = (1.0 / fx_d) if abs(fx_d) > 1.0e-12 else 1.0e12
        inv_fy = (1.0 / fy_d) if abs(fy_d) > 1.0e-12 else 1.0e12
        inv_fz = (1.0 / fz_d) if abs(fz_d) > 1.0e-12 else 1.0e12
        rx, ry, rz = right[0], right[1], right[2]
        ux, uy, uz = up[0], up[1], up[2]

        # Key light from upper-front-left relative to camera
        lx = -0.55 * rx + 0.68 * ux - 0.48 * fx_d
        ly = -0.55 * ry + 0.68 * uy - 0.48 * fy_d
        lz = -0.55 * rz + 0.68 * uz - 0.48 * fz_d
        llen = max(math.sqrt(lx * lx + ly * ly + lz * lz), 1.0e-12)
        lx /= llen
        ly /= llen
        lz /= llen
        hvx = lx - fx_d
        hvy = ly - fy_d
        hvz = lz - fz_d
        hvlen = max(math.sqrt(hvx * hvx + hvy * hvy + hvz * hvz), 1.0e-12)
        hvx /= hvlen
        hvy /= hvlen
        hvz /= hvlen

        nz1 = nz - 1
        nx1 = nx - 1
        ny1 = ny - 1
        gx_scale = nx1 * inv_ax
        gy_scale = ny1 * inv_ay
        gz_scale = nz1 * inv_az
        inv_n = 1.0 / n_steps

        hit_k = np.empty(8, dtype=np.int32)
        hit_t = np.empty(8, dtype=np.float64)

        for py in range(H):
            vv = v0 + py * dv
            for px in range(W):
                uu = u0 + px * du
                rox = uu * rx + vv * ux - 1.5 * fx_d
                roy = uu * ry + vv * uy - 1.5 * fy_d
                roz = uu * rz + vv * uz - 1.5 * fz_d

                tx1 = (-hx - rox) * inv_fx
                tx2 = (hx - rox) * inv_fx
                ty1 = (-hy - roy) * inv_fy
                ty2 = (hy - roy) * inv_fy
                tz1 = (-hz - roz) * inv_fz
                tz2 = (hz - roz) * inv_fz
                tmin = max(min(tx1, tx2), max(min(ty1, ty2), min(tz1, tz2)))
                tmax = min(max(tx1, tx2), min(max(ty1, ty2), max(tz1, tz2)))
                if tmax <= tmin:
                    out_rgb[py, px, 0] = bg_r
                    out_rgb[py, px, 1] = bg_g
                    out_rgb[py, px, 2] = bg_b
                    continue

                dt = (tmax - tmin) * inv_n
                fx_prev = (rox + tmin * fx_d + hx) * inv_ax
                fy_prev = (roy + tmin * fy_d + hy) * inv_ay
                fz_prev = (roz + tmin * fz_d + hz) * inv_az
                gx = min(max(fx_prev * nx1, 0.0), nx1 - 1.0e-6)
                gy = min(max(fy_prev * ny1, 0.0), ny1 - 1.0e-6)
                gz = min(max(fz_prev * nz1, 0.0), nz1 - 1.0e-6)
                ix0, iy0, iz0 = int(gx), int(gy), int(gz)
                dx_, dy_, dz_ = gx - ix0, gy - iy0, gz - iz0
                ox_, oy_, oz_ = 1.0 - dx_, 1.0 - dy_, 1.0 - dz_
                v_prev = (oz_ * (ox_ * (oy_ * vol_lnT[iz0, ix0, iy0] + dy_ * vol_lnT[iz0, ix0, iy0 + 1])
                                 + dx_ * (oy_ * vol_lnT[iz0, ix0 + 1, iy0] + dy_ * vol_lnT[iz0, ix0 + 1, iy0 + 1]))
                          + dz_ * (ox_ * (oy_ * vol_lnT[iz0 + 1, ix0, iy0] + dy_ * vol_lnT[iz0 + 1, ix0, iy0 + 1])
                                   + dx_ * (oy_ * vol_lnT[iz0 + 1, ix0 + 1, iy0] + dy_ * vol_lnT[iz0 + 1, ix0 + 1, iy0 + 1])))

                ar = 0.0
                ag = 0.0
                ab = 0.0
                tr = 1.0
                for s in range(1, n_steps + 1):
                    ts = tmin + s * dt
                    fx_cur = (rox + ts * fx_d + hx) * inv_ax
                    fy_cur = (roy + ts * fy_d + hy) * inv_ay
                    fz_cur = (roz + ts * fz_d + hz) * inv_az
                    gx = min(max(fx_cur * nx1, 0.0), nx1 - 1.0e-6)
                    gy = min(max(fy_cur * ny1, 0.0), ny1 - 1.0e-6)
                    gz = min(max(fz_cur * nz1, 0.0), nz1 - 1.0e-6)
                    ix0, iy0, iz0 = int(gx), int(gy), int(gz)
                    dx_, dy_, dz_ = gx - ix0, gy - iy0, gz - iz0
                    ox_, oy_, oz_ = 1.0 - dx_, 1.0 - dy_, 1.0 - dz_
                    v_cur = (oz_ * (ox_ * (oy_ * vol_lnT[iz0, ix0, iy0] + dy_ * vol_lnT[iz0, ix0, iy0 + 1])
                                    + dx_ * (oy_ * vol_lnT[iz0, ix0 + 1, iy0] + dy_ * vol_lnT[iz0, ix0 + 1, iy0 + 1]))
                             + dz_ * (ox_ * (oy_ * vol_lnT[iz0 + 1, ix0, iy0] + dy_ * vol_lnT[iz0 + 1, ix0, iy0 + 1])
                                      + dx_ * (oy_ * vol_lnT[iz0 + 1, ix0 + 1, iy0] + dy_ * vol_lnT[iz0 + 1, ix0 + 1, iy0 + 1])))

                    n_hit = 0
                    dv_seg = v_cur - v_prev
                    for k in range(n_iso):
                        iso = iso_vals[k]
                        d0 = v_prev - iso
                        d1 = v_cur - iso
                        if (d0 <= 0.0 and d1 > 0.0) or (d0 > 0.0 and d1 <= 0.0):
                            if n_hit < 8:
                                tf = (iso - v_prev) / dv_seg if abs(dv_seg) > 1.0e-12 else 0.5
                                hit_k[n_hit] = k
                                hit_t[n_hit] = min(max(tf, 0.0), 1.0)
                                n_hit += 1

                    if n_hit > 0:
                        # Insertion sort front-to-back by hit_t
                        for a in range(1, n_hit):
                            tk = hit_k[a]
                            tt = hit_t[a]
                            b = a - 1
                            while b >= 0 and hit_t[b] > tt:
                                hit_k[b + 1] = hit_k[b]
                                hit_t[b + 1] = hit_t[b]
                                b -= 1
                            hit_k[b + 1] = tk
                            hit_t[b + 1] = tt

                        for a in range(n_hit):
                            hk = hit_k[a]
                            tf = hit_t[a]
                            fx_h = fx_prev + tf * (fx_cur - fx_prev)
                            fy_h = fy_prev + tf * (fy_cur - fy_prev)
                            fz_h = fz_prev + tf * (fz_cur - fz_prev)
                            px_g = min(max(fx_h * nx1, 1.0), nx1 - 1.0001)
                            py_g = min(max(fy_h * ny1, 1.0), ny1 - 1.0001)
                            pz_g = min(max(fz_h * nz1, 1.0), nz1 - 1.0001)
                            ixc = int(px_g + 0.5)
                            iyc = int(py_g + 0.5)
                            izc = int(pz_g + 0.5)
                            if ixc < 1:
                                ixc = 1
                            elif ixc > nx - 2:
                                ixc = nx - 2
                            if iyc < 1:
                                iyc = 1
                            elif iyc > ny - 2:
                                iyc = ny - 2
                            if izc < 1:
                                izc = 1
                            elif izc > nz - 2:
                                izc = nz - 2
                            nx_h = 0.5 * (vol_lnT[izc, ixc + 1, iyc] - vol_lnT[izc, ixc - 1, iyc]) * gx_scale
                            ny_h = 0.5 * (vol_lnT[izc, ixc, iyc + 1] - vol_lnT[izc, ixc, iyc - 1]) * gy_scale
                            nz_h = 0.5 * (vol_lnT[izc + 1, ixc, iyc] - vol_lnT[izc - 1, ixc, iyc]) * gz_scale
                            nlen = math.sqrt(nx_h * nx_h + ny_h * ny_h + nz_h * nz_h)
                            if nlen > 1.0e-12:
                                inv_nl = 1.0 / nlen
                                nx_h *= inv_nl
                                ny_h *= inv_nl
                                nz_h *= inv_nl
                            ndotl = abs(nx_h * lx + ny_h * ly + nz_h * lz)
                            ndoth = abs(nx_h * hvx + ny_h * hvy + nz_h * hvz)
                            ndotv = abs(nx_h * fx_d + ny_h * fy_d + nz_h * fz_d)
                            ndoth2 = ndoth * ndoth
                            ndoth4 = ndoth2 * ndoth2
                            ndoth8 = ndoth4 * ndoth4
                            ndoth14 = ndoth8 * ndoth4 * ndoth2
                            shade = min(max(0.36 + 0.52 * ndotl + 0.24 * ndoth14, 0.18), 1.18)
                            al = min(max(alphas[hk] * (0.55 + 0.45 * (1.0 - ndotv)), 0.0), 0.95)
                            wp = tr * al
                            ar += wp * shade * col_rgb[hk, 0]
                            ag += wp * shade * col_rgb[hk, 1]
                            ab += wp * shade * col_rgb[hk, 2]
                            tr *= (1.0 - al)
                            if tr < 0.02:
                                break
                        if tr < 0.02:
                            break

                    fx_prev = fx_cur
                    fy_prev = fy_cur
                    fz_prev = fz_cur
                    v_prev = v_cur

                out_rgb[py, px, 0] = min(max(ar + tr * bg_r, 0.0), 1.0)
                out_rgb[py, px, 1] = min(max(ag + tr * bg_g, 0.0), 1.0)
                out_rgb[py, px, 2] = min(max(ab + tr * bg_b, 0.0), 1.0)

    # ---------------------------------------------------------------- spherical rays (rt_spherical.py)
    @ijit
    def _rts_derivative(b, ix, nz, ny, k0, s, IU, ID, DU, DD):
        # dI/ds along both halves (s increasing upward): 3-point Lagrange (rt_spherical.lagrange3), one-sided
        # 3-point at the top, at k0 that of the level above
        if nz - k0 < 3:
            d0 = s[k0 + 1] - s[k0]
            for j in range(ny):
                for kk in (k0, k0 + 1):
                    DU[b, kk, ix, j] = (IU[k0 + 1, j] - IU[k0, j]) / d0
                    DD[b, kk, ix, j] = (ID[k0 + 1, j] - ID[k0, j]) / d0
        else:
            for k in range(k0 + 1, nz - 1):
                h1 = s[k] - s[k - 1]
                h2 = s[k + 1] - s[k]
                wa = -h2 / (h1 * (h1 + h2))
                wb = (h2 - h1) / (h1 * h2)
                wc = h1 / (h2 * (h1 + h2))
                for j in range(ny):
                    DU[b, k, ix, j] = wa * IU[k - 1, j] + wb * IU[k, j] + wc * IU[k + 1, j]
                    DD[b, k, ix, j] = wa * ID[k - 1, j] + wb * ID[k, j] + wc * ID[k + 1, j]
            a1 = s[nz - 2] - s[nz - 3]
            a2 = s[nz - 1] - s[nz - 2]
            ta = a2 / (a1 * (a1 + a2))
            tb = -(a1 + a2) / (a1 * a2)
            tc = (2.0 * a2 + a1) / (a2 * (a1 + a2))
            for j in range(ny):
                DU[b, nz - 1, ix, j] = ta * IU[nz - 3, j] + tb * IU[nz - 2, j] + tc * IU[nz - 1, j]
                DD[b, nz - 1, ix, j] = ta * ID[nz - 3, j] + tb * ID[nz - 2, j] + tc * ID[nz - 1, j]
                DU[b, k0, ix, j] = DU[b, k0 + 1, ix, j]
                DD[b, k0, ix, j] = DD[b, k0 + 1, ix, j]

    @pjit
    def k_rts_sweep(chi, S, ttop, uox, uoy, ufx, ufy, dox, doy, dfx, dfy, s, k0, core, mutop,
                    QU, QD, DU, DD, FO, FI):
        """One spherical ray family (gpu_rt 'rts_sweep'): downward sweep on the down-going half, upward sweep on the
        up-going half; QU/QD = q, DU/DD = dI/ds (s increasing upward); FO/FI = outgoing / incoming I at the top.
        One row (bin, ix) of ray columns per iteration, levels outer and y inner (contiguous); the intensities stay
        in per-row scratch arrays. Levels below the family's turning level k0 are not written (zero weight: the
        heating kernel skips them)."""
        nb, nz, nx, ny = chi.shape
        kt = nz - 1
        for row in prange(nb * nx):
            b = row // nx
            ix = row % nx
            IU = np.empty((nz, ny))          # I on the up-going half
            ID = np.empty((nz, ny))          # I on the down-going half
            ch = np.empty(ny)
            sh = np.empty(ny)
            q = np.empty(ny)
            # downward sweep
            for j in range(ny):
                c_hi = _shs(chi, b, kt, ix, j, dox[kt], doy[kt], dfx[kt], dfy[kt], nx, ny)
                s_hi = _shs(S, b, kt, ix, j, dox[kt], doy[kt], dfx[kt], dfy[kt], nx, ny)
                tt = _shs3(ttop, b, ix, j, dox[kt], doy[kt], dfx[kt], dfy[kt], nx, ny)
                ext = math.exp(-tt / mutop)
                qq = -s_hi * ext
                QD[b, kt, ix, j] = qq
                ID[kt, j] = qq + s_hi
                FI[b, ix, j] = s_hi * (1.0 - ext)
                q[j] = qq
                ch[j] = c_hi
                sh[j] = s_hi
            for k in range(nz - 2, k0 - 1, -1):
                ds = s[k + 1] - s[k]
                for j in range(ny):
                    c_lo = _shs(chi, b, k, ix, j, dox[k], doy[k], dfx[k], dfy[k], nx, ny)
                    s_lo = _shs(S, b, k, ix, j, dox[k], doy[k], dfx[k], dfy[k], nx, ny)
                    e, phi, dtau = _interval(c_lo, ch[j], ds, 1.0)
                    qq = q[j] * e + (sh[j] - s_lo) * phi
                    QD[b, k, ix, j] = qq
                    ID[k, j] = qq + s_lo
                    q[j] = qq
                    ch[j] = c_lo
                    sh[j] = s_lo
            # upward sweep (ch, sh now: previous level on the up-going half)
            for j in range(ny):
                c_prev = _shs(chi, b, k0, ix, j, uox[k0], uoy[k0], ufx[k0], ufy[k0], nx, ny)
                s_prev = _shs(S, b, k0, ix, j, uox[k0], uoy[k0], ufx[k0], ufy[k0], nx, ny)
                if core:
                    c1 = _shs(chi, b, 1, ix, j, uox[1], uoy[1], ufx[1], ufy[1], nx, ny)
                    s1 = _shs(S, b, 1, ix, j, uox[1], uoy[1], ufx[1], ufy[1], nx, ny)
                    e, phi, dtau = _interval(c_prev, c1, s[1] - s[0], 1.0)
                    qq = max(-(s1 - s_prev) / max(dtau, 1.0), -s_prev)   # diffusion at the bottom (rt.py)
                else:
                    qq = ID[k0, j] - s_prev                              # turning point: I_up = I_dn
                QU[b, k0, ix, j] = qq
                IU[k0, j] = qq + s_prev
                q[j] = qq
                ch[j] = c_prev
                sh[j] = s_prev
            for k in range(k0 + 1, nz):
                ds = s[k] - s[k - 1]
                for j in range(ny):
                    c_k = _shs(chi, b, k, ix, j, uox[k], uoy[k], ufx[k], ufy[k], nx, ny)
                    s_k = _shs(S, b, k, ix, j, uox[k], uoy[k], ufx[k], ufy[k], nx, ny)
                    e, phi, dtau = _interval(ch[j], c_k, ds, 1.0)
                    qq = q[j] * e - (s_k - sh[j]) * phi
                    QU[b, k, ix, j] = qq
                    IU[k, j] = qq + s_k
                    q[j] = qq
                    ch[j] = c_k
                    sh[j] = s_k
            for j in range(ny):
                FO[b, ix, j] = q[j] + sh[j]
            _rts_derivative(b, ix, nz, ny, k0, s, IU, ID, DU, DD)

    @pjit
    def k_rts_heat(chi, wJ, QU, QD, DU, DD, xuox, xuoy, xufx, xufy, xdox, xdoy, xdfx, xdfy, w, Q, jms, want_jms):
        """Add one spherical family's heating, both halves back in the box frame (gpu_rt 'rts_heat'); w: (nz,)."""
        nb, nz, nx, ny = chi.shape
        for row in prange(nz * nx):
            k = row // nx
            ix = row % nx
            wf = w[k]
            if wf == 0.0:
                continue
            for j in range(ny):
                qtot = 0.0
                for b in range(nb):
                    js = wf * (_shs(QU, b, k, ix, j, xuox[k], xuoy[k], xufx[k], xufy[k], nx, ny)
                               + _shs(QD, b, k, ix, j, xdox[k], xdoy[k], xdfx[k], xdfy[k], nx, ny))
                    dv = wf * (_shs(DU, b, k, ix, j, xuox[k], xuoy[k], xufx[k], xufy[k], nx, ny)
                               - _shs(DD, b, k, ix, j, xdox[k], xdoy[k], xdfx[k], xdfy[k], nx, ny))
                    wj = wJ[b, k, ix, j]
                    qtot += wj * chi[b, k, ix, j] * js - (1.0 - wj) * dv
                    if want_jms:
                        jms[b, k, ix, j] += js
                Q[k, ix, j] += 4.0 * 3.141592653589793 * qtot

    # ---------------------------------------------------------------- table lookups on the ray (ray_tables.py)
    @njit(cache=True, fastmath=False, error_model="numpy")
    def _ray_lookup(b, t, p, r, lnk, lnB, g):
        """(ln chi_b, ln S_b, chi_b, S_b) at log10 T, log10 P, ln rho (RayTables.ln_chi_S)."""
        nT, nP, nB = lnk.shape[1], lnk.shape[2], lnB.shape[1]
        x = min(max((t - g[0]) * g[1], 0.0), nT - 1.000001)
        y = min(max((p - g[2]) * g[3], 0.0), nP - 1.000001)
        i = int(x)
        j = int(y)
        fx = x - i
        fy = y - j
        lc = ((1.0 - fx) * ((1.0 - fy) * lnk[b, i, j] + fy * lnk[b, i, j + 1])
              + fx * ((1.0 - fy) * lnk[b, i + 1, j] + fy * lnk[b, i + 1, j + 1])) + r
        x = min(max((t - g[4]) * g[5], 0.0), nB - 1.000001)
        i = int(x)
        fx = x - i
        ls = (1.0 - fx) * lnB[b, i] + fx * lnB[b, i + 1]
        return lc, ls, math.exp(lc), math.exp(ls)

    @njit(cache=True, fastmath=False, error_model="numpy")
    def _ray_compose(b, tA, pA, rA, lcA, lsA, cA, sA, tB, pB, rB, lcB, lsB, cB, sB, za, zb, tangent, lnk, lnB, g, nsub, tol):
        """(E, A_up, A_dn, dtau) of the interval from ray point A (lower, path za) to B (upper, path zb)
        (RayTables.compose)."""
        d = max(abs(lcB - lcA), abs(lsB - lsA))
        n = int(min(max(math.ceil(d / tol), 1), nsub))
        h = (zb - za) / n
        E = 1.0
        up = 0.0
        dn = 0.0
        tt = 0.0
        lc0, c0, s0 = lcA, cA, sA
        for i in range(1, n + 1):
            if i < n:
                w = i / n
                if tangent:                                # height ~ s^2 along a ray that turns at s = 0
                    x = za + h * i
                    w = (x * x - za * za) / (zb * zb - za * za)
                lc1, _, c1, s1 = _ray_lookup(b, tA + w * (tB - tA), pA + w * (pB - pA), rA + w * (rB - rA), lnk, lnB, g)
            else:
                lc1, c1, s1 = lcB, cB, sB
            lr = lc1 - lc0
            if abs(lr) < 1.0e-4:
                dt = 0.5 * (c0 + c1) * (1.0 - lr * lr / 12.0) * h
            else:
                dt = (c1 - c0) / lr * h
            if dt > 0.5:                                   # one transcendental call, as in _interval
                e = math.exp(-dt)
                phi = (1.0 - e) / dt
            else:
                em1 = math.expm1(-dt)
                e = 1.0 + em1
                phi = (-em1 / max(dt, 1.0e-300)) if dt > 1.0e-6 else (1.0 - 0.5 * dt)
            a = (s1 - s0) * phi
            up = up * e + a
            dn += a * E
            E *= e
            tt += dt
            lc0, c0, s0 = lc1, c1, s1
        return E, up, dn, tt

    @ijit
    def _ray_row(P, b, k, ix, LT, LP, LR, ox, oy, fx, fy, nx, ny, lnk, lnB, g):
        """Ray points of one row at level k: P[0..6] = log10 T, log10 P, ln rho, ln chi, ln S, chi, S."""
        x0, x1 = _wrap(ix, ox, nx)
        gx = 1.0 - fx
        gy = 1.0 - fy
        for j in range(ny):
            y0, y1 = _wrap(j, oy, ny)
            P[0, j] = gx * (gy * LT[k, x0, y0] + fy * LT[k, x0, y1]) + fx * (gy * LT[k, x1, y0] + fy * LT[k, x1, y1])
            P[1, j] = gx * (gy * LP[k, x0, y0] + fy * LP[k, x0, y1]) + fx * (gy * LP[k, x1, y0] + fy * LP[k, x1, y1])
            P[2, j] = gx * (gy * LR[k, x0, y0] + fy * LR[k, x0, y1]) + fx * (gy * LR[k, x1, y0] + fy * LR[k, x1, y1])
            P[3, j], P[4, j], P[5, j], P[6, j] = _ray_lookup(b, P[0, j], P[1, j], P[2, j], lnk, lnB, g)

    @pjit
    def k_rt_intensity_tab(LT, LP, LR, H, lnk, lnB, g, nsub, tol, ox, oy, fx, fy, mus, hz, out):
        """Emergent intensity of n_mu inclined rays (sum_b max(I_b, 0)) with the gas interpolated to the ray and looked
        up there (gpu_rt 'rt_intensity_tab')."""
        nz, nx, ny = LT.shape
        nb = lnk.shape[0]
        nmu = mus.shape[0]
        for row in prange(nmu * nx):
            mi = row // nx
            ix = row % nx
            m = mus[mi]
            A = np.empty((7, ny))
            B = np.empty((7, ny))
            q = np.empty(ny)
            acc = np.zeros(ny)
            for b in range(nb):
                _ray_row(A, b, 0, ix, LT, LP, LR, ox[mi, 0], oy[mi, 0], fx[mi, 0], fy[mi, 0], nx, ny, lnk, lnB, g)
                for k in range(1, nz):
                    _ray_row(B, b, k, ix, LT, LP, LR, ox[mi, k], oy[mi, k], fx[mi, k], fy[mi, k], nx, ny, lnk, lnB, g)
                    h = hz[k - 1] / m
                    for j in range(ny):
                        E, up, dn, tau = _ray_compose(b, A[0, j], A[1, j], A[2, j], A[3, j], A[4, j], A[5, j], A[6, j],
                                                      B[0, j], B[1, j], B[2, j], B[3, j], B[4, j], B[5, j], B[6, j],
                                                      0.0, h, False, lnk, lnB, g, nsub, tol)
                        if k == 1:
                            q[j] = max(-(B[6, j] - A[6, j]) / max(tau, 1.0), -A[6, j])
                        q[j] = q[j] * E - up
                    for i in range(7):
                        for j in range(ny):
                            A[i, j] = B[i, j]
                kt = nz - 1
                for j in range(ny):
                    tt = A[5, j] * _shs3(H, 0, ix, j, ox[mi, kt], oy[mi, kt], fx[mi, kt], fy[mi, kt], nx, ny)
                    ib = A[6, j] + q[j] * math.exp(-tt / m)
                    if ib > 0.0:
                        acc[j] += ib
            for j in range(ny):
                out[mi, ix, j] = acc[j]

    @pjit
    def k_rt_sweep_tab(LT, LP, LR, H, lnk, lnB, g, nsub, tol, ox, oy, fx, fy, m, hz, qs, qd, fluxb):
        """k_rt_sweep with the gas interpolated to the ray and looked up there (gpu_rt 'rt_sweep_tab')."""
        nb, nz, nx, ny = qs.shape
        for row in prange(nb * nx):
            b = row // nx
            ix = row % nx
            QU = np.empty((nz, ny))
            EE = np.empty((nz, ny))
            AB = np.empty((nz, ny))
            A = np.empty((7, ny))
            B = np.empty((7, ny))
            q = np.empty(ny)
            tv = np.empty(ny)
            st = np.empty(ny)
            _ray_row(A, b, 0, ix, LT, LP, LR, ox[0], oy[0], fx[0], fy[0], nx, ny, lnk, lnB, g)
            for k in range(1, nz):
                _ray_row(B, b, k, ix, LT, LP, LR, ox[k], oy[k], fx[k], fy[k], nx, ny, lnk, lnB, g)
                h = hz[k - 1] / m
                for j in range(ny):
                    E, up, dn, tau = _ray_compose(b, A[0, j], A[1, j], A[2, j], A[3, j], A[4, j], A[5, j], A[6, j],
                                                  B[0, j], B[1, j], B[2, j], B[3, j], B[4, j], B[5, j], B[6, j],
                                                  0.0, h, False, lnk, lnB, g, nsub, tol)
                    if k == 1:
                        q[j] = max(-(B[6, j] - A[6, j]) / max(tau, 1.0), -A[6, j])     # bottom (rt.py)
                        QU[0, j] = q[j]
                    EE[k - 1, j] = E
                    AB[k - 1, j] = dn
                    q[j] = q[j] * E - up
                    QU[k, j] = q[j]
                for i in range(7):
                    for j in range(ny):
                        A[i, j] = B[i, j]
            kt = nz - 1
            for j in range(ny):
                st[j] = A[6, j]
                tv[j] = A[5, j] * _shs3(H, 0, ix, j, ox[kt], oy[kt], fx[kt], fy[kt], nx, ny)
            _rt_sweep_finish(b, ix, nz, ny, m, hz, q, st, tv, QU, EE, AB, qs, qd, fluxb)

    @pjit
    def k_rts_sweep_tab(LT, LP, LR, H, lnk, lnB, g, nsub, tol, uox, uoy, ufx, ufy, dox, doy, dfx, dfy, s, k0, core, mutop,
                        QU, QD, DU, DD, FO, FI):
        """k_rts_sweep with the gas interpolated to the ray and looked up there (gpu_rt 'rts_sweep_tab')."""
        nb, nz, nx, ny = QU.shape
        kt = nz - 1
        tangent = not core
        for row in prange(nb * nx):
            b = row // nx
            ix = row % nx
            IU = np.empty((nz, ny))
            ID = np.empty((nz, ny))
            A = np.empty((7, ny))
            B = np.empty((7, ny))
            q = np.empty(ny)
            # downward sweep (B: upper, A: lower point)
            _ray_row(B, b, kt, ix, LT, LP, LR, dox[kt], doy[kt], dfx[kt], dfy[kt], nx, ny, lnk, lnB, g)
            for j in range(ny):
                ext = math.exp(-B[5, j] * _shs3(H, 0, ix, j, dox[kt], doy[kt], dfx[kt], dfy[kt], nx, ny) / mutop)
                q[j] = -B[6, j] * ext
                QD[b, kt, ix, j] = q[j]
                ID[kt, j] = q[j] + B[6, j]
                FI[b, ix, j] = B[6, j] * (1.0 - ext)
            for k in range(nz - 2, k0 - 1, -1):
                _ray_row(A, b, k, ix, LT, LP, LR, dox[k], doy[k], dfx[k], dfy[k], nx, ny, lnk, lnB, g)
                for j in range(ny):
                    E, up, dn, tau = _ray_compose(b, A[0, j], A[1, j], A[2, j], A[3, j], A[4, j], A[5, j], A[6, j],
                                                  B[0, j], B[1, j], B[2, j], B[3, j], B[4, j], B[5, j], B[6, j],
                                                  s[k], s[k + 1], tangent, lnk, lnB, g, nsub, tol)
                    q[j] = q[j] * E + dn
                    QD[b, k, ix, j] = q[j]
                    ID[k, j] = q[j] + A[6, j]
                for i in range(7):
                    for j in range(ny):
                        B[i, j] = A[i, j]
            # upward sweep (A: lower, B: upper point)
            _ray_row(A, b, k0, ix, LT, LP, LR, uox[k0], uoy[k0], ufx[k0], ufy[k0], nx, ny, lnk, lnB, g)
            if tangent:
                for j in range(ny):
                    q[j] = ID[k0, j] - A[6, j]                       # turning point: I_up = I_dn
            for k in range(k0 + 1, nz):
                _ray_row(B, b, k, ix, LT, LP, LR, uox[k], uoy[k], ufx[k], ufy[k], nx, ny, lnk, lnB, g)
                for j in range(ny):
                    E, up, dn, tau = _ray_compose(b, A[0, j], A[1, j], A[2, j], A[3, j], A[4, j], A[5, j], A[6, j],
                                                  B[0, j], B[1, j], B[2, j], B[3, j], B[4, j], B[5, j], B[6, j],
                                                  s[k - 1], s[k], tangent, lnk, lnB, g, nsub, tol)
                    if k == k0 + 1:
                        if core:
                            q[j] = max(-(B[6, j] - A[6, j]) / max(tau, 1.0), -A[6, j])     # bottom (rt.py)
                        QU[b, k0, ix, j] = q[j]
                        IU[k0, j] = q[j] + A[6, j]
                    q[j] = q[j] * E - up
                    QU[b, k, ix, j] = q[j]
                    IU[k, j] = q[j] + B[6, j]
                for i in range(7):
                    for j in range(ny):
                        A[i, j] = B[i, j]
            for j in range(ny):
                FO[b, ix, j] = q[j] + A[6, j]
            _rts_derivative(b, ix, nz, ny, k0, s, IU, ID, DU, DD)

    @pjit
    def k_rts_flux(FO, FI, xuox, xuoy, xufx, xufy, xdox, xdoy, xdfx, xdfy, wmt, flux):
        """flux += wmt (un-sheared sum_b FO - un-sheared sum_b FI) at the top level (scalar offsets)."""
        nb, nx, ny = FO.shape
        for ix in prange(nx):
            for j in range(ny):
                xo0 = (ix + xuox) % nx
                yo0 = (j + xuoy) % ny
                xo1 = (xo0 + 1) % nx
                yo1 = (yo0 + 1) % ny
                xi0 = (ix + xdox) % nx
                yi0 = (j + xdoy) % ny
                xi1 = (xi0 + 1) % nx
                yi1 = (yi0 + 1) % ny
                fo = 0.0
                fi = 0.0
                for b in range(nb):
                    fo += ((1.0 - xufx) * ((1.0 - xufy) * FO[b, xo0, yo0] + xufy * FO[b, xo0, yo1])
                           + xufx * ((1.0 - xufy) * FO[b, xo1, yo0] + xufy * FO[b, xo1, yo1]))
                    fi += ((1.0 - xdfx) * ((1.0 - xdfy) * FI[b, xi0, yi0] + xdfy * FI[b, xi0, yi1])
                           + xdfx * ((1.0 - xdfy) * FI[b, xi1, yi0] + xdfy * FI[b, xi1, yi1]))
                flux[ix, j] += wmt * (fo - fi)


# ====================================================================== host-side wrappers
def eos_lookup(table, rho, e):
    """(T, P, Gamma_1) of the EOS table at (rho, e) (any equal shapes after broadcasting)."""
    rho, e = np.broadcast_arrays(np.asarray(rho, dtype=np.float64), np.asarray(e, dtype=np.float64))
    shape = rho.shape
    r, ee = _flat(rho), _flat(e)
    T, P, G = np.empty(r.size), np.empty(r.size), np.empty(r.size)
    lr, le = table.lrho, table.le
    k_eos_lookup(r, ee, _flat(table.T), _flat(table.logP), _flat(table.gamma1), float(lr[0]),
                 1.0 / float(lr[1] - lr[0]), float(le[0]), 1.0 / float(le[1] - le[0]), float(table.e_off),
                 int(len(lr)), int(len(le)), T, P, G)
    return T.reshape(shape), P.reshape(shape), G.reshape(shape)


def kappa_lookup(opa, T, P):
    T, P = np.broadcast_arrays(np.asarray(T, dtype=np.float64), np.asarray(P, dtype=np.float64))
    shape = T.shape
    tab = np.ascontiguousarray(opa.ln_kappa, dtype=np.float64)
    out = np.empty((tab.shape[0], T.size))
    k_kappa(_flat(T), _flat(P), tab, float(opa.lT[0]), 1.0 / float(opa.lT[1] - opa.lT[0]),
            float(opa.lP[0]), 1.0 / float(opa.lP[1] - opa.lP[0]), out)
    return out.reshape((tab.shape[0],) + shape)


def planck_lookup(opa, T):
    T = np.asarray(T, dtype=np.float64)
    tab = np.ascontiguousarray(opa.ln_B, dtype=np.float64)
    out = np.empty((tab.shape[0], T.size))
    k_planck(_flat(T), tab, float(opa.lT_B[0]), 1.0 / float(opa.lT_B[1] - opa.lT_B[0]), out)
    return out.reshape((tab.shape[0],) + T.shape)


def radiative_lambda_sum(opa, chi, S, T, dz, dx, dy):
    """As gpu_ops.radiative_lambda_sum: chi, S (n_bin, nz, nx, ny); T (nz, nx, ny); dz cell heights (nz,)."""
    T = np.ascontiguousarray(T, dtype=np.float64)
    nb = int(chi.shape[0])
    chi2 = np.ascontiguousarray(chi, dtype=np.float64).reshape(nb, -1)
    S2 = np.ascontiguousarray(S, dtype=np.float64).reshape(nb, -1)
    out = np.empty(T.size)
    k_radlam(T.reshape(-1), chi2, S2, _flat(dz), np.ascontiguousarray(opa.ln_B, dtype=np.float64),
             float(opa.lT_B[0]), 1.0 / float(opa.lT_B[1] - opa.lT_B[0]), int(T.shape[-1] * T.shape[-2]),
             1.0 / (dx * dx) + 1.0 / (dy * dy), out)
    return out.reshape(T.shape)


def _eos_args(eos):
    lr, le = eos.lrho, eos.le
    tabs = (_flat(eos.logP), _flat(eos.gamma1))
    return tabs, (float(lr[0]), 1.0 / float(lr[1] - lr[0]), float(le[0]), 1.0 / float(le[1] - le[0]),
                  float(eos.e_off), int(len(lr)), int(len(le)))


class CpuHydroGlobal:
    """Work arrays and kernel calls of HydroGlobal.step with scheme = "weno5" on the CPU (hydro_global_weno.py; same
    stages as gpu_hydro_global.FusedGlobalWeno)."""

    def __init__(self, hydro):
        from .hydro_global_weno import RK3, STAGE_WEIGHT

        h = hydro
        self.h = h
        self.rk = tuple(zip(RK3, STAGE_WEIGHT))
        M, N = h.M, h.N
        self.W = np.empty((6, M ** 3))
        self.C2 = np.empty(M ** 3)
        self.F = np.empty((5, (N + 1) * N * N))
        self.D = np.empty((6, N ** 3))
        self.U0 = np.empty((5, N ** 3))
        self.lr0, self.P0c, self.P0F = _flat(h.ln_rho0), _flat(h.P0c), [_flat(a) for a in h.P0F]
        bz = np.zeros((M, M, M), dtype=np.uint8)
        bz[1:M - 1, 1:M - 1, 1:M - 1] = h.bgz
        self.bgz = bz.reshape(-1)
        (self.tlP, self.tG), self.ea = _eos_args(h.eos)

    def step(self, dt, Q_rad):
        """The three stages on the state of the solver (in place), density floor included."""
        h, N, M = self.h, self.h.N, self.h.M
        U = tuple(a.reshape(-1) for a in (h.rho, h.mx, h.my, h.mz, h.E))
        G, Q = [_flat(g) for g in h.G], _flat(Q_rad)
        s = h.interior
        for n, a in enumerate((h.rho, h.mx, h.my, h.mz, h.E)):
            self.U0[n] = a[s].reshape(-1)
        ef = float(h.e_floor)
        for (c0, c1), w in self.rk:
            k_gw_prim(*U, self.lr0, self.W, self.C2, float(h.rho_floor), ef, M, self.tlP, self.tG, *self.ea)
            for a in range(3):
                k_gw_flux(self.W, self.C2, self.P0c, self.bgz, self.P0F[a], self.F, ef, a, N)
                k_gw_div(self.F, G[a], self.D, float(h.dx), a, N)
            k_gw_update(*U, self.U0, self.D, self.W, G[0], G[1], G[2], Q, float(dt), float(c0), float(c1), N)
            h._apply_density_floor(w)


class CpuHydro:
    """Work arrays and kernel calls of Hydro3D.step on the CPU (closed or open bottom), MUSCL-Hancock or WENO5-Z."""

    def __init__(self, hydro):
        from .hydro_weno import RK3

        h = hydro
        self.h = h
        self.rk = RK3
        self.N = h.nz + 2 * NG
        self.ntot = self.N * h.nx * h.ny
        self.W = np.empty((6, self.ntot))
        self.C2 = np.empty(self.ntot)
        self.g = np.ascontiguousarray(h.g_np, dtype=np.float64)
        self.dz = np.ascontiguousarray(h.dz_np, dtype=np.float64)
        self.hz = np.ascontiguousarray(0.5 * (h.dz_np[1:] + h.dz_np[:-1]), dtype=np.float64)
        (self.tlP, self.tG), self.ea = _eos_args(h.eos)
        if h.bottom == "open":
            from .hydro import OPEN_INFLOW_DAMP
            has_ad = h.ad_lr is not None
            self.MF = np.empty(h.nx * h.ny)
            self.ob_args = (np.asarray(h.P_bot, dtype=np.float64), np.ascontiguousarray(h.e_in, dtype=np.float64),
                            np.ascontiguousarray(h.ad_lr if has_ad else np.zeros(1), dtype=np.float64),
                            np.ascontiguousarray(h.ad_e if has_ad else np.zeros(1), dtype=np.float64),
                            int(len(h.ad_lr)) if has_ad else 0)
            self.ob_damp = float(OPEN_INFLOW_DAMP)
        if h.scheme == "weno5":
            self.FX = np.zeros((5, self.ntot))
            self.FY = np.zeros((5, self.ntot))
            self.FZ = np.zeros((5, self.ntot))
            self.U0 = np.empty((5, h.nz * h.nx * h.ny))
        else:
            self.WH = np.empty((6, self.ntot))
            self.DX = np.empty((6, self.ntot))
            self.DY = np.empty((6, self.ntot))
            self.DZ = np.empty((6, self.ntot))
            self.C = np.empty(self.ntot)

    def _cons(self):
        h = self.h
        return tuple(a.reshape(-1) for a in (h.rho, h.mx, h.my, h.mz, h.E))

    def _prims(self):
        h = self.h
        rho, mx, my, mz, E = self._cons()
        k_prim(rho, mx, my, mz, E, self.W, float(h.e_floor))
        k_ghost(self.W, self.g, self.dz, h.nz, h.nx, h.ny, self.tlP, self.tG, *self.ea)
        if h.bottom == "open":                  # open bottom (= hydro.open_bottom_ghosts, gpu_hydro 'hyd_open_bottom')
            k_open_flux(self.W, self.MF, self.ob_damp, h.nx, h.ny)
            k_open_bottom(self.W, self.MF, float(np.sum(np.maximum(self.MF, 0.0))), float(-np.sum(np.minimum(self.MF, 0.0))),
                          *self.ob_args, h.nx, h.ny, self.tlP, self.tG, *self.ea)
        k_eos_pc2(self.W, self.C2, self.tlP, self.tG, *self.ea)

    def step(self, dt, Q_rad):
        h = self.h
        for a in (h.rho, h.mx, h.my, h.mz, h.E):
            if not a.flags.c_contiguous:
                raise ValueError("Hydro3D state arrays must be C-contiguous")
        Q = _flat(Q_rad)
        rho, mx, my, mz, E = self._cons()
        dt = float(dt)
        if h.scheme == "weno5":
            k_copy_interior(rho, mx, my, mz, E, self.U0, NG * h.nx * h.ny)
            ef = float(h.e_floor)
            for c0, c1 in self.rk:
                self._prims()
                k_w5_flux_xy(self.W, self.C2, self.FX, ef, 0, h.nz, h.nx, h.ny)
                k_w5_flux_xy(self.W, self.C2, self.FY, ef, 1, h.nz, h.nx, h.ny)
                k_w5_flux_z(self.W, self.C2, self.g, self.dz, self.FZ, ef, h.nz, h.nx, h.ny, h.bottom == "closed",
                            *h.weno_z_coef(host=True))
                k_w5_update(rho, mx, my, mz, E, self.U0, self.FX, self.FY, self.FZ, self.W, self.g, self.dz, Q,
                            float(h.dx), float(h.dy), dt, float(c0), float(c1), h.nz, h.nx, h.ny)
        else:
            self._prims()
            k_muscl_predict(self.W, self.C2, self.g, self.dz, self.hz, self.WH, self.DX, self.DY, self.DZ, self.C,
                            float(h.dx), float(h.dy), dt, self.N, h.nx, h.ny)
            k_muscl_update(rho, mx, my, mz, E, self.WH, self.DX, self.DY, self.DZ, self.C, self.g, self.dz, Q,
                           float(h.dx), float(h.dy), dt, h.nz, h.nx, h.ny, h.bottom == "closed")


def hydro_primitives(h, reuse=False):
    """Hydro3D.primitives on the CPU cores: (rho, vx, vy, vz, e, P, T, Gamma_1), each (N, nx, ny). reuse = True:
    write into arrays kept on h (overwritten by the next reuse call; for the main loop, which is done with them by
    then) instead of 8 new arrays per step."""
    shape = h.rho.shape
    n = h.rho.size
    buf = getattr(h, "_prim_buf", None) if reuse else None
    if reuse and (buf is None or buf[0].size != n):
        buf = [np.empty(n) for _ in range(8)]
        h._prim_buf = buf
    out = buf if reuse else [np.empty(n) for _ in range(8)]   # rho, vx, vy, vz, e, P, T, g1
    eos = h.eos
    lr, le = eos.lrho, eos.le
    k_primitives(h.rho.reshape(-1), h.mx.reshape(-1), h.my.reshape(-1), h.mz.reshape(-1), h.E.reshape(-1),
                 float(h.e_floor), _flat(eos.T), _flat(eos.logP), _flat(eos.gamma1), float(lr[0]),
                 1.0 / float(lr[1] - lr[0]), float(le[0]), 1.0 / float(le[1] - le[0]), float(eos.e_off),
                 int(len(lr)), int(len(le)), *out)
    return tuple(a.reshape(shape) for a in out)


class RadiationCPU:
    """Per-step radiation inputs of run.py on the CPU cores, in arrays kept between steps (chi and S of the last
    call are overwritten by the next one)."""

    def __init__(self, opa, eos, dz, dx, dy):
        self.opa, self.eos = opa, eos
        self.dz = np.ascontiguousarray(dz, dtype=np.float64).reshape(-1)
        self.cxy = 1.0 / (dx * dx) + 1.0 / (dy * dy)
        self.ktab = np.ascontiguousarray(opa.ln_kappa, dtype=np.float64)
        self.Btab = np.ascontiguousarray(opa.ln_B, dtype=np.float64)
        self.chi = self.S = self.lam = None

    def chi_S(self, rho, T, P):
        """chi = rho kappa_b (n_bin, *T.shape) and S = B_b(T)."""
        opa = self.opa
        nb = self.ktab.shape[0]
        shape = (nb,) + tuple(T.shape)
        if self.chi is None or self.chi.shape != shape:
            self.chi, self.S = np.empty(shape), np.empty(shape)
        k_chi_S(_flat(rho), _flat(T), _flat(P), self.ktab, float(opa.lT[0]), 1.0 / float(opa.lT[1] - opa.lT[0]),
                float(opa.lP[0]), 1.0 / float(opa.lP[1] - opa.lP[0]), self.Btab, float(opa.lT_B[0]),
                1.0 / float(opa.lT_B[1] - opa.lT_B[0]), self.chi.reshape(nb, -1), self.S.reshape(nb, -1))
        return self.chi, self.S

    def lam_rate(self, chi, S, T, rho, e):
        """4 pi sum_b k_b dB_b/dT / (rho c_v) (the implicit relaxation rate of run.py; k_b: _radlam_col)."""
        opa, eos = self.opa, self.eos
        if self.lam is None or self.lam.shape != T.shape:
            self.lam = np.empty(T.shape)
        nb = chi.shape[0]
        lr, le = eos.lrho, eos.le
        k_lambda(_flat(T), chi.reshape(nb, -1), S.reshape(nb, -1), self.dz, self.Btab, float(opa.lT_B[0]),
                 1.0 / float(opa.lT_B[1] - opa.lT_B[0]), int(T.shape[-1] * T.shape[-2]), self.cxy, _flat(rho), _flat(e),
                 _flat(eos.T), float(lr[0]), 1.0 / float(lr[1] - lr[0]), float(le[0]), 1.0 / float(le[1] - le[0]),
                 float(eos.e_off), int(len(lr)), int(len(le)), self.lam.reshape(-1))
        return self.lam


def step_diagnostics(rho, vx, vy, vz, T, E_int, dz, T_lo, T_hi):
    """(sum dm v^2, sum dm, cells at the table edges, all E finite) over the interior (arrays (nz, nx, ny))."""
    nz = T.shape[0]
    out = np.empty((nz, 4))
    k_step_diag(_flat(rho), _flat(vx), _flat(vy), _flat(vz), _flat(T), _flat(E_int),
                np.ascontiguousarray(dz, dtype=np.float64).reshape(-1), float(T_lo), float(T_hi), nz,
                int(T.shape[1] * T.shape[2]), out)
    tot = out.sum(axis=0)
    return float(tot[0]), float(tot[1]), float(tot[2]), tot[3] == 0.0


def effective_heating(Q, lam, T, dt, T_floor, T_ceil):
    """Q / (1 + dt lam) with the table-edge safety, in place in Q (returned)."""
    k_q_eff(Q.reshape(-1), _flat(lam), _flat(T), float(dt), float(T_floor), float(T_ceil))
    return Q


def hydro_max_rate(h, prims):
    """Hydro3D.max_rate on the CPU cores (0-d array)."""
    rho, vx, vy, vz, e, P, T, g1 = prims
    if rho.shape[0] != h.nz + 2 * NG:
        return None
    rowmax = np.empty(h.nz * h.nx)
    k_max_rate(_flat(rho), _flat(vx), _flat(vy), _flat(vz), _flat(P), _flat(g1),
               np.ascontiguousarray(h.dz_np, dtype=np.float64), float(h.dx), float(h.dy), NG, h.nz, h.nx, h.ny,
               rowmax)
    return np.asarray(np.max(rowmax))


def hydro_temperature_floor(h):
    """Hydro3D.apply_temperature_floor on the CPU cores; returns the added energy [erg/cm^2] (0-d array) and adds
    the floor's mass to h.floor_mass_added."""
    mass = np.empty(h.nz)
    energy = np.empty(h.nz)
    dzi = np.ascontiguousarray(h.dz_np[NG:NG + h.nz], dtype=np.float64)
    k_temperature_floor(h.rho.reshape(-1), h.mx.reshape(-1), h.my.reshape(-1), h.mz.reshape(-1), h.E.reshape(-1),
                        dzi, np.ascontiguousarray(h.floor_lr, dtype=np.float64),
                        np.ascontiguousarray(h.floor_e, dtype=np.float64), NG, h.nz, h.nx * h.ny, mass, energy)
    h.floor_mass_added = h.floor_mass_added + np.sum(mass)
    return np.asarray(np.sum(energy))


def hydro_relax_bottom(h, dt):
    w = np.ascontiguousarray(np.asarray(h.relax_w).reshape(-1), dtype=np.float64)
    if h.ad_lr is not None:
        adl = np.ascontiguousarray(h.ad_lr, dtype=np.float64)
        ade = np.ascontiguousarray(h.ad_e, dtype=np.float64)
        er = np.zeros(1)
    else:
        adl = ade = np.zeros(2)
        er = np.ascontiguousarray(np.asarray(h.e_relax).reshape(-1), dtype=np.float64)
    k_relax_bottom(h.rho.reshape(-1), h.mx.reshape(-1), h.my.reshape(-1), h.mz.reshape(-1), h.E.reshape(-1), w,
                   float(dt) / h.relax_time, adl, ade, er, h.ad_lr is not None, NG, h.nz, h.nx * h.ny)


def hydro_damp_radial(h, dt):
    k_damp_radial(h.rho.reshape(-1), h.mz.reshape(-1), h.E.reshape(-1), min(float(dt) / h.tau_damp, 1.0), NG, h.nz,
                  h.nx * h.ny)


def _shift_parts(sx, sy, nx, ny):
    """Integer offsets (wrapped into [0, n), as the kernels expect) and fractions of a per-level shift."""
    ox, oy = np.floor(sx), np.floor(sy)
    return (np.ascontiguousarray(ox.astype(np.int64) % nx), np.ascontiguousarray(oy.astype(np.int64) % ny),
            np.ascontiguousarray(sx - ox, dtype=np.float64), np.ascontiguousarray(sy - oy, dtype=np.float64))


def oblique_intensities(chi, S, tau_top, z: np.ndarray, dx: float, dy: float,
                        mus: np.ndarray, phi: float = 0.35, ray=None) -> np.ndarray:
    """Bolometric emergent intensity (n_mu, nx, ny) for inclined rays on the CPU cores (Numba). ray: RayTables with the
    state of the gas (lookups on the ray); None = chi, S interpolated in the logarithm."""
    chi_c = np.ascontiguousarray(chi, dtype=np.float64)
    S_c = np.ascontiguousarray(S, dtype=np.float64)
    tt_c = np.ascontiguousarray(tau_top, dtype=np.float64)
    _, nz, nx, ny = chi_c.shape
    mus_a = np.ascontiguousarray(mus, dtype=np.float64)
    nmu = len(mus_a)
    if nmu == 0:
        return np.empty((0, nx, ny), dtype=np.float64)

    zz = np.asarray(z, dtype=np.float64)
    zc = zz - min(max(0.0, float(zz[0])), float(zz[-1]))     # pixel = where the ray crosses z = 0 (the surface)
    hz = np.ascontiguousarray(np.diff(zz), dtype=np.float64)
    ox = np.empty((nmu, nz), dtype=np.int64)
    oy = np.empty((nmu, nz), dtype=np.int64)
    fx = np.empty((nmu, nz), dtype=np.float64)
    fy = np.empty((nmu, nz), dtype=np.float64)
    cphi, sphi = math.cos(phi), math.sin(phi)
    for mi, m in enumerate(mus_a):
        mf = float(m)
        tan_t = math.sqrt(max(1.0 - mf * mf, 0.0)) / mf
        sx = zc * tan_t * cphi / dx
        sy = zc * tan_t * sphi / dy
        ox[mi], oy[mi], fx[mi], fy[mi] = _shift_parts(sx, sy, nx, ny)

    out = np.empty((nmu, nx, ny), dtype=np.float64)
    if ray is not None:
        k_rt_intensity_tab(ray.LT, ray.LP, ray.LR, ray.H[None], ray.lnk, ray.lnB, ray.g, int(ray.substeps),
                           float(ray.tol), ox, oy, fx, fy, mus_a, hz, out)
    else:
        k_rt_oblique_intensity(chi_c, S_c, tt_c[:, None], ox, oy, fx, fy, mus_a, hz, out)
    return out


def synth_diagnostic_lines(B, cc, eb, vw, vz, dz: np.ndarray, v_grid: np.ndarray,
                           s_weak: float = 3.5, s_strong: float = 35.0):
    """Synthesize weak + strong LTE diagnostic lines and continuum on CPU cores (Numba)."""
    B_c = np.ascontiguousarray(B, dtype=np.float64)
    cc_c = np.ascontiguousarray(cc, dtype=np.float64)
    eb_c = np.ascontiguousarray(eb, dtype=np.float64)
    vw_c = np.ascontiguousarray(vw, dtype=np.float64)
    vz_c = np.ascontiguousarray(vz, dtype=np.float64)
    dz_c = np.ascontiguousarray(dz, dtype=np.float64)
    vg_c = np.ascontiguousarray(v_grid, dtype=np.float64)
    _, nx, ny = B_c.shape
    nv = len(vg_c)
    I_weak = np.empty((nv, nx, ny), dtype=np.float64)
    I_strong = np.empty((nv, nx, ny), dtype=np.float64)
    I_c = np.empty((nx, ny), dtype=np.float64)
    k_synth_lines(B_c, cc_c, eb_c, vw_c, vz_c, dz_c, vg_c, float(s_weak), float(s_strong),
                  I_weak, I_strong, I_c)
    return I_weak, I_strong, I_c


def mono_intensities(T, chi0, H_top, dz: np.ndarray, hnu_k: np.ndarray, b_pref: np.ndarray,
                     op_fac: np.ndarray, nsub: int = 4):
    """Multi-wavelength vertical intensities (nlam, nx, ny) and mean contribution functions (nlam, nz) on CPU cores."""
    T_c = np.ascontiguousarray(T, dtype=np.float64)
    c0_c = np.ascontiguousarray(chi0, dtype=np.float64)
    Ht_c = np.ascontiguousarray(H_top, dtype=np.float64)
    dz_c = np.ascontiguousarray(dz, dtype=np.float64)
    hnk_c = np.ascontiguousarray(hnu_k, dtype=np.float64)
    bp_c = np.ascontiguousarray(b_pref, dtype=np.float64)
    of_c = np.ascontiguousarray(op_fac, dtype=np.float64)
    nz, nx, ny = T_c.shape
    nlam = len(hnk_c)
    I_out = np.empty((nlam, nx, ny), dtype=np.float64)
    cf_rows = np.zeros((nlam, nx, nz), dtype=np.float64)
    k_mono_intensities(T_c, c0_c, Ht_c, dz_c, hnk_c, bp_c, of_c, max(int(nsub), 1), I_out, cf_rows)
    return I_out, np.sum(cf_rows, axis=1) / float(nx * ny)


def raycast_volume(vol_a: np.ndarray, vol_b: np.ndarray, mode_int: int, z0_frac: float,
                   W: int, H: int, n_steps: int, right: np.ndarray, up: np.ndarray, fwd: np.ndarray,
                   aspect: np.ndarray, u0: float, du: float, v0: float, dv: float,
                   bg_rgb: tuple) -> np.ndarray:
    """Fast compiled trilinear volume ray-caster (Numba @njit with early ray termination)."""
    va = np.ascontiguousarray(vol_a, dtype=np.float32)
    vb = np.ascontiguousarray(vol_b, dtype=np.float32)
    out = np.empty((int(H), int(W), 3), dtype=np.float32)
    k_raycast_volume(va, vb, int(mode_int), float(z0_frac), int(n_steps),
                     np.ascontiguousarray(right, dtype=np.float64),
                     np.ascontiguousarray(up, dtype=np.float64),
                     np.ascontiguousarray(fwd, dtype=np.float64),
                     np.ascontiguousarray(aspect, dtype=np.float64),
                     float(u0), float(du), float(v0), float(dv),
                     float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2]), out)
    return out


def raycast_isotherms(vol_lnT: np.ndarray, iso_vals: np.ndarray, col_rgb: np.ndarray, alphas: np.ndarray,
                      W: int, H: int, n_steps: int, right: np.ndarray, up: np.ndarray, fwd: np.ndarray,
                      aspect: np.ndarray, u0: float, du: float, v0: float, dv: float,
                      bg_rgb: tuple) -> np.ndarray:
    """Fast compiled trilinear isosurface ray-caster (Numba @njit with early ray termination)."""
    vt = np.ascontiguousarray(vol_lnT, dtype=np.float32)
    iv = np.ascontiguousarray(iso_vals, dtype=np.float32)
    cr = np.ascontiguousarray(col_rgb, dtype=np.float32)
    al = np.ascontiguousarray(alphas, dtype=np.float32)
    out = np.empty((int(H), int(W), 3), dtype=np.float32)
    k_raycast_isotherms(vt, iv, cr, al, int(n_steps),
                        np.ascontiguousarray(right, dtype=np.float64),
                        np.ascontiguousarray(up, dtype=np.float64),
                        np.ascontiguousarray(fwd, dtype=np.float64),
                        np.ascontiguousarray(aspect, dtype=np.float64),
                        float(u0), float(du), float(v0), float(dv),
                        float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2]), out)
    return out


class CpuRT:
    """RadiativeTransfer3D.solve on the CPU for a box in a star: plane-parallel (rt.py) or spherical
    (rt_spherical.py) rays. Ray families are processed one at a time (work arrays of n_bin x cells each); the
    heating, J - S and the emergent flux are accumulated family by family, as on the GPU."""

    def __init__(self, rt):
        self.rt = rt
        self.sph = rt._sph
        self.hz = np.ascontiguousarray(np.asarray(rt.hz).reshape(-1), dtype=np.float64)
        self.z2 = np.ascontiguousarray(np.asarray(rt.z2).reshape(-1), dtype=np.float64) if rt.nz > 2 else np.zeros(1)
        self.bufs = None
        nx, ny = rt.nx, rt.ny
        if self.sph is None:
            self.fam = []
            for f in range(rt.n_fam):
                sx, sy = rt._shifts[f]
                self.fam.append((_shift_parts(sx, sy, nx, ny), _shift_parts(-sx, -sy, nx, ny), float(rt.mu[f]),
                                 float(rt.w[f])))
        else:
            R = self.sph.rays
            self.fam = []
            for f in range(self.sph.n_fam):
                gu = _shift_parts(R["sxu"][f], R["syu"][f], nx, ny)
                gd = _shift_parts(R["sxd"][f], R["syd"][f], nx, ny)
                xu = _shift_parts(-R["sxu"][f], -R["syu"][f], nx, ny)
                xd = _shift_parts(-R["sxd"][f], -R["syd"][f], nx, ny)
                self.fam.append(dict(gu=gu, gd=gd, xu=xu, xd=xd, s=np.ascontiguousarray(R["s"][f], dtype=np.float64),
                                     k0=int(R["k0"][f]), core=bool(R["core"][f]), mu_top=float(R["mu_top"][f]),
                                     w=np.ascontiguousarray(R["w"][f], dtype=np.float64),
                                     wmt=float(4.0 * math.pi * R["w"][f][-1] * R["mu_top"][f])))

    def _work(self, shape, n):
        if self.bufs is None or self.bufs[0] != (shape, n):
            self.bufs = ((shape, n), [np.empty(shape) for _ in range(n)])
        return self.bufs[1]

    def solve(self, chi, S, tau_top_vert, want_jms=True, ray=None):
        """ray: ray_tables.RayTables with the state of the gas (lookups on the ray); None = chi, S interpolated."""
        rt = self.rt
        tab = None if ray is None else (ray.LT, ray.LP, ray.LR, ray.H[None], ray.lnk, ray.lnB, ray.g, int(ray.substeps),
                                        float(ray.tol))
        chi = np.ascontiguousarray(chi, dtype=np.float64)
        S = np.ascontiguousarray(S, dtype=np.float64)
        ttop = np.ascontiguousarray(tau_top_vert, dtype=np.float64)
        nb, nz, nx, ny = chi.shape
        tau_blend = float(self.sph.tau_blend if self.sph is not None else rt.tau_blend)
        if self.sph is None:
            qs, qd, wJ = self._work(chi.shape, 3)
        else:
            QU, QD, DU, DD, wJ = self._work(chi.shape, 5)
        k_rt_tau_wj(chi, ttop, self.hz, tau_blend, wJ)
        Q = np.zeros((nz, nx, ny))
        flux = np.zeros((nx, ny))
        jms = np.zeros_like(chi) if want_jms else np.zeros((1, 1, 1, 1))
        kt = nz - 1
        if self.sph is None:
            fluxb = np.empty((nb, nx, ny))
            for (g, u, mu, w) in self.fam:
                if tab is not None:
                    k_rt_sweep_tab(*tab, g[0], g[1], g[2], g[3], mu, self.hz, qs, qd, fluxb)
                else:
                    k_rt_sweep(chi, S, ttop, g[0], g[1], g[2], g[3], mu, self.hz, self.z2, qs, qd, fluxb)
                k_rt_heat(chi, wJ, qs, qd, u[0], u[1], u[2], u[3], w, w * mu, Q, jms, bool(want_jms))
                k_rt_flux(fluxb, int(u[0][kt]), int(u[1][kt]), float(u[2][kt]), float(u[3][kt]), w, flux)
        else:
            FO = np.empty((nb, nx, ny))
            FI = np.empty((nb, nx, ny))
            for F in self.fam:
                gu, gd, xu, xd = F["gu"], F["gd"], F["xu"], F["xd"]
                if tab is not None:
                    k_rts_sweep_tab(*tab, gu[0], gu[1], gu[2], gu[3], gd[0], gd[1], gd[2], gd[3], F["s"], F["k0"],
                                    F["core"], F["mu_top"], QU, QD, DU, DD, FO, FI)
                else:
                    k_rts_sweep(chi, S, ttop, gu[0], gu[1], gu[2], gu[3], gd[0], gd[1], gd[2], gd[3], F["s"], F["k0"],
                                F["core"], F["mu_top"], QU, QD, DU, DD, FO, FI)
                k_rts_heat(chi, wJ, QU, QD, DU, DD, xu[0], xu[1], xu[2], xu[3], xd[0], xd[1], xd[2], xd[3], F["w"],
                           Q, jms, bool(want_jms))
                k_rts_flux(FO, FI, int(xu[0][kt]), int(xu[1][kt]), float(xu[2][kt]), float(xu[3][kt]),
                           int(xd[0][kt]), int(xd[1][kt]), float(xd[2][kt]), float(xd[3][kt]), F["wmt"], flux)
        return Q, flux, (jms if want_jms else None)
