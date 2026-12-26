"""Higher-order hydro step for the star in a box (``hydro_global.HydroGlobal``, ``hydro_scheme = "weno5"``), array version
(NumPy / CuPy). The numerics are those of the box in a star (hydro_weno.py): WENO5-Z reconstruction of (rho, v, P, e),
low-Mach HLLC-LM fluxes, SSP-RK3 with the radiative heating held fixed over the step. Differences:

* the grid is uniform and has the same form along the three axes (uniform-grid coefficients everywhere);
* well-balanced pressure as in the MUSCL-Hancock scheme of hydro_global.py: in the cells of the hydrostatic background
  the ratio P / P0c is reconstructed and multiplied by the background pressure P0 at the face, so the starting star
  (ratio 1 everywhere) stays exactly at rest. Where the five-cell stencil of such a cell leaves the background (its
  outermost two layers), and in steep cells, the ratio gets the limited linear slope of the MUSCL scheme; outside the background the plain
  pressure is reconstructed;
* steep cells: where rho or P differs from a neighbour along the axis by more than a factor STEEP (3: about one scale
  height per cell - the unresolved surface and thin atmosphere) all variables get the limited linear slopes of the MUSCL
  scheme. The fifth-order polynomial is not meaningful there, and its velocities at the faces drove thin gas outside
  an AGB star from 30 to 105 km/s within 100 steps (2e-9 of the mass). Inside the star (98% of the mass of a 64^3 AGB
  model) the reconstruction is of fifth order;
* the box edge: the inner ghost cell and every face state that is rejected (rho or P below FACE_FLOOR x the cell's, e
  below the floor) use first-order states (in the background with the pressure ratio x P0 at the face);
* the density floor acts after every stage. The mass it adds is counted with the weight that the stage has in the
  result (1/6, 2/3, 1);
* gravity is that of the start of the step; core heating, drag, radial damping and the update of the self-gravity follow
  once per step, as in the MUSCL scheme.

The fused kernels (gpu_hydro_global.py, cpu_numba.CpuHydroGlobal) follow these expressions term by term.
"""

from .hydro import _vanleer, face_sound_speed
from .hydro_weno import RK3, _fallback, _flux_from, weno5z

# weight of what is added to the state after stage 1, 2, 3 in the state at the end of the step: products of the later c1
STAGE_WEIGHT = (RK3[1][1] * RK3[2][1], RK3[2][1], 1.0)


STEEP = 3.0          # largest contrast of rho and P to the neighbouring cells for fifth order (also gpu_hydro_global, cpu_numba)


def face_states(h, W, rat, a):
    """(WL, WR): states (rho, vx, vy, vz, P, e) of the cells along axis a at their upper / lower face, axis a first:
    (M, N, N), rows 1 .. M-2 valid. W: full arrays; rat: P / P0c (0 outside the background)."""
    xp, M, N, ng = h.xp, h.M, h.N, (h.M - h.N) // 2
    t = slice(ng, ng + N)

    def lines(q):
        return xp.moveaxis(q, a, 0)[:, t, t]

    K = slice(2, M - 2)
    st = [slice(m, M - 4 + m) for m in range(5)]                       # cells i-2 .. i+2 of the rows K
    q = [lines(v) for v in W]
    steep = xp.zeros((M - 4, N, N), dtype=bool)
    for v in (q[0], q[4]):
        for m in (1, 3):
            steep |= (v[st[m]] > STEEP * v[st[2]]) | (v[st[2]] > STEEP * v[st[m]])
    WL, WR = [], []
    for v in q:
        c = [v[s] for s in st]
        L, R = v.copy(), v.copy()
        sl = 0.5 * _vanleer(xp, c[2] - c[1], c[3] - c[2])
        L[K] = xp.where(steep, c[2] + sl, weno5z(xp, *c))
        R[K] = xp.where(steep, c[2] - sl, weno5z(xp, *c[::-1]))
        WL.append(L)
        WR.append(R)
    # ---- pressure in the background: ratio to P0c, times P0 at the face
    bz = xp.zeros((M, N, N), dtype=bool)
    bz[1:M - 1] = xp.moveaxis(h.bgz, a, 0)[:, t0(N), t0(N)]
    bg = lines(h.P0c) > 0.0
    b5 = bg[st[0]] & bg[st[1]] & bg[st[3]] & bg[st[4]] & ~steep
    ra = lines(rat)
    P0F = lines(h.P0F[a])                                              # face i+1/2: row i
    lo, hi = xp.zeros_like(ra), xp.zeros_like(ra)
    lo[1:], hi[:-1] = P0F, P0F
    c = [ra[s] for s in st]
    dd = _vanleer(xp, c[2] - c[1], c[3] - c[2])
    rL = xp.where(b5, weno5z(xp, *c), c[2] + 0.5 * dd)
    rR = xp.where(b5, weno5z(xp, *c[::-1]), c[2] - 0.5 * dd)
    P1L, P1R = xp.where(bz, hi * ra, q[4]), xp.where(bz, lo * ra, q[4])     # first order
    WL[4] = xp.where(bz, P1L, WL[4])
    WR[4] = xp.where(bz, P1R, WR[4])
    WL[4][K] = xp.where(bz[K], hi[K] * rL, WL[4][K])
    WR[4][K] = xp.where(bz[K], lo[K] * rR, WR[4][K])
    WL = _fallback(xp, WL, q[:4] + [P1L, q[5]], h.e_floor, q[0], q[4])
    WR = _fallback(xp, WR, q[:4] + [P1R, q[5]], h.e_floor, q[0], q[4])
    return WL, WR


def t0(N):
    """Interior range within the region R = [1:M-1]."""
    return slice(1, N + 1)


def _euler_stage(h, dt, Q_rad):
    """U + dt L(U) of the interior cells for the current state of h (5 arrays, conserved order)."""
    xp, M, N = h.xp, h.M, h.N
    dx = h.dx
    ng = (M - N) // 2
    rho, vx, vy, vz, e = h.primitives()[:5]
    rho, vx, vy, vz, e = h._fill_ghosts(rho, vx, vy, vz, e)
    _, P, g1 = h.eos.lookup(xp, rho, e)
    W = [rho, vx, vy, vz, P, e]
    rat = xp.where(h.P0c > 0.0, P / xp.where(h.P0c > 0.0, h.P0c, 1.0), 0.0)
    t = slice(ng, ng + N)
    s = h.interior
    dU = [xp.zeros((N, N, N)) for _ in range(5)]
    work = xp.zeros((N, N, N))
    fl, fr = slice(ng - 1, ng + N), slice(ng, ng + N + 1)              # cells left / right of the N + 1 faces
    for a in range(3):
        WL, WR = face_states(h, W, rat, a)
        g1a, pra = (xp.moveaxis(q, a, 0)[:, t, t] for q in (g1, P / rho))
        WL, WR = [q[fl] for q in WL], [q[fr] for q in WR]
        F = _flux_from(xp, WL, WR, face_sound_speed(xp, g1a[fl], WL[4], WL[0], pra[fl]),
                       face_sound_speed(xp, g1a[fr], WR[4], WR[0], pra[fr]), a + 1)
        F = [xp.moveaxis(f, 0, a) for f in F]
        lo_s, hi_s = [slice(None)] * 3, [slice(None)] * 3
        lo_s[a], hi_s[a] = slice(0, N), slice(1, N + 1)
        lo_s, hi_s = tuple(lo_s), tuple(hi_s)
        for n in range(5):
            dU[n] -= (F[n][hi_s] - F[n][lo_s]) / dx
        work += h.G[a][(t0(N),) * 3] * 0.5 * (F[0][hi_s] + F[0][lo_s])
    U = [h.rho, h.mx, h.my, h.mz, h.E]
    out = [U[n][s] + dt * dU[n] for n in range(5)]
    for a in range(3):
        out[a + 1] = out[a + 1] + dt * rho[s] * h.G[a][(t0(N),) * 3]
    out[4] = out[4] + dt * (work + Q_rad)
    return out


def step_arrays(h, dt, Q_rad):
    """The three SSP-RK3 stages on the state of h (in place), density floor included."""
    s = h.interior
    U = [h.rho, h.mx, h.my, h.mz, h.E]
    U0 = [a[s].copy() for a in U]
    for (c0, c1), w in zip(RK3, STAGE_WEIGHT):
        stage = _euler_stage(h, dt, Q_rad)
        for a, u0, st in zip(U, U0, stage):
            a[s] = c0 * u0 + c1 * st
        h._apply_density_floor(w)
