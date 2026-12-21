"""SPHERA coupled 1D spherical Opacity-Sampling model atmosphere solver."""

from dataclasses import dataclass
import math
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from .abundances import AbundanceTable
from .atomic_opacity import AtomicOpacityTable
from .constants import G_GRAV, M_SUN, PLANE_PARALLEL_LOGG_MIN, SIGMA_SB
from .continuum import compute_continuum_opacity
from .convection_hse import (
    ALPHA_MLT,
    HSEStructure,
    build_tau_ross_grid,
    compute_convection_profile,
    henyey_mlt_point,
    henyey_mlt_point_and_dnabla,
    integrate_spherical_hse,
    resolve_alpha_mlt,
    geometry_label,
    resolve_geometry,
)
from .cpu_kernels import (
    HAS_NUMBA as HAS_CPU_NUMBA,
    L_CONT_STRIDE,
    LayerGridIndexCache,
    opacity_all_layers_cpu_numba,
    pack_layer_params,
    pack_single_layer_into,
    rosseland_single_layer_cpu_numba,
)
from .eos_chemistry import EOSState, EOSSolver
from .exomol_opacity import MolecularOpacityTable
from .modern_physics_data import N_CONT_CHANNELS, get_continuum_grid_table
from .gpu_kernels import (
    GPUOpacityEngine,
    build_vef_jacobian_gpu,
    compute_rosseland_mean_gpu,
    get_gpu_info,
    gpu_available,
    planck_lambda_and_dBdT_gpu,
    solve_spherical_rt_gpu,
)
from .radiative_transfer import (
    RTResult,
    _build_vef_jacobian_numba,
    compute_rosseland_mean,
    compute_trapezoidal_weights_cm,
    planck_lambda_and_dBdT,
    solve_spherical_rt,
)


@dataclass
class AtmosphereModel:
    """Complete converged 1D stellar model atmosphere (spherical, or plane-parallel when plane_parallel=True).

    Plane-parallel models: r = R1 + z is a height coordinate (R1 is only the reference offset computed from
    mass_msun and log g) and gravity is the constant 10^logg.
    """

    teff: float
    logg: float
    mass_msun: float
    abund: AbundanceTable
    vmicro_kms: float
    molecules: List[str]
    log_tau_ross: np.ndarray
    tau_ross: np.ndarray
    r: np.ndarray
    R1: float
    rhox: np.ndarray
    T: np.ndarray
    P_gas: np.ndarray
    P_e: np.ndarray
    n_e: np.ndarray
    rho: np.ndarray
    chi_ross: np.ndarray
    g_rad: np.ndarray
    F_rad_mid: np.ndarray
    F_conv_mid: np.ndarray
    F_conv_layer: np.ndarray
    v_conv_layer: np.ndarray
    v_sound: np.ndarray
    pradk: float
    P_rad: np.ndarray
    n_iterations: int
    max_flux_err_pct: float
    max_div_err_pct: float
    wl_nm: np.ndarray
    H_surf_lam: np.ndarray
    eos_states: List[EOSState]
    converged: bool = True
    T_init: Optional[np.ndarray] = None
    tau_500: Optional[np.ndarray] = None
    opacity_breakdown: Optional[Dict[str, np.ndarray]] = None
    q_rad: Optional[np.ndarray] = None
    q_thermal: Optional[np.ndarray] = None
    alpha_mlt: float = ALPHA_MLT
    alpha_mlt_source: str = "fixed"
    n_scat_unconv: int = 0
    plane_parallel: bool = False

# Spherical HSE inside the iteration loop: when the first downward pass already places tau_Ross = 1 within
# HSE_SHIFT_R0_TOL * R1 of R1 (and z0/R1 < SHIFT_R0_MAX_Z0), shift the radii instead of re-integrating (each extra
# pass costs ~300 Rosseland-mean evaluations). r_0 is carried over between iterations, so the mismatch shrinks as the
# model converges. If the best Stage 2 state was made with the shift, the final structure is re-integrated with the
# strict 1e-6 outer iteration (and its opacities and RT recomputed) instead of reusing that state. 0 disables the shift.
HSE_SHIFT_R0_TOL = 1.0e-3
# Stage 2 never declares convergence on an iteration whose HSE used the shift: it switches the shift off and confirms
# with a strict iteration. A final structure whose strict r_0 iteration stopped at 16 passes with a mismatch above
# HSE_R0_FINAL_TOL * R1 (g(r) off by more than ~2e-4) marks the model NOT CONVERGED; below it the model is kept.
HSE_R0_FINAL_TOL = 1.0e-4
def _shared_molecular_flat(tables: List[MolecularOpacityTable], with_s4: bool):
    """Pack the molecular ``ln_xsec`` tables into one contiguous float32 array for the CPU kernels, without a copy.

    Each table's ``ln_xsec`` is copied into its slot and then rebound to a view of that slot, so its original array
    is freed straight away: the tables are held in RAM once instead of twice. The packing is remembered on the
    tables, so a later engine built from the same tables in the same order (grids with ``reuse_tables=True``)
    reuses it without copying anything. The stride-4 working copy (contiguous ``ln_xsec[:, :, ::4]``, a quarter
    of the size) is built once and reused the same way. Values are bit-identical to separate copies.
    Returns ``(flat, offsets, flat_s4, offsets_s4)``.
    """
    order = tuple(id(mt) for mt in tables)
    info = getattr(tables[0], "_cpu_flat", None)
    if (
        info is not None
        and info["order"] == order
        and all(getattr(mt, "_cpu_flat", None) is info for mt in tables)
        and all(mt.ln_xsec is not None and mt.ln_xsec.base is info["flat"] for mt in tables)
        and (info["flat_s4"] is not None or not with_s4)
    ):
        return info["flat"], info["off"], (info["flat_s4"] if with_s4 else info["flat"]), (info["off_s4"] if with_s4 else info["off"])

    sizes = [int(mt.ln_xsec.size) for mt in tables]
    off = np.zeros(len(tables), dtype=np.int64)
    off[1:] = np.cumsum(sizes, dtype=np.int64)[:-1]   # int64: NumPy 1.x on Windows defaults to int32
    flat = np.empty(int(sum(sizes)), dtype=np.float32)
    for mt, o, n in zip(tables, off, sizes):
        arr = mt.ln_xsec
        flat[o : o + n] = np.asarray(arr, dtype=np.float32).ravel()
        mt.ln_xsec = flat[o : o + n].reshape(arr.shape)  # original array is released here
        del arr
    flat_s4 = None
    off_s4 = off
    if with_s4:
        sizes_s4 = [int(mt.ln_xsec[:, :, ::4].size) for mt in tables]
        off_s4 = np.zeros(len(tables), dtype=np.int64)
        off_s4[1:] = np.cumsum(sizes_s4, dtype=np.int64)[:-1]
        flat_s4 = np.empty(int(sum(sizes_s4)), dtype=np.float32)
        for mt, o, n in zip(tables, off_s4, sizes_s4):
            flat_s4[o : o + n] = mt.ln_xsec[:, :, ::4].ravel()
    info = {"order": order, "flat": flat, "off": off, "flat_s4": flat_s4, "off_s4": off_s4}
    for mt in tables:
        mt._cpu_flat = info
    return flat, off, (flat_s4 if with_s4 else flat), (off_s4 if with_s4 else off)


class OpacityEngine:
    """Combines continuum, atomic gfall Voigt, and ExoMol molecular OS opacities."""

    def __init__(
        self,
        wl_full_nm: np.ndarray,
        eos: EOSSolver,
        atomic_table: Optional[AtomicOpacityTable],
        mol_tables: Dict[str, MolecularOpacityTable],
    ):
        self.wl_full_nm = np.ascontiguousarray(wl_full_nm, dtype=np.float64)
        self.Nlam_full = len(self.wl_full_nm)
        self.eos = eos
        self.atomic_table = atomic_table
        self.mol_tables = mol_tables
        self._subgrid_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        self._has_atom = atomic_table is not None
        if atomic_table is not None:
            self._atom_ln_k = np.ascontiguousarray(atomic_table.ln_kappa_grid, dtype=np.float32)
        else:
            self._atom_ln_k = np.zeros((1, 1, 1), dtype=np.float32)

        self._mol_names = list(mol_tables.keys())
        self._Nmol = len(self._mol_names)
        cont_logT_grid, cont_table = get_continuum_grid_table(self.wl_full_nm)
        self._cont_logT_grid = np.ascontiguousarray(cont_logT_grid, dtype=np.float64)
        self._cont_table = np.ascontiguousarray(cont_table, dtype=np.float32)
        self._idx_cache = LayerGridIndexCache(atomic_table, self._mol_names, mol_tables, cont_logT_grid)

        self._has_s4 = self.Nlam_full >= 4
        self._Nlam_s4 = len(self.wl_full_nm[::4]) if self._has_s4 else 0
        self._wl_s4 = np.ascontiguousarray(self.wl_full_nm[::4], dtype=np.float64) if self._has_s4 else self.wl_full_nm
        self._cont_table_s4 = (
            np.ascontiguousarray(self._cont_table[:, :, ::4], dtype=np.float32)
            if self._has_s4
            else self._cont_table
        )
        lazy_atom = atomic_table is not None and atomic_table.is_lazy
        if atomic_table is not None and self._has_s4:
            if lazy_atom:
                n_t, n_p, _ = self._atom_ln_k.shape
                self._atom_ln_k_s4 = np.zeros((n_t, n_p, self._Nlam_s4), dtype=np.float32)
            else:
                self._atom_ln_k_s4 = np.ascontiguousarray(self._atom_ln_k[:, :, ::4], dtype=np.float32)
        else:
            self._atom_ln_k_s4 = self._atom_ln_k
        if lazy_atom:
            atomic_table.register_fill_listener(self._on_atomic_cells_filled)
            if atomic_table._filled:
                self._on_atomic_cells_filled(sorted(atomic_table._filled))

        if self._Nmol > 0:
            tables = [mol_tables[mn] for mn in self._mol_names]
            self._mol_nT = np.array([len(mt.T_grid) for mt in tables], dtype=np.int32)
            (self._mol_flat, self._mol_off, self._mol_flat_s4, self._mol_off_s4) = _shared_molecular_flat(
                tables, self._has_s4
            )
        else:
            self._mol_flat = np.zeros(1, dtype=np.float32)
            self._mol_off = np.zeros(1, dtype=np.int64)
            self._mol_nT = np.ones(1, dtype=np.int32)
            self._mol_flat_s4 = self._mol_flat
            self._mol_off_s4 = self._mol_off

        n_m_alloc = max(self._Nmol, 1)
        self._h_p1 = np.zeros((1, L_CONT_STRIDE), dtype=np.float64)
        self._h_ai1 = np.zeros((1, 7), dtype=np.int32)
        self._h_cw1 = np.zeros((1, N_CONT_CHANNELS), dtype=np.float64)
        self._h_ca1 = np.zeros((1, N_CONT_CHANNELS), dtype=np.int32)
        self._h_mi1 = np.zeros((1, n_m_alloc, 4), dtype=np.int32)
        self._h_mw1 = np.zeros((1, n_m_alloc, 3), dtype=np.float64)
        self._dummy_dbdt = np.zeros(1, dtype=np.float64)
        self._hse_dbdt_cache: Dict[Tuple[float, int], np.ndarray] = {}

    def _on_atomic_cells_filled(self, keys: List[int]) -> None:
        """Copy newly computed atomic-table cells into this engine's full and stride-4 working tables."""
        grid = self.atomic_table.ln_kappa_grid  # type: ignore[union-attr]
        nP = grid.shape[1]
        for key in keys:
            iT, iP = divmod(int(key), nP)
            if self._atom_ln_k is not grid:
                self._atom_ln_k[iT, iP, :] = grid[iT, iP, :]
            if self._atom_ln_k_s4 is not self._atom_ln_k:
                self._atom_ln_k_s4[iT, iP, :] = grid[iT, iP, ::4]

    def _get_subgrid(self, stride: int) -> Tuple[np.ndarray, np.ndarray]:
        sub = self._subgrid_cache.get(stride)
        if sub is None:
            wl_sub = np.ascontiguousarray(self.wl_full_nm[::stride], dtype=np.float64)
            w_sub = np.ascontiguousarray(compute_trapezoidal_weights_cm(wl_sub), dtype=np.float64)
            sub = (wl_sub, w_sub)
            self._subgrid_cache[stride] = sub
        return sub

    def _select_tables(self, stride: int):
        if self._has_s4 and (stride % 4 == 0):
            return stride // 4, self._wl_s4, self._cont_table_s4, self._atom_ln_k_s4, self._mol_flat_s4, self._mol_off_s4
        return stride, self.wl_full_nm, self._cont_table, self._atom_ln_k, self._mol_flat, self._mol_off

    def prepare_hse_cache(self, T_arr: np.ndarray, stride: int = 4) -> None:
        if not HAS_CPU_NUMBA:
            return
        T_vals = sorted({max(float(t), 100.0) for t in T_arr})
        T_set = set(T_vals)
        stale = [key for key in self._hse_dbdt_cache if key[1] == stride and key[0] not in T_set]
        for key in stale:
            del self._hse_dbdt_cache[key]
        missing = [t for t in T_vals if (t, stride) not in self._hse_dbdt_cache]
        if not missing:
            return
        wl_sub, _ = self._get_subgrid(stride)
        _, dBdT = planck_lambda_and_dBdT(wl_sub, np.array(missing, dtype=np.float64))
        for idx, t in enumerate(missing):
            self._hse_dbdt_cache[(t, stride)] = np.ascontiguousarray(dBdT[idx], dtype=np.float64)

    def clear_hse_cache(self) -> None:
        self._hse_dbdt_cache.clear()

    def layer_opacity_at_slice(
        self,
        T: float,
        P_gas: float,
        eos_state: EOSState,
        stride: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (kappa_vol [cm^-1], sigma_vol [cm^-1]) on wl_full_nm[::stride]."""
        sl = slice(None, None, stride)
        wl_sub = self.wl_full_nm[sl]
        kappa, sigma = compute_continuum_opacity(
            wl_sub, eos_state, cont_grid=(self.wl_full_nm, self._cont_logT_grid, self._cont_table)
        )

        if self.atomic_table is not None:
            kappa = kappa + self.atomic_table.evaluate(T, P_gas, lam_slice=sl)

        for mol_name, mtab in self.mol_tables.items():
            n_m = eos_state.n_mol.get(mol_name, 0.0)
            if n_m > 1.0e-20:
                kappa = kappa + n_m * mtab.cross_section(T, P_gas, lam_slice=sl)

        return kappa, sigma

    def rosseland_at_tp(
        self, T: float, P_gas: float, stride: int = 4, with_thermo: bool = True
    ) -> Tuple[EOSState, float]:
        """Compute EOSState and Rosseland mean mass opacity [cm^2/g] at (T, P_gas)."""
        st = self.eos.solve(T, P_gas, with_thermo=with_thermo)
        wl_sub, w_sub = self._get_subgrid(stride)
        if HAS_CPU_NUMBA:
            pack_single_layer_into(
                float(T),
                float(P_gas),
                st,
                self._idx_cache,
                self._h_p1[0],
                self._h_ai1[0],
                self._h_cw1[0],
                self._h_ca1[0],
                self._h_mi1[0],
                self._h_mw1[0],
            )
            T_key = max(float(T), 100.0)
            cached = self._hse_dbdt_cache.get((T_key, stride))
            use_pre = cached is not None
            dbdt_ptr = cached if cached is not None else self._dummy_dbdt
            eff_stride, wl_t, cont_t, atom_t, mol_f, mol_o = self._select_tables(stride)
            chi_vol_ross = rosseland_single_layer_cpu_numba(
                eff_stride,
                wl_t,
                w_sub,
                self._h_p1,
                self._h_ai1[0],
                cont_t,
                self._h_cw1,
                self._h_ca1,
                self._has_atom,
                atom_t,
                self._Nmol,
                mol_f,
                mol_o,
                self._mol_nT,
                self._h_mi1,
                self._h_mw1,
                len(wl_sub),
                use_pre,
                dbdt_ptr,
            )
            return st, chi_vol_ross / max(st.rho, 1.0e-30)

        kappa, sigma = self.layer_opacity_at_slice(T, P_gas, st, stride=stride)
        _, dBdT = planck_lambda_and_dBdT(wl_sub, np.array([T], dtype=np.float64))
        chi_ross = float(compute_rosseland_mean(kappa[None, :], sigma[None, :], np.array([st.rho]), dBdT, w_sub)[0])
        return st, chi_ross

    def all_layers(
        self, T_arr: np.ndarray, P_arr: np.ndarray, eos_states: List[EOSState], stride: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute (kappa_vol, sigma_vol) shape (Nd, Nlam_sub) across all layers."""
        wl_sub, _ = self._get_subgrid(stride)
        Nlam = len(wl_sub)
        if HAS_CPU_NUMBA:
            p_layer, atom_idx, cont_w, cont_act, mol_idx, mol_w = pack_layer_params(T_arr, P_arr, eos_states, self._idx_cache)
            eff_stride, wl_t, cont_t, atom_t, mol_f, mol_o = self._select_tables(stride)
            return opacity_all_layers_cpu_numba(
                eff_stride,
                wl_t,
                p_layer,
                atom_idx,
                cont_t,
                cont_w,
                cont_act,
                self._has_atom,
                atom_t,
                self._Nmol,
                mol_f,
                mol_o,
                self._mol_nT,
                mol_idx,
                mol_w,
                Nlam,
            )

        Nd = len(T_arr)
        kappa_all = np.empty((Nd, Nlam), dtype=np.float64)
        sigma_all = np.empty((Nd, Nlam), dtype=np.float64)
        for k in range(Nd):
            kk, ss = self.layer_opacity_at_slice(float(T_arr[k]), float(P_arr[k]), eos_states[k], stride=stride)
            kappa_all[k] = kk
            sigma_all[k] = ss
        return kappa_all, sigma_all


def _build_starting_model(
    Teff: float,
    logg: float,
    mass_msun: float,
    tau_ross: np.ndarray,
    opacity_engine: OpacityEngine,
    alpha_mlt: float = ALPHA_MLT,
    plane_parallel: bool = False,
) -> HSEStructure:
    """Construct MARCS-style spherical (or plane-parallel) gray radiative + convective-adiabatic starting model."""
    Nd = len(tau_ross)
    mass_g = mass_msun * M_SUN
    g1 = 10.0 ** float(logg)
    R1 = math.sqrt(G_GRAV * mass_g / g1)
    flux_target = SIGMA_SB * (Teff ** 4)

    # Initial radius estimate using MARCS Eq. (39) relative extension z0/R1
    r1_sol = R1 / 6.957e10
    z0_over_r1 = min(0.6, max(0.01, 4.0e-7 * r1_sol * Teff / (mass_msun * 2.0)))
    if plane_parallel:
        z0_over_r1 = 0.0   # no dilution, constant gravity and flux
    r_est = R1 * (1.0 + z0_over_r1 * np.clip(-np.log10(tau_ross) / 5.0, -0.05, 1.4))

    # Spherical gray T(tau) guess
    q_hopf = 0.7104 - 0.1331 * np.exp(-3.4488 * tau_ross)
    T_guess = Teff * ((0.75 * (tau_ross + q_hopf)) ** 0.25) * np.sqrt(np.minimum(1.0, R1 / r_est))
    T_guess = np.maximum(T_guess, max(450.0, 0.30 * Teff))

    # First rough HSE integration
    P_init = np.maximum(1.0e2 * (tau_ross ** 0.6), 1.0e-5)
    g_rad_zero = np.zeros(Nd, dtype=np.float64)

    def _ross_fn(_k: int, T_k: float, P_k: float) -> Tuple[EOSState, float]:
        return opacity_engine.rosseland_at_tp(T_k, P_k, stride=8, with_thermo=False)

    opacity_engine.prepare_hse_cache(T_guess, stride=8)
    hse0 = integrate_spherical_hse(
        T_guess, tau_ross, logg, g_rad_zero, _ross_fn, P_init, mass_msun=mass_msun, with_thermo=False,
        plane_parallel=plane_parallel,
    )

    # MARCS Section 5.4 convective limiter (2 passes): integrate downward and adjust grad_T where
    # F_rad_diff + F_conv != flux_target * (R1/r)^2
    T_start = hse0.T.copy()
    P_start = hse0.P_gas.copy()
    r_start = hse0.r.copy()
    res_hse = hse0

    for _pass in range(2):
        opacity_engine.prepare_hse_cache(T_start, stride=8)
        st_prev, chi_prev = opacity_engine.rosseland_at_tp(float(T_start[0]), float(P_start[0]), stride=8, with_thermo=True)
        for k in range(1, Nd):
            st_k, chi_k = opacity_engine.rosseland_at_tp(float(T_start[k]), float(P_start[k]), stride=8, with_thermo=True)
            dlnP = math.log(max(P_start[k] / P_start[k - 1], 1.0001))
            nabla_rad = math.log(max(T_start[k] / T_start[k - 1], 1.0)) / dlnP

            Tm = math.sqrt(T_start[k - 1] * T_start[k])
            Pm = math.sqrt(P_start[k - 1] * P_start[k])
            rhom = math.sqrt(st_prev.rho * st_k.rho)
            cpm = 0.5 * (st_prev.c_p + st_k.c_p)
            Qm = 0.5 * (st_prev.Q_thermo + st_k.Q_thermo)
            nad_m = 0.5 * (st_prev.nabla_ad + st_k.nabla_ad)
            chim = math.sqrt(chi_prev * chi_k)
            if plane_parallel:
                gm = g1
                f_req = flux_target
            else:
                rm = 0.5 * (r_start[k - 1] + r_start[k])
                gm = G_GRAV * mass_g / (rm * rm)
                f_req = flux_target * ((R1 / rm) ** 2)
            rad_pref = 16.0 * SIGMA_SB * (Tm ** 4) * gm / (3.0 * chim * Pm)

            if nabla_rad > nad_m and tau_ross[k] > 0.05:
                f_rad_diff = rad_pref * nabla_rad
                f_conv_0, _ = henyey_mlt_point(Tm, Pm, rhom, cpm, Qm, nad_m, gm, chim, nabla_rad, alpha_mlt=alpha_mlt)
                if f_rad_diff + f_conv_0 > f_req:
                    lo = max(0.02, nad_m * 0.999)
                    hi = nabla_rad
                    for _b in range(36):
                        mid = 0.5 * (lo + hi)
                        fr = rad_pref * mid
                        fc, _ = henyey_mlt_point(Tm, Pm, rhom, cpm, Qm, nad_m, gm, chim, mid, alpha_mlt=alpha_mlt)
                        if fr + fc > f_req:
                            hi = mid
                        else:
                            lo = mid
                    nab_sol = 0.5 * (lo + hi)
                    T_start[k] = T_start[k - 1] * ((P_start[k] / P_start[k - 1]) ** nab_sol)
                    st_k, chi_k = opacity_engine.rosseland_at_tp(float(T_start[k]), float(P_start[k]), stride=8, with_thermo=True)
            elif _pass == 1 and tau_ross[k] > 0.2 and nabla_rad < nad_m:
                if rad_pref * nabla_rad < 0.8 * f_req and rad_pref * nad_m < f_req:
                    lo = nad_m
                    hi = max(nad_m * 1.5, 0.6)
                    for _b in range(36):
                        mid = 0.5 * (lo + hi)
                        fr = rad_pref * mid
                        fc, _ = henyey_mlt_point(Tm, Pm, rhom, cpm, Qm, nad_m, gm, chim, mid, alpha_mlt=alpha_mlt)
                        if fr + fc > f_req:
                            hi = mid
                        else:
                            lo = mid
                    nab_sol = 0.5 * (lo + hi)
                    T_start[k] = T_start[k - 1] * ((P_start[k] / P_start[k - 1]) ** nab_sol)
                    st_k, chi_k = opacity_engine.rosseland_at_tp(float(T_start[k]), float(P_start[k]), stride=8, with_thermo=True)
            st_prev, chi_prev = st_k, chi_k

        hse_stride_pass = 8 if _pass == 0 else 6
        opacity_engine.prepare_hse_cache(T_start, stride=hse_stride_pass)

        def _ross_pass(_k: int, T_k: float, P_k: float) -> Tuple[EOSState, float]:
            return opacity_engine.rosseland_at_tp(T_k, P_k, stride=hse_stride_pass, with_thermo=True)

        res_hse = integrate_spherical_hse(
            T_start, tau_ross, logg, g_rad_zero, _ross_pass, P_start,
            mass_msun=mass_msun, with_thermo=True, r_guess=r_start, eos_solver=opacity_engine.eos,
            plane_parallel=plane_parallel, shift_r0_tol=HSE_SHIFT_R0_TOL,
        )
        T_start = res_hse.T.copy()
        P_start = res_hse.P_gas.copy()
        r_start = res_hse.r.copy()

    opacity_engine.clear_hse_cache()
    return res_hse


def _compute_hybrid_residual(
    T: np.ndarray,
    r: np.ndarray,
    R1: float,
    Teff: float,
    k_switch: int,
    rt: RTResult,
    F_conv_mid: np.ndarray,
    plane_parallel: bool = False,
) -> Tuple[np.ndarray, float, float]:
    """Compute Nd-element hybrid residual (divergence for k<=k_switch, luminosity flux for m>=k_switch).

    Plane-parallel: all area factors (r/R1)^2 are 1 (flux constancy instead of luminosity constancy).
    """
    Nd = len(T)
    flux_target = SIGMA_SB * (Teff ** 4)

    r_mid = 0.5 * (r[:-1] + r[1:])
    r_geo = np.full(Nd, R1) if plane_parallel else r
    r_mid_geo = np.full(Nd - 1, R1) if plane_parallel else r_mid
    dr_mid = np.maximum(r[:-1] - r[1:], 1.0)
    dr_cell = np.empty(Nd, dtype=np.float64)
    dr_cell[0] = 0.5 * dr_mid[0]
    dr_cell[1:-1] = 0.5 * (dr_mid[:-1] + dr_mid[1:])
    dr_cell[-1] = 0.5 * dr_mid[-1]

    res = np.zeros(Nd, dtype=np.float64)

    # Divergence rows k = 0 .. k_switch
    for k in range(k_switch + 1):
        fc_out = (r_mid_geo[k - 1] ** 2) * F_conv_mid[k - 1] if k > 0 else 0.0
        fc_in = (r_mid_geo[k] ** 2) * F_conv_mid[k] if k < Nd - 1 else 0.0
        # Outward flux at k-1/2 minus inward flux at k+1/2 -> net outward divergence = (fc_out - fc_in)/(r^2 dr)
        div_f_conv = (fc_out - fc_in) / (r_geo[k] * r_geo[k] * dr_cell[k])
        q_norm = max(rt.q_thermal[k], 1.0e-30)
        res[k] = (rt.q_thermal[k] - rt.q_rad[k] + div_f_conv) / q_norm

    # Spherical luminosity flux rows m = k_switch .. Nd-2 (row m + 1)
    for m in range(k_switch, Nd - 1):
        f_tot = rt.F_rad_mid[m] + F_conv_mid[m]
        lum_ratio = ((r_mid_geo[m] / R1) ** 2) * f_tot / flux_target
        res[m + 1] = lum_ratio - 1.0

    max_div_err = float(np.max(np.abs(res[: k_switch + 1])))
    max_flux_err = float(np.max(np.abs(res[k_switch + 1 :])))
    return res, max_div_err, max_flux_err


def _compute_convective_jacobian(
    T: np.ndarray,
    P_gas: np.ndarray,
    r: np.ndarray,
    R1: float,
    Teff: float,
    k_switch: int,
    eos_states: List[EOSState],
    chi_ross: np.ndarray,
    mass_g: float,
    q_thermal: np.ndarray,
    alpha_mlt: float = ALPHA_MLT,
    g_rad: Optional[np.ndarray] = None,
    plane_parallel: bool = False,
) -> np.ndarray:
    """Exact analytical + Tm-chain-rule Jacobian of convective contributions to the N-layer residual."""
    Nd = len(T)
    J_conv = np.zeros((Nd, Nd), dtype=np.float64)

    flux_target = SIGMA_SB * (Teff ** 4)
    r_mid = 0.5 * (r[:-1] + r[1:])
    r_geo = np.full(Nd, R1) if plane_parallel else r
    r_mid_geo = np.full(Nd - 1, R1) if plane_parallel else r_mid
    dr_mid = np.maximum(r[:-1] - r[1:], 1.0)
    dr_cell = np.empty(Nd, dtype=np.float64)
    dr_cell[0] = 0.5 * dr_mid[0]
    dr_cell[1:-1] = 0.5 * (dr_mid[:-1] + dr_mid[1:])
    dr_cell[-1] = 0.5 * dr_mid[-1]

    for m in range(0, Nd - 1):
        dlnP = math.log(max(P_gas[m + 1] / P_gas[m], 1.0e-8))
        if dlnP <= 1.0e-8:
            continue
        T_lo = max(float(T[m]), 100.0)
        T_hi = max(float(T[m + 1]), 100.0)
        nabla_T = math.log(T_hi / T_lo) / dlnP
        Tm = math.sqrt(T_lo * T_hi)
        Pm = math.sqrt(P_gas[m] * P_gas[m + 1])
        rhom = math.sqrt(eos_states[m].rho * eos_states[m + 1].rho)
        cpm = 0.5 * (eos_states[m].c_p + eos_states[m + 1].c_p)
        Qm = 0.5 * (eos_states[m].Q_thermo + eos_states[m + 1].Q_thermo)
        nad_m = 0.5 * (eos_states[m].nabla_ad + eos_states[m + 1].nabla_ad)
        chim = math.sqrt(chi_ross[m] * chi_ross[m + 1])
        gm = G_GRAV * mass_g / (r_mid_geo[m] * r_mid_geo[m])
        if g_rad is not None:
            gm = max(gm - 0.5 * (float(g_rad[m]) + float(g_rad[m + 1])), 0.05 * gm)

        fc, _, dF_dnab = henyey_mlt_point_and_dnabla(
            Tm, Pm, rhom, cpm, Qm, nad_m, gm, chim, nabla_T, alpha_mlt=alpha_mlt
        )
        if fc <= 0.0:
            continue

        dTm = 1.0e-5 * Tm
        fc_tp, _ = henyey_mlt_point(Tm + dTm, Pm, rhom, cpm, Qm, nad_m, gm, chim, nabla_T, alpha_mlt=alpha_mlt)
        fc_tm, _ = henyey_mlt_point(Tm - dTm, Pm, rhom, cpm, Qm, nad_m, gm, chim, nabla_T, alpha_mlt=alpha_mlt)
        dF_dTm = (fc_tp - fc_tm) / (2.0 * dTm)

        dfc_dTlo = dF_dnab * (-1.0 / (T_lo * dlnP)) + dF_dTm * (0.5 * Tm / T_lo)
        dfc_dThi = dF_dnab * (1.0 / (T_hi * dlnP)) + dF_dTm * (0.5 * Tm / T_hi)

        # Flux row (m >= k_switch)
        if m >= k_switch:
            scale_row = ((r_mid_geo[m] / R1) ** 2) / flux_target
            row_idx = m + 1
            J_conv[row_idx, m] += scale_row * dfc_dTlo
            J_conv[row_idx, m + 1] += scale_row * dfc_dThi

        # Divergence rows (k <= k_switch)
        if m <= k_switch:
            s_m = -((r_mid_geo[m] / r_geo[m]) ** 2) / (
                max(dr_cell[m], 1.0) * max(float(q_thermal[m]), 1.0e-30)
            )
            J_conv[m, m] += s_m * dfc_dTlo
            J_conv[m, m + 1] += s_m * dfc_dThi
        if m + 1 <= k_switch:
            s_mp1 = ((r_mid_geo[m] / r_geo[m + 1]) ** 2) / (
                max(dr_cell[m + 1], 1.0) * max(float(q_thermal[m + 1]), 1.0e-30)
            )
            J_conv[m + 1, m] += s_mp1 * dfc_dTlo
            J_conv[m + 1, m + 1] += s_mp1 * dfc_dThi

    return J_conv


def _solve_lm_step(J_scaled: np.ndarray, res: np.ndarray, lm_damp: float) -> np.ndarray:
    """Solve J_scaled * du = -res with row-equilibrated diagonal damping (no J^T J squaring)."""
    Nd = len(res)
    if not (np.all(np.isfinite(J_scaled)) and np.all(np.isfinite(res)) and math.isfinite(lm_damp)):
        return np.full(Nd, np.nan, dtype=np.float64)
    row_scale = np.maximum(np.linalg.norm(J_scaled, axis=1), 1.0e-12)
    J_eq = J_scaled / row_scale[:, None]
    r_eq = res / row_scale

    diag_j = np.diag(J_eq)
    diag_mag = np.maximum(np.abs(diag_j), 1.0e-2)
    diag_sign = np.where(diag_j < 0.0, -1.0, 1.0)
    A_mat = J_eq + float(lm_damp) * np.diag(diag_sign * diag_mag)
    try:
        return np.linalg.solve(A_mat, -r_eq)
    except np.linalg.LinAlgError:
        try:
            return np.linalg.lstsq(A_mat + 1.0e-2 * np.eye(Nd, dtype=np.float64), -r_eq, rcond=None)[0]
        except np.linalg.LinAlgError:
            return np.full(Nd, np.nan, dtype=np.float64)


def _stage_convergence_score(max_flux_err: float, max_div_err: float, tol_flux: float) -> Tuple[float, float, bool]:
    """Return ``(normalized_score, tol_div, passes_tol)`` aligned with flux/divergence tolerances."""
    tol_div = max(tol_flux * 3.0, 1.0e-2)
    if not (math.isfinite(max_flux_err) and math.isfinite(max_div_err)):
        return float("inf"), tol_div, False
    passes_tol = (max_flux_err < tol_flux) and (max_div_err < tol_div)
    score = max(max_flux_err, (tol_flux / tol_div) * max_div_err)
    return score, tol_div, passes_tol


def _is_better_snapshot(
    passes_tol: bool,
    score: float,
    best_passed_tol: bool,
    best_score: float,
    *,
    converged: bool = False,
    best_converged: bool = False,
) -> bool:
    """Rank candidate snapshots: converged > passes_tol > non-passing, breaking ties by score."""
    if not math.isfinite(score):
        return False
    cur_tier = 2 if (converged and passes_tol) else (1 if passes_tol else 0)
    best_tier = 2 if (best_converged and best_passed_tol) else (1 if best_passed_tol else 0)
    return (cur_tier > best_tier) or (cur_tier == best_tier and score < best_score)


def _should_reject_step(
    eval_it: int,
    has_prev_jac: bool,
    passes_tol: bool,
    prev_score: float,
    score: float,
    best_score: float = 1.0e30,
) -> bool:
    """Return True if a backtracking step regressed cleanly above convergence tolerances."""
    if eval_it <= 1 or (not has_prev_jac):
        return False
    if not math.isfinite(score):
        return True
    if passes_tol:
        return False
    if score > prev_score and best_score < 0.25 and score > best_score * 1.25:
        return True
    return (
        (prev_score < 0.25 and score > prev_score * 1.25)
        or (prev_score >= 0.25 and score > max(prev_score * 1.15, prev_score + 0.15))
    )


def _undamped_dT_metric(
    du: np.ndarray,
    T_base: np.ndarray,
    T_next: np.ndarray,
    step_scale: float,
    layer_damp: Optional[np.ndarray] = None,
) -> float:
    """Return conservative undamped max |dT| [K] across raw LM step and damped state change."""
    if (
        not (np.all(np.isfinite(du)) and np.all(np.isfinite(T_base)) and np.all(np.isfinite(T_next)))
        or (layer_damp is not None and not np.all(np.isfinite(layer_damp)))
    ):
        return float("inf")
    raw_dT = float(np.max(np.abs(du * T_base)))
    eff_scale = (
        np.maximum(float(step_scale) * layer_damp, 1.0e-12)
        if layer_damp is not None
        else max(float(step_scale), 1.0e-12)
    )
    applied_dT = float(np.max(np.abs(T_next - T_base) / eff_scale))
    val = max(raw_dT, applied_dT)
    return val if math.isfinite(val) else float("inf")


def _compute_dln_chi_dT(
    T: np.ndarray,
    P_gas: np.ndarray,
    eos_states: List[EOSState],
    chi_ross: np.ndarray,
    eos: EOSSolver,
    opacity_engine: Union["OpacityEngine", GPUOpacityEngine],
    stride: int,
    k_switch: int,
    using_gpu: bool,
    wl_sub: object,
    w_sub: object,
    kappa: object,
    sigma: object,
    B_lam: object,
    dBdT_lam: object,
) -> object:
    """Estimate constant-pressure d ln(kappa_lam) / dT|_P for divergence rows (0..k_switch)."""
    ks = k_switch + 1
    T_sub = T[:ks]
    P_sub = P_gas[:ks]
    eos_sub = eos_states[:ks]

    dT_fd = np.maximum(0.005 * T_sub, 1.0)
    T_p = T_sub + dT_fd

    x_inits = [getattr(st, "_x_vec", None) for st in eos_sub]
    eos_Tp = eos.solve_batch(T_p, P_sub, with_thermo=False, x_inits=x_inits)

    if using_gpu:
        import cupy as cp  # type: ignore

        xp = cp
        kap_Tp, _ = opacity_engine.all_layers_gpu(T_p, P_sub, eos_Tp, stride=stride)  # type: ignore[union-attr]
    else:
        xp = np
        kap_Tp, _ = opacity_engine.all_layers(T_p, P_sub, eos_Tp, stride=stride)  # type: ignore[union-attr]

    eos_fd_ok = np.array(
        [st_t.converged and math.isfinite(st_t.rho) for st_t in eos_Tp],
        dtype=bool,
    )

    dT_x = xp.asarray(dT_fd, dtype=xp.float64)
    T_x = xp.asarray(T_sub, dtype=xp.float64)
    dln_chi_dT = xp.zeros_like(kappa, dtype=xp.float64)

    # Divergence rows (0 .. k_switch): constant-P d(ln kappa)/dT|_P
    kap0_raw = kappa[:ks]
    ok_x = (
        xp.asarray(eos_fd_ok, dtype=bool)[:, None]
        & xp.isfinite(kap0_raw)
        & xp.isfinite(kap_Tp)
        & (kap0_raw > 0.0)
        & (kap_Tp > 0.0)
    )
    kap0_d = xp.where(xp.isfinite(kap0_raw) & (kap0_raw > 0.0), xp.maximum(kap0_raw, 1.0e-35), 1.0e-35)
    kap_Tp_d = xp.where(xp.isfinite(kap_Tp) & (kap_Tp > 0.0), xp.maximum(kap_Tp, 1.0e-35), 1.0e-35)
    dln_kap_dT = (xp.log(kap_Tp_d) - xp.log(kap0_d)) / dT_x[:, None]
    lim_div = 15.0 / T_x[:, None]
    dln_chi_dT[:ks] = xp.clip(xp.where(ok_x & xp.isfinite(dln_kap_dT), dln_kap_dT, 0.0), -lim_div, lim_div)

    return xp.ascontiguousarray(dln_chi_dT, dtype=xp.float64)


def _update_layer_damp(
    layer_damp: np.ndarray,
    dT_raw: np.ndarray,
    dT_prev_raw: Optional[np.ndarray],
    conv_mask: Optional[np.ndarray] = None,
    min_damp: float = 0.25,
    relax: float = 1.15,
) -> np.ndarray:
    """Halve radiative layers' step factor on sign-flipping oscillations; keep convective zone at 1.0."""
    if dT_prev_raw is None:
        out = layer_damp.copy()
    else:
        prod = dT_raw * dT_prev_raw
        out = np.where(
            prod < 0.0,
            np.maximum(layer_damp * 0.5, min_damp),
            np.where(prod > 0.0, np.minimum(layer_damp * relax, 1.0), layer_damp),
        )
    if conv_mask is not None:
        out = np.where(conv_mask, 1.0, out)
    return out


def solve_model_atmosphere(
    Teff: float,
    logg: float,
    abund: AbundanceTable,
    vmicro_kms: float,
    molecules: List[str],
    wl_full_nm: np.ndarray,
    atomic_table: Optional[AtomicOpacityTable],
    mol_tables: Dict[str, MolecularOpacityTable],
    mass_msun: float = 1.0,
    use_gpu: bool = True,
    alpha_mlt: Union[float, str] = ALPHA_MLT,
    n_layers: int = 72,
    geometry: str = "auto",
) -> AtmosphereModel:
    """Solve coupled 1D OS stellar model atmosphere in two wavelength stages.

    geometry: "auto" (plane-parallel for log g >= 4.0, spherical below), "spherical" or "plane-parallel".
    """
    t_start = time.time()
    n_layers_i = int(n_layers)
    if not (20 <= n_layers_i <= 256):
        raise ValueError(f"n_layers must be in [20, 256], got {n_layers}")
    alpha_val, alpha_src = resolve_alpha_mlt(alpha_mlt, Teff, logg, abund.m_h)
    print(f"[Conv] alpha_MLT = {alpha_val:.3f} ({alpha_src})")
    pp = resolve_geometry(geometry, logg)
    geom_name = geometry_label(pp)
    if str(geometry).strip().lower() == "auto":
        geom_why = f"automatic: log g {'>=' if pp else '<'} {PLANE_PARALLEL_LOGG_MIN:.1f}"
    else:
        geom_why = f"forced by geometry={geometry!r}"
    print(f"[Geometry] {geom_name} ({geom_why})")
    eos = EOSSolver(abund)
    using_gpu = bool(use_gpu and gpu_available())
    if using_gpu:
        print(f"[GPU] Using {get_gpu_info()} via CuPy CUDA kernels")
        opacity_engine = GPUOpacityEngine(wl_full_nm, eos, atomic_table, mol_tables)
    else:
        opacity_engine = OpacityEngine(wl_full_nm, eos, atomic_table, mol_tables)

    log_tau_ross, tau_ross = build_tau_ross_grid(n_layers_i)
    Nd = len(tau_ross)
    dlogtau = float(np.median(np.abs(np.diff(log_tau_ross))))
    smooth_thresh = 0.04 * Teff * ((dlogtau / 0.125) ** 2)
    mass_g = mass_msun * M_SUN
    g_const = (10.0 ** float(logg)) if pp else None   # plane-parallel: constant gravity in MLT
    # Switch between divergence equations (tau <= 0.025) and spherical luminosity equations
    k_switch = int(np.searchsorted(tau_ross, 0.025))
    k_switch = max(10, min(k_switch, Nd - 10))

    print(
        f"[Solver] Constructing {geom_name.lower()} gray + convective-adiabatic starting model "
        f"(Teff={Teff:.0f} K, logg={logg:.2f}, N_layers={Nd})..."
    )
    hse = _build_starting_model(
        Teff, logg, mass_msun, tau_ross, opacity_engine, alpha_mlt=alpha_val, plane_parallel=pp
    )
    T_init_start = hse.T.copy()
    T = hse.T.copy()
    P_gas = hse.P_gas.copy()
    r = hse.r.copy()
    g_rad = np.zeros(Nd, dtype=np.float64)

    T_floor = max(450.0, 0.25 * Teff)
    total_iters = 0
    max_flux_err = 1.0
    max_div_err = 1.0

    flux_target_bol = SIGMA_SB * (Teff ** 4)
    stages = [
        ("Stage 1 (Coarse OS)", 4, 200, 5.0e-3, 0.5, 0.07),
        ("Stage 2 (Full OS)", 1, 100, 5.0e-3, 0.5, 0.035),
    ]
    best_stage2_state = None

    def _apply_dT_safe(
        T_base: np.ndarray,
        dT_in: np.ndarray,
        P_cur: np.ndarray,
        r_cur: np.ndarray,
        eos_cur: List[EOSState],
        chi_cur: np.ndarray,
        max_fc_ref: float,
        lim: float,
        g_rad_cur: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        dT_loc = dT_in.copy()
        mr = float(np.max(np.abs(dT_loc / T_base)))
        if mr > lim:
            dT_loc *= lim / mr
        fc_cap = max(10.0 * flux_target_bol, 5.0 * max_fc_ref)
        for _g in range(7):
            T_try = np.maximum(T_base + dT_loc, T_floor)
            if np.max(np.abs(np.diff(T_try[:k_switch], 2))) > smooth_thresh:
                T_sm = T_try.copy()
                T_sm[1 : k_switch] = 0.15 * T_try[0 : k_switch - 1] + 0.70 * T_try[1 : k_switch] + 0.15 * T_try[2 : k_switch + 1]
                T_try = T_sm
            fc_try, _, _, _ = compute_convection_profile(
                T_try,
                P_cur,
                r_cur,
                eos_cur,
                chi_cur,
                mass_g,
                alpha_mlt=alpha_val,
                k_min_conv=0,
                g_rad=g_rad_cur,
                g_const=g_const,
            )
            if float(np.max(fc_try)) <= fc_cap or _g == 6:
                return T_try
            dT_loc *= 0.5
        return np.maximum(T_base + dT_loc, T_floor)

    stage2_converged = False
    for stage_name, stride, max_it, tol_flux, tol_dT, max_rel_step in stages:
        wl_sub = wl_full_nm[::stride]
        w_sub = compute_trapezoidal_weights_cm(wl_sub)
        if using_gpu:
            wl_sub_gpu, w_sub_gpu = opacity_engine.get_subgrid_gpu(stride)
        print(f"[Solver] === {stage_name}: N_lambda={len(wl_sub):,} ===")

        hse_stride = stride
        hse_shift_tol = HSE_SHIFT_R0_TOL
        strict_switch = False   # set in the iteration that turns the r_0 shift off (see the end of the loop body)

        def _ross_stage(_k: int, T_k: float, P_k: float) -> Tuple[EOSState, float]:
            return opacity_engine.rosseland_at_tp(T_k, P_k, stride=hse_stride, with_thermo=False)

        lm_damp = 5.0e-3 if stride == 1 else 2.0e-3
        step_scale = 0.5 if stride == 1 else 1.0
        layer_damp = np.ones(Nd, dtype=np.float64)
        dT_prev_raw: Optional[np.ndarray] = None
        best_score = 1.0e30
        best_div_err = 1.0
        best_flux_err = 1.0
        best_passed_tol = False
        best_converged = False
        last_undamped_dT = float("inf")
        T_best = T.copy()
        P_best = P_gas.copy()
        r_best = r.copy()
        g_rad_best = g_rad.copy()

        prev_score = 1.0e30
        T_prev = T.copy()
        P_prev = P_gas.copy()
        r_prev = r.copy()
        g_rad_prev = g_rad.copy()
        eos_states_prev: Optional[List[EOSState]] = None
        chi_ross_prev: Optional[np.ndarray] = None
        max_fc_prev = 0.0
        J_scaled_prev: Optional[np.ndarray] = None
        res_prev: Optional[np.ndarray] = None
        reject_count = 0
        accepted_iters = 0
        eval_it = 0
        stage_converged = False

        while accepted_iters < max_it and eval_it < max_it + 25:
            eval_it += 1
            total_iters += 1
            # 1) Update spherical HSE + EOS + Rosseland scale
            if atomic_table is not None:
                atomic_table.prefetch(T, P_gas)  # on-demand table: batch-fill cells near last iteration's (T, P)
            opacity_engine.prepare_hse_cache(T, stride=hse_stride)
            hse = integrate_spherical_hse(
                T,
                tau_ross,
                logg,
                g_rad,
                _ross_stage,
                P_gas,
                mass_msun=mass_msun,
                with_thermo=True,
                r_guess=r,
                eos_solver=eos,
                plane_parallel=pp,
                shift_r0_tol=hse_shift_tol,
            )
            P_gas = hse.P_gas
            r = hse.r
            eos_states = hse.eos_states
            rho = np.array([st.rho for st in eos_states], dtype=np.float64)

            # 2) Opacity evaluation across all Nd layers + Planck + Rosseland
            # 3) Solve 1D spherical Feautrier + ALI scattering RT
            if using_gpu:
                kappa_gpu, sigma_gpu = opacity_engine.all_layers_gpu(T, P_gas, eos_states, stride=stride)
                B_lam_gpu, dBdT_gpu = planck_lambda_and_dBdT_gpu(wl_sub_gpu, T)
                chi_ross = compute_rosseland_mean_gpu(kappa_gpu, sigma_gpu, rho, dBdT_gpu, w_sub_gpu)
                rt = solve_spherical_rt_gpu(
                    r,
                    T,
                    rho,
                    wl_sub_gpu,
                    w_sub_gpu,
                    kappa_gpu,
                    sigma_gpu,
                    B_lam_gpu=B_lam_gpu,
                    dBdT_lam_gpu=dBdT_gpu,
                    top_column_mass=float(hse.rhox[0]),
                    plane_parallel=pp,
                )
            else:
                kappa, sigma = opacity_engine.all_layers(T, P_gas, eos_states, stride=stride)
                B_lam, dBdT_lam = planck_lambda_and_dBdT(wl_sub, T)
                chi_ross = compute_rosseland_mean(kappa, sigma, rho, dBdT_lam, w_sub)
                rt = solve_spherical_rt(
                    r, T, rho, wl_sub, w_sub, kappa, sigma, B_lam=B_lam, dBdT_lam=dBdT_lam,
                    top_column_mass=float(hse.rhox[0]), plane_parallel=pp,
                )

            # 4) Henyey MLT convection (gated to photosphere/interior m >= k_switch)
            F_conv_mid, _, F_conv_layer_cur, v_conv_layer_cur = compute_convection_profile(
                T, P_gas, r, eos_states, chi_ross, mass_g, alpha_mlt=alpha_val, k_min_conv=0, g_rad=g_rad,
                g_const=g_const,
            )

            # 5) Hybrid Nd-equation residual
            res, max_div_err, max_flux_err = _compute_hybrid_residual(
                T, r, hse.R1, Teff, k_switch, rt, F_conv_mid, plane_parallel=pp
            )
            eos_all_ok = all(st.converged and (not st.thermo_clamped) for st in eos_states)
            score, _, passes_tol = _stage_convergence_score(max_flux_err, max_div_err, tol_flux)
            state_finite = bool(
                np.all(np.isfinite(res))
                and np.all(np.isfinite(T))
                and np.all(np.isfinite(P_gas))
                and np.all(np.isfinite(r))
                and math.isfinite(score)
            )
            if not state_finite:
                passes_tol = False
                score = float("inf")
                max_flux_err = float("inf")
                max_div_err = float("inf")

            t_tau1_it = float(np.interp(0.0, log_tau_ross, T))
            n_scat_unconv_it = int(getattr(rt, "n_scat_unconv", 0))
            scat_tag = f"  scat_unconv={n_scat_unconv_it}" if n_scat_unconv_it > 0 else ""
            print(
                f"  iter {eval_it:2d}: max|div|={max_div_err*100:6.2f}%  "
                f"max|flux|={max_flux_err*100:6.2f}%  "
                f"T_top={T[0]:.1f} K  T(tau=1)={t_tau1_it:.1f} K  z0/R1={(r[0]-hse.R1)/hse.R1:.3f}{scat_tag}"
            )

            def _record_best(is_conv: bool) -> None:
                nonlocal best_score, best_div_err, best_flux_err, best_passed_tol, best_converged
                nonlocal T_best, P_best, r_best, g_rad_best, best_stage2_state
                best_score = score
                best_div_err = max_div_err
                best_flux_err = max_flux_err
                best_passed_tol = passes_tol
                best_converged = is_conv
                T_best = T.copy()
                P_best = P_gas.copy()
                r_best = r.copy()
                g_rad_best = g_rad.copy()
                if stride == 1:
                    h_surf_cpu = (
                        np.asarray(rt.H_surf_lam_gpu.get(), dtype=np.float64)
                        if using_gpu
                        else rt.H_surf_lam.copy()
                    )
                    rt_cpu = SimpleNamespace(
                        g_rad=rt.g_rad.copy(),
                        F_rad_mid=rt.F_rad_mid.copy(),
                        pradk=float(rt.pradk),
                        P_rad=rt.P_rad.copy(),
                        q_rad=rt.q_rad.copy(),
                        q_thermal=rt.q_thermal.copy(),
                        n_scat_unconv=int(getattr(rt, "n_scat_unconv", 0)),
                    )
                    best_stage2_state = (
                        hse,
                        chi_ross.copy(),
                        rt_cpu,
                        F_conv_mid.copy(),
                        F_conv_layer_cur.copy(),
                        v_conv_layer_cur.copy(),
                        max_div_err,
                        max_flux_err,
                        h_surf_cpu,
                        g_rad.copy(),
                    )

            # Adaptive Levenberg-Marquardt backtracking check (evaluated before acceptance/convergence)
            bad_step = _should_reject_step(
                eval_it,
                J_scaled_prev is not None,
                passes_tol,
                prev_score,
                score,
                best_score=best_score,
            )
            top_converged = (
                eval_it >= 2
                and not bad_step
                and math.isfinite(last_undamped_dT)
                and last_undamped_dT < tol_dT
                and passes_tol
                and eos_all_ok
            )
            if top_converged and stride == 1 and hse.r0_shortcut:
                # Converged, but this iteration's HSE used the r_0 shift: confirm with strict HSE before stopping
                top_converged = False
                hse_shift_tol = 0.0
                strict_switch = True
                print(f"    -> converged with the r0 shift (mismatch {hse.r0_rel_err:.1e} R1); confirming with strict HSE")
            if _is_better_snapshot(
                passes_tol,
                score,
                best_passed_tol,
                best_score,
                converged=top_converged,
                best_converged=best_converged,
            ):
                _record_best(top_converged)

            if top_converged:
                print(
                    f"[Solver] {stage_name} converged in {eval_it} iterations "
                    f"(undamped dT={last_undamped_dT:.2f} K < {tol_dT:.2f} K)!"
                )
                stage_converged = True
                break

            if bad_step:
                reject_count += 1
                if reject_count > 6:
                    print(f"    -> step rejected {reject_count} times consecutively; stopping stage at best state")
                    break
                lm_damp = min(lm_damp * 5.0, 100.0)
                step_scale = max(step_scale * 0.5, 0.02)
                dT_prev_raw = None
                du_back = _solve_lm_step(J_scaled_prev, res_prev, lm_damp)  # type: ignore
                if not np.all(np.isfinite(du_back)):
                    print(f"    -> non-finite backtracking LM step at iter {eval_it}; stopping stage at best state")
                    last_undamped_dT = float("inf")
                    break
                dT_back = du_back * T_prev * step_scale * layer_damp
                lim = max_rel_step * step_scale
                T_back = _apply_dT_safe(
                    T_prev,
                    dT_back,
                    P_prev,
                    r_prev,
                    eos_states_prev,  # type: ignore
                    chi_ross_prev,    # type: ignore
                    max_fc_prev,
                    lim,
                    g_rad_cur=g_rad_prev,
                )
                if not np.all(np.isfinite(T_back)):
                    print(f"    -> non-finite backtracking T at iter {eval_it}; stopping stage at best state")
                    last_undamped_dT = float("inf")
                    break
                T = T_back
                last_undamped_dT = _undamped_dT_metric(
                    du_back, T_prev, T, step_scale, layer_damp=layer_damp
                )
                if lm_damp > 5.0e-3:
                    du_base_prev = _solve_lm_step(J_scaled_prev, res_prev, 5.0e-4)  # type: ignore
                    if np.all(np.isfinite(du_base_prev)):
                        last_undamped_dT = max(last_undamped_dT, float(np.max(np.abs(du_base_prev * T_prev))))
                    else:
                        last_undamped_dT = float("inf")
                P_gas = P_prev.copy()
                r = r_prev.copy()
                g_rad = g_rad_prev.copy()
                print(f"    -> step rejected (LM damp={lm_damp:.2e}, scale={step_scale:.2f}), retrying from prev state")
                continue

            accepted_iters += 1

            reject_count = 0
            lm_damp = max(lm_damp * 0.5, 5.0e-4)
            step_scale = min(step_scale * 1.25, 1.0)
            g_rad_next = 0.5 * g_rad + 0.5 * np.clip(rt.g_rad, 0.0, 0.90 * G_GRAV * mass_g / (r * r))

            # 6) Assemble Nd x Nd radiative VEF + convective Jacobian
            use_dln_jac = score < 0.06
            if using_gpu:
                dln_chi_dT_gpu = (
                    _compute_dln_chi_dT(
                        T,
                        P_gas,
                        eos_states,
                        chi_ross,
                        eos,
                        opacity_engine,
                        stride,
                        k_switch,
                        True,
                        wl_sub_gpu,
                        w_sub_gpu,
                        kappa_gpu,
                        sigma_gpu,
                        B_lam_gpu,
                        dBdT_gpu,
                    )
                    if use_dln_jac
                    else None
                )
                J_rad = build_vef_jacobian_gpu(
                    np.ascontiguousarray(r, dtype=np.float64),
                    float(hse.R1),
                    float(Teff),
                    int(k_switch),
                    kappa_gpu,
                    sigma_gpu,
                    rt.dBdT_lam_gpu,
                    rt.J_lam_gpu,
                    rt.K_lam_gpu,
                    rt.H_surf_lam_gpu,
                    w_sub_gpu,
                    np.maximum(rt.q_thermal, 1.0e-30),
                    B_lam_gpu=B_lam_gpu,
                    dln_chi_dT_gpu=dln_chi_dT_gpu,
                    plane_parallel=pp,
                )
            else:
                dln_chi_dT = (
                    np.asarray(
                        _compute_dln_chi_dT(
                            T,
                            P_gas,
                            eos_states,
                            chi_ross,
                            eos,
                            opacity_engine,
                            stride,
                            k_switch,
                            False,
                            wl_sub,
                            w_sub,
                            kappa,
                            sigma,
                            B_lam,
                            dBdT_lam,
                        ),
                        dtype=np.float64,
                    )
                    if use_dln_jac
                    else np.zeros((1, 1), dtype=np.float64)
                )
                J_rad = _build_vef_jacobian_numba(
                    np.ascontiguousarray(r, dtype=np.float64),
                    float(hse.R1),
                    float(Teff),
                    int(k_switch),
                    np.ascontiguousarray(kappa, dtype=np.float64),
                    np.ascontiguousarray(sigma, dtype=np.float64),
                    np.ascontiguousarray(B_lam, dtype=np.float64),
                    np.ascontiguousarray(dBdT_lam, dtype=np.float64),
                    dln_chi_dT,
                    np.ascontiguousarray(rt.J_lam, dtype=np.float64),
                    np.ascontiguousarray(rt.K_lam, dtype=np.float64),
                    np.ascontiguousarray(rt.H_surf_lam, dtype=np.float64),
                    w_sub,
                    np.maximum(rt.q_thermal, 1.0e-30),
                    SIGMA_SB,
                    pp,
                )
            J_conv = _compute_convective_jacobian(
                T,
                P_gas,
                r,
                hse.R1,
                Teff,
                k_switch,
                eos_states,
                chi_ross,
                mass_g,
                rt.q_thermal,
                alpha_mlt=alpha_val,
                g_rad=g_rad,
                plane_parallel=pp,
            )
            J_tot = J_rad + J_conv

            J_scaled = J_tot * T[None, :]
            jac_finite = bool(np.all(np.isfinite(J_tot))) and bool(np.all(np.isfinite(res)))
            du = _solve_lm_step(J_scaled, res, lm_damp) if jac_finite else np.full(Nd, np.nan, dtype=np.float64)
            if jac_finite and (not np.all(np.isfinite(du))):
                lm_retry = min(max(lm_damp * 10.0, 1.0), 100.0)
                du = _solve_lm_step(J_scaled, res, lm_retry)
            if not (jac_finite and np.all(np.isfinite(du))):
                print(f"    -> non-finite Jacobian/LM step at iter {eval_it}; stopping stage at best state")
                last_undamped_dT = float("inf")
                break

            dT_raw = du * T
            r_mid_damp = 0.5 * (r[:-1] + r[1:])
            flux_local_damp = flux_target_bol * (1.0 if pp else ((hse.R1 / r_mid_damp) ** 2))
            conv_mask = np.zeros(Nd, dtype=bool)
            conv_if = F_conv_mid > 1.0e-4 * flux_local_damp
            conv_mask[:-1] |= conv_if
            conv_mask[1:] |= conv_if
            layer_damp = _update_layer_damp(layer_damp, dT_raw, dT_prev_raw, conv_mask=conv_mask)
            dT = dT_raw * step_scale * layer_damp
            max_fc_cur = float(np.max(F_conv_mid))
            T_new = _apply_dT_safe(
                T, dT, P_gas, r, eos_states, chi_ross, max_fc_cur, max_rel_step, g_rad_cur=g_rad
            )
            if not np.all(np.isfinite(T_new)):
                print(f"    -> non-finite T_new at iter {eval_it}; stopping stage at best state")
                last_undamped_dT = float("inf")
                break

            prev_score = score
            T_prev = T.copy()
            P_prev = P_gas.copy()
            r_prev = r.copy()
            g_rad_prev = g_rad.copy()
            eos_states_prev = eos_states
            chi_ross_prev = chi_ross.copy()
            max_fc_prev = max_fc_cur
            J_scaled_prev = J_scaled
            res_prev = res.copy()

            undamped_dT = _undamped_dT_metric(du, T, T_new, step_scale, layer_damp=layer_damp)
            if lm_damp > 5.0e-3 and passes_tol and eos_all_ok and math.isfinite(undamped_dT) and undamped_dT < tol_dT:
                du_base = _solve_lm_step(J_scaled, res, 5.0e-4)
                if np.all(np.isfinite(du_base)):
                    undamped_dT = max(undamped_dT, float(np.max(np.abs(du_base * T))))
                else:
                    undamped_dT = float("inf")
            if math.isfinite(undamped_dT) and undamped_dT < tol_dT and passes_tol and eos_all_ok:
                if stride == 1 and hse.r0_shortcut:
                    # Converged, but this iteration's HSE used the r_0 shift: take the step and confirm with strict HSE
                    # (the message is printed once: the first check above may already have made the switch)
                    if not strict_switch:
                        print(
                            f"    -> converged with the r0 shift (mismatch {hse.r0_rel_err:.1e} R1); "
                            "confirming with strict HSE"
                        )
                    hse_shift_tol = 0.0
                    strict_switch = True
                else:
                    if _is_better_snapshot(
                        passes_tol,
                        score,
                        best_passed_tol,
                        best_score,
                        converged=True,
                        best_converged=best_converged,
                    ):
                        _record_best(True)
                    print(
                        f"[Solver] {stage_name} converged in {eval_it} iterations "
                        f"(undamped dT={undamped_dT:.2f} K < {tol_dT:.2f} K)!"
                    )
                    stage_converged = True
                    break
            T = T_new
            g_rad = g_rad_next
            last_undamped_dT = undamped_dT
            dT_prev_raw = dT_raw.copy()
            if strict_switch:
                # The next iteration is the first with strict HSE. Its residual must not be judged against this
                # shortcut iteration (no step rejection / backtracking with the shortcut Jacobian), and it may only
                # converge on its own Newton step (second convergence check), not on this iteration's step size.
                # The layer damping starts afresh (no sign-flip test against the shortcut step), and the best-state
                # ranking too, so the first strict iteration with a finite score replaces the shortcut best state
                # (scores under the two HSE solutions are not comparable). The shortcut snapshot stays only as a
                # fallback for a stage that ends with no finite strict iteration; it is then re-integrated strictly.
                strict_switch = False
                J_scaled_prev = None
                prev_score = 1.0e30
                last_undamped_dT = float("inf")
                dT_prev_raw = None
                best_score = 1.0e30
                best_passed_tol = False
                best_converged = False

        if not stage_converged:
            print(
                f"[Solver] {stage_name} stopped without full convergence "
                f"(best max|div|={best_div_err*100:.2f}%, best max|flux|={best_flux_err*100:.2f}%)."
            )
        if stride == 1:
            stage2_converged = stage_converged

        # Hand best state from this stage to the next stage / final evaluation
        T = T_best.copy()
        P_gas = P_best.copy()
        r = r_best.copy()
        g_rad = g_rad_best.copy()
        opacity_engine.clear_hse_cache()

    # Final consistent HSE + EOS evaluation at converged T. Reuse the Stage 2 best snapshot only if its HSE was solved
    # strictly; a snapshot made with the r_0 shift shortcut is re-integrated (g(r) would be off by up to ~2e-3).
    if best_stage2_state is not None and best_stage2_state[0].r0_shortcut:
        print(
            f"[Solver] Final HSE re-integrated strictly (best Stage 2 state used the r0 shift, "
            f"mismatch {best_stage2_state[0].r0_rel_err:.1e} R1)."
        )
        best_stage2_state = None
    if best_stage2_state is not None:
        (
            hse,
            chi_ross,
            rt_final,
            F_conv_mid,
            F_conv_layer,
            v_conv_layer,
            max_div_err,
            max_flux_err,
            H_surf_lam_cpu,
            g_rad_used,
        ) = best_stage2_state
        eos_states = hse.eos_states
        P_gas = hse.P_gas
        r = hse.r
        rho = np.array([st.rho for st in eos_states], dtype=np.float64)
        P_e = np.array([st.P_e for st in eos_states], dtype=np.float64)
        n_e = np.array([st.n_e for st in eos_states], dtype=np.float64)
        v_sound = np.array([st.v_sound for st in eos_states], dtype=np.float64)
    else:
        def _ross_final(_k: int, T_k: float, P_k: float) -> Tuple[EOSState, float]:
            return opacity_engine.rosseland_at_tp(T_k, P_k, stride=1, with_thermo=False)

        opacity_engine.prepare_hse_cache(T, stride=1)
        hse = integrate_spherical_hse(
            T,
            tau_ross,
            logg,
            g_rad,
            _ross_final,
            P_gas,
            mass_msun=mass_msun,
            with_thermo=True,
            r_guess=r,
            eos_solver=eos,
            plane_parallel=pp,
        )
        opacity_engine.clear_hse_cache()
        eos_states = hse.eos_states
        P_gas = hse.P_gas
        r = hse.r
        rho = np.array([st.rho for st in eos_states], dtype=np.float64)
        P_e = np.array([st.P_e for st in eos_states], dtype=np.float64)
        n_e = np.array([st.n_e for st in eos_states], dtype=np.float64)
        v_sound = np.array([st.v_sound for st in eos_states], dtype=np.float64)

        if using_gpu:
            wl_f_gpu, w_f_gpu = opacity_engine.get_subgrid_gpu(1)
            kap_fg, sig_fg = opacity_engine.all_layers_gpu(T, P_gas, eos_states, stride=1)
            B_fg, dBdT_fg = planck_lambda_and_dBdT_gpu(wl_f_gpu, T)
            chi_ross = compute_rosseland_mean_gpu(kap_fg, sig_fg, rho, dBdT_fg, w_f_gpu)
            rt_final = solve_spherical_rt_gpu(
                r, T, rho, wl_f_gpu, w_f_gpu, kap_fg, sig_fg, B_lam_gpu=B_fg, dBdT_lam_gpu=dBdT_fg,
                top_column_mass=float(hse.rhox[0]), plane_parallel=pp,
            )
            H_surf_lam_cpu = np.asarray(rt_final.H_surf_lam_gpu.get(), dtype=np.float64)
        else:
            w_full = compute_trapezoidal_weights_cm(wl_full_nm)
            kappa_f, sigma_f = opacity_engine.all_layers(T, P_gas, eos_states, stride=1)
            B_full, dBdT_full = planck_lambda_and_dBdT(wl_full_nm, T)
            chi_ross = compute_rosseland_mean(kappa_f, sigma_f, rho, dBdT_full, w_full)
            rt_final = solve_spherical_rt(
                r, T, rho, wl_full_nm, w_full, kappa_f, sigma_f, B_lam=B_full, dBdT_lam=dBdT_full,
                top_column_mass=float(hse.rhox[0]), plane_parallel=pp,
            )
            H_surf_lam_cpu = rt_final.H_surf_lam
        F_conv_mid, _, F_conv_layer, v_conv_layer = compute_convection_profile(
            T, P_gas, r, eos_states, chi_ross, mass_g, alpha_mlt=alpha_val, k_min_conv=0, g_rad=g_rad,
            g_const=g_const,
        )
        _, max_div_err, max_flux_err = _compute_hybrid_residual(
            T, r, hse.R1, Teff, k_switch, rt_final, F_conv_mid, plane_parallel=pp
        )
        g_rad_used = g_rad.copy()

    tol_flux_s2 = stages[-1][3]
    _, _, final_passes_tol = _stage_convergence_score(max_flux_err, max_div_err, tol_flux_s2)
    failed_eos = [k for k, st in enumerate(eos_states) if (not st.converged) or st.thermo_clamped]
    if failed_eos:
        worst_eos_err = max(
            (st.max_err if math.isfinite(st.max_err) else math.inf) for st in eos_states
        )
        print(
            f"[Solver] WARNING: EOS failed or clamped thermodynamics in {len(failed_eos)}/{Nd} "
            f"layer(s) (layers={failed_eos[:8]}, worst max_err={worst_eos_err:.3e}); "
            "marking model NOT CONVERGED."
        )
    r0_failed = (not pp) and (not hse.r0_converged) and hse.r0_rel_err > HSE_R0_FINAL_TOL
    if not pp and not hse.r0_converged:
        print(
            f"[Solver] {'WARNING: ' if r0_failed else ''}Final HSE: r0 iteration stopped at "
            f"r(tau_Ross=1) - R1 = {hse.r0_rel_err:.1e} R1"
            + ("; marking model NOT CONVERGED." if r0_failed else f" (< {HSE_R0_FINAL_TOL:.0e}, accepted).")
        )
    final_converged = bool(stage2_converged and final_passes_tol and (not failed_eos) and (not r0_failed))

    cont_grid = (opacity_engine.wl_full_nm, opacity_engine._cont_logT_grid, opacity_engine._cont_table)
    wl_500 = np.array([500.0], dtype=np.float64)
    chi5_vol = np.empty(Nd, dtype=np.float64)
    for k in range(Nd):
        kap5, sig5 = compute_continuum_opacity(wl_500, eos_states[k], cont_grid=cont_grid)
        chi5_vol[k] = float(kap5[0] + sig5[0])
    g5 = chi5_vol / np.maximum(rho * chi_ross, 1.0e-35)
    tau_500_arr = np.empty(Nd, dtype=np.float64)
    tau_500_arr[0] = tau_ross[0] * g5[0]
    for k in range(1, Nd):
        tau_500_arr[k] = tau_500_arr[k - 1] + 0.5 * (g5[k - 1] + g5[k]) * (tau_ross[k] - tau_ross[k - 1])
    
    target_lgtau = (-4.0, -1.0, 0.0, 1.0)
    sel_indices = sorted({int(np.argmin(np.abs(log_tau_ross - lg_t))) for lg_t in target_lgtau})
    bd_stride = 4 if len(wl_full_nm) >= 4 else 1
    bd_sl = slice(None, None, bd_stride)
    wl_bd = np.ascontiguousarray(wl_full_nm[bd_sl], dtype=np.float64)

    n_sel = len(sel_indices)
    kap_cont_bd = np.empty((n_sel, len(wl_bd)), dtype=np.float64)
    kap_atom_bd = np.zeros((n_sel, len(wl_bd)), dtype=np.float64)
    kap_mol_bd = np.zeros((n_sel, len(wl_bd)), dtype=np.float64)
    sig_scat_bd = np.empty((n_sel, len(wl_bd)), dtype=np.float64)

    # Per-molecule ranking at each breakdown layer (top N by dB/dT-weighted mean opacity per gram)
    n_mol_top = 10
    mol_top_names = np.full((n_sel, n_mol_top), "", dtype=object)
    mol_top_kmean = np.full((n_sel, n_mol_top), np.nan, dtype=np.float64)
    mol_top_share = np.full((n_sel, n_mol_top), np.nan, dtype=np.float64)
    mol_top_dlog_ross = np.full((n_sel, n_mol_top), np.nan, dtype=np.float64)
    chi_ross_bd = np.full(n_sel, np.nan, dtype=np.float64)
    w_bd = compute_trapezoidal_weights_cm(wl_bd)
    _, dBdT_bd = planck_lambda_and_dBdT(wl_bd, np.asarray(T[sel_indices], dtype=np.float64))

    for i_s, k_idx in enumerate(sel_indices):
        tk = float(T[k_idx])
        pk = float(P_gas[k_idx])
        stk = eos_states[k_idx]
        kc, sc = compute_continuum_opacity(wl_bd, stk, cont_grid=cont_grid)
        kap_cont_bd[i_s] = kc
        sig_scat_bd[i_s] = sc
        if atomic_table is not None:
            kap_atom_bd[i_s] = atomic_table.evaluate(tk, pk, lam_slice=bd_sl)
        mol_sum = np.zeros_like(wl_bd)
        mol_parts: Dict[str, np.ndarray] = {}
        for m_name, mtab in mol_tables.items():
            nm = stk.n_mol.get(m_name, 0.0)
            if nm > 1.0e-20:
                k_m = nm * mtab.cross_section(tk, pk, lam_slice=bd_sl)
                mol_parts[m_name] = k_m
                mol_sum += k_m
        kap_mol_bd[i_s] = mol_sum

        wr = dBdT_bd[i_s] * w_bd
        wr_sum = float(np.sum(wr))
        rho_k = max(float(rho[k_idx]), 1.0e-300)
        chi_tot = kap_cont_bd[i_s] + sig_scat_bd[i_s] + kap_atom_bd[i_s] + mol_sum
        inv_sum_tot = float(np.sum(wr / np.maximum(chi_tot, 1.0e-300)))
        if wr_sum > 0.0 and inv_sum_tot > 0.0:
            chi_ross_bd[i_s] = wr_sum / inv_sum_tot / rho_k
        if mol_parts and wr_sum > 0.0:
            kmean_all = {m: float(np.sum(wr * kv)) / wr_sum / rho_k for m, kv in mol_parts.items()}
            kmean_tot = max(sum(kmean_all.values()), 1.0e-300)
            ranked = sorted(kmean_all.items(), key=lambda it: it[1], reverse=True)[:n_mol_top]
            for j, (m_name, km) in enumerate(ranked):
                mol_top_names[i_s, j] = m_name
                mol_top_kmean[i_s, j] = km
                mol_top_share[i_s, j] = 100.0 * km / kmean_tot
                # Change in log10(chi_Ross) if this molecule alone were removed (captures band overlap)
                inv_sum_wo = float(np.sum(wr / np.maximum(chi_tot - mol_parts[m_name], 1.0e-300)))
                if inv_sum_tot > 0.0 and inv_sum_wo > 0.0:
                    mol_top_dlog_ross[i_s, j] = math.log10(inv_sum_tot / inv_sum_wo)

    opacity_breakdown_data = {
        "layer_idx": np.asarray(sel_indices, dtype=np.int32),
        "log_tau_ross": log_tau_ross[sel_indices],
        "T": T[sel_indices],
        "wl_nm": wl_bd,
        "kappa_cont": kap_cont_bd,
        "kappa_atom": kap_atom_bd,
        "kappa_mol": kap_mol_bd,
        "sigma_scat": sig_scat_bd,
        "chi_ross": chi_ross_bd,
        "mol_top_names": mol_top_names,
        "mol_top_kmean": mol_top_kmean,
        "mol_top_share_pct": mol_top_share,
        "mol_top_dlog_ross": mol_top_dlog_ross,
    }

    if atomic_table is not None and len(atomic_table.T_grid) > 0 and len(atomic_table.logP_grid) > 0:
        T_lo_a, T_hi_a = float(atomic_table.T_grid[0]), float(atomic_table.T_grid[-1])
        lP_lo_a, lP_hi_a = float(atomic_table.logP_grid[0]), float(atomic_table.logP_grid[-1])
        logP_arr_a = np.log10(np.maximum(P_gas, 1.0e-30))
        n_T_out = int(np.sum((T < T_lo_a) | (T > T_hi_a)))
        n_P_out = int(np.sum((logP_arr_a < lP_lo_a) | (logP_arr_a > lP_hi_a)))
        if n_T_out > 0 or n_P_out > 0:
            print(
                f"[Solver] WARNING: Atomic line table bounds exceeded (T_out={n_T_out}/{Nd} outside "
                f"[{T_lo_a:.0f}, {T_hi_a:.0f}] K; logP_out={n_P_out}/{Nd} outside "
                f"[{lP_lo_a:.2f}, {lP_hi_a:.2f}]); boundary values are clamped."
            )

    h5_ext_mols: List[str] = []
    h5_ext_limits: List[float] = []
    for m_name, mtab in mol_tables.items():
        t_nat = getattr(mtab, "t_native_max", None)
        if t_nat is not None and float(t_nat) > 0.0 and np.any(T > float(t_nat)):
            h5_ext_mols.append(m_name)
            h5_ext_limits.append(float(t_nat))
    if h5_ext_mols:
        t_lim = min(h5_ext_limits)
        n_hi = int(np.count_nonzero(T > t_lim))
        t_max_cur = float(np.max(T))
        print(
            f"[ExoMol] WARNING: {n_hi}/{Nd} layers exceed {t_lim:.0f} K (max T={t_max_cur:.0f} K); "
            f"ExoMolOP .h5 tables ({', '.join(h5_ext_mols)}) use high-T extrapolation above {t_lim:.0f} K."
        )

    n_scat_unconv_final = int(getattr(rt_final, "n_scat_unconv", 0))
    if n_scat_unconv_final > 0:
        print(
            f"[Solver] WARNING: {n_scat_unconv_final} wavelength(s) hit the ALI scattering "
            "iteration cap (400) in the final RT solve."
        )

    status_str = "CONVERGED" if final_converged else "NOT CONVERGED"
    t_tau1_fin = float(np.interp(0.0, log_tau_ross, T))
    logpg_tau1_fin = float(np.interp(0.0, log_tau_ross, np.log10(np.maximum(P_gas, 1.0e-30))))
    print(
        f"[Solver] Complete in {time.time() - t_start:.1f}s ({total_iters} iters) [{status_str}]: "
        f"max|div|={max_div_err*100:.2f}%, max|flux|={max_flux_err*100:.2f}%, "
        f"T(tau=1)={t_tau1_fin:.1f} K, logPg(tau=1)={logpg_tau1_fin:.3f}"
    )

    return AtmosphereModel(
        teff=float(Teff),
        logg=float(logg),
        mass_msun=float(mass_msun),
        abund=abund,
        vmicro_kms=float(vmicro_kms),
        molecules=list(molecules),
        log_tau_ross=log_tau_ross,
        tau_ross=tau_ross,
        r=r,
        R1=hse.R1,
        rhox=hse.rhox,
        T=T,
        P_gas=P_gas,
        P_e=P_e,
        n_e=n_e,
        rho=rho,
        chi_ross=chi_ross,
        g_rad=g_rad_used,
        F_rad_mid=rt_final.F_rad_mid,
        F_conv_mid=F_conv_mid,
        F_conv_layer=F_conv_layer,
        v_conv_layer=v_conv_layer,
        v_sound=v_sound,
        pradk=rt_final.pradk,
        P_rad=rt_final.P_rad,
        n_iterations=total_iters,
        max_flux_err_pct=max_flux_err * 100.0,
        max_div_err_pct=max_div_err * 100.0,
        wl_nm=wl_full_nm,
        H_surf_lam=H_surf_lam_cpu,
        eos_states=eos_states,
        converged=final_converged,
        T_init=T_init_start,
        tau_500=tau_500_arr,
        opacity_breakdown=opacity_breakdown_data,
        q_rad=rt_final.q_rad.copy(),
        q_thermal=rt_final.q_thermal.copy(),
        alpha_mlt=alpha_val,
        alpha_mlt_source=alpha_src,
        n_scat_unconv=n_scat_unconv_final,
        plane_parallel=pp,
    )
