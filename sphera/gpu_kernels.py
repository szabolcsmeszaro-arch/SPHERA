"""GPU acceleration (CuPy + FP64 CUDA C++ RawKernels) for opacity, spherical RT, and VEF Jacobian.

Automatically initializes CuPy with bundled CUDA 12.x toolkit DLLs (if present) and
provides transparent fallback detection via ``gpu_available()`` so CPU-only machines
continue to run identically.
"""

from dataclasses import dataclass
import gc
import glob
import os
import site
from typing import Dict, List, Optional, Tuple
import warnings
import numpy as np

from .atomic_opacity import AtomicOpacityTable
from .constants import C_LIGHT, PI, SIGMA_SB
from .continuum import H2M_JOHN_LAM_A
from .cpu_kernels import L_CONT_STRIDE, LayerGridIndexCache, pack_layer_params, pack_single_layer_into
from .eos_chemistry import EOSState, EOSSolver
from .exomol_opacity import MolecularOpacityTable
from .modern_physics_data import N_CONT_CHANNELS, get_continuum_grid_table
from .radiative_transfer import build_rays, compute_trapezoidal_weights_cm

# ---------------------------------------------------------------------------
# CuPy / CUDA runtime discovery (supports pip nvidia-*-cu12 bundled DLLs)
# ---------------------------------------------------------------------------
_CUDA_INIT_DONE = False
_HAS_GPU = False
_GPU_INFO = "CPU only"
_cp = None
_DLL_HANDLES = []


def _init_cuda() -> bool:
    global _CUDA_INIT_DONE, _HAS_GPU, _GPU_INFO, _cp
    if _CUDA_INIT_DONE:
        return _HAS_GPU
    _CUDA_INIT_DONE = True

    try:
        cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".cupy_cache"))
        os.makedirs(cache_dir, exist_ok=True)
        os.environ.setdefault("CUPY_CACHE_DIR", cache_dir)

        for sp in site.getsitepackages():
            nvrtc_dir = os.path.join(sp, "nvidia", "cuda_nvrtc")
            if os.path.isdir(nvrtc_dir) and not os.environ.get("CUDA_PATH"):
                os.environ["CUDA_PATH"] = nvrtc_dir
            for bd in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
                if os.path.isdir(bd):
                    if hasattr(os, "add_dll_directory"):
                        try:
                            _DLL_HANDLES.append(os.add_dll_directory(bd))
                        except OSError:
                            pass
                    path_cur = os.environ.get("PATH", "")
                    if bd not in path_cur:
                        os.environ["PATH"] = bd + os.pathsep + path_cur

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="CUDA path could not be detected.*")
            import cupy as cp  # type: ignore

        n_dev = cp.cuda.runtime.getDeviceCount()
        if n_dev <= 0:
            return False

        dev = cp.cuda.Device(0)
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props["name"].decode("utf-8", errors="replace")
        cc_major = int(props["major"])
        cc_minor = int(props["minor"])
        cc = f"{cc_major}.{cc_minor}"
        if cc_major < 6:
            _HAS_GPU = False
            _GPU_INFO = f"CPU fallback ({name} CC {cc} < 6.0 lacks native FP64 atomicAdd)"
            return False
        vram_gb = dev.mem_info[1] / 1.0e9
        _cp = cp
        _HAS_GPU = True
        _GPU_INFO = f"{name} ({vram_gb:.1f} GB VRAM, sm_{cc_major}{cc_minor}, CC {cc})"
        return True
    except Exception as exc:
        _HAS_GPU = False
        _GPU_INFO = f"CPU fallback ({type(exc).__name__}: {exc})"
        return False


def gpu_available() -> bool:
    """Return True if a usable CUDA GPU and CuPy/NVRTC toolchain are available."""
    return _init_cuda()


def get_gpu_info() -> str:
    """Return human-readable GPU device summary or fallback reason."""
    _init_cuda()
    return _GPU_INFO


def gpu_memory_gb() -> Optional[Tuple[float, float]]:
    """(free, total) device memory in GB as the CUDA driver reports it, or None without a usable GPU.

    "Free" is device-wide: memory held by other programs on the same GPU (another SPHERA run, a 3D simulation, a
    Jupyter/Spyder kernel) is already subtracted."""
    if not _init_cuda():
        return None
    try:
        free_b, total_b = _cp.cuda.runtime.memGetInfo()
        return free_b / 1.0e9, total_b / 1.0e9
    except Exception:
        return None


def gpu_pool_gb() -> float:
    """GB held by CuPy's device memory pool (SPHERA's own GPU arrays plus freed blocks kept for reuse).

    The pool keeps freed blocks until ``free_all_blocks()`` (called when a GPUOpacityEngine is built), so at the end
    of a model this is close to the peak SPHERA needed during that model."""
    if _cp is None:
        return 0.0
    try:
        return _cp.get_default_memory_pool().total_bytes() / 1.0e9
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# CUDA C++ RawKernel Sources (all radiative transfer & continuum in FP64)
# ---------------------------------------------------------------------------
_CONT_DEVICE_HELPERS = r"""
#define C_LIGHT_D 2.99792458e10
#define H_PLANCK_D 6.62607015e-27
#define K_BOLTZ_D 1.380649e-16
#define C2_CM_K_D (H_PLANCK_D * C_LIGHT_D / K_BOLTZ_D)
#define EV_TO_ERG_D 1.602176634e-12
#define RYD_EV_D 13.605693122994
#define RYD_H_EV_D 13.598287264286833
#define RYD_ERG_D (RYD_EV_D * EV_TO_ERG_D)
#define SIGMA_THOMSON_D 6.6524587321e-25
#define A0_BOHR_D 5.29177210903e-9
#define E_CH_D 4.80320471257e-10
#define FOUR_PI_OVER_3_D 4.1887902047863905
#define E_2RYD_CONST_D ((H_PLANCK_D * C_LIGHT_D) / (2.0 * RYD_ERG_D))
#define L_CONT_STRIDE 41
#define ATOM_IDX_STRIDE 7
#define N_CONT_CH 41

__device__ __forceinline__ double hummer_mihalas_w_dev(
    double T, double n_eff, double n_h1, double n_he1, double n_e
) {
    if (n_eff <= 0.5) return 1.0;
    double n2 = n_eff * n_eff;
    double r_level = sqrt(2.5 * n2 * n2 + 0.5 * n2) * A0_BOHR_D;
    double d_h = r_level + 1.7320508075688772 * A0_BOHR_D;
    double d_he = r_level + 1.02 * A0_BOHR_D;
    double neutral_term = n_h1 * (d_h * d_h * d_h) + n_he1 * (d_he * d_he * d_he);
    double K = 1.0;
    if (n_eff > 3.0) {
        double r = n_eff / (n_eff + 1.0);
        K = (16.0 / 3.0) * (r * r) * ((n_eff + 7.0 / 6.0) / (n2 + n_eff + 0.5));
    }
    double chi = RYD_ERG_D / n2;
    double e2_sqk = (E_CH_D * E_CH_D) / (chi * sqrt(K));
    double charged_term = 16.0 * (e2_sqk * e2_sqk * e2_sqk) * n_e;
    double arg = FOUR_PI_OVER_3_D * (neutral_term + charged_term);
    if (arg >= 300.0) return 0.0;
    return exp(-arg);
}

// H I Kramers bound-free levels n = 7..40: wavelength-independent per-layer factors, computed once per
// thread block (one layer) into shared memory. Same expressions and operation order as the former inline loop.
#define HBF_N_LO 7
#define HBF_NLEV 34

__device__ __forceinline__ void hbf_fill_level_constants(
    const double* __restrict__ pl,
    double* s_w, double* s_chi, double* s_term, int* s_ok
) {
    for (int iq = threadIdx.x; iq < HBF_NLEV; iq += blockDim.x) {
        double T = pl[0];
        double n_e = pl[2];
        double n_h1 = pl[3];
        double n_he1 = pl[4];
        double n_div_u = pl[25];
        double nf = (double)(HBF_N_LO + iq);
        double kT_ev_k = (K_BOLTZ_D * T) / EV_TO_ERG_D;
        double w_n = hummer_mihalas_w_dev(T, nf, n_h1, n_he1, n_e);
        double chi_n = RYD_H_EV_D / (nf * nf);
        double e_n = RYD_H_EV_D - chi_n;
        double ex_n = e_n / kT_ev_k;
        s_w[iq] = w_n;
        s_chi[iq] = chi_n;
        s_ok[iq] = (ex_n < 500.0) ? 1 : 0;
        s_term[iq] = (ex_n < 500.0) ? (n_div_u * w_n * exp(-ex_n) * (1.5814e-17 / (nf * nf * nf))) : 0.0;
    }
}

__device__ __forceinline__ void eval_continuum_analytic(
    double wl_nm,
    const double* __restrict__ pl,
    const double* s_hbf_w,
    const double* s_hbf_chi,
    const double* s_hbf_term,
    const int* s_hbf_ok,
    double* __restrict__ out_kap,
    double* __restrict__ out_sig
) {
    double T = pl[0];
    double P_e = pl[1];
    double n_e = pl[2];
    double n_h1 = pl[3];
    double n_he1 = pl[4];
    double n_h2 = pl[5];

    double wl_um = wl_nm * 1.0e-3;
    double wl_cm = wl_nm * 1.0e-7;
    double kap = 0.0;

    // 1) H- free-free (John 1988)
    if (n_h1 > 0.0 && P_e > 0.0) {
        double lam_ff = (wl_um > 0.3645) ? wl_um : ((wl_um > 0.1823) ? wl_um : 0.1823);
        double l2 = lam_ff * lam_ff;
        double il1 = 1.0 / lam_ff;
        double il2 = il1 * il1;
        double il3 = il2 * il1;
        double il4 = il2 * il2;
        const double* c = (wl_um > 0.3645) ? (pl + 6) : (pl + 12);
        double kff = c[0] * l2 + c[1] + c[2] * il1 + c[3] * il2 + c[4] * il3 + c[5] * il4;
        if (kff > 0.0) kap += kff;
    }

    // 2) H2- free-free: John (1975) table, evaluated as in MARCS / Turbospectrum (see continuum.py): quadratic
    //    Lagrange in wavelength on ln(kappa) (T interpolation done per layer on the host, pl[30..39]), zero
    //    outside the table, times the stimulated-emission factor
    if (n_h2 > 0.0 && P_e > 0.0 && pl[40] > 0.5) {
        const double h2m_lam[10] = {__H2M_LAM_A__};
        double lam_a = wl_nm * 10.0;
        if (lam_a >= h2m_lam[0] && lam_a < h2m_lam[9]) {
            int j = 0;
            while (j < 8 && lam_a >= h2m_lam[j + 1]) ++j;
            int b = (j < 7) ? j : 7;
            double x1 = h2m_lam[b], x2 = h2m_lam[b + 1], x3 = h2m_lam[b + 2];
            double dxx1 = lam_a - x1, dxx2 = lam_a - x2, dxx3 = lam_a - x3;
            double dx21 = x2 - x1, dx32 = x3 - x2, dx31 = x3 - x1;
            double a1 = dxx2 * dxx3 / (dx21 * dx31);
            double a2 = dxx1 * dxx3 / (dx21 * dx32);
            double a3 = dxx1 * dxx2 / (dx31 * dx32);
            double ln_k2 = a1 * pl[30 + b] - a2 * pl[31 + b] + a3 * pl[32 + b];
            double stim2 = -expm1(-C2_CM_K_D / (wl_nm * 1.0e-7 * T));
            kap += n_h2 * P_e * exp(ln_k2) * stim2;
        }
    }

    // 3) Hummer & Mihalas (1988) redward dissolved H I bound-free tails at Lyman, Balmer, Paschen & Brackett jumps
    if (n_h1 > 0.0 && wl_nm < 4060.0) {
        double e_ev = (H_PLANCK_D * (C_LIGHT_D / ((wl_cm > 1.0e-7) ? wl_cm : 1.0e-7))) / EV_TO_ERG_D;
        double chi3 = RYD_H_EV_D / 9.0;
        double chi4 = RYD_H_EV_D / 16.0;
        if (e_ev < chi4
            || (wl_nm < 1880.0 && e_ev < chi3)
            || (wl_nm < 660.0 && e_ev < RYD_H_EV_D * 0.25)
            || (wl_nm < 122.0 && e_ev < RYD_H_EV_D)) {
            double kT_ev = (K_BOLTZ_D * ((T > 100.0) ? T : 100.0)) / EV_TO_ERG_D;
            double arg_s = e_ev / kT_ev;
            if (arg_s > 500.0) arg_s = 500.0;
            double stim = 1.0 - exp(-arg_s);

            double chi2 = RYD_H_EV_D * 0.25;
            double w2 = pl[18];
            double pref2 = pl[20];
            if (wl_nm < 660.0 && e_ev < chi2 && w2 > 0.0 && pref2 > 0.0) {
                double d2 = 0.25 - e_ev / RYD_H_EV_D;
                double n_eff = 1.0 / sqrt((d2 > 1.0e-12) ? d2 : 1.0e-12);
                if (n_eff > 2.5) {
                    double wu = hummer_mihalas_w_dev(T, n_eff, n_h1, n_he1, n_e);
                    double frac = 1.0 - wu / w2;
                    if (frac > 0.0) {
                        double t_arg = (4.5 - n_eff) * 3.0;
                        if (t_arg > 50.0) t_arg = 50.0;
                        else if (t_arg < -50.0) t_arg = -50.0;
                        double taper = 1.0 / (1.0 + exp(t_arg));
                        double rat = chi2 / e_ev;
                        kap += pref2 * 110.846 * (rat * rat * rat) * frac * taper * stim;
                    }
                }
            }

            double w1 = pl[26];
            double pref1 = pl[27];
            if (wl_nm < 122.0 && e_ev < RYD_H_EV_D && w1 > 0.0 && pref1 > 0.0) {
                double d1 = 1.0 - e_ev / RYD_H_EV_D;
                double n_eff = 1.0 / sqrt((d1 > 1.0e-12) ? d1 : 1.0e-12);
                if (n_eff > 1.5) {
                    double wu = hummer_mihalas_w_dev(T, n_eff, n_h1, n_he1, n_e);
                    double frac = 1.0 - wu / w1;
                    if (frac > 0.0) {
                        double t_arg = (3.5 - n_eff) * 3.0;
                        if (t_arg > 50.0) t_arg = 50.0;
                        else if (t_arg < -50.0) t_arg = -50.0;
                        double taper = 1.0 / (1.0 + exp(t_arg));
                        double rat = RYD_H_EV_D / e_ev;
                        kap += pref1 * 12.6082 * (rat * rat * rat) * frac * taper * stim;
                    }
                }
            }

            double w4 = pl[28];
            double pref4 = pl[29];
            if (e_ev < chi4 && w4 > 0.0 && pref4 > 0.0) {
                double d4 = (1.0 / 16.0) - e_ev / RYD_H_EV_D;
                double n_eff = 1.0 / sqrt((d4 > 1.0e-12) ? d4 : 1.0e-12);
                if (n_eff > 4.5) {
                    double wu = hummer_mihalas_w_dev(T, n_eff, n_h1, n_he1, n_e);
                    double frac = 1.0 - wu / w4;
                    if (frac > 0.0) {
                        double t_arg = (6.5 - n_eff) * 3.0;
                        if (t_arg > 50.0) t_arg = 50.0;
                        else if (t_arg < -50.0) t_arg = -50.0;
                        double taper = 1.0 / (1.0 + exp(t_arg));
                        double rat = chi4 / e_ev;
                        kap += pref4 * 935.88 * (rat * rat * rat) * frac * taper * stim;
                    }
                }
            }

            double w3 = pl[19];
            double pref3 = pl[21];
            if (wl_nm < 1880.0 && e_ev < chi3 && w3 > 0.0 && pref3 > 0.0) {
                double d3 = (1.0 / 9.0) - e_ev / RYD_H_EV_D;
                double n_eff = 1.0 / sqrt((d3 > 1.0e-12) ? d3 : 1.0e-12);
                if (n_eff > 3.5) {
                    double wu = hummer_mihalas_w_dev(T, n_eff, n_h1, n_he1, n_e);
                    double frac = 1.0 - wu / w3;
                    if (frac > 0.0) {
                        double t_arg = (5.5 - n_eff) * 3.0;
                        if (t_arg > 50.0) t_arg = 50.0;
                        else if (t_arg < -50.0) t_arg = -50.0;
                        double taper = 1.0 / (1.0 + exp(t_arg));
                        double rat = chi3 / e_ev;
                        kap += pref3 * 387.474 * (rat * rat * rat) * frac * taper * stim;
                    }
                }
            }
        }
    }

    // 4b) H I Kramers bound-free n = 7..40 with Seaton (1959) g_bf and per-level HM88 w(n)
    double n_div_u = pl[25];
    if (T > 2200.0 && n_div_u > 0.0) {
        double e_ev_k = 1239.8419842 / ((wl_nm > 1.0e-6) ? wl_nm : 1.0e-6);
        double kT_ev_k = (K_BOLTZ_D * T) / EV_TO_ERG_D;
        double arg_sk = e_ev_k / kT_ev_k;
        if (arg_sk > 500.0) arg_sk = 500.0;
        double stim_k = -expm1(-arg_sk);
        double u_k = e_ev_k / RYD_H_EV_D;
        double u13_k = cbrt(u_k);
        double u23_k = u13_k * u13_k;
        double coeff_k = 0.0;
        for (int iq = 0; iq < HBF_NLEV; ++iq) {
            if (s_hbf_w[iq] <= 0.0) break;
            double chi_n = s_hbf_chi[iq];
            if (e_ev_k >= chi_n) {
                if (s_hbf_ok[iq]) {
                    double x_bf = chi_n / e_ev_k;
                    double g_bf = 1.0 + 0.1728 * u13_k * (1.0 - 2.0 * x_bf)
                                - 0.0496 * u23_k * (1.0 - (2.0 / 3.0) * x_bf + (2.0 / 3.0) * x_bf * x_bf);
                    if (g_bf < 0.1) g_bf = 0.1;
                    coeff_k += s_hbf_term[iq] * g_bf;
                }
            }
        }
        if (coeff_k > 0.0) {
            double rr = RYD_H_EV_D / e_ev_k;
            kap += coeff_k * (rr * rr * rr) * stim_k;
        }
    }

    // 5) Colgan+ (2016) H I / He I Rayleigh + Dalgarno & Williams (1962) H2 + Thomson scattering
    double wl_r = (wl_nm > 130.0) ? wl_nm : 130.0;
    double lam_A = wl_r * 10.0;
    double il2 = 1.0 / (lam_A * lam_A);
    double il4 = il2 * il2;
    double il6 = il4 * il2;
    double il8 = il4 * il4;

    double e2 = E_2RYD_CONST_D / (wl_r * 1.0e-7);
    double e2_2 = e2 * e2;
    double e4 = e2_2 * e2_2;
    double e6 = e4 * e2_2;
    double e8 = e4 * e4;

    double sig_h1 = SIGMA_THOMSON_D * (20.24 * e4 + 239.2 * e6 + 2256.0 * e8);
    double sig_he = SIGMA_THOMSON_D * (1.913 * e4 + 4.52 * e6 + 7.90 * e8);
    double sig_h2 = 8.14e-13 * il4 + 1.28e-6 * il6 + 1.61 * il8;
    double sig = n_h1 * sig_h1 + n_h2 * sig_h2 + n_he1 * sig_he + n_e * SIGMA_THOMSON_D;

    *out_kap = kap;
    *out_sig = sig;
}
"""
_CONT_DEVICE_HELPERS = _CONT_DEVICE_HELPERS.replace(
    "__H2M_LAM_A__", ", ".join(repr(float(v)) for v in H2M_JOHN_LAM_A)
)
assert N_CONT_CHANNELS == 41, f"Sync #define N_CONT_CH with N_CONT_CHANNELS={N_CONT_CHANNELS}"
assert L_CONT_STRIDE == 41, f"Sync #define L_CONT_STRIDE with cpu_kernels.L_CONT_STRIDE={L_CONT_STRIDE}"

_GPU_OPACITY_ALL_LAYERS_SRC = _CONT_DEVICE_HELPERS + r"""
extern "C" __global__ void opacity_all_layers_kernel(
    int Nd,
    int Nlam_sub,
    int Nlam_full,
    int stride,
    const double* __restrict__ wl_full_nm,
    const double* __restrict__ p_layer,     // (Nd, L_CONT_STRIDE)
    const int*    __restrict__ atom_idx,    // (Nd, ATOM_IDX_STRIDE)
    const float*  __restrict__ cont_table,  // (nTc, N_CONT_CH, Nlam_full)
    const double* __restrict__ cont_w,      // (Nd, N_CONT_CH)
    const int*    __restrict__ cont_act,    // (Nd, N_CONT_CH)
    int           has_atom,
    const float*  __restrict__ atom_ln_k,   // (n_rows, Nlam_full): atomic cells, one row per (T, P) cell
    const int*    __restrict__ atom_slot,   // (nTa * nPa,): row of cell (iT, iP) in atom_ln_k
    int nPa,
    int Nmol,
    const unsigned long long* __restrict__ mol_ptr,  // (Nmol,) device address of each (nPm, nTm, Nlam_full) float32 table
    const int*    __restrict__ mol_nT,      // (Nmol,)
    const int*    __restrict__ mol_idx,     // (Nd, Nmol, 4): ip0, ip1, it0, it1
    const double* __restrict__ mol_w,       // (Nd, Nmol, 3): wp, wt, n_mol
    double*       __restrict__ out_kappa,   // (Nd, Nlam_sub)
    double*       __restrict__ out_sigma    // (Nd, Nlam_sub)
) {
    __shared__ double s_hbf_w[HBF_NLEV];
    __shared__ double s_hbf_chi[HBF_NLEV];
    __shared__ double s_hbf_term[HBF_NLEV];
    __shared__ int s_hbf_ok[HBF_NLEV];
    int l_sub = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;
    if (k < Nd) {
        hbf_fill_level_constants(p_layer + (size_t)k * L_CONT_STRIDE, s_hbf_w, s_hbf_chi, s_hbf_term, s_hbf_ok);
    }
    __syncthreads();
    if (l_sub >= Nlam_sub || k >= Nd) return;
    int l_full = l_sub * stride;

    const double* pl = p_layer + (size_t)k * L_CONT_STRIDE;
    double wl_nm = wl_full_nm[l_full];

    double kap, sig;
    eval_continuum_analytic(wl_nm, pl, s_hbf_w, s_hbf_chi, s_hbf_term, s_hbf_ok, &kap, &sig);

    // 41-channel pre-tabulated continuum opacity (active channels only)
    const int* ai_row = atom_idx + (size_t)k * ATOM_IDX_STRIDE;
    int cT0 = ai_row[4];
    int cT1 = ai_row[5];
    int c_nact = ai_row[6];
    double cwT = pl[24];
    double cw0 = 1.0 - cwT;
    const double* cw_row = cont_w + (size_t)k * N_CONT_CH;
    const int* ca_row = cont_act + (size_t)k * N_CONT_CH;
    for (int jj = 0; jj < c_nact; ++jj) {
        int c = ca_row[jj];
        size_t p0 = ((size_t)cT0 * N_CONT_CH + c) * Nlam_full + l_full;
        size_t p1 = ((size_t)cT1 * N_CONT_CH + c) * Nlam_full + l_full;
        double v0 = (double)cont_table[p0];
        double v1 = (double)cont_table[p1];
        double cv;
        if (v0 > 0.0 && v1 > 0.0) {
            cv = exp(cw0 * log(v0) + cwT * log(v1));
        } else {
            cv = cw0 * v0 + cwT * v1;
        }
        if (cv > 0.0) kap += cw_row[c] * cv;
    }

    // Atomic + H-line opacity bilinear interpolation of ln(kappa) in (1/T, log10 P_gas)
    if (has_atom) {
        int iT0 = ai_row[0];
        int iT1 = ai_row[1];
        int iP0 = ai_row[2];
        int iP1 = ai_row[3];
        double wT = pl[22];
        double wP = pl[23];
        size_t s00 = ((size_t)atom_slot[iT0 * nPa + iP0]) * Nlam_full + l_full;
        size_t s10 = ((size_t)atom_slot[iT1 * nPa + iP0]) * Nlam_full + l_full;
        size_t s01 = ((size_t)atom_slot[iT0 * nPa + iP1]) * Nlam_full + l_full;
        size_t s11 = ((size_t)atom_slot[iT1 * nPa + iP1]) * Nlam_full + l_full;
        double lnk = (1.0 - wT) * (1.0 - wP) * (double)atom_ln_k[s00]
                   + wT * (1.0 - wP) * (double)atom_ln_k[s10]
                   + (1.0 - wT) * wP * (double)atom_ln_k[s01]
                   + wT * wP * (double)atom_ln_k[s11];
        kap += exp(lnk);
    }

    // Molecular opacities bilinear interpolation in (log10 P_gas, T)
    for (int m = 0; m < Nmol; ++m) {
        int wm_off = (k * Nmol + m) * 3;
        double n_m = mol_w[wm_off + 2];
        if (n_m <= 1.0e-20) continue;
        double wp = mol_w[wm_off + 0];
        double wt = mol_w[wm_off + 1];
        int im_off = (k * Nmol + m) * 4;
        int ip0 = mol_idx[im_off + 0];
        int ip1 = mol_idx[im_off + 1];
        int it0 = mol_idx[im_off + 2];
        int it1 = mol_idx[im_off + 3];
        int nTm = mol_nT[m];
        const float* tbl = reinterpret_cast<const float*>(mol_ptr[m]);
        double lns;
        if (ip0 == ip1) {
            size_t r0 = ((size_t)ip0 * nTm + it0) * Nlam_full + l_full;
            size_t r1 = ((size_t)ip0 * nTm + it1) * Nlam_full + l_full;
            lns = (1.0 - wt) * (double)tbl[r0] + wt * (double)tbl[r1];
        } else {
            size_t r00 = ((size_t)ip0 * nTm + it0) * Nlam_full + l_full;
            size_t r01 = ((size_t)ip0 * nTm + it1) * Nlam_full + l_full;
            size_t r10 = ((size_t)ip1 * nTm + it0) * Nlam_full + l_full;
            size_t r11 = ((size_t)ip1 * nTm + it1) * Nlam_full + l_full;
            lns = (1.0 - wp) * ((1.0 - wt) * (double)tbl[r00] + wt * (double)tbl[r01])
                + wp * ((1.0 - wt) * (double)tbl[r10] + wt * (double)tbl[r11]);
        }
        if (lns > 0.0) lns = 0.0;
        kap += n_m * exp(lns);
    }

    size_t out_i = (size_t)k * Nlam_sub + l_sub;
    out_kappa[out_i] = kap;
    out_sigma[out_i] = sig;
}
"""

_GPU_ROSSELAND_SINGLE_SRC = _CONT_DEVICE_HELPERS + r"""
extern "C" __global__ void rosseland_single_layer_kernel(
    int Nlam_sub,
    int Nlam_full,
    int stride,
    const double* __restrict__ wl_full_nm,
    const double* __restrict__ w_sub_cm,
    const double* __restrict__ p_layer,
    const int*    __restrict__ atom_idx,
    const float*  __restrict__ cont_table,
    const double* __restrict__ cont_w,
    const int*    __restrict__ cont_act,
    int           has_atom,
    const float*  __restrict__ atom_ln_k,
    const int*    __restrict__ atom_slot,
    int nPa,
    int Nmol,
    const unsigned long long* __restrict__ mol_ptr,
    const int*    __restrict__ mol_nT,
    const int*    __restrict__ mol_idx,
    const double* __restrict__ mol_w,
    int           use_precomp_dbdt,
    const double* __restrict__ dBdT_precomp,
    double*       __restrict__ out_num_den
) {
    __shared__ double s_num[256];
    __shared__ double s_den[256];
    __shared__ double s_hbf_w[HBF_NLEV];
    __shared__ double s_hbf_chi[HBF_NLEV];
    __shared__ double s_hbf_term[HBF_NLEV];
    __shared__ int s_hbf_ok[HBF_NLEV];
    int tid = threadIdx.x;
    int l_sub = blockIdx.x * blockDim.x + tid;
    hbf_fill_level_constants(p_layer, s_hbf_w, s_hbf_chi, s_hbf_term, s_hbf_ok);
    __syncthreads();

    double num_i = 0.0;
    double den_i = 0.0;

    if (l_sub < Nlam_sub) {
        int l_full = l_sub * stride;
        double wl_nm = wl_full_nm[l_full];
        double kap, sig;
        eval_continuum_analytic(wl_nm, p_layer, s_hbf_w, s_hbf_chi, s_hbf_term, s_hbf_ok, &kap, &sig);

        int cT0 = atom_idx[4], cT1 = atom_idx[5], c_nact = atom_idx[6];
        double cwT = p_layer[24];
        double cw0 = 1.0 - cwT;
        for (int jj = 0; jj < c_nact; ++jj) {
            int c = cont_act[jj];
            size_t p0 = ((size_t)cT0 * N_CONT_CH + c) * Nlam_full + l_full;
            size_t p1 = ((size_t)cT1 * N_CONT_CH + c) * Nlam_full + l_full;
            double v0 = (double)cont_table[p0];
            double v1 = (double)cont_table[p1];
            double cv;
            if (v0 > 0.0 && v1 > 0.0) {
                cv = exp(cw0 * log(v0) + cwT * log(v1));
            } else {
                cv = cw0 * v0 + cwT * v1;
            }
            if (cv > 0.0) kap += cont_w[c] * cv;
        }

        if (has_atom) {
            int iT0 = atom_idx[0], iT1 = atom_idx[1], iP0 = atom_idx[2], iP1 = atom_idx[3];
            double wT = p_layer[22], wP = p_layer[23];
            size_t s00 = ((size_t)atom_slot[iT0 * nPa + iP0]) * Nlam_full + l_full;
            size_t s10 = ((size_t)atom_slot[iT1 * nPa + iP0]) * Nlam_full + l_full;
            size_t s01 = ((size_t)atom_slot[iT0 * nPa + iP1]) * Nlam_full + l_full;
            size_t s11 = ((size_t)atom_slot[iT1 * nPa + iP1]) * Nlam_full + l_full;
            double lnk = (1.0 - wT) * (1.0 - wP) * (double)atom_ln_k[s00]
                       + wT * (1.0 - wP) * (double)atom_ln_k[s10]
                       + (1.0 - wT) * wP * (double)atom_ln_k[s01]
                       + wT * wP * (double)atom_ln_k[s11];
            kap += exp(lnk);
        }

        for (int m = 0; m < Nmol; ++m) {
            double n_m = mol_w[m * 3 + 2];
            if (n_m <= 1.0e-20) continue;
            double wp = mol_w[m * 3 + 0];
            double wt = mol_w[m * 3 + 1];
            int ip0 = mol_idx[m * 4 + 0], ip1 = mol_idx[m * 4 + 1];
            int it0 = mol_idx[m * 4 + 2], it1 = mol_idx[m * 4 + 3];
            int nTm = mol_nT[m];
            const float* tbl = reinterpret_cast<const float*>(mol_ptr[m]);
            double lns;
            if (ip0 == ip1) {
                size_t r0 = ((size_t)ip0 * nTm + it0) * Nlam_full + l_full;
                size_t r1 = ((size_t)ip0 * nTm + it1) * Nlam_full + l_full;
                lns = (1.0 - wt) * (double)tbl[r0] + wt * (double)tbl[r1];
            } else {
                size_t r00 = ((size_t)ip0 * nTm + it0) * Nlam_full + l_full;
                size_t r01 = ((size_t)ip0 * nTm + it1) * Nlam_full + l_full;
                size_t r10 = ((size_t)ip1 * nTm + it0) * Nlam_full + l_full;
                size_t r11 = ((size_t)ip1 * nTm + it1) * Nlam_full + l_full;
                lns = (1.0 - wp) * ((1.0 - wt) * (double)tbl[r00] + wt * (double)tbl[r01])
                    + wp * ((1.0 - wt) * (double)tbl[r10] + wt * (double)tbl[r11]);
            }
            if (lns > 0.0) lns = 0.0;
            kap += n_m * exp(lns);
        }

        double dBdT;
        if (use_precomp_dbdt) {
            dBdT = dBdT_precomp[l_sub];
        } else {
            double T = p_layer[0];
            if (T < 100.0) T = 100.0;
            double wl_cm = wl_nm * 1.0e-7;
            double x = C2_CM_K_D / (wl_cm * T);
            dBdT = 0.0;
            if (x <= 500.0) {
                double ex = exp(x);
                double ex_m1 = (x > 1.0e-5) ? (ex - 1.0) : (x + 0.5 * x * x);
                double wl5 = wl_cm * wl_cm * wl_cm * wl_cm * wl_cm;
                double B = (2.0 * H_PLANCK_D * C_LIGHT_D * C_LIGHT_D / wl5) / ex_m1;
                double fac = (x > 1.0e-5) ? (x * ex / ex_m1) : (1.0 + 0.5 * x);
                dBdT = B * fac / T;
            }
        }

        double chi = kap + sig;
        if (chi < 1.0e-35) chi = 1.0e-35;
        double w = w_sub_cm[l_sub];
        num_i = (dBdT / chi) * w;
        den_i = dBdT * w;
    }

    s_num[tid] = num_i;
    s_den[tid] = den_i;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_num[tid] += s_num[tid + s];
            s_den[tid] += s_den[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&out_num_den[0], s_num[0]);
        atomicAdd(&out_num_den[1], s_den[0]);
    }
}
"""

_GPU_PLANCK_AND_ROSS_ALL_SRC = r"""
#define C_LIGHT_D 2.99792458e10
#define H_PLANCK_D 6.62607015e-27
#define K_BOLTZ_D 1.380649e-16
#define C2_CM_K_D (H_PLANCK_D * C_LIGHT_D / K_BOLTZ_D)

extern "C" __global__ void planck_all_layers_kernel(
    int Nd,
    int Nlam_sub,
    const double* __restrict__ wl_sub_nm,
    const double* __restrict__ T_arr,
    double* __restrict__ out_B,
    double* __restrict__ out_dBdT
) {
    int l_sub = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;
    if (l_sub >= Nlam_sub || k >= Nd) return;

    double T = T_arr[k];
    if (T < 100.0) T = 100.0;
    double wl_cm = wl_sub_nm[l_sub] * 1.0e-7;
    double x = C2_CM_K_D / (wl_cm * T);
    double B = 0.0;
    double dBdT = 0.0;
    if (x <= 500.0) {
        double ex = exp(x);
        double ex_m1 = (x > 1.0e-5) ? (ex - 1.0) : (x + 0.5 * x * x);
        double wl5 = wl_cm * wl_cm * wl_cm * wl_cm * wl_cm;
        B = (2.0 * H_PLANCK_D * C_LIGHT_D * C_LIGHT_D / wl5) / ex_m1;
        double fac = (x > 1.0e-5) ? (x * ex / ex_m1) : (1.0 + 0.5 * x);
        dBdT = B * fac / T;
    }
    size_t idx = (size_t)k * Nlam_sub + l_sub;
    out_B[idx] = B;
    out_dBdT[idx] = dBdT;
}

extern "C" __global__ void rosseland_all_layers_kernel(
    int Nd,
    int Nlam_sub,
    const double* __restrict__ kappa,
    const double* __restrict__ sigma,
    const double* __restrict__ rho,
    const double* __restrict__ dBdT,
    const double* __restrict__ w_sub_cm,
    double* __restrict__ out_chi_ross
) {
    __shared__ double s_num[256];
    __shared__ double s_den[256];
    int k = blockIdx.x;
    int tid = threadIdx.x;
    if (k >= Nd) return;

    double num = 0.0;
    double den = 0.0;
    size_t row = (size_t)k * Nlam_sub;
    for (int l = tid; l < Nlam_sub; l += 256) {
        double chi = kappa[row + l] + sigma[row + l];
        if (chi < 1.0e-35) chi = 1.0e-35;
        double db = dBdT[row + l];
        double w = w_sub_cm[l];
        num += (db / chi) * w;
        den += db * w;
    }

    s_num[tid] = num;
    s_den[tid] = den;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_num[tid] += s_num[tid + s];
            s_den[tid] += s_den[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        double n_v = (s_num[0] > 1.0e-300) ? s_num[0] : 1.0e-300;
        double r_k = (rho[k] > 1.0e-30) ? rho[k] : 1.0e-30;
        out_chi_ross[k] = (s_den[0] / n_v) / r_k;
    }
}
"""

_GPU_SPHERICAL_FEAUTRIER_TMPL = r"""
#define MAX_ND __MAX_ND__

__device__ __forceinline__ double log_mean_chi(double c0, double c1) {
    double s = c0 + c1;
    double diff = c1 - c0;
    if (fabs(diff) <= 1.0e-4 * s) {
        double u = diff / s;
        return 0.5 * s * (1.0 - (1.0 / 3.0) * u * u);
    }
    return diff / log(c1 / c0);
}

extern "C" __global__ void spherical_feautrier_kernel(
    int Nd,
    int Nlam,
    int Nray,
    const double* __restrict__ r,
    const int*    __restrict__ k_max_ray,
    const unsigned char* __restrict__ is_core_ray,
    const double* __restrict__ dz_grid,         // (Nray, Nd-1)
    const double* __restrict__ mu_grid,         // (Nd, Nray)
    const double* __restrict__ mu_weights_J,    // (Nd, Nray)
    const double* __restrict__ mu_weights_K,    // (Nd, Nray)
    const double* __restrict__ mu_weights_H_mid,// (Nd-1, Nray)
    const double* __restrict__ mu_weights_H_surf,// (Nray,)
    const double* __restrict__ kappa,           // (Nd, Nlam)
    const double* __restrict__ sigma,           // (Nd, Nlam)
    const double* __restrict__ B_lam,           // (Nd, Nlam)
    const double* __restrict__ dBdT_lam,        // (Nd, Nlam)
    double dT_dr_bot,
    double top_len,                             // column mass above r_0 / rho_0 [cm]; 0 = vacuum
    double*       __restrict__ J_out,           // (Nd, Nlam)
    double*       __restrict__ K_out,           // (Nd, Nlam)
    double*       __restrict__ H_mid_out,       // (Nd-1, Nlam)
    double*       __restrict__ H_surf_out,      // (Nlam,)
    double*       __restrict__ H_layer_out,     // (Nd, Nlam)
    int*          __restrict__ unconv_count_out // (1,)
) {
    int lam_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (lam_i >= Nlam) return;

    double chi[MAX_ND];
    double chi_edge[MAX_ND];
    double eps[MAX_ND];
    double B_col[MAX_ND];
    double max_scat = 0.0;

    for (int k = 0; k < Nd; ++k) {
        size_t idx = (size_t)k * Nlam + lam_i;
        double kk = kappa[idx];
        double ss = sigma[idx];
        double cc = kk + ss;
        if (cc < 1.0e-35) cc = 1.0e-35;
        chi[k] = cc;
        double ep = kk / cc;
        eps[k] = ep;
        if (1.0 - ep > max_scat) max_scat = 1.0 - ep;
        B_col[k] = B_lam[idx];
    }
    for (int k = 0; k < Nd - 1; ++k) {
        chi_edge[k] = log_mean_chi(chi[k], chi[k + 1]);
    }

    double dtau_rad_bot = chi_edge[Nd - 2] * (r[Nd - 2] - r[Nd - 1]);
    if (dtau_rad_bot < 1.0e-8) dtau_rad_bot = 1.0e-8;
    double dB_dtau_bot = (B_col[Nd - 1] - B_col[Nd - 2]) / dtau_rad_bot;
    if (dB_dtau_bot < 0.0) {
        dB_dtau_bot = dBdT_lam[(size_t)(Nd - 1) * Nlam + lam_i] * dT_dr_bot / chi[Nd - 1];
    }

    // Incident intensity at r_0 from the column above it (HSE column mass RHOX[0]), plane-parallel cap
    // with constant S_0: I^-(mu) = S_0 * (1 - exp(-tau_top / mu)), tau_top = chi_0 * RHOX[0] / rho_0.
    double tau_top = chi[0] * top_len;

    double J_cur[MAX_ND];
    double J_h0[MAX_ND];
    double J_h1[MAX_ND];
    double J_h2[MAX_ND];
    double J_fs[MAX_ND];
    double K_cur[MAX_ND];
    double H_mid[MAX_ND];
    double lam_diag[MAX_ND];
    double inv_b[MAX_ND];
    double d[MAX_ND];
    double dtau[MAX_ND];

    for (int k = 0; k < Nd; ++k) {
        J_cur[k] = B_col[k];
        J_h0[k] = B_col[k];
        J_h1[k] = B_col[k];
        J_h2[k] = B_col[k];
        lam_diag[k] = 0.0;
    }
    double H_surf = 0.0;

    int n_scat_iter = (max_scat > 1.0e-3) ? 400 : 1;
    int scat_conv = (n_scat_iter == 1) ? 1 : 0;
    double prev_max_rel = 1.0;
    int prev_did_ng = 0;

    for (int sc_it = 0; sc_it < n_scat_iter; ++sc_it) {
        for (int k = 0; k < Nd; ++k) {
            J_fs[k] = 0.0;
            K_cur[k] = 0.0;
        }
        for (int k = 0; k < Nd - 1; ++k) H_mid[k] = 0.0;
        H_surf = 0.0;

        for (int j = 0; j < Nray; ++j) {
            int Kmax = k_max_ray[j];
            if (Kmax < 1) continue;

            const double* dz_row = dz_grid + (size_t)j * (Nd - 1);
            for (int k = 0; k < Kmax; ++k) {
                double dt = chi_edge[k] * dz_row[k];
                if (dt < 1.0e-7) dt = 1.0e-7;
                dtau[k] = dt;
            }

            double dt0 = dtau[0];
            double dtL = dtau[Kmax - 1];
            double f_inc = 0.0;
            if (tau_top > 0.0) {
                double mu0 = mu_grid[j];  // mu_grid[(size_t)0 * Nray + j]
                f_inc = (mu0 > 1.0e-12) ? (1.0 - exp(-tau_top / mu0)) : 1.0;
            }
            if (sc_it == 0 && n_scat_iter > 1) {
                // Exact Rybicki-Hummer (1991) symmetric M-matrix diagonal of Lambda* (zero subtraction)
                // Temporarily use inv_b[k] = e_plus[k] and d[k] = t_plus[k] before Thomas elimination
                double ds0 = 1.0 + 0.5 * dt0;
                d[0] = 0.0;
                inv_b[0] = ds0;
                for (int k = 1; k < Kmax; ++k) {
                    double dk = 0.5 * (dtau[k - 1] + dtau[k]);
                    double Kk = 1.0 / dtau[k - 1];
                    double ep_prev = inv_b[k - 1];
                    double tp_k = Kk * ep_prev / (ep_prev + Kk);
                    d[k] = tp_k;
                    inv_b[k] = dk + tp_k;
                }
                double dsL = (is_core_ray[j] == 1) ? (1.0 + 0.5 * dtL) : (0.5 * dtL);
                double KL = 1.0 / dtL;
                double ep_Lm1 = inv_b[Kmax - 1];
                double tp_L = KL * ep_Lm1 / (ep_Lm1 + KL);
                d[Kmax] = tp_L;

                double e_m = dsL;
                lam_diag[Kmax] += mu_weights_J[(size_t)Kmax * Nray + j] * ((0.5 * dtL) / (dsL + tp_L));
                for (int k = Kmax - 1; k >= 0; --k) {
                    double Kk = 1.0 / dtau[k];
                    double t_m = Kk * e_m / (e_m + Kk);
                    double ds_k = (k == 0) ? ds0 : 0.5 * (dtau[k - 1] + dtau[k]);
                    double sf_k = (k == 0) ? (0.5 * dt0 + f_inc) : ds_k;
                    e_m = ds_k + t_m;
                    lam_diag[k] += mu_weights_J[(size_t)k * Nray + j] * (sf_k / (ds_k + d[k] + t_m));
                }
            }

            double b0 = 1.0 + dt0 + 0.5 * dt0 * dt0;
            inv_b[0] = 1.0 / b0;
            double s0 = eps[0] * B_col[0] + (1.0 - eps[0]) * J_cur[0];
            d[0] = dt0 * (0.5 * dt0 + f_inc) * s0;
            double c_prev = -1.0;

            for (int k = 1; k < Kmax; ++k) {
                double dtm = dtau[k - 1];
                double dtp = dtau[k];
                double dtavg = 0.5 * (dtm + dtp);
                double am = -1.0 / dtm;
                double cp = -1.0 / dtp;
                double bk = dtavg - am - cp;
                double sk = eps[k] * B_col[k] + (1.0 - eps[k]) * J_cur[k];
                double w = am * inv_b[k - 1];
                inv_b[k] = 1.0 / (bk - w * c_prev);
                d[k] = dtavg * sk - w * d[k - 1];
                c_prev = cp;
            }

            double bL;
            double dL;
            double sL = eps[Kmax] * B_col[Kmax] + (1.0 - eps[Kmax]) * J_cur[Kmax];
            if (is_core_ray[j] == 1) {
                double mu_bot = mu_grid[(size_t)Kmax * Nray + j];
                double I_plus_bot = B_col[Kmax] + mu_bot * dB_dtau_bot;
                bL = 1.0 + dtL + 0.5 * dtL * dtL;
                dL = 0.5 * dtL * dtL * sL + dtL * I_plus_bot;
            } else {
                bL = 1.0 + 0.5 * dtL * dtL;
                dL = 0.5 * dtL * dtL * sL;
            }
            double wL = (-1.0) * inv_b[Kmax - 1];
            double inv_bL = 1.0 / (bL - wL * c_prev);
            d[Kmax] = (dL - wL * d[Kmax - 1]) * inv_bL;

            for (int i = Kmax - 1; i >= 1; --i) {
                double ci = -1.0 / dtau[i];
                d[i] = (d[i] - ci * d[i + 1]) * inv_b[i];
            }
            d[0] = (d[0] + d[1]) * inv_b[0];

            H_surf += mu_weights_H_surf[j] * (d[0] - f_inc * s0);
            for (int k = 0; k <= Kmax; ++k) {
                size_t mk = (size_t)k * Nray + j;
                J_fs[k] += mu_weights_J[mk] * d[k];
                K_cur[k] += mu_weights_K[mk] * d[k];
            }
            for (int k = 0; k < Kmax; ++k) {
                double h_ray_mid = (d[k + 1] - d[k]) / dtau[k];
                H_mid[k] += mu_weights_H_mid[(size_t)k * Nray + j] * h_ray_mid;
            }
        }

        if (n_scat_iter == 1) {
            for (int k = 0; k < Nd; ++k) J_cur[k] = J_fs[k];
            break;
        }

        double max_rel = 0.0;
        double max_res = 0.0;
        for (int k = 0; k < Nd; ++k) {
            double dJ = J_fs[k] - J_cur[k];
            double afs = fabs(J_fs[k]);
            if (afs < 1.0e-300) afs = 1.0e-300;
            double res = fabs(dJ) / afs;
            if (res > max_res) max_res = res;
            double ld = (lam_diag[k] < 0.999999) ? lam_diag[k] : 0.999999;
            double min_den = (eps[k] > 1.0e-6) ? eps[k] : 1.0e-6;
            double denom = 1.0 - (1.0 - eps[k]) * ld;
            if (denom < min_den) denom = min_den;
            double J_new_k = J_cur[k] + dJ / denom;
            if (J_new_k < 0.0) J_new_k = 0.5 * J_fs[k];
            double an = fabs(J_new_k);
            if (an < 1.0e-300) an = 1.0e-300;
            double rel = fabs(J_new_k - J_cur[k]) / an;
            if (rel > max_rel) max_rel = rel;
            J_h2[k] = J_h1[k];
            J_h1[k] = J_h0[k];
            J_h0[k] = J_cur[k];
            J_cur[k] = J_new_k;
        }
        int did_ng = 0;
        if (sc_it >= 3 && sc_it < n_scat_iter - 1 && ((sc_it + 1) % 4) == 0) {
            double A1 = 0.0, B1 = 0.0, B2 = 0.0, C1 = 0.0, C2 = 0.0;
            for (int k = 0; k < Nd; ++k) {
                double j0 = J_cur[k];
                double j1 = J_h0[k];
                double j2 = J_h1[k];
                double j3 = J_h2[k];
                double d0 = j0 - j1;
                double d1 = j1 - j2;
                double d2 = j2 - j3;
                double D1 = d0 - d1;
                double D2 = d0 - d2;
                double j_abs = fabs(j0);
                if (j_abs < 1.0e-300) j_abs = 1.0e-300;
                double wt = 1.0 / j_abs;
                A1 += wt * D1 * D1;
                B1 += wt * D1 * D2;
                B2 += wt * D2 * D2;
                C1 += wt * D1 * d0;
                C2 += wt * D2 * d0;
            }
            double A1_r = A1 * (1.0 + 1.0e-12);
            double B2_r = B2 * (1.0 + 1.0e-12);
            double det = A1_r * B2_r - B1 * B1;
            if (A1 > 0.0 && B2 > 0.0 && det > 1.0e-12 * A1 * B2) {
                double ng_a = (C1 * B2_r - C2 * B1) / det;
                double ng_b = (A1_r * C2 - B1 * C1) / det;
                double ng_c0 = 1.0 - ng_a - ng_b;
                int ok_ng = 1;
                for (int k = 0; k < Nd; ++k) {
                    double jv = ng_c0 * J_cur[k] + ng_a * J_h0[k] + ng_b * J_h1[k];
                    if (!(jv > 0.0 && isfinite(jv))) {
                        ok_ng = 0;
                        break;
                    }
                }
                if (ok_ng) {
                    for (int k = 0; k < Nd; ++k) {
                        J_cur[k] = ng_c0 * J_cur[k] + ng_a * J_h0[k] + ng_b * J_h1[k];
                    }
                    did_ng = 1;
                }
            }
        }
        double err_est;
        if (sc_it >= 2 && !did_ng && !prev_did_ng && prev_max_rel > 0.0) {
            double rho_est = max_rel / prev_max_rel;
            if (rho_est < 0.0) rho_est = 0.0;
            else if (rho_est > 0.999) rho_est = 0.999;
            double one_m_rho = 1.0 - rho_est;
            if (one_m_rho < 1.0e-3) one_m_rho = 1.0e-3;
            err_est = max_rel / one_m_rho;
        } else {
            err_est = max_rel * 1000.0;
        }
        int converged_now = (!did_ng) && (sc_it >= 1) && (
            (max_rel < 1.0e-9 && max_res < 1.0e-9)
            || (sc_it >= 2 && !prev_did_ng && max_rel < 1.0e-6 && max_res < 1.0e-6 && err_est < 1.0e-5)
        );
        if (converged_now) {
            scat_conv = 1;
            for (int k = 0; k < Nd; ++k) J_cur[k] = J_fs[k];
            break;
        }
        if (sc_it == n_scat_iter - 1) {
            for (int k = 0; k < Nd; ++k) J_cur[k] = J_fs[k];
            break;
        }
        prev_max_rel = max_rel;
        prev_did_ng = did_ng;
    }
    if (n_scat_iter > 1 && scat_conv == 0) {
        atomicAdd(unconv_count_out, 1);
    }

    H_layer_out[lam_i] = H_surf;
    for (int k = 1; k < Nd - 1; ++k) {
        H_layer_out[(size_t)k * Nlam + lam_i] = 0.5 * (H_mid[k - 1] + H_mid[k]);
    }
    H_layer_out[(size_t)(Nd - 1) * Nlam + lam_i] = H_mid[Nd - 2];

    for (int k = 0; k < Nd; ++k) {
        size_t idx = (size_t)k * Nlam + lam_i;
        J_out[idx] = J_cur[k];
        K_out[idx] = K_cur[k];
    }
    for (int k = 0; k < Nd - 1; ++k) {
        H_mid_out[(size_t)k * Nlam + lam_i] = H_mid[k];
    }
    H_surf_out[lam_i] = H_surf;
}

extern "C" __global__ void rt_moments_reduce_kernel(
    int Nd,
    int Nlam,
    const double* __restrict__ kappa,
    const double* __restrict__ sigma,
    const double* __restrict__ B_lam,
    const double* __restrict__ J_lam,
    const double* __restrict__ K_lam,
    const double* __restrict__ H_mid_lam,
    const double* __restrict__ H_layer_lam,
    const double* __restrict__ H_surf_lam,
    const double* __restrict__ w_sub_cm,
    double four_pi,
    double four_pi_over_c,
    double* __restrict__ out_6xNd
) {
    // One block (256 threads) per layer k -> reduces all 6 bolometric integrals in a single VRAM pass
    __shared__ double sh[6][256];
    int k = blockIdx.x;
    int tid = threadIdx.x;
    if (k >= Nd) return;

    double s_fmid = 0.0;
    double s_qrad = 0.0;
    double s_qth  = 0.0;
    double s_grad = 0.0;
    double s_prad = 0.0;
    double s_fsrf = 0.0;

    size_t row = (size_t)k * Nlam;
    int do_fmid = (k < Nd - 1) ? 1 : 0;
    int do_fsrf = (k == 0) ? 1 : 0;

    for (int l = tid; l < Nlam; l += 256) {
        double w = w_sub_cm[l];
        size_t idx = row + l;
        double kap = kappa[idx];
        double sig = sigma[idx];
        s_qrad += kap * J_lam[idx] * w;
        s_qth  += kap * B_lam[idx] * w;
        s_grad += (kap + sig) * H_layer_lam[idx] * w;
        s_prad += K_lam[idx] * w;
        if (do_fmid) s_fmid += H_mid_lam[idx] * w;
        if (do_fsrf) s_fsrf += H_surf_lam[l] * w;
    }

    sh[0][tid] = s_fmid;
    sh[1][tid] = s_qrad;
    sh[2][tid] = s_qth;
    sh[3][tid] = s_grad;
    sh[4][tid] = s_prad;
    sh[5][tid] = s_fsrf;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sh[0][tid] += sh[0][tid + s];
            sh[1][tid] += sh[1][tid + s];
            sh[2][tid] += sh[2][tid + s];
            sh[3][tid] += sh[3][tid + s];
            sh[4][tid] += sh[4][tid + s];
            sh[5][tid] += sh[5][tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_6xNd[0 * Nd + k] = four_pi * sh[0][0];
        out_6xNd[1 * Nd + k] = four_pi * sh[1][0];
        out_6xNd[2 * Nd + k] = four_pi * sh[2][0];
        out_6xNd[3 * Nd + k] = four_pi * sh[3][0];
        out_6xNd[4 * Nd + k] = four_pi_over_c * sh[4][0];
        if (k == 0) out_6xNd[5 * Nd + 0] = four_pi * sh[5][0];
    }
}
"""

_GPU_VEF_JACOBIAN_TMPL = r"""
#define MAX_ND __MAX_ND__
#define PI_D 3.14159265358979323846

__device__ __forceinline__ double log_mean_chi(double c0, double c1) {
    double s = c0 + c1;
    double diff = c1 - c0;
    if (fabs(diff) <= 1.0e-4 * s) {
        double u = diff / s;
        return 0.5 * s * (1.0 - (1.0 / 3.0) * u * u);
    }
    return diff / log(c1 / c0);
}

__device__ __forceinline__ double warp_reduce_sum(double val) {
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    return val;
}

extern "C" __global__ void vef_jacobian_kernel(
    int Nd,
    int Nlam,
    const double* __restrict__ r,
    double R1,
    double Teff,
    int k_switch,
    const double* __restrict__ kappa,
    const double* __restrict__ sigma,
    const double* __restrict__ dBdT_lam,
    const double* __restrict__ J_lam,
    const double* __restrict__ K_lam,
    const double* __restrict__ H_surf_lam,
    const double* __restrict__ d_lam_cm,
    const double* __restrict__ q_rad_norm,
    double sigma_sb,
    const double* __restrict__ B_lam,
    const double* __restrict__ dln_chi_dT,
    int has_dln,
    int plane_parallel,
    double*       __restrict__ jac_out
) {
    // 256 threads = 8 warps per block; never exit early before warp_reduce_sum or __syncthreads!
    __shared__ double s_warp[8][MAX_ND];
    __shared__ double r_mid[MAX_ND];
    __shared__ double dr_mid[MAX_ND];
    __shared__ double dr_cell[MAX_ND];

    int lam_i = blockIdx.x * blockDim.x + threadIdx.x;
    int active = (lam_i < Nlam) ? 1 : 0;
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    double four_pi = 4.0 * PI_D;
    double flux_target = sigma_sb * (Teff * Teff * Teff * Teff);

    for (int k = threadIdx.x; k < Nd - 1; k += blockDim.x) {
        r_mid[k] = 0.5 * (r[k] + r[k + 1]);
        double dm = r[k] - r[k + 1];
        dr_mid[k] = (dm > 1.0) ? dm : 1.0;
    }
    __syncthreads();
    for (int k = threadIdx.x; k < Nd; k += blockDim.x) {
        if (k == 0) dr_cell[0] = 0.5 * dr_mid[0];
        else if (k == Nd - 1) dr_cell[Nd - 1] = 0.5 * dr_mid[Nd - 2];
        else dr_cell[k] = 0.5 * (dr_mid[k - 1] + dr_mid[k]);
    }
    __syncthreads();

    double qf[MAX_ND];
    double U_up[MAX_ND];
    double D_dn[MAX_ND];
    double diag_inv[MAX_ND];
    double fac_div[MAX_ND];
    double h_coeff[MAX_ND];
    double kap_l[MAX_ND];
    double dBdT_l[MAX_ND];
    double w_lam = 0.0;
    double x_bot = 0.5 / dr_cell[Nd - 1];

    if (active) {
        w_lam = d_lam_cm[lam_i];
        double q_sph[MAX_ND];
        double cond_arr[MAX_ND];
        double d_tilde[MAX_ND];
        double t_plus[MAX_ND];
        double e_plus[MAX_ND];

        for (int k = 0; k < Nd; ++k) {
            size_t idx = (size_t)k * Nlam + lam_i;
            double Jk = J_lam[idx];
            double fk = (Jk > 1.0e-300) ? (K_lam[idx] / Jk) : (1.0 / 3.0);
            if (fk < 0.08) fk = 0.08;
            else if (fk > 0.999) fk = 0.999;
            qf[k] = fk;
            kap_l[k] = kappa[idx];
            dBdT_l[k] = dBdT_lam[idx];
        }

        double J0 = J_lam[lam_i];
        double h0 = (J0 > 1.0e-300) ? (H_surf_lam[lam_i] / J0) : 0.5;
        if (h0 < 0.1) h0 = 0.1;
        else if (h0 > 1.0) h0 = 1.0;

        q_sph[Nd - 1] = 1.0;
        for (int k = Nd - 2; k >= 0; --k) {
            double fk_m = 0.5 * (qf[k] + qf[k + 1]);
            double dlnq = plane_parallel ? 0.0 : ((3.0 * fk_m - 1.0) / (r_mid[k] * fk_m)) * dr_mid[k];
            if (dlnq > 20.0) dlnq = 20.0;
            else if (dlnq < -20.0) dlnq = -20.0;
            q_sph[k] = q_sph[k + 1] * exp(dlnq);
        }
        for (int k = 0; k < Nd; ++k) qf[k] = q_sph[k] * qf[k];

        for (int k = 0; k < Nd - 1; ++k) {
            size_t idx0 = (size_t)k * Nlam + lam_i;
            size_t idx1 = (size_t)(k + 1) * Nlam + lam_i;
            double c0 = kap_l[k] + sigma[idx0];
            double c1 = kap_l[k + 1] + sigma[idx1];
            if (c0 < 1.0e-35) c0 = 1.0e-35;
            if (c1 < 1.0e-35) c1 = 1.0e-35;
            double chi_m = log_mean_chi(c0, c1);
            double q_m = 0.5 * (q_sph[k] + q_sph[k + 1]);
            double rg_m = plane_parallel ? R1 : r_mid[k];
            cond_arr[k] = (rg_m * rg_m) / (q_m * chi_m * dr_mid[k]);

            if (k >= k_switch) {
                double geom_fac = ((rg_m / R1) * (rg_m / R1)) * four_pi * w_lam / flux_target;
                h_coeff[k] = geom_fac / (q_m * chi_m * dr_mid[k]);
            }
        }

        for (int k = 0; k < Nd; ++k) {
            double dk_op = (kap_l[k] > 1.0e-35) ? kap_l[k] : 1.0e-35;
            if (k == 0) dk_op += h0 / dr_cell[0];
            if (k == Nd - 1) dk_op += x_bot;
            double rg_k = plane_parallel ? R1 : r[k];
            double vol_k = rg_k * rg_k * dr_cell[k];
            d_tilde[k] = (vol_k / qf[k]) * dk_op;
            if (k <= k_switch) {
                fac_div[k] = four_pi * kap_l[k] * w_lam / q_rad_norm[k];
            }
        }

        // Zero-subtraction symmetric M-matrix Green's function (no optically-thin cancellation)
        t_plus[0] = 0.0;
        e_plus[0] = d_tilde[0];
        for (int i = 1; i < Nd; ++i) {
            double Kk = cond_arr[i - 1];
            double ep_prev = e_plus[i - 1];
            double tp_i = Kk * ep_prev / (ep_prev + Kk);
            t_plus[i] = tp_i;
            e_plus[i] = d_tilde[i] + tp_i;
        }
        for (int i = 0; i < Nd - 1; ++i) {
            double Kk = cond_arr[i];
            U_up[i] = -(qf[i + 1] / qf[i]) * (Kk / (e_plus[i] + Kk));
        }

        double e_m = d_tilde[Nd - 1];
        double rg_last = plane_parallel ? R1 : r[Nd - 1];
        double vol_last = rg_last * rg_last * dr_cell[Nd - 1];
        diag_inv[Nd - 1] = vol_last / (qf[Nd - 1] * (d_tilde[Nd - 1] + t_plus[Nd - 1]));
        for (int i = Nd - 2; i >= 0; --i) {
            double Kk = cond_arr[i];
            D_dn[i + 1] = -(qf[i] / qf[i + 1]) * (Kk / (e_m + Kk));
            double t_m = Kk * e_m / (e_m + Kk);
            e_m = d_tilde[i] + t_m;
            double rg_i = plane_parallel ? R1 : r[i];
            double vol_i = rg_i * rg_i * dr_cell[i];
            diag_inv[i] = vol_i / (qf[i] * (d_tilde[i] + t_plus[i] + t_m));
        }
    }

    // 1) Diagonal Planck emission derivative on divergence rows k = 0 .. k_switch
    for (int k = 0; k <= k_switch; ++k) {
        double d_add = 0.0;
        if (active) {
            d_add = fac_div[k] * dBdT_l[k];
            if (has_dln) {
                size_t idx = (size_t)k * Nlam + lam_i;
                double dl = dln_chi_dT[idx];
                if (dl != 0.0) {
                    d_add += fac_div[k] * dl * (B_lam[idx] - J_lam[idx]);
                }
            }
        }
        double sum_d = warp_reduce_sum(d_add);
        if (lane == 0) s_warp[warp_id][k] = sum_d;
    }
    __syncthreads();
    for (int k = threadIdx.x; k <= k_switch; k += blockDim.x) {
        double blk_sum = 0.0;
        for (int w = 0; w < 8; ++w) blk_sum += s_warp[w][k];
        if (blk_sum != 0.0) {
            atomicAdd(&jac_out[k * Nd + k], blk_sum);
        }
    }
    __syncthreads();

    // 2) Exact O(Nd) Green's function column-by-column + block-level warp reduction (1 atomicAdd/block)
    double col[MAX_ND];
    for (int j = 0; j < Nd; ++j) {
        double rhs_j = 0.0;
        if (active) {
            double src_j = dBdT_l[j];
            if (has_dln && j <= k_switch) {
                size_t idx_j = (size_t)j * Nlam + lam_i;
                double dl_j = dln_chi_dT[idx_j];
                if (dl_j != 0.0) {
                    src_j += dl_j * (B_lam[idx_j] - J_lam[idx_j]);
                }
            }
            rhs_j = kap_l[j] * src_j;
            if (j == Nd - 1) rhs_j += x_bot * dBdT_l[j];
            if (rhs_j != 0.0) {
                double g_cur = diag_inv[j] * rhs_j;
                col[j] = g_cur;
                for (int i = j - 1; i >= 0; --i) {
                    g_cur = -U_up[i] * g_cur;
                    col[i] = g_cur;
                }
                g_cur = col[j];
                for (int i = j + 1; i < Nd; ++i) {
                    g_cur = -D_dn[i] * g_cur;
                    col[i] = g_cur;
                }
            }
        }
        int has_src = (active && rhs_j != 0.0) ? 1 : 0;
        if (__syncthreads_or(has_src) == 0) continue;

        for (int r_i = 0; r_i < Nd; ++r_i) {
            double v = 0.0;
            if (has_src) {
                if (r_i <= k_switch) {
                    v = -fac_div[r_i] * col[r_i];
                } else {
                    int m = r_i - 1;
                    v = h_coeff[m] * (qf[r_i] * col[r_i] - qf[m] * col[m]);
                }
            }
            double s = warp_reduce_sum(v);
            if (lane == 0) s_warp[warp_id][r_i] = s;
        }
        __syncthreads();
        for (int r_i = threadIdx.x; r_i < Nd; r_i += blockDim.x) {
            double blk_sum = 0.0;
            for (int w = 0; w < 8; ++w) blk_sum += s_warp[w][r_i];
            if (blk_sum != 0.0) {
                atomicAdd(&jac_out[r_i * Nd + j], blk_sum);
            }
        }
        __syncthreads();
    }
}
"""

_COMPILED_BASE = {}
_COMPILED_RT_BY_MAXND = {}


def _get_base_kernels():
    if _COMPILED_BASE:
        return _COMPILED_BASE
    if not _init_cuda():
        raise RuntimeError("CUDA GPU not available")
    cp = _cp
    m_op = cp.RawModule(code=_GPU_OPACITY_ALL_LAYERS_SRC, backend="nvrtc")
    m_rs = cp.RawModule(code=_GPU_ROSSELAND_SINGLE_SRC, backend="nvrtc")
    m_pl = cp.RawModule(code=_GPU_PLANCK_AND_ROSS_ALL_SRC, backend="nvrtc")

    _COMPILED_BASE["opacity_all"] = m_op.get_function("opacity_all_layers_kernel")
    _COMPILED_BASE["ross_single"] = m_rs.get_function("rosseland_single_layer_kernel")
    _COMPILED_BASE["planck_all"] = m_pl.get_function("planck_all_layers_kernel")
    _COMPILED_BASE["ross_all"] = m_pl.get_function("rosseland_all_layers_kernel")
    return _COMPILED_BASE


def _get_rt_kernels(Nd: int):
    max_nd = 80 if Nd <= 80 else (160 if Nd <= 160 else 256)
    if max_nd in _COMPILED_RT_BY_MAXND:
        return _COMPILED_RT_BY_MAXND[max_nd]
    if not _init_cuda():
        raise RuntimeError("CUDA GPU not available")
    cp = _cp
    m_rt = cp.RawModule(code=_GPU_SPHERICAL_FEAUTRIER_TMPL.replace("__MAX_ND__", str(max_nd)), backend="nvrtc")
    m_jac = cp.RawModule(code=_GPU_VEF_JACOBIAN_TMPL.replace("__MAX_ND__", str(max_nd)), backend="nvrtc")
    res = {
        "feautrier": m_rt.get_function("spherical_feautrier_kernel"),
        "rt_reduce": m_rt.get_function("rt_moments_reduce_kernel"),
        "vef_jac": m_jac.get_function("vef_jacobian_kernel"),
    }
    _COMPILED_RT_BY_MAXND[max_nd] = res
    return res


_H2D_CHUNK_F32 = 8_388_608  # 32 MB per slice to avoid multi-GB Windows WDDM cudaHostAlloc


def _copy_f32_chunked(dst_flat_gpu, dst_offset: int, src_arr: np.ndarray) -> int:
    """Copy a float32 host array to device slice in <=32 MB chunks to avoid huge cudaHostAlloc."""
    src = np.ascontiguousarray(src_arr, dtype=np.float32).ravel()
    n = src.size
    for i0 in range(0, n, _H2D_CHUNK_F32):
        i1 = min(i0 + _H2D_CHUNK_F32, n)
        dst_flat_gpu[dst_offset + i0 : dst_offset + i1].set(src[i0:i1])
    return n


def _to_gpu_f32(arr: np.ndarray):
    """Allocate a GPU float32 array and upload host data in <=32 MB chunks."""
    cp = _cp
    src = np.ascontiguousarray(arr, dtype=np.float32)
    flat_gpu = cp.empty(src.size, dtype=cp.float32)
    _copy_f32_chunked(flat_gpu, 0, src)
    return flat_gpu.reshape(src.shape)


def stage_molecular_table_on_gpu(table) -> None:
    """Upload a freshly loaded molecular table to VRAM (full and stride-4 copies) and drop its full host array.

    The host keeps only the stride-4 copy, which is all the post-solve diagnostics read; GPUOpacityEngine reuses
    the staged VRAM arrays instead of uploading again. Values are bit-identical to uploading at engine set-up.
    """
    if not _init_cuda():
        return
    arr = np.ascontiguousarray(table.ln_xsec, dtype=np.float32)
    table._gpu_full = _to_gpu_f32(arr)
    if arr.shape[2] >= 4:
        arr_s4 = np.ascontiguousarray(arr[:, :, ::4], dtype=np.float32)
        table._gpu_s4 = _to_gpu_f32(arr_s4)
    else:
        arr_s4 = arr
        table._gpu_s4 = table._gpu_full
    table.release_full_host_table(arr_s4)


class GPUOpacityEngine:
    """GPU-resident counterpart of OpacityEngine keeping atomic + molecular tables in VRAM."""

    def __init__(
        self,
        wl_full_nm: np.ndarray,
        eos: EOSSolver,
        atomic_table: Optional[AtomicOpacityTable],
        mol_tables: Dict[str, MolecularOpacityTable],
    ):
        _get_base_kernels()
        cp = _cp
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

        self.wl_full_nm = np.ascontiguousarray(wl_full_nm, dtype=np.float64)
        self.Nlam_full = len(self.wl_full_nm)
        self.eos = eos

        self.wl_full_gpu = cp.asarray(self.wl_full_nm)
        self._subgrid_cache: Dict[int, Tuple[object, object]] = {}

        self._empty_f32 = cp.zeros(1, dtype=cp.float32)
        self._empty_i32 = cp.zeros(1, dtype=cp.int32)
        lazy_atom = atomic_table is not None and atomic_table.is_lazy
        self._atom_lazy = lazy_atom
        if atomic_table is not None:
            n_ta, n_pa, _ = atomic_table.ln_kappa_grid.shape
            self.atom_nPa = n_pa
            if lazy_atom:
                # On-demand table: only the computed cells are stored in VRAM, one row each in fill order, and
                # atom_slot maps cell (iT, iP) -> row. Row 0 is all-NaN and every cell not computed yet points to it
                # (as the former NaN-filled full table did). A model uses a few hundred of the 3876 cells, so this
                # needs ~0.1-0.2 GB instead of ~2.3 GB (full + stride-4 tables at R = 20,000).
                self._atom_slot_host = np.zeros(n_ta * n_pa, dtype=np.int32)
                self._atom_rows_used = 1
                cap = 1 + len(atomic_table._filled) + 128
                self.atom_ln_k_gpu = cp.full((cap, self.Nlam_full), cp.nan, dtype=cp.float32)
            else:
                self._atom_slot_host = np.arange(n_ta * n_pa, dtype=np.int32)  # full table: row = iT * nP + iP
                self.atom_ln_k_gpu = _to_gpu_f32(atomic_table.ln_kappa_grid)
            self.atom_slot_gpu = cp.asarray(self._atom_slot_host)
        else:
            self.atom_ln_k_gpu = None
            self.atom_slot_gpu = None
            self.atom_nPa = 0

        # Molecular ln_xsec tables: one VRAM array per molecule (reused if already staged at load time)
        self.mol_names = list(mol_tables.keys())
        self.Nmol = len(self.mol_names)
        cont_logT_grid, cont_table = get_continuum_grid_table(self.wl_full_nm)
        self._cont_logT_grid = np.ascontiguousarray(cont_logT_grid, dtype=np.float64)
        self._cont_table = np.ascontiguousarray(cont_table, dtype=np.float32)
        self._idx_cache = LayerGridIndexCache(atomic_table, self.mol_names, mol_tables, cont_logT_grid)

        self._has_s4 = self.Nlam_full >= 4
        self.Nlam_s4 = len(self.wl_full_nm[::4]) if self._has_s4 else 0
        self.wl_s4_gpu = cp.asarray(np.ascontiguousarray(self.wl_full_nm[::4], dtype=np.float64)) if self._has_s4 else None
        self.cont_table_gpu = _to_gpu_f32(cont_table)
        self.cont_table_s4_gpu = (
            _to_gpu_f32(cont_table[:, :, ::4])
            if self._has_s4
            else self.cont_table_gpu
        )
        if atomic_table is not None and self._has_s4:
            if lazy_atom:
                self.atom_ln_k_s4_gpu = cp.full((self.atom_ln_k_gpu.shape[0], self.Nlam_s4), cp.nan, dtype=cp.float32)
            else:
                self.atom_ln_k_s4_gpu = _to_gpu_f32(atomic_table.ln_kappa_grid[:, :, ::4])
        else:
            self.atom_ln_k_s4_gpu = None
        self._atomic_table = atomic_table
        if lazy_atom:
            atomic_table.register_fill_listener(self._on_atomic_cells_filled)
            if atomic_table._filled:
                self._on_atomic_cells_filled(sorted(atomic_table._filled))

        self._mol_dev = []  # keeps the per-molecule VRAM arrays alive for this engine
        ptrs: List[int] = []
        ptrs_s4: List[int] = []
        nTs: List[int] = []
        for mn in self.mol_names:
            mt = mol_tables[mn]
            full_g = getattr(mt, "_gpu_full", None)
            s4_g = getattr(mt, "_gpu_s4", None)
            if full_g is None:
                arr = np.ascontiguousarray(mt.ln_xsec, dtype=np.float32)
                full_g = _to_gpu_f32(arr)
                s4_g = _to_gpu_f32(np.ascontiguousarray(arr[:, :, ::4], dtype=np.float32)) if self._has_s4 else full_g
            elif not self._has_s4:
                s4_g = full_g
            self._mol_dev.extend([full_g, s4_g])
            ptrs.append(int(full_g.data.ptr))
            ptrs_s4.append(int(s4_g.data.ptr))
            nTs.append(len(mt.T_grid))
        if not ptrs:
            self._mol_dev.append(cp.zeros(1, dtype=cp.float32))
            ptrs = [int(self._mol_dev[-1].data.ptr)]
            ptrs_s4 = list(ptrs)
            nTs = [1]
        self.mol_ptr_gpu = cp.asarray(np.array(ptrs, dtype=np.uint64))
        self.mol_ptr_s4_gpu = cp.asarray(np.array(ptrs_s4, dtype=np.uint64))
        self.mol_nT_gpu = cp.asarray(np.array(nTs, dtype=np.int32))
        cp.get_default_pinned_memory_pool().free_all_blocks()

        # Pre-allocated host & device scratch buffers for single-layer Rosseland calls
        n_m_alloc = max(self.Nmol, 1)
        # Single-layer Rosseland inputs: one pinned host buffer and one device buffer with identical layouts,
        # holding typed views (float64 blocks first, then int32), so each call needs one host->device copy.
        # The leading 2-double output accumulator stays zero on the host, so the same copy also resets it.
        layout = [
            ("out_nd", np.float64, (2,)),
            ("p1", np.float64, (1, L_CONT_STRIDE)),
            ("cw1", np.float64, (1, N_CONT_CHANNELS)),
            ("mw1", np.float64, (1, n_m_alloc, 3)),
            ("ai1", np.int32, (1, 7)),
            ("ca1", np.int32, (1, N_CONT_CHANNELS)),
            ("mi1", np.int32, (1, n_m_alloc, 4)),
        ]
        offsets = {}
        nbytes = 0
        for name, dt, shape in layout:
            nbytes = (nbytes + 7) // 8 * 8
            offsets[name] = nbytes
            nbytes += int(np.prod(shape)) * np.dtype(dt).itemsize
        nbytes = (nbytes + 7) // 8 * 8
        self._pack_nbytes = nbytes
        self._h_pack_mem = cp.cuda.alloc_pinned_memory(nbytes)
        self._h_pack = np.frombuffer(self._h_pack_mem, dtype=np.uint8, count=nbytes)
        self._h_pack[:] = 0
        self._d_pack = cp.zeros(nbytes, dtype=cp.uint8)
        h_views = {}
        d_views = {}
        for name, dt, shape in layout:
            o = offsets[name]
            n_b = int(np.prod(shape)) * np.dtype(dt).itemsize
            h_views[name] = self._h_pack[o : o + n_b].view(dt).reshape(shape)
            d_views[name] = cp.ndarray(shape, dtype=dt, memptr=self._d_pack.data + o)
        self._h_p1, self._h_ai1, self._h_cw1 = h_views["p1"], h_views["ai1"], h_views["cw1"]
        self._h_ca1, self._h_mi1, self._h_mw1 = h_views["ca1"], h_views["mi1"], h_views["mw1"]
        self._d_p1, self._d_ai1, self._d_cw1 = d_views["p1"], d_views["ai1"], d_views["cw1"]
        self._d_ca1, self._d_mi1, self._d_mw1 = d_views["ca1"], d_views["mi1"], d_views["mw1"]
        self._d_out_nd = d_views["out_nd"]
        self._dummy_dbdt = cp.zeros(1, dtype=cp.float64)
        self._hse_dbdt_cache: Dict[Tuple[float, int], object] = {}

    def get_subgrid_gpu(self, stride: int):
        """Return cached (wl_sub_gpu, w_sub_cm_gpu) in VRAM for given wavelength stride."""
        if stride not in self._subgrid_cache:
            cp = _cp
            wl_sub = np.ascontiguousarray(self.wl_full_nm[::stride], dtype=np.float64)
            w_sub = np.ascontiguousarray(compute_trapezoidal_weights_cm(wl_sub), dtype=np.float64)
            self._subgrid_cache[stride] = (cp.asarray(wl_sub), cp.asarray(w_sub))
        return self._subgrid_cache[stride]

    def _select_tables_for_stride(self, stride: int):
        if self._has_s4 and (stride % 4 == 0):
            eff_stride = stride // 4
            nlam_t = self.Nlam_s4
            wl_t = self.wl_s4_gpu
            cont_t = self.cont_table_s4_gpu
            atom_t = self.atom_ln_k_s4_gpu if self.atom_ln_k_s4_gpu is not None else self._empty_f32
            mol_p = self.mol_ptr_s4_gpu
        else:
            eff_stride = stride
            nlam_t = self.Nlam_full
            wl_t = self.wl_full_gpu
            cont_t = self.cont_table_gpu
            atom_t = self.atom_ln_k_gpu if self.atom_ln_k_gpu is not None else self._empty_f32
            mol_p = self.mol_ptr_gpu
        return eff_stride, nlam_t, wl_t, cont_t, atom_t, mol_p

    def _on_atomic_cells_filled(self, keys: List[int]) -> None:
        """Upload newly computed atomic-table cells into the compact VRAM full and stride-4 tables."""
        cp = _cp
        grid = self._atomic_table.ln_kappa_grid  # type: ignore[union-attr]
        nP = grid.shape[1]
        k_arr = np.asarray(sorted(int(k) for k in keys), dtype=np.int64)
        if k_arr.size == 0 or self.atom_ln_k_gpu is None or not self._atom_lazy:
            return
        slots = self._atom_slot_host[k_arr]
        new = slots == 0
        n_new = int(np.count_nonzero(new))
        if n_new:
            first = self._atom_rows_used
            need = first + n_new
            cap = self.atom_ln_k_gpu.shape[0]
            if need > cap:  # grow by 1.5x (old rows copied; unused rows stay NaN)
                new_cap = max(need, int(cap * 1.5) + 64)
                grown = cp.full((new_cap, self.Nlam_full), cp.nan, dtype=cp.float32)
                grown[:first] = self.atom_ln_k_gpu[:first]
                self.atom_ln_k_gpu = grown
                if self.atom_ln_k_s4_gpu is not None:
                    grown4 = cp.full((new_cap, self.Nlam_s4), cp.nan, dtype=cp.float32)
                    grown4[:first] = self.atom_ln_k_s4_gpu[:first]
                    self.atom_ln_k_s4_gpu = grown4
            slots[new] = np.arange(first, need, dtype=np.int32)
            self._atom_slot_host[k_arr[new]] = slots[new]
            self._atom_rows_used = need
            self.atom_slot_gpu = cp.asarray(self._atom_slot_host)
        iT_h, iP_h = k_arr // nP, k_arr % nP
        rows = np.ascontiguousarray(grid[iT_h, iP_h], dtype=np.float32)
        rows_g = cp.asarray(slots.astype(np.int64))
        self.atom_ln_k_gpu[rows_g] = cp.asarray(rows)
        if self.atom_ln_k_s4_gpu is not None:
            self.atom_ln_k_s4_gpu[rows_g] = cp.asarray(np.ascontiguousarray(rows[:, ::4]))

    def prepare_hse_cache(self, T_arr: np.ndarray, stride: int = 4) -> None:
        """Batch-compute dBdT rows in VRAM once for all unique T in an HSE sweep."""
        T_vals = sorted({max(float(t), 100.0) for t in T_arr})
        T_set = set(T_vals)
        stale = [key for key in self._hse_dbdt_cache if key[1] == stride and key[0] not in T_set]
        for key in stale:
            del self._hse_dbdt_cache[key]
        missing = [t for t in T_vals if (t, stride) not in self._hse_dbdt_cache]
        if not missing:
            return
        wl_sub_gpu, _ = self.get_subgrid_gpu(stride)
        _, dBdT_gpu = planck_lambda_and_dBdT_gpu(wl_sub_gpu, np.array(missing, dtype=np.float64))
        for idx, t in enumerate(missing):
            self._hse_dbdt_cache[(t, stride)] = dBdT_gpu[idx]

    def clear_hse_cache(self) -> None:
        self._hse_dbdt_cache.clear()

    def all_layers_gpu(
        self, T_arr: np.ndarray, P_arr: np.ndarray, eos_states: List[EOSState], stride: int = 1
    ):
        """Evaluate (kappa_gpu, sigma_gpu) directly in VRAM on wl_full_nm[::stride]."""
        cp = _cp
        ker = _get_base_kernels()["opacity_all"]
        Nd = len(T_arr)
        wl_sub_gpu, _ = self.get_subgrid_gpu(stride)
        Nlam_sub = int(len(wl_sub_gpu))

        p_layer, atom_idx, cont_w, cont_act, mol_idx, mol_w = pack_layer_params(T_arr, P_arr, eos_states, self._idx_cache)
        p_layer_g = cp.asarray(p_layer)
        atom_idx_g = cp.asarray(atom_idx)
        cont_w_g = cp.asarray(cont_w)
        cont_act_g = cp.asarray(cont_act)
        mol_idx_g = cp.asarray(mol_idx)
        mol_w_g = cp.asarray(mol_w)

        kap_gpu = cp.empty((Nd, Nlam_sub), dtype=cp.float64)
        sig_gpu = cp.empty((Nd, Nlam_sub), dtype=cp.float64)
        has_atom = 1 if self.atom_ln_k_gpu is not None else 0
        eff_stride, nlam_t, wl_t, cont_t, atom_ptr, mol_p = self._select_tables_for_stride(stride)

        bx = 256
        gx = (Nlam_sub + bx - 1) // bx
        ker(
            (gx, Nd),
            (bx,),
            (
                np.int32(Nd),
                np.int32(Nlam_sub),
                np.int32(nlam_t),
                np.int32(eff_stride),
                wl_t,
                p_layer_g,
                atom_idx_g,
                cont_t,
                cont_w_g,
                cont_act_g,
                np.int32(has_atom),
                atom_ptr,
                self.atom_slot_gpu if has_atom else self._empty_i32,
                np.int32(self.atom_nPa),
                np.int32(self.Nmol),
                mol_p,
                self.mol_nT_gpu,
                mol_idx_g,
                mol_w_g,
                kap_gpu,
                sig_gpu,
            ),
        )
        return kap_gpu, sig_gpu

    def rosseland_at_tp(
        self, T: float, P_gas: float, stride: int = 4, with_thermo: bool = True
    ) -> Tuple[EOSState, float]:
        """Compute EOSState on CPU and fused Rosseland mean opacity [cm^2/g] on GPU."""
        ker = _get_base_kernels()["ross_single"]
        st = self.eos.solve(T, P_gas, with_thermo=with_thermo)
        _, w_sub_gpu = self.get_subgrid_gpu(stride)
        Nlam_sub = int(len(w_sub_gpu))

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
        # One host->device copy for all six input blocks plus the zeroed output accumulator
        self._d_pack.set(self._h_pack)

        T_key = max(float(T), 100.0)
        cached_row = self._hse_dbdt_cache.get((T_key, stride))
        use_precomp = 1 if cached_row is not None else 0
        dbdt_ptr = cached_row if cached_row is not None else self._dummy_dbdt

        has_atom = 1 if self.atom_ln_k_gpu is not None else 0
        eff_stride, nlam_t, wl_t, cont_t, atom_ptr, mol_p = self._select_tables_for_stride(stride)

        bx = 256
        gx = (Nlam_sub + bx - 1) // bx
        ker(
            (gx,),
            (bx,),
            (
                np.int32(Nlam_sub),
                np.int32(nlam_t),
                np.int32(eff_stride),
                wl_t,
                w_sub_gpu,
                self._d_p1,
                self._d_ai1,
                cont_t,
                self._d_cw1,
                self._d_ca1,
                np.int32(has_atom),
                atom_ptr,
                self.atom_slot_gpu if has_atom else self._empty_i32,
                np.int32(self.atom_nPa),
                np.int32(self.Nmol),
                mol_p,
                self.mol_nT_gpu,
                self._d_mi1,
                self._d_mw1,
                np.int32(use_precomp),
                dbdt_ptr,
                self._d_out_nd,
            ),
        )
        num_den = self._d_out_nd.get()
        chi_vol_ross = float(num_den[1]) / max(float(num_den[0]), 1.0e-300)
        return st, chi_vol_ross / max(st.rho, 1.0e-30)


def planck_lambda_and_dBdT_gpu(wl_sub_gpu, T: np.ndarray):
    """Compute B_lam_gpu and dBdT_lam_gpu ((Nd, Nlam_sub) float64) directly in VRAM."""
    ker = _get_base_kernels()["planck_all"]
    cp = _cp
    Nd = len(T)
    Nlam_sub = int(len(wl_sub_gpu))
    B_gpu = cp.empty((Nd, Nlam_sub), dtype=cp.float64)
    dBdT_gpu = cp.empty((Nd, Nlam_sub), dtype=cp.float64)
    T_gpu = cp.asarray(np.ascontiguousarray(T, dtype=np.float64))
    bx = 256
    gx = (Nlam_sub + bx - 1) // bx
    ker((gx, Nd), (bx,), (np.int32(Nd), np.int32(Nlam_sub), wl_sub_gpu, T_gpu, B_gpu, dBdT_gpu))
    return B_gpu, dBdT_gpu


def compute_rosseland_mean_gpu(kappa_gpu, sigma_gpu, rho: np.ndarray, dBdT_gpu, w_sub_gpu) -> np.ndarray:
    """Compute Rosseland mean mass opacity [cm^2/g] across all layers in VRAM."""
    ker = _get_base_kernels()["ross_all"]
    cp = _cp
    Nd, Nlam_sub = kappa_gpu.shape
    rho_gpu = cp.asarray(np.ascontiguousarray(rho, dtype=np.float64))
    out_gpu = cp.empty(Nd, dtype=cp.float64)
    ker(
        (Nd,),
        (256,),
        (np.int32(Nd), np.int32(Nlam_sub), kappa_gpu, sigma_gpu, rho_gpu, dBdT_gpu, w_sub_gpu, out_gpu),
    )
    return cp.asnumpy(out_gpu)


@dataclass
class GPURTResult:
    """1D radiative profiles on host + 2D spectral moments retained in GPU VRAM."""

    F_rad_mid: np.ndarray
    F_rad_surf: float
    q_rad: np.ndarray
    q_thermal: np.ndarray
    g_rad: np.ndarray
    pradk: float
    P_rad: np.ndarray
    J_lam_gpu: object
    K_lam_gpu: object
    H_surf_lam_gpu: object
    B_lam_gpu: object
    dBdT_lam_gpu: object
    n_scat_unconv: int = 0


def solve_spherical_rt_gpu(
    r: np.ndarray,
    T: np.ndarray,
    rho: np.ndarray,
    wl_sub_gpu,
    w_sub_gpu,
    kappa_gpu,
    sigma_gpu,
    B_lam_gpu=None,
    dBdT_lam_gpu=None,
    top_column_mass: float = 0.0,
    plane_parallel: bool = False,
) -> GPURTResult:
    """Solve 1D spherical Feautrier + ALI radiative transfer on GPU and keep moments in VRAM.

    top_column_mass: column mass above r_0 [g/cm^2] (HSE RHOX[0]); it irradiates r_0 with
    I^- = S_0 (1 - exp(-tau_top/mu)). 0 keeps the vacuum (I^- = 0) upper boundary.
    """
    Nd, Nlam = kappa_gpu.shape
    if Nd > 256:
        raise ValueError(f"GPU spherical_feautrier_kernel supports Nd <= 256, got {Nd}")
    rt_k = _get_rt_kernels(Nd)
    cp = _cp
    ker = rt_k["feautrier"]
    ker_red = rt_k["rt_reduce"]

    if B_lam_gpu is None or dBdT_lam_gpu is None:
        B_lam_gpu, dBdT_lam_gpu = planck_lambda_and_dBdT_gpu(wl_sub_gpu, T)

    p_rays, k_max_ray, is_core, z_grid, mu_grid, wJ, wK, wH, wHs = build_rays(r, plane_parallel, n_core=12)
    Nray = len(p_rays)
    dz_grid = np.ascontiguousarray(z_grid[:, :-1] - z_grid[:, 1:], dtype=np.float64)
    dT_dr_bot = max((T[Nd - 1] - T[Nd - 2]) / max(r[Nd - 2] - r[Nd - 1], 1.0), 0.0)

    r_g = cp.asarray(np.ascontiguousarray(r, dtype=np.float64))
    k_max_g = cp.asarray(np.ascontiguousarray(k_max_ray, dtype=np.int32))
    is_core_g = cp.asarray(np.ascontiguousarray(is_core, dtype=np.uint8))
    dz_g = cp.asarray(dz_grid)
    mu_g = cp.asarray(np.ascontiguousarray(mu_grid, dtype=np.float64))
    wJ_g = cp.asarray(np.ascontiguousarray(wJ, dtype=np.float64))
    wK_g = cp.asarray(np.ascontiguousarray(wK, dtype=np.float64))
    wH_g = cp.asarray(np.ascontiguousarray(wH, dtype=np.float64))
    wHs_g = cp.asarray(np.ascontiguousarray(wHs, dtype=np.float64))

    J_gpu = cp.empty((Nd, Nlam), dtype=cp.float64)
    K_gpu = cp.empty((Nd, Nlam), dtype=cp.float64)
    H_mid_gpu = cp.empty((Nd - 1, Nlam), dtype=cp.float64)
    H_surf_gpu = cp.empty(Nlam, dtype=cp.float64)
    H_layer_gpu = cp.empty((Nd, Nlam), dtype=cp.float64)
    unconv_gpu = cp.zeros(1, dtype=cp.int32)

    bx = 128
    gx = (Nlam + bx - 1) // bx
    ker(
        (gx,),
        (bx,),
        (
            np.int32(Nd),
            np.int32(Nlam),
            np.int32(Nray),
            r_g,
            k_max_g,
            is_core_g,
            dz_g,
            mu_g,
            wJ_g,
            wK_g,
            wH_g,
            wHs_g,
            kappa_gpu,
            sigma_gpu,
            B_lam_gpu,
            dBdT_lam_gpu,
            np.float64(dT_dr_bot),
            np.float64(max(float(top_column_mass), 0.0) / max(float(rho[0]), 1.0e-30)),
            J_gpu,
            K_gpu,
            H_mid_gpu,
            H_surf_gpu,
            H_layer_gpu,
            unconv_gpu,
        ),
    )
    n_unconv = int(unconv_gpu.get()[0])
    if n_unconv > 0:
        print(
            f"[RT] WARNING: {n_unconv}/{Nlam} wavelengths did not converge "
            "scattering ALI (err_est<1e-5, rel/res<1e-6) within 400 iterations."
        )

    four_pi = 4.0 * PI
    four_pi_over_c = four_pi / C_LIGHT
    out_6xNd_gpu = cp.empty((6, Nd), dtype=cp.float64)
    ker_red(
        (Nd,),
        (256,),
        (
            np.int32(Nd),
            np.int32(Nlam),
            kappa_gpu,
            sigma_gpu,
            B_lam_gpu,
            J_gpu,
            K_gpu,
            H_mid_gpu,
            H_layer_gpu,
            H_surf_gpu,
            w_sub_gpu,
            np.float64(four_pi),
            np.float64(four_pi_over_c),
            out_6xNd_gpu,
        ),
    )
    res_cpu = out_6xNd_gpu.get()
    F_rad_mid = np.ascontiguousarray(res_cpu[0, : Nd - 1], dtype=np.float64)
    q_rad = np.ascontiguousarray(res_cpu[1], dtype=np.float64)
    q_thermal = np.ascontiguousarray(res_cpu[2], dtype=np.float64)
    g_rad_num = res_cpu[3]
    g_rad = g_rad_num / (np.maximum(rho, 1.0e-30) * C_LIGHT)
    P_rad = np.ascontiguousarray(res_cpu[4], dtype=np.float64)
    F_rad_surf = float(res_cpu[5, 0])

    return GPURTResult(
        F_rad_mid=F_rad_mid,
        F_rad_surf=F_rad_surf,
        q_rad=q_rad,
        q_thermal=q_thermal,
        g_rad=g_rad,
        pradk=float(P_rad[0]),
        P_rad=P_rad,
        J_lam_gpu=J_gpu,
        K_lam_gpu=K_gpu,
        H_surf_lam_gpu=H_surf_gpu,
        B_lam_gpu=B_lam_gpu,
        dBdT_lam_gpu=dBdT_lam_gpu,
        n_scat_unconv=n_unconv,
    )


def build_vef_jacobian_gpu(
    r: np.ndarray,
    R1: float,
    Teff: float,
    k_switch: int,
    kappa_gpu,
    sigma_gpu,
    dBdT_lam_gpu,
    J_lam_gpu,
    K_lam_gpu,
    H_surf_lam_gpu,
    w_sub_gpu,
    q_rad_norm: np.ndarray,
    B_lam_gpu=None,
    dln_chi_dT_gpu=None,
    plane_parallel: bool = False,
) -> np.ndarray:
    """Assemble exact N-layer radiative Jacobian dR_rad / dT on GPU via warp-reduced FP64 atomics."""
    Nd, Nlam = kappa_gpu.shape
    if Nd > 256:
        raise ValueError(f"GPU vef_jacobian_kernel supports Nd <= 256, got {Nd}")
    ker = _get_rt_kernels(Nd)["vef_jac"]
    cp = _cp

    r_g = cp.asarray(np.ascontiguousarray(r, dtype=np.float64))
    q_norm_g = cp.asarray(np.ascontiguousarray(q_rad_norm, dtype=np.float64))
    jac_gpu = cp.zeros((Nd, Nd), dtype=cp.float64)

    has_dln = int(
        B_lam_gpu is not None
        and dln_chi_dT_gpu is not None
        and getattr(dln_chi_dT_gpu, "shape", None) == (Nd, Nlam)
    )
    B_arg = B_lam_gpu if has_dln else dBdT_lam_gpu
    dln_arg = dln_chi_dT_gpu if has_dln else dBdT_lam_gpu

    bx = 256
    gx = (Nlam + bx - 1) // bx
    ker(
        (gx,),
        (bx,),
        (
            np.int32(Nd),
            np.int32(Nlam),
            r_g,
            np.float64(R1),
            np.float64(Teff),
            np.int32(k_switch),
            kappa_gpu,
            sigma_gpu,
            dBdT_lam_gpu,
            J_lam_gpu,
            K_lam_gpu,
            H_surf_lam_gpu,
            w_sub_gpu,
            q_norm_g,
            np.float64(SIGMA_SB),
            B_arg,
            dln_arg,
            np.int32(has_dln),
            np.int32(1 if plane_parallel else 0),
            jac_gpu,
        ),
    )
    return cp.asnumpy(jac_gpu)
