"""Binned (multi-group) LTE opacities for the 3D radiation hydrodynamics, built from SPHERA's opacities.

Method (opacity binning; Nordlund 1982, Ludwig 1992, Voegler et al. 2004, Collet et al. 2011):

1. A SPHERA 1D model of the same star (``sphera.solve_model_atmosphere``) is the reference atmosphere.
2. At every opacity-sampling wavelength (SPHERA grid, R = 20000; continuum + Kurucz atomic lines + ExoMol
   molecules) the monochromatic optical depth tau_lambda is integrated through the reference model; the wavelength
   is assigned to the bin whose range contains x_lambda = log10 tau_Ross at tau_lambda = 1 (its formation depth).
3. For each bin b and each (T, P_gas) of a table grid:
     kappa_P,b = sum_{lambda in b} w B_lambda kappa_abs,lambda / sum w B_lambda      (Planck mean, absorption)
     kappa_R,b = sum_{lambda in b} w dB/dT / sum w dB/dT / chi_lambda                 (Rosseland mean, abs + scat)
     kappa_b   = W kappa_P,b + (1 - W) kappa_R,b,   W = exp(-2 tau_b,ref(P_gas))
   where tau_b,ref(P) is the bin's Rosseland optical depth in the reference model at that pressure.
   Scattering is excluded from the source function and from the optically thin (Planck) part (Collet et al. 2011).
4. The bin source function is the integrated Planck function S_b(T) = B_b(T) = sum_{lambda in b} w B_lambda(T).

Opacities are mass opacities [cm^2/g]; B_b is in erg/s/cm^2/sr (sum_b B_b = sigma T^4 / pi over the grid).
"""

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class BinnedOpacity:
    lT: np.ndarray              # log10 T grid (uniform) for kappa
    lP: np.ndarray              # log10 P_gas grid (uniform) for kappa
    ln_kappa: np.ndarray        # (n_bin, n_T, n_P) ln(kappa_b) [cm^2/g]
    lT_B: np.ndarray            # log10 T grid (uniform) for B_b
    ln_B: np.ndarray            # (n_bin, n_TB) ln(B_b) [erg/s/cm^2/sr]
    bin_edges: List[float]      # log10 tau_Ross edges between bins (descending)
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_bin(self) -> int:
        return int(self.ln_kappa.shape[0])

    def to_device(self, xp: Any) -> "BinnedOpacity":
        return BinnedOpacity(self.lT, self.lP, xp.asarray(self.ln_kappa), self.lT_B, xp.asarray(self.ln_B),
                             list(self.bin_edges), dict(self.info))

    def kappa(self, xp: Any, T: Any, P: Any):
        """(n_bin, *T.shape) mass opacities [cm^2/g]: bilinear in (log T, log P) on ln kappa, clamped at the edges."""
        from .gpu_ops import is_cupy, kappa_lookup

        if is_cupy(xp):
            return kappa_lookup(self, T, P)
        from . import cpu_numba
        if cpu_numba.available() and np.size(T) >= cpu_numba.MIN_CELLS:
            return cpu_numba.kappa_lookup(self, T, P)        # multi-core
        x = xp.clip((xp.log10(T) - self.lT[0]) / (self.lT[1] - self.lT[0]), 0.0, len(self.lT) - 1.000001)
        y = xp.clip((xp.log10(xp.maximum(P, 1.0e-30)) - self.lP[0]) / (self.lP[1] - self.lP[0]), 0.0, len(self.lP) - 1.000001)
        i = x.astype(xp.int32)
        j = y.astype(xp.int32)
        fx = x - i
        fy = y - j
        t = self.ln_kappa
        ln_k = ((1.0 - fx) * ((1.0 - fy) * t[:, i, j] + fy * t[:, i, j + 1])
                + fx * ((1.0 - fy) * t[:, i + 1, j] + fy * t[:, i + 1, j + 1]))
        return xp.exp(ln_k)

    def planck(self, xp: Any, T: Any):
        """(n_bin, *T.shape) bin-integrated Planck functions B_b(T) [erg/s/cm^2/sr]."""
        from .gpu_ops import is_cupy, planck_lookup

        if is_cupy(xp):
            return planck_lookup(self, T)
        from . import cpu_numba
        if cpu_numba.available() and np.size(T) >= cpu_numba.MIN_CELLS:
            return cpu_numba.planck_lookup(self, T)          # multi-core
        x = xp.clip((xp.log10(T) - self.lT_B[0]) / (self.lT_B[1] - self.lT_B[0]), 0.0, len(self.lT_B) - 1.000001)
        i = x.astype(xp.int32)
        f = x - i
        return xp.exp((1.0 - f) * self.ln_B[:, i] + f * self.ln_B[:, i + 1])

    def dBdT(self, xp: Any, T: Any, B: Any):
        """dB_b/dT of the table's interpolant (ln B linear in log T) at T, given B = planck(T): B d ln B / dT, the
        slope of the interval of T (at and beyond the table ends that of the end interval). A forward difference
        B(1.001 T) - B(T) was 0 at and beyond the hot end of the table, which switched the implicit radiative
        relaxation off for exactly the overheated cells (until 2026-12-21)."""
        dl = float(self.lT_B[1] - self.lT_B[0])
        x = xp.clip((xp.log10(T) - float(self.lT_B[0])) / dl, 0.0, len(self.lT_B) - 1.000001)
        i = x.astype(xp.int32)
        return B * (self.ln_B[:, i + 1] - self.ln_B[:, i]) / (dl * math.log(10.0) * T)

    def save(self, path: str) -> None:
        tmp = path + ".tmp.npz"
        np.savez(tmp, lT=self.lT, lP=self.lP, ln_kappa=self.ln_kappa, lT_B=self.lT_B, ln_B=self.ln_B,
                 bin_edges=np.asarray(self.bin_edges), info=np.array(json.dumps(self.info)))
        os.replace(tmp, path)

    @staticmethod
    def load(path: str) -> "BinnedOpacity":
        with np.load(path) as z:
            return BinnedOpacity(z["lT"], z["lP"], z["ln_kappa"], z["lT_B"], z["ln_B"],
                                 [float(v) for v in z["bin_edges"]], json.loads(str(z["info"])))


@dataclass
class ReferenceModel:
    """The SPHERA 1D reference atmosphere (used for binning and for the 3D starting model)."""
    z: np.ndarray           # height above tau_Ross = 1 [cm] (r - R1)
    T: np.ndarray
    P_gas: np.ndarray
    rho: np.ndarray
    log_tau_ross: np.ndarray
    R1: float               # radius at tau_Ross = 1 [cm]
    teff: float
    logg: float
    mass_msun: float
    chi_ross_top: float = float("nan")   # Rosseland mass opacity at the top layer [cm^2/g] (for the binning)
    # further 1D profiles for the end-of-run comparison plot (compare1d.py); None in caches written before they
    # were saved (the plot then derives them: chi_Ross from dtau/dz, RHOX by integration, P_rad / g_rad grey)
    chi_ross: Optional[np.ndarray] = None
    rhox: Optional[np.ndarray] = None
    P_rad: Optional[np.ndarray] = None
    g_rad: Optional[np.ndarray] = None
    plane_parallel: Optional[bool] = None

    _EXTRA = ("chi_ross", "rhox", "P_rad", "g_rad")

    def save(self, path: str) -> None:
        extra = {k: np.asarray(getattr(self, k)) for k in self._EXTRA if getattr(self, k) is not None}
        if self.plane_parallel is not None:
            extra["plane_parallel"] = bool(self.plane_parallel)
        np.savez(path, z=self.z, T=self.T, P_gas=self.P_gas, rho=self.rho, log_tau_ross=self.log_tau_ross,
                 R1=self.R1, teff=self.teff, logg=self.logg, mass_msun=self.mass_msun, chi_ross_top=self.chi_ross_top,
                 **extra)

    @staticmethod
    def load(path: str) -> "ReferenceModel":
        with np.load(path) as z:
            extra = {k: np.asarray(z[k]) for k in ReferenceModel._EXTRA if k in z.files}
            if "plane_parallel" in z.files:
                extra["plane_parallel"] = bool(z["plane_parallel"])
            return ReferenceModel(z["z"], z["T"], z["P_gas"], z["rho"], z["log_tau_ross"], float(z["R1"]),
                                  float(z["teff"]), float(z["logg"]), float(z["mass_msun"]),
                                  float(z["chi_ross_top"]) if "chi_ross_top" in z.files else float("nan"), **extra)


PLANCK_LOGT_DEFAULT = (3.0, 5.3)


C2_NM_K = 1.4387769e7          # second radiation constant hc/k [nm K]


def _planck_fraction_above(x):
    """Fraction of sigma T^4 / pi in the Planck function at x = hc / (lambda k T) > x (lambda shorter):
    (15 / pi^4) sum_n e^{-n x} (x^3/n + 3 x^2/n^2 + 6 x/n^3 + 6/n^4) for x >= 1, 1 - the Rayleigh-Jeans side below
    (the 200-term series converges slowly at small x, i.e. high T: x < 0.05 above ~3 MK at 91 nm)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    for n in range(1, 200):
        out += np.exp(-n * x) * (x ** 3 / n + 3 * x ** 2 / n ** 2 + 6 * x / n ** 3 + 6.0 / n ** 4)
    return np.where(x < 1.0, 1.0 - _planck_fraction_below(np.minimum(x, 1.0)), (15.0 / np.pi ** 4) * out)


def _planck_fraction_below(x):
    """Fraction of sigma T^4 / pi at x' < x (lambda longer), Rayleigh-Jeans side, x < ~1 (series of
    int_0^x t^3 / (e^t - 1) dt, to x^9)."""
    x = np.asarray(x, dtype=np.float64)
    return (15.0 / np.pi ** 4) * (x ** 3 / 3.0 - x ** 4 / 8.0 + x ** 5 / 60.0 - x ** 7 / 5040.0 + x ** 9 / 272160.0)


def add_planck_tails(opa, wl_min_nm: float, wl_max_nm: float, share_short=None, share_long=None) -> None:
    """Add the Planck function outside the sampled wavelengths [wl_min, wl_max] to the bins (in place), so that
    sum_b B_b = sigma T^4 / pi: below wl_min (missing 5% of B at 21 kK, 21% at 30 kK, 57% at 50 kK for 91 nm) to the
    bins of the shortest sampled wavelengths, above wl_max to those of the longest, in the proportions share_short /
    share_long (default: the bins' shares of B at the highest / lowest tabulated T, where the shortest / longest
    sampled wavelengths dominate)."""
    if opa.info.get("planck_tails"):
        return
    B = np.exp(np.asarray(opa.ln_B, dtype=np.float64))
    T = 10.0 ** np.asarray(opa.lT_B, dtype=np.float64)
    if share_short is None:
        share_short = B[:, -1] / B[:, -1].sum()
    if share_long is None:
        share_long = B[:, 0] / B[:, 0].sum()
    Btot = 5.670374419e-5 * T ** 4 / np.pi
    add = (np.asarray(share_short)[:, None] * (Btot * _planck_fraction_above(C2_NM_K / (wl_min_nm * T)))[None]
           + np.asarray(share_long)[:, None] * (Btot * _planck_fraction_below(C2_NM_K / (wl_max_nm * T)))[None])
    opa.ln_B = np.log(np.maximum(B + add, 1e-300))
    opa.info["planck_tails"] = True


def _wl_min_nm(teff: float) -> float:
    return 91.0 if teff > 3500.0 else 130.0         # same wavelength grid convention as the 1D runner


def _cache_key(cfg, opacity_logT=None, opacity_logP=None, planck_logT=PLANCK_LOGT_DEFAULT) -> str:
    """Key of the binned opacity table (the default ranges give the same key as before the ranges became
    automatic, so existing caches stay valid)."""
    from sphera.version import PHYSICS_VERSION

    lT = cfg.opacity_logT if opacity_logT is None else tuple(opacity_logT)
    lP = cfg.opacity_logP if opacity_logP is None else tuple(opacity_logP)
    items = (cfg.teff, cfg.logg, cfg.m_h, cfg.alpha_m, cfg.c_m, cfg.o_m, cfg.vmicro, cfg.mass_msun,
             tuple(cfg.molecules), cfg.resolving_power, tuple(cfg.bin_edges), cfg.c12_c13, cfg.o16_o18,
             lT, lP, "binned_v1", PHYSICS_VERSION)
    items = items + _alpha_item(cfg)
    if tuple(planck_logT) != PLANCK_LOGT_DEFAULT:
        items = items + (tuple(planck_logT),)
    if getattr(cfg, "solar_abundances", "gas07") != "gas07":   # default GAS07: same key as before the option
        items = items + (cfg.solar_abundances,)
    return hashlib.sha1(repr(items).encode()).hexdigest()[:16]


def _alpha_item(cfg) -> tuple:
    """Cache-key part of the 1D model's mixing length (none for 1.5, the former fixed value: those caches stay)."""
    a = getattr(cfg, "alpha_mlt", 1.5)
    if isinstance(a, str):
        return ("alpha_mlt", a.strip().lower())
    return () if float(a) == 1.5 else ("alpha_mlt", float(a))


def _ref_key(cfg) -> str:
    """Key of the 1D reference model (stellar parameters only)."""
    from sphera.version import PHYSICS_VERSION

    items = (cfg.teff, cfg.logg, cfg.m_h, cfg.alpha_m, cfg.c_m, cfg.o_m, cfg.vmicro, cfg.mass_msun,
             tuple(cfg.molecules), cfg.resolving_power, cfg.c12_c13, cfg.o16_o18, "reference_v1",
             PHYSICS_VERSION) + _alpha_item(cfg)
    if getattr(cfg, "solar_abundances", "gas07") != "gas07":   # default GAS07: same key as before the option
        items = items + (cfg.solar_abundances,)
    src = repr(items)
    return hashlib.sha1(src.encode()).hexdigest()[:16]


def _spectrum(cfg, abund, eos, on_gpu: bool) -> dict:
    """Wavelength grid, atomic line table and molecular tables (shared by the 1D model and the binning)."""
    from sphera.atomic_opacity import AtomicOpacityTable, ensure_gfall_file, load_gfall_lines
    from sphera.exomol_opacity import load_molecular_opacities
    from sphera.radiative_transfer import build_wavelength_grid

    wl_min = _wl_min_nm(cfg.teff)
    wl, _ = build_wavelength_grid(wl_min_nm=wl_min, wl_max_nm=50000.0, resolving_power=cfg.resolving_power)
    gfall_path = os.path.join(cfg.work_dir, "gfall08oct17.dat")
    ensure_gfall_file(gfall_path)
    atomic = AtomicOpacityTable.build(load_gfall_lines(gfall_path), wl, eos, abund, vmicro_kms=cfg.vmicro)
    on_table = None
    if on_gpu:
        from sphera.gpu_kernels import stage_molecular_table_on_gpu
        on_table = lambda _n, t: stage_molecular_table_on_gpu(t)
    mols = load_molecular_opacities(list(cfg.molecules), cfg.work_dir, wl, vmicro_kms=cfg.vmicro,
                                    c12_c13=abund.c12_c13, o16_o18=abund.o16_o18, ti_isotopes=abund.ti_isotopes,
                                    on_table=on_table)
    return {"wl": wl, "atomic": atomic, "mols": mols}


def _solve_reference(cfg, abund, spec: dict, on_gpu: bool):
    from sphera.solver import solve_model_atmosphere

    print("[3D-OPA] Computing the SPHERA 1D reference model ...")
    model = solve_model_atmosphere(cfg.teff, cfg.logg, abund, cfg.vmicro, list(cfg.molecules), spec["wl"],
                                   spec["atomic"], spec["mols"], mass_msun=cfg.mass_msun, use_gpu=on_gpu,
                                   alpha_mlt=getattr(cfg, "alpha_mlt", 1.5))
    ref = ReferenceModel(np.asarray(model.r) - model.R1, np.asarray(model.T), np.asarray(model.P_gas),
                         np.asarray(model.rho), np.asarray(model.log_tau_ross), float(model.R1),
                         cfg.teff, cfg.logg, cfg.mass_msun, float(model.chi_ross[0]),
                         chi_ross=np.asarray(model.chi_ross), rhox=np.asarray(model.rhox),
                         P_rad=np.asarray(model.P_rad), g_rad=np.asarray(model.g_rad),
                         plane_parallel=bool(getattr(model, "plane_parallel", False)))
    return ref, list(model.eos_states)


def build_reference_model(cfg, abund, eos, on_gpu: bool, cache_dir: str):
    """Return ``(ReferenceModel, spectrum or None, EOS states or None)``: the SPHERA 1D model for cfg's star,
    loaded from ``cache_dir`` or computed (then the spectrum set-up and EOS states are returned for reuse)."""
    path = os.path.join(cache_dir, f"reference_1d_{_ref_key(cfg)}.npz")
    legacy = os.path.join(cache_dir, f"reference_1d_{_cache_key(cfg)}.npz")   # saved with the opacity table
    for pth in (path, legacy):
        if os.path.exists(pth):
            return ReferenceModel.load(pth), None, None
    spec = _spectrum(cfg, abund, eos, on_gpu)
    ref, states = _solve_reference(cfg, abund, spec, on_gpu)
    os.makedirs(cache_dir, exist_ok=True)
    ref.save(path)
    return ref, spec, states


def build_binned_opacities(cfg, abund, eos, xp, on_gpu: bool, cache_dir: str, ref=None, spec=None, states=None,
                           opacity_logT=None, opacity_logP=None, planck_logT=PLANCK_LOGT_DEFAULT):
    """Return ``(BinnedOpacity, ReferenceModel)``, built from SPHERA's opacities or loaded from ``cache_dir``.

    ``opacity_logT`` / ``opacity_logP`` / ``planck_logT``: table ranges (default: cfg's / 3.0-5.3); ``ref``,
    ``spec``, ``states``: the 1D model and its set-up from build_reference_model (computed here if not given)."""
    if ref is None:
        ref, spec, states = build_reference_model(cfg, abund, eos, on_gpu, cache_dir)
    lT_rng = tuple(cfg.opacity_logT if opacity_logT is None else opacity_logT)
    lP_rng = tuple(cfg.opacity_logP if opacity_logP is None else opacity_logP)
    key = _cache_key(cfg, lT_rng, lP_rng, planck_logT)
    opa_path = os.path.join(cache_dir, f"opacity_bins_{key}.npz")
    if os.path.exists(opa_path):
        opa = BinnedOpacity.load(opa_path)
        if not opa.info.get("planck_tails"):         # table from before the tails were added: add them once
            add_planck_tails(opa, _wl_min_nm(cfg.teff), 50000.0)
            opa.save(opa_path)
        return opa, ref

    from sphera.radiative_transfer import compute_trapezoidal_weights_cm, planck_lambda_and_dBdT
    from sphera.solver import OpacityEngine

    t0 = time.time()
    if spec is None:
        spec = _spectrum(cfg, abund, eos, on_gpu)
    if not np.isfinite(ref.chi_ross_top):             # older cached reference model: recompute it once
        ref, states = _solve_reference(cfg, abund, spec, on_gpu)
        ref.save(os.path.join(cache_dir, f"reference_1d_{_ref_key(cfg)}.npz"))
    if states is None:
        states = eos.solve_batch(np.asarray(ref.T), np.asarray(ref.P_gas), with_thermo=True, raise_on_fail=False)
    wl, atomic, mols = spec["wl"], spec["atomic"], spec["mols"]

    if on_gpu:
        from sphera.gpu_kernels import GPUOpacityEngine
        engine = GPUOpacityEngine(wl, eos, atomic, mols)
    else:
        engine = OpacityEngine(wl, eos, atomic, mols)

    def opacity(T_arr, P_arr, sts):
        """(kappa_abs, sigma) per volume [cm^-1] on the full grid, as host arrays."""
        if on_gpu:
            k, s = engine.all_layers_gpu(T_arr, P_arr, sts, stride=1)
            return xp.asnumpy(k), xp.asnumpy(s)
        return engine.all_layers(T_arr, P_arr, sts, stride=1)

    w = compute_trapezoidal_weights_cm(wl)

    # ---- 1) formation depth of every wavelength in the reference model -> bin index
    kap_ref, sig_ref = opacity(ref.T, ref.P_gas, list(states))
    chi_ref = kap_ref + sig_ref                                     # (Nd, Nlam) [cm^-1]
    chi_R_top = float(ref.chi_ross_top) * float(ref.rho[0])          # Rosseland extinction at the top [cm^-1]
    tau_top = 10.0 ** float(ref.log_tau_ross[0])
    tau_lam = np.empty_like(chi_ref)
    tau_lam[0] = tau_top * chi_ref[0] / chi_R_top
    dr = -np.diff(np.asarray(ref.z) + float(ref.R1))
    tau_lam[1:] = tau_lam[0] + np.cumsum(0.5 * (chi_ref[1:] + chi_ref[:-1]) * dr[:, None], axis=0)
    ltr = ref.log_tau_ross
    reach = tau_lam >= 1.0
    k1 = np.argmax(reach, axis=0)
    never = ~reach.any(axis=0)
    at_top = reach[0]
    k1c = np.clip(k1, 1, len(ltr) - 1)
    lt0 = np.log10(np.maximum(tau_lam[k1c - 1, np.arange(len(wl))], 1e-300))
    lt1 = np.log10(np.maximum(tau_lam[k1c, np.arange(len(wl))], 1e-300))
    f = np.clip((0.0 - lt0) / np.maximum(lt1 - lt0, 1e-12), 0.0, 1.0)
    x_lam = ltr[k1c - 1] + f * (ltr[k1c] - ltr[k1c - 1])
    x_lam[at_top] = ltr[0]
    x_lam[never] = ltr[-1]
    edges = list(cfg.bin_edges)                                     # descending, e.g. [0.0, -1.5, -3.0]
    bin_idx = np.zeros(len(wl), dtype=np.int64)
    for e in edges:
        bin_idx += (x_lam < e).astype(np.int64)
    n_bin = len(edges) + 1
    counts = np.bincount(bin_idx, minlength=n_bin)
    if np.any(counts == 0):
        raise ValueError(f"empty opacity bin(s): wavelength counts per bin {counts.tolist()}; adjust bin_edges")
    onehot = np.zeros((len(wl), n_bin))
    onehot[np.arange(len(wl)), bin_idx] = 1.0

    def bin_means(kap, sig, T_arr):
        B, dB = planck_lambda_and_dBdT(wl, np.asarray(T_arr, dtype=np.float64))
        num_P = (w * B * kap) @ onehot
        den_P = (w * B) @ onehot
        num_R = (w * dB) @ onehot
        den_R = (w * dB / np.maximum(kap + sig, 1e-300)) @ onehot
        return num_P / np.maximum(den_P, 1e-300), num_R / np.maximum(den_R, 1e-300)  # per volume

    # ---- 2) each bin's Rosseland optical depth in the reference model, tau_b,ref(P)
    _, kR_ref = bin_means(kap_ref, sig_ref, ref.T)                  # (Nd, n_bin) per volume
    tau_b = np.empty_like(kR_ref)
    tau_b[0] = tau_top * kR_ref[0] / chi_R_top
    tau_b[1:] = tau_b[0] + np.cumsum(0.5 * (kR_ref[1:] + kR_ref[:-1]) * dr[:, None], axis=0)
    # the gas pressure's monotonic envelope (np.interp needs increasing abscissae; P_gas of an extended giant can
    # dip where radiation pressure takes over - before 2026-12-21 that broke the P -> tau_b mapping)
    lPref = np.maximum.accumulate(np.log10(ref.P_gas)) + 1e-12 * np.arange(len(ref.P_gas))

    # end slopes of the extrapolation over the first / last 1e-3 dex of the envelope: where an inversion reaches an
    # end, its last two values differ by only the 1e-12 tie-breaker, and their slope (~1e11) sent tau_b to 0 or
    # overflowed 10^log tau_b (until 2026-12-21)
    j_lo = int(np.argmax(lPref - lPref[0] >= 1e-3)) if lPref[-1] - lPref[0] >= 1e-3 else len(lPref) - 1
    j_hi = (int(np.nonzero(lPref[-1] - lPref >= 1e-3)[0][-1]) if lPref[-1] - lPref[0] >= 1e-3 else 0)

    def log_tau_b_at(lP_q, b):
        lt = np.log10(np.maximum(tau_b[:, b], 1e-300))
        out = np.interp(lP_q, lPref, lt)
        lo = lP_q < lPref[0]
        hi = lP_q > lPref[-1]
        s_lo = (lt[j_lo] - lt[0]) / max(lPref[j_lo] - lPref[0], 1e-3)
        s_hi = (lt[-1] - lt[j_hi]) / max(lPref[-1] - lPref[j_hi], 1e-3)
        out[lo] = lt[0] + s_lo * (lP_q[lo] - lPref[0])
        out[hi] = lt[-1] + s_hi * (lP_q[hi] - lPref[-1])
        return np.clip(out, -99.0, 99.0)

    # ---- 3) binned opacity table on (log T, log P)
    lT = np.arange(lT_rng[0], lT_rng[1] + 1e-9, lT_rng[2])
    lP = np.arange(lP_rng[0], lP_rng[1] + 1e-9, lP_rng[2])
    TT, PP = np.meshgrid(10.0 ** lT, 10.0 ** lP, indexing="ij")
    Tf, Pf = TT.ravel(), PP.ravel()
    sts_all = eos.solve_batch(Tf, Pf, with_thermo=False, raise_on_fail=False)
    okf = np.array([s.converged for s in sts_all])
    kP = np.full((len(Tf), n_bin), np.nan)
    kR = np.full((len(Tf), n_bin), np.nan)
    idx_ok = np.where(okf)[0]
    chunk = 96
    print(f"[3D-OPA] Binning SPHERA opacities into {n_bin} bins on a {len(lT)}x{len(lP)} (T, P) grid ...")
    for c0 in range(0, len(idx_ok), chunk):
        ii = idx_ok[c0:c0 + chunk]
        sts = [sts_all[i] for i in ii]
        kap, sig = opacity(Tf[ii], Pf[ii], sts)
        rho = np.array([s.rho for s in sts])[:, None]
        p_mean, r_mean = bin_means(kap, sig, Tf[ii])
        kP[ii] = p_mean / rho
        kR[ii] = r_mean / rho
    W = np.stack([np.exp(-2.0 * 10.0 ** log_tau_b_at(np.log10(Pf), b)) for b in range(n_bin)], axis=1)
    kap_b = W * kP + (1.0 - W) * kR
    kap_b = kap_b.reshape(len(lT), len(lP), n_bin)
    for it in range(len(lT)):  # fill unconverged EOS points from the nearest converged pressure in the same T row
        row = kap_b[it]
        good = np.where(np.all(np.isfinite(row) & (row > 0), axis=1))[0]
        if len(good) == 0:
            continue
        for ip in np.where(~np.all(np.isfinite(row) & (row > 0), axis=1))[0]:
            row[ip] = row[good[np.argmin(np.abs(good - ip))]]
    # temperature rows with no converged point at all: the nearest good row (until 2026-12-21 they kept NaN)
    row_ok = np.array([np.all(np.isfinite(kap_b[it]) & (kap_b[it] > 0)) for it in range(len(lT))])
    if not row_ok.any():
        raise ValueError("binned opacity table: no temperature row has a converged EOS point")
    good_rows = np.where(row_ok)[0]
    for it in np.where(~row_ok)[0]:
        kap_b[it] = kap_b[good_rows[np.argmin(np.abs(good_rows - it))]]
    ln_kappa = np.log(np.maximum(np.moveaxis(kap_b, 2, 0), 1e-30))

    # ---- 4) bin-integrated Planck functions
    lT_B = np.arange(planck_logT[0], planck_logT[1] + 1e-9, 0.005)
    ln_B = np.empty((n_bin, len(lT_B)))
    for c0 in range(0, len(lT_B), 32):
        B, _ = planck_lambda_and_dBdT(wl, 10.0 ** lT_B[c0:c0 + 32])
        ln_B[:, c0:c0 + 32] = np.log(np.maximum((w * B) @ onehot, 1e-300)).T

    info = {
        "teff": cfg.teff, "logg": cfg.logg, "n_lambda": int(len(wl)), "resolving_power": cfg.resolving_power,
        "wavelengths_per_bin": counts.tolist(),
        "reference_flux_fraction_per_bin": (((w * planck_lambda_and_dBdT(wl, np.array([cfg.teff]))[0][0]) @ onehot)
                                            / np.sum(w * planck_lambda_and_dBdT(wl, np.array([cfg.teff]))[0][0])).tolist(),
        "built_s": round(time.time() - t0, 1),
    }
    opa = BinnedOpacity(lT, lP, ln_kappa, lT_B, ln_B, edges, info)
    # Planck function beyond the sampled wavelengths, to the bins of the shortest / longest 2% (in log lambda)
    lw = np.log(wl)
    end_s = lw <= lw[0] + 0.02 * (lw[-1] - lw[0])
    end_l = lw >= lw[-1] - 0.02 * (lw[-1] - lw[0])
    sh_s = np.bincount(bin_idx[end_s], weights=w[end_s], minlength=n_bin)
    sh_l = np.bincount(bin_idx[end_l], weights=w[end_l], minlength=n_bin)
    add_planck_tails(opa, float(wl[0]), float(wl[-1]), sh_s / sh_s.sum(), sh_l / sh_l.sum())
    os.makedirs(cache_dir, exist_ok=True)
    opa.save(opa_path)
    print(f"[3D-OPA] Binned opacities built in {time.time() - t0:.0f}s; wavelengths per bin {counts.tolist()}")
    return opa, ref
