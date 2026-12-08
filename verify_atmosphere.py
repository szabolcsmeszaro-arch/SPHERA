"""Comprehensive verification suite for SPHERA (1D spherical OS stellar atmosphere code)."""

import math
import os
import numpy as np

from sphera import calculate_model_atmosphere
from sphera.abundances import build_abundances
from sphera.atomic_opacity import AtomicOpacityTable, load_gfall_lines
from sphera.atlas9_io import parse_and_validate_atlas9
from sphera.constants import SIGMA_SB
from sphera.eos_chemistry import EOSSolver
from sphera.exomol_opacity import load_molecular_opacities
from sphera.gpu_kernels import (
    GPUOpacityEngine,
    build_vef_jacobian_gpu,
    get_gpu_info,
    gpu_available,
    planck_lambda_and_dBdT_gpu,
    solve_spherical_rt_gpu,
)
from sphera.marcs_io import parse_and_validate_marcs
from sphera.radiative_transfer import (
    _build_vef_jacobian_numba,
    build_wavelength_grid,
    planck_lambda_and_dBdT,
    solve_spherical_rt,
)
from sphera.solver import OpacityEngine


def test_wavelength_planck_quadrature():
    wl_nm, w_cm = build_wavelength_grid(130.0, 50000.0, 10000.0)
    T_arr = np.array([1500.0, 2800.0, 5000.0, 8000.0], dtype=np.float64)
    B, _ = planck_lambda_and_dBdT(wl_nm, T_arr)
    bol = np.pi * (B @ w_cm)
    exact = SIGMA_SB * (T_arr ** 4)
    rel_err = np.abs(bol - exact) / exact
    print(f"[Test 1] Planck integral rel_err: {[f'{e:.2e}' for e in rel_err]}")
    assert np.all(rel_err < 2.0e-3), f"Planck quadrature error too high: {rel_err}"


def test_spherical_rt_limits():
    wl_nm = np.array([500.0, 1000.0, 2000.0], dtype=np.float64)
    w_cm = np.array([1e-5, 1e-5, 1e-5], dtype=np.float64)
    Nd = 40
    R_core = 1.0e12
    r = np.linspace(1.5 * R_core, R_core, Nd)
    T = np.full(Nd, 3000.0)
    rho = np.full(Nd, 1.0e-8)

    # 1) Optically thick isothermal test: J == B everywhere inside core/thick slab
    kappa = np.full((Nd, 3), 1.0e-8)  # tau_rad ~ 5e11 * 1e-8 = 5000 >> 1
    sigma = np.zeros((Nd, 3))
    rt = solve_spherical_rt(r, T, rho, wl_nm, w_cm, kappa, sigma)
    B, _ = planck_lambda_and_dBdT(wl_nm, T)
    rel_deep = np.max(np.abs(rt.J_lam[10:] - B[10:]) / B[10:])
    print(f"[Test 2a] Isothermal optically thick max |J-B|/B (k>=10): {rel_deep:.3e}")
    assert rel_deep < 1.0e-6

    # 2) Pure absorption in optically thin spherical shell outside resolved photosphere:
    # Check both geometric dilution W and spherical flux conservation r^2 * F_rad = const
    Nd2 = 60
    r2 = np.linspace(1.6 * R_core, R_core, Nd2)
    T2 = np.full(Nd2, 3000.0)
    rho2 = np.full(Nd2, 1.0e-8)
    R_phot = 1.15 * R_core
    H_sc = 0.004 * R_core
    kappa_shell = 1.0e-10 * np.exp(np.clip((R_phot - r2) / H_sc, -45.0, 30.0))[:, None] * np.ones((1, 3))
    sigma2 = np.zeros((Nd2, 3))
    rt_dil = solve_spherical_rt(r2, T2, rho2, wl_nm, w_cm, kappa_shell, sigma2)
    tau_rad = np.zeros(Nd2)
    for k in range(1, Nd2):
        tau_rad[k] = tau_rad[k - 1] + 0.5 * (kappa_shell[k - 1, 1] + kappa_shell[k, 1]) * (r2[k - 1] - r2[k])
    R_c = float(np.interp(1.0, tau_rad, r2))
    W_exact = 0.5 * (1.0 - math.sqrt(1.0 - (R_c / r2[0]) ** 2))
    B2, _ = planck_lambda_and_dBdT(wl_nm, T2)
    W_num = rt_dil.J_lam[0, 1] / B2[0, 1]
    # Check r^2 * F_rad conservation across transparent outer envelope (tau < 1e-4)
    r_mid2 = 0.5 * (r2[:-1] + r2[1:])
    lum_env = (r_mid2[:15] ** 2) * rt_dil.F_rad_mid[:15]
    lum_spread = float(np.max(lum_env) - np.min(lum_env)) / float(np.mean(lum_env))
    print(f"[Test 2b] Spherical dilution: W_num={W_num:.4f}, W_exact={W_exact:.4f}, env r^2*F spread={lum_spread:.3e}")
    assert abs(W_num - W_exact) < 0.035
    assert lum_spread < 1.0e-3


def test_eos_and_offline_exomol():
    ab = build_abundances(-0.5, 0.4, -0.2)
    eos = EOSSolver(ab)
    st = eos.solve(2200.0, 100.0)
    assert st.nabla_ad < 0.15 and st.Q_thermo > 1.3, "H2 dissociation thermodynamics unexpected!"
    wl_nm, _ = build_wavelength_grid(130.0, 50000.0, 10000.0)
    # Must load purely from local cache (no network in sandbox!)
    mols = [
        "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
        "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2",
    ]
    mtabs = load_molecular_opacities(mols, r"c:\work\model_atmospheres", wl_nm, vmicro_kms=2.0)
    assert len(mtabs) == len(mols)
    print(f"[Test 3] Offline ExoMol cache loaded all {len(mtabs)} molecules successfully.")
    ref_marcs = os.path.join(r"c:\work\model_atmospheres", "ms_t2800_g-0.5_m-0.50_a+0.00_c+0.00.mod")
    if os.path.exists(ref_marcs):
        parsed_ref = parse_and_validate_marcs(ref_marcs)
        assert parsed_ref["n_depths"] == 56
        print(f"[Test 3b] Validated official MARCS reference file ({parsed_ref['n_depths']} depths).")


def test_gpu_cpu_equivalence():
    if not gpu_available():
        print("[Test 3c] GPU not available; skipping GPU-vs-CPU equivalence test.")
        return

    print(f"[Test 3c] Testing GPU vs CPU numerical equivalence on {get_gpu_info()}...")
    work = r"c:\work\model_atmospheres"
    m_ref = parse_and_validate_marcs(os.path.join(work, "ms_t2800_g-0.5_m-0.50_a+0.00_c+0.00.mod"))
    ab = build_abundances(-0.5, 0.0, 0.0)
    eos = EOSSolver(ab)
    wl, w_full = build_wavelength_grid(130.0, 50000.0, 10000.0)
    atab = AtomicOpacityTable.build(load_gfall_lines(os.path.join(work, "gfall08oct17.dat")), wl, eos, ab, 2.0)
    mols = [
        "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
        "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2",
    ]
    mtabs = load_molecular_opacities(mols, work, wl, 2.0)
    eng_cpu = OpacityEngine(wl, eos, atab, mtabs)
    eng_gpu = GPUOpacityEngine(wl, eos, atab, mtabs)

    # Test across 12 representative layers spanning cool outer to hot inner photosphere
    idx_sub = np.linspace(0, 55, 12, dtype=int)
    T_t = m_ref["T"][idx_sub]
    P_t = m_ref["Pg"][idx_sub]
    r_t = 2.0540e13 - m_ref["Depth"][idx_sub]
    sts_t = [eos.solve(float(T_t[i]), float(P_t[i]), with_thermo=False) for i in range(len(idx_sub))]
    rho_t = np.array([s.rho for s in sts_t], dtype=np.float64)

    kap_c, sig_c = eng_cpu.all_layers(T_t, P_t, sts_t, stride=1)
    kap_g_dev, sig_g_dev = eng_gpu.all_layers_gpu(T_t, P_t, sts_t, stride=1)
    kap_g, sig_g = kap_g_dev.get(), sig_g_dev.get()

    rel_kap = float(np.max(np.abs(kap_g - kap_c) / np.maximum(kap_c, 1.0e-30)))
    rel_sig = float(np.max(np.abs(sig_g - sig_c) / np.maximum(sig_c, 1.0e-30)))

    # Rosseland single-layer test across 4 regimes
    rel_ross = 0.0
    for i_r in [0, 4, 8, 11]:
        _, rc = eng_cpu.rosseland_at_tp(float(T_t[i_r]), float(P_t[i_r]), stride=4, with_thermo=False)
        _, rg = eng_gpu.rosseland_at_tp(float(T_t[i_r]), float(P_t[i_r]), stride=4, with_thermo=False)
        rel_ross = max(rel_ross, abs(rg - rc) / max(rc, 1.0e-30))

    # RT equivalence on identical (kap_c, sig_c) moved to GPU
    import cupy as cp  # type: ignore
    wl_g, w_g = eng_gpu.get_subgrid_gpu(1)
    kap_c_dev = cp.asarray(np.ascontiguousarray(kap_c, dtype=np.float64))
    sig_c_dev = cp.asarray(np.ascontiguousarray(sig_c, dtype=np.float64))
    rt_c = solve_spherical_rt(r_t, T_t, rho_t, wl, w_full, kap_c, sig_c)
    rt_g = solve_spherical_rt_gpu(r_t, T_t, rho_t, wl_g, w_g, kap_c_dev, sig_c_dev)
    rel_rt_J = float(np.max(np.abs(rt_g.J_lam_gpu.get() - rt_c.J_lam) / np.maximum(rt_c.J_lam, 1.0e-30)))
    rel_rt_F = float(np.max(np.abs(rt_g.F_rad_mid - rt_c.F_rad_mid) / np.maximum(np.abs(rt_c.F_rad_mid), 1.0e-30)))
    rel_rt_q = float(np.max(np.abs(rt_g.q_rad - rt_c.q_rad) / np.maximum(np.abs(rt_c.q_rad), 1.0e-30)))

    # VEF Jacobian equivalence
    B_c, dB_c = planck_lambda_and_dBdT(wl, T_t)
    R1 = float(r_t[np.argmin(np.abs(m_ref["lgTauR"][idx_sub]))])
    k_sw = 6
    qn = np.maximum(rt_c.q_thermal, 1.0e-30)
    J_c = _build_vef_jacobian_numba(
        np.ascontiguousarray(r_t, dtype=np.float64), R1, 2800.0, k_sw,
        np.ascontiguousarray(kap_c, dtype=np.float64), np.ascontiguousarray(sig_c, dtype=np.float64),
        np.ascontiguousarray(B_c, dtype=np.float64), np.ascontiguousarray(dB_c, dtype=np.float64),
        np.zeros_like(kap_c), np.ascontiguousarray(rt_c.J_lam, dtype=np.float64),
        np.ascontiguousarray(rt_c.K_lam, dtype=np.float64), np.ascontiguousarray(rt_c.H_surf_lam, dtype=np.float64),
        w_full, qn, SIGMA_SB,
    )
    _, dB_g = planck_lambda_and_dBdT_gpu(wl_g, T_t)
    J_g = build_vef_jacobian_gpu(
        r_t, R1, 2800.0, k_sw, kap_c_dev, sig_c_dev, dB_g,
        rt_g.J_lam_gpu, rt_g.K_lam_gpu, rt_g.H_surf_lam_gpu, w_g, qn,
    )
    j_scale = float(np.max(np.abs(J_c)))
    rel_jac = float(np.max(np.abs(J_g - J_c))) / max(j_scale, 1.0e-30)

    print(
        f"[Test 3c] GPU vs CPU max rel errs: kap={rel_kap:.2e}, sig={rel_sig:.2e}, "
        f"ross={rel_ross:.2e}, RT_J={rel_rt_J:.2e}, RT_F={rel_rt_F:.2e}, RT_q={rel_rt_q:.2e}, VEF_J={rel_jac:.2e}"
    )
    assert rel_kap < 1.0e-5 and rel_sig < 1.0e-12
    assert rel_ross < 1.0e-5
    assert rel_rt_J < 1.0e-10 and rel_rt_F < 1.0e-10 and rel_rt_q < 1.0e-10
    assert rel_jac < 1.0e-9


def test_cool_rgb_and_marcs_comparison():
    work = r"c:\work\model_atmospheres"
    # 1) Cool low-gravity RGB star (Teff < 3000 K, logg < 0)
    m_rgb = calculate_model_atmosphere(
        Teff=2800.0,
        logg=-0.5,
        M_H=-0.5,
        alpha_M=0.4,
        C_M=-0.2,
        vmicro=2.0,
        molecules=["H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH", "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2"],
        output_path="model_rgb_t2800_gm05.atm",
        work_dir=work,
    )
    parsed = parse_and_validate_atlas9(os.path.join(work, "model_rgb_t2800_gm05.atm"))
    parsed_mod = parse_and_validate_marcs(os.path.join(work, "model_rgb_t2800_gm05.mod"))
    assert parsed_mod["n_depths"] == 56
    T_rgb_1 = float(np.interp(0.0, m_rgb.log_tau_ross, m_rgb.T))
    logPg_rgb_1 = float(np.interp(0.0, m_rgb.log_tau_ross, np.log10(np.maximum(m_rgb.P_gas, 1.0e-30))))
    print(
        f"[Test 4a] RGB 2800/-0.5: n_layers={parsed['n_layers']}, "
        f"T=[{m_rgb.T[0]:.1f}..{T_rgb_1:.1f}..{m_rgb.T[-1]:.1f}] K, "
        f"logPg(tau=1)={logPg_rgb_1:.3f}, "
        f"z0/R1={(m_rgb.r[0]-m_rgb.R1)/m_rgb.R1:.3f}, "
        f"flux_err={m_rgb.max_flux_err_pct:.2f}%"
    )
    assert m_rgb.max_flux_err_pct < 2.0, f"RGB flux error {m_rgb.max_flux_err_pct:.2f}% >= 2%"
    assert (m_rgb.r[0] - m_rgb.R1) / m_rgb.R1 > 0.05, "Expected significant spherical extension at logg=-0.5!"

    # 2) MARCS Fig. 8 / Fig. 19 reference benchmark: Teff=3000 K, logg=0.0, [M/H]=0.0, M=1 Msun
    m_marcs = calculate_model_atmosphere(
        Teff=3000.0,
        logg=0.0,
        M_H=0.0,
        alpha_M=0.0,
        C_M=0.0,
        vmicro=2.0,
        molecules=["H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH", "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2"],
        output_path="model_marcs_t3000_g00.atm",
        work_dir=work,
    )
    T_marcs_m5 = float(np.interp(-5.0, m_marcs.log_tau_ross, m_marcs.T))
    T_marcs_1 = float(np.interp(0.0, m_marcs.log_tau_ross, m_marcs.T))
    logPg_1 = float(np.interp(0.0, m_marcs.log_tau_ross, np.log10(np.maximum(m_marcs.P_gas, 1.0e-30))))
    parsed_marcs_mod = parse_and_validate_marcs(os.path.join(work, "model_marcs_t3000_g00.mod"))
    assert parsed_marcs_mod["n_depths"] == 56
    print(
        f"[Test 4b] MARCS 3000/0.0: T_surf={T_marcs_m5:.1f} K (logtau=-5), "
        f"T(tau=1)={T_marcs_1:.1f} K, T_bot={m_marcs.T[-1]:.1f} K, "
        f"logPg(tau=1)={logPg_1:.3f}, z0/R1={(m_marcs.r[0]-m_marcs.R1)/m_marcs.R1:.3f}, "
        f"flux_err={m_marcs.max_flux_err_pct:.2f}%"
    )
    assert m_marcs.max_flux_err_pct < 2.0
    assert 1.5 <= logPg_1 <= 3.1, f"logPg(tau=1)={logPg_1:.3f} outside expected M-giant range"


if __name__ == "__main__":
    test_wavelength_planck_quadrature()
    test_spherical_rt_limits()
    test_eos_and_offline_exomol()
    test_gpu_cpu_equivalence()
    test_cool_rgb_and_marcs_comparison()
    print("ALL VERIFICATION TESTS PASSED!")
