"""Main loop of the star-in-a-box (global) model; called by run.run_3d when the model type is 'star-in-box'.

The whole star sits at the centre of a cubic box of side 2 global_box_half_width R1 (hydro_global.py, rt_global.py,
initial_global.py). The core is kept on an adiabat; by default a slow controller shifts it after the start-up so
that the star radiates the luminosity L, with s_bottom it stays fixed (then L is a result too). By default the gas
gravitates (monopole self-gravity, plus a point mass for the unresolved core). The radius R* and
Teff = (L_out / (4 pi sigma R*^2))^(1/4) are results of the model:

* L_out: luminosity radiated by the gas (energy lost to radiation per step with the implicit update; equal to the
  ray-traced luminosity leaving the box whenever no gas cools within a single step);
* R*: radius where the spherically averaged temperature equals (L_out / (4 pi sigma r^2))^(1/4) (Freytag et al.
  2012), found outwards from the core.
"""

import json
import math
import os
import time
from dataclasses import asdict, replace
from typing import Any, Optional

import numpy as np

from .backend import sim_time_str, to_numpy, total_time_line
from .eos_table import build_eos_table
from .hydro_global import NGG, HydroGlobal
from .initial import adiabat_e_of_rho
from .initial_global import (build_global_profile, estimate_interior, mlt_envelope_for_mass, sample_on_grid,
                             velocity_seed_global)
from .opacity_bins import build_binned_opacities
from .restart import save_snapshot, snapshot_params
from .rt_global import GlobalRT
from .scaling import resolve_global, table_ranges
from .viz import (EXTRA_VIDEOS, GLOBAL_EXTRA_KEYS, FrameWriter, extra_video_dirs, finish_video, input_summary,
                  relax_video_dirs, render_frame_global, video_streams)

SIGMA_SB = 5.670374419e-5
L_SUN = 3.828e33
M_SUN_G = 1.989e33
YEAR = 3.15576e7


def run_global(cfg_user, ref, spec, ref_states, abund, eos_solver, xp: Any, on_gpu: bool, backend_desc: str,
               out: str, png_dir: str, snap_dir: str, restart_from: Optional[str], t_wall0: float,
               frame_index0: int, relax_dir: Optional[str] = None) -> dict:
    cfg, gi = resolve_global(cfg_user, ref)
    relax_dirs = relax_video_dirs(out, n_pages=2)
    extra_dirs = extra_video_dirs(out)
    if cfg.relax_frame_stride > 0:
        for p, rdir in relax_dirs.items():
            if cfg.plot_on(f"relax{p}"):
                os.makedirs(rdir, exist_ok=True)
    if cfg.extra_movies_stride > 0:
        for key in GLOBAL_EXTRA_KEYS:
            if cfg.plot_on(key):
                os.makedirs(extra_dirs[key], exist_ok=True)
    R1, GM, N, dx, half = gi["R1_cm"], gi["GM"], gi["N"], gi["dx_cm"], gi["half_cm"]
    t_dyn = gi["t_dyn_s"]
    r0 = float(cfg.core_radius) * R1
    # luminosity of the starting model (its MLT envelope); the model's own luminosity is a result
    L_in = (float(cfg.luminosity_lsun) * L_SUN if cfg.luminosity_lsun is not None
            else 4.0 * math.pi * R1 ** 2 * SIGMA_SB * cfg.teff ** 4)
    Hp = gi["Hp_cm"]
    print(f"[3D] Star-in-a-box (global) model: H_p = {Hp / R1:.3f} R1 at the surface (R1 = {R1 / 6.957e10:.4g} Rsun, "
          f"tau_Ross = 1 radius of the 1D model)")
    print(f"[3D] Box: {N}^3 cells, side {2 * half / R1:.3g} R1 = {2 * half / 6.957e10:.4g} Rsun, dx = {dx / R1:.4f} R1 "
          f"= {dx / Hp:.2f} H_p; core radius {r0 / R1:.3g} R1 ({r0 / dx:.1f} cells); starting-model luminosity "
          f"L_1D = {L_in / L_SUN:.5g} Lsun{' (set)' if cfg.luminosity_lsun is not None else ' (4 pi R1^2 sigma Teff^4)'}")
    if gi["auto"]:
        print(f"[3D] Automatic: {', '.join(gi['auto'])} (from the dynamical time t_dyn = sqrt(R1^3/GM) = "
              f"{t_dyn / 86400:.4g} d)")
    for w in gi["warnings"]:
        print("[3D] " + w)

    # ---- tables sized for the whole star. Opacities first (ranges from the 1D model and an adiabatic estimate of
    # the interior; T clamped above 10^5 K, where radiative diffusion is negligible), then the interior structure
    # (MLT envelope, which needs the opacities), then the EOS table covering it
    T_i, P_i, rho_i = estimate_interior(ref, eos_solver, GM, r0)
    k_top = int(np.argmax(ref.z))
    rho_floor = float(np.min(ref.rho)) * 1.0e-3
    P_floor = rho_floor * float(ref.P_gas[k_top] / ref.rho[k_top])
    r_opa = table_ranges(cfg, np.concatenate([ref.T, T_i]), np.concatenate([ref.P_gas, P_i, [P_floor]]),
                         np.concatenate([ref.rho, rho_i, [rho_floor]]))
    lo, hi, st = r_opa["opacity_logT"]
    # the Planck table reaches the central temperature + 0.6 dex: the EOS table built below, whose top sets T_ceil,
    # gets +0.3 dex on the MLT interior's hottest T plus table_ranges' +0.15 dex, and the MLT interior is not known
    # yet (this estimate is adiabatic): 0.15 dex to spare for it. If it is still exceeded, the opacities are
    # rebuilt below with a longer Planck table. (Before 2026-12-21 the Planck table ended below T_ceil, +0.35 dex,
    # and the Planck functions of the hottest cells were constant.)
    pl_lo, pl_hi = r_opa["planck_logT"]
    r_opa["planck_logT"] = (pl_lo, max(float(pl_hi), round(math.log10(float(np.max(T_i))) + 0.6, 3)))
    opa_T_cap = max(float(cfg.opacity_logT[1]), 5.0)
    if hi > opa_T_cap + 1e-9:
        r_opa["opacity_logT"] = (lo, round(lo + math.floor((opa_T_cap - lo) / st + 1e-9) * st, 10), st)
    opa, ref = build_binned_opacities(cfg, abund, eos_solver, xp, on_gpu, cfg.cache_dir, ref=ref, spec=spec,
                                      states=ref_states, opacity_logT=r_opa["opacity_logT"],
                                      opacity_logP=r_opa["opacity_logP"], planck_logT=r_opa["planck_logT"])
    alpha_env = None
    sg = bool(cfg.global_self_gravity)
    if cfg.s_bottom is None:
        kb = int(np.argmin(ref.z))
        o = np.argsort(ref.z)
        ra, rha = R1 + np.asarray(ref.z)[o], np.asarray(ref.rho)[o]
        m_atm = 4.0 * math.pi * float(np.sum(0.5 * (rha[1:] * ra[1:] ** 2 + rha[:-1] * ra[:-1] ** 2) * np.diff(ra)))
        m_target = float(cfg.envelope_mass_fraction) * cfg.mass_msun * M_SUN_G
        t_a = time.time()
        _, T_i, P_i, alpha_env, m_env, reached = mlt_envelope_for_mass(
            R1 + float(ref.z[kb]), float(ref.T[kb]), float(ref.P_gas[kb]), eos_solver, opa, GM, r0, L_in, r0,
            m_target, m_atm, self_gravity=sg)
        print(f"[3D] Envelope below the 1D model: mixing length alpha = {alpha_env:.3f} gives a gas mass of "
              f"{m_env / M_SUN_G:.4g} Msun (envelope_mass_fraction = {cfg.envelope_mass_fraction:g}; "
              f"{time.time() - t_a:.0f} s)" + ("" if reached else " - WARNING: target mass outside alpha = 0.5-20"))
        rho_i = np.array([s.rho for s in eos_solver.solve_batch(T_i, P_i, with_thermo=False, raise_on_fail=False)])
    # +0.3 dex on the central T (margin for the convective fluctuations of the core)
    ranges = table_ranges(cfg, np.concatenate([ref.T, T_i, [float(np.max(T_i)) * 10.0 ** 0.3]]),
                          np.concatenate([ref.P_gas, P_i, [P_floor]]), np.concatenate([ref.rho, rho_i, [rho_floor]]))
    eos_hi = float(ranges["eos"]["logT_range"][1])
    if eos_hi > float(r_opa["planck_logT"][1]) + 1e-9:          # the MLT interior is hotter than estimated
        r_opa["planck_logT"] = (r_opa["planck_logT"][0], round(eos_hi + 0.05, 3))
        print(f"[3D] The interior is hotter than the adiabatic estimate: the opacities are rebuilt with the Planck "
              f"table to log T = {r_opa['planck_logT'][1]:.2f} (the top of the EOS table)")
        opa, ref = build_binned_opacities(cfg, abund, eos_solver, xp, on_gpu, cfg.cache_dir, ref=ref, spec=spec,
                                          states=ref_states, opacity_logT=r_opa["opacity_logT"],
                                          opacity_logP=r_opa["opacity_logP"], planck_logT=r_opa["planck_logT"])
    for k in ("opacity_logT", "opacity_logP", "planck_logT"):
        ranges[k] = r_opa[k]
    eos_tab = build_eos_table(abund, cache_dir=cfg.cache_dir, **ranges["eos"])
    print(f"[3D] {opa.n_bin} opacity bins; tables: EOS log T {ranges['eos']['logT_range'][0]:.2f}.."
          f"{ranges['eos']['logT_range'][1]:.2f}, log rho {ranges['eos']['logrho_range'][0]:.2f}.."
          f"{ranges['eos']['logrho_range'][1]:.2f}; opacities log T {ranges['opacity_logT'][0]:.2f}.."
          f"{ranges['opacity_logT'][1]:.2f} (clamped above), log P {ranges['opacity_logP'][0]:.2f}.."
          f"{ranges['opacity_logP'][1]:.2f}")

    # ---- starting model
    r_max = 1.01 * math.sqrt(3.0) * (half + (NGG + 1) * dx)
    t_mlt = time.time()
    prof = build_global_profile(ref, eos_solver, eos_tab, GM, r0, r_max, rho_floor, s_bottom=cfg.s_bottom,
                                opa=opa, L=L_in, r_core=r0, alpha_mlt=alpha_env, self_gravity=sg)
    smp = sample_on_grid(prof, xp, N, NGG, dx)
    T_c = float(prof["T"][0])
    rho_c = math.exp(float(prof["ln_rho"][0]))
    _, P_c, g1_c = eos_tab.lookup(np, np.array([rho_c]), np.array([float(prof["e"][0])]))
    cs_c = math.sqrt(float(g1_c[0]) * float(P_c[0]) / rho_c)
    # default drag: 20 sound-crossing times of the core - damps slow drifts and oscillations of the core but lets
    # the convection that carries the injected heat away develop
    t_drag = float(cfg.core_drag_time) if cfg.core_drag_time is not None else 20.0 * r0 / cs_c
    t_startup = 3.0 * t_dyn       # luminosity controller off while convection develops (no wind-up)
    t_relax = float(cfg.core_relax_time) if cfg.core_relax_time is not None else 2.0 * r0 / cs_c
    m_gas = (prof["m_interior"] + prof["m_atmosphere"]) / 1.989e33
    if cfg.s_bottom is None:
        print(f"[3D] Interior: mixing-length envelope (alpha = {alpha_env:.3f}) carrying L = {L_in / L_SUN:.5g} Lsun, "
              f"from the bottom of the 1D model (r = {prof['r_b'] / R1:.3f} R1, s = {prof['s_1d']:.5e} erg/g/K) to an "
              f"adiabatic core: s = {prof['s_deep']:.5e} erg/g/K ({100 * (prof['s_deep'] / prof['s_1d'] - 1):+.1f}% "
              f"through the superadiabatic layers); gas mass {m_gas:.4g} Msun. The core is kept on its adiabat, shifted "
          f"after the start-up ({t_startup / t_dyn:.0f} t_dyn) by a controller so that the star radiates L; radius "
          "and Teff are results (set s_bottom to fix the core entropy instead: then L is a result too).")
    else:
        print(f"[3D] Interior: adiabat s_bottom = {prof['s_int']:.5e} erg/g/K (1D model's deepest point: "
              f"{prof['s_1d']:.5e}, {100 * (prof['s_int'] / prof['s_1d'] - 1):+.2f}%), gas mass {m_gas:.4g} Msun. "
              "The core is kept on this adiabat: the luminosity is a result.")
    print(f"[3D] Centre: T = {T_c:.4g} K, rho = {rho_c:.4g} g/cm^3, c_s = {cs_c / 1e5:.3g} km/s; core drag time "
          f"{t_drag / 86400:.3g} d" + (f", core relaxation time {t_relax / 86400:.3g} d (core adiabat s = "
          f"{prof['s_core']:.5e})" if cfg.s_bottom is not None else "") + "; "
          f"1D atmosphere up to {prof['r_top'] / R1:.3f} R1, isothermal ({prof['T_top']:.0f} K) "
          f"beyond, density floor {rho_floor:.3e} g/cm^3")

    eos_dev = eos_tab.to_device(xp)
    opa_dev = opa.to_device(xp)
    # the core is kept on its adiabat (relaxation); by default (s_bottom None) a slow controller shifts that adiabat
    # after the start-up until the radiated luminosity is L - the core then also absorbs the envelope's excess heat
    controlled = cfg.s_bottom is None
    e_th_c = 1.5 * float(P_c[0]) / rho_c                       # thermal energy per gram at the centre (scale)
    hydro = HydroGlobal(xp, eos_dev, N, dx, smp, GM, r0, rho_floor, cfg.cfl, r_core=r0,
                        adiabat=adiabat_e_of_rho(eos_tab, prof["s_core"]), t_relax=t_relax, t_drag=t_drag,
                        self_gravity=sg, GM_point=prof["GM_point"], scheme=cfg.hydro_scheme)
    print("[3D] Hydrodynamics: " + ("WENO5-Z reconstruction + HLLC-LM fluxes + SSP-RK3 (hydro_scheme = 'weno5')"
                                    if cfg.hydro_scheme == "weno5" else
                                    "MUSCL-Hancock + HLLC (hydro_scheme = 'muscl')"))
    print(f"[3D] Gravity: " + (f"self-gravity of the gas (monopole, updated every step) + a point mass of "
          f"{prof['GM_point'] / GM * cfg.mass_msun:.4g} Msun for the unresolved core" if sg else
          f"point mass of {cfg.mass_msun:g} Msun (the gas does not gravitate)") + f", smoothed inside ~{r0 / R1:.2g} R1")
    t_rdamp = (float(cfg.global_radial_damping) if cfg.global_radial_damping is not None else 1.0) * t_dyn
    hydro.set_radial_damping(t_rdamp)
    rt = GlobalRT(xp, N, dx, cfg.global_n_rays)
    print(f"[3D] Radial damping: shell-averaged radial velocity damped on {t_rdamp / t_dyn:.3g} t_dyn "
          "(convection is not affected; global_radial_damping = 0 lets the star pulsate)" if t_rdamp > 0 else
          "[3D] Radial damping off: the star may pulsate radially")
    print(f"[3D] Radiative transfer: long characteristics along {cfg.global_n_rays} directions through the cell centres")
    if cfg.rt_ray_sampling == "lookup":
        rt.set_ray_tables(opa_dev, cfg.rt_substeps)
        print(f"[3D] Opacity and emission along the rays: table lookups at the interpolated T, P, rho, up to "
              f"{cfg.rt_substeps} sub-steps between two cells (rt_ray_sampling = 'lookup')")
    else:
        print("[3D] Opacity and emission along the rays: one step between two cells (rt_ray_sampling = 'linear', the "
              "scheme until 2026-12-22)")
    I = hydro.interior
    c_r1 = to_numpy(smp["centres"][NGG:NGG + N]) / R1
    jmid = N // 2
    rI = hydro.r[I]
    ir = xp.floor(rI / dx).astype(xp.int64).ravel()            # radial shell index of every cell
    n_sh = int(math.ceil(math.sqrt(3.0) * N / 2)) + 2
    cnt = xp.bincount(ir, minlength=n_sh).astype(xp.float64)
    cnt_h = to_numpy(cnt)
    r_sh = (np.arange(n_sh) + 0.5) * dx
    n_full = min(n_sh, int(0.5 * N))                           # shells inside the inscribed sphere (complete)
    r_sh_R1 = r_sh[:n_full] / R1
    i_core = int(math.ceil(r0 / dx))
    cc_d = smp["centres"][NGG:NGG + N]
    rI_safe = xp.maximum(rI, 1e-30)
    xh_g = cc_d[:, None, None] / rI_safe
    yh_g = cc_d[None, :, None] / rI_safe
    zh_g = cc_d[None, None, :] / rI_safe

    total_t = cfg.t_end
    t_unit_s, t_unit = ((86400.0, "d") if total_t <= 3 * YEAR else (YEAR, "yr"))
    if total_t <= 3 * 86400.0:
        t_unit_s, t_unit = 3600.0, "h"
    hist = {"t": [], "teff": [], "teff_c": [], "L_ratio": [], "Lrt_ratio": [], "Lcore_ratio": [], "R_ratio": [],
            "Rc_ratio": [], "vrms": [], "mass": [], "de_core": []}
    L_core_now = [float("nan")]  # energy supplied by the core per unit time in the last step [erg/s] (NaN: not
                                 # known yet - first step of a run or of a restart)
    t, step = 0.0, 0
    if restart_from:
        with np.load(restart_from, allow_pickle=False) as sn:
            hydro.set_state(*(xp.asarray(sn[k]) for k in ("rho", "vx", "vy", "vz", "e")))
            t, step = float(sn["t"]), int(sn["step"])
            hist = json.loads(str(sn["hist"]))
            for k in ("Lrt_ratio", "Lcore_ratio", "Rc_ratio", "teff_c", "de_core"):
                hist.setdefault(k, [float("nan")] * len(hist["t"]))
            if "de_core" in sn.files:
                hydro.de_core = float(sn["de_core"])
        hydro.update_gravity()                         # self-gravity of the restarted mass distribution
        print(f"[3D] Restarted from {restart_from} at t = {t / t_unit_s:.4g} {t_unit} (step {step})")
    else:
        vseed = velocity_seed_global(xp, N, NGG, dx, cfg.perturbation_kms * 1e5, cfg.seed, r0, 0.95 * R1,
                                     v_profile=prof.get("v_conv"))
        if prof.get("v_conv") is not None:
            print(f"[3D] Initial velocities: random field with the MLT convective velocity of the starting envelope "
                  f"(max {float(np.max(prof['v_conv'][1])) / 1e5:.3g} km/s), so convection carries flux from the start")
        rho_s, e_s = smp["rho"][I], smp["e"][I]
        hydro.set_state(rho_s, *(xp.asarray(v) for v in vseed), e_s)
    step0 = step
    mass0 = float(xp.sum(smp["rho"][I])) * dx ** 3
    print(f"[3D] Mass in the box {mass0 / 1.989e33:.4g} Msun (stellar mass {cfg.mass_msun:g} Msun: the rest is the "
          f"unresolved core, a smoothed point mass)")
    n_fr = (f"{int(cfg.n_frames)} frames (t = 0 to the end)" if cfg.n_frames is not None
            else f"a frame every {cfg.png_every / t_unit_s:.4g} {t_unit}")
    if cfg.run_until_relaxed:
        print(f"[3D] Run until relaxed (run_until_relaxed = True; t_end and run_time_factor are not used): at most "
              f"{total_t / t_unit_s:.4g} {t_unit} = {cfg.relax_max_time_factor:g} x the automatic run length "
              f"{gi['t_run'] / t_unit_s:.4g} {t_unit}; a frame every {cfg.png_every / t_unit_s:.4g} {t_unit}, "
              f"snapshots {cfg.snapshots_per_turnover:g} per convective turnover")
    else:
        print(f"[3D] Run time {total_t / t_unit_s:.4g} {t_unit} = {total_t / t_dyn:.3g} t_dyn, {n_fr}, snapshots "
              f"{cfg.snapshots_per_turnover:g} per convective turnover")

    T_tab_lo = max(10.0 ** ranges["eos"]["logT_range"][0], 10.0 ** ranges["opacity_logT"][0])
    T_tab_hi = 10.0 ** ranges["eos"]["logT_range"][1]
    T_floor, T_ceil = T_tab_lo * 10.0 ** 0.05, T_tab_hi / 10.0 ** 0.05
    hydro.set_temperature_floor(eos_tab.lrho, eos_tab.e_at_temperature(T_floor))
    n_cells = N ** 3
    edge_warned = False
    floor_added = xp.zeros(())
    E_floor_total = 0.0
    E_out_total = 0.0
    t_tol = 1.0e-9 * max(1.0, cfg.t_end)
    k_png = 0 if t <= t_tol else math.floor(t / cfg.png_every + 1e-9) + 1
    next_png = k_png * cfg.png_every
    frame = frame_index0
    t_print = time.time()
    writer = FrameWriter(cfg.frame_workers, render=render_frame_global,
                         videos=video_streams(cfg, out, relax_pages=2, extra=cfg.extra_movies_stride > 0,
                                              extra_keys=GLOBAL_EXTRA_KEYS))
    if writer.background:
        print(f"[3D] Drawing PNG frames in {writer.workers} background process(es)")
    title = f"SPHERA-3D star-in-a-box {cfg.run_name}"
    frame_subtitle = (input_summary(cfg, "star-in-box", L_tuned_lsun=L_in / L_SUN) if controlled else
                      input_summary(cfg, "star-in-box", s_bottom=float(cfg.s_bottom), s_source="set"))
    from .viz_extra import (
        GlobalExtraExtractor,
        render_cutaway_global_frame,
        render_hovmoller_global_frame,
        render_phase_frame,
        render_tomography_global_frame,
    )
    extra_ext = (GlobalExtraExtractor(xp, opa, ref, N, dx, R1, GM, r0)
                 if cfg.extra_movies_stride > 0 and any(cfg.plot_on(key) for key in GLOBAL_EXTRA_KEYS) else None)
    # relaxation diagnostics (relax.py): samples of the history, criteria, pages, report; run_until_relaxed stops
    from .relax import RelaxTracker, global_sample, render_relax_page
    relax_mode = bool(cfg.run_until_relaxed)
    relax_stop = False
    tracker = RelaxTracker("star-in-box", cfg, depth=R1 - r0, sample_every=gi["t_run"] / cfg.relax_samples)
    if restart_from:
        with np.load(restart_from, allow_pickle=False) as sn:
            if not tracker.load(sn):
                tracker.next_sample = t
                print("[3D] The restart snapshot has no relaxation history: relaxation sampling starts now")
    k_snap = tracker.next_snapshot_mark(cfg.snapshots_per_turnover)     # restart snapshots per turnover
    print(f"[3D] Relaxation: sampled every {tracker.sample_every / t_unit_s:.4g} {t_unit}; test window the last "
          f"{cfg.relax_window_turnovers:g} convective turnovers ((R1 - core radius) / v_rms) after the first "
          f"{cfg.relax_skip_turnovers:g}" + ("; the run stops when all criteria are met"
                                                       + tracker.average_note() if relax_mode else
                                             "; report at the end"))

    def heat_capacity(rho, e, T):
        """c_v = 1 / (dT/de) of the EOS table's interpolant (analytic slope, as run.py), at most 1e3 (e + e_off) / T
        (the bound of the former forward difference, for flat stretches of the table). Until 2026-12-21 a forward
        difference over 1e-3 (e + e_off), which was 0 at the hot end of the table (c_v far too large, the radiative
        relaxation off for the overheated cells) and, in radiation(), had no guard for e + e_off <= 0 (c_v <= 0,
        an inverted Newton bracket)."""
        eo = xp.maximum(e + eos_dev.e_off, 1.0)
        return 1.0 / xp.maximum(eos_dev.dTde(xp, rho, e), 1.0e-3 * T / eo)

    def implicit_radiation(prims, Q0, coup, rcT, e_min, dt):
        """Radiative energy change over dt, implicit in each cell's own temperature with the full (non-linear)
        Planck functions: solve rho (e - e0) / dt = Q0 - sum_b k_b (B_b(T(e)) - B_b(T0)) (safeguarded Newton)
        (the radiation from elsewhere held fixed). Gas whose radiative time is far below dt (hot plumes at the
        surface, tenuous gas around the star) reaches its radiative equilibrium within the step instead of keeping
        its temperature (a linearised factor Q / (1 + dt lambda) removes only ~T/4 per step from hot gas radiating
        into vacuum, so such gas stays hot and over-bright). Limits: e >= 0.9 of the way to e(rho, T_floor), heating
        <= 30% of c_v T per step. Returns Q_eff = rho (e - e0) / dt."""
        k_b, S0, cv = coup
        rho, e0 = prims[0], prims[4]
        e_lo = e0 - 0.9 * xp.maximum(e0 - e_min, 0.0)
        e_hi = e0 + 0.3 * rcT / rho
        e = xp.clip(e0 + dt * Q0 / rho / (1.0 + dt * xp.sum(k_b * opa_dev.dBdT(xp, prims[6], S0), axis=0)
                                            / (rho * cv)), e_lo, e_hi)
        # f(e) = e - e0 - dt (Q0 - sum_b k_b (B_b(T(e)) - S0_b)) / rho increases monotonically with e: safeguarded
        # Newton on the bracket [e_lo, e_hi] (bisection whenever a step leaves the bracket), with the heat capacity
        # at the current temperature - a frozen c_v overshoots across the hydrogen ionisation (tenuous gas heated from
        # 7000 to 27000 K in one step, which then radiates hundreds of L)
        lo, hi = e_lo, e_hi
        for _ in range(10):
            T, _, _ = eos_dev.lookup(xp, rho, e)
            B = opa_dev.planck(xp, T)
            dBdT = opa_dev.dBdT(xp, T, B)        # slope of the table's interpolant (as run.py)
            f = e - e0 - dt * (Q0 - xp.sum(k_b * (B - S0), axis=0)) / rho
            lo = xp.where(f < 0.0, e, lo)
            hi = xp.where(f > 0.0, e, hi)
            cv_l = heat_capacity(rho, e, T)
            dfde = 1.0 + dt * xp.sum(k_b * dBdT, axis=0) / (rho * cv_l)
            en = e - f / dfde
            e = xp.where((en >= lo) & (en <= hi), en, 0.5 * (lo + hi))   # inclusive: a converged step stays
        return rho * (e - e0) / dt

    def radiation(prims):
        rho, T, P = prims[0], prims[6], prims[5]
        kap = opa_dev.kappa(xp, T, P)
        chi = kap * rho
        S = opa_dev.planck(xp, T)
        Q, L_out, _, tmin = rt.solve(chi, S, gas=(T, P, rho))
        dtau_c = chi * dx
        esc = xp.where(dtau_c > 1e-6, -xp.expm1(-dtau_c) / xp.maximum(dtau_c, 1e-300), 1.0)
        cv = heat_capacity(rho, prims[4], T)
        # coupling coefficients k_b of the implicit radiative update, Q_b(T) ~ Q_b - k_b (B_b(T) - B_b(T0)): the part
        # of a cell's own emission that leaves the cell, 4 pi chi esc (escape probability of the cell); for cells deep
        # inside opaque gas (optical depth to the box boundary tau_min >~ 0.3) instead the diffusion to the 6
        # neighbours, 8 pi / (chi dx^2), which the lagged neighbours of the per-cell update would otherwise slow down -
        # but never more than 4 pi chi esc: a cell that is thin by itself loses its emission to its neighbours even
        # below opaque gas (without the cap such cells got a ~20x too large k_b: their cooling was suppressed while
        # their emission still heated the neighbours, creating energy)
        wJ = xp.exp(-tmin / 0.3)
        k_thin = chi * esc
        k_b = 4.0 * math.pi * (wJ * k_thin + (1.0 - wJ) * xp.minimum(k_thin, 2.0 / (xp.maximum(chi, 1e-300) * dx * dx)))
        return Q, L_out, (k_b, S, cv), rho * cv * T, tmin[0], chi

    def shell_profiles(prims, Q_eff, L_out: float) -> dict:
        """Radial shell luminosity & velocity profiles inside the inscribed sphere (for the global Hovmöller movie)."""
        rho, vx, vy, vz, e, P = prims[0], prims[1], prims[2], prims[3], prims[4], prims[5]
        vr = vx * xh_g + vy * yh_g + vz * zh_g
        h = e + P / rho
        mf = rho * vr
        v2 = vx * vx + vy * vy + vz * vz
        cnt_s = xp.maximum(cnt, 1.0)
        rows = xp.stack([
            xp.bincount(ir, weights=Q_eff.ravel(), minlength=n_sh),
            xp.bincount(ir, weights=rho.ravel(), minlength=n_sh) / cnt_s,
            xp.bincount(ir, weights=mf.ravel(), minlength=n_sh) / cnt_s,
            xp.bincount(ir, weights=h.ravel(), minlength=n_sh) / cnt_s,
            xp.bincount(ir, weights=(mf * h).ravel(), minlength=n_sh) / cnt_s,
            xp.bincount(ir, weights=(0.5 * rho * v2 * vr).ravel(), minlength=n_sh) / cnt_s,
        ])
        host = to_numpy(rows)
        Q_sum, rho_m, mf_m, h_m, mfh_m, kin_m = (host[i] for i in range(6))
        qV = Q_sum * (dx ** 3)
        above = np.concatenate([np.cumsum(qV[::-1])[::-1][1:], [0.0]])
        L_rad = (float(L_out) + above + 0.5 * qV)[:n_full]
        area = 4.0 * math.pi * r_sh[:n_full] ** 2
        L_conv = area * (mfh_m[:n_full] - mf_m[:n_full] * h_m[:n_full])
        L_kin = area * kin_m[:n_full]
        vr_mean = mf_m[:n_full] / np.maximum(rho_m[:n_full], 1e-300)
        return {"L_rad": L_rad, "L_conv": L_conv, "L_kin": L_kin, "vr_mean": vr_mean}

    def radius_teff(T_shell, L_out):
        """R* where <T>(r) = (L/(4 pi sigma r^2))^1/4, searched outwards from the core; Teff."""
        if not (L_out > 0.0):
            return float("nan"), float("nan")
        Te_r = (L_out / (4.0 * math.pi * SIGMA_SB * r_sh ** 2)) ** 0.25
        d = T_shell - Te_r
        for i in range(max(i_core, 1), n_full):          # complete, non-empty shells only (not the cube's corners)
            if cnt_h[i] > 0 and cnt_h[i - 1] > 0 and d[i] < 0.0 and d[i - 1] >= 0.0:
                f = d[i - 1] / (d[i - 1] - d[i])
                Rs = r_sh[i - 1] + f * dx
                return Rs, (L_out / (4.0 * math.pi * SIGMA_SB * Rs ** 2)) ** 0.25
        return float("nan"), float("nan")

    def radius_tau(lt_shell):
        """Continuum photosphere: radius where the shell average of log10 tau (deepest-forming opacity bin, smallest
        optical depth to the box boundary) crosses 0, searched outwards from the core."""
        for i in range(max(i_core, 1), n_full):
            if lt_shell[i] < 0.0 and lt_shell[i - 1] >= 0.0 and cnt_h[i] > 0 and cnt_h[i - 1] > 0:
                return r_sh[i - 1] + lt_shell[i - 1] / (lt_shell[i - 1] - lt_shell[i]) * dx
        return float("nan")

    def submit_frame(prims, chi, S, t_now):
        nonlocal frame
        rho, vx, vy, vz, T = prims[0], prims[1], prims[2], prims[3], prims[6]
        hist_now = {k: np.array(v, dtype=np.float64) for k, v in hist.items()}
        hist_now["avg_window"] = tracker.averaging_window()
        if cfg.plot_on("frames"):                                     # cfg.plots: which plots are drawn
            cc = smp["centres"][NGG:NGG + N]
            X, Z = cc[:, None], cc[None, :]
            rr = xp.maximum(xp.sqrt(X * X + cc[jmid] ** 2 + Z * Z), 1e-30)
            vr = (vx[:, jmid, :] * X + vy[:, jmid, :] * cc[jmid] + vz[:, jmid, :] * Z) / rr
            writer.submit(os.path.join(png_dir, f"frame_{frame:05d}.png"), t_now, c_r1, to_numpy(rt.image_z()),
                          to_numpy(T[:, jmid, :]), to_numpy(vx[:, jmid, :]), to_numpy(vz[:, jmid, :]), to_numpy(vr),
                          hist_now, cfg.teff, title, cfg.frame_width, cfg.frame_height, t_unit_s, t_unit,
                          subtitle=frame_subtitle, show_arrows=cfg.show_velocity_arrows)
        relax_pages = [p for p in range(1, tracker.n_pages + 1) if cfg.plot_on(f"relax{p}")]
        if relax_pages and cfg.relax_frame_stride > 0 and frame % cfg.relax_frame_stride == 0 and tracker.t:
            d = tracker.page_data()
            for p in relax_pages:
                writer.submit_with(render_relax_page, os.path.join(relax_dirs[p], f"relax{p}_{frame:05d}.png"),
                                   p, d, t_now, title, cfg.frame_width, cfg.frame_height, t_unit_s, t_unit,
                                   subtitle=frame_subtitle)
        if extra_ext is not None and frame % cfg.extra_movies_stride == 0:
            extra = extra_ext.extract(prims, chi, S)
            teff_now = (float(hist_now["teff"][-1]) if (len(hist_now["teff"]) and math.isfinite(hist_now["teff"][-1]))
                        else (float(hist_now["teff_c"][-1]) if len(hist_now["teff_c"]) else float("nan")))
            if cfg.plot_on("tomography"):
                writer.submit_with(render_tomography_global_frame,
                                   os.path.join(extra_dirs["tomography"], f"tomo_{frame:05d}.png"),
                                   t_now, extra["tomo"], extra_ext.lat, extra_ext.lon, teff_now, cfg.teff, title,
                                   cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
            if cfg.plot_on("cutaway3d"):
                writer.submit_with(render_cutaway_global_frame,
                                   os.path.join(extra_dirs["cutaway3d"], f"cube_{frame:05d}.png"),
                                   t_now, extra["cube"], teff_now, cfg.teff, title,
                                   cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
            hov = tracker.hovmoller_data() if cfg.plot_on("hovmoller") else None
            if hov is not None:
                writer.submit_with(render_hovmoller_global_frame,
                                   os.path.join(extra_dirs["hovmoller"], f"hov_{frame:05d}.png"),
                                   t_now, r_sh_R1, hov, L_in, r0 / R1, teff_now, cfg.teff, title,
                                   cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
            if cfg.plot_on("T_tau_phase"):
                writer.submit_with(render_phase_frame,
                                   os.path.join(extra_dirs["T_tau_phase"], f"phase_{frame:05d}.png"),
                                   t_now, extra["phase"], teff_now, cfg.teff, title,
                                   cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle, True)
        frame += 1

    def record(prims, L_out_v, tau_c, extra_scalars):
        """History entry of the state prims; returns the host scalars of extra_scalars."""
        rho, vx, vy, vz, T = prims[0], prims[1], prims[2], prims[3], prims[6]
        dm = rho
        # shell <T^4>^1/4 (the radiating temperature; the plain mean is biased low by the hot/cool contrast)
        T_sh = (xp.bincount(ir, weights=(T * T * T * T).ravel(), minlength=n_sh) / xp.maximum(cnt, 1.0)) ** 0.25
        lt_sh = xp.bincount(ir, weights=xp.log10(xp.maximum(tau_c, 1e-30)).ravel(), minlength=n_sh) / xp.maximum(cnt, 1.0)
        ne = len(extra_scalars)
        host = to_numpy(xp.concatenate([xp.stack([xp.asarray(L_out_v, dtype=xp.float64),
                                                  xp.sum(dm * (vx * vx + vy * vy + vz * vz)), xp.sum(dm)]
                                                 + list(extra_scalars)), T_sh, lt_sh]))
        L_out, ke2, msum = (float(v) for v in host[:3])
        Rs, teff = radius_teff(host[3 + ne:3 + ne + n_sh], L_out)
        Rc = radius_tau(host[3 + ne + n_sh:])
        teff_c = (L_out / (4.0 * math.pi * SIGMA_SB * Rc ** 2)) ** 0.25 if (L_out > 0 and math.isfinite(Rc)) else float("nan")
        hist["Rc_ratio"].append(Rc / R1); hist["teff_c"].append(teff_c)
        hist["t"].append(t); hist["teff"].append(teff); hist["L_ratio"].append(L_out / L_in)
        hist["Lcore_ratio"].append(L_core_now[0] / L_in)   # updated by the caller once this step's E_core is known
        hist["R_ratio"].append(Rs / R1); hist["vrms"].append(math.sqrt(ke2 / msum))
        hist["mass"].append(msum * dx ** 3 / mass0)
        return L_out, host[3:3 + len(extra_scalars)]

    E_core_prev, dt_prev = 0.0, 0.0
    t_ctrl = 8.0 * t_dyn          # integral time of the luminosity controller
    t_ctrl_limit, ctrl_warned = 0.0, False      # time the controller spent at the limit of the core shift
    # radiated L smoothed over t_dyn / 2 (luminosity controller); on a restart from the last recorded value, not 0
    L_rad_s = (float(hist["L_ratio"][-1]) * L_in if restart_from and hist.get("L_ratio")
               and math.isfinite(float(hist["L_ratio"][-1])) else 0.0)
    try:
        while t < cfg.t_end - t_tol:
            prims_all = hydro.primitives()
            prims = [a[I] for a in prims_all]
            Q, L_rt_v, coup, rcT, tau_c, chi = radiation(prims)
            rate = float(hydro.max_rate(prims_all))
            if not math.isfinite(rate):
                raise FloatingPointError(f"non-finite state at step {step}, t = {t / t_unit_s:.4g} {t_unit}")
            # frames are drawn at the first step past their time: shortening a step to hit it exactly would change the
            # radiated energy of gas that cools within a step (a spike in L at every frame)
            # no tiny last step: the radiated L of stiff (radiatively fast) gas depends on dt, so a sliver of a step
            # at the end shows as a spike in L and Teff. The last two steps share the remaining time instead
            dt_c, rem = cfg.cfl / rate, cfg.t_end - t
            dt = rem if rem <= dt_c else (0.5 * rem if rem < 2.0 * dt_c else dt_c)
            e_min = xp.interp(xp.log10(prims[0]), hydro.floor_lr, hydro.floor_e)
            Q_eff = implicit_radiation(prims, Q, coup, rcT, e_min, dt)
            # energy conservation: the implicit update holds the radiation from elsewhere fixed, so gas that cools
            # within the step (hot tenuous gas, radiative time << dt) emits less than the ray tracing assumed while the
            # cells absorbing its light would still receive the full amount - energy nobody lost (a runaway: hot thin
            # gas heating thin gas). The absorbers' heating is therefore scaled by f = (energy the emitting cells
            # actually lose) / (their ray-traced net emission). Only gas near and outside the surface takes part
            # (optical depth to the box boundary < 3 in the deepest-forming bin): deep inside, the lagged neighbours of
            # the per-cell update damp emission and absorption alike, and their diffusive exchange stays local
            outer = tau_c < 3.0
            em = (Q < 0.0) & outer
            n_rt = -xp.sum(xp.where(em, Q, 0.0))
            n_eff = -xp.sum(xp.where(em, Q_eff, 0.0))
            f_abs = xp.clip(n_eff / xp.maximum(n_rt, 1e-300), 0.0, 1.0)
            Q_eff = xp.where(outer & (Q >= 0.0) & (Q_eff > 0.0), f_abs * Q_eff, Q_eff)
            T_now = prims[6]
            Q_eff = xp.where(T_now < T_floor, xp.maximum(Q_eff, 0.0), xp.where(T_now > T_ceil, xp.minimum(Q_eff, 0.0), Q_eff))
            # luminosity = energy the gas actually radiates in this step (implicit update); the ray-traced value from
            # the start-of-step state is larger when gas cools within the step (it can only radiate its own heat)
            L_rad_v = -xp.sum(Q_eff) * dx ** 3
            L_out, ex = record(prims, L_rad_v, tau_c, [
                xp.all(xp.isfinite(hydro.E[I])).astype(xp.float64),
                xp.sum((prims[6] <= T_tab_lo * 1.001) | (prims[6] >= T_tab_hi / 1.001)).astype(xp.float64),
                floor_added, hydro.E_core_added, xp.asarray(L_rt_v, dtype=xp.float64)])
            finite, n_edge, fl_added, E_core, L_rt = (float(v) for v in ex)
            hist["Lrt_ratio"].append(L_rt / L_in)
            if step > 0 and dt_prev > 0:
                # the core's supply over the last step, in this step's history entry (record() wrote the previous
                # value: a one-step lag; after a restart, where E_core and dt_prev start again from 0, it is NaN
                # until known - it was 0, which entered L_core and the relaxation's energy criterion)
                L_core_now[0] = (E_core - E_core_prev) / dt_prev
                hist["Lcore_ratio"][-1] = L_core_now[0] / L_in
            E_core_prev = E_core
            E_floor_total += fl_added
            if finite != 1.0:
                raise FloatingPointError(f"non-finite state at step {step}, t = {t / t_unit_s:.4g} {t_unit}")
            if n_edge > 0:
                if not edge_warned:
                    print(f"[3D] WARNING: {int(n_edge)} cell(s) at the edge of the EOS/opacity tables "
                          f"({T_tab_lo:.0f}-{T_tab_hi:.0f} K) at step {step}")
                    edge_warned = True
                if n_edge > 1e-3 * n_cells:
                    raise FloatingPointError(f"{int(n_edge)} cells ({100 * n_edge / n_cells:.2f}%) left the EOS/opacity "
                                             f"tables ({T_tab_lo:.0f}-{T_tab_hi:.0f} K) at step {step}: unstable model")
            L_rad_s += min(dt / (0.5 * t_dyn), 1.0) * (L_out - L_rad_s)     # radiated L, smoothed over t_dyn / 2
            if controlled and t >= t_startup:
                # integral controller on the core adiabat: L too high -> cooler core target (it absorbs the excess
                # heat that downflows bring), too low -> hotter; bounded to +-50% of the central thermal energy
                hydro.de_core = min(max(hydro.de_core + (dt / t_ctrl) * (L_in - L_rad_s) / L_in * e_th_c,
                                        -0.5 * e_th_c), 0.5 * e_th_c)
                if abs(hydro.de_core) >= 0.499 * e_th_c:
                    t_ctrl_limit += dt
                    if not ctrl_warned and t_ctrl_limit > 0.5 * t_dyn:
                        print(f"[3D] WARNING: the core shift is at its limit ({hydro.de_core / e_th_c:+.2f} of the central "
                              f"thermal energy) while the star radiates {L_rad_s / L_in:.2f} L: the controller cannot bring "
                              f"this model to the requested Teff. It has settled on another luminosity, not on the input star")
                        ctrl_warned = True
            hist["de_core"].append(hydro.de_core / e_th_c)
            if tracker.due(t):                        # relaxation sample (latest history entry + shell profiles)
                sh_prof = shell_profiles(prims, Q_eff, L_out) if extra_ext is not None else None
                tracker.add(t, global_sample(hist, prof=sh_prof))
                if relax_mode:                          # relaxed -> averaging phase -> stop (relax.py)
                    relax_stop, msg = tracker.check_stop(sim_time_str(t))
                    if msg:
                        print("[3D] " + msg)
            tracker.advance(dt)
            if t >= next_png - t_tol and next_png < cfg.t_end - t_tol:
                submit_frame(prims, chi, coup[1], t)
                k_png += 1
                next_png = k_png * cfg.png_every
            del chi
            hydro.step(dt, Q_eff)
            floor_added = hydro.apply_temperature_floor()
            E_out_total += L_out * dt
            dt_prev = dt
            t += dt
            step += 1
            if tracker.snapshot_due(k_snap, cfg.snapshots_per_turnover) or t >= cfg.t_end - t_tol or relax_stop:
                p = [to_numpy(a) for a in hydro.interior_primitives()]
                ne = eos_tab.electron_density(p[0], p[4])      # n_e [cm^-3] from the EOS table (spectral synthesis)
                save_snapshot(os.path.join(snap_dir, f"snap_{int(round(t)):012d}s.npz"), rho=p[0], vx=p[1], vy=p[2],
                         vz=p[3], params=snapshot_params(cfg_user, "star-in-box"), e=p[4], T=p[6], P=p[5], t=t, step=step, x_R1=c_r1, hist=json.dumps(hist),
                         **({} if ne is None else {"ne": ne}),
                         de_core=hydro.de_core, **tracker.state())
                k_snap = tracker.next_snapshot_mark(cfg.snapshots_per_turnover)
            if time.time() - t_print > 30.0:
                print(f"[3D] step {step:6d}  t = {sim_time_str(t)} ({100 * t / cfg.t_end:5.1f}%, {t / t_dyn:6.2f} t_dyn)  dt = "
                      f"{dt:8.4g} s  L/L_1D = {hist['L_ratio'][-1]:6.3f} (core {hist['Lcore_ratio'][-1]:6.3f}, "
                      f"core shift {hist['de_core'][-1]:+.3f})  R*/R1 = {hist['R_ratio'][-1]:6.3f}  Teff = "
                      f"{hist['teff'][-1]:7.1f} K (R_c/R1 = {hist['Rc_ratio'][-1]:5.3f}, Teff_c = {hist['teff_c'][-1]:7.1f} K)  v_rms = {hist['vrms'][-1] / 1e5:5.2f} km/s  mass "
                      f"{100 * (hist['mass'][-1] - 1):+.3f}%  wall {time.time() - t_wall0:7.0f} s  | relax: {tracker.progress()}")
                t_print = time.time()
            if relax_stop:
                break

        if not bool(xp.all(xp.isfinite(hydro.E[I]))):
            raise FloatingPointError(f"non-finite state at the end of the run (step {step})")
        prims = [a[I] for a in hydro.primitives()]
        rad_end = radiation(prims)
        L_out, ex = record(prims, L_out * 1.0, rad_end[4], [floor_added, xp.asarray(rad_end[1], dtype=xp.float64)])
        E_floor_total += float(ex[0])
        hist["Lrt_ratio"].append(float(ex[1]) / L_in)
        if (cfg.n_frames is not None and next_png >= cfg.t_end - t_tol) or relax_stop:
            submit_frame(prims, rad_end[5], rad_end[2][1], t)
        # relaxation report: over the Teff averaging window (fixed run length) or over the averaging phase /
        # the last test window (run_until_relaxed: that window then is also the averaging window of the summary
        # and the 1D files)
        rx_ev, rx_mode = None, "fixed run length"
        if relax_mode and tracker.t:
            rx_ev, rx_mode = tracker.final_evaluation(relax_stop, cfg.relax_max_time_factor)
            w0 = rx_ev["window"][0]
            cfg = replace(cfg, t_end=t, teff_average_fraction=min(max((t - w0) / t, 1e-6), 1.0) if t > 0 else 1.0)
        elif tracker.t:
            rx_ev = tracker.evaluate(((1.0 - cfg.teff_average_fraction) * t, t))
        if rx_ev is not None:
            for line in tracker.report_lines(rx_ev, rx_mode):
                print(line)
        tt = np.asarray(hist["t"])
        sel = tt >= (1.0 - cfg.teff_average_fraction) * tt[-1]
        wts = np.diff(np.append(tt, tt[-1]))[sel]            # time-weighted means (steps differ in length)

        def tmean(key):
            v = np.asarray(hist[key], dtype=np.float64)[sel]
            ok = np.isfinite(v) & (wts > 0)
            return (float(np.sum(v[ok] * wts[ok]) / np.sum(wts[ok])), float(np.sqrt(np.sum((v[ok] - np.sum(v[ok] * wts[ok])
                    / np.sum(wts[ok])) ** 2 * wts[ok]) / np.sum(wts[ok])))) if ok.any() else (float("nan"), float("nan"))
        teff_mean, teff_std = tmean("teff")
        teffc_mean, teffc_std = tmean("teff_c")
        Rc_mean = tmean("Rc_ratio")[0]
        L_mean = tmean("L_ratio")[0]
        Lc_mean = tmean("Lcore_ratio")[0]
        E_in_total = float(hydro.E_core_added)
        R_mean = tmean("R_ratio")[0]
        floor_frac = E_floor_total / E_out_total if E_out_total > 0 else 0.0
        if floor_frac > 1.0e-4:
            print(f"[3D] {'WARNING: ' if floor_frac > 1e-2 else ''}The temperature floor ({T_floor:.0f} K) added "
                  f"{100 * floor_frac:.3g}% of the radiated energy" + ("; the Teff is not reliable." if floor_frac > 1e-2 else "."))
        mass_floor = float(hydro.mass_floor_added)
        t_wait = time.time()
        writer.close()
        if time.time() - t_wait > 1.0:
            print(f"[3D] Waited {time.time() - t_wait:.1f} s for the last frames to be drawn")
        streamed = writer.videos.close() if writer.videos is not None else {}   # join the streamed parts
        mp4 = (finish_video(streamed, "frame", png_dir, os.path.join(out, f"{cfg.run_name}.mp4"), cfg.video_fps,
                            cfg.video_crf, "frame_*.png") if cfg.plot_on("frames") else "")
        relax_mp4 = []                               # one video per relaxation page
        relax_used_dirs = []
        for pg in range(1, tracker.n_pages + 1 if cfg.relax_frame_stride > 0 else 1):
            if not cfg.plot_on(f"relax{pg}"):
                continue
            v = finish_video(streamed, f"relax{pg}", relax_dirs[pg], os.path.join(out, f"{cfg.run_name}_relax{pg}.mp4"),
                             cfg.video_fps, cfg.video_crf, f"relax{pg}_*.png")
            if v:
                relax_mp4.append(v)
                relax_used_dirs.append(relax_dirs[pg])
        extra_mp4 = {}                               # additional time-evolving 3D diagnostic videos (viz_extra.py)
        for key, stem, pre in EXTRA_VIDEOS:
            if key not in GLOBAL_EXTRA_KEYS or not (cfg.plot_on(key) and extra_ext is not None):
                continue
            v = finish_video(streamed, pre, extra_dirs[key], os.path.join(out, f"{cfg.run_name}_{stem}.mp4"),
                             cfg.video_fps, cfg.video_crf, f"{pre}_*.png")
            if v:
                extra_mp4[key] = v
        try:                                         # MARCS / ATLAS9 files of the averaged 3D model
            from .export1d import export_global
            avg1d = export_global(cfg, out, snap_dir, ref, opa, abund, eos_solver, GM, prof["GM_point"], dx,
                                  L_mean * L_in, alpha_env)
        except Exception as exc:                     # never lose a finished run over the 1D files
            avg1d = {"error": f"{type(exc).__name__}: {exc}"}
        from .compare1d import structure_plot        # page 1 of the 1D PDF with the 3D average drawn over it
        struct_png = (structure_plot(out, cfg, ref, avg1d, eos_solver, teff_mean, teff_std, "star-in-box",
                                     frame_subtitle) if cfg.plot_on("structure_1d_vs_3d") else "")
        if isinstance(avg1d, dict):
            avg1d.pop("_avg", None)                  # the averaged profiles (arrays) are for the plot only
        summary = {
            "run_name": cfg.run_name,
            "model_type": "star-in-box",
            "hydro_scheme": cfg.hydro_scheme,
            "rt_ray_sampling": cfg.rt_ray_sampling,
            "rt_substeps": int(cfg.rt_substeps),
            "teff_3d_K": round(teff_mean, 2),
            "teff_3d_std_K": round(teff_std, 2),
            "teff_averaging_window_s": [float(tt[sel][0]), float(tt[-1])],
            "teff_nominal_1d_K": cfg.teff,
            "luminosity_3d_Lsun": L_mean * L_in / L_SUN,
            "luminosity_1d_Lsun": L_in / L_SUN,
            "L_out_over_L_1d_mean": L_mean,
            "L_core_over_L_1d_mean": Lc_mean,
            "R_star_over_R1_mean": R_mean,
            "teff_continuum_photosphere_K": round(teffc_mean, 2),
            "teff_continuum_photosphere_std_K": round(teffc_std, 2),
            "R_continuum_photosphere_over_R1_mean": Rc_mean,
            "R1_Rsun": R1 / 6.957e10,
            "logg_3d_mean": math.log10(GM / (R_mean * R1) ** 2) if math.isfinite(R_mean) else float("nan"),
            "energy_radiated_over_supplied_by_core": E_out_total / E_in_total if E_in_total > 0 else float("nan"),
            "mass_in_box_change_fraction": hist["mass"][-1] - 1.0,
            "mass_added_by_density_floor_fraction": mass_floor / mass0,
            "temperature_floor_K": T_floor,
            "energy_added_by_floor_fraction": floor_frac,
            "s_interior_erg_g_K": prof["s_int"] if cfg.s_bottom is not None else prof["s_deep"],
            "s_1d_reference_erg_g_K": prof["s_1d"],
            "s_bottom_set_by_user": cfg.s_bottom is not None,
            "self_gravity": sg,
            "core_point_mass_Msun": prof["GM_point"] / GM * cfg.mass_msun,
            "gas_mass_start_Msun": mass0 / M_SUN_G,
            "mixing_length_alpha_start": alpha_env,
            "core_adiabat_shift_final_fraction_of_central_e_th": hydro.de_core / e_th_c,
            "time_at_core_shift_limit_s": t_ctrl_limit,
            "grid": [N, N, N], "box_side_R1": 2 * half / R1, "dx_over_Hp": dx / Hp, "core_radius_R1": r0 / R1,
            "t_dyn_s": t_dyn, "t_end_s": t, "steps": step, "frames": frame,
            "wall_time_s": round(time.time() - t_wall0, 1), "backend": backend_desc, "video": mp4,
            "relaxation": tracker.summary(rx_ev, rx_mode) if rx_ev is not None else None,
            "relaxation_videos": relax_mp4,
            "extra_videos": extra_mp4,
            "model_1d_average": avg1d,
            "structure_plot_1d_vs_3d": struct_png,
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        }
        with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[3D] Finished: Teff(3D) = {teff_mean:.1f} +/- {teff_std:.1f} K, R*/R1 = {R_mean:.4f}, L = "
              f"{L_mean * L_in / L_SUN:.5g} Lsun = {L_mean:.4f} L_1D (core supplied {Lc_mean:.4f} L_1D) (means over the last {100 * cfg.teff_average_fraction:.0f}% of "
              f"{t / t_unit_s:.4g} {t_unit}; 1D nominal Teff {cfg.teff:.0f} K)")
        print(f"[3D] Continuum photosphere (tau = 1 of the deepest-forming bin, shell average): R_c/R1 = {Rc_mean:.4f}, "
              f"Teff_c = (L / 4 pi sigma R_c^2)^1/4 = {teffc_mean:.1f} +/- {teffc_std:.1f} K")
        if t_ctrl_limit > 0.0:
            print(f"[3D] {'WARNING: ' if t_ctrl_limit > 0.05 * t else ''}The core shift was at its limit for "
                  f"{100 * t_ctrl_limit / max(t, 1e-300):.0f}% of the run: Teff(3D) is then a result, not the input Teff")
        print(f"[3D] Energy radiated / supplied by the core over the run: "
              f"{summary['energy_radiated_over_supplied_by_core']:.4f}; mass in "
              f"the box {100 * summary['mass_in_box_change_fraction']:+.3f}% (density floor added "
              f"{100 * mass_floor / mass0:.2g}%)")
        if mp4 or cfg.plot_on("frames"):
            print(f"[3D] Video: {mp4}\n[3D] Frames: {png_dir}")
        print(f"[3D] Summary: {os.path.join(out, 'summary.json')}")
        if relax_mp4:
            print(f"[3D] Relaxation pages: {', '.join(relax_used_dirs)}\n[3D] Relaxation videos: " + ", ".join(relax_mp4))
        if extra_mp4:
            used_dirs = ", ".join(extra_dirs[k] for k in extra_mp4)
            print(f"[3D] Extra diagnostic frames: {used_dirs}\n[3D] Extra videos: " + ", ".join(extra_mp4.values()))
        from .run import _print_1d_files, _print_velocities
        _print_velocities(avg1d, cfg.vmicro)
        _print_1d_files(avg1d)
        if struct_png:
            print(f"[3D] 1D vs 3D structure plot: {struct_png}")
        print(total_time_line(time.time() - t_wall0, step, step0, bool(restart_from)))
        return summary
    finally:
        writer.close(wait=False)
        if writer.videos is not None:                    # stopped runs keep watchable videos; no-op after a normal end
            try:
                writer.videos.close()
            except Exception as exc_v:
                print(f"[3D] Finishing the streamed videos failed ({exc_v!r})")
