"""Main loop of the 3D LTE box-in-a-star radiation-hydrodynamics model."""

import glob
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, replace
from typing import Optional

import numpy as np

from .backend import get_backend, release_memory, sim_time_str, to_numpy, total_time_line
from .config import MM, RT_GEOMETRY_AUTO_LOGG, RunConfig, make_z_grid
from .eos_table import build_eos_table
from .hydro import NG, RHO_FLOOR_REL, Hydro3D
from .initial import _adiabatic_extension, adiabat_e_of_rho, build_initial_stratification, seed_velocity_limit, top_extension, velocity_seed
from .opacity_bins import build_binned_opacities, build_reference_model
from .restart import check_grid, find_continuation, save_snapshot, snapshot_params
from .scaling import (choose_model_type, convection_speed_ratio, convective_run_length, resolve_setup, table_ranges,
                      turnover_time_estimate)
from .teff_match import K_FIRST, TeffMatcher
from .rt import RadiativeTransfer3D
from .viz import (EXTRA_VIDEOS, VIDEO_PART_DIR, FrameWriter, extra_video_dirs, finish_video, input_summary,
                  relax_video_dirs, render_temperature_slice_frame, video_streams)


SIGMA_SB = 5.670374419e-5


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def _clear_previous_outputs(png_dir: str, snap_dir: str) -> tuple:
    """Delete the frames (png/frame_*.png), relaxation pages (png_relax<p>/relax<p>_*.png and legacy png_relax/),
    extra movie frames (png_<type>/{tomo,cube,hov,phase}_*.png and legacy png_extra/), and snapshots
    (snapshots/snap_*.npz) of an earlier run of the same name.

    Only files with these name patterns are removed; anything else in the folders is left alone."""
    n_png = n_snap = 0
    base = os.path.dirname(png_dir)
    relax_dirs = relax_video_dirs(base, n_pages=3)
    legacy_relax = os.path.join(base, "png_relax")
    extra_dirs = extra_video_dirs(base)
    legacy_extra = os.path.join(base, "png_extra")
    pats = [os.path.join(png_dir, "frame_*.png"), os.path.join(legacy_relax, "relax*_*.png")]
    pats += [os.path.join(relax_dirs[p], f"relax{p}_*.png") for p in relax_dirs]
    pats += [os.path.join(extra_dirs[key], f"{pre}_*.png") for key, _, pre in EXTRA_VIDEOS]
    pats += [os.path.join(legacy_extra, f"{pre}_*.png") for _, _, pre in EXTRA_VIDEOS]
    pats += [os.path.join(base, VIDEO_PART_DIR, "*.part[0-9][0-9][0-9].mp4*")]     # streamed video parts
    for pat in pats:
        for f in glob.glob(pat):
            os.remove(f)
            n_png += 1
    for pat in ("snap_*.npz", "snap_*.npz.tmp", "snap_*.npz.damaged"):      # (.tmp, .damaged: restart.py)
        for f in glob.glob(os.path.join(snap_dir, pat)):
            os.remove(f)
            n_snap += 1
    return n_png, n_snap


def _next_frame_index(png_dir: str) -> int:
    """Index after the highest existing frame number of any plot of the run (png/frame_NNNNN.png, png_relax<p>/,
    png_<extra movie>/; 0 if none), so a restart never overwrites a PNG. (Until 2026-12-22 only frame_*.png counted:
    with plots["frames"] = False a restart began at 0 again and overwrote the other plots.)"""
    base = os.path.dirname(png_dir)
    dirs = [png_dir, *relax_video_dirs(base, n_pages=3).values(), *extra_video_dirs(base).values()]
    pre = "|".join(["frame", r"relax\d", *(p for _, _, p in EXTRA_VIDEOS)])
    idx = [int(m.group(1)) for d in dirs if os.path.isdir(d) for f in os.listdir(d)
           if (m := re.fullmatch(rf"(?:{pre})_(\d+)\.png", f))]
    return max(idx) + 1 if idx else 0


def _print_velocities(avg1d: dict, vmicro: float) -> None:
    """The micro- and macroturbulence measured in the 3D model (export1d._line_velocities)."""
    v = avg1d.get("velocities_3d") if isinstance(avg1d, dict) else None
    if not v:
        return
    print(f"[3D] Turbulence measured in the 3D model (log tau_Ross {v['log_tau_range'][0]:+.1f} to "
          f"{v['log_tau_range'][1]:+.1f}): vmicro = {v['vmicro_km_s']:.2f} km/s (the opacities of this run used "
          f"{vmicro:.2f}), vertical vmacro = {v['vmacro_km_s']:.2f} km/s. Motions smaller than the grid cells are missing, "
          f"so vmicro is rather too low.")
    print("[3D]   log tau_Ross  T [K]  vmicro  vmacro [km/s]")
    for l, T, a, b in zip(v["log_tau_ross"], v["T_K"], v["vmicro_of_depth_km_s"], v["vmacro_of_depth_km_s"]):
        print(f"[3D]   {l:+12.1f} {T:6.0f} {a:7.2f} {b:7.2f}")


def _print_1d_files(avg1d: dict) -> None:
    if "error" in avg1d:
        print(f"[3D] WARNING: the 1D model files of the 3D average could not be written ({avg1d['error']})")
        return
    print(f"[3D] 1D models of the 3D average ({avg1d['n_snapshots']} snapshot(s), 3D covers log tau_Ross "
          f"{avg1d['log_tau_3d'][0]:+.2f} to {avg1d['log_tau_3d'][1]:+.2f}; Teff {avg1d['teff_K']:.1f} K, "
          f"log g {avg1d['logg']:.3f}):\n[3D]   MARCS:  {avg1d['marcs']}\n[3D]   ATLAS9: {avg1d['atlas9']}")


def run_3d(cfg: RunConfig, restart_from: Optional[str] = None) -> dict:
    """Run the 3D model described by ``cfg``; returns the summary dict (also written to summary.json).

    A fresh run (no ``restart_from``) under an existing ``run_name`` first deletes that folder's old PNG frames
    and snapshots and starts a new run.log. A restart keeps them and appends new frames after the existing ones.
    ``cfg.continue_run`` = True restarts from the last snapshot of the run folder if it belongs to the parameters of
    ``cfg`` (restart.py; an explicit ``restart_from`` takes precedence).
    """
    import multiprocessing as mp

    if getattr(mp.current_process(), "_inheriting", False):
        # we are inside a frame-drawing worker that is re-importing a main script without a __main__ guard:
        # refuse at once (before touching the run folder); the parent then draws the frames itself
        raise RuntimeError("run_3d() was called while a background frame-drawing process was starting. Put the "
                           "call under  if __name__ == \"__main__\":  in your script (as in example_3d.py), or set "
                           "frame_workers = 0.")
    from sphera.abundances import build_abundances
    from sphera.constants import G_GRAV, M_SUN
    from sphera.eos_chemistry import EOSSolver

    out = cfg.out_dir
    cont_msgs = []
    if cfg.continue_run and not restart_from:            # before anything in the run folder is touched
        restart_from, cont_msgs = find_continuation(cfg)
    png_dir = os.path.join(out, "png")
    snap_dir = os.path.join(out, "snapshots")
    relax_dirs = relax_video_dirs(out, n_pages=3)        # one PNG directory per relaxation page (relax.py)
    extra_dirs = extra_video_dirs(out)                   # one PNG directory per extra diagnostic movie (viz_extra.py)
    for d in (out, png_dir, snap_dir, cfg.cache_dir):
        os.makedirs(d, exist_ok=True)
    if restart_from:
        restart_from = os.path.abspath(restart_from)
        if not os.path.isfile(restart_from):
            raise FileNotFoundError(f"restart snapshot not found: {restart_from}")
        cleared = (0, 0)
    else:
        cleared = _clear_previous_outputs(png_dir, snap_dir)
    log_fh = open(os.path.join(out, "run.log"), "a" if restart_from else "w", encoding="utf-8")
    orig = sys.stdout
    sys.stdout = _Tee(orig, log_fh)
    t_wall0 = time.time()
    writer = None
    try:
        if any(cleared):
            print(f"[3D] Fresh run under an existing name: deleted {cleared[0]} old PNG frame(s) and "
                  f"{cleared[1]} old snapshot(s) in {out}")
        for m in cont_msgs:
            print("[3D] " + m)
        # free what an earlier run in this Python process (e.g. a Spyder console) still holds: the traceback of a
        # stopped run with its GPU arrays, CuPy's cached GPU / pinned memory, unreachable objects
        print(release_memory())
        xp, on_gpu, backend_desc = get_backend(cfg.use_gpu)
        print(f"[3D] {cfg.run_name}: Teff={cfg.teff:.0f} K, log g={cfg.logg:.2f}, [M/H]={cfg.m_h:+.2f}; grid {cfg.nx}x{cfg.ny}x{cfg.nz}; {backend_desc}")
        abund = build_abundances(m_h=cfg.m_h, alpha_m=cfg.alpha_m, c_m=cfg.c_m, o_m=cfg.o_m,
                                 c12_c13=cfg.c12_c13, o16_o18=cfg.o16_o18, solar_mixture=cfg.solar_abundances)
        print(f"[3D] Solar reference abundances: {abund.solar_label} ('{cfg.solar_abundances}')")
        eos_solver = EOSSolver(abund)
        # 1D reference model -> automatic box, grid, layers and run times (scaling.py) -> table ranges -> tables
        ref, spec, ref_states = build_reference_model(cfg, abund, eos_solver, on_gpu, cfg.cache_dir)
        cfg_user = cfg
        cfg, scale = resolve_setup(cfg_user, ref)
        if choose_model_type(cfg_user, scale) == "star-in-box":
            if cfg_user.model_type == "auto":
                print(f"[3D] H_p = {scale['Hp_cm'] / ref.R1:.3f} R1 at the surface: the star is too extended for a "
                      "box-in-a-star model -> star-in-a-box (global) model (model_type = 'auto')")
            if cfg_user.match_teff:
                print("[3D] match_teff is not used by the star-in-a-box model: " + (
                    "without s_bottom its core entropy is already adjusted until the star radiates its luminosity"
                    if cfg_user.s_bottom is None else "s_bottom fixes the core entropy (s_bottom = None adjusts it)"))
            from .run_global import run_global
            return run_global(cfg_user, ref, spec, ref_states, abund, eos_solver, xp, on_gpu, backend_desc, out,
                              png_dir, snap_dir, restart_from, t_wall0, _next_frame_index(png_dir))
        if cfg.relax_frame_stride > 0:
            for p, rdir in relax_dirs.items():
                if cfg.plot_on(f"relax{p}"):
                    os.makedirs(rdir, exist_ok=True)
        if cfg.extra_movies_stride > 0:
            for key, _, _ in EXTRA_VIDEOS:
                if cfg.plot_on(key):
                    os.makedirs(extra_dirs[key], exist_ok=True)
        sint = scale["internal"]
        print(f"[3D] Surface scale height H_p = {scale['Hp_cm'] / 1e5:.4g} km ({scale['f_L']:.4g} x the Sun), "
              f"dynamical time H_p/sqrt(P/rho) = {scale['t_u_s']:.4g} s ({scale['f_t']:.4g} x the Sun), "
              f"R1 = {ref.R1 / 6.957e10:.4g} Rsun = {ref.R1 / scale['Hp_cm']:.4g} H_p")
        if scale["auto"]:
            print(f"[3D] Automatic (scaled from the Sun): {', '.join(scale['auto'])}")
        for wmsg in scale["warnings"]:
            print("[3D] " + wmsg)

        mass_g = cfg.mass_msun * M_SUN
        R1 = ref.R1
        g_of_z = lambda z: G_GRAV * mass_g / (R1 + z) ** 2
        z_ext, T_ext, P_ext = _adiabatic_extension(ref, eos_solver, g_of_z, 1.1 * cfg.z_bottom, dz_step=sint["ext_step"])
        rho_ext = np.array([s.rho for s in eos_solver.solve_batch(T_ext, P_ext, with_thermo=False, raise_on_fail=False)])
        cfg, len_msg = convective_run_length(cfg, cfg_user, scale,
                                             turnover_time_estimate(ref, z_ext, rho_ext, cfg.z_bottom))
        if len_msg:
            print("[3D] " + len_msg)
        _, T_up, P_up, rho_up = top_extension(ref, g_of_z, cfg.z_top)      # isothermal layers above the 1D model
        ranges = table_ranges(cfg, np.concatenate([ref.T, T_ext, T_up]), np.concatenate([ref.P_gas, P_ext, P_up]),
                              np.concatenate([ref.rho, rho_ext, rho_up]))

        def _opacities(rg):
            return build_binned_opacities(cfg, abund, eos_solver, xp, on_gpu, cfg.cache_dir, ref=ref, spec=spec,
                                          states=ref_states, opacity_logT=rg["opacity_logT"],
                                          opacity_logP=rg["opacity_logP"], planck_logT=rg["planck_logT"])
        opa, ref = _opacities(ranges)
        if cfg.s_bottom is None:
            # the starting model below the 1D model is its mixing-length continuation (hotter at depth than the
            # adiabat above when convection is inefficient - giants: nabla - nabla_ad up to ~0.6): size the tables
            # for it too (until 2026-12-21 only for the adiabatic continuation)
            from sphera.convection_hse import resolve_alpha_mlt as _ram
            _a = _ram(cfg.alpha_mlt, cfg.teff, cfg.logg, cfg.m_h)[0] if cfg.bottom_mlt_alpha is None \
                else float(cfg.bottom_mlt_alpha)
            from .initial import mlt_extension
            _, T_m, P_m, _ = mlt_extension(ref, eos_solver, opa, g_of_z, 1.1 * cfg.z_bottom, alpha_mlt=_a)
            rho_m = np.array([s_.rho for s_ in eos_solver.solve_batch(T_m, P_m, with_thermo=False,
                                                                       raise_on_fail=False)])
            ranges2 = table_ranges(cfg, np.concatenate([ref.T, T_ext, T_up, T_m]),
                                   np.concatenate([ref.P_gas, P_ext, P_up, P_m]),
                                   np.concatenate([ref.rho, rho_ext, rho_up, rho_m]))
            if any(tuple(ranges2[k]) != tuple(ranges[k]) for k in ("opacity_logT", "opacity_logP", "planck_logT")):
                opa, ref = _opacities(ranges2)
            ranges = ranges2
        mono_opa = None                                       # SPHERA's opacities at the wavelengths of that figure
        if cfg.extra_movies_stride > 0 and (cfg.plot_on("multi_wavelength") or cfg.plot_on("spectral_line")):
            from .mono_opacity import build_mono_opacities
            try:
                mono_opa = build_mono_opacities(cfg, abund, eos_solver, xp, on_gpu, cfg.cache_dir, opa.lT, opa.lP,
                                                spec=spec)
            except Exception as exc:                          # one figure must not stop the run
                print(f"[3D] WARNING: no band opacities ({type(exc).__name__}: {exc}); the multi_wavelength figure is "
                      "left out, and spectral_line takes its continuum from the most transparent opacity bin")
        eos_tab = build_eos_table(abund, cache_dir=cfg.cache_dir, **ranges["eos"])
        print(f"[3D] {opa.n_bin} opacity bins, wavelengths per bin {opa.info.get('wavelengths_per_bin')}; "
              f"tables: opacity log T {ranges['opacity_logT'][0]:.2f}..{ranges['opacity_logT'][1]:.2f}, "
              f"log P {ranges['opacity_logP'][0]:.2f}..{ranges['opacity_logP'][1]:.2f}")

        z_top = cfg.z_top                                     # log tau_Ross ~ -8 of the (extended) 1D model
        t_unit_s, t_unit = ((60.0, "min") if cfg.t_end <= 3 * 3600.0 else (3600.0, "h") if cfg.t_end <= 3 * 86400.0
                            else (86400.0, "d"))
        z, dz = make_z_grid(cfg, z_top)                       # stretched: fine at the surface, coarse at depth
        dx, dy = cfg.Lx / cfg.nx, cfg.Ly / cfg.ny
        x = (np.arange(cfg.nx) + 0.5) * dx
        y = (np.arange(cfg.ny) + 0.5) * dy
        k_surf = int(np.argmin(np.abs(z)))

        # below the 1D model (log tau_Ross = 2): its mixing-length continuation down to the box bottom, whose entropy
        # there is the default inflow entropy (an adiabat started at log tau 2 misses the superadiabatic layers below)
        from sphera.convection_hse import resolve_alpha_mlt
        alpha_1d, alpha_src = resolve_alpha_mlt(cfg.alpha_mlt, cfg.teff, cfg.logg, cfg.m_h)
        print(f"[3D] 1D reference model: mixing length alpha = {alpha_1d:.3f} ({alpha_src})")
        alpha_b = alpha_1d if cfg.bottom_mlt_alpha is None else float(cfg.bottom_mlt_alpha)
        init = build_initial_stratification(ref, eos_solver, eos_tab, z, dz, g_of_z, s_bottom=cfg.s_bottom,
                                            ext_step=sint["ext_step"], mlt_opa=opa, alpha_mlt=alpha_b)
        T_lo, T_hi = 10.0 ** float(opa.lT[0]), 10.0 ** float(opa.lT[-1])
        if not (T_lo <= float(np.max(init["T_target"])) <= T_hi):
            print(f"[3D] WARNING: the mixing-length continuation reaches T = {np.max(init['T_target']):.0f} K, outside "
                  f"the opacity table ({T_lo:.0f}-{T_hi:.0f} K); its opacities are clamped at the table edge")
        s_used = float(cfg.s_bottom) if cfg.s_bottom is not None else init["s_1d"]
        s_note = (f"mixing-length continuation of the 1D model below log tau_Ross = 2 (alpha = {alpha_b:.3g}, "
                  f"nabla - nabla_ad up to {init['mlt_sup_max']:.3f}): s = {init['s_1d']:.5e} erg/g/K; an adiabat "
                  f"started at the 1D model's bottom would give {init['s_1d_adiabatic']:.5e}")
        if cfg.s_bottom is None:
            print(f"[3D] Bottom entropy: {s_note} (set s_bottom to choose another value)")
        else:
            print(f"[3D] Bottom entropy set: s_bottom = {s_used:.5e} erg/g/K, {100 * (s_used / init['s_1d'] - 1):+.2f}% "
                  f"vs the 1D model's {s_note}")
        eos_dev = eos_tab.to_device(xp)
        opa_dev = opa.to_device(xp)
        hydro = Hydro3D(xp, eos_dev, cfg.nx, cfg.ny, cfg.nz, dx, dy, dz, z, R1, mass_g, init["e_in"],
                        init["P"][:NG], cfg.cfl, cfg.radial_damping_time, bottom=cfg.bottom_boundary,
                        e_relax=None if "adiabat_lrho" in init else init["e"][NG:],
                        relax_depth=cfg.bottom_relax_depth, relax_time=cfg.bottom_relax_time,
                        adiabat=(init["adiabat_lrho"], init["adiabat_e"]) if "adiabat_lrho" in init else None,
                        scheme=cfg.hydro_scheme)
        print("[3D] Hydrodynamics: " + ("WENO5-Z reconstruction + HLLC-LM fluxes + SSP-RK3 (hydro_scheme = 'weno5')"
                                        if cfg.hydro_scheme == "weno5" else
                                        "MUSCL-Hancock + HLLC (hydro_scheme = 'muscl')"))
        rt = RadiativeTransfer3D(xp, cfg.nx, cfg.ny, cfg.nz, dx, dy, z, cfg.n_mu, cfg.n_phi,
                                 geometry=cfg.rt_geometry, R1=R1, n_tangent=cfg.n_tangent,
                                 precision=cfg.rt_precision, dz=dz)
        geo_note = ""
        if cfg.rt_geometry_auto:
            geo_note = (f" (rt_geometry = 'auto': log g {'>=' if cfg.rt_geometry == 'plane-parallel' else '<'} "
                        f"{RT_GEOMETRY_AUTO_LOGG:.1f})")
        if cfg.rt_geometry == "spherical":
            rays = rt._sph.rays
            print(f"[3D] Spherical radiative transfer{geo_note}: {rays['n_core_nodes']} core + "
                  f"{len(rays['tangent_levels'])} tangent impact parameters x {cfg.n_phi} azimuths = "
                  f"{rt._sph.n_fam} ray families; at the top core rays reach down to mu = "
                  f"{np.sqrt(max(1 - ((R1 + z[0]) / (R1 + z[-1])) ** 2, 0)):.3f}")
        else:
            print(f"[3D] Plane-parallel radiative transfer{geo_note}: {cfg.n_mu} inclinations x {cfg.n_phi} azimuths")
        if cfg.rt_ray_sampling == "lookup":
            rt.set_ray_tables(opa_dev, cfg.rt_substeps)
            print(f"[3D] Opacity and emission on the rays: table lookups at the interpolated T, P, rho, up to "
                  f"{cfg.rt_substeps} sub-steps between two levels (rt_ray_sampling = 'lookup')")
        else:
            print("[3D] Opacity and emission on the rays: interpolated linearly between the columns (rt_ray_sampling = "
                  "'linear', the scheme until 2026-12-22: Teff too low, most in giants and on coarse grids)")
        if on_gpu:
            print("[3D] Radiative transfer in " + ("single precision (32 bit; rt_precision = 'single')" if rt.single else
                                                   "double precision (64 bit; rt_precision = 'double')"))
        dz_d = xp.asarray(dz)[:, None, None]
        use_numba = (not on_gpu) and hydro.use_cpu_kernels and rt.use_cpu_kernels
        if not on_gpu:
            from .cpu_numba import cpu_threads_line
            print(cpu_threads_line(hydro.use_cpu_kernels, rt.use_cpu_kernels))
        rad_cpu = None
        if use_numba:                                    # chi, S, lambda in arrays kept between steps
            from .cpu_numba import RadiationCPU, step_diagnostics
            rad_cpu = RadiationCPU(opa_dev, eos_dev, dz, dx, dy)
        from .rad_update import RadiativeUpdate
        rad_upd = RadiativeUpdate(xp, hydro, use_numba, cfg.rad_energy_conserving)
        if not cfg.rad_energy_conserving:
            print("[3D] Radiative heating: Q / (1 + dt lambda) (rad_energy_conserving = False: the flow heating is "
                  "not in the implicit step; a steady state then radiates more than the flow supplies where dt lambda > 1)")

        # Teff matching (teff_match.py): corrections of the bottom entropy, also those of the session continued here
        matcher = TeffMatcher(cfg.teff, cfg.match_teff_tol, s_used)
        match_on = bool(cfg.match_teff)
        if match_on and "adiabat_lrho" not in init:
            raise ValueError("match_teff = True needs an EOS table with entropies (delete the old eos3d_*.npz in the cache "
                             "folder)")
        match_new = False                                # switched on for a run that was made without it

        hist = {"t": [], "teff": [], "vrms": [], "vz_rms_surf": [], "mass": []}
        t, step = 0.0, 0
        step0 = 0                                        # steps before this session (restart)
        if restart_from:
            with np.load(restart_from, allow_pickle=False) as sn:
                grid_diff = check_grid(sn, z, x)
                if grid_diff and cont_msgs and "params" not in sn.files:
                    raise ValueError("continue_run = True, but the snapshot's grid is not that of the current parameters "
                                     f"({grid_diff}): some parameter differs (e.g. mass, composition, box size). Nothing "
                                     "was deleted; set it back, choose another run_name or set continue_run = False")
                if grid_diff:
                    print(f"[3D] WARNING: the snapshot's grid is not the current one: {grid_diff}")
                hydro.set_state(*(xp.asarray(sn[k]) for k in ("rho", "vx", "vy", "vz", "e")))
                t, step = float(sn["t"]), int(sn["step"])
                hist = json.loads(str(sn["hist"]))
                old = json.loads(str(sn["params"])) if "params" in sn.files else {}
                match_new = match_on and not old.get("match_teff", False)
                if "teff_match" in sn.files:    # the corrected bottom entropy, unless s_bottom was changed by hand
                    if old.get("s_bottom") == cfg_user.s_bottom:
                        matcher.load(str(sn["teff_match"]))
                        if matcher.steps:
                            s_used = matcher.s
                            hydro.set_adiabat(*adiabat_e_of_rho(eos_tab, s_used))
                            print(f"[3D] Bottom entropy of the snapshot: s = {s_used:.5e} erg/g/K, after "
                                  f"{len(matcher.steps)} correction(s) of the Teff matching")
                    if match_new:
                        matcher.gave_up = False
                if hydro.bottom == "open":      # the held bottom pressures (rescaled at every re-centring)
                    if "P_bot" in sn.files:
                        hydro.set_P_bot(np.asarray(sn["P_bot"], dtype=np.float64))
                    elif "rx_treset" in sn.files and np.isfinite(float(sn["rx_treset"])):
                        # older snapshot taken after a re-centring: P_bot is not saved, the starting value belongs
                        # to the unshifted column; rebuild it from the snapshot's bottom layers
                        hydro.rebase_P_bot(z)
                        print("[3D] The restart snapshot has no saved bottom pressure (P_bot) and was taken after a "
                              "re-centring: P_bot rebuilt from its bottom layers")
            print(f"[3D] Restarted from {restart_from} at t = {t:.1f} s (step {step})")
            step0 = step
        else:
            sl = slice(NG, None)
            shape3 = (cfg.nz, cfg.nx, cfg.ny)
            rho0 = np.broadcast_to(init["rho"][sl][:, None, None], shape3)
            e0 = np.broadcast_to(init["e"][sl][:, None, None], shape3)
            v_lim = seed_velocity_limit(cfg.teff, init["rho"][sl])      # no faster than the star's convection
            vz0 = velocity_seed(cfg.nx, cfg.ny, cfg.nz, z, cfg.perturbation_kms * 1e5, cfg.seed,
                                z_full=sint["seed_z_full"], z_zero=sint["seed_z_zero"], v_max=v_lim)
            v_surf = float(np.interp(0.0, z, v_lim)) / 1e5
            if float(v_lim[0]) / 1e5 < cfg.perturbation_kms:
                print(f"[3D] Starting velocities: rms {min(cfg.perturbation_kms, v_surf):.3g} km/s near the surface, "
                      f"{float(v_lim[0]) / 1e5:.3g} km/s at the bottom (perturbation_kms = {cfg.perturbation_kms:g}, "
                      "limited to the speed of the star's convection)")
            zeros = np.zeros(shape3)
            hydro.set_state(xp.asarray(rho0), xp.asarray(zeros), xp.asarray(zeros), xp.asarray(vz0), xp.asarray(e0))
            Hp = scale["Hp_cm"]
            print(f"[3D] Box {cfg.Lx / MM:.4g} x {cfg.Ly / MM:.4g} x {(z_top - cfg.z_bottom) / MM:.4g} Mm "
                  f"= {cfg.Lx / Hp:.1f} x {cfg.Ly / Hp:.1f} x {(z_top - cfg.z_bottom) / Hp:.1f} H_p "
                  f"(z = {cfg.z_bottom / MM:.4g} .. {z_top / MM:.4g} Mm, dx = {dx / 1e5:.3g} km, "
                  f"dz = {dz.min() / 1e5:.3g}-{dz.max() / 1e5:.3g} km); "
                  f"T = {init['T'][NG]:.0f} K at the bottom, {init['T'][-1]:.0f} K at the top")
            n_fr = (f"{int(cfg.n_frames)} frames (t = 0 to the end, one every {cfg.png_every:.4g} s)"
                    if cfg.n_frames is not None else f"a frame every {cfg.png_every:.4g} s")
            if cfg.run_until_relaxed:
                n_fr = f"a frame every {cfg.png_every:.4g} s" + (f" (the spacing of {int(cfg.n_frames)} frames over the "
                                                                 f"automatic run length)" if cfg.n_frames else "")
                print(f"[3D] Run until relaxed (run_until_relaxed = True; t_end and run_time_factor are not used): "
                      f"at most {cfg.t_end:.4g} s = {cfg.relax_max_time_factor:g} x the automatic run length "
                      f"{scale['t_run']:.4g} s; {n_fr}, " + f"snapshots {cfg.snapshots_per_turnover:g} per convective turnover")
            else:
                print(f"[3D] Run time {cfg.t_end:.4g} s = {cfg.t_end / t_unit_s:.4g} {t_unit}, {n_fr}, "
                      + f"snapshots {cfg.snapshots_per_turnover:g} per convective turnover")

        g_top = g_of_z(z[-1])
        # Teff from the mean emergent flux: plane-parallel RT has no geometric dilution (F is constant above the
        # photosphere); spherical RT gives the flux at the top cell centres, R1 + z[-1], diluted as r^-2 from R1
        r_top_over_R1 = (R1 + float(z[-1])) / R1 if cfg.rt_geometry == "spherical" else 1.0
        mass0 = float(xp.sum(hydro.rho[hydro.interior] * dz_d))
        if restart_from and hist.get("mass"):            # the reference mass of the original start, not the restart's
            mass0 /= float(hist["mass"][-1])
        t_tol = 1.0e-9 * max(1.0, cfg.t_end)            # relative time tolerance (large t in giants)
        # frame k is due at t = k * png_every (with n_frames the last one, k = n_frames - 1, is drawn at the end)
        k_png = 0 if t <= t_tol else math.floor(t / cfg.png_every + 1e-9) + 1
        next_png = k_png * cfg.png_every
        frame = _next_frame_index(png_dir)
        t_print = time.time()
        writer = FrameWriter(cfg.frame_workers,           # PNG frames are drawn in background processes
                             videos=video_streams(cfg, out, relax_pages=3, extra=cfg.extra_movies_stride > 0))
        if writer.background:
            print(f"[3D] Drawing PNG frames in {writer.workers} background process(es)")

        def run_subtitle():
            return input_summary(cfg, "box-in-star", s_bottom=s_used, s_source="matched to Teff" if matcher.steps else
                                 "set" if cfg.s_bottom is not None else "1D + MLT")

        frame_subtitle = run_subtitle()
        # relaxation diagnostics (relax.py): samples, criteria, pages, report; run_until_relaxed stops on them
        from .relax import BoxSampler, RelaxTracker, render_relax_page
        relax_mode = bool(cfg.run_until_relaxed)
        relax_stop = False
        # flux test range (and the deep entropy): closed bottom above the bottom heating layer (energy enters there as
        # a source, not as a flux); open bottom (no heating layer) above the 3 cells next to the boundary, the first
        # whose WENO5 stencil no longer reaches the ghosts (their window-mean total flux deviates: 64^3 Sun 0.37,
        # 1.04, 0.94 x F_top in cells 0-2, within 3% above). Until 2026-12-21 the open bottom also skipped the
        # heating-layer depth, the bottom ~20% of the convection zone
        if cfg.bottom_boundary == "open":
            k_eval0 = min(3, cfg.nz - 2)
        else:
            k_eval0 = min(int(np.searchsorted(z, cfg.z_bottom + cfg.bottom_relax_depth)) + 2, cfg.nz - 2)
        tracker = RelaxTracker("box-in-star", cfg, depth=-cfg.z_bottom, sample_every=scale["t_run"] / cfg.relax_samples,
                               z=z, k_eval0=k_eval0)
        sampler = BoxSampler(xp, opa_dev, opa, eos_tab, ref, z, dz, g_of_z(z[-1]), k_surf, k_eval0, mass0,
                             R1=R1 if cfg.rt_geometry == "spherical" else None)
        if restart_from:
            with np.load(restart_from, allow_pickle=False) as sn:
                if not tracker.load(sn):
                    tracker.next_sample = t
                    print("[3D] The restart snapshot has no relaxation history: relaxation sampling starts now")
            if match_new and tracker.averaging:          # relaxed without matching: Teff is tested first
                tracker.leave_averaging()
        # restart snapshots: snapshots_per_turnover per convective turnover (at the multiples of 1 / snapshots_per_turnover
        # of the integrated turnover number N, so their spacing in time follows the turnover time)
        k_snap = tracker.next_snapshot_mark(cfg.snapshots_per_turnover)
        # re-centring of the box on the photosphere (mean height of tau_Ross = 1 from the relaxation samples)
        recenter_on = bool(cfg.recenter_photosphere)
        recenter_every = float(cfg.recenter_every) if cfg.recenter_every is not None else scale["t_run"] / 12.0
        recenter_tol_cm = float(cfg.recenter_tol) * scale["Hp_cm"]
        # (checking more often during the first turnover was tried: it chased the start-up transient - the photosphere
        # first sinks while the atmosphere cools, then rises - with four shifts of -94 / +145 / +123 / +85 km and box
        # mass changes of +12 / -17 / -15 / -11% in the 64^3 Sun, instead of one -226 km shift at 20 min)
        next_recenter = t + recenter_every
        if recenter_on:                                  # tested instead of re-centring during the averaging phase
            tracker.avg_z_tol = recenter_tol_cm
        recenter_events = []
        if cfg.bottom_boundary == "open":
            print("[3D] Open bottom: inflows on the adiabat, total pressure held at P_bot (the column mass), zero net "
                  "mass flux; no bottom heating layer" + ("; re-centring on the photosphere also rescales P_bot"
                                                         if recenter_on else ""))
        if recenter_on:
            print(f"[3D] Re-centring on the photosphere: every {recenter_every:.4g} s the mean height of the "
                  f"tau_Ross = 1 surface is checked; the box is shifted when it is more than {cfg.recenter_tol:g} H_p "
                  f"({recenter_tol_cm / 1e5:.4g} km) from z = 0")
        print(f"[3D] Relaxation: sampled every {tracker.sample_every:.4g} s; test window the last "
              f"{cfg.relax_window_turnovers:g} convective turnovers (depth / v_z,rms below the surface) after the "
              f"first {cfg.relax_skip_turnovers:g}" + ("; the run stops when all criteria are met"
                                                       + tracker.average_note() if relax_mode else
                                                       "; report at the end"))

        if match_on:
            print(f"[3D] Teff matching: the bottom entropy is corrected until the mean Teff over the test window is within "
                  f"{cfg.match_teff_tol:g} K of {cfg.teff:.0f} K (match_teff; each correction starts the test window again)")
        match_step = None                                # correction due after this step: (new s, k)

        # temperature range covered by both the EOS and the opacity tables; radiative floor/ceiling 12% inside it
        T_tab_lo = max(10.0 ** ranges["eos"]["logT_range"][0], 10.0 ** ranges["opacity_logT"][0])
        T_tab_hi = min(10.0 ** ranges["eos"]["logT_range"][1], 10.0 ** ranges["opacity_logT"][1])
        T_floor, T_ceil = T_tab_lo * 10.0 ** 0.05, T_tab_hi / 10.0 ** 0.05
        n_cells = cfg.nx * cfg.ny * cfg.nz
        edge_warned = False
        hydro.set_temperature_floor(eos_tab.lrho, eos_tab.e_at_temperature(T_floor))   # hard floor at T_floor
        floor_added = xp.zeros(())                       # energy added by the floor in the last step [erg/cm^2]
        E_floor_total = 0.0                              # [erg]
        E_rad_total = 0.0                                # radiated through the top [erg]

        from .viz_extra import (
            clv_1d_reference,
            extra_axis_limits,
            extract_extra_frame_data,
            isotherm_levels_from_T,
            phase_bounds_from_ref,
            render_convection_budget_frame,
            render_cutaway_frame,
            render_granule_census_frame,
            render_hovmoller_frame,
            render_isotherms_3d_frame,
            render_limb_darkening_frame,
            render_mlt_thermo_frame,
            render_multi_wavelength_frame,
            render_phase_frame,
            render_plume_3d_frame,
            render_power_spectrum_frame,
            render_radiative_engine_frame,
            render_shocks_vorticity_frame,
            render_spectral_line_frame,
            render_tomography_frame,
            render_waves_stability_frame,
        )
        extra_enabled = {key for key, _, _ in EXTRA_VIDEOS if cfg.plot_on(key)} if cfg.extra_movies_stride > 0 else set()
        tslice_on = "temperature_slice" in extra_enabled                # drawn from the data of the main frame
        extra_enabled.discard("temperature_slice")
        lt_grid_ph, T_bins_ph, ref_lt_ph, ref_T_ph = phase_bounds_from_ref(ref)
        extra_xlims = extra_axis_limits(scale["Hp_cm"], scale["t_u_s"], cfg.logg, convection_speed_ratio(ref))
        extra_xlims["iso_T_levels"] = isotherm_levels_from_T(init["T"][NG:])
        g_z_host = np.asarray(g_of_z(z), dtype=np.float64)
        ref_clv = clv_1d_reference(ref, opa, substeps=cfg.rt_substeps if cfg.rt_ray_sampling == "lookup" else 0) if "limb_darkening" in extra_enabled else None

        def submit_frame(prims, chi, S, Q, t_now):
            nonlocal frame
            rho_, vx_, vz_ = prims[0], prims[1], prims[3]
            want_frame = cfg.plot_on("frames")                         # cfg.plots: which plots are drawn
            relax_pages = [p for p in range(1, tracker.n_pages + 1) if cfg.plot_on(f"relax{p}")]
            want_relax = (bool(relax_pages) and cfg.relax_frame_stride > 0
                          and frame % cfg.relax_frame_stride == 0 and bool(tracker.t))
            want_extra = (bool(extra_enabled) and frame % cfg.extra_movies_stride == 0)
            want_tslice = tslice_on and frame % cfg.extra_movies_stride == 0
            if not (want_frame or want_tslice or want_relax or want_extra):
                frame += 1
                return
            tau_top_f = (chi[:, -1] * prims[5][-1] / (rho_[-1] * g_top)) if (want_frame or want_extra) else None
            need_I = want_frame or bool(extra_enabled & {"cutaway3d", "limb_darkening", "power_spectrum",
                                                         "granule_census"})
            I_top = to_numpy(rt.vertical_intensity(chi, S, tau_top_f, gas=(prims[6], prims[5], rho_))) if need_I else None
            hist_now = {k: np.array(v, dtype=np.float64) for k, v in hist.items()}   # copy for the worker
            hist_now["avg_window"] = tracker.averaging_window()
            # copies: frames are pickled for the drawing processes later, and on the CPU the primitive arrays
            # are reused by the next step
            cpy = lambda a: np.array(to_numpy(a), dtype=np.float64)   # noqa: E731
            T_xz = cpy(prims[6][:, :, 0]) if (want_frame or want_tslice) else None
            if want_extra:
                extra = extract_extra_frame_data(
                    xp, sampler, prims, chi, S, I_top,
                    lt_grid_ph, T_bins_ph, ref_lt_ph, ref_T_ph,
                    enabled=extra_enabled, Q_rad=Q, eos_tab=eos_tab, tau_top=tau_top_f,
                    z=z, dx=dx, dy=dy, ref_clv=ref_clv, k_surf=k_surf, need_tau_xz=want_frame,
                    mu_curv=math.sqrt(10.0 * scale["Hp_cm"] / R1),
                    ray=None if rt.ray is None else rt.ray.set_state(prims[6], prims[5], rho_, chi, tau_top_f),
                    axis_limits=extra_xlims,
                    g_z=g_z_host,
                    dz=dz,
                    teff_in=cfg.teff,
                    F_top_r1=(5.670374419e-5 * float(hist_now["teff"][-1]) ** 4) if len(hist_now["teff"]) else None,
                    mono_opa=mono_opa,
                )
                tau_xz = extra["tau_xz"]
            elif not want_frame:
                extra = tau_xz = None
            else:
                extra = None
                # calibrated Rosseland optical depth on the y = 0 slice (BoxSampler.log_tau_3d)
                tau_xz = 10.0 ** cpy(sampler.log_tau_3d(rho_[:, :, :1], prims[6][:, :, :1], prims[5][:, :, :1],
                                                        chi[:, :, :, :1], S[:, :, :, :1])[:, :, 0])
            run_title = f"SPHERA-3D {cfg.run_name}"
            teff_now = float(hist_now["teff"][-1]) if len(hist_now["teff"]) else float("nan")
            x_m, y_m, z_m = x / MM, y / MM, z / MM
            if want_frame:
                writer.submit(os.path.join(png_dir, f"frame_{frame:05d}.png"), t_now, x_m, y_m, z_m, I_top,
                              T_xz, cpy(vx_[:, :, 0]), cpy(vz_[:, :, 0]),
                              cpy(vz_[k_surf]), z[k_surf] / MM, hist_now, cfg.teff, run_title,
                              cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, subtitle=frame_subtitle,
                              tau_xz=tau_xz, show_arrows=cfg.show_velocity_arrows)
            if want_tslice:
                writer.submit_with(render_temperature_slice_frame,
                                   os.path.join(extra_dirs["temperature_slice"], f"tslice_{frame:05d}.png"),
                                   x_m, z_m, T_xz, cfg.frame_width, cfg.frame_height)
            if want_relax:
                d = tracker.page_data()
                for p in relax_pages:
                    writer.submit_with(render_relax_page, os.path.join(relax_dirs[p], f"relax{p}_{frame:05d}.png"),
                                       p, d, t_now, run_title, cfg.frame_width, cfg.frame_height,
                                       t_unit_s, t_unit, subtitle=frame_subtitle)
            if extra is not None:
                if cfg.plot_on("tomography"):
                    writer.submit_with(render_tomography_frame,
                                       os.path.join(extra_dirs["tomography"], f"tomo_{frame:05d}.png"),
                                       t_now, x_m, y_m, extra["tomo"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("cutaway3d"):
                    writer.submit_with(render_cutaway_frame,
                                       os.path.join(extra_dirs["cutaway3d"], f"cube_{frame:05d}.png"),
                                       t_now, x_m, y_m, z_m, extra["cube"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                hov = tracker.hovmoller_data() if cfg.plot_on("hovmoller") else None
                if hov is not None:
                    writer.submit_with(render_hovmoller_frame,
                                       os.path.join(extra_dirs["hovmoller"], f"hov_{frame:05d}.png"),
                                       t_now, z_m, hov, teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("T_tau_phase") and "phase" in extra:
                    writer.submit_with(render_phase_frame,
                                       os.path.join(extra_dirs["T_tau_phase"], f"phase_{frame:05d}.png"),
                                       t_now, extra["phase"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("limb_darkening") and "limb_darkening" in extra:
                    writer.submit_with(render_limb_darkening_frame,
                                       os.path.join(extra_dirs["limb_darkening"], f"clv_{frame:05d}.png"),
                                       t_now, x_m, y_m, extra["limb_darkening"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("shocks_vorticity") and "shocks_vorticity" in extra:
                    writer.submit_with(render_shocks_vorticity_frame,
                                       os.path.join(extra_dirs["shocks_vorticity"], f"shk_{frame:05d}.png"),
                                       t_now, x_m, y_m, z_m, extra["shocks_vorticity"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("power_spectrum") and "power_spectrum" in extra:
                    writer.submit_with(render_power_spectrum_frame,
                                       os.path.join(extra_dirs["power_spectrum"], f"pwr_{frame:05d}.png"),
                                       t_now, z_m, extra["power_spectrum"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("radiative_engine") and "radiative_engine" in extra:
                    writer.submit_with(render_radiative_engine_frame,
                                       os.path.join(extra_dirs["radiative_engine"], f"rad_{frame:05d}.png"),
                                       t_now, x_m, y_m, z_m, extra["radiative_engine"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("convection_budget") and "convection_budget" in extra:
                    writer.submit_with(render_convection_budget_frame,
                                       os.path.join(extra_dirs["convection_budget"], f"conv_{frame:05d}.png"),
                                       t_now, x_m, y_m, z_m, extra["convection_budget"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("spectral_line") and "spectral_line" in extra:
                    writer.submit_with(render_spectral_line_frame,
                                       os.path.join(extra_dirs["spectral_line"], f"spec_{frame:05d}.png"),
                                       t_now, x_m, y_m, extra["spectral_line"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("plume_3d") and "plume_3d" in extra:
                    writer.submit_with(render_plume_3d_frame,
                                       os.path.join(extra_dirs["plume_3d"], f"plume_{frame:05d}.png"),
                                       t_now, x_m, y_m, z_m, extra["plume_3d"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("isotherms_3d") and "isotherms_3d" in extra:
                    writer.submit_with(render_isotherms_3d_frame,
                                       os.path.join(extra_dirs["isotherms_3d"], f"iso_{frame:05d}.png"),
                                       t_now, x_m, y_m, z_m, extra["isotherms_3d"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("waves_stability") and "waves_stability" in extra:
                    writer.submit_with(render_waves_stability_frame,
                                       os.path.join(extra_dirs["waves_stability"], f"waves_{frame:05d}.png"),
                                       t_now, x_m, z_m, extra["waves_stability"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("granule_census") and "granule_census" in extra:
                    writer.submit_with(render_granule_census_frame,
                                       os.path.join(extra_dirs["granule_census"], f"gran_{frame:05d}.png"),
                                       t_now, x_m, y_m, extra["granule_census"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("multi_wavelength") and "multi_wavelength" in extra:
                    writer.submit_with(render_multi_wavelength_frame,
                                       os.path.join(extra_dirs["multi_wavelength"], f"mwl_{frame:05d}.png"),
                                       t_now, x_m, y_m, z_m, extra["multi_wavelength"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
                if cfg.plot_on("mlt_thermo") and "mlt_thermo" in extra:
                    writer.submit_with(render_mlt_thermo_frame,
                                       os.path.join(extra_dirs["mlt_thermo"], f"mlt_{frame:05d}.png"),
                                       t_now, x_m, z_m, extra["mlt_thermo"], teff_now, cfg.teff, run_title,
                                       cfg.frame_width, cfg.frame_height, t_unit_s, t_unit, frame_subtitle)
            frame += 1

        def radiation(prims):
            rho, vx, vy, vz, e, P, T, g1 = prims
            if rad_cpu is not None:                                    # CPU cores, arrays kept between steps
                chi, S = rad_cpu.chi_S(rho, T, P)
            else:
                chi = opa_dev.kappa(xp, T, P)                          # (nbin, nz, nx, ny) kappa [cm^2/g] ...
                chi *= rho                                             # ... -> chi = rho kappa [1/cm], in place
                S = opa_dev.planck(xp, T)
            H_top = P[-1] / (rho[-1] * g_top)
            tau_top = chi[:, -1] * H_top
            Q, F, _ = rt.solve(chi, S, tau_top, want_jms=False, gas=(T, P, rho))
            if rad_cpu is not None:                                    # the same in one pass on the CPU cores
                return Q, F, rad_cpu.lam_rate(chi, S, T, rho, e), chi, S
            # local implicit factor: dQ/d(rho e) ~ -4 pi sum_b k_b dB_b/dT / (rho c_v). k_b: the part of the cell's
            # own emission that leaves it, chi esc (escape probability of the cell, -> 1/dz in opaque cells); below
            # the surface (optical depth above the cell tau_a, weight 1 - exp(-tau_a / 0.3)) at most the diffusion
            # to the neighbours, (2 / (3 chi)) (1/dx^2 + 1/dy^2 + 1/dz^2) (as the star-in-a-box model): chi esc alone
            # overestimated the relaxation rate of opaque gas by ~3 chi dz
            if on_gpu:      # one fused kernel: no (n_bin, cells) temporaries (~0.9 GB each at 240^3 x 8 bins)
                from .gpu_ops import radiative_lambda_sum
                lam_sum = radiative_lambda_sum(opa_dev, chi, S, T, dz_d, dx, dy)
            else:
                dBdT = opa_dev.dBdT(xp, T, S)            # slope of the table's interpolant (never 0 at its ends)
                dtau_c = chi * dz_d
                esc = xp.where(dtau_c > 1e-6, -xp.expm1(-dtau_c) / xp.maximum(dtau_c, 1e-300), 1.0)
                k_thin = chi * esc
                k_diff = (2.0 / 3.0) * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / dz_d ** 2) / xp.maximum(chi, 1e-300)
                tau_a = xp.flip(xp.cumsum(xp.flip(dtau_c, axis=1), axis=1), axis=1) - dtau_c    # optical depth above
                w = xp.exp(-tau_a / 0.3)
                lam_sum = xp.sum(dBdT * (w * k_thin + (1.0 - w) * xp.minimum(k_thin, k_diff)), axis=0)
                del dBdT, dtau_c, esc, k_thin, k_diff, tau_a, w
            # 1 / c_v = dT/de of the EOS table's interpolant (a forward difference vanished at its hot end)
            lam = 4.0 * math.pi * lam_sum * xp.maximum(eos_dev.dTde(xp, rho, e), 0.0) / rho
            return Q, F, lam, chi, S

        while t < cfg.t_end - 1e-9:
            prims_all = hydro.primitives(reuse=True)    # CPU kernels: arrays reused from the last step
            prims = [a[hydro.interior] for a in prims_all]
            Q, F, lam, chi, S = radiation(prims)
            # all scalars of this step (time-step limit, diagnostics of the state at time t, NaN check of the
            # previous step) in one device -> host transfer: one CPU-GPU synchronisation per step
            rho, vx, vy, vz = prims[0], prims[1], prims[2], prims[3]
            if rad_cpu is not None:                     # one pass over the cells on the CPU cores
                dm = None
                ke2, mass, n_edge, fin = step_diagnostics(rho, vx, vy, vz, prims[6], hydro.E[hydro.interior], dz,
                                                          T_tab_lo * 1.001, T_tab_hi / 1.001)
                rate, F_mean, vz2_s = float(hydro.max_rate(prims_all)), float(np.mean(F)), float(np.mean(vz[k_surf] ** 2))
                finite, fl_added = (1.0 if fin else 0.0), float(floor_added)
            else:
                dm = rho * dz_d
                scal = to_numpy(xp.stack([
                    hydro.max_rate(prims_all), xp.mean(F), xp.sum(dm * (vx * vx + vy * vy + vz * vz)), xp.sum(dm),
                    xp.mean(vz[k_surf] ** 2), xp.all(xp.isfinite(hydro.E[hydro.interior])).astype(xp.float64),
                    xp.sum((prims[6] <= T_tab_lo * 1.001) | (prims[6] >= T_tab_hi / 1.001)).astype(xp.float64),
                    floor_added]))
                rate, F_mean, ke2, mass, vz2_s, finite, n_edge, fl_added = (float(v) for v in scal)
            E_floor_total += fl_added * dx * dy
            if finite != 1.0 or not math.isfinite(rate):
                raise FloatingPointError(f"non-finite state at step {step}, t = {t:.2f} s")
            if n_edge > 0:
                if not edge_warned:
                    print(f"[3D] WARNING: {int(n_edge)} cell(s) at the edge of the EOS/opacity tables "
                          f"({T_tab_lo:.0f}-{T_tab_hi:.0f} K) at step {step}, t = {t:.4g} s")
                    edge_warned = True
                if n_edge > 1e-3 * n_cells:
                    raise FloatingPointError(
                        f"{int(n_edge)} cells ({100 * n_edge / n_cells:.2f}%) left the EOS/opacity tables "
                        f"({T_tab_lo:.0f}-{T_tab_hi:.0f} K) at step {step}, t = {t:.4g} s: the model is unstable here")
            dt = min(cfg.cfl / rate, cfg.t_end - t)
            if t < next_png <= t + dt:
                dt = max(next_png - t, 1e-6)
            if tracker.due(t):                          # relaxation sample of the state at t (before Q is reused)
                tracker.add(t, sampler.sample(prims, Q, F, chi, S,
                                              (max(F_mean, 0.0) * r_top_over_R1 ** 2 / SIGMA_SB) ** 0.25))
                if relax_mode:                          # relaxed -> averaging phase -> stop (relax.py)
                    if match_on and not tracker.averaging:   # Teff off: correct the bottom entropy first
                        match_step = matcher.check(tracker.last_eval)
                        if matcher.note:
                            print("[3D] " + matcher.note)
                    relax_stop, msg = (False, None) if match_step else tracker.check_stop(sim_time_str(t))
                    if msg:
                        print("[3D] " + msg)
            tracker.advance(dt)
            # implicit local radiative relaxation, energy-consistent (rad_update.py): the hydro step runs without
            # radiation, then each cell gets dt (Q - dt lam H) / (1 + dt lam) with H its heating by the flow in this
            # step (backward Euler on the whole internal-energy equation: a steady state radiates exactly what the
            # flow brings, Q = -H). Safety: radiation may not cool gas that is already near the coolest tabulated
            # temperature, nor heat gas near the hottest (beyond the tables the EOS/opacities are clamped and the gas
            # would run away)
            T_now = prims[6]
            Q_src = rad_upd.hydro_source(Q, lam, T_now, prims[0], prims[4], dt, T_floor, T_ceil)
            teff_inst = (max(F_mean, 0.0) * r_top_over_R1 ** 2 / SIGMA_SB) ** 0.25
            vrms = math.sqrt(ke2 / mass)
            vz_rms_s = math.sqrt(vz2_s)
            hist["t"].append(t); hist["teff"].append(teff_inst); hist["vrms"].append(vrms)
            hist["vz_rms_surf"].append(vz_rms_s); hist["mass"].append(mass / mass0)

            if t >= next_png - t_tol and next_png < cfg.t_end - t_tol:
                submit_frame(prims, chi, S, Q, t)
                k_png += 1
                next_png = k_png * cfg.png_every
            # release this step's large arrays now: otherwise they stay referenced until the next step's are
            # allocated (at 240^3 x 8 bins chi and S alone are 1.8 GB); Q and lam (one value per cell) are needed
            # after the hydro step by the energy-consistent radiative update
            del chi, S

            hydro.step(dt, Q_src)                       # zeros: radiation is added after the step (rad_update.py)
            hydro.relax_bottom(dt)
            rad_upd.apply_after_step(Q, lam, T_now, dt, T_floor, T_ceil)
            floor_added = hydro.apply_temperature_floor()
            del prims_all, prims, rho, vx, vy, vz, dm, T_now, Q_src, Q, lam
            # radiated energy = what the Cartesian box loses, the flux referred to R1 (spherical RT dilutes the top
            # flux by (R1 / r_top)^2; without the factor the floor fraction came out (r_top / R1)^2 too large)
            E_rad_total += max(F_mean, 0.0) * r_top_over_R1 ** 2 * cfg.Lx * cfg.Ly * dt
            t += dt
            step += 1

            if match_step is not None:                   # Teff matching: new bottom entropy
                (s_new, k_s), match_step = match_step, None
                ev = tracker.last_eval
                try:
                    adiabat = adiabat_e_of_rho(eos_tab, s_new)
                except ValueError as exc:
                    adiabat = None
                    matcher.give_up(str(exc))
                    print("[3D] " + matcher.note)
                if adiabat is not None:
                    m_old = float(xp.sum(hydro.rho[hydro.interior] * dz_d))
                    hydro.shift_entropy(s_new - s_used, adiabat, z, 2.0 * scale["Hp_cm"])
                    m_new = float(xp.sum(hydro.rho[hydro.interior] * dz_d))
                    mass0 *= m_new / m_old                     # mass drift excludes the change
                    sampler.mass0 *= m_new / m_old
                    tracker.reset(t, "entropy change")
                    print(f"[3D] Teff matching, correction {len(matcher.steps) + 1} at t = {sim_time_str(t)}: Teff = "
                          f"{ev['teff_mean']:.1f} +/- {ev['teff_sem']:.1f} K, {ev['teff_mean'] - cfg.teff:+.1f} K from the "
                          f"input; s_bottom {s_used:.5e} -> {s_new:.5e} erg/g/K ({100 * (s_new / s_used - 1):+.2f}%, "
                          f"{'assumed' if k_s == K_FIRST else 'measured'} d ln Teff / d ln s = {k_s:.2f}), box mass "
                          f"{100 * (m_new / m_old - 1):+.2f}%; the relaxation test window restarts now")
                    matcher.corrected(t, s_new, k_s, ev)
                    s_used = s_new
                    frame_subtitle = run_subtitle()

            if recenter_on and t >= next_recenter and not relax_stop and not tracker.averaging:
                interval = recenter_every
                next_recenter = t + interval
                tz = np.asarray(tracker.t)
                zt1 = np.asarray(tracker.scal.get("z_tau1", []), dtype=np.float64)
                sel = (tz > max(t - interval, tracker.t_reset)) & np.isfinite(zt1) if len(zt1) else []
                if len(zt1) and int(np.sum(sel)) >= 3:
                    z1 = float(np.mean(zt1[sel]))
                    if abs(z1) > recenter_tol_cm:
                        m_old = float(xp.sum(hydro.rho[hydro.interior] * dz_d))
                        hydro.recenter(z1, z, g_top)
                        m_new = float(xp.sum(hydro.rho[hydro.interior] * dz_d))
                        mass0 *= m_new / m_old                 # mass drift excludes the shift
                        sampler.mass0 *= m_new / m_old
                        tracker.reset(t)
                        recenter_events.append({"t_s": t, "shift_km": z1 / 1e5, "mass_change": m_new / m_old - 1.0})
                        print(f"[3D] Re-centred at t = {sim_time_str(t)}: the photosphere (mean tau_Ross = 1) was at "
                              f"z = {z1 / 1e5:+.1f} km = {z1 / scale['Hp_cm']:+.2f} H_p; structure shifted by "
                              f"{-z1 / 1e5:+.1f} km, box mass {100 * (m_new / m_old - 1):+.2f}%; the relaxation test "
                              "window restarts now")

            if tracker.snapshot_due(k_snap, cfg.snapshots_per_turnover) or t >= cfg.t_end - 1e-9 or relax_stop:
                p = [to_numpy(a) for a in hydro.interior_primitives()]
                snap = os.path.join(snap_dir, f"snap_{int(round(t)):07d}s.npz")
                # n_e [cm^-3] from the EOS table (for spectral synthesis codes; absent with a table built before
                # 2026-12-21)
                ne = eos_tab.electron_density(p[0], p[4])
                save_snapshot(snap, rho=p[0], vx=p[1], vy=p[2], vz=p[3], e=p[4], T=p[6], P=p[5], t=t, step=step,
                         **({} if ne is None else {"ne": ne}),
                         z=z, x=x, y=y, params=snapshot_params(cfg_user, "box-in-star"), hist=json.dumps(hist), P_bot=np.asarray(hydro.P_bot, dtype=np.float64),
                         **({"teff_match": matcher.state()} if match_on or matcher.steps else {}),
                         **tracker.state())
                k_snap = tracker.next_snapshot_mark(cfg.snapshots_per_turnover)
            if time.time() - t_print > 30.0:
                print(f"[3D] step {step:6d}  t = {sim_time_str(t)} ({100 * t / cfg.t_end:5.1f}%)  dt = {dt:6.3f} s  "
                      f"Teff = {teff_inst:7.1f} K  "
                      f"v_rms = {vrms / 1e5:5.2f} km/s  mass drift {100 * (mass / mass0 - 1):+.3f}%  "
                      f"wall {time.time() - t_wall0:7.0f} s  | relax: {tracker.progress()}")
                t_print = time.time()
            if relax_stop:
                break

        if not bool(xp.all(xp.isfinite(hydro.E[hydro.interior]))):
            raise FloatingPointError(f"non-finite state at the end of the run (step {step})")
        if (cfg.n_frames is not None and next_png >= cfg.t_end - t_tol) or relax_stop:   # last frame, at the end
            prims = [a[hydro.interior] for a in hydro.primitives()]
            Q_end, F_end, _, chi_end, S_end = radiation(prims)
            hist["t"].append(t)
            hist["teff"].append((max(float(xp.mean(F_end)), 0.0) * r_top_over_R1 ** 2 / SIGMA_SB) ** 0.25)
            dm_e = prims[0] * dz_d
            hist["vrms"].append(math.sqrt(float(xp.sum(dm_e * (prims[1] ** 2 + prims[2] ** 2 + prims[3] ** 2))
                                                / xp.sum(dm_e))))
            hist["vz_rms_surf"].append(math.sqrt(float(xp.mean(prims[3][k_surf] ** 2))))
            hist["mass"].append(float(xp.sum(dm_e)) / mass0)
            submit_frame(prims, chi_end, S_end, Q_end, t)
        E_floor_total += float(floor_added) * dx * dy
        floor_frac = E_floor_total / E_rad_total if E_rad_total > 0.0 else 0.0
        if floor_frac > 1.0e-4:
            print(f"[3D] {'WARNING: ' if floor_frac > 1.0e-2 else ''}The temperature floor ({T_floor:.0f} K) added "
                  f"{100 * floor_frac:.3g}% of the radiated energy (gas cooling below the tables, e.g. in strong "
                  "expansions near the top)" + ("; the Teff is not reliable." if floor_frac > 1.0e-2 else "."))
        # mass added by the relative density floor (cells drained below RHO_FLOOR_REL x their layer's mean), as a
        # fraction of the box mass (this session; included in the mass drift)
        rho_floor_frac = float(hydro.floor_mass_added) / mass0     # both summed over all columns
        if rho_floor_frac > 1.0e-6:
            print(f"[3D] The density floor ({RHO_FLOOR_REL:g} x the layer mean) added {rho_floor_frac:.3g} of the box "
                  "mass (cells drained by strong downflows in the thin upper layers)")
        # relaxation report: over the Teff averaging window (fixed run length) or over the averaging phase /
        # the last test window (run_until_relaxed: that window then is also the Teff averaging window of the summary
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
        teff_arr = np.asarray(hist["teff"])[sel]
        wts = np.gradient(tt)[sel] if len(tt) > 1 else np.ones(len(teff_arr))   # time weights (dt varies)
        wts = np.where(np.isfinite(teff_arr) & (wts > 0), wts, 0.0)
        if wts.sum() <= 0:
            wts = np.ones(len(teff_arr))
        teff_mean = float(np.sum(wts * teff_arr) / np.sum(wts))
        teff_std = float(np.sqrt(np.sum(wts * (teff_arr - teff_mean) ** 2) / np.sum(wts)))
        t_wait = time.time()
        writer.close()                                   # wait for the last frames before making the video
        if time.time() - t_wait > 1.0:
            print(f"[3D] Waited {time.time() - t_wait:.1f} s for the last frames to be drawn")
        t_vid = time.time()
        streamed = writer.videos.close() if writer.videos is not None else {}   # join the streamed parts
        if streamed:
            print(f"[3D] Streamed videos finished in {time.time() - t_vid:.1f} s")
        fv = lambda pre, d, name, pat: finish_video(streamed, pre, d, os.path.join(out, name),  # noqa: E731
                                                   cfg.video_fps, cfg.video_crf, pat)
        mp4 = fv("frame", png_dir, f"{cfg.run_name}.mp4", "frame_*.png") if cfg.plot_on("frames") else ""
        relax_mp4 = []                               # one video per relaxation page
        relax_used_dirs = []
        for p in range(1, tracker.n_pages + 1 if cfg.relax_frame_stride > 0 else 1):
            if not cfg.plot_on(f"relax{p}"):
                continue
            v = fv(f"relax{p}", relax_dirs[p], f"{cfg.run_name}_relax{p}.mp4", f"relax{p}_*.png")
            if v:
                relax_mp4.append(v)
                relax_used_dirs.append(relax_dirs[p])
        extra_mp4 = {}                               # additional time-evolving 3D diagnostic videos (viz_extra.py)
        for key, stem, pre in EXTRA_VIDEOS:
            if not (cfg.plot_on(key) and cfg.extra_movies_stride > 0):
                continue
            v = fv(pre, extra_dirs[key], f"{cfg.run_name}_{stem}.mp4", f"{pre}_*.png")
            if v:
                extra_mp4[key] = v
        try:                                         # MARCS / ATLAS9 files of the <3D> average
            from .export1d import export_box
            avg1d = export_box(cfg, out, snap_dir, ref, opa, abund, eos_solver, g_of_z, teff_mean, alpha_1d)
        except Exception as exc:                     # never lose a finished run over the 1D files
            avg1d = {"error": f"{type(exc).__name__}: {exc}"}
        from .compare1d import structure_plot        # page 1 of the 1D PDF with the 3D average drawn over it
        struct_png = (structure_plot(out, cfg, ref, avg1d, eos_solver, teff_mean, teff_std, "box-in-star",
                                     frame_subtitle) if cfg.plot_on("structure_1d_vs_3d") else "")
        if isinstance(avg1d, dict):
            avg1d.pop("_avg", None)                  # the averaged profiles (arrays) are for the plot only
        summary = {
            "run_name": cfg.run_name,
            "teff_3d_K": round(teff_mean, 2),
            "teff_3d_std_K": round(teff_std, 2),
            "teff_averaging_window_s": [float(tt[sel][0]), float(tt[-1])],
            "teff_nominal_1d_K": cfg.teff,
            "rt_geometry": cfg.rt_geometry,
            "rt_ray_sampling": cfg.rt_ray_sampling,
            "rt_substeps": int(cfg.rt_substeps),
            "rt_precision": "single" if rt.single else "double",
            "temperature_floor_K": T_floor,
            "energy_added_by_floor_fraction": floor_frac,
            "mass_added_by_density_floor_fraction": rho_floor_frac,
            "auto_scaling": {"Hp_km": scale["Hp_cm"] / 1e5, "t_u_s": scale["t_u_s"], "f_L": scale["f_L"],
                             "f_t": scale["f_t"], "t_turnover_estimate_s": scale["t_turn_est_s"], "R1_Rsun": ref.R1 / 6.957e10, "automatic": scale["auto"],
                             "box_limited_by_curvature": scale["capped"], "warnings": scale["warnings"]},
            "s_bottom_erg_g_K": s_used,
            "s_bottom_set_by_user": cfg.s_bottom is not None,
            "s_1d_reference_erg_g_K": init["s_1d"],
            "teff_matching": matcher.summary(teff_mean) if match_on or matcher.steps else None,
            "s_1d_adiabatic_erg_g_K": init["s_1d_adiabatic"],
            "bottom_mlt_alpha": alpha_b,
            "alpha_mlt_1d": alpha_1d,
            "t_end_s": t, "steps": step, "frames": frame,
            "wall_time_s": round(time.time() - t_wall0, 1),
            "backend": backend_desc,
            "grid": [cfg.nx, cfg.ny, cfg.nz],
            "box_Mm": [cfg.Lx / MM, cfg.Ly / MM, (z_top - cfg.z_bottom) / MM],
            "mass_drift_fraction": hist["mass"][-1] - 1.0,
            "video": mp4,
            "relaxation": tracker.summary(rx_ev, rx_mode) if rx_ev is not None else None,
            "relaxation_videos": relax_mp4,
            "extra_videos": extra_mp4,
            "recentring": {"enabled": recenter_on, "events": recenter_events},
            "model_1d_average": avg1d,
            "structure_plot_1d_vs_3d": struct_png,
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        }
        with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[3D] Finished: Teff(3D) = {teff_mean:.1f} +/- {teff_std:.1f} K (mean over the last "
              f"{100 * cfg.teff_average_fraction:.0f}% of {t / t_unit_s:.4g} {t_unit}; 1D nominal {cfg.teff:.0f} K)")
        s_label = "set by s_bottom" if cfg.s_bottom is not None else "MLT continuation of the 1D model"
        if matcher.steps:
            s_label = f"matched to Teff in {len(matcher.steps)} correction(s)"
        print(f"[3D] Bottom entropy {s_used:.5e} erg/g/K ({s_label}; 1D model + MLT: {init['s_1d']:.5e})")
        if match_on:
            miss = teff_mean - cfg.teff
            ok = abs(miss) <= cfg.match_teff_tol
            print(f"[3D] {'' if ok else 'WARNING: '}Teff matching: the final Teff is {miss:+.1f} K from the input (tolerance "
                  f"{cfg.match_teff_tol:g} K) with s_bottom = {s_used:.5e}" + (
                      " (use it for further runs of this grid and physics)" if ok else ""))
        if mp4 or cfg.plot_on("frames"):
            print(f"[3D] Video: {mp4}\n[3D] Frames: {png_dir}")
        print(f"[3D] Summary: {os.path.join(out, 'summary.json')}")
        if relax_mp4:
            print(f"[3D] Relaxation pages: {', '.join(relax_used_dirs)}\n[3D] Relaxation videos: " + ", ".join(relax_mp4))
        if extra_mp4:
            used_dirs = ", ".join(extra_dirs[k] for k in extra_mp4)
            print(f"[3D] Extra diagnostic frames: {used_dirs}\n[3D] Extra videos: " + ", ".join(extra_mp4.values()))
        _print_velocities(avg1d, cfg.vmicro)
        _print_1d_files(avg1d)
        if struct_png:
            print(f"[3D] 1D vs 3D structure plot: {struct_png}")
        print(total_time_line(time.time() - t_wall0, step, step0, bool(restart_from)))
        return summary
    finally:
        exc = sys.exc_info()[0]
        if exc is not None:                              # stopped (Ctrl+C / Spyder stop) or failed: still report the time
            why = "interrupted" if issubclass(exc, KeyboardInterrupt) else f"stopped by {exc.__name__}"
            s_w = time.time() - t_wall0
            print(f"[3D] Run {why} after {int(s_w) // 3600}:{int(s_w) % 3600 // 60:02d}:{int(s_w) % 60:02d} "
                  f"(h:mm:ss, {s_w:.1f} s wall clock)")
        if writer is not None:
            writer.close(wait=False)                     # after an error: stop the workers, drop queued frames
            if writer.videos is not None:                # finish the streamed parts and join them (stopped runs
                try:                                     # keep watchable videos; no-op after a normal end)
                    writer.videos.close()
                except Exception as exc_v:
                    print(f"[3D] Finishing the streamed videos failed ({exc_v!r})")
        sys.stdout = orig
        log_fh.close()
