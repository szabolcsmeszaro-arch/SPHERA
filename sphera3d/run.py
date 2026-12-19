"""Main loop of the 3D LTE box-in-a-star radiation-hydrodynamics model."""

import glob
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict
from typing import Optional

import numpy as np

from .backend import get_backend, sim_time_str, to_numpy, total_time_line
from .config import MM, RT_GEOMETRY_AUTO_LOGG, RunConfig, make_z_grid
from .eos_table import build_eos_table
from .hydro import NG, RHO_FLOOR_REL, Hydro3D
from .initial import _adiabatic_extension, build_initial_stratification, top_extension, velocity_seed
from .opacity_bins import build_binned_opacities, build_reference_model
from .scaling import choose_model_type, resolve_setup, table_ranges
from .rt import RadiativeTransfer3D
from .viz import FrameWriter, make_video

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
    """Delete the frames (png/frame_*.png) and snapshots (snapshots/snap_*.npz) of an earlier run of the same name.

    Only files with these name patterns are removed; anything else in the folders is left alone."""
    n_png = n_snap = 0
    for f in glob.glob(os.path.join(png_dir, "frame_*.png")):
        os.remove(f)
        n_png += 1
    for f in glob.glob(os.path.join(snap_dir, "snap_*.npz")):
        os.remove(f)
        n_snap += 1
    return n_png, n_snap


def _next_frame_index(png_dir: str) -> int:
    """Index after the highest existing frame_NNNNN.png (0 if none), so a restart never overwrites a frame."""
    idx = [int(m.group(1)) for f in os.listdir(png_dir) if (m := re.fullmatch(r"frame_(\d+)\.png", f))]
    return max(idx) + 1 if idx else 0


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
    png_dir = os.path.join(out, "png")
    snap_dir = os.path.join(out, "snapshots")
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
            from .run_global import run_global
            return run_global(cfg_user, ref, spec, ref_states, abund, eos_solver, xp, on_gpu, backend_desc, out,
                              png_dir, snap_dir, restart_from, t_wall0, _next_frame_index(png_dir))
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
        _, T_up, P_up, rho_up = top_extension(ref, g_of_z, cfg.z_top)      # isothermal layers above the 1D model
        ranges = table_ranges(cfg, np.concatenate([ref.T, T_ext, T_up]), np.concatenate([ref.P_gas, P_ext, P_up]),
                              np.concatenate([ref.rho, rho_ext, rho_up]))
        eos_tab = build_eos_table(abund, cache_dir=cfg.cache_dir, **ranges["eos"])
        opa, ref = build_binned_opacities(cfg, abund, eos_solver, xp, on_gpu, cfg.cache_dir, ref=ref, spec=spec,
                                          states=ref_states, opacity_logT=ranges["opacity_logT"],
                                          opacity_logP=ranges["opacity_logP"], planck_logT=ranges["planck_logT"])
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

        init = build_initial_stratification(ref, eos_solver, eos_tab, z, dz, g_of_z, s_bottom=cfg.s_bottom,
                                            ext_step=sint["ext_step"])
        s_used = float(cfg.s_bottom) if cfg.s_bottom is not None else init["s_1d"]
        if cfg.s_bottom is None:
            print(f"[3D] Bottom entropy: 1D model's deep adiabat, s = {init['s_1d']:.5e} erg/g/K "
                  "(set s_bottom to choose another value; Teff then becomes a 3D prediction)")
        else:
            print(f"[3D] Bottom entropy set: s_bottom = {s_used:.5e} erg/g/K (1D model's deep adiabat: "
                  f"{init['s_1d']:.5e}, difference {s_used - init['s_1d']:+.3e} = {100 * (s_used / init['s_1d'] - 1):+.2f}%)")
        eos_dev = eos_tab.to_device(xp)
        opa_dev = opa.to_device(xp)
        hydro = Hydro3D(xp, eos_dev, cfg.nx, cfg.ny, cfg.nz, dx, dy, dz, z, R1, mass_g, init["e_in"],
                        init["P"][:NG], cfg.cfl, cfg.radial_damping_time, bottom=cfg.bottom_boundary,
                        e_relax=None if cfg.s_bottom is not None else init["e"][NG:],
                        relax_depth=cfg.bottom_relax_depth, relax_time=cfg.bottom_relax_time,
                        adiabat=(init["adiabat_lrho"], init["adiabat_e"]) if cfg.s_bottom is not None else None,
                        scheme=cfg.hydro_scheme)
        print("[3D] Hydrodynamics: " + ("WENO5-Z reconstruction + HLLC-LM fluxes + SSP-RK3 (hydro_scheme = 'weno5')"
                                        if cfg.hydro_scheme == "weno5" else
                                        "MUSCL-Hancock + HLLC (hydro_scheme = 'muscl')"))
        rt = RadiativeTransfer3D(xp, cfg.nx, cfg.ny, cfg.nz, dx, dy, z, cfg.n_mu, cfg.n_phi,
                                 geometry=cfg.rt_geometry, R1=R1, n_tangent=cfg.n_tangent)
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
        dz_d = xp.asarray(dz)[:, None, None]

        hist = {"t": [], "teff": [], "vrms": [], "vz_rms_surf": [], "mass": []}
        t, step = 0.0, 0
        step0 = 0                                        # steps before this session (restart)
        if restart_from:
            with np.load(restart_from, allow_pickle=False) as sn:
                hydro.set_state(*(xp.asarray(sn[k]) for k in ("rho", "vx", "vy", "vz", "e")))
                t, step = float(sn["t"]), int(sn["step"])
                hist = json.loads(str(sn["hist"]))
            print(f"[3D] Restarted from {restart_from} at t = {t:.1f} s (step {step})")
            step0 = step
        else:
            sl = slice(NG, None)
            shape3 = (cfg.nz, cfg.nx, cfg.ny)
            rho0 = np.broadcast_to(init["rho"][sl][:, None, None], shape3)
            e0 = np.broadcast_to(init["e"][sl][:, None, None], shape3)
            vz0 = velocity_seed(cfg.nx, cfg.ny, cfg.nz, z, cfg.perturbation_kms * 1e5, cfg.seed,
                                z_full=sint["seed_z_full"], z_zero=sint["seed_z_zero"])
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
            print(f"[3D] Run time {cfg.t_end:.4g} s = {cfg.t_end / t_unit_s:.4g} {t_unit}, {n_fr}, "
                  f"snapshots every {cfg.snapshot_every:.4g} s")

        g_top = g_of_z(z[-1])
        r_top_over_R1 = (R1 + z_top) / R1
        mass0 = float(xp.sum(hydro.rho[hydro.interior] * dz_d))
        t_tol = 1.0e-9 * max(1.0, cfg.t_end)            # relative time tolerance (large t in giants)
        # frame k is due at t = k * png_every (with n_frames the last one, k = n_frames - 1, is drawn at the end)
        k_png = 0 if t <= t_tol else math.floor(t / cfg.png_every + 1e-9) + 1
        next_png = k_png * cfg.png_every
        next_snap = (math.floor(t / cfg.snapshot_every) + 1) * cfg.snapshot_every
        frame = _next_frame_index(png_dir)
        t_print = time.time()
        writer = FrameWriter(cfg.frame_workers)          # PNG frames are drawn in background processes
        if writer.background:
            print(f"[3D] Drawing PNG frames in {writer.workers} background process(es)")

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

        def submit_frame(prims, kap, S, t_now):
            nonlocal frame
            rho_, vx_, vz_ = prims[0], prims[1], prims[3]
            I_top = to_numpy(rt.vertical_intensity(kap * rho_, S, kap[:, -1] * rho_[-1] * prims[5][-1] / (rho_[-1] * g_top)))
            hist_now = {k: np.array(v, dtype=np.float64) for k, v in hist.items()}   # copy for the worker
            writer.submit(os.path.join(png_dir, f"frame_{frame:05d}.png"), t_now, x / MM, y / MM, z / MM, I_top,
                          to_numpy(prims[6][:, :, 0]), to_numpy(vx_[:, :, 0]), to_numpy(vz_[:, :, 0]),
                          to_numpy(vz_[k_surf]), z[k_surf] / MM, hist_now, cfg.teff, f"SPHERA-3D {cfg.run_name}",
                          cfg.frame_width, cfg.frame_height, t_unit_s, t_unit)
            frame += 1

        def radiation(prims):
            rho, vx, vy, vz, e, P, T, g1 = prims
            kap = opa_dev.kappa(xp, T, P)                              # (nbin, nz, nx, ny) [cm^2/g]
            chi = kap * rho
            S = opa_dev.planck(xp, T)
            H_top = P[-1] / (rho[-1] * g_top)
            tau_top = chi[:, -1] * H_top
            Q, F, _ = rt.solve(chi, S, tau_top)
            # local implicit factor: dQ/d(rho e) ~ -4 pi sum_b chi_b dB_b/dT (1 - Lambda*_b) / (rho c_v)
            dT = 1.0e-3 * T
            dBdT = (opa_dev.planck(xp, T + dT) - S) / dT
            dtau_c = chi * dz_d
            esc = xp.where(dtau_c > 1e-6, -xp.expm1(-dtau_c) / xp.maximum(dtau_c, 1e-300), 1.0)
            de = 1.0e-3 * (e + eos_dev.e_off)
            T2, _, _ = eos_dev.lookup(xp, rho, e + de)
            cv = de / xp.maximum(T2 - T, 1e-6)
            lam = 4.0 * math.pi * xp.sum(chi * dBdT * esc, axis=0) / (rho * cv)
            return Q, F, lam, kap, S

        while t < cfg.t_end - 1e-9:
            prims_all = hydro.primitives()
            prims = [a[hydro.interior] for a in prims_all]
            Q, F, lam, kap, S = radiation(prims)
            # all scalars of this step (time-step limit, diagnostics of the state at time t, NaN check of the
            # previous step) in one device -> host transfer: one CPU-GPU synchronisation per step
            rho, vx, vy, vz = prims[0], prims[1], prims[2], prims[3]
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
            Q_eff = Q / (1.0 + dt * lam)          # implicit local radiative relaxation (steady state unchanged)
            # safety: radiation may not cool gas that is already near the coolest tabulated temperature, nor heat
            # gas near the hottest (beyond the tables the EOS/opacities are clamped and the gas would run away)
            T_now = prims[6]
            Q_eff = xp.where(T_now < T_floor, xp.maximum(Q_eff, 0.0), xp.where(T_now > T_ceil, xp.minimum(Q_eff, 0.0), Q_eff))
            teff_inst = (max(F_mean, 0.0) * r_top_over_R1 ** 2 / SIGMA_SB) ** 0.25
            vrms = math.sqrt(ke2 / mass)
            vz_rms_s = math.sqrt(vz2_s)
            hist["t"].append(t); hist["teff"].append(teff_inst); hist["vrms"].append(vrms)
            hist["vz_rms_surf"].append(vz_rms_s); hist["mass"].append(mass / mass0)

            if t >= next_png - t_tol and next_png < cfg.t_end - t_tol:
                submit_frame(prims, kap, S, t)
                k_png += 1
                next_png = k_png * cfg.png_every

            hydro.step(dt, Q_eff)
            hydro.relax_bottom(dt)
            floor_added = hydro.apply_temperature_floor()
            E_rad_total += max(F_mean, 0.0) * cfg.Lx * cfg.Ly * dt
            t += dt
            step += 1

            if t >= next_snap - 1e-9 or t >= cfg.t_end - 1e-9:
                p = [to_numpy(a) for a in hydro.interior_primitives()]
                snap = os.path.join(snap_dir, f"snap_{int(round(t)):07d}s.npz")
                np.savez(snap, rho=p[0], vx=p[1], vy=p[2], vz=p[3], e=p[4], T=p[6], P=p[5], t=t, step=step,
                         z=z, x=x, y=y, hist=json.dumps(hist))
                next_snap += cfg.snapshot_every
            if time.time() - t_print > 30.0:
                print(f"[3D] step {step:6d}  t = {sim_time_str(t)} ({100 * t / cfg.t_end:5.1f}%)  dt = {dt:6.3f} s  "
                      f"Teff = {teff_inst:7.1f} K  "
                      f"v_rms = {vrms / 1e5:5.2f} km/s  mass drift {100 * (mass / mass0 - 1):+.3f}%  "
                      f"wall {time.time() - t_wall0:7.0f} s")
                t_print = time.time()

        if not bool(xp.all(xp.isfinite(hydro.E[hydro.interior]))):
            raise FloatingPointError(f"non-finite state at the end of the run (step {step})")
        if cfg.n_frames is not None and next_png >= cfg.t_end - t_tol:   # the last frame, at the end of the run
            prims = [a[hydro.interior] for a in hydro.primitives()]
            _, F_end, _, kap_end, S_end = radiation(prims)
            hist["t"].append(t)
            hist["teff"].append((max(float(xp.mean(F_end)), 0.0) * r_top_over_R1 ** 2 / SIGMA_SB) ** 0.25)
            dm_e = prims[0] * dz_d
            hist["vrms"].append(math.sqrt(float(xp.sum(dm_e * (prims[1] ** 2 + prims[2] ** 2 + prims[3] ** 2))
                                                / xp.sum(dm_e))))
            hist["vz_rms_surf"].append(math.sqrt(float(xp.mean(prims[3][k_surf] ** 2))))
            hist["mass"].append(float(xp.sum(dm_e)) / mass0)
            submit_frame(prims, kap_end, S_end, t)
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
        tt = np.asarray(hist["t"])
        sel = tt >= (1.0 - cfg.teff_average_fraction) * tt[-1]
        teff_arr = np.asarray(hist["teff"])[sel]
        teff_mean = float(np.mean(teff_arr))
        teff_std = float(np.std(teff_arr))
        t_wait = time.time()
        writer.close()                                   # wait for the last frames before making the video
        if time.time() - t_wait > 1.0:
            print(f"[3D] Waited {time.time() - t_wait:.1f} s for the last frames to be drawn")
        mp4 = make_video(png_dir, os.path.join(out, f"{cfg.run_name}.mp4"), cfg.video_fps, cfg.video_crf)
        try:                                         # MARCS / ATLAS9 files of the <3D> average
            from .export1d import export_box
            avg1d = export_box(cfg, out, snap_dir, ref, opa, abund, eos_solver, g_of_z, teff_mean)
        except Exception as exc:                     # never lose a finished run over the 1D files
            avg1d = {"error": f"{type(exc).__name__}: {exc}"}
        summary = {
            "run_name": cfg.run_name,
            "teff_3d_K": round(teff_mean, 2),
            "teff_3d_std_K": round(teff_std, 2),
            "teff_averaging_window_s": [float(tt[sel][0]), float(tt[-1])],
            "teff_nominal_1d_K": cfg.teff,
            "rt_geometry": cfg.rt_geometry,
            "temperature_floor_K": T_floor,
            "energy_added_by_floor_fraction": floor_frac,
            "mass_added_by_density_floor_fraction": rho_floor_frac,
            "auto_scaling": {"Hp_km": scale["Hp_cm"] / 1e5, "t_u_s": scale["t_u_s"], "f_L": scale["f_L"],
                             "f_t": scale["f_t"], "R1_Rsun": ref.R1 / 6.957e10, "automatic": scale["auto"],
                             "box_limited_by_curvature": scale["capped"], "warnings": scale["warnings"]},
            "s_bottom_erg_g_K": s_used,
            "s_bottom_set_by_user": cfg.s_bottom is not None,
            "s_1d_reference_erg_g_K": init["s_1d"],
            "t_end_s": t, "steps": step, "frames": frame,
            "wall_time_s": round(time.time() - t_wall0, 1),
            "backend": backend_desc,
            "grid": [cfg.nx, cfg.ny, cfg.nz],
            "box_Mm": [cfg.Lx / MM, cfg.Ly / MM, (z_top - cfg.z_bottom) / MM],
            "mass_drift_fraction": hist["mass"][-1] - 1.0,
            "video": mp4,
            "model_1d_average": avg1d,
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        }
        with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[3D] Finished: Teff(3D) = {teff_mean:.1f} +/- {teff_std:.1f} K (mean over the last "
              f"{100 * cfg.teff_average_fraction:.0f}% of {t / t_unit_s:.4g} {t_unit}; 1D nominal {cfg.teff:.0f} K)")
        s_label = "set by s_bottom" if cfg.s_bottom is not None else "the 1D model's adiabat"
        print(f"[3D] Bottom entropy {s_used:.5e} erg/g/K ({s_label}; 1D model's adiabat: {init['s_1d']:.5e})")
        print(f"[3D] Video: {mp4}\n[3D] Frames: {png_dir}\n[3D] Summary: {os.path.join(out, 'summary.json')}")
        _print_1d_files(avg1d)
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
        sys.stdout = orig
        log_fh.close()
