"""Run configuration for the 3D LTE radiation-hydrodynamics code, box-in-a-star or star-in-a-box (cgs units unless noted)."""

import os
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

MM = 1.0e8  # 1 Mm in cm

# the plots of a run that RunConfig.plots switches on and off (all on by default):
#   frames               png/frame_*.png and <run>.mp4 (progress frames: surface intensity, T slice, Teff history)
#   relax1               png_relax1/relax1_*.png and <run>_relax1.mp4 (relaxation page 1: time series)
#   relax2               png_relax2/relax2_*.png and <run>_relax2.mp4 (page 2: box in a star: flux, structure,
#                        entropy; star in a box: the criteria)
#   relax3               png_relax3/relax3_*.png and <run>_relax3.mp4 (page 3, box in a star only: the criteria)
#                        (the relaxation report at the end of the run is made in any case)
#   tomography           png_tomography/tomo_*.png and <run>_tomography.mp4 (T and v on surfaces of constant tau_Ross)
#   cutaway3d            png_cutaway3d/cube_*.png and <run>_cutaway3d.mp4 (3D cutaway and tau_Ross = 1 relief)
#   hovmoller            png_hovmoller/hov_*.png and <run>_hovmoller.mp4 (time-height evolution of flux and velocity)
#   T_tau_phase          png_T_tau_phase/phase_*.png and <run>_T_tau_phase.mp4 (T - log tau_Ross phase density)
#   limb_darkening       png_limb_darkening/clv_*.png and <run>_limb_darkening.mp4 (oblique views & CLV; box only)
#   shocks_vorticity     png_shocks_vorticity/shk_*.png and <run>_shocks_vorticity.mp4 (Mach, shocks, vorticity; box)
#   power_spectrum       png_power_spectrum/pwr_*.png and <run>_power_spectrum.mp4 (granulation power & scales; box)
#   radiative_engine     png_radiative_engine/rad_*.png and <run>_radiative_engine.mp4 (Q_rad, entropy & n_e; box)
#   convection_budget    png_convection_budget/conv_*.png and <run>_convection_budget.mp4 (enthalpy/kin flux & buoyancy; box)
#   spectral_line        png_spectral_line/spec_*.png and <run>_spectral_line.mp4 (3D synthetic line, bisector & Doppler; box)
#   plume_3d             png_plume_3d/plume_*.png and <run>_plume_3d.mp4 (3D volumetric plumes, vortices & shocks; box)
#   isotherms_3d         png_isotherms_3d/iso_*.png and <run>_isotherms_3d.mp4 (3D isotherm surfaces, 8 temps; box)
#   waves_stability      png_waves_stability/waves_*.png and <run>_waves_stability.mp4 (waves, rev. gran. & N^2; box)
#   granule_census       png_granule_census/gran_*.png and <run>_granule_census.mp4 (granule segmentation & div_h; box)
#   multi_wavelength     png_multi_wavelength/mwl_*.png and <run>_multi_wavelength.mp4 (UV, RGB, H-band & CO; box)
#   mlt_thermo           png_mlt_thermo/mlt_*.png and <run>_mlt_thermo.mp4 (Gamma_1, nabla vs nabla_ad & v split; box)
#   temperature_slice    png_temperature_slice/tslice_*.png and <run>_temperature_slice.mp4 (the T slice of the progress
#                        frames alone, in true proportions on black, without any text or line; box)
#   structure_1d_vs_3d   <run>_structure_1d_vs_3d.png (end of run: the 1D model with the <3D> average drawn over it)
PLOT_NAMES = ("frames", "relax1", "relax2", "relax3", "tomography", "cutaway3d", "hovmoller", "T_tau_phase",
              "limb_darkening", "shocks_vorticity", "power_spectrum", "radiative_engine",
              "convection_budget", "spectral_line", "plume_3d", "isotherms_3d", "waves_stability",
              "granule_census", "multi_wavelength", "mlt_thermo",
              "temperature_slice", "structure_1d_vs_3d")

DEFAULT_MOLECULES = (
    "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
    "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2",
)


def opacity_bin_edges(n: int) -> Tuple[float, ...]:
    """log10 tau_Ross edges of n opacity bins: n - 1 edges evenly spaced from 0 to -3 (one edge at 0 for 2 bins, none
    for 1 bin, i.e. a grey-like single bin)."""
    if n <= 1:
        return ()
    if n == 2:
        return (0.0,)
    step = 3.0 / (n - 2)
    return tuple(round(-k * step, 6) + 0.0 for k in range(n - 1))


# rt_geometry = "auto": plane-parallel radiative transfer for log g >= this value, spherical below (the same rule
# as the 1D code's geometry = "auto")
RT_GEOMETRY_AUTO_LOGG = 4.0


@dataclass
class RunConfig:
    # ---- star (same meaning as in the 1D code)
    teff: float = 5777.0            # target/nominal Teff [K]: sets the 1D reference model and starting state
    logg: float = 4.44              # log10 g [cgs] at tau_Ross = 1
    m_h: float = 0.0
    alpha_m: float = 0.0
    c_m: float = 0.0
    o_m: Optional[float] = None
    vmicro: float = 1.5             # [km/s], line opacities of the 1D reference model and the binning (atoms and all molecules)
    mass_msun: float = 1.0          # sets R1 = sqrt(G M / g) and the radial gravity g(r) = G M / r^2
    c12_c13: float = 89.0
    o16_o18: float = 500.0
    # solar reference composition to which [M/H], [alpha/M], [C/M] and [O/M] are applied (as in the 1D code):
    # "gas07" (Grevesse, Asplund & Sauval 2007, MARCS; default), "ag89", "gs98", "l03", "ags05", "agss09", "l09",
    # "aag21", "mb22", "blp25" (see sphera.solar_abundances; author/year names are accepted too)
    solar_abundances: str = "gas07"
    molecules: Sequence[str] = DEFAULT_MOLECULES
    resolving_power: float = 20000.0

    # ---- model type
    # "box-in-star": a box at the surface of the star (local model; the default for all but very extended stars).
    # "star-in-box": the whole star in a cubic box (global model, for stars too extended for a box at the surface:
    #                H_p not small compared with the radius). "auto": star-in-box when the box-in-star set-up would
    #                have to be limited by the curvature of the star (H_p > ~0.012 R, e.g. AGB stars and red
    #                supergiants with log g < ~0), otherwise box-in-star.
    model_type: str = "auto"

    # ---- star-in-a-box (global) model; the grid is nx^3 (nx = ny = nz required), ny/nz/Lx/Ly/z_*/dz_* unused
    global_box_half_width: float = 1.5   # [R1] half of the box side (star at the centre; R1 = tau_Ross = 1 radius)
    core_radius: float = 0.2             # [R1] gravity smoothed inside ~core_radius; heating + drag inside it
    luminosity_lsun: Optional[float] = None   # luminosity supplied by the core [Lsun] (None = 4 pi R1^2 sigma Teff^4);
                                              # with s_bottom set, only that of the starting envelope
    # starting envelope below the 1D model (s_bottom = None): mixing-length structure whose alpha is chosen to give
    # this gas mass / stellar mass. A heavier envelope is denser and less superadiabatic (smaller entropy jump below
    # the photosphere), which stores less energy for the onset of 3D convection to release. With self-gravity a
    # realistic envelope (AGB star: ~half the mass) is consistent; without it keep it light (the gas then feels the
    # whole stellar mass as a point mass)
    envelope_mass_fraction: float = 0.5
    # self-gravity of the gas (monopole, updated every step) + a point mass M - (gas mass) for the unresolved core;
    # False = point mass M (the gas does not gravitate)
    global_self_gravity: bool = True
    global_n_rays: int = 26              # 26 (axes, face and space diagonals) or 14 (axes and space diagonals)
    # damping of the shell-averaged radial velocity [dynamical times t_dyn = sqrt(R1^3/GM)]; None = 1 t_dyn, 0 = off.
    # Removes coherent expansion and radial pulsation (not convection): without it the onset of convection throws
    # the loosely bound outer envelope of an AGB star out of the box. Set 0 to study radial pulsation (Mira stars).
    global_radial_damping: Optional[float] = None
    core_drag_time: Optional[float] = None    # [s] drag time in the core; None = 20 x core radius / central c_s
    core_relax_time: Optional[float] = None   # [s] relaxation of the core to its adiabat; None = 2 x core radius / c_s

    # ---- opacity binning
    # number of opacity bins: the wavelengths are sorted by their formation depth log10 tau_Ross(tau_lambda = 1)
    # in the 1D reference model, with n - 1 bin edges evenly spaced from 0 to -3 (4 bins: 0, -1.5, -3). The
    # radiative transfer costs ~n times one bin. None = use bin_edges as given.
    n_opacity_bins: Optional[int] = 4
    bin_edges: Optional[Sequence[float]] = None             # explicit log10 tau_Ross edges (descending), n + 1 bins
    opacity_logT: Tuple[float, float, float] = (3.30, 4.75, 0.025)
    opacity_logP: Tuple[float, float, float] = (-3.0, 9.5, 0.125)

    # ---- box (z = height above the tau_Ross = 1 radius R1; z increases outwards) [cm]
    # None = automatic: the solar value (in brackets) scaled with the star's surface pressure scale height H_p
    # (sphera3d/scaling.py), so the box always spans the same number of scale heights (40 H_p wide, 17.3 H_p deep,
    # 3.7 H_p high). A number is used as given (cm, not scaled).
    nx: int = 64
    ny: int = 64
    nz: int = 64
    Lx: Optional[float] = None          # [6 Mm]
    Ly: Optional[float] = None          # [6 Mm]
    z_bottom: Optional[float] = None    # [-2.6 Mm]
    z_top: Optional[float] = None       # None = where the 1D model (isothermally continued above its top) reaches
                                        # log tau_Ross = -8 (scaling.TOP_LOG_TAU; the Sun: ~1.15 Mm)
    # non-uniform vertical grid: cell height dz(z) = dz_min * f(z), f = 1 at the surface (z = 0), rising to
    # dz_ratio_deep / dz_ratio_top over the scale widths below / above (the photosphere needs dz <~ 0.1 H_p)
    dz_ratio_deep: float = 6.0
    # None = automatic: as large as needed for the photosphere to keep the cell size of the solar set-up with a
    # top at 0.55 Mm and dz_ratio_top = 2.5 (the higher automatic top only gets coarser thin upper layers); for
    # nz > 64 (scaling.NZ_REF) the surface cell keeps its size on the 64-cell grid (0.1 H_p: the time step stays)
    # and the extra cells lower the ratio, i.e. refine the layers above the surface, down to uniform cells there
    # (ratio 1: the Sun ~nz 117, giants similar); more cells then refine the whole grid. Every star alike (all
    # lengths scale with H_p). A number = used as given
    dz_ratio_top: Optional[float] = None
    dz_width_deep: Optional[float] = None   # [0.5 Mm]
    dz_width_top: Optional[float] = None    # [0.2 Mm]
    # height [cm] above z = 0 up to which the cells keep the surface size before the top stretching starts (the
    # photosphere's cooling layer and the corrugated tau = 1 surface). None = automatic: 0 for nz <= 64 (too few
    # cells), for nz > 64 the extra cells first extend it up to 2 surface H_p (the Sun: 0.3 Mm), then refine the
    # layers above (scaling.py)
    dz_plateau_top: Optional[float] = None

    # ---- radiative transfer
    # "plane-parallel": rays are straight lines in the box (fixed inclination at every height).
    # "spherical": rays are straight lines through a spherical shell of radius R1 + z (they become more radial
    # with height, and n_tangent extra rays graze the upper layers): the geometric dilution of the radiation field
    # in extended atmospheres (giants, supergiants). For the Sun both agree; spherical costs ~2-3x more RT time.
    # "auto" (as the 1D code's geometry = "auto"): plane-parallel for log g >= RT_GEOMETRY_AUTO_LOGG (4.0),
    # spherical below.
    rt_geometry: str = "auto"
    n_mu: int = 2                   # Gauss-Legendre inclinations per hemisphere (spherical: at the surface, z = 0)
    n_phi: int = 4                  # azimuths per inclination (spherical: must be even)
    n_tangent: int = 8              # spherical only: tangent rays (turning points spread evenly in height through the box)
    # opacity and source function on the rays (ray_tables.py; box in a star, its images and limb darkening, star in a box): "lookup" = T, P and rho are interpolated
    # to the ray and the opacity tables looked up there, with up to rt_substeps steps between two levels where chi or S
    # change steeply; "linear" = the cells' chi and S interpolated linearly between the columns, one step per level interval
    # (the only scheme until 2026-12-22, to reproduce older runs: ~2.5-4x cheaper radiative transfer, but too faint for a
    # given structure - Teff ~50 K too low in a 64^3 Sun, ~275 K in a 64^3 Arcturus)
    rt_ray_sampling: str = "lookup"
    rt_substeps: int = 4
    # arithmetic inside the radiative transfer on the GPU (box in a star): "single" = 32 bit: the same kernels, ~10x faster
    # radiative transfer on gaming GPUs and half its GPU memory, Teff differs by < 0.01 K; "double" = 64 bit (all runs until
    # 2026-12-24). Everything else, the CPU and the star in a box always compute in 64 bit.
    rt_precision: str = "single"
    rt_geometry_auto: bool = False  # set by __post_init__: True when rt_geometry = "auto" chose the geometry

    # ---- hydrodynamics
    # "muscl": MUSCL-Hancock + HLLC (second order in space and time; the original scheme).
    # "weno5": WENO5-Z reconstruction + low-dissipation HLLC-LM fluxes + SSP-RK3 time integration (fifth order in
    #          space, third in time; less numerical diffusion, ~2-3x the hydro cost per step).
    # Both for the box in a star and the star in a box (there "weno5" since 2026-12-26; before, it always used "muscl").
    hydro_scheme: str = "muscl"
    cfl: float = 0.40
    # "open" (default; MURaM / CO5BOLD-type: total pressure P_gas + rho v_z^2 held at P_bot, the column mass,
    # inflows on the inflow adiabat, mass flux continued with zero net mass flux; no heating layer; re-centring on
    # the photosphere rescales P_bot with the shifted column) or "closed" (wall + bottom heating layer)
    bottom_boundary: str = "open"
    bottom_relax_depth: Optional[float] = None  # [0.4 Mm] closed bottom: depth of the layer relaxed to the adiabat
    bottom_relax_time: Optional[float] = None   # [60 s] relaxation time at the very bottom (weight -> 0 at relax_depth)
    # specific entropy of the deep adiabat [erg/g/K] fed in at the bottom (box in a star). None = the entropy at the
    # box bottom of the 1D model continued below its bottom (log tau_Ross = 2) with mixing-length theory (initial.py
    # mlt_extension; for every star: the superadiabatic layers below the photosphere raise the entropy well above
    # its value at log tau 2, the Sun by 0.19e9); a number = that adiabat (initial interior + bottom heating layer).
    # Either way the resulting Teff is a prediction of the 3D model; the run prints both values for comparison.
    s_bottom: Optional[float] = None
    # Teff matching (box in a star; teff_match.py): True = the bottom entropy (starting from s_bottom or its default) is
    # corrected in steps until the mean 3D Teff is within match_teff_tol [K] of the input teff: whenever Teff is steady
    # and off by more, the entropy of the inflow and of the convective gas is changed and the relaxation test starts
    # again. Needs run_until_relaxed. False = the entropy stays fixed and Teff is a prediction
    match_teff: bool = False
    match_teff_tol: float = 10.0
    # mixing-length alpha of the 1D reference model (opacity binning, starting atmosphere): "magic2015" (default:
    # the 3D-calibrated alpha of Magic et al. 2015, Stagger grid, s_bot calibration - the Sun 1.975, Arcturus 1.85;
    # clamped to the grid's range, Teff 4000-7000 K, log g 1.5-5), "magic2015_ds" (their entropy-jump calibration)
    # or a number (SPHERA's former default 1.5)
    alpha_mlt: Any = "magic2015"
    # mixing-length alpha of that continuation (None = the 1D model's alpha_mlt). A larger alpha (more efficient
    # convection) gives a lower deep entropy and so a cooler 3D model (the Sun: 1.5 -> 1.873e9 erg/g/K, 6027 K at
    # 64^3; 2.0 -> 1.810e9, 5865 K)
    bottom_mlt_alpha: Optional[float] = None
    # re-centring of the box on the photosphere (box in a star, closed bottom): the box keeps the mass of its starting
    # model, so if the 3D structure settles more or less extended than the 1D start (e.g. a higher bottom entropy:
    # the Sun 64^3 with the MLT bottom entropy put tau_Ross = 1 at z = +0.45 Mm), the photosphere drifts away from
    # z = 0 and the atmosphere above it is cut short. Every recenter_every seconds of stellar time [None = the
    # automatic run length / 12; Sun ~300 s] the mean height of the tau_Ross = 1 surface over the last interval is
    # measured, and if it is more than recenter_tol surface pressure scale heights from z = 0 the whole structure is
    # shifted so that it lies at z = 0 (material shifted out of the bottom is removed, an isothermal hydrostatic
    # continuation is added at the top, or the reverse). The relaxation test window then starts after the shift.
    recenter_photosphere: bool = True
    recenter_tol: float = 0.5
    recenter_every: Optional[float] = None
    radial_damping_time: Optional[float] = None   # [300 s] damping of the horizontally averaged v_z (radial p-modes); 0 = off
    # implicit radiative heating (box in a star, rad_update.py): True = backward Euler including the flow's heating of
    # the last steps, Q_eff = (Q - dt lambda H) / (1 + dt lambda), which radiates exactly what the flow supplies in a
    # steady state; False = the former Q / (1 + dt lambda), whose steady state radiates (1 + dt lambda) x more than the
    # flow supplies where the gas radiates faster than the time step (dt lambda > 1, e.g. giant photospheres)
    rad_energy_conserving: bool = True
    perturbation_kms: float = 2.0   # rms of the random initial vertical-velocity seed [km/s] (1.0 before 2026-12-20);
                                    # box: per layer at most 1.6 (sigma Teff^4 / rho)^(1/3) (initial.seed_velocity_limit)
    seed: int = 12345

    # ---- run control and output
    # times [s]: None = automatic: the solar value (in brackets) scaled with the star's dynamical time
    # t_u = H_p / sqrt(P / rho) at the surface (the Sun: 23 s); box in a star: t_end (with the frame interval) longer where
    # the convection is slow (cool dwarfs), so that a run covers at least as many turnovers as the Sun's (scaling.py)
    t_end: Optional[float] = None           # [3600 s] simulated time
    # PNG frames: n_frames frames evenly spaced in time, the first at t = 0 and the last at the end of the run
    # (a restart continues the same schedule). None = use png_every instead.
    n_frames: Optional[int] = 120
    png_every: Optional[float] = None       # [30 s] simulated time between PNG frames (only if n_frames is None)
    # restart snapshots (.npz; also the snapshots the <3D> average and its 1D files are made of) per convective
    # turnover (depth / v_z,rms below the surface; star in a box (R1 - core radius) / v_rms): their spacing in time
    # follows the turnover time as convection develops. (Replaces snapshot_every [s] since 2026-12-21; the Sun's
    # 600 s were ~2.5 per turnover, ~5 in the 2-turnover averaging window.)
    snapshots_per_turnover: float = 4.0
    teff_average_fraction: float = 0.5   # Teff = time average over the last fraction of the run
    # multiplies the automatic run length t_end and frame interval (box in a star: 156 surface time units, the
    # Sun 60 min; star in a box: 40 dynamical times); 2.0 = twice as long. Ignored for a t_end set explicitly.
    # Physical relaxation and damping times are not affected.
    run_time_factor: float = 1.0
    # ---- relaxation (relax.py): a report at the end of every run, and relaxation pages (relax1..3_NNNNN.png in
    # png_relax1..3/, <= 3 x 2 panels each, with their videos) drawn with the frames. run_until_relaxed = True: the run
    # goes on until all relaxation criteria are met over the last relax_window_turnovers convective turnovers
    # (after the first relax_skip_turnovers), checked at every relaxation sample, but at most relax_max_time_factor
    # x the automatic run length; t_end and run_time_factor are then ignored (frames and snapshots keep the spacing
    # of the automatic run length, so a longer run has more of them). Criteria (value <= allowed; "steady" =
    # no trend within 2 sigma, or a change below the tolerance): see relax.py and the README.
    run_until_relaxed: bool = False
    relax_window_turnovers: float = 2.0     # length of the test window [convective turnovers D / v]
    relax_skip_turnovers: float = 1.0       # turnovers before the window (start-up transient)
    relax_max_time_factor: float = 10.0     # run_until_relaxed: stop anyway after this x the automatic run length
    # averaging phase after that (run_until_relaxed; relax.py): when all criteria are met the run goes on for average_turnovers
    # convective turnovers without re-centring, and only these are averaged (Teff, <3D> model, 1D files). At their end the
    # criteria must hold over them within average_margin x their limits; if not, the run goes on and the averaging window
    # (always the last average_turnovers) moves along until they do, for at most average_max_extra more turnovers
    average_turnovers: float = 2.0          # 0 = none: stop when relaxed and average the test window (until 2026-12-23)
    average_margin: float = 1.5
    average_max_extra: float = 2.0          # 0 = always stop after average_turnovers (with a warning if not relaxed)
    relax_samples: int = 400                # relaxation samples per (automatic) run length
    relax_teff_tol: float = 0.002           # Teff steady: half-difference below this x Teff (drift across the window
                                            # below 2 x this), or below relax_trend_sigma x its statistical error
    relax_teff_error: float = 0.002         # error of the mean Teff over the window <= this x Teff
    relax_flux_tol: float = 0.05            # box: |F_total(z) / F_top - 1|; star in a box: |L_out / L_core - 1|, L steady
    relax_structure_tol: float = 0.002      # box: <T> on tau surfaces steady within this x T (halves; drift 2 x this)
    relax_trend_sigma: float = 2.5          # noise limit [sigma] of the Teff-trend and <T>(tau) tests (the other
                                            # steadiness tests: 2 sigma; 2.5 since 2026-12-21, before 2)
    relax_entropy_tol: float = 0.008        # box: deep and minimum mean entropy steady within this x the entropy jump
                                            # s_deep - s_min (0.001 x s until 2026-12-21; same for the Sun) (halves;
                                            # drift 2 x this)
    relax_vrms_tol: float = 0.05            # v_rms steady within this fraction (halves; drift 2 x this)
    relax_pmode_tol: float = 0.03           # box: rms of the mean surface v_z (in the louder half of the window)
                                            # <= this x surface v_z,rms (0.2 before 2026-12-21: never limiting; settled
                                            # Sun runs 0.005-0.024, first turnover after the start 0.03-0.05)
    relax_mass_tol: float = 0.001           # box mass steady: trend across the window <= this, halves <= half of it (or
                                            # 2 sigma; until 2026-12-23: last minus first sample of the window)
    relax_radius_tol: float = 0.01          # star in a box: R* steady within this fraction
    relax_frame_stride: int = 1             # relaxation pages with every n-th frame (0 = none)
    # extra diagnostic movies (box in a star; viz_extra.py): optical-depth tomography, 3D cutaway + tau=1 relief,
    # time-height Hovmöller wave/flux evolution, and 2D T - log tau phase density, drawn every n-th frame (0 = off)
    extra_movies_stride: int = 1
    frame_width: int = 1600         # [px] size of the PNG frames = size of the video (even numbers, for H.264)
    frame_height: int = 900         # [px]
    video_fps: int = 12             # frames per second of the MP4
    video_crf: int = 20             # H.264 constant rate factor: 0 = lossless, 18 ~ visually lossless, 23 = ffmpeg default, 51 = worst
    frame_workers: int = 2          # background processes drawing the PNG frames (0 = draw in the main process)
    # encode the videos while the run goes on (viz.VideoStreams: one ffmpeg process per video, fed every new frame;
    # video_parts/<video>.partNNN.mp4 grows during the run, the parts of all sessions are joined at the end);
    # False: all videos are encoded from the PNG frames at the end of the run, as before 2026-12-21
    video_streaming: bool = True
    # which plots to draw (PLOT_NAMES above): None = all; a dict {name: bool} (names left out stay on), or a sequence
    # of the names to draw. The frame schedule (n_frames / png_every) and the strides still set when they are drawn;
    # the relaxation report, the snapshots and the 1D files are made in any case
    plots: Optional[Any] = None
    show_velocity_arrows: bool = True  # Draw velocity quiver arrows on the T slice of frame_*.png (False = hide)
    use_gpu: bool = True
    # True: continue the run in <out_root>/<run_name>/ from its last snapshot if that belongs to these parameters
    # (restart.py: star, composition, opacities, box, grid, boundaries, radiative transfer and hydro scheme must agree;
    # run length, relaxation test, frames, plots and videos may differ). No snapshot yet: a fresh run. A snapshot of
    # other parameters: error, nothing deleted. False: always a fresh run, which deletes the old frames and snapshots
    continue_run: bool = False
    run_name: str = "sun_64"
    # SPHERA folder (input data: gfall08oct17.dat, exomol_data/, physics_data/)
    work_dir: str = field(default_factory=lambda: os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # folder of the run folders <out_root>/<run_name>/ (a relative path is taken relative to work_dir)
    out_root: str = field(default_factory=lambda: os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"))
    cache_dir: str = field(default_factory=lambda: os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"))

    def plot_on(self, name: str) -> bool:
        """Whether the plot name (PLOT_NAMES) is drawn."""
        return bool((self.plots or {}).get(name, True))

    def __post_init__(self) -> None:
        from sphera.solar_abundances import resolve_solar_mixture
        self.solar_abundances = resolve_solar_mixture(self.solar_abundances)   # key, e.g. "agss09"; fails early
        if not os.path.isabs(self.out_root):
            self.out_root = os.path.join(self.work_dir, self.out_root)
        if self.n_opacity_bins is not None:
            n = int(self.n_opacity_bins)
            if not 1 <= n <= 24:
                raise ValueError("n_opacity_bins must be between 1 and 24")
            edges = opacity_bin_edges(n)
            if self.bin_edges is not None and tuple(round(float(e), 6) for e in self.bin_edges) != edges:
                raise ValueError(f"n_opacity_bins = {n} gives bin_edges {edges}; set bin_edges = None to use it, or "
                                 "n_opacity_bins = None to use your own bin_edges")
            self.bin_edges = edges
        elif self.bin_edges is None:
            raise ValueError("set n_opacity_bins or bin_edges")
        else:
            e = [float(v) for v in self.bin_edges]
            if any(b >= a for a, b in zip(e, e[1:])):
                raise ValueError("bin_edges must be strictly descending (log10 tau_Ross, e.g. (0.0, -1.5, -3.0))")
            self.bin_edges = tuple(e)
        if self.frame_width < 320 or self.frame_height < 180:
            raise ValueError("frame_width/frame_height must be at least 320 x 180 px")
        if self.frame_width % 2 or self.frame_height % 2:
            raise ValueError("frame_width and frame_height must be even (H.264 with yuv420p needs even dimensions)")
        if not 0 <= int(self.video_crf) <= 51:
            raise ValueError("video_crf must be between 0 and 51")
        if int(self.video_fps) < 1:
            raise ValueError("video_fps must be >= 1")
        if self.n_frames is not None and int(self.n_frames) < 2:
            raise ValueError("n_frames must be >= 2 (first and last frame), or None to use png_every")
        if not float(self.run_time_factor) > 0.0:
            raise ValueError("run_time_factor must be > 0 (1.0 = the default run length)")
        for k in ("relax_window_turnovers", "relax_max_time_factor", "relax_teff_tol", "relax_teff_error",
                  "relax_flux_tol", "relax_structure_tol", "relax_entropy_tol", "relax_vrms_tol", "relax_pmode_tol",
                  "relax_mass_tol", "relax_radius_tol", "relax_trend_sigma", "snapshots_per_turnover"):
            if not float(getattr(self, k)) > 0.0:
                raise ValueError(f"{k} must be > 0")
        if float(self.relax_skip_turnovers) < 0.0:
            raise ValueError("relax_skip_turnovers must be >= 0")
        if float(self.average_turnovers) < 0.0 or float(self.average_max_extra) < 0.0:
            raise ValueError("average_turnovers and average_max_extra must be >= 0 (0 = off)")
        if not float(self.average_margin) >= 1.0:
            raise ValueError("average_margin must be >= 1 (1 = the relaxation limits themselves)")
        if int(self.relax_samples) < 20:
            raise ValueError("relax_samples must be >= 20")
        if int(self.relax_frame_stride) < 0:
            raise ValueError("relax_frame_stride must be >= 0 (0 = no relaxation pages)")
        if int(self.frame_workers) < 0:
            raise ValueError("frame_workers must be >= 0")
        if self.plots is None:
            self.plots = {k: True for k in PLOT_NAMES}
        else:
            given = (dict(self.plots) if hasattr(self.plots, "items")
                     else {k: True for k in ([self.plots] if isinstance(self.plots, str) else self.plots)})
            bad = [k for k in given if k not in PLOT_NAMES]
            if bad:
                raise ValueError(f"unknown plot name(s) {bad} in plots; the plots are {', '.join(PLOT_NAMES)}")
            on_default = hasattr(self.plots, "items")          # dict: names left out stay on; sequence: only those
            self.plots = {k: bool(given.get(k, on_default)) for k in PLOT_NAMES}
        if self.model_type not in ("auto", "box-in-star", "star-in-box"):
            raise ValueError("model_type must be 'auto', 'box-in-star' or 'star-in-box'")
        if int(self.global_n_rays) not in (14, 26):
            raise ValueError("global_n_rays must be 14 or 26")
        if not 1.05 < float(self.global_box_half_width) < 5.0:
            raise ValueError("global_box_half_width is in units of R1 and must be between 1.05 and 5")
        if not 0.0 < float(self.envelope_mass_fraction) < (0.95 if self.global_self_gravity else 1.0001):
            raise ValueError("envelope_mass_fraction must be in (0, 1] (below 0.95 with global_self_gravity: the core's "
                             "point mass is the rest of the stellar mass)")
        if not 0.02 < float(self.core_radius) < 0.6:
            raise ValueError("core_radius is in units of R1 and must be between 0.02 and 0.6")
        if self.hydro_scheme not in ("muscl", "weno5"):
            raise ValueError("hydro_scheme must be 'muscl' (MUSCL-Hancock + HLLC) or 'weno5' (WENO5-Z + HLLC-LM + SSP-RK3)")
        if self.rt_ray_sampling not in ("lookup", "linear"):
            raise ValueError("rt_ray_sampling must be 'lookup' or 'linear'")
        if int(self.rt_substeps) < 1:
            raise ValueError("rt_substeps must be >= 1 (1 = no sub-steps)")
        if self.rt_precision not in ("single", "double"):
            raise ValueError("rt_precision must be 'single' or 'double'")
        if self.rt_geometry not in ("auto", "plane-parallel", "spherical"):
            raise ValueError("rt_geometry must be 'auto', 'plane-parallel' or 'spherical'")
        if self.rt_geometry == "auto":
            # resolved here, so the rest of the code (and dataclasses.replace copies) see the actual geometry
            self.rt_geometry = "plane-parallel" if float(self.logg) >= RT_GEOMETRY_AUTO_LOGG else "spherical"
            self.rt_geometry_auto = True
        if int(self.n_mu) < 2:
            raise ValueError("n_mu must be >= 2 (a single inclination gives a flux ~13% too low)")
        if self.rt_geometry == "spherical" and int(self.n_tangent) < 1:
            raise ValueError("n_tangent must be >= 1 with rt_geometry 'spherical' (without tangent rays the radiation near "
                             "the horizon is missing: Teff up to several 100 K wrong)")
        if self.rt_geometry == "spherical" and int(self.n_phi) % 2:
            raise ValueError(f"rt_geometry 'spherical'{' (automatic for log g < 4.0)' if self.rt_geometry_auto else ''}"
                             f" needs an even n_phi (n_phi = {self.n_phi})")
        if self.s_bottom is not None and not (1.0e8 < float(self.s_bottom) < 1.0e11):
            raise ValueError("s_bottom is a specific entropy in erg/g/K (e.g. 1.87e9 for the Sun); None = 1D model "
                             "continued with mixing-length theory")
        if not float(self.match_teff_tol) > 0.0:
            raise ValueError("match_teff_tol must be > 0 [K]")
        if self.match_teff and not self.run_until_relaxed and self.model_type != "star-in-box":
            raise ValueError("match_teff = True needs run_until_relaxed = True (the entropy is corrected whenever the "
                             "model has settled, so the run length cannot be fixed in advance)")
        if not self.recenter_tol > 0.0:
            raise ValueError("recenter_tol must be > 0 [surface pressure scale heights]")
        if self.recenter_every is not None and not float(self.recenter_every) > 0.0:
            raise ValueError("recenter_every must be > 0 [s] (None = automatic)")
        if isinstance(self.alpha_mlt, str):
            if self.alpha_mlt.strip().lower() not in ("magic2015", "magic2015_sbot", "3d", "stagger", "magic2015_ds",
                                                      "magic2015_ssj", "3d_ds"):
                raise ValueError("alpha_mlt must be a number or 'magic2015' / 'magic2015_sbot' / 'magic2015_ds'")
        elif not (isinstance(self.alpha_mlt, (int, float)) and 0.1 <= float(self.alpha_mlt) <= 10.0):
            raise ValueError("alpha_mlt must be a mixing-length parameter (0.1-10) or 'magic2015'")
        if self.bottom_mlt_alpha is not None and not (0.1 <= float(self.bottom_mlt_alpha) <= 10.0):
            raise ValueError("bottom_mlt_alpha is a mixing-length parameter (0.1-10; None = the 1D model's 1.5)")

    @property
    def out_dir(self) -> str:
        return os.path.join(self.out_root, self.run_name)


def make_z_grid(cfg: "RunConfig", z_top: float):
    """Cell centres and widths (bottom first) of the stretched vertical grid with cfg.nz cells on [z_bottom, z_top]."""
    import numpy as np

    zf = np.linspace(cfg.z_bottom, z_top, 20001)
    zp = float(getattr(cfg, "dz_plateau_top", None) or 0.0)     # fine cells up to z = zp, then the top stretching
    f = (1.0 + (cfg.dz_ratio_deep - 1.0) * np.tanh(np.maximum(-zf, 0.0) / cfg.dz_width_deep) ** 2
         + (cfg.dz_ratio_top - 1.0) * np.tanh(np.maximum(zf - zp, 0.0) / cfg.dz_width_top) ** 2)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / f[1:] + 1.0 / f[:-1]) * np.diff(zf))])
    faces = np.interp(np.linspace(0.0, s[-1], cfg.nz + 1), s, zf)
    faces[0], faces[-1] = cfg.z_bottom, z_top
    return 0.5 * (faces[1:] + faces[:-1]), np.diff(faces)
