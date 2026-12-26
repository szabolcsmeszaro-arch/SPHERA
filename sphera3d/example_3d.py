"""Example script: compute a 3D LTE radiation-hydrodynamics model (box-in-a-star or star-in-a-box) (default: the Sun, 64^3).

Outputs are written to <output_dir>/<run_name>/ (default sphera3d/runs/<run_name>/):
``png/frame_*.png`` (progress frames), ``<run_name>.mp4`` (video of the frames), ``snapshots/*.npz``
(restart files), ``run.log``, ``summary.json`` (final Teff) and the MARCS/ATLAS9 files of the averaged model.
Input data are always taken from the SPHERA folder (the parent of sphera3d/, where sphera.py is); caches go to
sphera3d/cache/.
See sphera3d/README.md for the method.
"""

import os
import sys

# Where the run folders <run_name>/ are stored. None = sphera3d/runs; a relative path is taken relative to the
# SPHERA folder (e.g. "output_3d"); an absolute path is used as is (e.g. r"d:\models\3d"). Created if needed.
output_dir = None

SPHERA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # SPHERA folder (parent of sphera3d/)
if SPHERA_DIR not in sys.path:
    sys.path.insert(0, SPHERA_DIR)

# Set CPU thread/core count BEFORE importing sphera/numba (e.g. 4 or 8; None = all cores). Used by the 1D reference
# model and the opacity binning, and without a GPU by the whole 3D run (Numba kernels, cpu_numba.py)
cpu_cores = 8
if cpu_cores is not None:
    os.environ["NUMBA_NUM_THREADS"] = str(int(cpu_cores))
    os.environ["OMP_NUM_THREADS"] = str(int(cpu_cores))
    os.environ["MKL_NUM_THREADS"] = str(int(cpu_cores))

from sphera3d import MM, RunConfig, run_3d  # noqa: E402


def main() -> None:
    """Configure the star, the box and the output, and run one 3D model."""
    # Stellar parameters (they also set the 1D SPHERA reference model used for the opacity binning and start)
    teff = 4286                  # Effective temperature [K]
    logg = 1.66                   # Surface gravity log10(g [cm/s^2]) at tau_Ross = 1
    m_h = -0.52                     # Overall metallicity [M/H] [dex]
    alpha_m = 0.0                  # Alpha-element enhancement [alpha/M] [dex]
    c_m = 0.0                      # Carbon abundance offset [C/M] [dex]
    o_m = None                     # Optional oxygen [O/M] [dex] (None = follows [alpha/M])

    # Solar reference abundances; [M/H], [alpha/M], [C/M] and [O/M] are applied relative to this table:
    #   "ag89"   Anders & Grevesse (1989)                    "agss09" Asplund, Grevesse, Sauval & Scott (2009)
    #   "gs98"   Grevesse & Sauval (1998)                    "l09"    Lodders, Palme & Gail (2009)
    #   "l03"    Lodders (2003)                              "aag21"  Asplund, Amarsi & Grevesse (2021)
    #   "ags05"  Asplund, Grevesse & Sauval (2005)           "mb22"   Magg et al. (2022)
    #   "gas07"  Grevesse, Asplund & Sauval (2007) (MARCS)   "blp25"  Bergemann, Lodders & Palme (2025)
    solar_abundances = "gas07"     # default: GAS07, the composition of the MARCS 2008 grid

    # Fixed star/opacity settings
    vmicro = 1.5                   # Microturbulent velocity [km/s] (line opacities; each run prints its measured value)
    mass_msun = 1.0                # Stellar mass [Msun] (sets R1 and the radial gravity g(r) = G M / r^2)
    c12_c13 = 7.4                 # Carbon isotopic ratio 12C/13C (89.0 = solar)
    o16_o18 = 500.0                # Oxygen isotopic ratio 16O/18O (500.0 = solar)
    resolving_power = 20000.0      # Opacity-sampling resolution used to build the binned opacities
    n_opacity_bins = 12             # Number of opacity bins (wavelengths grouped by formation depth; edges evenly
                                   # spaced in log10 tau_Ross from 0 to -3). More bins = more accurate radiative
                                   # transfer, cost ~ proportional (4: 0, -1.5, -3; 6: 0, -0.75, ..., -3; 12: ...)

    # Available ExoMol molecules (31 total):
    #   Default 18: "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
    #               "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2"
    #   Additional 13 on demand:
    #               "CH4", "NH3", "CO2", "H2S", "AlO", "CrH", "TiH", "NaH",
    #               "SH", "CS", "HF", "HCl", "CaOH"
    molecules = [
        "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
        "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2",
    ]

    # Model type:
    #   "box-in-star": a box at the surface of the star (local model; settings under "Box" below).
    #   "star-in-box": the whole star in a cubic box (global model; settings under "Star in a box" below), for stars
    #                  too extended for a box at their surface (AGB stars, red supergiants). Teff, the radius and
    #                  the luminosity are results: the core is kept on its adiabat (s_bottom, or by default
    #                  the deep adiabat of a mixing-length envelope below the 1D model) and supplies whatever
    #                  energy the envelope carries away.
    #   "auto":        star-in-box when the box-in-star box would have to be limited by the curvature of the star
    #                  (surface pressure scale height H_p > ~0.012 R, e.g. log g < ~0 for cool giants), else box-in-star.
    model_type = "auto"

    # Star in a box (global model; grid nx^3, so nx = ny = nz; box/vertical-grid settings below are not used)
    global_box_half_width = 2.0    # Half of the box side [R] (R = tau_Ross = 1 radius of the 1D model; star at the centre)
    core_radius = 0.2              # Core radius [R]: gravity smoothed, kept on its adiabat and motions damped inside it
    luminosity_lsun = None         # Luminosity of the starting model's envelope [Lsun] (None = 4 pi R^2 sigma Teff^4)
    envelope_mass_fraction = 0.5   # Gas mass of the starting envelope / stellar mass (rest = the core's point mass)
    global_self_gravity = True     # Gas gravitates (monopole) + point mass for the core; False = point mass M only
    global_n_rays = 26             # Ray directions: 26 (axes, face and space diagonals) or 14 (axes, space diagonals; faster)
    global_radial_damping = None   # Damping time of the shell-averaged radial velocity [t_dyn] (None = 1; 0 = off: pulsation)

    # Box (z = height above the tau_Ross = 1 radius of the 1D model; the vertical grid is stretched: fine at the
    # surface, coarser at depth). None = automatic for any Teff/logg/mass: the solar box (in brackets) scaled with
    # the star's surface pressure scale height H_p, i.e. always 40 H_p wide and 17.3 H_p deep; the top at
    # log tau_Ross = -8 of the 1D model (continued above its top), so the 3D model covers log tau -6.9
    # (the run prints H_p and the resulting box; Arcturus: ~2600 Mm wide). Very extended stars (H_p not small
    # compared with the radius, e.g. logg < ~0.5) get a box limited to 0.5 R wide and 0.25 R deep, with a warning.
    nx, ny, nz = 128, 128, 128        # Number of cells in x, y, z. nz > 64: the extra vertical cells first refine the
                                   # layers above the surface at the same surface cell (time step; ~1.5x cost at
                                   # nz 96: the Sun's cells at +5 H_p 0.52 -> 0.16 H_p, uniform 0.094 H_p at nz 128),
                                   # then the whole grid
    box_width_mm = None            # Horizontal box size Lx = Ly [Mm]  [Sun: 6.0]
    z_bottom_mm = None             # Bottom of the box [Mm] (below the surface)  [Sun: -2.6]
    z_top_mm = None                # Top of the box [Mm]  [Sun: 1.15 = log tau_Ross -8 of the 1D model]. None =
                                   # automatic; a value is used as given (above the 1D model's top, log tau -6.9,
                                   # the atmosphere is continued isothermally). Much higher tops (log tau ~ -9) make
                                   # the thin top cells unstable

    # Numerics
    # Radiative transfer geometry:
    #   "plane-parallel": rays are straight lines in the box (the same inclination at every height). Fine for
    #                     dwarfs and the Sun, and the fastest.
    #   "spherical":      rays are straight lines through a spherical shell of radius R + z: they become more
    #                     radial with height, and n_tangent extra rays graze the upper layers. This includes the
    #                     geometric dilution of the radiation field in extended atmospheres (giants, supergiants).
    #                     Costs ~3-4x more radiative-transfer time (a 64^3 step ~2x longer).
    #   "auto":           plane-parallel for log g >= 4.0, spherical below (as geometry = "auto" in example.py).
    rt_geometry = "auto"           # "auto", "plane-parallel" or "spherical"
    # Number of rays (box in a star): 2 x n_mu x n_phi directions over the whole sphere (upwards and downwards),
    # e.g. 2 x 2 x 4 = 16; spherical adds n_tangent grazing rays. The radiative transfer cost is ~ proportional.
    # (Star in a box: global_n_rays above.)
    n_mu = 2                     # Gauss-Legendre ray inclinations per hemisphere (spherical: at the surface, z = 0)
    n_phi = 8                      # Ray azimuths per inclination (spherical: must be even)
    n_tangent = 8                  # Spherical only: grazing (tangent) rays
    rt_ray_sampling = "lookup"     # Opacity and emission on the rays (box and star in a box): "lookup" (default) = the
                                   # opacity tables looked up at the T, P, rho interpolated to the ray, with up to
                                   # rt_substeps steps between two levels;
                                   # "linear" = the scheme until 2026-12-22, only to reproduce or continue older runs
    rt_substeps = 4                # Largest number of sub-steps (used only where opacity or emission change steeply)
    rt_precision = "single"        # Arithmetic of the radiative transfer on the GPU (box in a star):
                                   # "single" (default) = 32 bit: ~3x faster time steps and less GPU memory; Teff
                                   #   differs by less than 0.01 K;
                                   # "double" = 64 bit. May be changed when a run is
                                   #   continued. CPU runs and the star in a box always use double precision
    # Hydrodynamics scheme (box in a star and star in a box; star-in-a-box runs until 2026-12-26 always used "muscl",
    # so continuing one of them needs "muscl"):
    #   "muscl": MUSCL-Hancock + HLLC Riemann solver: second order in space and time (the original scheme).
    #   "weno5": WENO5-Z reconstruction + low-dissipation HLLC-LM Riemann solver + 3rd-order Runge-Kutta: fifth
    #            order in space, third in time; less numerical diffusion (sharper granules and lanes at the same
    #            grid), ~2-3x the hydro cost per step (the radiative transfer usually dominates anyway).
    hydro_scheme = "weno5"         # "muscl" or "weno5"
    cfl = 0.4                      # Courant number of the explicit time step
    bottom_boundary = "open"       # "open" (default: inflows on the adiabat, total pressure held, zero net mass flux;
                                   # no heating layer) or "closed" (wall + heating layer)
    perturbation_kms = 3.0         # rms of the random initial vertical-velocity seed [km/s] (larger: convection starts
                                   # sooner, so the start-up dip of Teff is shallower and shorter); in cool dwarfs
                                   # it is limited automatically to the (slower) speed of the star's own convection
    seed = 12345                   # Random seed of the initial perturbation

    # Bottom entropy: the specific entropy [erg/g/K] of the deep adiabat fed in at the bottom of the box.
    # None = the 1D model continued below its bottom (log tau_Ross = 2) with mixing-length theory down to the box
    # bottom (every star; the Sun: 1.873e9). A number = that value. Teff is in both cases a prediction of the 3D
    # model; each run prints the MLT value and the old adiabatic one (Sun 1.678e9) for comparison.
    # Star in a box: None = a mixing-length envelope carrying the luminosity below the 1D model (recommended);
    # a number = an adiabatic interior of that entropy instead.
    s_bottom = None                # e.g. 1.85e9
    match_teff = False             # True: correct the bottom entropy (starting from s_bottom) in steps until the mean 3D
                                   # Teff agrees with the input teff; each correction restarts the relaxation test, so
                                   # the run takes longer. Needs run_until_relaxed = True (box in a star).
                                   # False: the entropy stays fixed and Teff is a prediction
    match_teff_tol = 10.0          # Allowed difference between the mean 3D Teff and the input teff [K]. Useful down to
                                   # the statistical error of the mean, up to ~0.2% of Teff (relax_teff_error)
    alpha_mlt = "magic2015"        # Mixing length alpha of the 1D reference model: "magic2015" (3D calibration of
                                   # Magic et al. 2015: Sun 1.975, Arcturus 1.85) or a number (e.g. 1.5)
    bottom_mlt_alpha = None        # Mixing length alpha of that continuation (None = the 1D model's alpha; larger =
                                   # lower bottom entropy, cooler 3D model)
    recenter_photosphere = True    # Shift the box when its photosphere (mean tau_Ross = 1) drifts more than
                                   # recenter_tol surface pressure scale heights from z = 0 (checked every
                                   # recenter_every s of stellar time; None = automatic run length / 12)
    recenter_tol = 0.5
    recenter_every = None

    # Run control. Times: None = automatic, the solar value (in brackets) scaled with the star's dynamical time
    # H_p / sqrt(P/rho) (the Sun: 23 s; Arcturus: ~12 000 s, ~3 weeks of stellar time and the same number of steps as
    # the Sun's hour), and longer in cool dwarfs, whose convection is slow: every star runs for at least as many
    # convective turnovers as the Sun (3000 K, log g 5.5: ~24 min instead of 3 min, ~8 times more steps).
    # Star in a box: 40 global dynamical times sqrt(R^3 / G M) (snapshots every 5). A number is used as given, in s.
    t_end = None                   # Simulated stellar time [s]  [Sun: 3600]
    run_time_factor = 1.0          # Multiplies the automatic run length (t_end = None) and frame interval:
                                   # 1.0 = default (Sun 60 min; star in a box 40 dynamical times), 2.0 = twice as long
    teff_average_fraction = 0.5    # Final Teff = time average over this last fraction of the run
    snapshots_per_turnover = 5.0   # Restart snapshots per convective turnover (also the snapshots the <3D> average
                                   # and its 1D files are made of: ~8 in the 2-turnover averaging window)
    use_gpu = True                 # Set False for CPU-only mode (also falls back to the CPU if no CUDA GPU)

    # Relaxation (relax.py). Every run ends with a relaxation report (also in summary.json) and draws relaxation
    # pages (png_relax1..3/relax1..3_NNNNN.png, their videos <run_name>_relax1..3.mp4) with the frames.
    # run_until_relaxed = True: run until all criteria are met over the last relax_window_turnovers convective
    # turnovers (box depth / v_z,rms), at most relax_max_time_factor x the automatic run length; t_end and
    # run_time_factor are then not used. More tolerances: relax_teff_error, relax_entropy_tol,
    # relax_vrms_tol, relax_pmode_tol, relax_mass_tol, relax_radius_tol, relax_trend_sigma (see the README).
    run_until_relaxed = True
    relax_window_turnovers = 2.0   # Test window [turnovers]
    relax_skip_turnovers = 0.5     # Turnovers before the window (start-up transient)
    relax_max_time_factor = 50.0   # Limit of a run_until_relaxed run [x the automatic run length]
    # Averaging phase (run_until_relaxed): once relaxed, the run goes on for average_turnovers turnovers without box
    # shifts, and only these are averaged (Teff, <3D> model, 1D files). At their end all criteria must hold over them
    # within average_margin x their limits; if not, the run goes on and the averaging window moves along (nothing
    # starts over) until they do, for at most average_max_extra more turnovers.
    average_turnovers = 2.0        # Length of the averaging phase [turnovers]; 0 = none: stop when relaxed and average
                                   # the test window
    average_margin = 1.5           # 1.0 = the limits themselves; larger = more tolerant of small fluctuations
    average_max_extra = 2.0        # 0 = always stop after average_turnovers (with a warning if no longer relaxed)
    relax_teff_tol = 0.002         # Teff steady: no trend beyond 2 sigma or this x Teff
    relax_flux_tol = 0.05          # Total energy flux constant with depth within this fraction
    relax_structure_tol = 0.004    # <T>(tau) steady (box in a star): change between the two halves of the window within
                                   # this x T (or 2.5 sigma). 0.005 for giants: their few large cells make <T> wander
                                   # slowly by ~0.4%, and with 0.002 (the code's default, for dwarfs such as the Sun)
    relax_frame_stride = 1         # Relaxation pages with every n-th frame (0 = none)
    run_name = "Arcturus"            # Output folder name: <output_dir>/<run_name>/
    continue_run = False           # True:  continue the run in this folder from its last snapshot, if that was made with
                                   #        the parameters set here (star, composition, opacities, box, grid, radiative
                                   #        transfer, hydro scheme; run length, relaxation test, frames and plots may
                                   #        differ). No snapshot yet: fresh run. Snapshot of other parameters: the run
                                   #        stops with a list of the differences and deletes nothing.
                                   # False: completely fresh run; DELETES the old frames and snapshots of this run_name

    # PNG frames and video
    n_frames = 1000                 # Number of PNG frames (= video frames), evenly spaced in time from t = 0 to the
                                   # end of the run, both included (the video lasts n_frames / video_fps seconds)
    frame_width = 2560             # Width of the PNG frames and of the video [px] (even number)
    frame_height = 1440             # Height of the PNG frames and of the video [px] (even number)
    video_fps = 30                 # Video frames per second
    video_crf = 20                 # H.264 quality (CRF): 0 = lossless, 18 ~ visually lossless, 23 = default, 51 = worst
    frame_workers = 8              # Background processes drawing the PNG frames (0 = draw in the main process)
    video_streaming = True         # Encode the videos while the run goes on (growing parts in video_parts/, joined
                                   # at the end); False = encode them from the PNG frames at the end of the run
    show_velocity_arrows = False    # Draw velocity arrows on the temperature slice of frame_*.png (False = hide)
    extra_movies_stride = 1        # Extra movies (tomography ... T_tau_phase below) with every n-th frame (0 = none)
    # Which plots to draw (False = skip it and its video; the relaxation report, the snapshots and the 1D files are
    # made in any case). The frame schedule (n_frames) and the strides above set when the drawn ones are drawn.
    plots = {
        "frames": True,              # png/frame_*.png + <run_name>.mp4: surface intensity, T slice, Teff history
        "relax1": False,              # png_relax1/relax1_*.png + _relax1.mp4: relaxation page 1, time series
        "relax2": False,              # png_relax2/relax2_*.png + _relax2.mp4: page 2, flux, structure, entropy (star in
                                     # a box: the relaxation criteria)
        "relax3": True,              # png_relax3/relax3_*.png + _relax3.mp4: page 3, the relaxation criteria (box in a
                                     # star only)
        "tomography": True,          # png_tomography/tomo_*.png + _tomography.mp4: T and v on surfaces of constant tau_Ross
        "cutaway3d": True,           # png_cutaway3d/cube_*.png + _cutaway3d.mp4: 3D cutaway and tau_Ross = 1 relief
        "hovmoller": True,           # png_hovmoller/hov_*.png + _hovmoller.mp4: time-height evolution of flux and velocity
        "T_tau_phase": True,         # png_T_tau_phase/phase_*.png + _T_tau_phase.mp4: T - log tau_Ross phase density
        "limb_darkening": True,      # png_limb_darkening/clv_*.png + _limb_darkening.mp4: oblique views & CLV (box only)
        "shocks_vorticity": True,    # png_shocks_vorticity/shk_*.png + _shocks_vorticity.mp4: Mach, shocks, vorticity (box)
        "power_spectrum": True,      # png_power_spectrum/pwr_*.png + _power_spectrum.mp4: granulation scales & spectra (box)
        "radiative_engine": True,    # png_radiative_engine/rad_*.png + _radiative_engine.mp4: Q_rad, entropy & n_e (box)
        "convection_budget": True,   # png_convection_budget/conv_*.png + _convection_budget.mp4: flux budget & buoyancy (box)
        "spectral_line": True,       # png_spectral_line/spec_*.png + _spectral_line.mp4: 3D line, bisector & Doppler (box)
        "plume_3d": True,            # png_plume_3d/plume_*.png + _plume_3d.mp4: 3D volumetric plumes, vortices & shocks (box)
        "isotherms_3d": True,        # png_isotherms_3d/iso_*.png + _isotherms_3d.mp4: 3D isotherm surfaces, 8 temps (box)
        "waves_stability": False,     # png_waves_stability/waves_*.png + _waves_stability.mp4: waves, rev. gran. & N^2 (box)
        "granule_census": True,      # png_granule_census/gran_*.png + _granule_census.mp4: granule segmentation & div_h (box)
        "multi_wavelength": True,    # png_multi_wavelength/mwl_*.png + _multi_wavelength.mp4: UV, RGB, H-band & CO 4.65 um (box)
        "mlt_thermo": False,          # png_mlt_thermo/mlt_*.png + _mlt_thermo.mp4: Gamma_1, nabla vs nabla_ad & v split (box)
        "temperature_slice": False,   # png_temperature_slice/tslice_*.png + _temperature_slice.mp4: T slice only, on black (box)
        "structure_1d_vs_3d": True,  # <run_name>_structure_1d_vs_3d.png (end of run): 1D model vs <3D> average
    }

    cfg = RunConfig(
        teff=teff,
        logg=logg,
        m_h=m_h,
        alpha_m=alpha_m,
        c_m=c_m,
        o_m=o_m,
        vmicro=vmicro,
        mass_msun=mass_msun,
        c12_c13=c12_c13,
        o16_o18=o16_o18,
        solar_abundances=solar_abundances,
        resolving_power=resolving_power,
        model_type=model_type,
        global_box_half_width=global_box_half_width,
        core_radius=core_radius,
        luminosity_lsun=luminosity_lsun,
        envelope_mass_fraction=envelope_mass_fraction,
        global_self_gravity=global_self_gravity,
        global_n_rays=global_n_rays,
        global_radial_damping=global_radial_damping,
        n_opacity_bins=n_opacity_bins,
        molecules=molecules,
        nx=nx,
        ny=ny,
        nz=nz,
        Lx=None if box_width_mm is None else box_width_mm * MM,
        Ly=None if box_width_mm is None else box_width_mm * MM,
        z_bottom=None if z_bottom_mm is None else z_bottom_mm * MM,
        z_top=None if z_top_mm is None else z_top_mm * MM,
        rt_geometry=rt_geometry,
        n_mu=n_mu,
        n_phi=n_phi,
        n_tangent=n_tangent,
        rt_ray_sampling=rt_ray_sampling,
        rt_substeps=rt_substeps,
        rt_precision=rt_precision,
        hydro_scheme=hydro_scheme,
        cfl=cfl,
        bottom_boundary=bottom_boundary,
        perturbation_kms=perturbation_kms,
        seed=seed,
        s_bottom=s_bottom,
        match_teff=match_teff,
        match_teff_tol=match_teff_tol,
        alpha_mlt=alpha_mlt,
        bottom_mlt_alpha=bottom_mlt_alpha,
        recenter_photosphere=recenter_photosphere,
        recenter_tol=recenter_tol,
        recenter_every=recenter_every,
        t_end=t_end,
        run_time_factor=run_time_factor,
        teff_average_fraction=teff_average_fraction,
        snapshots_per_turnover=snapshots_per_turnover,
        run_until_relaxed=run_until_relaxed,
        relax_window_turnovers=relax_window_turnovers,
        relax_skip_turnovers=relax_skip_turnovers,
        relax_max_time_factor=relax_max_time_factor,
        average_turnovers=average_turnovers,
        average_margin=average_margin,
        average_max_extra=average_max_extra,
        relax_teff_tol=relax_teff_tol,
        relax_flux_tol=relax_flux_tol,
        relax_structure_tol=relax_structure_tol,
        relax_frame_stride=relax_frame_stride,
        use_gpu=use_gpu,
        run_name=run_name,
        continue_run=continue_run,
        work_dir=SPHERA_DIR,
        **({} if output_dir is None else {"out_root": output_dir}),
        n_frames=n_frames,
        frame_width=frame_width,
        frame_height=frame_height,
        video_fps=video_fps,
        video_crf=video_crf,
        frame_workers=frame_workers,
        video_streaming=video_streaming,
        show_velocity_arrows=show_velocity_arrows,
        extra_movies_stride=extra_movies_stride,
        plots=plots,
    )

    print(f"[SPHERA-3D] Running Teff={teff:.0f} K, logg={logg:+.2f}, [M/H]={m_h:+.2f} on {nx}x{ny}x{nz} cells ...")
    summary = run_3d(cfg)
    print(
        f"[SPHERA-3D] Teff(3D) = {summary['teff_3d_K']:.1f} +/- {summary['teff_3d_std_K']:.1f} K | "
        f"{summary['frames']} frames, video: {summary['video']}"
    )
    rx = summary.get("relaxation")
    if rx:
        print(f"[SPHERA-3D] Relaxation: {'relaxed' if rx['relaxed'] else 'NOT relaxed'} "
              f"({sum(c['met'] for c in rx['criteria'].values())}/{len(rx['criteria'])} criteria met)")


if __name__ == "__main__":
    main()
