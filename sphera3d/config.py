"""Run configuration for the 3D LTE radiation-hydrodynamics code, box-in-a-star or star-in-a-box (cgs units unless noted)."""

import os
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

MM = 1.0e8  # 1 Mm in cm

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
    vmicro: float = 1.5             # [km/s], only used for the line opacities of the reference/binning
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
    # top at 0.55 Mm and dz_ratio_top = 2.5 (the higher automatic top only gets coarser thin upper layers)
    dz_ratio_top: Optional[float] = None
    dz_width_deep: Optional[float] = None   # [0.5 Mm]
    dz_width_top: Optional[float] = None    # [0.2 Mm]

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
    rt_geometry_auto: bool = False  # set by __post_init__: True when rt_geometry = "auto" chose the geometry

    # ---- hydrodynamics
    # "muscl": MUSCL-Hancock + HLLC (second order in space and time; the original scheme).
    # "weno5": WENO5-Z reconstruction + low-dissipation HLLC-LM fluxes + SSP-RK3 time integration (fifth order in
    #          space, third in time; less numerical diffusion, ~2-3x the hydro cost per step). Box in a star only:
    #          the star-in-a-box model always uses "muscl".
    hydro_scheme: str = "muscl"
    cfl: float = 0.40
    bottom_boundary: str = "closed"     # "closed" (wall + heating layer, robust) or "open" (inflow at fixed entropy)
    bottom_relax_depth: Optional[float] = None  # [0.4 Mm] closed bottom: depth of the layer relaxed to the adiabat
    bottom_relax_time: Optional[float] = None   # [60 s] relaxation time at the very bottom (weight -> 0 at relax_depth)
    # specific entropy of the deep adiabat [erg/g/K] fed in at the bottom. None = the 1D reference model's deep
    # adiabat (Teff then follows the 1D model); a number = that adiabat (initial interior + bottom heating layer),
    # so the resulting Teff is a prediction of the 3D model. The run prints the 1D model's value for comparison.
    s_bottom: Optional[float] = None
    radial_damping_time: Optional[float] = None   # [300 s] damping of the horizontally averaged v_z (radial p-modes); 0 = off
    perturbation_kms: float = 1.0   # rms of the random initial vertical-velocity seed [km/s]
    seed: int = 12345

    # ---- run control and output
    # times [s]: None = automatic: the solar value (in brackets) scaled with the star's dynamical time
    # t_u = H_p / sqrt(P / rho) at the surface (the Sun: 23 s), so every run covers the same number of t_u
    t_end: Optional[float] = None           # [3600 s] simulated time
    # PNG frames: n_frames frames evenly spaced in time, the first at t = 0 and the last at the end of the run
    # (a restart continues the same schedule). None = use png_every instead.
    n_frames: Optional[int] = 120
    png_every: Optional[float] = None       # [30 s] simulated time between PNG frames (only if n_frames is None)
    snapshot_every: Optional[float] = None  # [600 s] between restart snapshots (.npz)
    teff_average_fraction: float = 0.5   # Teff = time average over the last fraction of the run
    # multiplies the automatic run length t_end and snapshot interval (box in a star: 156 surface time units, the
    # Sun 60 min; star in a box: 40 dynamical times); 2.0 = twice as long. Ignored for t_end / snapshot_every set
    # explicitly. Physical relaxation and damping times are not affected.
    run_time_factor: float = 1.0
    frame_width: int = 1600         # [px] size of the PNG frames = size of the video (even numbers, for H.264)
    frame_height: int = 900         # [px]
    video_fps: int = 12             # frames per second of the MP4
    video_crf: int = 20             # H.264 constant rate factor: 0 = lossless, 18 ~ visually lossless, 23 = ffmpeg default, 51 = worst
    frame_workers: int = 2          # background processes drawing the PNG frames (0 = draw in the main process)
    use_gpu: bool = True
    run_name: str = "sun_64"
    # SPHERA folder (input data: gfall08oct17.dat, exomol_data/, physics_data/)
    work_dir: str = field(default_factory=lambda: os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # folder of the run folders <out_root>/<run_name>/ (a relative path is taken relative to work_dir)
    out_root: str = field(default_factory=lambda: os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"))
    cache_dir: str = field(default_factory=lambda: os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"))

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
        if int(self.frame_workers) < 0:
            raise ValueError("frame_workers must be >= 0")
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
        if self.rt_geometry not in ("auto", "plane-parallel", "spherical"):
            raise ValueError("rt_geometry must be 'auto', 'plane-parallel' or 'spherical'")
        if self.rt_geometry == "auto":
            # resolved here, so the rest of the code (and dataclasses.replace copies) see the actual geometry
            self.rt_geometry = "plane-parallel" if float(self.logg) >= RT_GEOMETRY_AUTO_LOGG else "spherical"
            self.rt_geometry_auto = True
        if self.rt_geometry == "spherical" and int(self.n_phi) % 2:
            raise ValueError(f"rt_geometry 'spherical'{' (automatic for log g < 4.0)' if self.rt_geometry_auto else ''}"
                             f" needs an even n_phi (n_phi = {self.n_phi})")
        if self.s_bottom is not None and not (1.0e8 < float(self.s_bottom) < 1.0e11):
            raise ValueError("s_bottom is a specific entropy in erg/g/K (e.g. 1.68e9 for the Sun); None = 1D adiabat")

    @property
    def out_dir(self) -> str:
        return os.path.join(self.out_root, self.run_name)


def make_z_grid(cfg: "RunConfig", z_top: float):
    """Cell centres and widths (bottom first) of the stretched vertical grid with cfg.nz cells on [z_bottom, z_top]."""
    import numpy as np

    zf = np.linspace(cfg.z_bottom, z_top, 20001)
    f = (1.0 + (cfg.dz_ratio_deep - 1.0) * np.tanh(np.maximum(-zf, 0.0) / cfg.dz_width_deep) ** 2
         + (cfg.dz_ratio_top - 1.0) * np.tanh(np.maximum(zf, 0.0) / cfg.dz_width_top) ** 2)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / f[1:] + 1.0 / f[:-1]) * np.diff(zf))])
    faces = np.interp(np.linspace(0.0, s[-1], cfg.nz + 1), s, zf)
    faces[0], faces[-1] = cfg.z_bottom, z_top
    return 0.5 * (faces[1:] + faces[:-1]), np.diff(faces)
