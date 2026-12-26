# SPHERA-3D

**SPHERA-3D** is the 3D LTE radiation-hydrodynamics (RHD) companion to the 1D **SPHERA** stellar atmosphere code. It simulates time-dependent surface convection, granulation, and radiative energy transport using SPHERA's own equation of state, chemical equilibrium, abundances, and opacity-binned atomic + molecular opacities—while remaining completely separate from `sphera/` (which it imports but never modifies).

SPHERA-3D supports two model geometries selected automatically by stellar extension:

* **Box-in-a-star** (local RHD): a Cartesian box spanning the superadiabatic convection zone and photosphere of main-sequence stars, subgiants, and giants ($\log g \gtrsim 0$, $H_p \lesssim 0.012\,R_1$), with plane-parallel or spherical long-characteristics radiative transfer.
* **Star-in-a-box** (global RHD): a full-star cubic simulation for extended AGB stars and red supergiants ($H_p \gtrsim 0.012\,R_1$), with monopole self-gravity and 26- or 14-direction lattice radiative transfer.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Outputs & Visualizations](#outputs--visualizations)
3. [Architecture & Module Reference](#architecture--module-reference)
4. [Box-in-a-Star Scaling & Vertical Grid](#box-in-a-star-scaling--vertical-grid)
5. [Equation of State & Chemistry](#equation-of-state--chemistry)
6. [Hydrodynamics & Boundary Conditions](#hydrodynamics--boundary-conditions)
7. [Bottom Entropy & Predicting $T_\mathrm{eff}$](#bottom-entropy--predicting-t_mathrmeff)
8. [Opacity Binning & Radiative Transfer](#opacity-binning--radiative-transfer)
9. [Global Star-in-a-Box Model](#global-star-in-a-box-model)
10. [Relaxation Diagnostics & Automatic Stopping](#relaxation-diagnostics--automatic-stopping)
11. [1D Averaging, MARCS/ATLAS9 Export & Structure Comparison](#1d-averaging-marcsatlas9-export--structure-comparison)
12. [Configuration Reference (`RunConfig`)](#configuration-reference-runconfig)
13. [Backends, GPU Memory & Performance](#backends-gpu-memory--performance)
14. [Physical Data & Known Limitations](#physical-data--known-limitations)
15. [References](#references)

---

## Quick Start

### Dependencies

SPHERA-3D uses the same Python environment as 1D SPHERA (see the root `README.md`):

* **Required:** `numpy`, `scipy`, `matplotlib`, `Pillow` (plus `h5py` for ExoMolOP `.h5` cross-section tables).
* **Video creation (MP4 animations & live streaming):** requires `imageio` and `imageio-ffmpeg`:

  ```bash
  pip install imageio imageio-ffmpeg
  ```

* **GPU acceleration (recommended):** `cupy` (matching your CUDA toolkit; falls back cleanly to CPU if absent or `use_gpu=False`).
* **CPU acceleration:** `numba` (multi-threaded compiled kernels for both hydrodynamics and radiative transfer; falls back to vectorized NumPy if absent or if `SPHERA3D_NUMBA=0`).

### Running the Example Script

Edit the top of `sphera3d/example_3d.py` to select a preset star (Sun, Arcturus, warm/cool dwarf, giant, AGB star) or customize parameters, then run from the repository root:

```bash
python -m sphera3d.example_3d
```

### Programmatic Usage

```python
from sphera3d import RunConfig, run_3d

if __name__ == "__main__":
    cfg = RunConfig(
        teff=5777.0,
        logg=4.44,
        m_h=0.0,
        nx=64, ny=64, nz=64,
        hydro_scheme="weno5",
        n_opacity_bins=8,
        n_phi=8,
        run_until_relaxed=True,
        run_name="sun_64",
    )
    summary = run_3d(cfg)
    print(f"Teff(3D) = {summary['teff_3d_K']:.1f} +/- {summary['teff_3d_std_K']:.1f} K")
```

> **Windows multiprocessing note:** Always guard `run_3d(cfg)` inside `if __name__ == "__main__":` when `frame_workers > 0` (default `2`), because Windows spawns worker processes by re-importing the main script. If the guard is missing, SPHERA-3D detects this safely before touching the output folder and raises an informative error.

### Fresh Runs vs. Restarts

* **Fresh run:** Starting a run with an existing `run_name` clears previous `png/frame_*.png`, `png_relax1..3/relax*_*.png`, `png_tomography/tomo_*.png`, `png_cutaway3d/cube_*.png`, `png_hovmoller/hov_*.png`, `png_T_tau_phase/phase_*.png`, `video_parts/*.part*.mp4*`, and `snapshots/snap_*.npz` in that run folder, and starts a fresh `run.log`.
* **Continuing automatically (`continue_run = True`, in `example_3d.py` or `RunConfig`):** The run continues from the last snapshot in the run folder if that snapshot was made with the current parameters (star, composition, opacities, box, grid, boundaries, radiative transfer, hydro scheme, starting perturbation). Run length, relaxation test, frames, plots, videos and CPU/GPU may differ; changes of `cfl` and `recenter_*` are allowed and reported.
  * *No snapshot yet:* a fresh run starts.
  * *The snapshot belongs to other parameters:* the run stops with a list of the differences; nothing is deleted.
  * *Damaged newest snapshot:* renamed to `*.damaged`, and the one before it is used.
  * *Snapshots without stored parameters (before 2026-12-22):* compared with the start of `run.log` and the grid; the parameters that cannot be checked are printed.
  * *Snapshots of an older physics version of the code:* continued with a warning: the run first adjusts to the new opacities, so only averages over later times belong to the new version.
  With `continue_run = False` (default) every run is a fresh run.
* **Restart from a chosen snapshot:** Pass it to `run_3d(cfg, restart_from=...)` (no parameter check; takes precedence over `continue_run`):

```python
if __name__ == "__main__":
    run_3d(cfg, restart_from="sphera3d/runs/sun_64/snapshots/snap_0003600s.npz")
```

A restart restores the 3D hydrodynamic state, simulation time, step count, diagnostic histories, open-bottom reference pressures (`P_bot`), and relaxation history (`rx_*` arrays); appends new frames and log entries without overwriting earlier ones; and concatenates streamed video parts across sessions. Frames drawn between the last snapshot and the stop stay, so the video steps back by that much stellar time where the runs join.

---

## Outputs & Visualizations

Every run writes into `<out_root>/<run_name>/` (default `sphera3d/runs/<run_name>/`):

| Path | Description |
|---|---|
| `<run_name>.mp4` | Main H.264 animation (16:9 Observatory Dark theme) |
| `png/frame_NNNNN.png` | Individual main-movie frames |
| `<run_name>_relax1.mp4` … `_relax3.mp4` | Relaxation diagnostic movies (3 pages for box-in-a-star; 2 pages for star-in-a-box) |
| `png_relaxP/relaxP_NNNNN.png` | Individual relaxation diagnostic pages (`png_relax1/`, `png_relax2/`, `png_relax3/`) |
| `<run_name>_tomography.mp4` | Optical-depth tomography movie ($T$ & $v_z$ on 4 $\log_{10}\tau_\mathrm{Ross}$ planes for box; full-sphere Mollweide $T$ & $v_r$ maps for global) |
| `<run_name>_cutaway3d.mp4` | 3D cutaway (box or spherical octant cutaway) + 3D $\tau_\mathrm{Ross} = 1$ optical-surface relief movie (box: heights relative to the mean height, on a $z$ axis fixed for the run) |
| `<run_name>_hovmoller.mp4` | Time–height / time–radius (Hovmöller) wave, convective flux/luminosity, and radial-oscillation movie |
| `<run_name>_T_tau_phase.mp4` | 2D $T$–$\log_{10}\tau_\mathrm{Ross}$ phase-space density movie with upflow/downflow (outflow/inflow) split |
| `<run_name>_limb_darkening.mp4` | Oblique granulation views ($\mu = 1.0, 0.7, 0.4, 0.2$), center-to-limb darkening & contrast (contrast axis fixed for the run; box-in-a-star) |
| `<run_name>_shocks_vorticity.mp4` | Mach number ($\mathrm{Ma}=1$ sonic contour), compression $-\nabla\cdot\mathbf{v}$, surface vorticity $\omega_z$, and $P_\mathrm{turb}/P_\mathrm{gas}$ (box-in-a-star) |
| `<run_name>_power_spectrum.mp4` | Granulation & kinetic-energy power spectra ($k^{-5/3}$), scale-vs-depth spectrogram, filling factor & brightness–velocity joint PDF (box-in-a-star) |
| `<run_name>_radiative_engine.mp4` | Radiative cooling/heating $Q_\mathrm{rad}/\rho$, specific entropy plumes $s$, and electron-density ionization front $\log_{10} n_e$ (box-in-a-star) |
| `<run_name>_convection_budget.mp4` | Enthalpy flux, buoyancy work, subsurface kinetic-energy flux map, and vertical energy-flux budget (box-in-a-star) |
| `<run_name>_spectral_line.mp4` | Synthetic 3D LTE spectral line profiles (vs. 1D static), C-shape line bisectors, line-core Dopplergram, and granule/lane split (box-in-a-star) |
| `<run_name>_plume_3d.mp4` | 3D volumetric ray-cast subsurface convection plumes, 3D vortex tubes ($|\boldsymbol{\omega}|$), and supersonic shock pockets (box-in-a-star) |
| `<run_name>_isotherms_3d.mp4` | 3D volumetric ray-cast temperature isotherm surfaces (8 log-spaced temperatures covering the full range, 4 per panel; box-in-a-star) |
| `<run_name>_waves_stability.mp4` | Acoustic pressure perturbations $\delta P/\langle P\rangle$, reverse granulation $\delta T/\langle T\rangle$, correlation flip, and Brunt–Väisälä / acoustic cutoff cavities (box-in-a-star) |
| `<run_name>_granule_census.mp4` | Automated periodic granule segmentation, horizontal divergence $\nabla_h\cdot\mathbf{v}_h$, equivalent-diameter distribution vs. $10\,H_p$ (counts on a fixed axis, 0–8), and size–brightness–upflow scaling (box-in-a-star) |
| `<run_name>_multi_wavelength.mp4` | Square Near-UV ($350\text{ nm}$), true-color RGB (CIE 1931, standard sRGB; average surface at full brightness, so the granulation contrast is compressed), Near-IR H-band ($1.64\,\mu\mathrm{m}$ $\mathrm{H}^-$ minimum) & CO fundamental band ($4.65\,\mu\mathrm{m}$, upper photosphere) surface maps, contrast vs. $\lambda$, and intensity contribution functions $C_I(\lambda, z)$ (box-in-a-star) |
| `<run_name>_mlt_thermo.mp4` | Corrugated H-ionization adiabatic index $\Gamma_1(x, z)$, 3D mean $\nabla$ vs. EOS $\nabla_\mathrm{ad}$, $\langle\Gamma_1\rangle(z)$, and upflow/downflow velocity asymmetry (box-in-a-star) |
| `<run_name>_temperature_slice.mp4` | The temperature slice ($y = 0$) of the main movie alone, in its true proportions on a black background, without text, axes, lines or color bar (box-in-a-star) |
| `png_<type>/*.png` | Per-type PNG directories (`png_tomography/`, `png_cutaway3d/`, `png_hovmoller/`, `png_T_tau_phase/`, `png_limb_darkening/`, `png_shocks_vorticity/`, `png_power_spectrum/`, `png_radiative_engine/`, `png_convection_budget/`, `png_spectral_line/`, `png_plume_3d/`, `png_isotherms_3d/`, `png_waves_stability/`, `png_granule_census/`, `png_multi_wavelength/`, `png_mlt_thermo/`, `png_temperature_slice/`) |
| `video_parts/*.partNNN.mp4` | Live fragmented MP4 streams written during the run and losslessly joined at the end |
| `<run_name>_3d_average.mod` | Time- and space-averaged $\langle\mathrm{3D}\rangle$ model in MARCS format |
| `<run_name>_3d_average.atm` | Time- and space-averaged $\langle\mathrm{3D}\rangle$ model in ATLAS9 format |
| `<run_name>_structure_1d_vs_3d.png` | 8-panel comparison of the 1D SPHERA reference model against the $\langle\mathrm{3D}\rangle$ average |
| `snapshots/snap_NNNNNNNs.npz` | Full 3D restart snapshots (`rho`, `vx`, `vy`, `vz`, `e`, `T`, `P`, `ne` = electron density [cm^-3] from the EOS table, grid, `hist`, `P_bot`, `rx_*`, `params` = the run's parameters as JSON) |
| `summary.json` | Machine-readable run summary ($T_\mathrm{eff}$, fluxes, scaling, re-centring log, relaxation status, paths, full config). `model_1d_average.velocities_3d`: micro- and macroturbulence measured in the 3D model over the averaging window, at each $\log\tau_\mathrm{Ross}$ and as one value for $-3 \ldots -0.5$: the spread $\sqrt{2}\,\sigma$ of the vertical (radial) velocity within the formation range of a line in one column (`vmicro`) and of the mean velocities between columns (`vmacro`). Motions below the grid size are missing, so `vmicro` is rather too low, especially on coarse grids and in star-in-a-box models |
| `run.log` | Complete mirrored stdout log |

All PNG images are plain RGB without a transparency channel (since 2026-12-24; before RGBA): the same pixels in ~6% smaller files. Runs that mix both kinds (continued runs) can be made into one video.

### Shared Cache (`sphera3d/cache/`)

Expensive microphysics tables are built once and shared across all runs with matching stellar parameters, abundances, molecules, bin definitions, and version of SPHERA's physics (`PHYSICS_VERSION` in `sphera/version.py`; after a physics update the reference model and opacity tables are computed again, once per star):

* `reference_1d_*.npz` — 1D SPHERA reference model atmosphere (including $\chi_\mathrm{Ross}$, $\mathrm{RHOX}$, $P_\mathrm{rad}$, $g_\mathrm{rad}$).
* `opacity_bins_*.npz` — Binned Rosseland/Planck opacity tables and bin Planck source functions $S_b(T)$.
* `mono_opacity_*.npz` — SPHERA opacities (4-group $k$-distribution) of the 16 narrow bands of the multi-wavelength figure (built only when that figure is on, about a minute).
* `eos_table_*.npz` — Tabulated 3D $(\log_{10}\rho, \log_{10}(e + e_\mathrm{off})) \to (T, P, \Gamma_1, s)$ EOS table.

### Main Animation & Live Video Streaming

* **Main frames (`viz.py`):** Rendered in an Observatory Dark theme at `frame_width x frame_height` (default `1600 x 900`, 16:9 canvas with fixed panel geometry so axes never jitter). Box-in-a-star frames display:
  1. **Top-left:** Vertical emergent bolometric intensity $I(\mu = 1)$ (`afmhot`) with RMS intensity contrast $\delta I_\mathrm{rms}$.
  2. **Top-middle:** Vertical slice ($y = 0$) of $\log_{10} T$ (`magma`), overlaid with the $\tau_\mathrm{Ross} = 1$ optical surface contour and velocity quiver arrows.
  3. **Top-right & bottom-right:** $T_\mathrm{eff}(t)$ (with nominal 1D $T_\mathrm{eff}$ reference) and velocity evolution ($v_\mathrm{rms}$ and surface $v_{z,\mathrm{rms}}$).
* **Extra diagnostic movies (`viz_extra.py`):** Enabled by default (`extra_movies_stride = 1`; set `0` to disable) for both box-in-a-star and global star-in-a-box runs. All four movies reuse a single GPU/CPU optical-depth pass per frame and transfer only compact 2D slices/histograms to background worker processes.
* **Streaming encoding (`VideoStreams`):** By default (`video_streaming = True`), each movie is piped to an open `ffmpeg` H.264 process as soon as a frame finishes rendering, writing playable fragmented MP4 segments (`video_parts/*.partNNN.mp4`). At run completion—or even if interrupted—the parts are concatenated without re-encoding (`-c copy -movflags +faststart`). If streaming fails or is disabled, `ffmpeg` encodes directly from the PNGs at the end.

---

## Architecture & Module Reference

All 28 Python modules in `sphera3d/`:

| Module | Responsibility |
|---|---|
| `__init__.py` | Public API (`RunConfig`, `run_3d`, `MM`) |
| `config.py` | `RunConfig` dataclass, vertical stretched grid generator (`make_z_grid`), defaults |
| `scaling.py` | Automatic box size, run duration, internal parameters, table range sizing, and `model_type` selection |
| `backend.py` | NumPy/CuPy device selection, GPU memory-pool capping, memory release between runs, timing helpers |
| `restart.py` | `continue_run`: finds the last snapshot and checks it against the parameters; snapshot writing |
| `run.py` | Main driver loop for box-in-a-star runs (setup, time integration, re-centring, snapshots, outputs) |
| `run_global.py` | Main driver loop for global star-in-a-box runs |
| `example_3d.py` | Ready-to-run showcase script with presets (Sun, Arcturus, dwarfs, giants, AGB star) |
| `eos_table.py` | Builds and caches the $(\log_{10}\rho, \log_{10}(e + e_\mathrm{off}))$ EOS + entropy table from 1D SPHERA's EOS |
| `opacity_bins.py` | Computes/caches the 1D reference model, formation-depth opacity bins, Planck/Rosseland tables, and analytic Planck tails |
| `teff_match.py` | `match_teff`: when and by how much the bottom entropy is corrected |
| `mono_opacity.py` | Computes/caches the narrow-band opacities (UV to the $4.65\,\mu\mathrm{m}$ CO band) of the multi-wavelength figure |
| `initial.py` | Box-in-a-star initial stratification (1D model + Henyey MLT or adiabatic interior + isothermal top + velocity seed) |
| `initial_global.py` | Star-in-a-box initial stratification (self-gravitating MLT envelope matched to `envelope_mass_fraction` + core adiabat) |
| `hydro.py` | `Hydro3D`: finite-volume MUSCL-Hancock + HLLC hydrodynamics, well-balanced gravity, open/closed boundaries, re-centring |
| `hydro_weno.py` | Higher-order box-in-a-star hydro step: stretched-grid WENO5-Z + low-Mach HLLC-LM + SSP-RK3 (NumPy/CuPy) |
| `hydro_global.py` | Global star-in-a-box hydrodynamics: well-balanced 3D gravity, monopole self-gravity, core adiabat/drag, radial damping |
| `hydro_global_weno.py` | Higher-order star-in-a-box hydro step: WENO5-Z + low-Mach HLLC-LM + SSP-RK3 with the well-balanced pressure ratio $P/P_0$ (NumPy/CuPy reference version) |
| `gpu_hydro.py` | Fused CuPy/CUDA RawKernels for MUSCL-Hancock + HLLC and open/closed boundaries |
| `gpu_hydro_weno.py` | Fused CuPy/CUDA RawKernels for stretched-grid WENO5-Z + HLLC-LM + SSP-RK3 |
| `gpu_hydro_global.py` | Fused CuPy/CUDA RawKernels of the star-in-a-box WENO5 step |
| `rt.py` | Plane-parallel tilted-grid long-characteristics RT solver (`q = I - S`, flux/heating blending, vertical intensity) |
| `rt_spherical.py` | Spherical impact-parameter long-characteristics RT solver (core + tangent rays, exact moment-matched weights) |
| `rt_global.py` | Global 26- or 14-direction lattice long-characteristics RT solver with conservative face-flux heating & nonlinear implicit update |
| `gpu_rt.py` | Chunked CuPy/CUDA RawKernels for plane-parallel and spherical RT + persistent `WorkBuffers` |
| `gpu_ops.py` | Shared fused CuPy/CUDA kernels (EOS/opacity/Planck table interpolation, diffusion-limited radiative $\lambda$, energy-consistent update) |
| `cpu_numba.py` | Multi-threaded Numba CPU kernels matching the CUDA paths for MUSCL, WENO5 (box in a star and star in a box), open/closed boundaries, and plane-parallel/spherical RT |
| `rad_update.py` | Energy-consistent split implicit radiative heating update (`Q_eff = (Q - dt lam H) / (1 + dt lam)`) |
| `relax.py` | `BoxSampler`, `GlobalSampler`, `RelaxTracker`, autocorrelation error estimation, stopping checks, and relaxation diagnostic pages |
| `export1d.py` | $\langle\mathrm{3D}\rangle_\tau$ (box) and 512-ray $\langle\mathrm{3D}\rangle_\tau$ (global) averaging + MARCS `.mod` and ATLAS9 `.atm` export |
| `compare1d.py` | End-of-run 8-panel 1D SPHERA vs. $\langle\mathrm{3D}\rangle$ atmospheric structure comparison plot |
| `viz.py` | Observatory Dark frame rendering (box & global), multiprocessing `FrameWriter`, live `VideoStreams`, and `make_video` |
| `viz_extra.py` | Four additional time-evolving 3D diagnostic movies (tomography, 3D cutaway + $\tau=1$ relief, Hovmöller, $T$–$\log\tau$ phase) |

---

## Box-in-a-Star Scaling & Vertical Grid

When geometric and timing parameters are left at `None` (default), `scaling.py` derives them from the 1D reference model's surface pressure scale height $H_p = P / (\rho g)$ and dynamical time $t_u = H_p / \sqrt{P/\rho}$ at $\tau_\mathrm{Ross} = 1$:

* **Horizontal extent:** $L_x = L_y = 40\,H_p$ (about $6\text{ Mm}$ for the Sun, spanning ~4–5 granules across).
* **Bottom depth:** $z_\mathrm{bottom} = -17.3\,H_p$ (about $-2.6\text{ Mm}$ for the Sun, ~7 scale heights below the photosphere).
* **Top height:** $z_\mathrm{top}$ is placed at $\log_{10}\tau_\mathrm{Ross} = -8$ of the (isothermally extended) 1D reference model (about $+1.1\text{ Mm}$ for the Sun), with an automatic safety margin if the 1D model ends earlier.
* **Gravity profile:** Exact radial inverse-square gravity $g(z) = G M / (R_1 + z)^2$ where $R_1 = r(\tau_\mathrm{Ross} = 1)$ from the 1D model (MARCS convention; Gustafsson et al. 2008).
* **Curvature switch (`model_type = "auto"`):** If $H_p$ exceeds $\sim 0.012\,R_1$ (roughly $\log g \lesssim 0$, such as AGB stars and red supergiants), a local box would span an unphysical fraction of the stellar radius, so SPHERA-3D automatically switches to the global **star-in-a-box** model.
* **Automatic run time:** Scaled proportionally to $t_u$ (`3600 s` for the Sun $\times$ `run_time_factor`; ~30 days for Arcturus), and lengthened where convection is slow for the star's size: the expected convective speed goes as $(\sigma T_\mathrm{eff}^4/\rho)^{1/3}$, and the run must cover as many turnovers as the Sun's (about 2.4). A red dwarf (3000 K, $\log g = 5.5$) then runs ~8 times longer than with the scaling by $t_u$ alone (until 2026-12-25: a third of a turnover). An explicit `t_end` is used as given.

### Stretched Vertical Grid (`make_z_grid`)

Convection cells and the optical transition around $\tau_\mathrm{Ross} = 1$ require fine vertical resolution near $z = 0$, whereas the deep interior has a much larger pressure scale height. `make_z_grid` constructs a smoothly stretched grid with cell heights $\Delta z_k$:

* **Baseline (`nz <= 64`):** Finest spacing near $z = 0$, stretching smoothly downward by `dz_ratio_deep` (default `6.0`) and upward by `dz_ratio_top` (default auto-chosen from the domain height).
* **Higher vertical resolution (`nz > 64`):** Extra vertical cells first form a uniform fine-resolution **surface plateau** extending from $z = 0$ up to `dz_plateau_top` (default $2\,H_p$ above $z = 0$), and once the plateau is well resolved, reduce the top stretching toward uniform spacing—concentrating resolution where radiative cooling and granulation driving peak.

---

## Equation of State & Chemistry

`eos_table.py` precomputes a 2D table covering the full $(\rho, e)$ envelope of the star (including the 1D model, its mixing-length and adiabatic interior extensions to $1.1\,z_\mathrm{bottom}$, and its isothermal top):

* **Microphysics:** Calls 1D SPHERA's full Saha ionization + molecular equilibrium solver (`sphera.eos_chemistry`), including $\text{H}_2$ dissociation, $\text{H}/\text{He}/\text{metal}$ ionization, and all configured molecules.
* **Variables:** Specific internal energy $e$ includes thermal, ionization, and molecular dissociation energy (shifted by a positive constant `e_off` so $\log_{10}(e + e_\mathrm{off})$ is strictly positive everywhere). Table axes are uniform in $(\log_{10}\rho, \log_{10}(e + e_\mathrm{off}))$ and return $(T, P, \Gamma_1, s)$ via fast bilinear interpolation on GPU or CPU.
* **Specific entropy $s$:** Integrated on the EOS's native $(T, P)$ grid using $T\,\mathrm{d}s = \mathrm{d}e + P\,\mathrm{d}(1/\rho)$ (along the $4000\text{ K}$ isotherm using $P\,\mathrm{d}V = \mathrm{d}(PV) - \langle PV\rangle\,\mathrm{d}\ln P$ to handle $\mu$ variation across $\text{H}_2$ formation, then along every isobar) and mapped onto $(\rho, e)$. Zero point: Sackur–Tetrode monatomic $\text{H} + \text{He}$ entropy at $4000\text{ K}$, $1\text{ dyn cm}^{-2}$ (nuclear spins excluded). Path-independence checks agree to $\sim 10^{-4}$ (median) and $\lesssim 10^{-3}$ at the box bottom. Compare entropy *differences* across codes rather than absolute zero points.
* **Floors:** A hard temperature floor $T_\mathrm{floor}$ (5% in $\log_{10} T$ inside the lowest tabulated edge) prevents out-of-table cooling in extreme rarefactions, and a relative density floor `RHO_FLOOR_REL = 0.01` ($\times$ layer horizontal mean) prevents cell evacuation. The mass and energy they add are tracked and reported (with a warning if floor energy exceeds $1\%$ of radiated energy).

---

## Hydrodynamics & Boundary Conditions

SPHERA-3D solves the 3D compressible Euler equations with vertical gravity $g(z)$ and radiative heating $Q_\mathrm{rad}$:

$$
\frac{\partial \rho}{\partial t} + \nabla\cdot(\rho \mathbf{v}) = 0, \qquad
\frac{\partial (\rho \mathbf{v})}{\partial t} + \nabla\cdot(\rho \mathbf{v}\mathbf{v} + P\mathbf{I}) = -\rho g\,\hat{\mathbf{e}}_z, \qquad
\frac{\partial E}{\partial t} + \nabla\cdot\!\left[(E + P)\mathbf{v}\right] = -\rho g v_z + Q_\mathrm{rad}
$$

where $E = \rho(e + \tfrac{1}{2}|\mathbf{v}|^2)$.

### Numerical Schemes (`hydro_scheme`)

| Scheme | Reconstruction | Riemann Solver | Time Integration | Notes |
|---|---|---|---|---|
| `"muscl"` (default) | 2nd-order van Leer primitive slopes | HLLC | Unsplit MUSCL-Hancock (2nd order) | Fast, robust; used in both box-in-a-star and star-in-a-box |
| `"weno5"` | 5th-order WENO-Z (exact non-uniform stretched-grid weights in $z$) | Low-Mach HLLC-LM | 3rd-order SSP-RK3 | Lower numerical diffusion; sharper granules & downflow lanes; box-in-a-star, and star-in-a-box since 2026-12-26 (before, the star in a box always used MUSCL) |

* **Hydrostatic well-balancing:** In $z$, pressure is reconstructed as its deviation from discrete hydrostatic equilibrium, $P_{k+1} - P_k = -\tfrac{1}{2}(\rho_k g_k \Delta z_k + \rho_{k+1} g_{k+1} \Delta z_{k+1})$, paired with face-flux gravitational work. A hydrostatic atmosphere remains at rest (residual velocities $\lesssim 10^{-7}\,c_s$), also with cells up to 1.9 local pressure scale heights thick at the top.
* **Low-Mach HLLC-LM (`"weno5"`):** Uses the plain HLLC mass flux $S^*\rho^*_K$ (preserving pressure-velocity coupling that damps odd-even checkerboards at $u \to 0$) while scaling only the acoustic velocity-jump part of the star pressure, around the impedance-weighted mean $p_z = (z_L p_R + z_R p_L)/(z_L + z_R)$, $z_K = |\rho_K (S_K - u_K)|$:
  $$p^*_\mathrm{LM} = p_z + \phi\left(p^*_\mathrm{HLLC} - p_z\right) = p_z + \phi\,\frac{z_L z_R (u_L - u_R)}{z_L + z_R}, \qquad \phi = \sin\!\left(\min\!\left(1,\,\frac{\mathrm{Ma}}{0.1}\right)\frac{\pi}{2}\right).$$
  This eliminates excessive low-Mach acoustic dissipation in deep subsonic convection while reverting smoothly to full HLLC for $\mathrm{Ma} \ge 0.1$ and shocks.
* **Face positivity:** Reconstructed face densities and pressures are floored at `FACE_FLOOR = 0.1` times the cell value (with WENO5 falling back to first-order hydrostatic states if any face state is invalid).

### Boundaries, Re-centring & Mode Damping

* **Horizontal ($x, y$):** Periodic.
* **Top ($z_\mathrm{top}$):** Open for outflows ($v_z > 0$: velocities copied) and closed/reflecting for inflows ($v_z \le 0$: $v_z$ mirrored; cf. Chen et al. 2023), with ghost densities set in discrete hydrostatic equilibrium at the top cell's $e$.
* **Bottom, `"open"` (default):** Inflow/outflow boundary with no artificial heating layer:
  * **Inflows ($v_z > 0$):** Enter on the prescribed deep adiabat $s = s_\mathrm{bottom}$ with $v_x = v_y = 0$; $(\rho_g, e_g)$ is solved directly on the tabulated adiabat via 6 Newton iterations so that total pressure $P_g + m_g^2/\rho_g = P_\mathrm{bot}$ matches the held boundary total pressure.
  * **Outflows ($v_z \le 0$):** Leave freely with the bottom cell's $(v_x, v_y)$, on their own adiabat: $(\rho_g, e_g)$ is the bottom cell's gas compressed at constant entropy ($de = P/\rho^2\,d\rho$) to $P_\mathrm{bot} - m_g^2/\rho_g$. (Until 2026-12-24 $e_g$ was the bottom cell's $e$: outflows took too little energy out of the box, which overheated the bottom of dense, slowly convecting stars, e.g. ~100 $\sigma T_\mathrm{eff}^4$ in a 3000 K, $\log g = 5.5$ dwarf; the Sun hardly changes.)
  * **Boundary face (`"weno5"`):** The inflowing gas is taken from the ghost centre to the face along its adiabat (not with the ghost centre's $\rho$ and $e$), so gas of one entropy flowing in and out carries no net enthalpy.
  * **Zero net mass flux:** Vertical mass flux $m = \rho v_z$ is continued into the ghosts (damped by `OPEN_INFLOW_DAMP = 0.9` on inflows), and the total upward and downward fluxes are each scaled to the **smaller** of the two totals (`open_flux_scale`), guaranteeing exact zero net mass flux without flipping column directions or amplifying weak inflows.
  * Implemented identically in fused CUDA (`gpu_hydro.py`), multi-threaded Numba (`cpu_numba.py`), and array (`hydro.py`) paths.
* **Bottom, `"closed"`:** Solid reflective wall (zero mass/energy flux, reflective wall pressure $p - \rho c u + \rho u^2\mathbf{1}_{u<0}$) plus a bottom heating layer of thickness `bottom_relax_depth` (default $0.4\text{ Mm}$ scaled) that relaxes $e$ toward the deep adiabat on timescale `bottom_relax_time` (default $60\text{ s}$ scaled). The ghost cells below the wall lie on the bottom cell's own adiabat in hydrostatic equilibrium.
* **Photosphere re-centring (`recenter_photosphere = True`):** If the 3D mean $\tau_\mathrm{Ross} = 1$ surface drifts more than `recenter_tol` (default `0.5`) surface scale heights from $z = 0$ (checked every `recenter_every`, default `t_run / 12`), the entire 3D column is vertically shifted by $-\langle z(\tau_\mathrm{Ross}=1)\rangle$ (interpolating $\ln\rho$, $\ln T$, and $\mathbf{v}$, then recomputing $e$ from the EOS to avoid ionization-zone overshoots). For `"open"` bottom runs, the held ghost pressures `P_bot` follow (a 5-layer quadratic $\ln P_\mathrm{total}(z)$ fit) and are saved into restart snapshots. An upward shift fills the new bottom layers with gas at rest on the inflow adiabat in discrete hydrostatic equilibrium, and `P_bot` continues the same integration. Mass drift excludes re-centring shifts, the relaxation window resets after a shift, and every event is recorded in `summary.json` (`recentring`).
* **Radial $p$-mode damping:** Horizontally averaged $\langle v_z \rangle$ is damped exponentially on `radial_damping_time` (default `300 s` scaled; `0` disables) while leaving internal energy untouched, suppressing box-mode ringing without affecting granulation.

---

## Bottom Entropy & Predicting $T_\mathrm{eff}$

In a surface convection box, the emergent bolometric flux (and hence $T_\mathrm{eff}$) is controlled by the specific entropy $s_\mathrm{bottom}$ of the deep adiabat fed into the convection zone:

* **`s_bottom = None` (default):** The 1D SPHERA reference model (which ends at $\log_{10}\tau_\mathrm{Ross} = 2$) is continued downward to $z_\mathrm{bottom}$ using SPHERA's Henyey mixing-length theory (`initial.mlt_extension`) with Rosseland opacity from the opacity bins and mixing length $\alpha_\mathrm{MLT}$. By default `alpha_mlt = "magic2015"` (the Stagger 3D-calibrated $s_\mathrm{bot}$ formula of Magic, Weiss & Asplund 2015: $\alpha \approx 1.975$ for the Sun, $1.85$ for Arcturus; `"magic2015_ds"` or a numeric float are also supported, and `bottom_mlt_alpha` can override the continuation independently). The resulting deep entropy at $z_\mathrm{bottom}$ becomes the inflow adiabat.
* **`s_bottom = <float>` [erg g⁻¹ K⁻¹]:** Explicitly sets the inflow adiabat entropy. The emergent $T_\mathrm{eff}$ is then a pure 3D prediction for $(s_\mathrm{bottom}, \log g, \text{composition})$. (If the resulting $T_\mathrm{eff}$ differs significantly from the nominal `teff`, re-run with `teff` updated so the opacity bins match.) For a solar box, $T_\mathrm{eff}$ shifts by roughly $\pm 100\text{ K}$ per $\pm 1\%$ in $s_\mathrm{bottom}$.

**Starting model on the grid.** The start is in the *discrete* hydrostatic equilibrium of the cells, whose pressure at depth exceeds the 1D model's at the same height. Below the photosphere the cells therefore take the 1D model + continuation as $T(P)$, not $T(z)$, which keeps its entropy: the default inflow entropy does not depend on the grid. (Until 2026-12-24 it was $T(z)$, which lowered the inflow entropy on coarse grids; a 3000 K, $\log g = 5.5$ dwarf: 9.018e8 erg/g/K on every grid now, before 9.015e8 / 9.007e8 / 8.973e8 with 192 / 96 / 48 levels, against an entropy jump of ~3e6.)

**Matching $T_\mathrm{eff}$ (`match_teff = True`, default off; `teff_match.py`).** Corrects the bottom entropy, starting from `s_bottom` or its default, until the mean 3D $T_\mathrm{eff}$ is within `match_teff_tol` (10 K) of the input `teff`. Box-in-a-star only; needs `run_until_relaxed = True`:

1. When the test window is full and $T_\mathrm{eff}$ is steady with a well-determined mean, the miss is measured. If it exceeds the tolerance and twice its statistical error, the entropy is corrected at once; otherwise the decision waits until all relaxation criteria are met (the tolerance is then never tighter than the statistical error).
2. The correction is $\Delta\ln s = -\ln(T_\mathrm{eff}/T_\mathrm{input})/k$, at most 2% per step, with $k = d\ln T_\mathrm{eff}/d\ln s = 1$ first and then measured from the run itself (interpolated once two measurements bracket the target).
3. It is applied to the inflow and to the convective gas already in the box (at constant pressure, layers moved back to hydrostatic equilibrium), so the old entropy need not be flushed out. The test window then starts again: each correction costs at least `relax_window_turnovers` more turnovers. At most 8 corrections; none during the averaging phase.

The log names every correction, `summary.json` lists them (`teff_matching`), and the last line gives the matched `s_bottom` for further runs of the same grid and physics. Snapshots carry the corrected entropy, so `continue_run = True` resumes the matching. It can also be switched on for a run that was made without it: the run then goes back from the averaging phase to the relaxation test. $T_\mathrm{eff}$ is no longer a prediction: the entropy is the result, and it absorbs errors of opacity and resolution.

Every run logs both the MLT-continued 1D reference entropy and the value actually used in `summary.json` (`s_1d_reference_erg_g_K`, `s_1d_adiabatic_erg_g_K`, `s_bottom_erg_g_K`).

---

## Opacity Binning & Radiative Transfer

### Opacity Binning (`opacity_bins.py`)

Following Nordlund (1982), Ludwig (1992), Vögler et al. (2004), and Collet et al. (2011):

1. A 1D SPHERA model atmosphere is solved for the target stellar parameters and abundances.
2. For all ~126,000 opacity-sampling wavelengths (at `resolving_power = 20000`), the formation depth $x_\lambda = \log_{10}\tau_\mathrm{Ross}(\tau_\lambda = 1)$ is computed in the 1D reference model.
3. Wavelengths are grouped into `n_opacity_bins` bins (default `4` in `RunConfig`, `8` in `example_3d.py`; 1–24 supported) with $n - 1$ edges evenly spaced from $\log_{10}\tau_\mathrm{Ross} = 0$ to $-3$ (or custom `bin_edges` when `n_opacity_bins = None`).
4. On a $(T, P_\mathrm{gas})$ grid (automatically sized to span the full simulation), SPHERA computes monochromatic continuum, atomic, and molecular opacities and bridges the Planck and Rosseland means per bin:
   $$\kappa_b(T, P) = W\,\kappa_{\mathrm{Planck},b}(\text{abs}) + (1 - W)\,\kappa_{\mathrm{Ross},b}(\text{abs} + \text{scat}), \qquad W = \exp\!\left(-2\tau_{b,\mathrm{ref}}(P)\right)$$
   excluding scattering from the optically thin (Planck) part and the LTE source function $S_b = B_b(T)$.
5. **Analytic Planck tails (`add_planck_tails`):** Planck flux outside SPHERA's sampled wavelength span ($91\text{ or }130\text{ nm}$ to $50\,\mu\text{m}$) is integrated analytically and added to the shortest- and longest-wavelength bins so that $\sum_b S_b(T) = \sigma T^4 / \pi$ to $10^{-5}$ from $1000\text{ K}$ to $200\text{ kK}$.

### Long-Characteristics Formal Solution (`rt.py`, `rt_spherical.py`, `gpu_rt.py`)

Along each ray, the LTE transfer equation is solved in the residual form $q = I - S$ (Olson & Kunasz 1987) with piecewise-linear $S(\tau)$ and exponential-in-space opacity between grid points ($\Delta\tau = (\chi_k - \chi_{k-1}) / \ln(\chi_k / \chi_{k-1}) \cdot \Delta s$):

$$q_k = q_{k-1}e^{-\Delta\tau} - (S_k - S_{k-1})\frac{1 - e^{-\Delta\tau}}{\Delta\tau}.$$

* **Plane-parallel (`rt_geometry = "plane-parallel"`, auto for $\log g \ge 4.0$):** Tilted-grid long characteristics (Nordlund 1982; Stein & Nordlund 1998) over `n_mu` Gauss–Legendre inclinations $\times$ `n_phi` azimuths (upward and downward; default $2 \times 4 \times 2 = 16$ directions).
* **Spherical (`rt_geometry = "spherical"`, auto for $\log g < 4.0$):** Impact-parameter long characteristics with `n_mu` surface-anchored core rays plus `n_tangent` (default `8`) tangent rays per azimuth (Hummer & Rybicki 1971), using exact moment-matched ($M_0, M_2$) angle weights at every depth and 3-point Lagrange path derivatives $\mathrm{d}I/\mathrm{d}s$ along curved path coordinates $s(r) = \sqrt{r^2 - p^2}$.
* **Opacity and emission on the rays (`ray_tables.py`):** With `rt_ray_sampling = "lookup"` (default), $\log T$, $\log P$ and $\ln\rho$ are interpolated to the ray and $\chi_b$, $S_b$ are looked up in the opacity tables there. Between two levels the gas is linear in height, and an interval is split into up to `rt_substeps` (default `4`) steps wherever $|\Delta\ln\chi_b|$ or $|\Delta\ln S_b|$ exceeds 0.5. `"linear"` interpolates the cells' $\chi_b$ and $S_b$ linearly between the columns with one step per interval (the only scheme until 2026-12-22). On fixed $64^3$ snapshots, against a reference refined 4–8× in every direction, the emergent flux is 0.5–1.2% too low with `"lookup"`, but 8–15% (Sun) and 36% (Arcturus) too low with `"linear"`. Running models react to this and differ less: $T_\mathrm{eff}$ rises by about 50 K in a $64^3$ Sun and about 275 K in a $64^3$ Arcturus (not fully relaxed). The radiative transfer takes 2.5–3.2× longer on the GPU. The surface intensity images and the limb-darkening movie (3D and 1D curves) use the same scheme, and so does the star-in-a-box solver (below).
* **Boundary conditions:** Diffusion approximation at the bottom ($q = -\mathrm{d}S/\mathrm{d}\tau$ over at least unit optical depth, clamped to $I_\mathrm{up} \ge 0$); isothermal overlying atmosphere at the top ($I^- = S_\mathrm{top}(1 - e^{-\tau_\mathrm{top}/\mu})$ with $\tau_\mathrm{top} = \chi_\mathrm{top} H_p$).
* **Blended radiative heating:** Per bin, the optically thin ($J - S$) and optically thick ($-\nabla\cdot\mathbf{F}$) forms are blended via $W_b = \exp(-\tau_{b,\mathrm{vert}} / 0.3)$, using 3-point Lagrange derivatives on the stretched grid so deep cells with $\Delta\tau \gg 1$ stay accurate. The heating is then adjusted by one common fraction of $|Q|$ (about 1%, at most 5%) so that its mean column sum equals the emergent flux: the energy the gas loses is the one $T_\mathrm{eff}$ is measured from.
* **Emergent $T_\mathrm{eff}$:** Computed from the horizontally averaged top net flux referred back to $R_1$:
  $$T_\mathrm{eff}(t) = \left[\frac{\langle F_\mathrm{top} \rangle\,(1 + z_\mathrm{top}/R_1)^2}{\sigma}\right]^{1/4}$$
  (with $1 + z_\mathrm{top}/R_1 \equiv 1$ in plane-parallel geometry).

### Energy-Consistent Split Implicit Radiative Update (`rad_update.py`)

Near the photosphere, radiative cooling can be stiffer than the hydrodynamic CFL step ($\Delta t\,\lambda > 1$), where $\lambda = 4\pi \sum_b k_b (\mathrm{d}B_b/\mathrm{d}T) / (\rho c_v)$ uses analytic table slopes and transitions smoothly from cell escape probability at the surface to neighbor diffusion $2/(3\chi_b)(\Delta x^{-2} + \Delta y^{-2} + \Delta z^{-2})$ below $\tau \sim 0.3$.

With `rad_energy_conserving = True` (default):

1. The hydrodynamic step advances without radiation, producing the flow heating rate $H = \rho^*(e^* - e^n) / \Delta t$.
2. Radiation is applied post-step via backward Euler on the **complete** internal-energy equation:
   $$Q_\mathrm{eff} = \frac{Q - \Delta t\,\lambda_\mathrm{eff}\,H}{1 + \Delta t\,\lambda_\mathrm{eff}}, \qquad \lambda_\mathrm{eff} = \lambda\,\frac{\rho^n}{\rho^*}$$
   clamped so cooling/heating within the step never crosses $e(T_\mathrm{floor}, \rho^*)$ or $e(T_\mathrm{ceil}, \rho^*)$.

In statistical steady state, $H + Q = 0$ identically—the photosphere radiates exactly the flux supplied by convection without the $(1 + \Delta t\,\lambda)$ radiative excess of operator-split explicit-flow updates.

---

## Global Star-in-a-Box Model

When `model_type = "star-in-box"` (or `"auto"` for extended stars with $H_p \gtrsim 0.012\,R_1$), SPHERA-3D places the entire star inside a uniform $N^3$ cube spanning $[-W R_1, +W R_1]^3$ (`global_box_half_width`, default `1.5`), in the spirit of CO5BOLD global models (Freytag et al. 2012; Freytag, Liljegren & Höfner 2017):

* **Initial model (`initial_global.py`):** Matches the 1D SPHERA photosphere onto a self-gravitating Henyey MLT interior down to `core_radius` (default $0.2\,R_1$), solving for the MLT $\alpha$ that gives `envelope_mass_fraction` (default `0.5`) of the stellar mass inside the box, with 27-point cell volume averaging and initial MLT convective velocities.
* **Gravity & core (`hydro_global.py`):** Well-balanced 3D gravity (face-averaged background $P_0$ keeps the starting star at rest to $\sim 10^{-15}\,c_s$) with monopole self-gravity $g(r) = G(M_\mathrm{point} + m_\mathrm{gas}(<r))\,r / (r^8 + r_0^8)^{3/8}$ (`global_self_gravity = True`). Inside $r_0$, gas relaxes toward a core adiabat (automatically adjusted by a slow integral controller to match `luminosity_lsun` unless `s_bottom` is fixed; the shift is limited to $\pm 50\%$ of the central thermal energy, and a run that reaches this limit warns that $T_\mathrm{eff}$ is then a result, not the input value) with weak core drag (`core_drag_time`) and optional shell-averaged radial velocity damping (`global_radial_damping`, default $1\,t_\mathrm{dyn}$; set `0` to study radial pulsations). Outer faces are open for outflows with mirrored normal velocity on inflows.
* **Hydrodynamics schemes:** `hydro_scheme = "muscl"` or `"weno5"` (`hydro_global_weno.py`). With WENO5 the ratio $P/P_0$ to the hydrostatic background is reconstructed to 5th order and multiplied by $P_0$ at the face, so the starting star stays balanced as with MUSCL; next to the edge of the background the ratio gets a limited linear slope. Where $\rho$ or $P$ differs from a neighbouring cell by more than a factor of 3 (the unresolved surface and thin atmosphere; 2% of the mass of a $64^3$ AGB model) all variables get the limited linear slopes of MUSCL: 5th-order velocities there drove thin gas to unphysical speeds. Face states that are not acceptable (e.g. at the density floor) become first order, and the density floor acts after every Runge–Kutta stage (its mass is counted). On a smooth advected density pulse the error falls with order 3.7 between $16^3$ and $32^3$ cells (MUSCL 2.1) and is 5x smaller at $32^3$. Snapshots of star-in-a-box runs before 2026-12-26 were always computed with MUSCL, whatever their `hydro_scheme` says: `continue_run` accepts them only with `"muscl"`.
* **Radiative transfer (`rt_global.py`):** Exact grid-aligned long characteristics along `global_n_rays = 26` (axes, face, and space diagonals; moment-exact weights $1/21, 4/105, 9/280$ up to 4th order) or `14` directions—no spatial interpolation. Heating uses strictly conservative face flux differences ($I^+ - I^-$), a safeguarded nonlinear Newton implicit update (`rtsafe`) using the full Planck table and local $c_v$, and an optically-thin emission/absorption energy-conservation rescale guaranteeing $-\sum Q \ge 0$. With `rt_ray_sampling = "lookup"` (default), the opacity tables are also looked up at the cell faces and in up to `rt_substeps` steps between two cell centres where opacity or emission change steeply; the gas still loses exactly the luminosity leaving the box. On a $64^3$ AGB snapshot (photosphere ~1 cell thick), against a $2\times$ refined grid, the ray-traced luminosity is 3% too high instead of 14% too low, and the error of the heating per cell falls from 70% to 23% (radiative transfer ~4× slower).
* **Current status (important):** While hydrostatic equilibrium, conservative RT, and total energy conservation (~0.03%) are verified, at $64^3$ resolution (~0.75–1.5 cells per $H_p$ in an AGB test star) the superadiabatic outer envelope still inflates to $R_c \approx 1.3\text{–}1.6\,R_1$ ($T_{\mathrm{eff},c} \approx 2400\text{ K}$ vs. $3000\text{ K}$ input) with ongoing mass loss through the box boundaries. Much higher resolution ($\sim 3\text{–}4$ cells/$H_p$, $\sim 256^3$) is needed for converged global AGB models; treat coarse global $T_\mathrm{eff}$ values as experimental.

---

## Relaxation Diagnostics & Automatic Stopping

`relax.py` continuously monitors whether the 3D simulation has reached a statistically stationary state, sampling diagnostics `relax_samples` times per automatic run length (default `400`). With more frames than samples, the curves and Hovmöller maps are continued to the time of the frame with the last sample, so their time axes advance in every frame.

### Convective Turnover Time & Test Window

* **Turnover time:** One-way convective crossing time $t_\mathrm{turn} = D / v$, where $D = -z_\mathrm{bottom}$ and $v = v_{z,\mathrm{rms}}$ below $z = 0$ (box-in-a-star), or $D = R_1 - r_\mathrm{core}$ and $v = v_\mathrm{rms}$ (star-in-a-box).
* **Integrated turnovers:** $N(t) = \int \mathrm{d}t / t_\mathrm{turn}$ (for a $64^3$ Sun, $t_\mathrm{turn} \approx 30\text{ min}$ once convection is developed).
* **Test window:** For fixed-length runs, the final `teff_average_fraction` (default `50%`). For `run_until_relaxed = True`, the trailing `relax_window_turnovers` (`2.0`) turnovers after discarding at least `relax_skip_turnovers` (`1.0`) initial turnovers (restarting the test window after any photosphere re-centring).

### Relaxation Criteria

A time series is considered **steady** when both (a) the difference between the two halves of the window stays within $\max(k\,\sigma,\, \text{tol})$ and (b) the linear-fit drift across the window stays within $\max(k\,\sigma,\, 2\,\text{tol})$, where $\sigma$ accounts for temporal autocorrelation ($N_\mathrm{eff} = T_\mathrm{win} / \tau_\mathrm{int}$).

| Criterion | Box-in-a-Star | Star-in-a-Box | Default Tolerance |
|---|---|---|---|
| $T_\mathrm{eff}$ steadiness | No trend in $T_\mathrm{eff}$ | Same | `relax_teff_tol = 0.002` ($\times T_\mathrm{eff}$), `relax_trend_sigma = 2.5` |
| $T_\mathrm{eff}$ precision | Error of window mean | Same | `relax_teff_error = 0.002` ($\times T_\mathrm{eff}$) |
| Energy flux constancy | $\langle F_\mathrm{rad} + F_\mathrm{enth} + F_\mathrm{kin}\rangle = F_\mathrm{top}$ at all heights above boundary layer (3 cells for open; heating layer for closed) | $L_\mathrm{rad} = L_\mathrm{core}$ and $L$ steady | `relax_flux_tol = 0.05` |
| Mean structure | $\langle T\rangle$ steady on $\log_{10}\tau_\mathrm{Ross} \in \{-4,-2,-1,0,1,2\}$ | $R_*$ steady | `relax_structure_tol = 0.002` ($2.5\sigma$); `relax_radius_tol = 0.01` |
| Entropy | Deep adiabat $s_\mathrm{deep}$ and superadiabatic minimum $s_\mathrm{min}$ steady | — | `relax_entropy_tol = 0.008` ($\times (s_\mathrm{deep} - s_\mathrm{min})$) |
| Velocities | $v_\mathrm{rms}$ and surface $v_{z,\mathrm{rms}}$ steady | $v_\mathrm{rms}$ steady | `relax_vrms_tol = 0.05` |
| Radial oscillation | RMS of $\langle v_z \rangle_\mathrm{surf}$ in louder half $\le \text{tol} \times v_{z,\mathrm{rms,surf}}$ | — | `relax_pmode_tol = 0.03` |
| Mass conservation | No trend in the box mass (drift across the window $\le$ tol, halves $\le$ tol/2, or $2\sigma$) | Same | `relax_mass_tol = 0.001` |
| Turnovers covered | Window $\ge$ `relax_window_turnovers` (`2`) & lead-in $\ge$ `relax_skip_turnovers` (`1`) | Same | Ratio $\le 1$ |

### Automatic Stopping (`run_until_relaxed = True`)

When enabled, `t_end` and `run_time_factor` are ignored: the run advances until **all** criteria reach `value / allowed <= 1` simultaneously (capped at `relax_max_time_factor = 10.0` $\times$ the automatic run length, averaging phase included).

**Averaging phase.** The run then continues for `average_turnovers = 2.0` more turnovers, and only these are used for $T_\mathrm{eff}$, `summary.json`, 1D MARCS/ATLAS9 exports, and the 1D vs. $\langle\mathrm{3D}\rangle$ plot (the window that passed the test still contains the drift its tolerances allow, and the first pass can be a lucky moment):

* The box is not re-centred during the phase; the mean height of the $\tau_\mathrm{Ross} = 1$ surface is tested at its end instead (against `recenter_tol`).
* The criteria are judged only at the end of the phase, over the whole of it, each with its limit times `average_margin = 1.5`. Exceeding a limit during the phase has no effect; values between $1\times$ and $1.5\times$ are accepted and named in the log.
* If a criterion is beyond the margin, nothing starts over: the run continues and the averaging window (always the last `average_turnovers`) moves along until it passes, for at most `average_max_extra = 2.0` more turnovers. After that the average is made anyway, with a `WARNING` naming the criteria.
* `summary.json` → `relaxation.averaging_phase` records the outcome. The state of the phase is in the snapshots, so a continued run (`continue_run = True`) resumes it; continuing a run that had stopped when relaxed (`average_turnovers = 0`, or a run from before 2026-12-23) adds the phase.
* `average_turnovers = 0`: no phase; the run stops when relaxed and the test window is averaged (behaviour until 2026-12-23).

### Relaxation Pages (`png_relax1/`, `png_relax2/`, `png_relax3/`)

Drawn every `relax_frame_stride` frames (`0` disables) and assembled into `<run_name>_relax1..3.mp4`:
* **Page 1:** Time series of $T_\mathrm{eff}$, $v_\mathrm{rms}$ / surface $v_{z,\mathrm{rms}}$, mean surface $v_z$ (radial mode), box mass relative to its window mean with its trend and the allowed trend, cumulative turnovers $N(t)$, and turnover time $t_\mathrm{turn}$.
* **Page 2 (box-in-a-star):** Flux constancy vs. time, depth-averaged flux balance ($F_\mathrm{rad}, F_\mathrm{enth}, F_\mathrm{kin}, F_\mathrm{tot}$), $\langle T\rangle(\tau)$ drift, steadiness ratios, relative $s_\mathrm{deep}$ & $s_\mathrm{min}$ changes, and entropy jump.
* **Final page:** Log-scale trajectories of every criterion's `value / allowed` ratio plus a live visual scorecard showing current values vs. pass thresholds.

---

## 1D Averaging, MARCS/ATLAS9 Export & Structure Comparison

### Averaging & Export (`export1d.py`)

At the end of every run, snapshots within the averaging window (the last `teff_average_fraction`, or the averaging phase when `run_until_relaxed = True`) are averaged and written via 1D SPHERA's own validated writers (`sphera.marcs_io`, `sphera.atlas9_io`):

* **Box-in-a-star ($\langle\mathrm{3D}\rangle_\tau$):** Calibrated Rosseland optical depth is integrated down every column; $T$, $P_\mathrm{gas}$, $\rho$, $\kappa_\mathrm{Ross}$, $z$, $v_z^2$, and turbulent pressure $\rho v_z^2$ are averaged on surfaces of constant $\tau_\mathrm{Ross}$ (Magic et al. 2013b) and equally weighted across snapshots. The columns are refined 8-fold in height ($\ln T$, $\ln P$, $\ln\rho$ linear between cells, opacities looked up there): interpolating the opacity itself between cells overestimated $\tau$ where it changes by large factors per cell (Arcturus: $T(\tau = 10)$ 800 K too low until 2026-12-25). The mean opacity is $\Delta\tau/\Delta m$ of the averaged columns. Plane-parallel models ($\log g \ge 4.0$) follow the MARCS plane-parallel convention; spherical models follow the spherical convention with $F_\mathrm{conv}$ scaled by $(R_1 / r)^2$.
* **Star-in-a-box ($\langle\mathrm{3D}\rangle_\tau$ on radial rays):** $\tau_\mathrm{Ross}$ is integrated inward along 512 Fibonacci radial rays sampled every $\Delta x / 8$ (table lookups as above), averaged on constant-$\tau_\mathrm{Ross}$ surfaces, with $R = r(\langle\tau_\mathrm{Ross}\rangle = 1)$ and $\log g = \log_{10}(GM / R^2)$. On coarse grids this average is only indicative: at $64^3$ a cell of an AGB model spans ~3 photospheric scale heights, and even the 1D star put on that grid gives $T(\tau = 1)$ about 1000 K too high (300 K at $128^3$).
* **Grid & columns:** Exported on the 1D reference model's depth grid over $\log_{10}\tau_\mathrm{Ross} \in [-6, +2.5]$ (refined to $0.25\text{ dex}$ on $[-5, +2]$), seamlessly stitched to the 1D reference model outside the 3D coverage (solar 3D boxes cover $\log_{10}\tau_\mathrm{Ross} \approx -7.5$ to $+7.4$, i.e. the entire file). `Pturb` stores $\langle\rho v_z^2\rangle$ (continued smoothly at constant $P_\mathrm{turb}/P_\mathrm{gas}$ beyond the 3D range), `Vconv` and `Fconv/F` store the 3D rms vertical (radial) velocity and convective flux, $P_\mathrm{rad}$ and $g_\mathrm{rad}$ use grey Eddington values, and `RHOX` is integrated hydrostatically with local $g(r) = g(R_1/r)^2$ and $P_\mathrm{tot} = P_\mathrm{gas} + P_\mathrm{rad} + P_\mathrm{turb}$.

### 1D vs. $\langle\mathrm{3D}\rangle$ Structure Plot (`compare1d.py`)

`<run_name>_structure_1d_vs_3d.png` plots the 1D SPHERA reference model (dashed red) against the $\langle\mathrm{3D}\rangle$ average (solid navy) across 8 panels versus $\log_{10}\tau_\mathrm{Ross}$ (highlighting the photosphere $-1 \le \log_{10}\tau_\mathrm{Ross} \le 0.5$):

1. Temperature $T$ (with shaded $\pm 1\sigma$ 3D horizontal+temporal spread)
2. Pressures ($P_\mathrm{gas}$, $P_e$, $P_\mathrm{nuc}$, 1D $P_\mathrm{rad}$, and 3D $P_\mathrm{turb}$)
3. Mass density $\rho$
4. Rosseland opacity $\chi_\mathrm{Ross}$ (bin Rosseland mean calibrated to the 1D model)
5. Column mass $\mathrm{RHOX}$
6. Height $z$ above $\tau_\mathrm{Ross} = 1$ (plane-parallel) or spherical extension $(r - R_1)/R_1$ (spherical)
7. Temperature residual $\Delta T = \langle\mathrm{3D}\rangle - \mathrm{1D}$ (plane-parallel) or radius $r(\tau_\mathrm{Ross})$ (spherical)
8. Electron number density $n_e$ (computed with 1D SPHERA's EOS at averaged $T, P_\mathrm{gas}$)

---

## Configuration Reference (`RunConfig`)

All parameters live on `sphera3d.RunConfig` (`sphera3d/config.py`). Defaults below reflect `RunConfig()` directly.

### Stellar Parameters & Composition

| Parameter | Default | Description |
|---|---|---|
| `teff` | `5777.0` | Nominal effective temperature [K] (1D reference model & opacity binning) |
| `logg` | `4.44` | Surface gravity $\log_{10} g$ [cgs] |
| `m_h` | `0.0` | Metallicity $[\mathrm{M/H}]$ [dex] |
| `alpha_m` | `0.0` | $\alpha$-enhancement $[\alpha/\mathrm{M}]$ [dex] |
| `c_m` | `0.0` | Carbon abundance $[\mathrm{C/M}]$ [dex] |
| `o_m` | `None` | Oxygen abundance $[\mathrm{O/M}]$ (`None` = follows `alpha_m`) |
| `vmicro` | `1.5` | Microturbulence [km s⁻¹] for 1D reference model & opacity bins. At its end every run prints the value measured in the 3D model itself (see `summary.json`, `velocities_3d`), which can be set here for the next run |
| `mass_msun` | `1.0` | Stellar mass [$M_\odot$] (sets $R_1$ and $g(z)$) |
| `c12_c13` | `89.0` | $^{12}\mathrm{C}/^{13}\mathrm{C}$ isotopic ratio |
| `o16_o18` | `500.0` | $^{16}\mathrm{O}/^{18}\mathrm{O}$ isotopic ratio |
| `solar_abundances` | `"gas07"` | Solar mixture (`gas07`, `ag89`, `gs98`, `l03`, `ags05`, `agss09`, `l09`, `aag21`, `mb22`, `blp25`) |
| `molecules` | `DEFAULT_MOLECULES` | 18 default molecules (31 total supported; same list as 1D SPHERA) |
| `resolving_power` | `20000.0` | Opacity-sampling resolving power $R = \lambda/\Delta\lambda$ for 1D model & binning |

### Model Geometry & Grid

| Parameter | Default | Description |
|---|---|---|
| `model_type` | `"auto"` | `"auto"`, `"box-in-star"`, or `"star-in-box"` |
| `nx`, `ny`, `nz` | `64`, `64`, `64` | Grid resolution (cubic `nx`³ for star-in-a-box) |
| `Lx`, `Ly` | `None`, `None` | Box horizontal size [cm] (`None` = $40\,H_p$) |
| `z_bottom`, `z_top` | `None`, `None` | Vertical bounds [cm] (`None` = $-17.3\,H_p$ and $\log_{10}\tau_\mathrm{Ross} = -8$) |
| `dz_ratio_deep`, `dz_ratio_top` | `6.0`, `None` | Deep / top vertical stretching ratios (`1.0` = uniform) |
| `dz_width_deep`, `dz_width_top` | `None`, `None` | Transition widths [cm] of the vertical stretching |
| `dz_plateau_top` | `None` | Upper edge [cm] of fine-resolution surface plateau when `nz > 64` (`None` = $2\,H_p$) |

### Opacity Binning & Radiative Transfer

| Parameter | Default | Description |
|---|---|---|
| `n_opacity_bins` | `4` | Number of formation-depth opacity bins (1–24; `None` uses `bin_edges`) |
| `bin_edges` | `None` | Explicit bin edges in $\log_{10}\tau_\mathrm{Ross}$ when `n_opacity_bins = None` |
| `opacity_logT` | `(3.30, 4.75, 0.025)` | Base `(min, max, step)` of opacity table $\log_{10} T$ (auto-expanded if needed) |
| `opacity_logP` | `(-3.0, 9.5, 0.125)` | Base `(min, max, step)` of opacity table $\log_{10} P$ (auto-expanded if needed) |
| `rt_geometry` | `"auto"` | `"auto"` (`"plane-parallel"` for $\log g \ge 4.0$, `"spherical"` below), `"plane-parallel"`, or `"spherical"` |
| `n_mu`, `n_phi` | `2`, `4` | Gauss–Legendre inclinations per hemisphere (at least 2) & azimuths (`n_phi` must be even for spherical) |
| `n_tangent` | `8` | Tangent rays per azimuth for spherical RT (at least 1) |
| `rt_ray_sampling` | `"lookup"` | Opacity and emission on the rays: `"lookup"` (tables at the interpolated $T, P, \rho$) or `"linear"` (scheme until 2026-12-22, to reproduce older runs) |
| `rt_substeps` | `4` | Largest number of steps between two levels where opacity or emission change steeply (`"lookup"` only) |
| `rt_precision` | `"single"` | Arithmetic of the radiative transfer on the GPU, box in a star: `"single"` (32 bit, faster, half the RT memory) or `"double"` (64 bit, all runs until 2026-12-24). The CPU and the star in a box always use double |
| `rad_energy_conserving` | `True` | Energy-consistent split implicit radiative heating (`False` = legacy non-conservative) |

### Hydrodynamics & Boundaries

| Parameter | Default | Description |
|---|---|---|
| `hydro_scheme` | `"muscl"` | `"muscl"` (MUSCL-Hancock + HLLC) or `"weno5"` (WENO5-Z + HLLC-LM + SSP-RK3); both for the box in a star and the star in a box |
| `cfl` | `0.40` | CFL safety number |
| `bottom_boundary` | `"open"` | `"open"` (fixed-entropy inflow + held $P_\mathrm{bot}$, zero net mass flux) or `"closed"` (wall + heating layer) |
| `s_bottom` | `None` | Deep adiabat entropy [erg g⁻¹ K⁻¹] (`None` = Henyey MLT continuation of 1D model) |
| `match_teff`, `match_teff_tol` | `False`, `10.0` | Correct the bottom entropy until the mean 3D $T_\mathrm{eff}$ is within the tolerance [K] of `teff` (needs `run_until_relaxed`) |
| `alpha_mlt` | `"magic2015"` | 1D model & default bottom MLT $\alpha$ (`"magic2015"`, `"magic2015_ds"`, or float) |
| `bottom_mlt_alpha` | `None` | Override $\alpha_\mathrm{MLT}$ for the sub-photospheric continuation only |
| `bottom_relax_depth`, `bottom_relax_time` | `None`, `None` | Heating layer thickness [cm] and timescale [s] (`bottom_boundary = "closed"` only) |
| `recenter_photosphere` | `True` | Periodically shift box vertically to keep $\langle z(\tau_\mathrm{Ross}=1)\rangle \approx 0$ |
| `recenter_tol`, `recenter_every` | `0.5`, `None` | Re-centring trigger [$H_p$] and check interval [s] (`None` = `t_run / 12`) |
| `radial_damping_time` | `None` | Damping time [s] for $\langle v_z \rangle$ (`None` = `300 s` scaled; `0` = off) |
| `perturbation_kms`, `seed` | `2.0`, `12345` | Initial random vertical velocity perturbation (rms) [km s⁻¹] and RNG seed. Box-in-a-star: limited in every layer to $1.6\,(\sigma T_\mathrm{eff}^4/\rho)^{1/3}$, the speed of the star's own convection (cool dwarfs: well below 1 km s⁻¹; no effect on the Sun with the default value, or on giants) |

### Global Star-in-a-Box Parameters

| Parameter | Default | Description |
|---|---|---|
| `global_box_half_width` | `1.5` | Half-width of cubic box in units of $R_1$ |
| `core_radius` | `0.2` | Core radius $r_0$ in units of $R_1$ |
| `luminosity_lsun` | `None` | Target luminosity [$L_\odot$] (`None` = $4\pi R_1^2 \sigma T_\mathrm{eff}^4$) |
| `envelope_mass_fraction` | `0.5` | Fraction of stellar mass in the convective envelope (sets initial MLT $\alpha$) |
| `global_self_gravity` | `True` | Include monopole self-gravity of the gas in the box |
| `global_n_rays` | `26` | Lattice RT directions (`26` or `14`) |
| `global_radial_damping` | `None` | Shell-averaged $v_r$ damping time [s] (`None` = $1\,t_\mathrm{dyn}$; `0` = off for pulsation) |
| `core_drag_time`, `core_relax_time` | `None`, `None` | Core velocity drag & adiabat relaxation timescales [s] |

### Run Length, Relaxation & Output

| Parameter | Default | Description |
|---|---|---|
| `t_end` | `None` | Run duration [s] (`None` = auto-scaled $\times$ `run_time_factor`) |
| `run_time_factor` | `1.0` | Multiplier on automatic run length (ignored when `run_until_relaxed = True`) |
| `n_frames`, `png_every` | `120`, `None` | Frame count over automatic run length, or explicit frame cadence [s] |
| `snapshots_per_turnover` | `4.0` | Restart snapshots saved per integrated convective turnover |
| `teff_average_fraction` | `0.5` | Trailing fraction used for $T_\mathrm{eff}$ and 1D averaging (fixed-length runs) |
| `run_until_relaxed` | `False` | Stop automatically once all relaxation criteria pass |
| `relax_window_turnovers`, `relax_skip_turnovers` | `2.0`, `1.0` | Trailing test window & initial burn-in [convective turnovers] |
| `average_turnovers`, `average_margin`, `average_max_extra` | `2.0`, `1.5`, `2.0` | Averaging phase after relaxation [turnovers] (`0` = none), factor on the limits at its end & maximum extension [turnovers] |
| `relax_max_time_factor`, `relax_samples` | `10.0`, `400` | Safety cap ($\times t_\mathrm{run}$) & diagnostic samples per $t_\mathrm{run}$ |
| `relax_teff_tol`, `relax_teff_error` | `0.002`, `0.002` | Fractional $T_\mathrm{eff}$ trend & mean-error tolerances |
| `relax_flux_tol`, `relax_structure_tol` | `0.05`, `0.002` | Flux constancy & $\langle T\rangle(\tau)$ tolerances. For giants `relax_structure_tol = 0.005` (set in `example_3d.py`) is recommended: in a Monte Carlo test with the scatter and correlation times of an Arcturus run, a steady model fails the $\langle T\rangle(\tau)$ test by chance 52% of the time with `0.002` and 17% with `0.005` |
| `relax_trend_sigma` | `2.5` | Significance threshold ($\sigma$) for $T_\mathrm{eff}$ and $\langle T\rangle(\tau)$ trend tests |
| `relax_entropy_tol`, `relax_vrms_tol` | `0.008`, `0.05` | Entropy (fraction of $s_\mathrm{deep}-s_\mathrm{min}$) & velocity tolerances |
| `relax_pmode_tol`, `relax_mass_tol`, `relax_radius_tol` | `0.03`, `0.001`, `0.01` | Radial-mode, mass-drift, and global $R_*$ tolerances |
| `relax_frame_stride`, `extra_movies_stride` | `1`, `1` | Draw relaxation pages / extra movies every $N$-th frame (`0` = off) |
| `plots` | `None` (all) | Which plots to draw: a dict `{name: bool}` (names left out stay on) or a list of the names to draw. Names: `frames`, `relax1`, `relax2`, `relax3` (relaxation pages; box in a star: time series, flux/structure/entropy, criteria; star in a box: time series, criteria), `tomography`, `cutaway3d`, `hovmoller`, `T_tau_phase`, `limb_darkening`, `shocks_vorticity`, `power_spectrum`, `radiative_engine`, `convection_budget`, `spectral_line`, `plume_3d`, `isotherms_3d`, `waves_stability`, `granule_census`, `multi_wavelength`, `mlt_thermo`, `temperature_slice` (the last thirteen: box in a star only), `structure_1d_vs_3d`. A plot that is off gets neither PNGs nor a video; the relaxation report, snapshots and 1D files are always made |
| `frame_width`, `frame_height` | `1600`, `900` | Frame pixel dimensions (must be even for H.264) |
| `video_fps`, `video_crf`, `video_streaming` | `12`, `20`, `True` | MP4 frame rate, H.264 quality CRF, and live streaming toggle |
| `show_velocity_arrows` | `True` | Draw velocity quiver arrows on the temperature slice of `frame_*.png` (`False` = hide) |
| `frame_workers` | `2` | Background Matplotlib worker processes (`0` = inline) |
| `use_gpu` | `True` | Use CuPy/CUDA GPU backend when available |
| `continue_run` | `False` | `True` = continue from the last snapshot of the run folder if it matches the parameters; `False` = fresh run (deletes the old frames and snapshots) |
| `run_name` | `"sun_64"` | Run folder name under `out_root` and filename stem for outputs |
| `work_dir` | repo root | SPHERA data folder (`gfall08oct17.dat`, `exomol_data/`, `physics_data/`) |
| `out_root`, `cache_dir` | `sphera3d/runs`, `sphera3d/cache` | Parent directory of run folders (`<out_root>/<run_name>/`) and shared table cache |

---

## Backends, GPU Memory & Performance

* **GPU (`use_gpu = True`):** Hydrodynamics (both MUSCL and WENO5, including open/closed boundaries), EOS/opacity interpolation, radiative $\lambda$, radiative transfer (plane-parallel & spherical), and the implicit energy update all execute in fused CuPy/CUDA `RawKernel`s: FP64 throughout, except the radiative transfer of the box in a star (next point). In FP64, GPU and CPU results agree to machine rounding ($\sim 10^{-15}\text{–}10^{-16}$).
* **Precision (`rt_precision`, box in a star, GPU):** By default the radiative transfer (`gpu_rt.py`, `rt_spherical.py`) computes in 32 bit; hydrodynamics, EOS, the implicit energy update, images and line profiles stay in 64 bit. Gaming GPUs are up to 64x slower in 64 bit. `rt_precision = "double"` runs the former kernels, bit-identical to runs before 2026-12-24; it may be switched when a run is continued. Tests of 2026-12-24 ($64^3$, developed convection): the same gas solved in both precisions, then the same snapshot evolved in both:

  | Star | RT solve, 64 → 32 bit | $T_\mathrm{eff}$ difference, same gas | Evolved | Largest $T_\mathrm{eff}(t)$ difference | Largest $\langle T\rangle(z)$ difference |
  |---|---|---|---|---|---|
  | Red dwarf (3000 K, $\log g$ 5.5; 12 bins, 16 rays) | 77 → 4.7 ms | 0.0006 K | 10 s | 0.001 K | no visible difference |
  | Sun (8 bins, 16 rays) | 77 → 3.9 ms | 0.0001 K | 300 s, 1043 steps | 0.0002 K | 0.02 K |
  | Arcturus (spherical, 8 bins, 80 ray families) | 721 → 34 ms | 0.0004 K | 5.6 h, 195 steps | 0.0006 K | 0.008 K |

  Single cells can differ by more (up to 80 K in the Sun after 300 s, rms 0.3 K): the flow is chaotic, and small differences grow at sharp fronts. Whole time steps, red dwarf: 103 → 39 ms ($64^3$, GPU memory pool 1.8 → 1.0 GB), 323 → 125 ms ($96^3$, 5.9 → 3.2 GB); Arcturus $64^3$: 0.96 → 0.14 s, including start-up and output.
* **GPU memory management:**
  * Ray families and opacity bins are processed in dynamically sized chunks (`gpu_rt.rt_chunks`) using persistent `WorkBuffers` reused every step without reallocation stalls.
  * CuPy's memory pool is capped at 95% of free VRAM at startup (`backend.limit_gpu_memory_pool`) to prevent silent Windows sysmem/PCIe fallback.
  * Every run, new or continued, first clears the GPU memory earlier runs in the same Python session still hold (`sphera/memory.py`, shared with the 1D code; the log line `Memory cleared at the start` gives the amount). This includes runs that were stopped or failed: consoles such as Spyder's keep their last error, and with it all arrays of the stopped run.
* **CPU (`use_gpu = False` or no CuPy):** Multi-threaded Numba kernels (`cpu_numba.py`) mirror the fused GPU kernels across all CPU cores. Set environment variable `SPHERA3D_NUMBA=0` to force the pure-NumPy reference path for debugging.
* **Background I/O:** Frame rendering runs in `frame_workers` separate processes (`FrameWriter`) while `VideoStreams` pipes finished frames to `ffmpeg` asynchronously, keeping the GPU near 100% utilization.

### Reference Step Timings (RTX 5070 Ti Laptop, 12.8 GB VRAM, `rt_precision = "double"`)

| Configuration | Grid | Time / Step | Notes |
|---|---|---|---|
| Sun, WENO5, 8 bins, plane-parallel ($n_\mu=2, n_\phi=8$) | $128^3$ | `0.38 s` | 100% GPU utilization |
| Sun, WENO5, 8 bins, plane-parallel ($n_\mu=2, n_\phi=8$) | $192^3$ | `1.24 s` | 100% GPU utilization |
| Sun, WENO5, 8 bins, plane-parallel ($n_\mu=2, n_\phi=8$) | $240^3$ | `2.6–2.75 s` | 4.7–6.3 GB VRAM peak |
| Arcturus, WENO5, 8 bins, spherical (80 ray families) | $128^3$ | `1.12 s` | Chunked spherical RT |
| Arcturus, WENO5, 8 bins, spherical (80 ray families) | $192^3$ | `4.36 s` | Chunked spherical RT |
| Global AGB star-in-a-box, 4 bins, 26 / 14 rays | $128^3$ | `0.21 s / 0.11 s` | RT solve only |
| Global AGB star-in-a-box, hydro step WENO5 / MUSCL | $64^3$ | `0.16 s / 0.13 s` | Hydro only, measured while another run shared the GPU |

---

## Physical Data & Known Limitations

### Microphysics Sources

All abundances, partition functions, EOS chemistry, and opacities come unchanged from 1D **SPHERA**:

* **Abundances:** 10 solar reference tables (`gas07` default, plus `ag89`, `gs98`, `l03`, `ags05`, `agss09`, `l09`, `aag21`, `mb22`, `blp25`) scaled by $[\mathrm{M/H}]$, $[\alpha/\mathrm{M}]$, $[\mathrm{C/M}]$, $[\mathrm{O/M}]$, and isotopic ratios.
* **EOS:** NIST atomic partition functions (Kramida et al. 2023), Barklem & Collet (2016) diatomic equilibrium constants, revised $\text{C}_2$ dissociation energy (Visser et al. 2019; Aquilina et al. 2024), ExoMol polyatomic partition functions with ATcT/CCCBDB atomization energies, and Huber & Herzberg (1979) fallbacks.
* **Opacities:** Full continuum + CIA + scattering, Kurucz `gfall08oct17` atomic lines with ABO/Stark broadening, Stehlé & Hutcheon (1999) + Tremblay & Bergeron (2009) hydrogen profiles, Allard alkali wings, and ExoMol / ExoMolOP molecular opacities.
* **Constants:** CODATA 2018 (Tiesinga et al. 2021) and IAU 2015 Resolution B3 nominal solar values (Prša et al. 2016).

### Known Limitations

* **Resolution:** At $64^3$ ($\Delta x \approx 94\text{ km}$ for the Sun), granules span ~10–15 cells, so emergent intensity contrasts and velocities are modestly damped relative to $240^3+$ production runs. Doubling resolution in all three dimensions increases wall time by $\sim 16\times$ ($8\times$ cells, $2\times$ smaller $\Delta t$).
* **Opacity binning & LTE:** Uses LTE with scattering folded into optically thick Rosseland means and omitted from optically thin Planck means; a 4-bin scheme has a small ($\sim 4\%$) upper-atmosphere radiative-equilibrium offset at $t = 0$ (use 8–12 bins for higher accuracy).
* **Cartesian hydro & no MHD:** Even when spherical radiative transfer is enabled, the local box-in-a-star hydrodynamics remains Cartesian (constant horizontal cell area with height). Magnetic fields and radiation pressure force are not included in the 3D momentum equation.
* **Top boundary:** Closed to inflows; extreme downflows near $\log_{10}\tau_\mathrm{Ross} \lesssim -7$ can briefly trigger the temperature or density floors.
* **Global star-in-a-box:** At $64^3$, the AGB test star inflates and loses mass through the box faces (see [Global Star-in-a-Box Model](#global-star-in-a-box-model)); high resolution ($\gtrsim 256^3$) is required for quantitative global $T_\mathrm{eff}$.

---

## References

### 3D Radiation-Hydrodynamics & Numerical Methods

- **Abramowitz, M., & Stegun, I. A.** (1964), *Handbook of Mathematical Functions*, NBS AMS 55 — Gauss–Legendre quadrature.
- **Bergemann, M., & Hoppe, R.** (2025), arXiv:2511.04254 — *3D Non-LTE radiation transfer: theory and applications to stars, exoplanets, and kilonovae* (review).
- **Böhm-Vitense, E.** (1958), *Z. Astrophys.*, 46, 108 — Mixing-length theory.
- **Borges, R., Carmona, M., Costa, B., & Don, W. S.** (2008), *J. Comput. Phys.*, 227, 3191 — WENO-Z weights.
- **Castelli, F., & Kurucz, R. L.** (2003), *IAU Symp.* 210, A20 — ATLAS9 models and file format.
- **Castro, M., Costa, B., & Don, W. S.** (2011), *J. Comput. Phys.*, 230, 1766 — Higher-order WENO-Z weights.
- **Chen, F., Cheung, M. C. M., Rempel, M., & Chintzoglou, G.** (2023), *ApJ* (arXiv:2301.07621) — Outflow-open / inflow-closed top boundary.
- **Collet, R., Hayek, W., Asplund, M., Nordlund, Å., Trampedach, R., & Gudiksen, B.** (2011), *A&A*, 528, A32 — Scattering treatment in opacity binning.
- **Courant, R., Friedrichs, K., & Lewy, H.** (1928), *Math. Ann.*, 100, 32 — CFL condition.
- **Freytag, B., Steffen, M., Ludwig, H.-G., Wedemeyer-Böhm, S., Schaffenberger, W., & Steiner, O.** (2012), *J. Comput. Phys.*, 231, 919 — CO5BOLD local and global models, smoothed core potential, $R_*$ definition.
- **Freytag, B., Liljegren, S., & Höfner, S.** (2017), *A&A*, 600, A137 — Global 3D RHD models of AGB stars.
- **Gottlieb, S., & Shu, C.-W.** (1998), *Math. Comput.*, 67, 73 — Strong-stability-preserving Runge–Kutta methods.
- **Gustafsson, B., Edvardsson, B., Eriksson, K., Jørgensen, U. G., Nordlund, Å., & Plez, B.** (2008), *A&A*, 486, 951 — MARCS models, $R_1 = r(\tau_\mathrm{Ross}=1)$ convention, spherical rays, `.mod` format.
- **Henyey, L., Vardya, M. S., & Bodenheimer, P.** (1965), *ApJ*, 142, 841 — Mixing-length convection with radiative losses.
- **Hummer, D. G., & Rybicki, G. B.** (1971), *MNRAS*, 152, 1 — Impact-parameter (core & tangent) spherical radiative transfer.
- **Jiang, G.-S., & Shu, C.-W.** (1996), *J. Comput. Phys.*, 126, 202 — Fifth-order WENO reconstruction.
- **Käppeli, R., & Mishra, S.** (2014), *J. Comput. Phys.*, 259, 199 — Well-balanced hydrostatic Euler schemes.
- **Kurucz, R. L.** (1970), *SAO Spec. Rep.* 309; (1993), *ATLAS9 Stellar Atmosphere Programs*, CD-ROM No. 13 — ATLAS9 format.
- **Ludwig, H.-G.** (1992), PhD thesis, Univ. Kiel — Opacity binning & Planck/Rosseland bridging.
- **Magic, Z., Collet, R., Asplund, M., Trampedach, R., Hayek, W., Chiavassa, A., Stein, R. F., & Nordlund, Å.** (2013a), *A&A*, 557, A26 — Stagger grid of 3D stellar atmospheres.
- **Magic, Z., Collet, R., Hayek, W., & Asplund, M.** (2013b), *A&A*, 560, A8 — $\langle\mathrm{3D}\rangle_\tau$ horizontal & temporal averaging.
- **Magic, Z., Weiss, A., & Asplund, M.** (2015), *A&A*, 573, A89 — 3D-calibrated $\alpha_\mathrm{MLT}$ ($s_\mathrm{bot}$) for Henyey MLT.
- **Mihalas, D.** (1978), *Stellar Atmospheres*, 2nd ed., Freeman — Radiative transfer, diffusion approximation, Eddington–Barbier relation, geometric dilution, grey Eddington $P_\mathrm{rad}$.
- **Nordlund, Å.** (1982), *A&A*, 107, 1 — Opacity binning & tilted-grid long characteristics.
- **Olson, G. L., & Kunasz, P. B.** (1987), *JQSRT*, 38, 325 — Linear-source-function formal solution.
- **Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P.** (2007), *Numerical Recipes*, 3rd ed., CUP — Safeguarded Newton–Raphson (`rtsafe`).
- **Prša, A., et al.** (2016), *AJ*, 152, 41 — IAU 2015 Resolution B3 nominal solar values.
- **Sackur, O.** (1911), *Ann. Phys.*, 36, 958; **Tetrode, H.** (1912), *Ann. Phys.*, 38, 434 — Monatomic ideal-gas entropy zero point.
- **Shu, C.-W., & Osher, S.** (1988), *J. Comput. Phys.*, 77, 439 — Third-order SSP Runge–Kutta integration.
- **Stein, R. F., & Nordlund, Å.** (1998), *ApJ*, 499, 914 — Solar granulation simulations (Stagger methods).
- **Tiesinga, E., Mohr, P. J., Newell, D. B., & Taylor, B. N.** (2021), *Rev. Mod. Phys.*, 93, 025010 — CODATA 2018 physical constants.
- **Toro, E. F.** (2009), *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed., Springer — MUSCL-Hancock and HLLC.
- **Toro, E. F., Spruce, M., & Speares, W.** (1994), *Shock Waves*, 4, 25 — HLLC Riemann solver.
- **van Leer, B.** (1974), *J. Comput. Phys.*, 14, 361; (1979), *J. Comput. Phys.*, 32, 101; (1984), *SIAM J. Sci. Stat. Comput.*, 5, 1 — van Leer limiter & MUSCL-Hancock scheme.
- **Vögler, A., Bruls, J. H. M. J., & Schüssler, M.** (2004), *A&A*, 421, 741 — Non-grey opacity binning & blended heating rate.
- **Vögler, A., Shelyag, S., Schüssler, M., Cattaneo, F., Emonet, T., & Linde, T.** (2005), *A&A*, 429, 335 — MURaM radiative heating and boundary conditions.

### Microphysics & 1D SPHERA Data Sources

#### Abundances, Partition Functions & Chemical Equilibrium
- **Grevesse, N., Asplund, M., & Sauval, A. J.** (2007), *Space Sci. Rev.*, 130, 105 (GAS07; default); **Anders & Grevesse** (1989) (AG89); **Grevesse & Sauval** (1998) (GS98); **Lodders** (2003) (L03); **Asplund et al.** (2005) (AGS05); **Asplund et al.** (2009) (AGSS09); **Lodders, Palme & Gail** (2009) (L09); **Asplund, Amarsi & Grevesse** (2021) (AAG21); **Magg et al.** (2022) (MB22); **Bergemann, Lodders & Palme** (2025, doi:10.5281/zenodo.14988840) (BLP25).
- **Barklem, P. S., & Collet, R.** (2016), *A&A*, 588, A96 — Diatomic $K_p(T)$, partition functions, and ionization energies.
- **Kramida, A., Ralchenko, Yu., Reader, J., & NIST ASD Team** (2023) — NIST atomic partition functions & energy levels.
- **Visser, B., et al.** (2019), *J. Chem. Phys.*, 150, 084304; **Aquilina, N. J., et al.** (2024) — Revised $\text{C}_2$ dissociation energy ($6.240\text{ eV}$).
- **Ruscic, B., et al.** — Active Thermochemical Tables (ATcT v1.228) & NIST CCCBDB 0 K polyatomic atomization energies.
- **Huber, K. P., & Herzberg, G.** (1979) — Fallback diatomic spectroscopic constants.

#### Atomic, Hydrogen, Alkali, Continuum & Molecular Opacities
- **Kurucz, R. L.** (2017) — `gfall08oct17.dat` atomic line list.
- **Stehlé, C., & Hutcheon, R.** (1999), *A&AS*, 140, 93 — MMM Stark profiles (Lyman, Balmer, Paschen).
- **Tremblay, P.-E., & Bergeron, P.** (2009), *ApJ*, 696, 1755 — Unified VCS + HM88 Brackett Stark profiles (`tremblay.dat`).
- **Allard, N. F., et al.** (2016), *A&A*, 589, A21; (2019), *A&A*, 628, A120 — Unified $\text{Na/K--H}_2/\text{He}$ resonance wings.
- **Barklem, P. S., Anstee, S. D., & O'Mara, B. J.** (1998), *PASA*, 15, 336; **Barklem, Piskunov & O'Mara** (2000a, 2000b), *A&AS* 142, 467 / *A&A* 363, 1091; **Barklem & Aspelund-Johansson** (2005), *A&A*, 435, 373 — ABO collisional broadening.
- **Ali & Griem** (1966); **Hooper** (1968); **Griem** (1960, 1967); **Hummer & Mihalas** (1988); **Humlíček** (1982); **Birch & Downs** (1994); **Unsöld** (1955) — Hydrogen broadening, occupation probabilities, Voigt profile, air-to-vacuum conversion.
- **McLaughlin et al.** (2017); **John** (1975, 1988, 1994); **Nahar** (2021 & NORAD); **Seaton** (1959); **Cunto et al.** (1993, TOPbase); **Verner et al.** (1996); **van Hoof et al.** (2014); **Stancil** (1994); **Abel et al.** (2011, 2012); **Gustafsson & Frommhold** (2011); **Borysow** (2002); **Colgan et al.** (2016); **Dalgarno & Williams** (1962); **Tennyson et al.** (2023, 2024) & **Mitev et al.** (2025, ExoPhoto); **Heays et al.** (2017) & **Hródmarsson & van Dishoeck** (2023, Leiden); **Wheeler et al.** (2023, 2024, Korg.jl) — Continuous absorption, photoionization, CIA, Rayleigh scattering, and UV photodissociation.
- **Tennyson, J., Yurchenko, S. N., et al.** (2016, 2020, 2024) — ExoMol molecular line lists; **Chubb et al.** (2021), *A&A*, 646, A21 — ExoMolOP cross-sections; **Barton et al.** (2017) — ExoMol `.broad` format.
