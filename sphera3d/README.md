# SPHERA-3D: 3D LTE radiation hydrodynamics (box in a star, or star in a box)

`sphera3d/` is a separate 3D code built on top of the 1D SPHERA package. It **imports** SPHERA's EOS,
abundances, continuum, atomic-line and ExoMol molecular opacities and the 1D solver (for the reference model), but
does **not** modify any file of the 1D code. Everything 3D-specific (code, caches, runs) lives in this folder.

```
python sphera3d/example_3d.py          # the Sun (grid, rays and run length as set in the file)
```

With the `RunConfig` defaults (`example_3d.py` may set other values) this is the Sun on 64^3 cells, plane-parallel
radiative transfer (automatic for log g >= 4.0) with 4 opacity bins, 60 min of stellar time.

Outputs in `sphera3d/runs/<run_name>/`:

| file | content |
|---|---|
| `png/frame_NNNNN.png` | `n_frames` progress frames evenly spaced in time, the first at t = 0 and the last at the end of the run (intensity map, T slice + velocities, v_z map, Teff(t), v_rms(t)) |
| `<run_name>.mp4` | video assembled from all frames (H.264 through the `imageio-ffmpeg` bundled ffmpeg) |
| `snapshots/snap_XXXXXXXs.npz` | full state every `snapshot_every` s (rho, v, e, T, P, history) - also restart files: `run_3d(cfg, restart_from=...)` |
| `summary.json` | final Teff (time average over the last `teff_average_fraction` of the run, with its standard deviation), run info |
| `<run_name>_3d_average.mod` / `.atm` | MARCS and ATLAS9 files of the averaged 3D model (see "1D model atmosphere files" below) |
| `run.log` | console log |

`example_3d.py` finds the SPHERA folder from its own location (as `example.py` does), so it runs from any
working directory; `output_dir` (None = `sphera3d/runs`) sets where the run folders go.

Re-using a `run_name`: a fresh run deletes the folder's old `png/frame_*.png` and `snapshots/snap_*.npz`
(other files are left alone) and starts a new `run.log`; `<run_name>.mp4` and `summary.json` are replaced when the
run finishes. A restart (`restart_from=...`) keeps everything and numbers its frames after the highest existing one
(delete the frames drawn after the restart snapshot's time first, or the video repeats them).

Frame and video settings (`RunConfig`, all set in `example_3d.py`): `frame_width` x `frame_height` [px] is the size of
the PNGs and of the video (even numbers; the panel layout scales with the size), `video_fps` the frame rate and
`video_crf` the H.264 constant rate factor (0 lossless, 18 visually lossless, 23 ffmpeg default, 51 worst; at
1280x720 the same 17 frames take 0.25 MB at CRF 18 and 0.08 MB at CRF 30). `n_frames` (default 120) PNG frames are
written, evenly spaced from t = 0 to the end of the run (both included); each becomes one video frame, so the video
lasts n_frames / video_fps s. A restart continues the same schedule. Setting `n_frames = None` falls back to the
older `png_every` (a frame every so many seconds of stellar time, automatic: 30 s x f_t).

Performance (GPU): the radiative transfer and the hydro step run as fused CUDA kernels (`gpu_rt.py`,
`gpu_hydro.py`) that follow the array code expression for expression (agreement to rounding, ~1e-16 per step;
the 60-min solar run gives the same Teff to 0.1 K). At 64^3 (plane-parallel, 4 bins) a step takes ~11 ms (RT 4.6 ms, hydro 3.4 ms) instead
of ~45 ms with the array code, and the GPU is ~95% busy; the 60-min solar run takes ~2.6 min including 120 frames.
The PNG frames (~0.2 s each with matplotlib) are drawn in `frame_workers` background processes (default 2), so
the simulation does not wait for them: a 15-min run with a 1920x1080 frame every 10 s went from 51 s to 37 s, with
pixel-identical frames. Set `frame_workers = 0` to draw in the main process. The CPU fallback and the experimental
open bottom use the array code.

Scripts that call `run_3d` must do so under `if __name__ == "__main__":` (as `example_3d.py` does): on Windows the
frame workers re-import the main script. Without the guard the workers refuse to start a second run (the run
folder is not touched) and the frames are drawn in the main process instead.

Caches (built once per composition/parameters) go to `sphera3d/cache/`: the (rho, e) EOS table (~10 s), the binned
opacity table and the 1D reference model (~5 min on the GPU, mostly the 1D reference model and 126 000-wavelength
opacity evaluations).

## Files

| file | role |
|---|---|
| `config.py` | `RunConfig` (star, box, numerics, output) and the stretched vertical grid `make_z_grid` |
| `scaling.py` | automatic box, grid, layer depths, run times and table ranges for any Teff, log g and mass |
| `backend.py` | GPU (CuPy) if available, otherwise NumPy on the CPU |
| `eos_table.py` | tabulated EOS T, P, Gamma_1 as functions of (log rho, log e) from SPHERA's EOS (Saha + molecules) |
| `opacity_bins.py` | 1D reference model + opacity binning of SPHERA's full opacities (continuum + atoms + molecules) |
| `rt.py` | long-characteristics LTE radiative transfer in the box, radiative heating rate Q_rad, emergent flux |
| `rt_spherical.py` | spherical radiative transfer (core and tangent rays through a spherical shell; GPU kernels in `gpu_rt.py`) |
| `hydro.py` | compressible hydrodynamics (MUSCL-Hancock + HLLC), gravity g(r), boundaries, bottom heating layer |
| `gpu_ops.py` | fused CuPy kernels for the table lookups and plane shears (CPU uses the NumPy code paths) |
| `gpu_rt.py` | fused CUDA kernels for the whole radiative-transfer solve (4 kernels: ray sweeps, optical depth, heating, flux) |
| `gpu_hydro.py` | fused CUDA kernels for a hydro step with the closed bottom (5 kernels: primitives, ghost cells, EOS, slopes + predictor, HLLC update) |
| `hydro_weno.py` | the alternative `hydro_scheme = "weno5"`: WENO5-Z reconstruction, HLLC-LM fluxes, SSP-RK3 (array code) |
| `gpu_hydro_weno.py` | fused CUDA kernels for the `"weno5"` scheme (per Runge-Kutta stage: primitives, ghost cells, EOS, x/y/z fluxes, update) |
| `initial.py` | starting model: 1D reference atmosphere + adiabatic interior in discrete hydrostatic equilibrium + velocity seed |
| `viz.py` | PNG frames and the MP4 |
| `run.py` | box in a star: main time loop, diagnostics, Teff, snapshots, summary |
| `example_3d.py` | example driver (Sun), laid out like the 1D `example.py` |
| `initial_global.py` | star in a box: whole-star starting model (1D atmosphere + MLT envelope + core, smoothed gravity), cell averages, velocity seed |
| `hydro_global.py` | star in a box: hydrodynamics on a cube with well-balanced spherical gravity, open faces, core heating/drag, floors |
| `rt_global.py` | star in a box: long characteristics along 26 (or 14) lattice directions, conservative heating, luminosity, images (CUDA + NumPy) |
| `run_global.py` | star in a box: main loop, implicit radiative update, R*, Teff, frames, summary |
| `export1d.py` | MARCS (.mod) and ATLAS9 (.atm) files of the averaged 3D model, written at the end of every run |

## Geometry: box in a star with radial gravity

The model is a Cartesian box (x, y horizontal, periodic; z vertical) that represents a small patch of the stellar
surface. z is the height above R1, the radius of the tau_Ross = 1 layer of the 1D reference model, where
g(R1) = 10^logg, so R1 = sqrt(G M / g) (the radius convention of spherical MARCS models; Gustafsson et al.
2008). Gravity varies with height as for a sphere,

    g(z) = G M / (R1 + z)^2 ,

which matters for giants (extended atmospheres) and is a ~10^-4 effect for the Sun. The emergent flux at the top
of the box (radius R1 + z_top) is converted to the flux at R1, F(R1) = F_top (1 + z_top/R1)^2, before Teff is
computed. The radiative transfer is either plane-parallel within the box or spherical (see "Spherical radiative
transfer" below). The default `rt_geometry = "auto"` chooses as the 1D code's `geometry = "auto"` does:
plane-parallel for log g >= 4.0 (dwarfs, the Sun), spherical below (subgiants, giants, supergiants); the run log
says which one was taken. `"plane-parallel"` or `"spherical"` forces one.

## Any star: automatic box, grid and run times

Every length and time of the set-up that was chosen for the Sun is, by default (`None` in `RunConfig` /
`example_3d.py`), scaled to the star from its 1D reference model (`scaling.py`):

* lengths with the surface pressure scale height H_p = P/(rho g) at tau_Ross = 1 (the Sun: 150 km): box width
  (40 H_p), bottom (-17.3 H_p), the widths of the fine part of
  the stretched vertical grid, the bottom heating layer, the initial velocity seed and the integration step of the
  adiabat below the 1D model;
* the top: where the 1D model, continued isothermally above its own top (log tau_Ross = -6.9), reaches
  log tau_Ross = -8 (the Sun: 1.15 Mm, ~7.7 H_p; until 2026-12 it was 3.7 H_p = 0.55 Mm, log tau ~ -4). The 3D upper
  photosphere is hotter and denser than the 1D model at the same height, so this margin is needed for the 3D model
  to cover log tau -6.9 (the top of the 1D reference model) in most columns. The grid stretching above the
  surface (`dz_ratio_top`, automatic) keeps the photosphere's cells as fine as with the old top; only the thin
  upper layers get coarser cells. The starting model's hydrostatic pressure is anchored at the surface (z ~ 0) and
  integrated down and up from there, so the deep layers start exactly as with the old top (anchoring at the top
  carried the error of the coarse upper cells down: the Sun came out 5519 K instead of 5782 K). Test, Sun 60 min:
  5782 +- 12 K with the new top, 5780 +- 11 K with the old; the 1D average covers log tau -7.55 to +7.35. A top
  at log tau -9 was tried and failed: its thinnest cells evacuated. The high top needs enough vertical cells: if
  the cells at the top would be more than 0.75 H_p high (for the Sun nz < 48), the automatic top is lowered until
  they are not, with a warning (Sun, nz = 32: top 0.82 Mm instead of 1.17 Mm, log tau ~ -6.1; the 3D model then
  covers log tau_Ross -5.35 to +7.35 and the 1D files take the layers above from the 1D model). With ~1 H_p
  cells at the top the upper atmosphere, cooling and contracting in the first minutes, collapsed: the top layer
  emptied and a 32^3 Sun left the tables after 140 s (with an open or a closed-for-inflow top alike). With the
  lowered top the same 32^3 run completes its 2 hours (Teff 5719 +- 16 K). nz = 48 (top cells 0.70 H_p) runs with
  the full top;
* times with the dynamical time t_u = H_p / sqrt(P/rho) (the Sun: 23 s): run length (156 t_u), frame and snapshot
  intervals, radial-mode damping and bottom relaxation time. The number of time steps per run stays about the same.
  `run_time_factor` (default 1.0) multiplies the automatic run length and snapshot interval of both model types
  (2.0 = twice as long; the frames keep their number `n_frames`); physical relaxation and damping times are not
  scaled, and an explicit `t_end` / `snapshot_every` is used as given.
* the EOS and opacity table ranges are widened, on the same grids, to cover the T, P and rho of the starting
  structure with margins (log T -0.25/+0.15 dex - the upper atmosphere cools further in 3D than in 1D, by
  several hundred K in cool giants - and log P, log rho -1/+0.5 dex); for the Sun they stay as before.
* safety: radiation may not cool gas within 12% of the coolest tabulated temperature, nor heat gas within 12% of
  the hottest (outside the tables the EOS and opacities would be clamped and the gas runs away), and a hard floor
  keeps the internal energy at or above its value at that temperature (gas can also cool by expansion, e.g. in
  the supersonic flows near the top of cool supergiants). The energy the floor adds is accounted for and reported
  relative to the radiated energy (`energy_added_by_floor_fraction` in `summary.json`, a warning above 1%: then the
  Teff is not reliable). The run warns when a cell reaches a table edge and stops with a clear message if more
  than 0.1% of the cells do. In the solar model the floor only holds some cells of the topmost layers (log tau_Ross
  below about -7, where downflows at the closed-for-inflow top expand and cool; at 128^3 ~10% of the top layer)
  and adds ~3e-8 of the radiated energy.
* density floor: no cell may fall below 1% of its layer's horizontal mean density (`RHO_FLOOR_REL` in
  `hydro.py`). At 128^3 the topmost layers (log tau_Ross < -6) carry supersonic flows (Mach up to 4), and a strong
  downflow at the closed-for-inflow top can drain a cell to 1e-5 of the layer mean within a second; the
  near-vacuum cell then heated beyond the tables and its radiation made its neighbours run away (128^3 Sun,
  MUSCL, t = 1756 s). Mass is added at rest (momentum and specific internal energy kept, so the cell slows down);
  it is reported as `mass_added_by_density_floor_fraction` in `summary.json` (~1e-11 of the box mass for the Sun).

For the Sun the scale factors are 1 to within the accuracy of the 1D reference model (1.0000 +- 2e-4 for the
default Teff 5777 K, log g 4.44; log g 4.436 gives 1.009). Values set explicitly are
used as given (cm, s). The run prints H_p, the scale factors, the resulting box in Mm and in H_p and the run time,
and stores them under `auto_scaling` in `summary.json`. The time axis of the frames switches to hours or days for
long runs.

Very extended stars: when H_p is no longer small compared with the radius R1 (roughly log g < 0.5 for cool
supergiants) a box of 40 x 17 H_p would be larger than the star. The box is then limited to 0.5 R1 wide and
0.25 R1 deep and high, with a warning in the log and in `summary.json`. Such a model runs, but the convection is
squeezed into a few scale heights and the result is not reliable - these stars need a global "star-in-a-box"
model (e.g. CO5BOLD's), which this code is not. Between those limits the box can span a good fraction of the
radius (Arcturus: 15% wide, 6% deep); gravity then follows g(r), and spherical radiative transfer (automatic for
log g < 4.0) makes the rays follow the curved geometry too (with plane-parallel rays forced, a note is printed when
the box spans more than 10% of R1 or 5% in depth).

Tests with everything automatic (64^3, bottom entropy from the 1D model, Teff averaged over the second half; made
with the earlier box top at 3.7 H_p above the surface - the solar box is now 6 x 3.75 Mm):

| star | Teff, log g, M | H_p | box (wide x deep) | run | Teff(3D) | notes |
|---|---|---|---|---|---|---|
| Sun | 5777, 4.44, 1.0 | 150 km | 6 x 3.15 Mm | 60 min | 5778.8 +/- 11.7 | identical to the hand-set solar box |
| M dwarf | 3000, 5.50, 0.15 | 4.1 km | 0.16 x 0.085 Mm | 2.9 min | 3059.1 +/- 7.7 | |
| Arcturus | 4286, 1.66, 1.08 ([M/H] -0.52, [a/M] +0.2) | 69 000 km | 2750 x 1444 Mm | 21.9 d | 4355.0 +/- 9.1 | box 16% of R1 wide |
| red supergiant | 3500, -0.50, 15 | 8.4e6 km | 3.3e5 x 1.8e5 Mm | 7.9 yr | 3668.5 +/- 12.2 | box 42% of R1 wide; supersonic flows near the top, grid-scale noise in the intensity; temperature floor added 0.03% of the radiated energy; indicative only |

The 3D Teffs lie 1-5% above the 1D values for the same deep entropy, i.e. the 3D surface convection carries the
flux more efficiently than 1D mixing-length theory with alpha = 1.5 in these stars (use `s_bottom` to predict
Teff for a chosen entropy). The red supergiant is at the edge of what a local box can do: H_p is 1% of the radius
and the box spans 42% of it.

## Hydrodynamics

Conservation laws for mass, momentum and total energy (the Euler equations with gravity and a radiative source,
as in solar and stellar surface-convection codes, e.g. Nordlund 1982; Stein & Nordlund 1998; Voegler et al. 2005;
Freytag et al. 2012; E = rho (e + v^2/2), e includes ionisation and dissociation energy):

    d rho/dt    + div(rho v)          = 0
    d(rho v)/dt + div(rho v v + P I)  = -rho g(z) e_z
    d E/dt      + div((E + P) v)      = -rho g(z) v_z + Q_rad

* EOS: P(rho, e), T(rho, e), Gamma_1(rho, e) by bilinear interpolation in (log rho, log(e + e_off)) of a table built
  from `sphera.eos_chemistry.EOSSolver` (same chemistry as the 1D models: Saha ionisation and molecular
  equilibrium with the partition functions and equilibrium constants listed under "Physical data" below).
  Round-trip accuracy: T and P to ~2e-4 median, Gamma_1 to ~6e-4 median.
* Scheme: unsplit finite volume, MUSCL-Hancock (van Leer 1979, 1984; Toro 2009) with the van Leer (1974) slope
  limiter and a primitive-variable half-step predictor, and HLLC fluxes (Toro, Spruce & Speares 1994; Toro 2009);
  explicit time step limited by the Courant condition (Courant, Friedrichs & Lewy 1928),
  dt = CFL / max(sum_i (|v_i| + c_s)/dx_i), CFL = 0.4.
* Alternative scheme, `hydro_scheme = "weno5"` (`example_3d.py`; default `"muscl"`, the scheme above; box in a
  star only - the star-in-a-box model always uses MUSCL-Hancock): fifth-order WENO-Z reconstruction of the
  primitive variables (Jiang & Shu 1996; Borges et al. 2008, with the exponent-2 weights of Castro, Costa & Don
  2011), the low-dissipation HLLC-LM Riemann solver (Fleischmann, Adami & Adams 2020: the outer wave speeds of
  HLLC are scaled by phi = sin(min(1, Ma/0.1) pi/2), which removes the excess acoustic dissipation of HLLC at the
  low Mach numbers of most of the convection zone and is plain HLLC above Mach 0.1), and third-order
  strong-stability-preserving Runge-Kutta time stepping (Shu & Osher 1988; Gottlieb & Shu 1998) with Q_rad held
  fixed over the step. Same equations, grid, time-step rule, boundaries and well balancing: in z the pressure is
  reconstructed as its deviation from discrete hydrostatic equilibrium around each cell, so a hydrostatic box
  stays at rest (tested: |v|/c_s ~ 1e-13 after 200 steps, as with MUSCL). The ghost cells (whose five-cell stencil
  leaves the grid) and any face state with rho, P <= 0 or e below the floor use first-order states. The fused GPU
  kernels (`gpu_hydro_weno.py`) agree with the array code (`hydro_weno.py`, also used on the CPU) to 2e-15.
  Test, Sun 64^3 with the defaults otherwise, 60 min (Teff and velocities averaged over the last 30 min):

  | scheme | Teff(3D) | v_z rms at z = 0 | v_rms (box) | intensity contrast (t = 60 min) | time per step | run |
  |---|---|---|---|---|---|---|
  | `muscl` | 5775.8 +- 15.6 K | 2.24 km/s | 0.73 km/s | 15.9% | 12.9 ms | 2.2 min |
  | `weno5` | 5759.1 +- 16.5 K | 2.29 km/s | 0.80 km/s | 15.7% | 32.1 ms | 5.6 min |

  The `weno5` model has visibly finer structure (narrower lanes, more small granules and fragments) and faster
  deep flows - less numerical diffusion at the same grid - and the same Teff within its fluctuations. Its hydro
  costs ~2.5x as much per step (three stages); with spherical radiative transfer or many bins the RT dominates and
  the difference shrinks.
* Well balancing (in the spirit of Kaeppeli & Mishra 2014): in z the pressure is reconstructed as its deviation
  from discrete hydrostatic equilibrium,
  P_{k+1} - P_k = -(rho_k g_k dz_k + rho_{k+1} g_{k+1} dz_{k+1}) / 2. A hydrostatic box therefore stays at rest
  to round-off (tested: |v| = 0 and mass drift 1e-14 after 400 steps).
* Vertical grid: stretched; for the Sun at 64^3 the cell height is 15 km at the surface (needed: the photospheric
  temperature gradient must be resolved - with uniform 49 km cells the emergent flux of the 1D model is 2% low in
  Teff), growing to 89 km at the bottom and 79 km at the top (half of that at 128^3).
* Boundaries: periodic in x and y. Top: open for outflows, closed for inflows (as in MURaM simulations, e.g.
  Chen et al. 2023); ghost cells in
  discrete hydrostatic equilibrium at the top cell's specific energy, velocities copied where the top cell flows
  out, v_z mirrored (no mass flux) where it flows in. With the velocities copied for inflows too, a persistent
  downflow at the top kept pumping gas in from ghosts whose density followed the draining top cell: the cell
  emptied (density 1e-5 of the layer mean), then went supersonic and hotter than the tables (a 128^3 Sun
  stopped at t = 1417 s).
* Bottom, `bottom_boundary = "closed"` (default): a solid wall (zero mass and energy flux through the bottom face,
  mirrored velocities, ghost densities in discrete hydrostatic equilibrium) plus a heating layer: in the lowest
  `bottom_relax_depth` (0.4 Mm) the specific internal energy is relaxed towards the starting adiabat with rate
  w(z)/`bottom_relax_time` (60 s at the bottom, w falling quadratically to 0 at the top of the layer). This layer
  supplies the energy radiated at the surface and regulates itself: cold downflows arriving at the bottom are
  re-heated. Mass is conserved (drift ~1e-4 per hour through the open top).
* Bottom entropy, `s_bottom` (see the next section): with a value set, the starting interior and the heating layer
  use the adiabat of that specific entropy, and the layer relaxes each cell towards the energy of that adiabat at
  the cell's own density.
* Bottom, `bottom_boundary = "open"` (experimental): ghost cells in discrete hydrostatic equilibrium; where the
  flow enters (v_z > 0) the ghost gas has the specific internal energy of the starting adiabat, outflows leave
  freely; the horizontal mean gas pressure of the ghost layers is held at its initial value. In tests at this
  resolution this boundary is unstable: once the deep flows become fast their turbulent pressure lets mass flow in
  (+72% in 25 min) and the model runs away. It is kept for experiments only.
* Radial p-mode damping: the horizontal mean of v_z is relaxed to zero on `radial_damping_time` (300 s);
  internal energy is left unchanged.

## Bottom entropy and Teff as a prediction

In a convective envelope the energy flux that reaches the surface is set by the specific entropy s of the deep
adiabat and by how efficiently the surface layers convect, so for a given gravity and composition a 3D box takes
s at the bottom as input and Teff comes out of it.

* `s_bottom = None` (default): the deep adiabat is that of the 1D reference model (taken from its deepest point,
  continued downward with the EOS nabla_ad), and the heating layer relaxes the gas to the starting e(z) profile.
  Teff then largely follows the 1D model's Teff (the Sun: 5779 K for the 5777 K model).
* `s_bottom = value` [erg/g/K]: the interior below the 1D model's deepest point is put on the adiabat with this
  entropy, and the heating layer keeps the bottom on it. The emergent flux, and so Teff, is then a prediction of
  the 3D model for (s_bottom, log g, composition). The 1D reference model (from `teff`) is still used for the
  opacity binning and for the upper atmosphere of the starting model; if the predicted Teff ends up far from
  `teff`, set `teff` closer to it and run again so the opacity bins match.

Every run prints the 1D model's deep-adiabat entropy at the bottom of the box (the Sun, 64^3 box down to -2.6 Mm:
s = 1.67725e9 erg/g/K at the time of these tests; 1.67772e9 with the current 1D model for log g 4.436) and writes it with the value used to `summary.json` (`s_1d_reference_erg_g_K`,
`s_bottom_erg_g_K`). Measured response of the solar 64^3 box (40 min, Teff averaged over the last 20 min):

| s_bottom [erg/g/K] | vs 1D adiabat | Teff(3D) |
|---|---|---|
| 1.66047e9 | -1% | 5687.8 +/- 8.4 K |
| 1.67725e9 | 1D value | 5802.5 +/- 7.8 K |
| 1.69402e9 | +1% | 5884.2 +/- 13.6 K |

so roughly +/-100 K in Teff per +/-1% in s. With s_bottom equal to the 1D value Teff comes out ~20 K above the
default set-up (5779 K over 30-60 min), because the default relaxes to the starting e(z) profile while s_bottom
relaxes to the adiabat at each cell's density, and the table adiabat differs from the nabla_ad integration by
~3e-4 in s.

Entropy scale. SPHERA's EOS has no entropy, so the 3D EOS table integrates T ds = de + P d(1/rho) on the EOS's
native (T, P) grid (along the isotherm 4000 K, then along every isobar, using converged points only) and maps s
onto the (rho, e) table. Zero point: at 4000 K and 1 dyn/cm^2 (neutral atomic gas) s equals the Sackur-Tetrode
(Sackur 1911; Tetrode 1912) entropy of H (g = 2) and He (g = 1) atoms, nuclear spins excluded; metals and electrons are neglected there
(~1e-4 of the particles). Checks: s is constant to 3e-4 along the adiabat integrated with the EOS nabla_ad
(z = -0.1 to -3 Mm, T to 23000 K); two different integration paths agree to 1e-4 (median) and 1e-3 near the box
bottom, so s is good to ~0.1%. Other codes (e.g. the Stagger grid) use other EOS and zero points: compare entropy
differences between models of one code, not absolute values across codes.

## Radiative transfer (LTE, opacity binning)

The transfer equation along a ray, dI/dtau = S - I with S = B (LTE, scattering treated as absorption in the
binned extinction; e.g. Mihalas 1978), is solved for every opacity bin b and direction.

### Opacity binning (Nordlund 1982; Ludwig 1992; Voegler et al. 2004; Collet et al. 2011)

1. A SPHERA 1D model atmosphere for the same star is computed (the "reference model").
2. For every one of SPHERA's 126 000 opacity-sampling wavelengths the depth of formation
   x_lambda = log10 tau_Ross(tau_lambda = 1) in the reference model is found.
3. The wavelengths are sorted into bins by x_lambda. `n_opacity_bins` (default 4, set in `example_3d.py`) puts
   n - 1 edges evenly spaced from log tau_Ross = 0 to -3: 4 bins -> edges (0, -1.5, -3) (continuum-forming, weak
   lines, strong lines, the strongest lines/bands); 6 bins -> (0, -0.75, -1.5, -2.25, -3); 2 bins -> (0); 1 bin ->
   a single, grey-like bin. With `n_opacity_bins = None` the explicit `bin_edges` are used. The radiative transfer
   costs about n times one bin, and every new bin count builds (and caches) its own opacity table once.
4. For each bin and each (T, P_gas) of a table (59 x 101 points, log T 3.30-4.75, log P -3-9.5), SPHERA computes
   the full monochromatic opacity (continuum, atomic lines, molecular lines) and forms

       kappa_b = W kappa_Planck,b(absorption) + (1 - W) kappa_Ross,b(absorption + scattering),
       W = exp(-2 tau_b,ref(P))

   (Planck mean where the bin is optically thin, Rosseland mean where it is thick, with the exp(-2 tau) bridge of
   Ludwig 1992 / Voegler et al. 2004; tau_b,ref(P) is the bin's Rosseland optical depth in the reference model at
   that pressure). Scattering is left out of the optically thin (Planck) part and of the source function, as in
   Collet et al. (2011).
5. The bin source functions are S_b(T) = sum over the bin's wavelengths of B_lambda(T) d lambda, so
   sum_b S_b = sigma T^4 / pi to 1e-4.

Accuracy check: the emergent flux of the 1D reference model computed with the 4 bins on a fine vertical grid gives
Teff = 5782 K for the 5777 K model (+0.1%).

### Formal solution: long characteristics, q = I - S

Directions: n_mu = 2 Gauss-Legendre inclinations per hemisphere (Abramowitz & Stegun 1964) x n_phi = 4 azimuths,
upward and downward (16 directions, weights w = w_mu / (2 n_phi), sum 1). For an inclined direction every
horizontal plane k is shifted (periodic bilinear interpolation) by (z_k - z_0) tan(theta) (cos phi, sin phi) so that
the rays become the grid columns (the tilted-grid long characteristics of Nordlund 1982; Stein & Nordlund 1998). Along each column the quantity q = I - S satisfies dq/dtau = -q - dS/dtau, and with S linear in tau
between grid points the exact update is

    q_k = q_{k-1} exp(-dtau) - (S_k - S_{k-1}) (1 - exp(-dtau)) / dtau,   dtau = (chi_k + chi_{k-1})/2 * dz / mu

(the linear-source-function integral of Olson & Kunasz 1987), which stays accurate in the deep layers where I
and S nearly cancel. Boundary conditions: diffusion at the bottom (q = -dS/dtau, the diffusion approximation;
Mihalas 1978); at the top the unresolved overlying atmosphere radiates inward
I- = S_top (1 - exp(-tau_top / mu)), tau_top = chi_top H_p (isothermal column).

Radiative heating (energy equation source), two equivalent forms blended per bin:

    Q_J = 4 pi sum_b chi_b (J_b - S_b) = 4 pi sum_b chi_b sum_rays w q_b                    (optically thin)
    Q_F = -div F_rad = -4 pi sum_b sum_ray-pairs w mu d(q_up - q_dn)/dz |along the ray      (optically thick)
    Q_rad = sum_b [ W_b Q_J,b + (1 - W_b) Q_F,b ],   W_b = exp(-tau_b,vertical / 0.3)

Both are exact for the exact intensity, but with a linear source function and cells of Delta tau >> 1 (the deep
layers have 10^3 - 10^6 per cell) the J - S form is wrong by a factor ~Delta tau (test: Delta tau_cell = 50 gives
37x the exact heating), while the flux divergence stays exact (cf. Voegler et al. 2004, 2005).

Emergent flux at the top: F = 4 pi sum_b sum_rays(up) w mu I+ - (incoming), and
**Teff = [ <F_top> (1 + z_top/R1)^2 / sigma ]^(1/4)**, horizontally averaged; the reported Teff is the time
average over the last `teff_average_fraction` (50%) of the run.

Stiffness: Q_rad is applied with a local implicit factor, Q_eff = Q / (1 + dt lambda), lambda = 4 pi sum_b
chi_b dB_b/dT (1 - exp(-chi_b dz)) / (chi_b dz) / (rho c_v), which lets the explicit hydro time step be used in the
optically thin layers; the steady state (Q = 0) is unchanged.

Tests: analytic linear source function (Eddington-Barbier relation, Mihalas 1978; flux exact to 3e-5), isothermal atmosphere
(J - S = -S/2 at the surface), GPU and CPU agree to 1e-16.

## Spherical radiative transfer (`rt_geometry = "spherical"`, automatic for log g < 4.0)

Memory: the solver keeps four intensity arrays per ray family, bin and cell. With many families (2 + n_tangent
impact parameters x n_phi azimuths) and bins they would not fit on the GPU (80 families x 8 bins x 96^3 = 18 GB),
and on Windows the driver then silently moves the overflow to system RAM - the GPU runs only in short bursts. The
families are therefore processed in chunks that use ~25% of the free GPU memory, and their heating, J - S and
flux are summed (identical results, 1e-15). Example (96^3, 8 bins, n_mu 2, n_phi 8, n_tangent 8): 3.4 -> 0.40 s
per step, GPU memory 23 -> 3.8 GB.

The box is treated as a patch of a spherical shell: height z = r - R1, horizontal coordinates = arc length on the
sphere of radius R1 (the hydrodynamics stays Cartesian). Rays are straight lines in real space, described by
their impact parameter p (closest approach to the centre of the star) and azimuth (`rt_spherical.py`):

    mu(r) = sqrt(1 - p^2/r^2)    path s(r) = sqrt(r^2 - p^2)    angle from closest approach psi(r) = atan2(s, p)

so a ray becomes more radial as it climbs, and its horizontal position is R1 psi. Two kinds of rays, as in 1D
spherical model-atmosphere codes (the impact-parameter "core" and "tangent" rays of Hummer & Rybicki 1971; Mihalas
1978; used in spherical MARCS models, Gustafsson et al. 2008):

* core rays (p < r_bottom), from `n_mu` Gauss-Legendre angles on [mu_min, 1] at the stellar surface r = R1
  (z = 0), where mu_min is the angle of the ray that just grazes the box bottom: they cross the whole box,
  upward (diffusion boundary at the bottom) and downward along the same line. Placing the quadrature at the
  surface, where the emergent flux forms, keeps the default 2 angles accurate there (defined at the box bottom
  instead, the Sun came out 61 K too cool at t = 0);
* `n_tangent` tangent rays, p = the radius of levels spread evenly in height through the box: they enter at the
  top, go down to their turning level and back up on the other half of the line. They carry the near-horizontal
  directions (mu < sqrt(1 - r_bottom^2/r^2)) that core rays cannot reach in the upper layers.

Along every ray the same q = I - S scheme as in the plane-parallel case is integrated, with optical-depth steps
along the exact straight path. Angle weights at each level: core rays by the exact change of variables from the
surface angles (w_GL (R1/r)^2 mu_s/mu), tangent rays by the trapezoid rule on [0, mu_min(r)], normalised so that
J = S in an isotropic field. Heating rate (J - S and -div F along each ray, blended per bin) and emergent flux as
in the plane-parallel solver; the flux at the top is converted to Teff with (r_top/R1)^2 as before.

Tests (`rt_spherical.py`, GPU kernels in `gpu_rt.py`, NumPy path for the CPU):

* plane-parallel limit: the difference from the plane-parallel solver falls as 1/R1 (flux 1.2e-4, 1.2e-6, 1.2e-10
  for R1 = 1e18, 1e22, 1e30 cm on random fields): both solvers agree for large stars;
* geometric dilution: above a glowing opaque layer, through a transparent shell up to twice its radius, J/B
  converges to the exact dilution factor W = (1 - sqrt(1 - (r_c/r)^2))/2 (Mihalas 1978) and the flux to (r_c/r)^2 (plane-parallel:
  J/B = 1/2 and no dilution at all). With the default rays (2 core angles, 8 tangent rays) J is within 15-30% and
  the top flux within 15% in that extreme shell; with 8 and 40 within 3%. Real boxes extend at most a few % of R1
  above the surface, where the default is adequate; raise `n_mu` / `n_tangent` for more accuracy.
* GPU and CPU agree to 3e-16.
* cost: 17.4 ms per solve at 64^3 against 4.5 ms plane-parallel (24 ray families instead of 8).

Quadrature at t = 0 (same initial model, one RT solve, Teff from the emergent flux):

| star | plane-parallel n_mu 2 / 8 | spherical default (2, 8) | spherical (4, 16) | spherical (8, 64) | sphericity |
|---|---|---|---|---|---|
| Sun | 5747.0 / 5747.9 K | 5742.5 K | | 5746.7 K | -1 K |
| Arcturus | 4272.1 / 4273.2 K | 4259.5 K | 4257.0 K | 4256.1 K | -17 K |
| red supergiant | 3518.0 / 3519.5 K | 3491.5 K | 3483.7 K | 3481.8 K | -38 K |

"Sphericity" is converged spherical minus converged plane-parallel. The default rays are within 4-10 K of the
converged answer; (4, 16) is within 2 K. The static effect grows with H_p/R1 as expected: negligible for the Sun,
tens of K for giants. It is negative: rays that leave the box tangentially see less hot material below them.

Full runs (64^3, automatic box and run time; Teff = mean +- standard deviation over the second half):

| star | plane-parallel | spherical | difference |
|---|---|---|---|
| Sun, 300 s | 5224.49 K | 5219.72 K | -5 K |
| Arcturus (4286 K, logg 1.66), 21.9 d | 4355.0 +- 9.1 K | 4317.6 +- 7.9 K | -37 K |
| red supergiant (3500 K, logg -0.5), 7.9 yr | 3668.5 +- 12.2 K | 3708.8 +- 7.8 K | +40 K |

For the Sun the choice does not matter. For Arcturus spherical RT lowers Teff by about twice the static effect:
presumably because the changed upper-layer heating also feeds back on the convection (not checked). The supergiant goes the other way in the dynamic run,
although its static effect is -38 K. Its box is 42% of R1 wide, it is not checked that 7.9 yr is long enough for it to settle, and
its intensity is noisy, so treat that sign as unsettled; longer runs and more resolution are needed before the
supergiant numbers mean much. For any star with H_p/R1 above about 1e-3 (giants, supergiants), use
spherical radiative transfer (the automatic choice below log g = 4.0); it costs about 4 times as much RT time.

## Star in a box: global model for very extended stars (`model_type`)

A box at the surface only works while the pressure scale height H_p is small compared with the radius. For AGB
stars and red supergiants (H_p ~ 0.01-0.05 R) the box-in-a-star set-up has to be limited by the curvature (see
"Any star") and is then not reliable. `model_type` chooses:

* `"box-in-star"`: the local model described above;
* `"star-in-box"`: the whole star at the centre of a cubic box (global model, in the spirit of CO5BOLD star-in-a-box
  models, Freytag et al. 2012; Freytag, Liljegren & Hoefner 2017);
* `"auto"` (default): star-in-box exactly when the box-in-star box would have been limited by the curvature
  (H_p > ~0.012 R), otherwise box-in-star. The Sun and all earlier test stars stay box-in-star (bit-identical).

Settings (`example_3d.py`): the grid is `nx`^3 (nx = ny = nz); `global_box_half_width` [R] (1.5: the box spans
-1.5 R ... +1.5 R); `core_radius` [R] (0.2); `luminosity_lsun` (None = 4 pi R^2 sigma Teff^4 of the 1D model);
`envelope_mass_fraction` (0.5); `global_self_gravity` (True); `global_n_rays` (26 or 14); `global_radial_damping` (1 t_dyn); `s_bottom`;
`n_frames`. Times are automatic in units of
the dynamical time t_dyn = sqrt(R^3 / G M) (40 t_dyn run, snapshots every 5 t_dyn).

**Gravity and core.** By default (`global_self_gravity`) the gas gravitates: the monopole of the mass below r,
g(r) = G (M_point + m_gas(<r)) r / (r^8 + r0^8)^(3/8) (r0 = core radius; G M(<r) / r^2 outside ~1.5 r0; a smoothed
core potential as in CO5BOLD star-in-a-box models, Freytag et al. 2012, with a functional form of this code), with
m_gas(<r) from the gas in the box (shells of dx/4, updated every step) and the point mass M_point = M - (gas mass of
the starting model) for the unresolved core. In the hydrostatic region the well-balanced gravity (below) gets only
the change of the gas's gravity since the start, so the starting star still stays exactly at rest (tested: same
1e-16 c_s as with a point mass). Gas that leaves the box no longer pulls. `global_self_gravity = False` = a point mass
M (the gas does not gravitate). The real stellar core is not modelled. Inside r0 (weight (1 - (r/r0)^2)^2) the gas
relaxes to the core adiabat on 2 r0 / c_s, like the closed bottom of the box model (cooled downflows are re-heated;
no wind-up at the start, when nothing yet carries heat away). By default (`s_bottom` None) a slow integral
controller (8 t_dyn, switched on after 3 t_dyn) then shifts that adiabat until the star radiates L - the core can
also absorb the envelope's excess heat, which shortens the thermal relaxation. With `s_bottom` the core entropy stays
fixed and L is a result. A weak drag (20 r0 / c_s) damps slow drifts of the core, and the shell-averaged radial
velocity is damped on `global_radial_damping` = 1 t_dyn (coherent expansion and radial pulsation; convection is
not affected; 0 = off, e.g. to study Mira pulsation). (`hydro_global` also has a fixed-luminosity heating core,
`L_heat`, tested and not used by default: see below.)

**Starting model** (`initial_global.py`): the 1D SPHERA atmosphere's T(r) with the gas pressure re-integrated in
hydrostatic equilibrium; below it, a mixing-length envelope (Boehm-Vitense 1958, in SPHERA's formulation of
Henyey, Vardya & Bodenheimer 1965; Rosseland opacity rebuilt exactly from the bins) carrying L down to the core, with an adiabatic core. In such tenuous envelopes the convection just
below the photosphere is inefficient and the entropy rises steeply inwards (+60% for the AGB test star), and the
envelope mass depends steeply on the mixing length (1 Msun AGB star, self-gravitating: 0.07 Msun of gas for
alpha = 1.5, 0.47 Msun for alpha = 2.5, 0.86 Msun for alpha = 3). The mixing length is therefore chosen so that the
gas in the box has `envelope_mass_fraction` of the stellar mass (default 0.5, about an AGB star's envelope; the
starting model is integrated with the same self-gravity, g = G (M - m_above(r)) r / (r^8 + r0^8)^(3/8), so it is
self-consistent for any mass). A heavier envelope is less superadiabatic: for the AGB test star the entropy rises
by +42% from the photosphere inwards for 0.5 Msun (alpha 2.55), +60% for 0.2 Msun (alpha 1.96). Simply continuing the 1D model's bottom adiabat inwards would put ~70 Msun of gas into a 1 Msun star; an
entropy step at the bottom of the 1D model instead releases far too much flux. Outside the 1D model the gas is
isothermal down to a density floor (1e-3 of the 1D model's lowest density). Cells get volume averages of rho and
rho e (27 sub-samples), and initial velocities have the MLT convective speed at each radius.

**Hydrodynamics** (`hydro_global.py`): as in the box model (MUSCL-Hancock, HLLC, tabulated EOS), on a uniform cube.
Well-balanced gravity (again in the spirit of Kaeppeli & Mishra 2014): where the starting state is hydrostatic, the face pressure is the background P0(face) times
the limited ratio P / P0(cell), and the gravity of a cell along each axis is (P0(face+) - P0(face-)) / (dx rho_0),
so the starting star stays exactly at rest (tested: velocities ~1e-15 c_s, growing only by the physical convective
instability). Open faces (no inflow), density and temperature floors with their mass/energy counted. Total energy
(internal + kinetic + gravitational) is conserved to 0.03% of the gravitational energy while convection develops.

**Radiative transfer** (`rt_global.py`): long characteristics along the 26 lattice directions (axes, face and space
diagonals; or 14) through the cell centres - every cell lies on exactly one ray per direction, no interpolation.
Weights 1/21, 4/105, 9/280 (derived for this code from the moment conditions: exact up to 4th moments). Opacity exponential in space between cell centres and S
linear in optical depth: the photosphere spans about one cell, and this is exact for its exponential stratification
(alternatives made the star 24% too faint, or heated the upper atmosphere into a runaway). Heating is conservative:
per ray, the flux divergence of a cell is the difference of I+ - I- between its two faces, so the gas loses
exactly the luminosity leaving the box (tested to 1e-16) - a centred difference would skip hot one-cell plumes at
the surface. The temperature update is implicit in each cell's own temperature with the full Planck functions
(safeguarded Newton on a bracket, as `rtsafe` in Press et al. 2007; heat capacity at the current temperature - a frozen one overshoots across the
hydrogen ionisation): gas whose radiative time is below the time step (hot plumes at the surface, tenuous gas)
reaches radiative equilibrium within the step. Its coupling coefficient is the part of a cell's own emission that
leaves the cell, 4 pi chi x escape probability (diffusion to the neighbours for cells deep inside opaque gas, but
never more: a cell that is thin by itself loses its emission even below opaque gas). Energy conservation: the
per-cell update holds the radiation from elsewhere fixed, so gas that cools within the step would still irradiate
its surroundings with its start-of-step emission; near and outside the surface (optical depth to the box boundary
< 3) the absorbers' heating is therefore scaled by the fraction of the ray-traced emission the emitters actually
lose. Then the gas can never gain energy from radiation (-sum Q >= 0). Without these three fixes, tenuous gas around an
inflated star heated itself in a runaway (radiated luminosity negative after 2 t_dyn in a +-2.5 R1 box).
The luminosity reported is the energy the gas radiates per time;
L = 4 pi x the direction average of flux x distance^2, exact for a sphere independently of the quadrature (tested:
an opaque sphere gives L to 0.2% at 48^3). Cost at 128^3 x 4 bins: 0.21 s (26 directions), 0.11 s (14).

**Results reported**: L (radiated), R* = the radius where the shell-averaged temperature equals
(L / 4 pi sigma r^2)^(1/4) (Freytag et al. 2012) with Teff = (L / 4 pi sigma R*^2)^(1/4), and the continuum
photosphere R_c = the radius where the shell average of log tau (deepest-forming bin, smallest optical depth to the
box boundary) crosses 0, with Teff_c = (L / 4 pi sigma R_c^2)^(1/4); the core luminosity, mass and energy budgets. Frames show the star seen along z (emergent intensity), T and velocities in the central slice, the
radial velocity, Teff(t), L/L_1D and R*/R1.

**Test: the AGB star of `example_3d.py`** (Teff 3000 K, log g -0.5, 1 Msun, solar; R1 = 294.5 Rsun, H_p = 0.035 R1,
L_1D = 6328 Lsun, t_dyn = 93 d; auto -> star-in-box; means over the second half of each run):

| run (64^3 unless noted, box +-1.5 R1, envelope 0.2 Msun) | L / L_1D | R_c / R1 | Teff_c | mass left the box |
|---|---|---|---|---|
| fixed-luminosity core, energy-neutral start, 10 t_dyn | 1.000 | 1.44 | 2497 +- 29 K | 36% |
| same, envelope 0.5 Msun | 0.85 | - | - | 12% |
| same, box +-2.5 R1 | 0.86 | - | - | 17% |
| same, 128^3, 6 t_dyn | 1.56 (settling) | - | - | 33% |
| controlled core (default), no radial damping, 20 t_dyn | 0.87 (oscillating 0.4-2.4) | 1.32 | 2482 +- 111 K | 66% |
| controlled core + radial damping, 20 t_dyn | 0.79 (converging) | 1.40 | 2384 +- 22 K | 44% |
| **+ self-gravity, envelope 0.5 Msun (default), 20 t_dyn** | 1.11 | 1.66 | 2382 +- 30 K | 31% (0.16 Msun) |
| same, 96^3, box +-2.5 R1, 20 t_dyn, before the radiation fixes | negative (energy leak) | ~4.2 | - | 36% |
| radiation fixes, 64^3, box +-1.5 R1, 4 t_dyn (short test) | 0.80 at the end, rising | 1.32 | - | 0% |
| radiation fixes, 64^3, box +-2.5 R1, 4 t_dyn (short test) | 0.56 at the end, rising | 1.26 | - | 0% |
| **radiation fixes, 64^3, box +-1.5 R1 (current default), 20 t_dyn** | 1.09 | 1.61 | 2411 +- 24 K | 26% |

(Rows before the self-gravity row: point-mass gravity, envelope 0.2 Msun unless noted. "-": run made before the R_c
diagnostic existed. R* from the shell temperature runs to the box corners in all runs
and is not used: tenuous warm gas beyond the star is hotter than (L / 4 pi sigma r^2)^(1/4).)

What works: the starting star is exactly in equilibrium; the radiation conserves energy to rounding; the hydro
conserves total energy to 0.03%; the radiated luminosity follows the core supply; no table edge is reached.

**What is not right: the star inflates** - the continuum photosphere moves out to 1.3-1.5 R1 (Teff_c ~2400-2500 K
instead of ~3000 K) and gas keeps leaving the box. Diagnosis (shell profiles of the inflated state):
* the gas beyond the star is net radiatively *cooling*: it is not heated by the opacity bins, but carried out
  from below (v_r = 3-8 km/s outwards);
* the whole outer envelope (0.9-1.35 R1) sits at 9000-12000 K, where the starting model had its 3500-7000 K
  superadiabatic layer: the 3D convection mixes the high entropy of the deep envelope up to the surface. The MLT
  starting envelope (+60% entropy from the photosphere inwards) is much less efficient than the 3D convection at
  0.75-1.5 cells per H_p (real eddies in the superadiabatic layer are ~H_p; the grid's smallest eddies are a few
  cells, more optically thick, and lose less heat by radiation), so its stored superadiabatic energy is released
  at the onset of convection (2-3 t_dyn), when even a fixed-entropy core briefly supplies ~4 L;
* the envelope is only loosely bound (total energy ~3% of its gravitational energy) and hydrogen recombination in
  the expanding gas releases more energy per gram than its binding energy, so a lifted envelope keeps flowing out.
Fixes tried, each removing one mechanism: an energy-consistent RT (conservative heating, non-linear implicit
update), an envelope mass constraint, a start-up without wind-up, MLT velocities from the start, a luminosity
controller on the core adiabat, radial damping, and the envelope's self-gravity with a heavier, less superadiabatic
start (0.5 Msun, +42% instead of +60% entropy jump). Self-gravity made the onset calmer (v_rms ~9 instead of
~15 km/s, mass loss starts later) but not the end state: after 20 t_dyn the layer 0.87-1.34 R1 is nearly
isothermal at 10000-11000 K (hydrogen ionisation, very opaque) with almost constant density - not supported by the
gas pressure (rho g dr over the layer exceeds P) but by the turbulent pressure of convection near the sound speed
(rho v^2 ~ P) - and it drifts outwards at 1-2 km/s, so the photosphere (R_c ~1.7 R1) reaches the box faces and
gas leaves the box. In a +-2.5 R1 box the envelope filled the box and the radiated luminosity turned negative:
an energy leak in the implicit radiative update (not the temperature floor, as first suspected): tenuous gas was
heated from ~7000 to ~27000 K in one step by a frozen heat capacity, thin cells below opaque gas could not cool,
and the light of gas cooling within a step still heated its surroundings. All three are fixed (see "Radiative
transfer" above); in short 4 t_dyn tests the luminosity stays positive in both boxes and no mass leaves. The
default model rerun for 20 t_dyn with the fixes ends almost where it did before (R_c 1.61 R1, Teff_c 2411 K, 26%
of the gas lost instead of 31%): the leak was not the cause of the inflation. In that run the ray-traced
luminosity leaving the box (from the start-of-step temperatures) is ~5x the energy the gas radiates: the
photospheric cells cool far within one hydro step, so the radiation is strongly stiff at this resolution.
Remaining options for the inflation: much higher resolution (~3-4 cells per H_p, i.e. ~256^3 for this star, as in CO5BOLD AGB models) and a
starting envelope taken from a relaxed 3D model.
**The global Teff values are therefore not reliable yet.**

## 1D model atmosphere files of the 3D model (MARCS and ATLAS9)

At the end of every run the 3D model is averaged into a 1D model atmosphere, written next to the video as
`<run_name>_3d_average.mod` (MARCS format) and `<run_name>_3d_average.atm` (ATLAS9 format) by the 1D code's own
writers (`sphera.marcs_io`, `sphera.atlas9_io`; MARCS format of Gustafsson et al. 2008, ATLAS9 format of Kurucz
1970, 1993 and Castelli & Kurucz 2003), so the files have exactly the layout of the 1D SPHERA models and
pass their validators. The paths are printed at the end of the run and stored in `summary.json`
(`model_1d_average`); if the export fails, the run itself is kept and the reason is printed.

* **Box in a star:** the <3D>_tau average (as for the Stagger and CO5BOLD grids; Magic et al. 2013b). The Rosseland
  optical depth is integrated down every column; T, P_gas, rho, kappa_Ross, height, v_z^2 and the turbulent
  pressure rho v_z^2 are averaged over surfaces of constant tau_Ross, then over the snapshots of the Teff averaging
  window (second half of the run). Teff is the 3D Teff, log g and the radius those of the run.
* **Star in a box:** averages over spherical shells, with tau_Ross integrated radially inwards from the edge of the
  box. R = radius of <tau_Ross> = 1, Teff = (L / 4 pi sigma R^2)^(1/4), log g = log(G M / R^2).
* Rosseland opacities from the opacity bins, calibrated against the 1D reference model's Rosseland opacity (as a
  function of the gas pressure). The files' depth grid is that of the 1D reference model between log tau_Ross
  -6 and +2.5, refined to steps of 0.25 between -5 and +2. Depth points that the 3D model does not cover come from
  the 1D reference model, joined to the 3D average at the edge (the covered range is given in the header); for the
  Sun the 3D model covers log tau_Ross ~ -7.5 to +7.4, i.e. the whole file. The 3D code
  has no radiation pressure: P_rad and g_rad are grey Eddington values, P_rad = (F/c)(tau + 2/3) (Mihalas 1978). The MARCS Pturb column holds <rho v_z^2>; Vconv and Fconv/F are the rms vertical (radial)
  velocity and the convective (enthalpy + kinetic) flux of the 3D model.
* The second header line (MARCS) and the TITLE line (ATLAS9) say that the file is a 3D average, with the number of
  snapshots, their times and the log tau_Ross range covered by the 3D model.

## Background

Bergemann & Hoppe (arXiv:2511.04254; the PDF is in the repository's top folder) review 3D (non-LTE) radiative
transfer and its applications to stars, exoplanets and kilonovae, including the 3D radiation-hydrodynamics model
atmospheres it builds on. This code follows the general recipe of such models (compressible RHD + LTE RT with
opacity binning; box in a star, or star in a box) with a standard, compact choice of methods; it is not a
re-implementation of any particular production code (Stagger: Nordlund 1982, Stein & Nordlund 1998, Magic et al.
2013a; CO5BOLD: Freytag et al. 2012; MURaM: Voegler et al. 2005).

## Limitations of this prototype

* Default 64^3 cells with dx = 94 km horizontally (the Sun): granulation is resolved by ~10-15 cells; the
  intensity contrast and velocities are lower than in 240^3+ simulations (numerical diffusion). 128^3 halves the
  cell size at ~16x the cost per stellar time (8x the cells, half the time step).
* Default 4 opacity bins and 2 x 4 directions per hemisphere (`n_opacity_bins`, `n_mu`, `n_phi`); scattering as
  absorption.
* Spherical radiative transfer is used only below log g = 4.0 (`rt_geometry = "auto"`) or when forced; the
  hydrodynamics is always Cartesian
  (cell volumes do not grow with r). No magnetic fields, LTE only.
* Star in a box: see the results above - at 64^3 the AGB test star's envelope inflates beyond the box and the Teff
  depends on the box size, so global results are not yet reliable.
* The starting model is the 1D model with no convective flux; Teff first drops for ~5 min (to ~5200 K for the
  Sun) until convection is established, so the run should be long enough (default 60 min, Teff averaged over the
  last 30 min).
* Teff is not converged with resolution. With the bottom fed from the 1D model's adiabat the Sun gives 5779-5789 K
  at 64^3 (MUSCL or WENO5, 4 or 8 bins, 60 or 120 min) but 5738 +- 16 K at 128^3 (MUSCL, 25-50 min; WENO5
  5710-5735 K), and the lowered top at 32^3 gives 5703-5719 K. The 1% spread is the 3D model's own uncertainty
  for a given bottom entropy; `s_bottom` shifts it (about +6 K per +1e6 erg/g/K for the Sun, 64^3).
* Closed bottom with a heating layer instead of an open, inflow/outflow boundary (see above): the lowest ~0.4 Mm
  are not realistic convection, and the deep part of the box should be taken as a buffer.
* The top is closed for inflows: downflows at the top expand and cool, so the topmost layers (log tau_Ross below
  about -7) are cooler than with a fully open top and partly held by the temperature floor; at 128^3 a few cells
  of the top layers are held by the density floor (1% of the layer mean).
* The binned upper atmosphere is not exactly in radiative equilibrium at the 1D structure (about 4% of the flux
  is lost above z = 0 at t = 0), a known limitation of 4-bin schemes.

## Physical data

The 3D code takes all its microphysics from the 1D SPHERA code, unchanged:

* **Abundances:** a solar reference table chosen with `solar_abundances` (as in the 1D code's `example.py`;
  default `"gas07"`, Grevesse, Asplund & Sauval 2007, the MARCS 2008 composition; also `"ag89"` Anders & Grevesse
  1989, `"gs98"` Grevesse & Sauval 1998, `"l03"` Lodders 2003, `"ags05"` Asplund, Grevesse & Sauval 2005,
  `"agss09"` Asplund et al. 2009, `"l09"` Lodders, Palme & Gail 2009, `"aag21"` Asplund, Amarsi & Grevesse 2021,
  `"mb22"` Magg et al. 2022, `"blp25"` Bergemann, Lodders & Palme 2025; full references in the root `README.md`
  and `sphera.solar_abundances`), scaled by [M/H], [alpha/M], [C/M], [O/M] and the isotopic ratios
  (`sphera.abundances`). The table is used everywhere: the 1D reference model, the EOS table, the binned
  opacities and the MARCS/ATLAS9 files of the average (which name a non-default table in their headers, as the
  1D files do). Each table gets its own cached reference model and opacity table (built once, ~5 min).
* **Equation of state** (the (rho, e) table of `eos_table.py`): SPHERA's Saha ionisation and molecular equilibrium
  (`sphera.eos_chemistry`) with NIST atomic partition functions (Kramida et al. 2023), ionisation energies and
  diatomic equilibrium constants of Barklem & Collet (2016), the C2 dissociation energy of Visser et al. (2019) /
  Aquilina et al. (2024), ExoMol polyatomic partition functions with ATcT / NIST CCCBDB atomisation energies
  (Ruscic et al.), and Huber & Herzberg (1979) constants for minor species.
* **Opacities** (the binned tables of `opacity_bins.py`): SPHERA's continuum, scattering and collision-induced
  absorption, Kurucz atomic lines with their broadening, hydrogen and alkali line profiles, and ExoMol molecular
  lines, on SPHERA's opacity-sampling wavelength grid (126 000 points at R = 20 000). The sources are listed in the
  root `README.md` and below.
* **1D reference model:** a SPHERA 1D model atmosphere (MARCS-like; Gustafsson et al. 2008) for the same Teff,
  log g and composition, with Henyey, Vardya & Bodenheimer (1965) mixing-length convection.
* **Constants:** CODATA 2018 (Tiesinga et al. 2021) for G, sigma, c, h; the nominal solar mass of IAU 2015
  Resolution B3 (Prsa et al. 2016), as defined in `sphera.constants`.

## References

### Methods of the 3D code

- **Abramowitz, M., & Stegun, I. A.** (1964), *Handbook of Mathematical Functions*, NBS AMS 55 — Gauss-Legendre quadrature (ray inclinations).
- **Bergemann, M., & Hoppe, R.** (2025), arXiv:2511.04254 — *3D Non-LTE radiation transfer: theory and applications to stars, exoplanets, and kilonovae* (review; background).
- **Boehm-Vitense, E.** (1958), *Z. Astrophys.*, 46, 108 — Mixing-length theory (envelope of the star-in-a-box starting model).
- **Borges, R., Carmona, M., Costa, B., & Don, W. S.** (2008), *J. Comput. Phys.*, 227, 3191 — WENO-Z weights (`hydro_scheme = "weno5"`).
- **Castelli, F., & Kurucz, R. L.** (2003), *IAU Symp.* 210, A20 — ATLAS9 models and file format (1D export).
- **Castro, M., Costa, B., & Don, W. S.** (2011), *J. Comput. Phys.*, 230, 1766 — WENO-Z with exponent-2 weights.
- **Chen, F., Cheung, M. C. M., Rempel, M., & Chintzoglou, G.** (2023), *ApJ* (arXiv:2301.07621) — Data-driven MURaM simulations; top boundary open for outflows and closed for inflows.
- **Collet, R., Hayek, W., Asplund, M., Nordlund, Å., Trampedach, R., & Gudiksen, B.** (2011), *A&A*, 528, A32 — Scattering in opacity binning (scattering excluded from the optically thin part).
- **Courant, R., Friedrichs, K., & Lewy, H.** (1928), *Math. Ann.*, 100, 32 — Courant (CFL) time-step condition.
- **Fleischmann, N., Adami, S., & Adams, N. A.** (2020), *J. Comput. Phys.*, 423, 109762 — HLLC-LM: shock-stable HLLC with reduced low-Mach dissipation.
- **Freytag, B., Steffen, M., Ludwig, H.-G., Wedemeyer-Böhm, S., Schaffenberger, W., & Steiner, O.** (2012), *J. Comput. Phys.*, 231, 919 — CO5BOLD: box-in-a-star and star-in-a-box models, smoothed core gravity, R* definition.
- **Freytag, B., Liljegren, S., & Höfner, S.** (2017), *A&A*, 600, A137 — Global 3D RHD models of AGB stars (star in a box).
- **Gottlieb, S., & Shu, C.-W.** (1998), *Math. Comput.*, 67, 73 — Strong-stability-preserving Runge-Kutta schemes.
- **Gustafsson, B., Edvardsson, B., Eriksson, K., Jørgensen, U. G., Nordlund, Å., & Plez, B.** (2008), *A&A*, 486, 951 — MARCS models: R1 = r(tau_Ross = 1) convention, spherical rays, `.mod` format (1D export).
- **Henyey, L., Vardya, M. S., & Bodenheimer, P.** (1965), *ApJ*, 142, 841 — Mixing-length convection with radiative losses (1D reference model, global starting envelope).
- **Hummer, D. G., & Rybicki, G. B.** (1971), *MNRAS*, 152, 1 — Radiative transfer in spherical geometry with impact-parameter (core and tangent) rays.
- **Jiang, G.-S., & Shu, C.-W.** (1996), *J. Comput. Phys.*, 126, 202 — Fifth-order WENO reconstruction.
- **Käppeli, R., & Mishra, S.** (2014), *J. Comput. Phys.*, 259, 199 — Well-balanced schemes for the Euler equations with gravitation.
- **Kurucz, R. L.** (1970), *SAO Spec. Rep.*, 309; (1993), *ATLAS9 Stellar Atmosphere Programs and 2 km/s Grid*, CD-ROM No. 13 — ATLAS model atmospheres and file format (1D export).
- **Ludwig, H.-G.** (1992), PhD thesis, Univ. Kiel — Opacity binning; Planck/Rosseland bridging of the bin opacities.
- **Magic, Z., Collet, R., Asplund, M., Trampedach, R., Hayek, W., Chiavassa, A., Stein, R. F., & Nordlund, Å.** (2013a), *A&A*, 557, A26 — The Stagger grid of 3D stellar atmospheres.
- **Magic, Z., Collet, R., Hayek, W., & Asplund, M.** (2013b), *A&A*, 560, A8 — Horizontal and temporal averages of 3D models (<3D>_tau; 1D export).
- **Mihalas, D.** (1978), *Stellar Atmospheres*, 2nd ed., Freeman — Transfer equation, diffusion approximation, Eddington-Barbier relation, geometric dilution, grey Eddington radiation pressure.
- **Nordlund, Å.** (1982), *A&A*, 107, 1 — Solar granulation simulations: opacity binning, long characteristics on a tilted grid.
- **Olson, G. L., & Kunasz, P. B.** (1987), *JQSRT*, 38, 325 — Integration of the formal solution with a linear source function.
- **Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P.** (2007), *Numerical Recipes*, 3rd ed., CUP — Safeguarded Newton-Raphson (`rtsafe`) of the implicit radiative update; bisection.
- **Prša, A., et al.** (2016), *AJ*, 152, 41 — IAU 2015 Resolution B3 nominal solar values.
- **Sackur, O.** (1911), *Ann. Phys.*, 36, 958; **Tetrode, H.** (1912), *Ann. Phys.*, 38, 434 — Entropy of an ideal monatomic gas (zero point of the entropy scale).
- **Shu, C.-W., & Osher, S.** (1988), *J. Comput. Phys.*, 77, 439 — Third-order TVD (SSP) Runge-Kutta time integration.
- **Stein, R. F., & Nordlund, Å.** (1998), *ApJ*, 499, 914 — Simulations of solar granulation (Stagger code methods).
- **Tiesinga, E., Mohr, P. J., Newell, D. B., & Taylor, B. N.** (2021), *Rev. Mod. Phys.*, 93, 025010 — CODATA 2018 constants.
- **Toro, E. F.** (2009), *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed., Springer — MUSCL-Hancock and HLLC schemes.
- **Toro, E. F., Spruce, M., & Speares, W.** (1994), *Shock Waves*, 4, 25 — The HLLC Riemann solver.
- **van Leer, B.** (1974), *J. Comput. Phys.*, 14, 361 — The van Leer slope limiter.
- **van Leer, B.** (1979), *J. Comput. Phys.*, 32, 101 — MUSCL.
- **van Leer, B.** (1984), *SIAM J. Sci. Stat. Comput.*, 5, 1 — The Hancock predictor step (MUSCL-Hancock).
- **Vögler, A., Bruls, J. H. M. J., & Schüssler, M.** (2004), *A&A*, 421, 741 — Approximations for non-grey radiative transfer (opacity binning, bin opacity averages, heating rate).
- **Vögler, A., Shelyag, S., Schüssler, M., Cattaneo, F., Emonet, T., & Linde, T.** (2005), *A&A*, 429, 335 — The MURaM code (radiative heating rate, boundaries).

### Data and physics of the 1D SPHERA code (EOS, opacities, reference model)

The same list as in the root `README.md`:

#### Model Atmosphere Architecture, Convection & Radiative Transfer
- **Gustafsson, B., Edvardsson, B., Eriksson, K., Jørgensen, U. G., Nordlund, Å., & Plez, B.** (2008), *A&A*, 486, 951 — MARCS grid of model atmospheres (spherical geometry, MLT parameters, $\alpha$-element set, MARCS `.mod` format).
- **Kurucz, R. L.** (1970, 1993, 2017) — ATLAS9 model atmosphere format and `gfall08oct17.dat` atomic line list.
- **Henyey, L., Vardya, M. S., & Bodenheimer, P.** (1965), *ApJ*, 142, 841 — Local mixing-length theory of convection with radiative losses.
- **Magic, Z., Weiss, A., & Asplund, M.** (2015), *A&A*, 573, A89 (arXiv:1403.1062) — 3D RHD Stagger-grid mixing-length parameter ($\alpha_{\mathrm{MLT}}$) calibration for Henyey MLT across $T_{\mathrm{eff}}, \log g, [\mathrm{Fe/H}]$.
- **Olson, G. L., Auer, L. H., & Buchler, J. R.** (1986), *JQSRT*, 35, 431 — Accelerated Lambda Iteration (ALI) diagonal operator for scattering radiative transfer.
- **Meurant, G.** (1992), *SIAM J. Matrix Anal. Appl.*, 13, 707; **Usmani, R. A.** (1994), *Linear Algebra Appl.*, 212–213, 413 — Exact $\mathcal{O}(N_d)$ tridiagonal Green's function inversion for the VEF linearization operator.

#### Abundances, Partition Functions & Molecular Chemical Equilibrium
- **Grevesse, N., Asplund, M., & Sauval, A. J.** (2007), *Space Sci. Rev.*, 130, 105 — Solar chemical composition (GAS07; default).
- **Anders, E., & Grevesse, N.** (1989), *Geochim. Cosmochim. Acta*, 53, 197 — Solar abundances (AG89).
- **Grevesse, N., & Sauval, A. J.** (1998), *Space Sci. Rev.*, 85, 161 — Standard solar composition (GS98).
- **Lodders, K.** (2003), *ApJ*, 591, 1220 — Solar system abundances (L03).
- **Asplund, M., Grevesse, N., & Sauval, A. J.** (2005), *ASP Conf. Ser.*, 336, 25 — Solar chemical composition (AGS05).
- **Asplund, M., Grevesse, N., Sauval, A. J., & Scott, P.** (2009), *ARA&A*, 47, 481 — Chemical composition of the Sun (AGSS09).
- **Lodders, K., Palme, H., & Gail, H.-P.** (2009), Landolt-Börnstein New Series VI/4B, Chap. 4.4 — Abundances of the elements in the solar system (L09).
- **Asplund, M., Amarsi, A. M., & Grevesse, N.** (2021), *A&A*, 653, A141 — Chemical make-up of the Sun: a 2020 vision (AAG21).
- **Magg, E., Bergemann, M., Serenelli, A., et al.** (2022), *A&A*, 661, A140 — Standard composition of the Sun (MB22).
- **Bergemann, M., Lodders, K., & Palme, H.** (2025), *The Chemical Composition of the Sun*, Encyclopedia of Astrophysics (Elsevier); tables: Zenodo, doi:10.5281/zenodo.14988840 (BLP25).
- **Barklem, P. S., & Collet, R.** (2016), *A&A*, 588, A96 — Diatomic equilibrium constants $K_p(T)$, molecular partition functions, and atomic ionization energies.
- **Kramida, A., Ralchenko, Yu., Reader, J., & NIST ASD Team** (2023) — NIST Atomic Spectra Database (atomic partition functions & energy levels, as packaged in Korg.jl).
- **Visser, B., Beck, M., Bornhauser, P., Knopp, G., Gerber, T., Abela, R., Gourlaouen, C., & Radi, P. P.** (2019), *J. Chem. Phys.*, 150, 084304; **Aquilina, N. J., et al.** (2024) — Revised $\text{C}_2$ dissociation energy ($D_0 = 6.240\text{ eV}$).
- **Ruscic, B., et al.** — Active Thermochemical Tables (ATcT v1.228) & NIST CCCBDB 0 K polyatomic atomization energies (including $D_0(\text{C}_3) = 13.678\text{ eV}$).
- **Huber, K. P., & Herzberg, G.** (1979), *Molecular Spectra and Molecular Structure IV: Constants of Diatomic Molecules* — Fallback spectroscopic constants for minor species.

#### Hydrogen, Alkali & Atomic Line Broadening
- **Allard, N. F., Spiegelman, F., & Kielkopf, J. F.** (2016), *A&A*, 589, A21; **Allard, N. F., Spiegelman, F., Leininger, T., & Mollière, P.** (2019), *A&A*, 628, A120 — Unified $\text{K--H}_2/\text{He}$ and $\text{Na--H}_2/\text{He}$ resonance line wings and satellite profiles (as packaged in ExoMolOP; Chubb et al. 2021).
- **Barklem, P. S., Anstee, S. D., & O'Mara, B. J.** (1998), *PASA*, 15, 336 — Collisional broadening of metal lines (including $\text{Na I D}$ and $\text{K I}$) by neutral atomic hydrogen (ABO theory).
- **Stehlé, C., & Hutcheon, R.** (1999), *A&AS*, 140, 93 — Model Microfield Method (MMM) Stark-broadened Lyman, Balmer, and Paschen line profiles.
- **Tremblay, P.-E., & Bergeron, P.** (2009), *ApJ*, 696, 1755 — Unified VCS + Hummer–Mihalas Stark-broadened hydrogen line profiles (Brackett series $n = 4 \to 5\text{..}14$, via SYNSPEC 54 `tremblay.dat`).
- **Barklem, P. S., Piskunov, N., & O'Mara, B. J.** (2000a), *A&AS*, 142, 467; **Barklem, P. S., & Aspelund-Johansson, J.** (2005), *A&A*, 435, 373 — ABO collisional broadening tables for neutral metals ($\text{Li–Ni}$) and $\text{Fe II}$ / $\text{Cr II}$ by neutral hydrogen (`barklem/public-data`).
- **Barklem, P. S., Piskunov, N., & O'Mara, B. J.** (2000b), *A&A*, 363, 1091 — Self-broadening of Balmer lines ($\text{H}\alpha, \text{H}\beta, \text{H}\gamma$) via ABO theory.
- **Ali, A. W., & Griem, H. R.** (1966), *Phys. Rev.*, 144, 366 — Resonance broadening of hydrogen lines.
- **Hooper, C. F., Jr.** (1968), *Phys. Rev.*, 165, 215 — Low-frequency plasma electric microfield distributions (Debye screening contraction scaling).
- **Griem, H. R.** (1960), *ApJ*, 132, 883; **Griem, H. R.** (1967), *ApJ*, 147, 1092 — Debye-shielded Holtsmark quasistatic and electron-impact Stark broadening (high Brackett, Pfund, and Humphreys series).
- **Hummer, D. G., & Mihalas, D.** (1988), *ApJ*, 331, 794 — Occupation probability formalism for level dissolution and bound–free continuum merging.
- **Humlíček, J.** (1982), *JQSRT*, 27, 437 — Fast rational $w_4$ approximation for the Voigt function.
- **Birch, K. P., & Downs, M. J.** (1994), *Metrologia*, 31, 315 — Refractive index of standard air (air-to-vacuum wavelength conversion).
- **Unsöld, A.** (1955), *Physik der Sternatmosphären* — Classical van der Waals broadening fallback.

#### Continuous Absorption, CIA & Scattering
- **McLaughlin, B. M., Stancil, P. C., Sadeghpour, H. R., & Forrey, R. C.** (2017), *J. Phys. B*, 50, 114001 — R-matrix $\text{H}^-$ bound–free photodetachment cross-sections.
- **John, T. L.** (1988), *A&A*, 193, 189 — $\text{H}^-$ free–free absorption coefficients.
- **John, T. L.** (1975), *MNRAS*, 172, 305 — $\text{H}_2^-$ free–free absorption (as tabulated in MARCS / Turbospectrum `jonabs`).
- **John, T. L.** (1994), *MNRAS*, 269, 871 — $\text{He}^-$ free–free absorption.
- **Nahar, S. N.** (2021), *Atoms*, 9, 73 — Hydrogen bound–free photoionization cross-sections (tabulated $n = 1\text{..}6$).
- **Seaton, M. J.** (1959), *MNRAS*, 119, 81 — Hydrogenic bound–free Gaunt factors (used for $\text{H I}$ $n = 7\text{..}40$).
- **Cunto, W., Mendoza, C., Ochsenbein, F., & Zeippen, C. J.** (1993), *A&A*, 275, L5 — The Opacity Project database (TOPbase) photoionization cross-sections (NIST-threshold-shifted via Korg.jl; Wheeler et al. 2023, 2024).
- **Nahar, S. N.** — NORAD-Atomic-Data R-matrix photoionization cross-sections (`Fe I`, `C I`, `Si I`).
- **Verner, D. A., Ferland, G. J., Korista, K. T., & Yakovlev, D. G.** (1996), *ApJ*, 465, 487 — Analytic ground-state photoionization fits (`phfit2.f`).
- **van Hoof, P. A. M., Williams, R. J. R., Volk, K., Chatzikos, M., Ferland, G. J., Lykins, M., Porter, R. L., & Wang, Y.** (2014), *MNRAS*, 444, 420 — Exact non-relativistic free–free Gaunt factors.
- **Stancil, P. C.** (1994), *ApJ*, 430, 360 — $\text{H}_2^+$ bound–free and free–free continuous absorption.
- **Abel, M., Frommhold, L., Li, X., & Hunt, K. L. C.** (2011), *J. Phys. Chem. A*, 115, 6805; **Abel, M., Frommhold, L., Li, X., & Hunt, K. L. C.** (2012), *J. Chem. Phys.*, 136, 044319 — HITRAN $\text{H}_2\text{--}\text{H}_2$ and $\text{H}_2\text{--He}$ CIA.
- **Gustafsson, M., & Frommhold, L.** (2011), *A&A*, 532, A88 — HITRAN $\text{H}_2\text{--}\text{H}$ and $\text{He--H}$ CIA.
- **Borysow, A.** (2002), *A&A*, 390, 779 — High-temperature $\text{H}_2\text{--}\text{H}_2$ CIA tables.
- **Colgan, J., Kilcrease, D. P., Magee, N. H., Sherrill, M. E., Abdallah, J., Hakel, P., Fontes, C. J., Guzik, J. A., & Mussack, K. A.** (2016), *ApJ*, 817, 116 — $\text{H I}$ and $\text{He I}$ Rayleigh scattering cross-sections.
- **Dalgarno, A., & Williams, D. A.** (1962), *ApJ*, 136, 690 — $\text{H}_2$ Rayleigh scattering.
- **Tennyson, J., et al.** (2023, 2024); **Mitev, G. B., et al.** (2025) — ExoPhoto LTE temperature-dependent UV photodissociation cross-sections (`photo-MYTHOS` $\text{OH}$, `photo-SBYT` $\text{CH}$, `photo-2kNigHt` $\text{NH}$).
- **Heays, A. N., Bosman, A. D., & van Dishoeck, E. F.** (2017), *A&A*, 602, A105; **Hródmarsson, H. R., & van Dishoeck, E. F.** (2023), *A&A*, 675, A25 — Leiden Database for Photodissociation and Photoionization ($\text{H}_2\text{O}$).
- **Wheeler, A. J., Abruzzo, M. W., Casey, A. R., & Ness, M. K.** (2023), *AJ*, 165, 68; **Wheeler, A. J., et al.** (2024), *AJ*, 167, 83 — Korg.jl curated public reference archives (MIT-licensed tables reused for partition functions, TOPbase/NORAD `bf`, SH99, McLaughlin $\text{H}^-$, Nahar $\text{H I}$, van Hoof, Stancil, and Borysow CIA).

#### ExoMol Molecular Opacities
- **Tennyson, J., Yurchenko, S. N., et al.** (2016, 2020, 2024), *J. Mol. Spectrosc.*, 327, 73; *JQSRT*, 255, 107228; *JQSRT*, 326, 109083 — ExoMol database and line lists (including `POKAZATEL` $\text{H}_2\text{O}$, `Toto` $\text{TiO}$, `HyVO` $\text{VO}$, `ZorrO` $\text{ZrO}$, `Li2015` $\text{CO}$, `MYTHOS` $\text{OH}$, `KTPSYT` $\text{CN}$, `MoLLIST` $\text{CH/FeH}$, `2kNigHt` $\text{NH}$, `SiOUVenIR` $\text{SiO}$, `SiGHTLY` $\text{SiH}$, `XAB` $\text{MgH/CaH}$, `8states` $\text{C}_2$, `AtLast` $\text{C}_3$, `Harris` $\text{HCN}$, `aCeTY` $\text{C}_2\text{H}_2$).
- **Chubb, K. L., Rocchetto, M., Yurchenko, S. N., Min, M., Waldmann, I., Barstow, J. K., Mollière, P., Al-Refaie, A. F., Phillips, M. W., & Tennyson, J.** (2021), *A&A*, 646, A21 — ExoMolOP opacity cross-section database (including default $\gamma_{\mathrm{ref}} = 0.07\text{ cm}^{-1}\,\text{bar}^{-1}$, $n = 0.5$ pressure broadening and $25\text{ cm}^{-1}$ wing cutoff).
- **Barton, E. J., Hill, C., Czurylo, M., Li, H.-Y., Hyslop, A., & Yurchenko, S. N.** (2017), *JQSRT*, 203, 490 — ExoMol `.broad` $\text{H}_2/\text{He}$ pressure-broadening diet format.
