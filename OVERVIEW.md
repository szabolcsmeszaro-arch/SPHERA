# SPHERA Overview: What the Program Does, Step by Step

## What SPHERA does

SPHERA builds a 1D spherical (or plane-parallel-limit) model of a star's outer atmosphere using opacity sampling in local thermodynamic equilibrium (LTE). Given `Teff`, `log g`, `[M/H]`, `[alpha/M]`, `[C/M]`, and optionally `[O/M]`, isotopic ratios (`C12_C13`, `O16_O18`, `ti_isotopes`), `alpha_mlt`, and `n_layers`, it solves for temperature, pressure, density, and radius across **72 or 144 depth points** (configurable `n_layers`, range `20–256`, spanning `log10(tau_Ross)` from `-6.875` to `+2.000`, with `tau_Ross = 1` at index `55` for 72 layers) and also exports a **56-depth MARCS** model (`log10(tau_Ross)` from `-5.0` to `+2.0`).

It iterates on the atmospheric structure until two conditions hold:

1. **Hydrostatic balance**: gas pressure (against gravity minus radiation pressure acceleration `g_rad`) supports the overlying layers across spherical shells `r(tau_Ross)`.
2. **Energy conservation**: radiative-convective heating/cooling balances in optically thin outer layers (`tau_Ross <= 0.025`), and total spherical luminosity `r^2 * (F_rad + F_conv)` matches `R1^2 * sigma_SB * Teff^4` in deeper layers (`tau_Ross > 0.025`).

## In order of execution

**1. Chemical composition (`sphera/abundances.py`)**
Starts from Grevesse, Asplund & Sauval (2007) solar abundances (`Z = 1..99`) and shifts metals (`Z >= 3`) by `[M/H]`. Alpha elements (`O, Ne, Mg, Si, S, Ar, Ca, Ti`) receive an extra `[alpha/M]`, carbon (`Z = 6`) receives `[C/M]`, and oxygen (`Z = 8`) either follows `[alpha/M]` (`O_M=None`) or uses `[M/H] + [O/M]` when `O_M` is provided (`[O/alpha] = [O/M] - [alpha/M]`). Also stores `12C/13C`, `16O/18O`, and Ti isotopic fractions (`46–50Ti`).

**2. Wavelength grid (`sphera/radiative_transfer.py`, `sphera/runner.py`, `batch_compare_models.py`)**
Builds a log-spaced wavelength grid from `91 nm` (`Teff > 3500 K`) or `130 nm` (`Teff <= 3500 K`) to `50,000 nm` at configurable resolving power (default `R = 20,000` across `calculate_model_atmosphere`, `example.py`, and `batch_compare_models.py`).

**3. Equation of state & thermodynamics (`sphera/eos_chemistry.py`, `sphera/modern_physics_data.py`)**
For a given temperature `T` and gas pressure `P_gas`, solves coupled Saha ionization (stages `I, II, III` across `Z = 1..92`), 6 negative ions (`H-, C-, O-, F-, S-, Cl-`), molecular equilibrium across **58 species** (using Barklem & Collet 2016 data with updated `C2` dissociation energy `6.240 eV`, ExoMol partition functions including `12C3__AtLast.pf` with ATcT v1.228 `D0(C3) = 13.678 eV`, and fallback spectroscopic constants), element conservation across **23 actively coupled elements**, charge neutrality, and ideal gas law via damped Newton–Raphson. Also computes `rho`, `P_e`, `P_nuc`, `mu`, specific internal energy `u`, specific enthalpy `h`, `c_p`, `Q`, `nabla_ad`, `Gamma_1`, and sound speed.

**4. Atomic, alkali & molecular line opacities (`sphera/atomic_opacity.py`, `sphera/exomol_opacity.py`)**
Precomputes opacity-sampling tables on a `(T, log10 P_gas, lambda)` grid:
- **Heavy-element lines (`Z = 2..92`)**: Kurucz `gfall08oct17.dat` with Humlíček `w4` Voigt profiles, overlaid with **Barklem, Piskunov & O'Mara (2000a)** (`Li–Ni` neutrals) and **Barklem & Aspelund-Johansson (2005, 2007)** (`Fe II`, `Cr II`) ABO neutral-H broadening cross-sections with exact `(T/10^4)^((1-alpha)/2)` scaling, Kurucz `gw`, and angular-converted ($C_6^\omega = 2\pi C_6^\nu$) Unsöld (1955) fallback (excluding `Na I D` `588–591 nm` and `K I` `765–772 nm` resonance doublets).
- **Unified alkali resonance wings (`Na I D` 589 nm, `K I` 766/770 nm)**: ExoMolOP (Chubb et al. 2021) Allard et al. (2016, 2019) `H2/He`-broadened far wings & blue satellites (`compiled_allard_alkali_v2.npz`, stripped of narrow excited Kurucz spikes outside the cores) smoothly blended with Barklem, Anstee & O'Mara (1998) ABO `H I` + $T^{1/6}$-scaled Stark + radiative + impact Voigt cores (retaining neutral `He I` vdW broadening when `H2` dissociates).
- **Hydrogen lines (`Z = 1`)**: Stehlé–Hutcheon (1999) Model Microfield Method Stark+Doppler tables (Lyman, Balmer, Paschen), Barklem–Piskunov–O'Mara (2000b) ABO self-broadening (`Halpha–Hgamma`), Ali–Griem (1966) resonance broadening (with exact $\sqrt{g_{1s}/g_{np}} = 1/\sqrt{3}$), area-conserving **Hooper (1968) / Griem (1960, 1967)** Brackett/Pfund/Humphreys profiles, and Hummer–Mihalas (1988) level dissolution.
- **Molecular lines**: ExoMolOP HDF5 cross-sections and/or pressure-broadened (`H2/He`, 8 pressure points `10^-6..10^2 bar`, with consistent half-integer $J$ `.broad`/`.states` indexing) direct line-list synthesis, with statistical isotopologue blending for `13C`, `18O`, and `46–50Ti` (`C12_C13`, `O16_O18`, `ti_isotopes`). The default 18-molecule set (`H2O, TiO, VO, ZrO, CO, OH, CN, CH, NH, SiO, SiH, MgH, CaH, FeH, C2, C3, HCN, C2H2`) is used in `runner.py`, `example.py`, and `batch_compare_models.py`, with 13 additional ExoMol species supported on demand (`CH4, NH3, CO2, H2S, AlO, CrH, TiH, NaH, SH, CS, HF, HCl, CaOH`).

**5. Continuum opacity & scattering (`sphera/continuum.py`, `sphera/modern_physics_data.py`, `sphera/cpu_kernels.py`, `sphera/gpu_kernels.py`)**
Combines **33 pre-tabulated continuum/CIA/photodissociation channels** (McLaughlin `H-` bf, Nahar `H I` `n=1..6` bf, NORAD/TOPbase/Verner metal bf, van Hoof free–free Gaunt factors, Stancil `H2+`, HITRAN + Borysow `H2-H2`, `H2-He`, `H2-H`, `He-H` CIA, and ExoPhoto/Leiden `OH, CH, NH, H2O` UV photodissociation continua, cached in `cont_grid_*.npz` and supporting `h5py`-free fallback evaluation) with analytical `H-`, `H2-`, and `He-` free–free absorption, per-level `H I` `n=7..40` bound–free and Hummer–Mihalas dissolved redward tails, and Rayleigh + Thomson scattering (`kappa_lambda` and `sigma_lambda`).

**6. Starting guess (`sphera/solver.py`)**
Initializes `T(tau)` from a spherical gray atmosphere using the Hopf function `q(tau) = 0.7104 - 0.1331 * exp(-3.4488 * tau)` and spherical dilution estimate, followed by two convective-adiabatic limiter passes.

**7. Spherical hydrostatic equilibrium (`sphera/convection_hse.py`, `sphera/solver.py`)**
Integrates coupled `dP_gas/d(tau_Ross) = (g(r) - g_rad) / chi_Ross` and `dr/d(tau_Ross) = -1 / (rho * chi_Ross)` with `g(r) = GM / r^2`, anchored at `r(tau_Ross = 1) = R1 = sqrt(GM / 10^logg)` (interpolated on `log10(tau_Ross)` for any `n_layers`), while tracking column mass `rhox` and `g_rad`.

**8. Convection (`sphera/convection_hse.py`, `sphera/solver.py`)**
Applies Henyey–Vardya–Bodenheimer (1965) mixing-length theory (`nu = 8.0`, `y = 0.076`) with `alpha_MLT = 1.5` (fixed) or optional 3D Stagger-grid calibrated `"magic2015"` / `"magic2015_ds"` (Magic et al. 2015, clamped orthogonally to the convex hull of `(Teff, logg)` and `[M/H] in [-3.0, +0.5]`), with eddy damping in optically thin layers (`tau_e < 0.05`) to compute `F_conv`, `v_conv`, and analytical `dF_conv / d(nabla_T)` for the temperature Jacobian.

**9. Spherical radiative transfer (`sphera/radiative_transfer.py`, `sphera/cpu_kernels.py`, `sphera/gpu_kernels.py`)**
Solves the Feautrier second-order transfer equation across core and shell-tangent rays with Accelerated Lambda Iteration (ALI) for coherent scattering (`Rayleigh + Thomson`), yielding `J_lambda`, `K_lambda`, `H_surf_lam`, `F_rad_mid`, `q_rad`, and `q_thermal`.

**10. Temperature correction (`sphera/solver.py`, `sphera/radiative_transfer.py`, `sphera/gpu_kernels.py`)**
Builds the `Nd x Nd` (default `72 x 72` or `144 x 144`) coupled radiative-convective Jacobian using Variable Eddington Factors and an `O(Nd)` tridiagonal Green's function linearizer, then solves for `delta_T` using adaptive Levenberg–Marquardt damping with step rejection, residual-spike backtracking, and convective overshoot limiting.

**11. Two-stage iteration (`sphera/solver.py`)**
Repeats HSE/EOS/Rosseland, opacity/RT/convection, residual evaluation, and Jacobian temperature updates in two stages:
- **Stage 1 (stride 4, up to 200 accepted iterations, `max_rel_step = 0.07`)**: Uses every 4th wavelength for fast global structure convergence.
- **Stage 2 (stride 1, up to 100 accepted iterations, `max_rel_step = 0.035`)**: Uses all wavelengths for final equilibrium (`tol_flux = 0.5%`, `tol_dT = 0.5 K`).

**12. Output & diagnostics (`sphera/atlas9_io.py`, `sphera/marcs_io.py`, `sphera_plots.py`, `batch_compare_models.py`)**
Writes and validates the 72- or 144-layer (`n_layers`) ATLAS9 `.atm` file and 56-layer MARCS `.mod` file (plus optional `.log` file) with convergence summary headers. `sphera_plots.py` produces 12-page diagnostic PDFs (cycling line styles when colors repeat on molecular partial-pressure panels), and `batch_compare_models.py` batch-runs MARCS comparisons and comparison PDFs.

## Execution modes, entry points & parity

- **Entry points**: `sphera.py` / `sphera/runner.py` (`calculate_model_atmosphere()` and `main()`), `example.py` (single/grid runs with `n_layers = 72 | 144`, `alpha_mlt`, thread/GPU/PDF options), `batch_compare_models.py` (MARCS `.mod` batch runner + comparison PDFs, with `--resolving-power`, `--n-layers`, `--alpha-mlt`, and optional `_o±...` filename support), and `verify_atmosphere.py` (verification suite).
- **GPU vs. CPU**: GPU mode uses FP64 CUDA kernels via CuPy (supporting `Nd <= 256` via `MAX_ND = 80, 160, 256`) and uploads float32 opacity tables in 32 MB chunks; CPU mode uses Numba `@njit(parallel=True)` across configured threads. In `verify_atmosphere.py` (`Test 3c`), GPU and CPU must agree to `< 1e-5` relative error on `kappa` and Rosseland opacity, `< 1e-12` on `sigma`, `< 1e-10` on RT `J/F/q`, and `< 1e-9` on the VEF Jacobian.
