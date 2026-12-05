# SPHERA Overview: What the Program Does, Step by Step

## What SPHERA does

SPHERA builds a 1D spherical (or plane-parallel-limit) model of a star's outer atmosphere using opacity sampling in local thermodynamic equilibrium (LTE)[cite: 6, 9]. Given `Teff`, `log g`, `[M/H]`, `[alpha/M]`, `[C/M]`, and optionally `[O/M]`, it solves for temperature, pressure, density, and radius across **72 depth points** (`log10(tau_Ross)` from `-6.875` to `+2.000`, with `tau_Ross = 1` at index `55`) and also exports a **56-depth MARCS** model (`log10(tau_Ross)` from `-5.0` to `+2.0`)[cite: 5, 6, 9, 10, 12].

It iterates on the atmospheric structure until two conditions hold[cite: 5, 9]:

1. **Hydrostatic balance**: gas pressure (against gravity minus radiation pressure acceleration `g_rad`) supports the overlying layers across spherical shells `r(tau_Ross)`[cite: 6, 9].
2. **Energy conservation**: radiative-convective heating/cooling balances in optically thin outer layers (`tau_Ross <= 0.025`), and total spherical luminosity `r^2 * (F_rad + F_conv)` matches `R1^2 * sigma_SB * Teff^4` in deeper layers (`tau_Ross > 0.025`)[cite: 6, 9].

## In order of execution

**1. Chemical composition (`sphera/abundances.py`)**
Starts from Grevesse, Asplund & Sauval (2007) solar abundances (`Z = 1..99`) and shifts metals (`Z >= 3`) by `[M/H]`[cite: 6, 14]. Alpha elements (`O, Ne, Mg, Si, S, Ar, Ca, Ti`) receive an extra `[alpha/M]`, carbon (`Z = 6`) receives `[C/M]`, and oxygen (`Z = 8`) either follows `[alpha/M]` (`O_M=None`) or uses `[M/H] + [O/M]` when `O_M` is provided (`[O/alpha] = [O/M] - [alpha/M]`)[cite: 6, 14].

**2. Wavelength grid (`sphera/radiative_transfer.py`, `sphera/runner.py`)**
Builds a log-spaced wavelength grid from `91 nm` (`Teff > 3500 K`) or `130 nm` (`Teff <= 3500 K`) to `50,000 nm` at configurable resolving power (default `R = 20,000` in `calculate_model_atmosphere`, `R = 10,000` in `batch_compare_models.py`)[cite: 4, 6, 10].

**3. Equation of state & thermodynamics (`sphera/eos_chemistry.py`, `sphera/modern_physics_data.py`)**
For a given temperature `T` and gas pressure `P_gas`, solves coupled Saha ionization (stages `I, II, III` across `Z = 1..92`), 6 negative ions (`H-, C-, O-, F-, S-, Cl-`), molecular equilibrium across **58 species** (using Barklem & Collet 2016 data with updated `C2` dissociation energy, ExoMol partition functions including `12C3__AtLast.pf`, and fallback spectroscopic constants), element conservation across **23 actively coupled elements**, charge neutrality, and ideal gas law via damped Newton–Raphson[cite: 2, 6, 15]. Also computes `rho`, `P_e`, `P_nuc`, `mu`, specific internal energy `u`, specific enthalpy `h`, `c_p`, `Q`, `nabla_ad`, `Gamma_1`, and sound speed[cite: 2, 6].

**4. Atomic & molecular line opacities (`sphera/atomic_opacity.py`, `sphera/exomol_opacity.py`)**
Precomputes opacity-sampling tables on a `(T, log10 P_gas, lambda)` grid[cite: 6, 11, 16]:
- **Heavy-element lines (`Z = 2..92`)**: Kurucz `gfall08oct17.dat` with Humlicek `w4` Voigt profiles and Barklem–O'Mara / Unsöld van der Waals broadening.
- **Hydrogen lines (`Z = 1`)**: Stehlé–Hutcheon Model Microfield Method Stark+Doppler tables (Lyman, Balmer, Paschen), Barklem–Piskunov–O'Mara self-broadening, Ali–Griem resonance broadening, Griem Brackett profiles, and Hummer–Mihalas level dissolution[cite: 6, 11].
- **Molecular lines**: ExoMol HDF5 cross-section interpolation and/or direct line-list synthesis. The default 18-molecule set (`H2O, TiO, VO, ZrO, CO, OH, CN, CH, NH, SiO, SiH, MgH, CaH, FeH, C2, C3, HCN, C2H2`) is used in `runner.py`, `example.py`, and `batch_compare_models.py`, with 13 additional ExoMol species supported on demand[cite: 3, 4, 6, 10, 16].

**5. Continuum opacity & scattering (`sphera/continuum.py`, `sphera/modern_physics_data.py`, `sphera/cpu_kernels.py`, `sphera/gpu_kernels.py`)**
Combines **29 pre-tabulated continuum/CIA channels** (McLaughlin `H-` bf, Nahar `H I` bf, NORAD/TOPbase/Verner metal bf, van Hoof free–free Gaunt factors, Stancil `H2+`, and `H2-H2`, `H2-He`, `H2-H`, `He-H` CIA) with analytical `H-`, `H2-`, and `He-` free–free absorption, Hummer–Mihalas dissolved bound–free tails, and Rayleigh + Thomson scattering (`kappa_lambda` and `sigma_lambda`)[cite: 6, 9, 15, 18].

**6. Starting guess (`sphera/solver.py`)**
Initializes `T(tau)` from a spherical gray atmosphere using the Hopf function `q(tau) = 0.7104 - 0.1331 * exp(-3.4488 * tau)` and spherical dilution estimate, followed by two convective-adiabatic limiter passes[cite: 6, 9].

**7. Spherical hydrostatic equilibrium (`sphera/convection_hse.py`, `sphera/solver.py`)**
Integrates coupled `dP_gas/d(tau_Ross) = (g(r) - g_rad) / chi_Ross` and `dr/d(tau_Ross) = -1 / (rho * chi_Ross)` with `g(r) = GM / r^2`, anchored at `r(tau_Ross = 1) = R1 = sqrt(GM / 10^logg)`, while tracking column mass `rhox` and `g_rad`[cite: 6, 9].

**8. Convection (`sphera/convection_hse.py`, `sphera/solver.py`)**
Applies Henyey–Vardya–Bodenheimer (1965) mixing-length theory (`alpha_MLT = 1.5`, `nu = 8.0`, `y = 0.076`) with eddy damping in optically thin layers (`tau_e < 0.05`) to compute `F_conv`, `v_conv`, and analytical `dF_conv / d(nabla_T)` for the temperature Jacobian[cite: 6, 9, 12].

**9. Spherical radiative transfer (`sphera/radiative_transfer.py`, `sphera/cpu_kernels.py`, `sphera/gpu_kernels.py`)**
Solves the Feautrier second-order transfer equation across core and shell-tangent rays with Accelerated Lambda Iteration (ALI) for coherent scattering (`Rayleigh + Thomson`), yielding `J_lambda`, `K_lambda`, `H_surf_lam`, `F_rad_mid`, `q_rad`, and `q_thermal`[cite: 6, 9, 18].

**10. Temperature correction (`sphera/solver.py`, `sphera/radiative_transfer.py`, `sphera/gpu_kernels.py`)**
Builds the `72 x 72` coupled radiative-convective Jacobian using Variable Eddington Factors and an `O(Nd)` tridiagonal Green's function linearizer, then solves for `delta_T` using adaptive Levenberg–Marquardt damping with step rejection, residual-spike backtracking, and convective overshoot limiting[cite: 6, 9, 18].

**11. Two-stage iteration (`sphera/solver.py`)**
Repeats HSE/EOS/Rosseland, opacity/RT/convection, residual evaluation, and Jacobian temperature updates in two stages[cite: 9]:
- **Stage 1 (stride 4, up to 200 accepted iterations, `max_rel_step = 0.07`)**: Uses every 4th wavelength for fast global structure convergence[cite: 9].
- **Stage 2 (stride 1, up to 100 accepted iterations, `max_rel_step = 0.035`)**: Uses all wavelengths for final equilibrium (`tol_flux = 0.5%`, `tol_dT = 0.5 K`)[cite: 9].

**12. Output & diagnostics (`sphera/atlas9_io.py`, `sphera/marcs_io.py`, `sphera_plots.py`, `batch_compare_models.py`)**
Writes and validates the 72-layer ATLAS9 `.atm` file and 56-layer MARCS `.mod` file (plus optional `.log` file) with convergence summary headers[cite: 2, 4, 10, 12, 13]. Optional scripts produce 12-page diagnostic PDFs (`sphera_plots.py`) or batch-run MARCS comparisons and PDFs (`batch_compare_models.py`)[cite: 2, 4].

## Execution modes, entry points & parity

- **Entry points**: `sphera.py` / `sphera/runner.py` (`calculate_model_atmosphere()` and `main()`), `example.py` (single/grid runs with thread/GPU/PDF options), `batch_compare_models.py` (MARCS `.mod` batch runner + comparison PDFs), and `verify_atmosphere.py` (verification suite)[cite: 3, 4, 7, 8, 10].
- **GPU vs. CPU**: GPU mode uses FP64 CUDA kernels via CuPy (for `Nd <= 128`) and uploads float32 opacity tables in 32 MB chunks; CPU mode uses Numba `@njit(parallel=True)` across configured threads[cite: 6, 9, 18]. In `verify_atmosphere.py` (`Test 3c`), GPU and CPU agree to `< 1e-5` relative error on `kappa` and Rosseland opacity, `< 1e-12` on `sigma`, `< 1e-10` on RT `J/F/q`, and `< 1e-9` on the VEF Jacobian[cite: 7].