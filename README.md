# SPHERA — 1D/3D Spherical / Plane-Parallel Opacity-Sampling Stellar Model Atmosphere Code

**SPHERA** (*Spherical Photospheric Equilibrium & Radiative-transfer Atmosphere Code*) is a Python/Numba/CUDA 1D LTE opacity-sampling (OS) stellar model atmosphere solver — spherical for giants, plane-parallel for dwarfs (automatically for $\log g \ge 4.0$) — inspired by MARCS and ATLAS9, built with modern atomic, molecular, continuum, and statistical-mechanics data.

SPHERA computes self-consistent atmospheric temperature–pressure–radius structures across cool dwarfs ($T_{\mathrm{eff}} \sim 2500\text{ K}$, $\log g \ge 5$), cool giants/supergiants ($T_{\mathrm{eff}} < 3000\text{ K}$, $\log g < 0$), solar-type stars, and warm F/A stars ($T_{\mathrm{eff}}$ up to $\sim 8000\text{ K}$), outputting validated **MARCS (`.mod`)** and **ATLAS9 (`.atm`)** model atmosphere files.

---

## Key Features

- **1D Spherical Geometry ($\log g < 4.0$)**: Solves spherical hydrostatic equilibrium, geometric radial extension $r(\tau_{\mathrm{Ross}})$, and spherical Feautrier radiative transfer (tangent + core rays) with Accelerated Lambda Iteration (ALI) coherent scattering.
- **Automatic Plane-Parallel Geometry for $\log g \ge 4.0$**: Dwarfs (`log g >= 4.0`, `PLANE_PARALLEL_LOGG_MIN`) are computed plane-parallel: constant gravity $g = 10^{\log g}$ in HSE and MLT, flux constancy $F_{\mathrm{rad}} + F_{\mathrm{conv}} = \sigma_{\mathrm{SB}} T_{\mathrm{eff}}^4$ instead of $r^2$-luminosity constancy, plane-parallel Feautrier rays (12 Gauss–Legendre $\mu$, same at every depth) through the same CPU/GPU kernels, sphericity factor $q = 1$ in the VEF Jacobian, no dilution in the starting model, and MARCS-convention `.mod` headers (`No mass for plane-parallel models`, `1 cm radius`). Lower-gravity models stay spherical. `geometry="spherical"` / `"plane-parallel"` (`calculate_model_atmosphere`, `solve_model_atmosphere`, `example.py`, `example_grid.py`) overrides the automatic choice; `mass_msun` matters only for spherical models.
- **High-Resolution Opacity Sampling**: Log-spaced wavelength grid from the EUV/FUV (`91 nm` for $T_{\mathrm{eff}} > 3500\text{ K}$, `130 nm` for $T_{\mathrm{eff}} \le 3500\text{ K}$) to the far-IR (`50,000 nm`) at configurable resolving power (default $R = 20{,}000$, i.e. $\sim 119{,}000$–$126{,}000$ wavelength points).
- **Modern Atomic, Hydrogen, Alkali, Molecular & Continuum Physics**:
  - **Hydrogen lines**: Stehlé & Hutcheon (1999) Model Microfield Method (MMM) Stark+Doppler tables, **Tremblay & Bergeron (2009)** Brackett tables, Barklem, Piskunov & O'Mara (2000b) ABO self-broadening, Ali & Griem (1966) resonance broadening, quadrature-normalized area-conserving Hooper (1968) / Griem (1960, 1967) high-Brackett/Pfund/Humphreys profiles, and Hummer & Mihalas (1988) level dissolution.
  - **Unified alkali resonance wings ($\text{Na I D}$, $\text{K I}$)**: Non-Lorentzian Allard et al. (2016, 2019) / ExoMolOP $\text{H}_2/\text{He}$ far wings and quasi-molecular blue satellites (`~555 nm` for Na, `~700 nm` for K) smoothly joined to Barklem, Anstee & O'Mara (1998) ABO $\text{H I}$ + $\text{He I}$ + Stark + radiative Voigt cores.
  - **Metal lines**: Kurucz `gfall08oct17.dat` Voigt line list ($Z \ge 2$, excluding $\text{Na I D}$ and $\text{K I}$ resonance doublets) with Humlíček (1982) $w_4$ profiles, overlaid Barklem, Piskunov & O'Mara (2000a) & Barklem & Aspelund-Johansson (2005, 2007) ABO neutral-H broadening ($\text{Li–Ni}$ neutrals, $\text{Fe II}$, $\text{Cr II}$), and angular-converted Unsöld (1955) fallback.
  - **Molecular lines**: Automatic on-demand download and caching of up to 31 ExoMol molecular species (ExoMolOP HDF5 cross-section grids and pressure-broadened direct line-list synthesis, with optional $^{13}\text{C}$, $^{18}\text{O}$, and $^{46\text{–}50}\text{Ti}$ isotopologues).
  - **Continuum & CIA**: 41 pre-tabulated modern cross-section channels up to `100,000 K` (McLaughlin+ 2017 $\text{H}^-$, Nahar 2021 $\text{H I}$, John 1994 $\text{He}^-$ free–free, NORAD + NIST-shifted TOPbase $\text{bf}$ including $\text{He II}$, Verner+ 1996 `phfit2` neutrals & hot ions including active UV $\text{Fe II}$, van Hoof+ 2014 $Z=1$ & $Z=2$ free–free Gaunt factors, Stancil 1994 $\text{H}_2^+$, HITRAN + Borysow CIA, and ExoPhoto/Leiden $\text{OH, CH, NH, H}_2\text{O}$ UV photodissociation continua) plus analytical John (1988) $\text{H}^-$ free–free, John (1975) $\text{H}_2^-$ free–free (MARCS/Turbospectrum table), HM88 dissolved bound–free tails, Colgan+ (2016) Rayleigh, and Thomson scattering.
  - **Statistical Mechanics & EOS**: NIST atomic partition functions, Barklem & Collet (2016) diatomic equilibrium constants (with updated $\text{C}_2$ $D_0$), and ExoMol polyatomic state sums (including `12C3__AtLast.pf` with ATcT $D_0(\text{C}_3)$).
- **GPU & Multi-Core CPU Acceleration**:
  - **GPU mode**: Custom FP64 CUDA C++ RawKernels via CuPy (`Nd <= 256`) for opacities, Planck functions, Rosseland means, spherical and plane-parallel Feautrier RT, and VEF Jacobians.
  - **CPU mode**: Multi-threaded Numba `@njit(parallel=True)` (`prange`) parallelization across all (or a user-configured number of) CPU cores.
- **Standard Output Formats**: Writes and self-validates both **72- or 144-layer** (configurable `n_layers`) **ATLAS9 (`.atm`)** and 56-layer **MARCS (`.mod`)** model files, embedding convergence status and flux/divergence accuracy in file headers, plus optional 13-page diagnostic PDFs via `sphera_plots.py`.

---

## Implemented Physics & Numerical Methods

### 1. Optical Depth Grid & Hydrostatic Equilibrium (`sphera/convection_hse.py`)
- **Internal Depth Grid**: Configurable uniform logarithmic Rosseland optical depth scale (default `n_layers = 72`, optional `144` for 2× finer sampling, general `20–256`):
  $$\log_{10}\tau_{\mathrm{Ross}, k} = -6.875 + k\,\frac{8.875}{N_d - 1} \quad (k = 0, \dots, N_d - 1),$$
  covering $\log_{10}\tau_{\mathrm{Ross}} \in [-6.875, +2.000]$ (giving the standard $0.125\text{ dex}$ step and $\tau_{\mathrm{Ross}}[55] = 1$ at `n_layers = 72`).
- **Spherical HSE & Radius Integration**: Integrates coupled gas-pressure and spherical radius ODEs:
  $$\frac{dP_{\mathrm{gas}}}{d\tau_{\mathrm{Ross}}} = \frac{g(r) - g_{\mathrm{rad}}}{\chi_{\mathrm{Ross}}}, \qquad \frac{dr}{d\tau_{\mathrm{Ross}}} = -\frac{1}{\rho\,\chi_{\mathrm{Ross}}}, \qquad g(r) = \frac{GM}{r^2},$$
  pinned at the photospheric radius $r(\tau_{\mathrm{Ross}} = 1) = R_1 = \sqrt{GM / 10^{\log g}}$ via interpolation on $\log_{10}\tau_{\mathrm{Ross}}$ (Gustafsson et al. 2008), with $g - g_{\mathrm{rad}}$ limited to at least $0.05\,g$. Column mass $\rho x$ is accumulated along depth alongside radiation pressure acceleration $g_{\mathrm{rad}}$.
- **Plane-parallel HSE** ($\log g \ge 4.0$, see Key Features): the same ODEs with constant $g = 10^{\log g}$; $r = R_1 + z$ is then only a height coordinate, and one downward pass plus a shift puts $\tau_{\mathrm{Ross}} = 1$ at $R_1$ (no outer $r_0$ iteration).

### 2. Chemical Composition & Equation of State (`sphera/abundances.py`, `sphera/eos_chemistry.py`)
- **Reference Solar Abundances** (`sphera/solar_abundances.py`, chosen with `solar_abundances` in `example.py`, `example_grid.py` or `calculate_model_atmosphere`): ten published tables, $\log\varepsilon = \log_{10}(N_X/N_H) + 12$ for $Z = 1\text{..}92$. The default is **GAS07**, the composition of the MARCS 2008 grid. `[M/H]`, `[alpha/M]`, `[C/M]` and `[O/M]` are applied relative to the chosen table.

  | `solar_abundances` | Table | C | N | O | Fe | $Z/X$ (computed) |
  |---|---|---|---|---|---|---|
  | `"ag89"` | Anders & Grevesse (1989), *GCA* 53, 197, Table 2 | 8.56 | 8.05 | 8.93 | 7.67 | 0.0274 |
  | `"gs98"` | Grevesse & Sauval (1998), *Space Sci. Rev.* 85, 161, Table 1 | 8.52 | 7.92 | 8.83 | 7.50 | 0.0231 |
  | `"l03"` | Lodders (2003), *ApJ* 591, 1220, Table 1 (recommended) | 8.39 | 7.83 | 8.69 | 7.47 | 0.0176 |
  | `"ags05"` | Asplund, Grevesse & Sauval (2005), *ASP Conf. Ser.* 336, 25, Table 1 | 8.39 | 7.78 | 8.66 | 7.45 | 0.0165 |
  | `"gas07"` (default) | Grevesse, Asplund & Sauval (2007), *Space Sci. Rev.* 130, 105 | 8.39 | 7.78 | 8.66 | 7.45 | 0.0165 |
  | `"agss09"` | Asplund, Grevesse, Sauval & Scott (2009), *ARA&A* 47, 481, Table 1 | 8.43 | 7.83 | 8.69 | 7.50 | 0.0181 |
  | `"l09"` | Lodders, Palme & Gail (2009), Landolt-Börnstein VI/4B, Table 4 | 8.39 | 7.86 | 8.73 | 7.45 | 0.0190 |
  | `"aag21"` | Asplund, Amarsi & Grevesse (2021), *A&A* 653, A141, Table 2 | 8.46 | 7.83 | 8.69 | 7.46 | 0.0187 |
  | `"mb22"` | Magg et al. (2022), *A&A* 661, A140, Table 5 (C..Ni; other elements from BLP25) | 8.56 | 7.98 | 8.77 | 7.50 | 0.0225 |
  | `"blp25"` | Bergemann, Lodders & Palme (2025), Encyclopedia of Astrophysics, Table 1 (Zenodo 10.5281/zenodo.14988840) | 8.51 | 7.94 | 8.76 | 7.51 | 0.0217 |

  - **Which value per element**: the paper's present-day solar *photospheric* value where it gives one (including the indirect bracketed values for He, Ne, Ar, Kr, Xe and values marked as less accurate), otherwise its meteoritic (CI chondrite) value on the astronomical scale; upper limits are not used. Two tables follow their own definition: Lodders (2003) publishes a single "recommended" column chosen element by element (used as published, so Li = 3.28 is the meteoritic value), and Magg et al. (2022) give only C..Ni, so the other elements come from Bergemann, Lodders & Palme (2025), as in the Korg code. Tc, Pm and the short-lived elements Po..Ac, Pa are absent in every table.
  - **Verification**: the values were taken from the original papers and checked against independent copies: Korg and PySME (GAS07, AGSS09, AAG21, BLP25, MB22: identical), the XSPEC `angr`, `grsa`, `lodd`, `aspl`, `lpgp` tables (H..Zn, identical) and the Kurucz/Castelli ATLAS9 grids (AG89, GS98: identical except Kurucz's own changes for K, Zr, In, Tb and U in AG89 and the meteoritic Tb in GS98). The $Z/X$ computed from each table reproduces the published present-day values (AG89 0.0274, GS98 0.0231, AGS05 0.0165, AGSS09 0.0181, AAG21 0.0187, MB22 0.0225; BLP25 0.0216 vs 0.0217 computed).
  - Grevesse & Noels (1993) and earlier tables (Anders & Ebihara 1982, Grevesse 1984) are not included: no copy of the original tables was available to verify the values.
  - A non-default table adds `_sol-<table>` to the output file names, `SOL=<TABLE>` to the ATLAS9 `TITLE` card and `solar abundances <TABLE>` to line 2 of the MARCS `.mod` header; the run log prints the table used (`[Abund] Solar abundances: ...`). The 92 abundances written to the `.mod` file are the scaled values of the chosen table.
- **Composition Scaling**:
  - `[M/H]`: uniform dex shift applied to all metals ($Z \ge 3$).
  - `[alpha/M]`: additional dex shift applied to MARCS $\alpha$-elements $\{8, 10, 12, 14, 16, 18, 20, 22\}$ (`O, Ne, Mg, Si, S, Ar, Ca, Ti`).
  - `[C/M]`: additional dex shift applied to carbon (`Z = 6`).
  - `[O/M]` (optional, `O_M=None` by default): when `None`, oxygen (`Z = 8`) follows `[alpha/M]` (`[O/alpha] = 0`); when set to a float, oxygen is set directly relative to metallicity ($\log\varepsilon(\mathrm{O}) = \log\varepsilon_\odot(\mathrm{O}) + [\mathrm{M/H}] + [\mathrm{O/M}]$), changing `[O/alpha] = [O/M] - [alpha/M]` while all other $\alpha$-elements retain `[alpha/M]`.
- **Chemical Equilibrium Network**:
  - Covers **92 elements** ($Z = 1\text{..}92$) across neutral, singly ionized, doubly ionized, and triply ionized stages (`I, II, III, IV`).
  - Includes **6 negative ions** ($\text{H}^-, \text{C}^-, \text{O}^-, \text{F}^-, \text{S}^-, \text{Cl}^-$).
  - Solves coupled nonlinear mass-conservation, gas-pressure, and charge-neutrality equations via damped Newton–Raphson across **23 actively coupled elements** (`H, He, C, N, O, F, Na, Mg, Al, Si, S, Cl, K, Ca, Ti, V, Cr, Mn, Fe, Ni, Rb, Zr, Cs`) and **60 molecular species** ($\text{H}_2, \text{H}_2^+, \text{CO}, \text{N}_2, \text{O}_2, \text{OH}, \text{CH}, \text{NH}, \text{CN}, \text{C}_2, \text{NO}, \text{SiO}, \text{SiH}, \text{SiS}, \text{CS}, \text{NS}, \text{SH}, \text{SO}, \text{HF}, \text{HCl}, \text{NaCl}, \text{KCl}, \text{TiO}, \text{TiH}, \text{TiS}, \text{VO}, \text{ZrO}, \text{MgH}, \text{MgO}, \text{CaH}, \text{CaO}, \text{FeH}, \text{FeO}, \text{CrH}, \text{CrO}, \text{AlH}, \text{AlO}, \text{NaH}, \text{KH}, \text{H}_2\text{O}, \text{CO}_2, \text{HCN}, \text{C}_2\text{H}_2, \text{CH}_4, \text{NH}_3, \text{H}_2\text{S}, \text{C}_3, \text{TiO}_2, \text{ZrO}_2, \text{SiO}_2, \text{VO}_2, \text{CaOH}, \text{NaOH}, \text{KOH}, \text{S}_2, \text{SiC}, \text{SiN}, \text{C}_2\text{H}, \text{C}_3\text{H}, \text{SiC}_2$).
  - Integrates the remaining **69 trace elements** (the elements in $Z = 1\text{..}92$ outside the 23-element coupled network, e.g., `Ne, Ar, P, Co, Cu, Zn, ...`) analytically via exact closed-form Saha ionization directly into the Newton–Raphson gas pressure, charge neutrality, Jacobian, and thermodynamic derivatives (`u_spec, h_spec, c_p, nabla_ad, Gamma_1`), while retaining $\text{H}_2^+$ as the sole charged molecular ion for Stancil continuum opacity.
- **Statistical Mechanics Data** (compiled into `physics_data/compiled_statmech_v5.npz` with `statmech_v7_stage4_nacl_kcl_koh` + `full_h5py` build tracking over $T \in [50, 100{,}000]\text{ K}$, loaded lazily on first EOS/atomic call rather than on `import sphera`; requires `h5py` for clean rebuilds):
  - **Atomic partition functions**: NIST Atomic Spectra Database (`partition_funcs.h5` via Korg.jl; Kramida et al. 2023) for stages `I, II, III`, plus exact NIST ground-term degeneracies (`Z = 3..30`, isoelectronic fallback for heavier elements) for stage `IV`.
  - **Atomic ionization potentials & diatomic $K_p(T), Q_{\mathrm{int}}(T)$**: Barklem & Collet (2016) `IE1–IE3` and diatomic equilibria (including `NaCl` and `KCl`), converted to CGS ($\mathrm{dyn\,cm^{-2}}$), with the **$\text{C}_2$ dissociation energy** updated from $6.371\text{ eV}$ to $6.240\text{ eV}$ (Visser et al. 2019; Aquilina et al. 2024) and the **$\text{CaH}$ dissociation energy** corrected from $2.281\text{ eV}$ to $1.716\text{ eV}$: $A\,^2\Pi_{1/2}(v=0)$ lies $556\text{ cm}^{-1}$ above the $\text{Ca}+\text{H}$ limit (Sun et al. 2023) and $14394\text{ cm}^{-1}$ above the ground state (ExoMol XAB; Owens et al. 2022 give $\approx 13700\text{ cm}^{-1}$).
  - **Polyatomic partition functions & atomization energies**: Smooth `0.05 dex` cubic-spline-differentiated ExoMol state sums (`polyatomic_partition_funcs.h5` + NIST CCCBDB / ATcT `atomization_energies.csv`, retaining $D_0$ overrides for $\text{HCN}=13.12\text{ eV}$ and $\text{CaOH}=8.59\text{ eV}$, while $\text{NaOH}$ uses NIST-JANAF $7.856\text{ eV}$ and $\text{KOH}$ uses NIST-JANAF $8.096\text{ eV}$) for $\text{H}_2\text{O}, \text{CO}_2, \text{HCN}, \text{C}_2\text{H}_2, \text{CH}_4, \text{NH}_3, \text{H}_2\text{S}, \text{SiO}_2, \text{CaOH}, \text{NaOH}, \text{KOH}$, plus ExoMol **`12C3__AtLast.pf`** for $\text{C}_3$ with ATcT v1.228 $D_0 = 13.678\text{ eV}$ ($3 \times 711.370 - 814.34 = 1319.77\text{ kJ mol}^{-1}$). Above each ExoMol polyatomic state sum's completeness ceiling (e.g. $1500\text{–}2400\text{ K}$ for $\text{C}_2\text{H}_2$, $1500\text{–}2300\text{ K}$ for $\text{CH}_4$, $1300\text{–}2200\text{ K}$ for $\text{CaOH}$, $2200\text{–}3400\text{ K}$ for $\text{C}_3$), $E_{\mathrm{int}}/k_B T$ is smoothly cosine-blended to its rigid-rotor/harmonic-oscillator limit (and $1.5\,k_B T$ quartic-bend virial limit for $\text{C}_3$) and integrated analytically so high-$T$ $Q(T)$ remains complete and $\nabla_{\mathrm{ad}}$ free of kinks. Remaining minor oxides/radicals fall back to RRHO sums using Huber & Herzberg (1979) and JANAF constants.
- **Thermodynamic Derivatives**: Computes specific internal energy $u$, specific enthalpy $h$, isobaric heat capacity $c_p$, thermal expansion factor $Q = -(\partial \ln \rho / \partial \ln T)_P$, adiabatic gradient $\nabla_{\mathrm{ad}}$, first adiabatic exponent $\Gamma_1$, and adiabatic sound speed $v_{\mathrm{sound}}$ via centered finite differences including ionization and molecular dissociation latent heat.

### 3. Continuous Absorption & Scattering Opacities (`sphera/modern_physics_data.py`, `sphera/continuum.py`, `sphera/cpu_kernels.py`, `sphera/gpu_kernels.py`)

Continuous opacities combine **41 pre-tabulated temperature–wavelength channels** (tabulated on 55 $\log_{10} T \in [2.3, 5.0]$ knots, $\sim 200\text{–}100{,}000\text{ K}$ at `0.05 dex` spacing aligned with the `0.1 dex` TOPbase/NORAD bound–free grid in versioned `cont_v19` `physics_data/cont_grid_<hash>.npz` and interpolated log-linearly between positive knots, with strict `cont_v19`-verified `h5py`-free fallback; the table is stored in float32 (~1e-6 rounding) and widened to float64 before interpolation; TOPbase/NORAD $\ln\sigma$ is interpolated linearly in $1/T$, matching the Boltzmann $e^{-E_{\mathrm{exc}}/kT}$ weighting of excited edges) with **exact per-layer analytical evaluations**:

| Channel(s) | Process / Species | Literature Source & Data File |
|---|---|---|
| `0` | $\text{H}^-$ bound–free | McLaughlin et al. (2017) R-matrix (`McLaughlin2017Hminusbf.h5`) |
| `1–6` | $\text{H I}$ bound–free ($n = 1\text{..}6$ tabulated; $n = 7\text{..}40$ analytical with Seaton 1959 bound–free Gaunt factors) + HM88 $w_n$ | Nahar (2021) (`individual_H_cross-sections.h5`) + Seaton (1959) + Hummer & Mihalas (1988) |
| `7` | $\text{He}^-$ free–free | John (1994) exact $16 \times 11$ tabulated values with $\lambda^2 \sqrt{\theta}$ scaling |
| `8–16` | Autoionizing metal & $\text{He II}$ bound–free: `C I`, `Si I`, `Fe I` (NORAD); `Na I`, `Mg I`, `Al I`, `S I`, `Ca I`, `He II` (TOPbase, NIST-threshold-shifted; `Mg I` is rebuilt from the original TOPbase level file, because almost all its edges are misplaced in `bf_cross-sections.h5`; the ground-state gap at `192.8–207.1 nm` for $\text{Al I}$ is supplemented via Verner 1996 `phfit2` with zero double-counting) | Nahar / NORAD; Cunto et al. (1993) TOPbase; Verner et al. (1996); Wheeler et al. (2023, 2024) (`bf_cross-sections.h5`, `topbase_mg1_p12.12.dat`) |
| `17–29` | Neutral & ionic bound–free ground (including exact `phfit2` outer-shell cutoff for $\text{Fe II}$ $3d$ and NIST fine-structure Boltzmann weights for $\text{Ni I}$ & $\text{Fe II}$) + low-lying NIST excited edges (He I $2^3S$/$2^1S$ thresholds from Norcross 1971 / Stebbings et al. 1973; $2^3P$/$2^1P$ approximate near-hydrogenic): `He I`, `N I`, `O I`, `K I`, `Ni I`, `Ca II`, `Fe II`, `C II`, `N II`, `O II`, `Mg II`, `Al II`, `Si II` | Verner et al. (1996) (`phfit2.f`) + NIST energy levels |
| `30–31` | Positive-ion free–free ($Z = 1$ singly ionized `H+, He+, M+` and $Z = 2$ doubly ionized at $\gamma^2 = 4 R_H / k_B T$) | van Hoof et al. (2014) exact non-relativistic Gaunt factors (`vanHoof2014-nr-gauntff.dat`) |
| `32` | $\text{H}_2^+$ bound–free + free–free | Stancil (1994) (`Stancil1994.jl`, with Arrhenius `bf` attenuation and a reduced-Arrhenius $K(T) \propto T^{-0.42} e^{-D_0/kT}$ extension below `3150 K`) |
| `33` | $\text{H}_2\text{--}\text{H}_2$ CIA | Unmodified HITRAN Abel et al. (2011) (`H2-H2_2011.cia`) up to `3000 K` and `10,000 cm^-1`, ratio-anchored to Borysow (2002) (`absorption_H2_CIA.jl`, fixing its `500 cm^-1` `6000–7000 K` `-45.85 -> -44.85` typo) above `10,000 cm^-1` and `3000 K` |
| `34` | $\text{H}_2\text{--}\text{He}$ CIA | Unmodified HITRAN Abel et al. (2012) (`H2-He_2011.cia`) |
| `35` | $\text{H}_2\text{--}\text{H}$ CIA | HITRAN Gustafsson & Frommhold (2011) (`H2-H_2011.cia`), extrapolated above `2500 K` with a power law fitted to the two hottest table temperatures (exponent limited to `0–2.2`) |
| `36` | $\text{He--H}$ CIA | HITRAN Gustafsson & Frommhold (2011) (`He-H_2011.cia`) |
| `37–39` | Molecular UV photodissociation ($\text{OH}$, $\text{CH}$, $\text{NH}$) | ExoPhoto LTE temperature-dependent cross-sections (`photo-MYTHOS`, `photo-SBYT`, `photo-2kNigHt`) |
| `40` | $\text{H}_2\text{O}$ VUV/UV photodissociation & photoionization | Leiden Photodissociation Database (`H2O_0.1nm.txt`; Heays+ 2017; Hródmarsson & van Dishoeck 2023) |
| Analytical | $\text{H}^-$ free–free | John (1988) |
| Tabulated | $\text{H}_2^-$ free–free (zero outside `0.50–210 µm` and `1000–15000 K`) | John (1975), as tabulated and interpolated in MARCS / Turbospectrum (`jonabs`: quadratic in $\lambda$, piecewise in $T$, on $\ln\kappa$). The table already includes stimulated emission, so unlike in Turbospectrum no factor $1 - e^{-h\nu/kT}$ is applied (this agrees with Bell 1980 within ~10% beyond `4.5 µm`) |
| Analytical | Redward dissolved $\text{H I}$ Lyman, Balmer, Paschen & Brackett pseudo-continuum tails | Hummer & Mihalas (1988) |
| Analytical | $\text{H I}$ & $\text{He I}$ Rayleigh scattering | Colgan et al. (2016) |
| Analytical | $\text{H}_2$ Rayleigh scattering | Dalgarno & Williams (1962) |
| Analytical | Free-electron Thomson scattering | Classical $\sigma_T = 6.6524587321 \times 10^{-25}\text{ cm}^2$ |

Temperature limits: all CIA is switched off above `11,500 K` ($\text{H}_2$–$\text{H}_2$ above `8000 K`, $\text{H}_2$–He and $\text{H}_2$–H above `10,500 K`; Borysow $\text{H}_2$–$\text{H}_2$ clamped to `1000–7000 K`), the OH/CH/NH/$\text{H}_2$O photodissociation channels above `15,000 K`, Stancil $\text{H}_2^+$ below `500 K`, and the analytical $\text{H I}$ $n = 7..40$ bound–free term below `2200 K`. Rayleigh cross-sections are evaluated at $\max(\lambda, 130\text{ nm})$.

### 4. Atomic & Hydrogen Line Opacities (`sphera/atomic_opacity.py`)
- **Pre-tabulated $(T, \log_{10} P_{\mathrm{gas}}, \lambda)$ OS Grid**: Computed across a `76 x 51` grid spanning $T \in [800, 50{,}000]\text{ K}$ and $\log_{10} P_{\mathrm{gas}} \in [-7.0, +8.0]$ (`0.30 dex` spacing), interpolated bilinearly in $(1/T, \log_{10} P_{\mathrm{gas}})$ to preserve Arrhenius $\exp(-E_{\mathrm{low}} / k_B T)$ excitation scaling between temperature knots, (cache version `v19_invT76_50k_logP51m7_shv5f0norm_shvmic_abo2_grnorm_tb09br_hooper_ag66_alkalihe_cowtm05_cutrel1e-4`, keyed on full SH99/TB09, Allard, Barklem ABO, and statmech signatures). By default cells are computed **on demand**: only the $(T, P)$ cells a model interpolates from are evaluated (in parallel batches, typically a few hundred of the 3,876) and saved as uncompressed per-cell files `atomic_cache/atomic_os_cells_<key>/cIII_PPP.npy`, bit-identical to a full-grid build. A complete compressed table `atomic_cache/atomic_os_cache_<hash>.npz` is used when one is cached, or built with `SPHERA_ATOMIC_LAZY=0`; valid custom $(T, P)$ grid caches are preserved across prunes.
- **Continuum-relative line cut-off**: in each $(T, P)$ cell a line is skipped when its peak opacity is below $10^{-5}\,\kappa_c(\lambda_0)$, and its wings stop below $10^{-4}\,\kappa_c(\lambda)$ (hydrogen wings below $5 \times 10^{-6}\,\kappa_c(\lambda)$), where $\kappa_c$ is the local continuum absorption.
- **Heavy-Element Lines ($Z = 2\text{..}92$, ionization stages `0, 1, 2`)**:
  - Parsed from Kurucz `gfall08oct17.dat` (Kurucz 2017) with Birch & Downs (1994) air-to-vacuum conversion for $\lambda > 200\text{ nm}$ and cached to `gfall08oct17_cache.npz` (parser `v8`).
  - Excludes $\text{Na I D}$ (`588–591 nm`, $E_{\mathrm{low}} < 100\text{ cm}^{-1}$) and $\text{K I}$ (`765–772 nm`, $E_{\mathrm{low}} < 100\text{ cm}^{-1}$) resonance doublets from `gfall` so they are not double-counted or affected by Kurucz HFS $gf$ overcounting.
  - Line profiles use the Humlíček (1982) $w_4$ Voigt approximation with thermal + microturbulent Doppler broadening, radiative damping, per-line quadratic Stark damping ($T^{1/6}$ for tabulated Kurucz `gs`, $T^{-1/2}$ for the Korg.jl `approximate_gammas` / Wheeler+ 2023 analytical Stark fallback adapted from Cowley 1971 on the ~1.4% of lines where `gfall` omits `gs`), and van der Waals broadening: overlaid **Barklem, Piskunov & O'Mara (2000a)** (4,891 neutral $\text{Li–Ni}$ lines + strong ionized optical/NIR lines including $\text{Ba II}$ 585/614/650 nm, $\text{Mg I}$ 470 nm, and $\text{Ca II}$ / $\text{Sr II}$ IR triplets) and **Barklem & Aspelund-Johansson (2005, 2007)** (24,188 $\text{Fe II}$ and 13,165 $\text{Cr II}$ lines) ABO cross-sections (`compiled_barklem_abo_v1.npz`, 42,304 matched `gfall` lines with exact $(T/10^4)^{(1-\alpha)/2}$ scaling), Kurucz `gw`, and angular-converted ($C_6^\omega = 2\pi C_6^\nu$) Unsöld (1955) fallback with MARCS element-specific enhancement factors for `Na, Si, Ca, Fe`.
- **Unified Alkali Resonance Wings ($\text{Na I D}$, $\text{K I}$)**:
  - **Far wings & quasi-molecular satellites**: Compiled from ExoMolOP (Chubb et al. 2021) unified profiles based on **Allard et al. (2019)** (`Na–H2/He`, `450–1150 nm`) and **Allard et al. (2016)** (`K–H2/He`, `600–1500 nm`, subsampled to the intact Allard temperature knots `100–600, 1000, 1500, 2000, 3000, 3200, 3400 K`) into `physics_data/compiled_allard_alkali_v2.npz`, with narrow excited Kurucz spikes stripped by a 221-pixel rolling median clip outside the cores.
  - Evaluated at effective perturber pressure $P_{\mathrm{eff}} = [(n_{\mathrm{H}_2} + 0.5\,n_{\mathrm{He}})/0.925]\,k_B T$ (with binary-limit linear scaling below $10^{-5}\text{ bar}$ and partition-function/stimulated-emission rescaling above $3400\text{ K}$) and smoothly cosine-blended over `0.30–1.00 nm` (Na) / `0.40–1.20 nm` (K) with **Barklem, Anstee & O'Mara (1998)** ABO $\text{H I}$ + neutral-$\text{He I}$ vdW (retained when $\text{H}_2$ dissociates) + $T^{1/6}$-scaled Stark + radiative + impact Voigt cores.
- **Unified Hydrogen Line Profiles ($Z = 1$, excluded from `gfall`)**:
  - **Lyman, Balmer & Paschen series (84 transitions)**: Trilinearly interpolated in $(\ln\Delta\nu/F_0, \ln n_e, T)$ from the **Stehlé & Hutcheon (1999)** Model Microfield Method (MMM) Stark+Doppler tables (`Stehle-Hutchson-hydrogen-profiles.h5`), with asymptotic $\Delta\nu^{-5/2}$ Holtsmark wing extrapolation, area-conserving Holtsmark $F_0 \propto n_e^{2/3}$ extrapolation above each transition's highest tabulated $n_e$, and line-center Stark shifts. Microturbulence is applied to the tabulated cores by reading them at the Doppler-equivalent temperature $T_D = T + m_{\mathrm{H}}\xi_t^2/(2k_B)$, blended back to the true-$T$ table within $\sim 8$ Doppler widths so the Stark wings keep thermal $T$.
  - **Brackett series ($n_{\mathrm{lo}} = 4 \to m = 5\text{..}14$, 10 transitions)**: Trilinearly interpolated in $(\ln\Delta\nu/F_0, \ln n_e, T)$ from the **Tremblay & Bergeron (2009)** unified VCS + Hummer–Mihalas (1988) Stark tables (optional on-demand SYNSPEC 54 `tremblay.dat`, downloaded from a pinned commit of the `callendeprieto/synple` GitHub repository, compiled with SH99 into `physics_data/compiled_stehle_hutcheon_v5.npz` with $F_0 \propto n_e^{2/3}$ area-conserving fill for missing or corrupted (area $< 0.05$) SH99 grid cells and unit-area renormalization of all cells at $n_e \ge 10^{17}\text{ cm}^{-3}$ (raw Paschen tables integrate to only `0.45–0.89` there), 94 tabulated $\text{H I}$ transitions total; gracefully falls back to SH99 + Hooper/Griem when `tremblay.dat` is absent offline).
  - **Neutral self-broadening & resonance broadening**: **Barklem, Piskunov & O'Mara (2000b)** ABO self-broadening for $\text{H}\alpha, \text{H}\beta, \text{H}\gamma$ and **Ali & Griem (1966)** resonance broadening wing excess (using $\sqrt{g_{1s}/g_{np}} = 1/\sqrt{3}$) for Lyman and higher Balmer lines.
  - **High Brackett, Pfund & Humphreys series ($n_{\mathrm{lo}} = 4 \to 15\text{..}30$; $n_{\mathrm{lo}} = 5, 6 \to m = n_{\mathrm{lo}}+1\text{..}30$)**: Goldwire / HLINOP oscillator strengths with quadrature-normalized ($\int \phi_\nu d\nu = 1$) area-conserving **Hooper (1968)** screening-scaled / **Griem (1960, 1967)** Debye-shielded Holtsmark quasistatic + electron-impact profiles smoothly joined to the Doppler core (skipping any transitions already covered in the SH99/TB09 tables).
  - **Level Dissolution**: Upper-level populations are multiplied by **Hummer & Mihalas (1988)** orbital occupation probabilities $w(n_{\mathrm{eff}})$ (accounting for neutral $\text{H I}$, $\text{He I}$, and charged-particle microfields), matching the dissolved bound–free redward continuum tails.

### 5. Molecular Line Opacities (`sphera/exomol_opacity.py`)
- Automatically downloads, caches, and resamples molecular opacities from the **ExoMol** database (Tennyson et al. 2016, 2020, 2024; Chubb et al. 2021) under `exomol_data/`.
- Supports two ingestion modes:
  1. **ExoMolOP HDF5 cross-sections** (nearest-neighbor wavelength resampling onto the OS grid—preserving sharp line peaks and continuum windows—extended from `3400 K` up to `8000 K` via 3-knot convexity-aware partition-function, stimulated-emission, and $1/T$ Boltzmann extrapolation (using the pressure-broadened `~10 bar` reference thermal slope/curvature for lower pressures $P < P_{\mathrm{ref}}$ to avoid Doppler-wing and sub-grid sampling blowups while maintaining pressure-invariant band strengths) to match line-list coverage, with a solver warning whenever any model layer exceeds `3400 K`, cached under `os_cache_h5_v10_*`, with bilinear interpolation in $\log_{10} P_{\mathrm{gas}}$ and $1/T$, e.g., `H2O`, `TiO`, `VO`, `HCN`, `C2H2`, `C3`, `CH4`, `NH3`, `CO2`, `H2S`, `AlO`, `CaOH`). These grids are point-sampled at fixed $R = 15{,}000$ (one point every 20 km/s, much farther apart than a line is wide), so microturbulence (`vmicro`) cannot be convolved with them; since 2026-12-25 it is added by averaging each point with as many neighbours as make the distribution of values that of lines wider by the ratio of the Voigt profiles with and without `vmicro` (checked against exact profiles of random line lists; before, `vmicro` was left out for these six species). For all line-list species it is part of the Voigt Doppler widths.
  2. **Direct Numba Voigt line-list synthesis** from `.states` + `.trans` + `.pf` files onto the OS wavelength grid (e.g., `CO`, `OH`, `CN`, `CH`, `NH`, `SiO`, `SiH`, `MgH`, `CaH`, `FeH`, `ZrO`, `C2`, `CrH`, `TiH`, `NaH`, `SH`, `CS`, `HF`, `HCl`).
     - Includes **collisional (pressure) broadening** by default (`pressure_broadening=True`, cached under `os_cache_pb6_*` keyed on both source files and active fallback `EXOMOL_BROAD_DEFAULTS` parameters; `pressure_broadening=False` tables cache under `os_cache_nobroad_v4_*`, and isotopologue blends under `os_iso_v12_*` / `os_iso_v9_nobroad_*`, interpolated bilinearly in $\log_{10} P_{\mathrm{gas}}$ and $1/T$; multi-isotopologue HDF5 species skip writing redundant intermediate single-isotope `os_cache_h5_v9_*` files) on an 18-point pressure grid $P \in [1, 10^8]\text{ dyn cm}^{-2}$ ($10^{-6}\text{--}10^2\text{ bar}$, with $1/3$-dex spacing across $\log_{10} P \in [3, 8]$ matching ExoMolOP) for a solar $\text{H}_2/\text{He}$ mixture ($85\%\text{ H}_2 + 15\%\text{ He}$), using official ExoMol `H2`/`He` `.broad` diets where published (`CO, NH, SiO, SiH, MgH, CaH, HCN, CrH, TiH, NaH, SH, CS, HF, HCl`, with consistent half-integer $J$ indexing across `.broad` and `.states` and `.broad_status.json` negative caching for missing partners) and the ExoMolOP default ($\gamma_{\mathrm{ref}} = 0.07\text{ cm}^{-1}\,\text{bar}^{-1}, n = 0.5$) otherwise, synthesized on a 16-knot temperature grid (`600–8000 K`) with an exact Voigt core + binned Lorentzian far-wing kernel (wings cut at $\min(500\,\mathrm{FWHM}, 25\text{ cm}^{-1})$, but at least 6.5 Doppler widths) including thermal + microturbulent Doppler widths.
  - External reference data are downloaded on demand in scoped subsets (`sphera.modern_physics_data.ensure_physics_files(files=...)`, with graceful zero-fallback if ExoPhoto/Leiden is unreachable). GitHub sources (`Korg.jl`, `Korg_data`, `FAC`, `barklem/public-data`, `callendeprieto/synple` for `tremblay.dat`) are pinned to immutable commit SHAs; every downloaded reference file (Korg.jl, Korg_data, FAC, Barklem, HITRAN, Leiden, Allard, `12C3__AtLast.pf`, `tremblay.dat`) and `gfall08oct17.dat` is checked against a built-in SHA-256 list, and the compiled ExoPhoto arrays are checked by SHA-256. Large OS/continuum caches use lossless `compresslevel=1` `.npz` archives written atomically via per-PID/UUID temp files (the on-demand atomic cells are plain `.npy` files); superseded caches and stale `*.tmp.npz` leftovers are pruned automatically (with optional LRU budgets via `SPHERA_MAX_ATOMIC_CACHE_GB`, `SPHERA_MAX_EXOMOL_CACHE_GB`, `SPHERA_MAX_CONT_CACHE_GB` or `sphera.modern_physics_data.cleanup_stale_caches(max_atomic_gb=..., max_exomol_gb=..., max_continuum_gb=...)`).
  - Supports **$^{13}\text{C}$, $^{18}\text{O}$, and $^{46,47,48,49,50}\text{Ti}$ molecular isotopologues** via `EXOMOL_ISOTOPOLOGUES`, statistically blended according to `C12_C13` (default solar `89.0`), `O16_O18` (default solar `500.0`), and `ti_isotopes` (default solar `{46: 0.0825, 47: 0.0744, 48: 0.7372, 49: 0.0541, 50: 0.0518}`), with combinatorial symmetry factors (e.g. $2 f_{12} f_{13}$ for $^{12}\text{C}^{13}\text{C}$ and $2 f_{12} g_{16} g_{18}$ for $^{16}\text{O}^{12}\text{C}^{18}\text{O}$; for $\text{C}_3$ the multiply substituted species are folded into the two available lists: $2 f_{12}^2 f_{13} + 2 f_{12} f_{13}^2$ for $^{12}\text{C}^{12}\text{C}^{13}\text{C}$ and $f_{12}^2 f_{13} + f_{12} f_{13}^2 + f_{13}^3$ for $^{12}\text{C}^{13}\text{C}^{12}\text{C}$).
  - **Included isotopologue systems**:
    - **$^{13}\text{C}$**: `CO` (`13C-16O`), `CN` (`13C-14N`), `CH` (`13C-1H`), `C2` (`12C-13C`, `13C2`), `C3` (`12C-12C-13C`, `12C-13C-12C`), `HCN` (`1H-13C-14N` Larner), `CO2` (`13C-16O2`, `16O-13C-18O`), `CS` (`13C-32S`).
    - **$^{18}\text{O}$**: `CO` (`12C-18O`, `13C-18O`), `SiO` (`28Si-18O`), `CO2` (`16O-12C-18O`, `16O-13C-18O`), `AlO` (`27Al-18O`), plus local `.h5` support for `H2O` (`1H2-18O`, HotWat78).
    - **$^{46\text{–}50}\text{Ti}$**: All 5 stable titanium isotopes for `TiO` (`46Ti-16O`, `47Ti-16O`, `48Ti-16O`, `49Ti-16O`, `50Ti-16O` from Toto ExoMolOP).
- **Default 18-molecule set** (used in `sphera.py`, `example.py`, `example_grid.py`, and `batch_compare_models.py`):
  `H2O` (POKAZATEL), `TiO` (Toto), `VO` (HyVO), `ZrO` (ZorrO), `CO` (Li2015), `OH` (MYTHOS), `CN` (KTPSYT), `CH` (MoLLIST), `NH` (2kNigHt), `SiO` (SiOUVenIR), `SiH` (SiGHTLY), `MgH` (XAB), `CaH` (XAB), `FeH` (MoLLIST), `C2` (8states), `C3` (AtLast), `HCN` (Harris), `C2H2` (aCeTY).
- **13 additional registered ExoMol species** available on demand:
  `CH4` (MM), `NH3` (CoYuTe), `CO2` (UCL-4000), `H2S` (AYT2), `AlO` (ATP), `CrH` (MoLLIST), `TiH` (MoLLIST), `NaH` (Rivlin), `SH` (GYT), `CS` (JnK), `HF` (Coxon-Hajig), `HCl` (HITRAN-HCl), `CaOH` (OYT6).

### 6. Convection (`sphera/convection_hse.py`)
- Implements **Henyey, Vardya & Bodenheimer (1965)** local mixing-length theory (MLT) with standard MARCS (Gustafsson et al. 2008, Section 3.2) default parameters:
  $$\alpha_{\mathrm{MLT}} = 1.5, \qquad \nu = 8.0, \qquad y = 0.076.$$
- **Optional 3D-calibrated $\alpha_{\mathrm{MLT}}$ mode (`alpha_mlt="magic2015"`)**: Automatically evaluates the **Magic, Weiss & Asplund (2015)** Stagger-grid 3D RHD polynomial calibration (for the same Henyey $\nu=8, y=0.076, \beta=0$ MLT formulation), interpolating linearly in $[\mathrm{M/H}] \in [-3.0, +0.5]$ and orthogonally clamping out-of-grid $(T_{\mathrm{eff}}, \log g)$ onto the Stagger-grid convex hull boundary rather than extrapolating freely. Supports both `sbot` (`"magic2015"`, default) and entropy-jump `ds` (`"magic2015_ds"`) calibrations, as well as any fixed positive float (e.g., `alpha_mlt=1.5`). Accepted aliases: `magic2015_sbot`, `3d`, `stagger` (= `magic2015`) and `magic2015_ssj`, `3d_ds` (= `magic2015_ds`).
- Models radiative losses across optical-depth regimes using the **Henyey, Vardya & Bodenheimer (1965)** $(1 + y\,\tau_e^2)/\tau_e$ factor ($\nu = 8.0$, $y = 0.076$), with hydrostatic effective gravity clamped at $g_{\mathrm{eff}} = \max(g - g_{\mathrm{rad}},\,0.05\,g)$. The returned `model.g_rad` is the exact lagged radiative acceleration used in the final HSE and MLT evaluation.
- **Top boundary**: for a power-law opacity $\chi_R \propto P^a$ the column above layer 0 integrates exactly to $P_0 = (1+a)\,\tau_0\,g_{\mathrm{eff},0}/\chi_0$ and $\mathrm{RHOX}_0 = (1+a)\,\tau_0/\chi_0$, with $a = \partial\ln\chi_R/\partial\ln P$ measured by finite differences at layer 0. In spherical models the outer $r_0$ iteration (16 steps, target $|\Delta r|/R_1 < 10^{-6}$) prints a warning if it does not converge; inside the solver iterations, when the first downward pass already places $\tau_{\mathrm{Ross}} = 1$ within $10^{-3} R_1$ of $R_1$ (`HSE_SHIFT_R0_TOL` in `sphera/solver.py`), the radii are shifted instead of re-integrated, which roughly halves the Rosseland-mean evaluations (the dominant cost of a GPU run) while changing converged structures by $\lesssim 0.2$ K and $\lesssim 5 \times 10^{-4}$ dex in $P_{\mathrm{gas}}$. Plane-parallel models need no $r_0$ iteration. The solver also warns when any final layer lies outside the atomic line table's $T$ or $\log P_{\mathrm{gas}}$ range, where the table is clamped.
- Evaluates analytical convective flux derivatives $\partial F_{\mathrm{conv}} / \partial \nabla_T$ directly inside the coupled temperature-correction Jacobian.

### 7. Radiative Transfer & Coupled Temperature-Correction Solver (`sphera/radiative_transfer.py`, `sphera/solver.py`)
- **Starting Model**: Gray $T(\tau)$ with Hopf function $q(\tau) = 0.7104 - 0.1331\,e^{-3.4488\tau}$ and, for spherical models, a dilution estimate (MARCS Eq. 39; none in plane-parallel models), followed by two convective-adiabatic limiter passes.
- **Feautrier Ray Solver + ALI**:
  - Spherical models: 12 core rays plus shell-tangent impact-parameter rays (`Nray = Nd + 11`). Plane-parallel models: 12 Gauss–Legendre $\mu$ rays, the same at every depth (no tangent rays), solved by the same CPU/GPU kernels.
  - Upper boundary: the HSE column above layer 0 ($\mathrm{RHOX}_0$) irradiates $r_0$ as a plane-parallel cap with constant source function, $I^-(\mu) = S_0\,[1 - e^{-\tau_{\mathrm{top}}/\mu}]$ with $\tau_{\mathrm{top}} = \chi_{\lambda,0}\,\mathrm{RHOX}_0/\rho_0$ (cf. ATLAS9's $\tau_1 = \mathrm{ABTOT}\cdot\mathrm{RHOX}_1$); it enters the second-order Feautrier boundary row, the ALI $\Lambda^*$ diagonal, and the surface flux ($H_0 = \int\mu\,[u_0 - I^-]\,d\mu$). A vacuum boundary ($I^-=0$) at $r_0$ would leave optically thick line cores without their returning radiation and spuriously cool the top one or two layers by several hundred K.
  - Solves second-order Feautrier tridiagonal systems along every ray and wavelength with 4-step Ng-accelerated **Accelerated Lambda Iteration (ALI)** (Olson, Auer & Buchler 1986; Ng 1974; up to 400 iterations; a wavelength is converged when the ALI step and the true fixed-point residual $|J_{\mathrm{FS}} - J|/J$ are both $< 10^{-6}$ and the Aitken spectral-radius error bound $\Delta J/(1-\rho)$ is $< 10^{-5}$, which keeps the converged $J$ error $\lesssim 10^{-6}$ even at $\epsilon \sim 10^{-4}$; the number of capped wavelengths is printed per iteration and stored as `model.n_scat_unconv`) for isotropic coherent scattering (Rayleigh + Thomson).
- **Coupled VEF Linearization & Levenberg–Marquardt Damping**:
  - Forms the full $N_d \times N_d$ (default $72 \times 72$ or $144 \times 144$) radiative + convective Jacobian: radiative-convective energy-balance divergence equations ($[q_{\mathrm{thermal}} - q_{\mathrm{rad}} + \nabla\cdot F_{\mathrm{conv}}]/q_{\mathrm{thermal}} = 0$) in optically thin layers ($\tau_{\mathrm{Ross}} \le 0.025$) and, in deeper layers ($\tau_{\mathrm{Ross}} > 0.025$), total-luminosity conservation $r^2 [F_{\mathrm{rad}} + F_{\mathrm{conv}}] = R_1^2 \sigma_{\mathrm{SB}} T_{\mathrm{eff}}^4$ (spherical) or flux constancy $F_{\mathrm{rad}} + F_{\mathrm{conv}} = \sigma_{\mathrm{SB}} T_{\mathrm{eff}}^4$ (plane-parallel).
  - Uses an exact $\mathcal{O}(N_d)$ **Usmani (1994) / Meurant (1992)** tridiagonal Green's function for the Variable Eddington Factor (VEF) moment operator, with the sphericity factor $q(r)$ (Auer 1971) in spherical models and $q = 1$ in plane-parallel ones.
  - Stabilizes nonlinear steps with adaptive Levenberg–Marquardt damping, NaN/Inf-guarded backtracking step rejection, and convective overshoot limiting.
- **Two-Stage Opacity-Sampling Strategy**:
  - **Stage 1 (Coarse OS)**: Every 4th wavelength point (stride 4) to converge the global $T(\tau), P(\tau), r(\tau)$ structure rapidly (up to 200 accepted iterations, `max_rel_step = 0.07`).
  - **Stage 2 (Full OS)**: Full wavelength grid (stride 1, up to 100 accepted iterations, `max_rel_step = 0.035`) to converge final radiative/convective equilibrium to `tol_flux = 0.5%` (divergence tolerance $\max(3\,\mathrm{tol\_flux}, 1\%) = 1.5\%$) and `tol_dT = 0.5 K`.

---

## GPU & Multi-Core CPU Acceleration

- **GPU Mode (`use_gpu=True`, `sphera/gpu_kernels.py`)**:
  - Automatically discovers CUDA 12.x runtime DLLs (including pip-installed `nvidia-*-cu12` packages) and compiles FP64 CUDA C++ RawKernels via CuPy/NVRTC (supporting up to `Nd <= 256` with `MAX_ND = 80, 160, 256`).
  - Keeps only the atomic-line cells a model uses in VRAM (a compact row table with a cell→row index instead of the full $76 \times 51$ grid), so a typical $R = 20{,}000$ model with 18 molecules peaks at about 7.7–9 GB of VRAM (molecular tables ≈ 4.5 GB, continuum ≈ 1.3 GB; the 4000 K giant needs 7.7 GB, the solar model about 9 GB including the CUDA context).
  - Every model first clears the GPU memory earlier models in the same Python session still hold, also after a stopped or failed run in a Spyder/Jupyter console (`sphera/memory.py`; log line `[Setup] Memory cleared at the start`). Only the opacity tables a grid keeps on purpose (`reuse_tables=True`) stay.
  - Checks free GPU memory at start-up: the log prints `[Setup] GPU memory: X GB free of Y GB` and warns when less than 9 GB is available (`GPU_FREE_WARN_GB` in `sphera/runner.py`; for the second and later models of a grid or a Spyder session, the memory SPHERA itself still holds from the previous model is counted as available and shown as `(+X GB already held by SPHERA ...)`). The message is a `WARNING` when other programs, the desktop included, hold more than 1.5 GB (`GPU_OTHER_WARN_GB`): usually a second SPHERA run, a 3D simulation or a Jupyter/Spyder kernel. Otherwise the card itself is smaller than the largest models (an 8 GB card) and the log prints a `NOTE` that they may not fit. A model that does not fit in the free memory makes Windows page GPU memory to system RAM, and the run becomes many times slower; close the other program or set `use_gpu=False`. After the solver, `[GPU] Memory held by SPHERA: ...` reports what the model actually needed.
  - Uploads large float32 opacity tables in 32 MB chunks (`_to_gpu_f32` / `_copy_f32_chunked`) to prevent Windows WDDM pinned-memory allocation failures at $R = 20{,}000$.
  - Verified against CPU kernels in the local verification suite (`verify_atmosphere.py`, `Test 3c`; not part of the repository) within strict numerical tolerances (`kap < 1e-5`, `ross < 1e-5`, `sig < 1e-12`, `RT J/F/q < 1e-10`, `VEF_J < 1e-9`), for both spherical and plane-parallel geometry.
- **Multi-Core CPU Mode (`use_gpu=False`, `sphera/cpu_kernels.py`, `sphera/radiative_transfer.py`)**:
  - All heavy kernels (opacities, Rosseland means, Planck functions, Feautrier RT, VEF Jacobian, EOS batching, atomic/H-line/ExoMol table builders) are parallelized across CPU cores via Numba `@njit(parallel=True)` + `prange`.
  - The CPU kernels read all molecular tables from one shared contiguous array; the tables themselves are views into it, so they are held in RAM only once (plus a quarter-size stride-4 copy). A typical $R = 20{,}000$ model with 18 molecules peaks at about 7.6 GB of RAM in CPU mode (about 3 GB in GPU mode).
  - Set `cpu_cores` at the top of `example.py` / `example_grid.py` (or `NUMBA_NUM_THREADS` / `OMP_NUM_THREADS` / `MKL_NUM_THREADS` before importing `sphera`) to control thread count.
  - Every run starts with `[Setup]` lines naming the Python interpreter, the NumPy/SciPy/Numba versions, the number of Numba threads, and whether the GPU or the CPU is used (with the reason when the GPU is not available); the batch runner repeats them in each model's log.
  - Without Numba every kernel falls back to single-threaded pure Python (the `[Setup]` lines then end with a framed warning); this is orders of magnitude slower, so run SPHERA with a Python environment that has `numba` (and `cupy` for the GPU). Numba compiles the kernels once and caches them in `.numba_cache/`. The cache is keyed on the modules that contain Numba kernels (`atomic_opacity`, `cpu_kernels`, `eos_chemistry`, `exomol_opacity`, `radiative_transfer`) and the modules they import from (`abundances`, `constants`, `continuum`, `modern_physics_data`, `solar_abundances`), found automatically at import; only a change to one of these triggers a recompile (single-threaded, several minutes), while edits elsewhere (e.g. `solver.py`, `runner.py`, the I/O modules) reuse the compiled kernels. The compiled cache is specific to the machine and the Python/Numba versions (`SPHERA_NUMBA_CACHE_DIR` sets a different base folder for it). With Numba older than 0.56 the cache is also kept per thread count (`cpu_cores`): those versions store the thread count inside each compiled parallel kernel, and running a kernel with more threads than it was compiled for crashes with a segmentation fault, so changing `cpu_cores` there triggers one recompile. Numba 0.56 or newer avoids this. If a run crashes in compiled code, the run prints the Python call stack, and `python diagnose_threads.py 16` tests the Numba kernels and threading layers in separate processes and prints a summary.

---

## Installation & External Data Setup

### 1. Python Dependencies
SPHERA requires Python 3.9+ (NumPy 1.22 or newer, including NumPy 2.x; Numba 0.55 or newer) and the following packages:

```bash
pip install numpy scipy numba h5py requests matplotlib
```

Optional packages:
- **GPU acceleration (NVIDIA CUDA 12.x)**: `pip install cupy-cuda12x`
- **Merging batch comparison PDFs** (`batch_compare_models.py`): `pip install pypdf` (or `PyPDF2` / `pymupdf`)

All data paths below are relative to the SPHERA folder (the folder containing `sphera.py`), not to the current working directory.

### 2. Atomic Line List (`gfall08oct17.dat`)
Because `gfall08oct17.dat` is ~280 MB, it is not committed to GitHub. On first run, SPHERA automatically downloads it from Robert Kurucz's website ([kurucz.harvard.edu/linelists/gfnew/gfall08oct17.dat](http://kurucz.harvard.edu/linelists/gfnew/gfall08oct17.dat)) into the SPHERA folder if it does not exist there (or you can place a pre-downloaded copy there), checks its SHA-256, and parses it into a fast binary cache (`gfall08oct17_cache.npz`).

### 3. Automatic Reference Physics & ExoMol Downloads
On first run, SPHERA automatically downloads and caches:
- **21 core physics reference files + optional `tremblay.dat` + 3 Barklem ABO tables** into `physics_data/` (from Korg.jl, Korg_data, FAC, ExoMol, HITRAN, Leiden, SYNSPEC 54 / `callendeprieto/synple`, and `barklem/public-data` archives), plus on-demand ExoPhoto UV photodissociation slices (`compiled_mol_photodiss_v1.npz`), ExoMolOP Allard alkali resonance wing tables (`23Na__Kurucz-Na`, `39K__Kurucz-K`, compiled into `compiled_allard_alkali_v2.npz`), and Barklem ABO vdW tables (`compiled_barklem_abo_v1.npz`) alongside `compiled_statmech_v5.npz`, `compiled_stehle_hutcheon_v5.npz`, and `cont_grid_*.npz`.
- **ExoMol molecular opacities** into `exomol_data/` for every requested molecule.

After the initial download, all subsequent runs work completely offline. `import sphera` itself downloads nothing and loads no physics data; the tables are loaded on first use.


### 4. When Are the Opacity Caches Rebuilt?

All opacity tables are cached on disk and reused across runs. A cache is rebuilt only when one of its inputs
changes; everything else (in particular $T_{\mathrm{eff}}$ and $\log g$ within the same wavelength grid, `alpha_mlt`,
`n_layers`, `geometry`, `mass_msun`, GPU/CPU) reuses it. "Wavelength grid" below means the resolving power `R`
or crossing $T_{\mathrm{eff}} = 3500\text{ K}$, where the grid start moves between 130 nm and 91 nm.

| Cache | Files | Rebuilt (or extended) when | Not affected by |
|---|---|---|---|
| **Atomic lines** | `atomic_cache/atomic_os_cells_<key>/` (one file per $(T, P)$ cell; full table `atomic_cache/atomic_os_cache_<key>.npz` with `SPHERA_ATOMIC_LAZY=0`) | **New key** (start empty) when any of these change: the composition (`M_H`, `alpha_M`, `C_M`, `O_M`), `vmicro`, the wavelength grid, `gfall08oct17.dat` (its size or modification time, so copying or touching the file also counts), or the hydrogen-line, Allard alkali, Barklem broadening or partition-function tables. **Extended**: within an existing key, cells a model needs for the first time are computed and added. | isotope ratios, molecule list, $T_{\mathrm{eff}}$ and $\log g$ (beyond the cells they need) |
| **Molecular lines, ExoMolOP cross-sections** (H₂O, TiO, VO, C₃, HCN, C₂H₂) | `exomol_data/<mol>/os_cache_h5_v10_<grid>.npz` | the wavelength grid or `vmicro` changes, or the downloaded `.h5`/`.pf` file changes (size or modification time) | composition, isotope ratios |
| **Molecular lines, line-list synthesis** (CO, OH, CN, CH, NH, SiO, SiH, MgH, CaH, FeH, ZrO, C₂, …) | `exomol_data/<mol>/os_cache_pb6_<grid>.npz` (`os_cache_nobroad_v4_*` with `pressure_broadening=False`); isotopologues in `exomol_data/<mol>/<isotopologue>/` | the wavelength grid or `vmicro` changes, the `.states`/`.trans`/`.pf` files change (size or modification time), the `.broad` files or the default broadening parameters change, or `pressure_broadening` is switched | composition, isotope ratios |
| **Isotopologue blends** | `exomol_data/<mol>/os_iso_v13_<grid>_<mix>.npz` (TiO, C₃, HCN) or `os_iso_v12_*` (line-list molecules) | the isotope ratios (`C12_C13`, `O16_O18`, `ti_isotopes`) change, or any of the tables above for that molecule changes; the individual isotopologue tables are reused, so only the cheap blend is redone | composition |
| **Continuum** (41 channels) | `physics_data/cont_grid_<key>.npz` | the wavelength grid changes (it is saved only when the UV photodissociation data are complete; otherwise it is rebuilt in every run) | composition, `vmicro`, molecules, isotope ratios |
| **Compiled physics tables** | `physics_data/compiled_*.npz` (partition functions, hydrogen-line profiles, Allard wings, Barklem broadening, UV photodissociation), `physics_data/*.cia.cache_v1.npz` (CIA), `gfall08oct17_cache.npz` (parsed line list) | the file is missing, or a SPHERA update changes its version (file name or stored build tag); the partition functions also when the molecule set changes or when `h5py` becomes available after a build without it; the parsed line list when `gfall08oct17.dat` changes (size or modification time) | model parameters |

A new SPHERA version that changes how a table is computed uses a new version tag in the key or file name
(e.g. `cont_v19`, `os_cache_pb6`, `os_iso_v13`, the atomic cache tag), so outdated caches are never reused; they are
pruned automatically (with optional size limits via `SPHERA_MAX_ATOMIC_CACHE_GB`, `SPHERA_MAX_EXOMOL_CACHE_GB` and
`SPHERA_MAX_CONT_CACHE_GB`). In a grid (`example_grid.py`, `reuse_tables=True`) the tables are additionally kept in
memory between models with the same composition, `vmicro`, wavelength grid and molecule settings.

---

## Usage

### 1. Example Scripts (Recommended)
- [example.py](example.py) computes one model. Edit the stellar parameters (including `solar_abundances`, the solar reference table) and run settings in `main()` (`vmicro`,
  `alpha_mlt`, `mass_msun`, `geometry`, `c12_c13`, `o16_o18`, `resolving_power`, `n_layers`, `use_gpu`,
  `make_detailed_plots`) and `cpu_cores` / `output_dir` at the top of the file.
- [example_grid.py](example_grid.py) computes a grid: set `(minimum, maximum, step)` for Teff, log g, [M/H], [α/M],
  [C/M] and (optionally) [O/M]. Every combination is computed in a cache-friendly order (wavelength grid →
  composition → log g → Teff) with the opacity tables kept between models (`reuse_tables=True`); models whose
  `.atm`/`.mod` already exist in `output_dir` are skipped (`skip_existing`) unless another version of SPHERA's physics
  made them (`recompute_outdated`; the version, `sphera.PHYSICS_VERSION`, is in every `.log`), and failures don't stop the grid.
  Between models the kept tables give their RAM back (atomic cells return to the on-disk cell cache, GPU-staged
  molecular tables keep only their VRAM copy), so a grid needs no more RAM per model than a single run.

```bash
python example.py
python example_grid.py
```

**Where the models go**: each script has an `output_dir` setting at the top for the calculated models (`.atm`,
`.mod`, `.log`, `_diagnostics.pdf`). `None` is the SPHERA folder (where `sphera.py` is), a relative path (e.g.
`"output_models"`, as shipped in `example.py`) is taken relative to that folder, and an absolute path is used as
is; the folder is created if needed. Input data and caches (`gfall08oct17.dat`, `exomol_data/`, `physics_data/`,
`atomic_cache/`) always come from the SPHERA folder, whatever the current working directory.

`python sphera.py` runs `sphera.runner.main()`, which computes one hard-coded demonstration model (Teff = 2500 K,
log g = −0.5); use the example scripts for your own models.

### 2. Import SPHERA from Any Python Script
```python
from sphera import calculate_model_atmosphere

molecules = [
    "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
    "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2",
    # Optional on-demand ExoMol species:
    # "CH4", "NH3", "CO2", "H2S", "AlO", "CrH", "TiH", "NaH", "SH", "CS", "HF", "HCl", "CaOH",
]

model = calculate_model_atmosphere(
    Teff=4500.0,
    logg=1.5,
    M_H=0.0,
    alpha_M=0.0,
    C_M=0.0,
    O_M=None,                        # Optional: set float (e.g. +0.1) to override [O/M] independently of [alpha/M]
    vmicro=2.0,
    molecules=molecules,
    output_dir="my_models",          # Folder for the models (relative to the SPHERA folder; created if needed)
    mass_msun=1.0,                   # Used by spherical models only
    geometry="auto",                 # "auto" (plane-parallel for log g >= 4.0), "spherical" or "plane-parallel"
    alpha_mlt=1.5,                   # Float (1.5 = MARCS) or "magic2015" / "magic2015_ds" (3D-calibrated)
    C12_C13=89.0,                    # 12C/13C ratio (89.0 = solar)
    O16_O18=500.0,                   # 16O/18O ratio (500.0 = solar)
    resolving_power=20000.0,         # Use 10000.0 for faster grid runs
    n_layers=72,                     # 72 (standard) or 144 (2x finer in same tau_Ross range)
    use_gpu=True,
    diagnostics_pdf=False,           # True also writes <stem>_diagnostics.pdf
)
print(model.converged, model.max_flux_err_pct, model.max_div_err_pct)
```

With no `output_path`, files are named `<stem>.atm` / `.mod` / `.log` with `<stem> = default_output_stem(...)`, which
encodes all stellar and numerical settings (mass, forced geometry, ¹⁶O/¹⁸O, Ti isotopes, a changed molecule list and
switched-off isotopologues or broadening add a tag only when they differ from the defaults). Further options: `output_path=` / `marcs_output_path=` / `log_path=`
(explicit file names, relative to `output_dir`), `write_files=False` (keep the model in memory only),
`reuse_tables=True` (keep opacity tables for the next call in a grid; `clear_reused_tables()` frees them),
`ti_isotopes=`, `include_isotopologues=`, `pressure_broadening=`, and `work_dir=` (folder with the input data and
caches, default the SPHERA folder; it is also the base for a relative `output_dir`). `sphera` also exports
`resolve_geometry()`, `PLANE_PARALLEL_LOGG_MIN`, `resolve_output_dir()` and `SPHERA_HOME`.

### 3. Batch MARCS Comparison Runner (`batch_compare_models.py`)
Place reference MARCS `.mod` files inside `original/` in the SPHERA folder (including optional `_o±...` `[O/M]` suffixes) and run:
```bash
python batch_compare_models.py                    # Compute all models & generate per-model + merged PDFs (R=20000)
python batch_compare_models.py --pattern "ms_t3800*" --overwrite --detailed-plots
python batch_compare_models.py --resolving-power 10000 --n-layers 144 --alpha-mlt magic2015 --extra-molecules "CH4,NH3,CO2"
python batch_compare_models.py --cpu --cpu-cores 8 # Force multi-core CPU mode with 8 threads
python batch_compare_models.py --plots-only       # Regenerate comparison PDFs only
```

**CLI Flags (`batch_compare_models.py`)**:
- `--original-dir DIR`: Directory containing original `.mod` files (default: `original/` in the SPHERA folder).
- `--output-dir DIR`: Output directory for `.atm`, `.mod`, `.meta.json`, `.log`, PDFs, and `batch_summary.csv` (default: `output/` in the SPHERA folder).
- `--pattern GLOB`: Filename glob filter (e.g. `'ms_t2800*'`). Preserves unrelated existing rows in `batch_summary.csv`.
- `--limit N`: Maximum number of matching models to process.
- `--overwrite`: Recompute models even when valid matching `.atm`, `.mod`, and `.meta.json` outputs already exist.
- `--plots-only`: Skip atmosphere calculations and regenerate comparison PDFs from existing `.mod` outputs.
- `--merged-pdf PATH`: Path for the combined comparison PDF (default: `<output_dir>/all_models_comparison.pdf`).
- `--no-merge-pdf`: Skip merging individual per-model comparison PDFs into the combined PDF.
- `--cpu`: Disable CuPy GPU acceleration and run on CPU.
- `--cpu-cores N`: Limit Numba/OpenMP/MKL CPU threads (default: all cores; honors abbreviated prefixes such as `--cpu-c`).
- `--resolving-power R`: Wavelength grid resolving power $R = \lambda/\Delta\lambda$ (default: `20000.0`).
- `--n-layers N`: Number of atmospheric depth layers in `[20, 256]` (default: `72`; e.g., `144`).
- `--alpha-mlt VAL`: Positive float (e.g., `1.5`) or Magic+ (2015) preset (`magic2015`, `magic2015_ds`; default: `1.5`).
- `--molecules LIST`: Comma-separated ExoMol molecules overriding the default 18 species.
- `--extra-molecules LIST`: Comma-separated additional ExoMol molecules appended to the default 18 species.
- `--o16-o18 VAL`: Oxygen isotopic ratio $^{16}\mathrm{O}/^{18}\mathrm{O}$ (default: `500`, `SOLAR_O16_O18`).
- `--no-isotopologues`: Disable multi-isotopologue ($^{13}\mathrm{C}$, $^{18}\mathrm{O}$, $^{46\text{–}50}\mathrm{Ti}$) molecular blending.
- `--no-pressure-broadening`: Disable $\mathrm{H}_2/\mathrm{He}$ pressure broadening for ExoMol line-list molecules.
- `--detailed-plots` / `--no-detailed-plots`: Enable (default) or skip generating `<stem>_diagnostics.pdf` (13-page diagnostic PDF) per computed model.
- `--include-plane-parallel`: Include plane-parallel `mp_*.mod` models (skipped by default). SPHERA chooses its own geometry from $\log g$ (plane-parallel for $\log g \ge 4.0$, spherical below, using the mass from the MARCS header, default $1\,M_\odot$); the batch runner has no geometry override; models whose SPHERA geometry differs from the original MARCS geometry are flagged in the PDFs and logs, and cached outputs of $\log g \ge 4$ models computed spherically before the switch are recomputed.

**Validation, Resume & Output Safety**:
- Invalid run settings (e.g. `--n-layers` outside `[20, 256]`, unknown `--alpha-mlt` preset, non-positive `--resolving-power` or `--o16-o18`, unknown molecule names) are rejected up front (exit code `2`) before modifying outputs or starting solves.
- Existing validated `.mod`/`.atm` files are skipped cleanly when their `<stem>.meta.json` sidecar matches `code_version`, `resolving_power`, `n_layers`, canonicalized `alpha_mlt` (e.g. `1.5` vs `1.50` or `magic2015` aliases), order-insensitive `molecules`, `o16_o18`, `include_isotopologues`, `pressure_broadening`, `vmicro`, `mass_msun`, `c12_c13`, and `geometry` (a missing `<stem>_diagnostics.pdf` does not trigger an expensive re-solve unless `--overwrite` is passed; validation failures log the reason before recomputing).
- Recomputations write `.atm`, `.mod`, `.meta.json`, `_diagnostics.pdf`, and `.log` to temporary `.stage` files and swap them atomically after validation (falling back to alternate log filenames if the target `.log` is locked open in an editor), so failed solves preserve prior valid outputs (writing diagnostics to `<stem>_failed.log` if a valid `.mod` already existed).
- `batch_summary.csv` is read with `utf-8-sig` (falling back to `cp1252` / `latin-1` for ANSI-encoded Excel files) so partial (`--pattern`/`--limit`) runs preserve all existing rows while resumed rows prefer current `.mod`/`.atm` headers.

### 4. Verification Suite (`verify_atmosphere.py`, local only)
`verify_atmosphere.py` and the two MARCS reference models it needs (`ms_t2800_g-0.5_m-0.50_a+0.00_c+0.00.mod`, `ms_t3000_g+0.5_m+0.00_a+0.50_c-0.75.mod`, placed in the SPHERA folder) are kept out of the GitHub repository. Where available, the suite runs six test groups: Planck quadrature (Test 1); spherical RT isothermal and dilution limits (Tests 2a, 2b); plane-parallel RT against the exact linear-source solution plus the automatic $\log g \ge 4$ geometry switch (Test 2c); offline ExoMol loading and validation of the MARCS reference file (Tests 3, 3b); GPU-vs-CPU numerical equivalence in spherical and plane-parallel geometry (Test 3c, skipped without a GPU); and full cool RGB / MARCS benchmark atmosphere calculations (Tests 4a, 4b):
```bash
python verify_atmosphere.py
python verify_atmosphere.py --require-gpu  # Fail if CuPy/CUDA GPU is unavailable instead of skipping GPU parity
```

---

## Output Formats

1. **ATLAS9 (`.atm`)** (`sphera/atlas9_io.py`):
   - Written with Unix LF (`\n`) line endings, configurable 72- or 144-layer (`n_layers`) `READ DECK6` table (`RHOX, T, P, XNE, ABROSS, ACCRAD, VTURB, FLXCNV, VCONV, VELSND`), `ABUNDANCE SCALE/CHANGE` cards ($Z = 1\text{..}99$), `PRADK`, and `TITLE SPHERA [M/H]=... [A/M]=... [C/M]=... [O/M]=... CONV/NOCONV SOL=<TABLE> F=...% D=...%` header recording the composition, convergence status, the solar abundance table (non-default tables only) and the flux/divergence accuracy. `[O/M]` is written only when it prints a value different from `[A/M]` (set separately with `o_m`). The TITLE card is kept within 80 columns for Fortran readers: fields are added in that order and one that does not fit is left out. A converged model always has room for every field; `D=` (and `F=`) can be dropped only for a non-converged model with a large flux error or when `[O/M]` is shown. Both accuracies are always in line 2 of the MARCS `.mod` file and in the run log.
2. **MARCS (`.mod`)** (`sphera/marcs_io.py`):
   - Written with Unix LF (`\n`) line endings on the standard 56-depth grid ($\log_{10}\tau_{\mathrm{Ross}} \in [-5.0, +2.0]$), interpolated monotonically via PCHIP (`scipy.interpolate.PchipInterpolator`) with column mass `RHOX = (Pg + Prad) / g_surf` and exact EOS convergence checked at all 56 output depths.
   - Includes Structure Table 1 (`lgTauR, lgTau5, Depth, T, Pe, Pg, Prad, Pturb`), Structure Table 2 (`KappaRoss, Density, Mu, Vconv, Fconv/F, RHOX`), 92 elemental abundances, 3 assorted logarithmic partial-pressure blocks, and line-2 `SPHERA 1D Spherical OS CONVERGED/NOT CONVERGED (flux=..., div=...)` status header (`1D Plane-parallel OS`, a `p` model-id prefix, `No mass for plane-parallel models` and `1 cm radius for plane-parallel models` for $\log g \ge 4.0$).
3. **Screen log (`.log`)**: everything printed during the run, written next to the model files by default.

---

## Repository Structure

The GitHub repository holds only the source code and documentation:

```text
SPHERA/
├── .gitignore                        # Keeps data, caches and run outputs out of the repository
├── README.md                         # This documentation
├── OVERVIEW.md                       # Step-by-step architecture & pipeline overview
├── requirements.txt                  # Python package dependencies
├── sphera.py                         # Main executable entry script
├── example.py                        # Single-model driver (output_dir, geometry, n_layers, alpha_mlt, cpu_cores, GPU, PDF)
├── example_grid.py                   # Grid driver: (min, max, step) per parameter, cache-ordered loops, resume, output_dir
├── sphera_plots.py                   # 13-page diagnostic PDF generator
├── batch_compare_models.py           # Batch runner & MARCS PDF comparison tool
└── sphera/
    ├── __init__.py                   # Public package API
    ├── runner.py                     # calculate_model_atmosphere(), output naming/folders & main()
    ├── constants.py                  # CGS physical constants
    ├── abundances.py                 # [M/H], [a/M], [C/M], [O/M] scaling of the solar table, isotope ratios
    ├── solar_abundances.py           # ten published solar abundance tables (AG89 ... BLP25; default GAS07)
    ├── eos_chemistry.py              # 92-element / 60-molecule coupled EOS & thermodynamics
    ├── modern_physics_data.py        # Downloader, statmech, SH99, Barklem ABO, 41-ch continuum/UV & Allard alkali tables
    ├── continuum.py                  # Modern continuous absorption & scattering evaluator
    ├── atomic_opacity.py             # Kurucz gfall + Barklem ABO + SH99/BPO2000/Hooper-Griem/HM88 H + Allard alkali
    ├── exomol_opacity.py             # ExoMol HDF5 / PB line-list / isotopologue OS cross-section engine
    ├── convection_hse.py             # tau_Ross grid, geometry switch, spherical/plane-parallel HSE, Henyey MLT & Magic+ 2015
    ├── radiative_transfer.py         # Spherical/plane-parallel Feautrier + ALI scattering & VEF Green's linearizer
    ├── cpu_kernels.py                # Fused multi-threaded Numba CPU opacity/Planck/Rosseland kernels
    ├── gpu_kernels.py                # FP64 CUDA C++ RawKernels via CuPy & GPUOpacityEngine
    ├── solver.py                     # Coupled two-stage OS + VEF + Levenberg-Marquardt solver
    ├── atlas9_io.py                  # ATLAS9 (.atm) writer & validator
    └── marcs_io.py                   # MARCS (.mod) writer & validator
```
---

## Literature References

### Model Atmosphere Architecture, Convection & Radiative Transfer
- **Gustafsson, B., Edvardsson, B., Eriksson, K., Jørgensen, U. G., Nordlund, Å., & Plez, B.** (2008), *A&A*, 486, 951 — MARCS grid of model atmospheres (spherical geometry, MLT parameters, $\alpha$-element set, MARCS `.mod` format).
- **Kurucz, R. L.** (1970, 1993, 2017) — ATLAS9 model atmosphere format and `gfall08oct17.dat` atomic line list.
- **Henyey, L., Vardya, M. S., & Bodenheimer, P.** (1965), *ApJ*, 142, 841 — Local mixing-length theory of convection with radiative losses.
- **Magic, Z., Weiss, A., & Asplund, M.** (2015), *A&A*, 573, A89 (arXiv:1403.1062) — 3D RHD Stagger-grid mixing-length parameter ($\alpha_{\mathrm{MLT}}$) calibration for Henyey MLT across $T_{\mathrm{eff}}, \log g, [\mathrm{Fe/H}]$.
- **Olson, G. L., Auer, L. H., & Buchler, J. R.** (1986), *JQSRT*, 35, 431 — Accelerated Lambda Iteration (ALI) diagonal operator for scattering radiative transfer.
- **Meurant, G.** (1992), *SIAM J. Matrix Anal. Appl.*, 13, 707; **Usmani, R. A.** (1994), *Linear Algebra Appl.*, 212–213, 413 — Exact $\mathcal{O}(N_d)$ tridiagonal Green's function inversion for the VEF linearization operator.

### Abundances, Partition Functions & Molecular Chemical Equilibrium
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
- **Sun, Q., Dickerson, C. E., Dai, J., et al.** (2023), *Phys. Rev. Research*, 5, 043070; **Owens, A., et al.** (2022), *MNRAS* (arXiv:2210.12474) — $\text{CaH}$ dissociation energy ($D_0 = 1.716\text{ eV}$).
- **Visser, B., Beck, M., Bornhauser, P., Knopp, G., Gerber, T., Abela, R., Gourlaouen, C., & Radi, P. P.** (2019), *J. Chem. Phys.*, 150, 084304; **Aquilina, N. J., et al.** (2024) — Revised $\text{C}_2$ dissociation energy ($D_0 = 6.240\text{ eV}$).
- **Ruscic, B., et al.** — Active Thermochemical Tables (ATcT v1.228) & NIST CCCBDB 0 K polyatomic atomization energies (including $D_0(\text{C}_3) = 13.678\text{ eV}$).
- **Huber, K. P., & Herzberg, G.** (1979), *Molecular Spectra and Molecular Structure IV: Constants of Diatomic Molecules* — Fallback spectroscopic constants for minor species.

### Hydrogen, Alkali & Atomic Line Broadening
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

### Continuous Absorption, CIA & Scattering
- **McLaughlin, B. M., Stancil, P. C., Sadeghpour, H. R., & Forrey, R. C.** (2017), *J. Phys. B*, 50, 114001 — R-matrix $\text{H}^-$ bound–free photodetachment cross-sections.
- **Bell, K. L.** (1980), *J. Phys. B*, 13, 1859 — $\text{H}_2^-$ free–free absorption (used as a check of John 1975).
- **John, T. L.** (1988), *A&A*, 193, 189 — $\text{H}^-$ free–free absorption coefficients.
- **John, T. L.** (1975), *MNRAS*, 172, 305 — $\text{H}_2^-$ free–free absorption (as tabulated in MARCS / Turbospectrum `jonabs`).
- **John, T. L.** (1994), *MNRAS*, 269, 871 — $\text{He}^-$ free–free absorption.
- **Nahar, S. N.** (2021), *Atoms*, 9, 73 — Hydrogen bound–free photoionization cross-sections (tabulated $n = 1\text{..}6$).
- **Seaton, M. J.** (1959), *MNRAS*, 119, 81 — Hydrogenic bound–free Gaunt factors (used for $\text{H I}$ $n = 7\text{..}40$).
- **Cunto, W., Mendoza, C., Ochsenbein, F., & Zeippen, C. J.** (1993), *A&A*, 275, L5 — The Opacity Project database (TOPbase) photoionization cross-sections (NIST-threshold-shifted via Korg.jl; Wheeler et al. 2023, 2024; `Mg I` shifted by SPHERA).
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

### ExoMol Molecular Opacities
- **Tennyson, J., Yurchenko, S. N., et al.** (2016, 2020, 2024), *J. Mol. Spectrosc.*, 327, 73; *JQSRT*, 255, 107228; *JQSRT*, 326, 109083 — ExoMol database and line lists (including `POKAZATEL` $\text{H}_2\text{O}$, `Toto` $\text{TiO}$, `HyVO` $\text{VO}$, `ZorrO` $\text{ZrO}$, `Li2015` $\text{CO}$, `MYTHOS` $\text{OH}$, `KTPSYT` $\text{CN}$, `MoLLIST` $\text{CH/FeH}$, `2kNigHt` $\text{NH}$, `SiOUVenIR` $\text{SiO}$, `SiGHTLY` $\text{SiH}$, `XAB` $\text{MgH/CaH}$, `8states` $\text{C}_2$, `AtLast` $\text{C}_3$, `Harris` $\text{HCN}$, `aCeTY` $\text{C}_2\text{H}_2$).
- **Chubb, K. L., Rocchetto, M., Yurchenko, S. N., Min, M., Waldmann, I., Barstow, J. K., Mollière, P., Al-Refaie, A. F., Phillips, M. W., & Tennyson, J.** (2021), *A&A*, 646, A21 — ExoMolOP opacity cross-section database (including default $\gamma_{\mathrm{ref}} = 0.07\text{ cm}^{-1}\,\text{bar}^{-1}$, $n = 0.5$ pressure broadening and $25\text{ cm}^{-1}$ wing cutoff).
- **Barton, E. J., Hill, C., Czurylo, M., Li, H.-Y., Hyslop, A., & Yurchenko, S. N.** (2017), *JQSRT*, 203, 490 — ExoMol `.broad` $\text{H}_2/\text{He}$ pressure-broadening diet format.
