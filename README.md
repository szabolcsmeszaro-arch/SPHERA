# SPHERA — 1D Spherical Opacity-Sampling Stellar Model Atmosphere Code

**SPHERA** (*Spherical Photospheric Equilibrium & Radiative-transfer Atmosphere*) is a Python/Numba/CUDA 1D spherical (and plane-parallel-limit) LTE opacity-sampling (OS) stellar model atmosphere solver inspired by MARCS and ATLAS9, built with modern atomic, molecular, continuum, and statistical-mechanics data.

SPHERA computes self-consistent atmospheric temperature–pressure–radius structures across cool dwarfs ($T_{\mathrm{eff}} \sim 2500\text{ K}$, $\log g \ge 5$), cool giants/supergiants ($T_{\mathrm{eff}} < 3000\text{ K}$, $\log g < 0$), solar-type stars, and warm F/A stars ($T_{\mathrm{eff}}$ up to $\sim 8000\text{ K}$), outputting validated **MARCS (`.mod`)** and **ATLAS9 (`.atm`)** model atmosphere files.

---

## Key Features

- **1D Spherical Geometry**: Solves spherical hydrostatic equilibrium, geometric radial extension $r(\tau_{\mathrm{Ross}})$, and spherical Feautrier radiative transfer (tangent + core rays) with Accelerated Lambda Iteration (ALI) coherent scattering.
- **High-Resolution Opacity Sampling**: Log-spaced wavelength grid from the EUV/FUV (`91 nm` for $T_{\mathrm{eff}} > 3500\text{ K}$, `130 nm` for $T_{\mathrm{eff}} \le 3500\text{ K}$) to the far-IR (`50,000 nm`) at configurable resolving power (default $R = 20{,}000$, i.e. $\sim 119{,}000$–$126{,}000$ wavelength points).
- **Modern Atomic, Hydrogen, Alkali, Molecular & Continuum Physics**:
  - **Hydrogen lines**: Stehlé & Hutcheon (1999) Model Microfield Method (MMM) Stark+Doppler tables, Barklem, Piskunov & O'Mara (2000b) ABO self-broadening, Ali & Griem (1966) resonance broadening, area-conserving Hooper (1968) / Griem (1960, 1967) Brackett/Pfund/Humphreys profiles, and Hummer & Mihalas (1988) level dissolution.
  - **Unified alkali resonance wings ($\text{Na I D}$, $\text{K I}$)**: Non-Lorentzian Allard et al. (2016, 2019) / ExoMolOP $\text{H}_2/\text{He}$ far wings and quasi-molecular blue satellites (`~555 nm` for Na, `~700 nm` for K) smoothly joined to Barklem, Anstee & O'Mara (1998) ABO $\text{H I}$ + $\text{He I}$ + Stark + radiative Voigt cores.
  - **Metal lines**: Kurucz `gfall08oct17.dat` Voigt line list ($Z \ge 2$, excluding $\text{Na I D}$ and $\text{K I}$ resonance doublets) with Humlíček (1982) $w_4$ profiles, overlaid Barklem, Piskunov & O'Mara (2000a) & Barklem & Aspelund-Johansson (2005, 2007) ABO neutral-H broadening ($\text{Li–Ni}$ neutrals, $\text{Fe II}$, $\text{Cr II}$), and angular-converted Unsöld (1955) fallback.
  - **Molecular lines**: Automatic on-demand download and caching of up to 31 ExoMol molecular species (ExoMolOP HDF5 cross-section grids and pressure-broadened direct line-list synthesis, with optional $^{13}\text{C}$, $^{18}\text{O}$, and $^{46\text{–}50}\text{Ti}$ isotopologues).
  - **Continuum & CIA**: 33 pre-tabulated modern cross-section channels (McLaughlin+ 2017 $\text{H}^-$, Nahar 2021 $\text{H I}$, NORAD + NIST-shifted TOPbase autoionizing metal resonances, Verner+ 1996 `phfit2`, van Hoof+ 2014 free–free Gaunt factors, Stancil 1994 $\text{H}_2^+$, HITRAN + Borysow CIA, and ExoPhoto/Leiden $\text{OH, CH, NH, H}_2\text{O}$ UV photodissociation continua) plus analytical $\text{H}^-$/$\text{H}_2^-$/$\text{He}^-$ free–free, HM88 dissolved bound–free tails, Colgan+ (2016) Rayleigh, and Thomson scattering.
  - **Statistical Mechanics & EOS**: NIST atomic partition functions, Barklem & Collet (2016) diatomic equilibrium constants (with updated $\text{C}_2$ $D_0$), and ExoMol polyatomic state sums (including `12C3__AtLast.pf` with ATcT $D_0(\text{C}_3)$).
- **GPU & Multi-Core CPU Acceleration**:
  - **GPU mode**: Custom FP64 CUDA C++ RawKernels via CuPy (`Nd <= 256`) for opacities, Planck functions, Rosseland means, spherical Feautrier RT, and VEF Jacobians.
  - **CPU mode**: Multi-threaded Numba `@njit(parallel=True)` (`prange`) parallelization across all (or a user-configured number of) CPU cores.
- **Standard Output Formats**: Writes and self-validates both **72- or 144-layer** (configurable `n_layers`) **ATLAS9 (`.atm`)** and 56-layer **MARCS (`.mod`)** model files, embedding convergence status and flux/divergence accuracy in file headers, plus optional 12-page diagnostic PDFs via `sphera_plots.py`.

---

## Implemented Physics & Numerical Methods

### 1. Optical Depth Grid & Spherical Hydrostatic Equilibrium (`sphera/convection_hse.py`)
- **Internal Depth Grid**: Configurable uniform logarithmic Rosseland optical depth scale (default `n_layers = 72`, optional `144` for 2× finer sampling, general `20–256`):
  $$\log_{10}\tau_{\mathrm{Ross}, k} = -6.875 + k\,\frac{8.875}{N_d - 1} \quad (k = 0, \dots, N_d - 1),$$
  covering $\log_{10}\tau_{\mathrm{Ross}} \in [-6.875, +2.000]$ (giving the standard $0.125\text{ dex}$ step and $\tau_{\mathrm{Ross}}[55] = 1$ at `n_layers = 72`).
- **Spherical HSE & Radius Integration**: Integrates coupled gas-pressure and spherical radius ODEs:
  $$\frac{dP_{\mathrm{gas}}}{d\tau_{\mathrm{Ross}}} = \frac{g(r) - g_{\mathrm{rad}}}{\chi_{\mathrm{Ross}}}, \qquad \frac{dr}{d\tau_{\mathrm{Ross}}} = -\frac{1}{\rho\,\chi_{\mathrm{Ross}}}, \qquad g(r) = \frac{GM}{r^2},$$
  pinned at the photospheric radius $r(\tau_{\mathrm{Ross}} = 1) = R_1 = \sqrt{GM / 10^{\log g}}$ via interpolation on $\log_{10}\tau_{\mathrm{Ross}}$ (Gustafsson et al. 2008). Column mass $\rho x$ is accumulated along depth alongside radiation pressure acceleration $g_{\mathrm{rad}}$.

### 2. Chemical Composition & Equation of State (`sphera/abundances.py`, `sphera/eos_chemistry.py`)
- **Reference Solar Abundances**: Grevesse, Asplund & Sauval (2007; GAS07) for $Z = 1\text{..}99$, matching MARCS (2008).
- **Composition Scaling**:
  - `[M/H]`: uniform dex shift applied to all metals ($Z \ge 3$).
  - `[alpha/M]`: additional dex shift applied to MARCS $\alpha$-elements $\{8, 10, 12, 14, 16, 18, 20, 22\}$ (`O, Ne, Mg, Si, S, Ar, Ca, Ti`).
  - `[C/M]`: additional dex shift applied to carbon (`Z = 6`).
  - `[O/M]` (optional, `O_M=None` by default): when `None`, oxygen (`Z = 8`) follows `[alpha/M]` (`[O/alpha] = 0`); when set to a float, oxygen is set directly relative to metallicity ($\log\varepsilon(\mathrm{O}) = \log\varepsilon_\odot(\mathrm{O}) + [\mathrm{M/H}] + [\mathrm{O/M}]$), changing `[O/alpha] = [O/M] - [alpha/M]` while all other $\alpha$-elements retain `[alpha/M]`.
- **Chemical Equilibrium Network**:
  - Covers **92 elements** ($Z = 1\text{..}92$) across neutral, singly ionized, and doubly ionized stages (`I, II, III`).
  - Includes **6 negative ions** ($\text{H}^-, \text{C}^-, \text{O}^-, \text{F}^-, \text{S}^-, \text{Cl}^-$).
  - Solves coupled nonlinear mass-conservation and charge-neutrality equations via damped Newton–Raphson across **23 actively coupled elements** (`H, He, C, N, O, F, Na, Mg, Al, Si, S, Cl, K, Ca, Ti, V, Cr, Mn, Fe, Ni, Rb, Zr, Cs`) and **58 molecular species** ($\text{H}_2, \text{H}_2^+, \text{CO}, \text{N}_2, \text{O}_2, \text{OH}, \text{CH}, \text{NH}, \text{CN}, \text{C}_2, \text{NO}, \text{SiO}, \text{SiH}, \text{SiS}, \text{CS}, \text{NS}, \text{SH}, \text{SO}, \text{HF}, \text{HCl}, \text{TiO}, \text{TiH}, \text{TiS}, \text{VO}, \text{ZrO}, \text{MgH}, \text{MgO}, \text{CaH}, \text{CaO}, \text{FeH}, \text{FeO}, \text{CrH}, \text{CrO}, \text{AlH}, \text{AlO}, \text{NaH}, \text{KH}, \text{H}_2\text{O}, \text{CO}_2, \text{HCN}, \text{C}_2\text{H}_2, \text{CH}_4, \text{NH}_3, \text{H}_2\text{S}, \text{C}_3, \text{TiO}_2, \text{ZrO}_2, \text{SiO}_2, \text{VO}_2, \text{CaOH}, \text{NaOH}, \text{KOH}, \text{S}_2, \text{SiC}, \text{SiN}, \text{C}_2\text{H}, \text{C}_3\text{H}, \text{SiC}_2$).
- **Statistical Mechanics Data** (compiled once into `physics_data/compiled_statmech_v3.npz` over $T \in [50, 100{,}000]\text{ K}$):
  - **Atomic partition functions**: NIST Atomic Spectra Database (`partition_funcs.h5` via Korg.jl; Kramida et al. 2023).
  - **Atomic ionization potentials & diatomic $K_p(T), Q_{\mathrm{int}}(T)$**: Barklem & Collet (2016), converted to CGS ($\mathrm{dyn\,cm^{-2}}$), with the **$\text{C}_2$ dissociation energy** updated from $6.371\text{ eV}$ to $6.240\text{ eV}$ (Visser et al. 2019; Aquilina et al. 2024).
  - **Polyatomic partition functions & atomization energies**: ExoMol state sums (`polyatomic_partition_funcs.h5` + NIST CCCBDB / ATcT `atomization_energies.csv`) for $\text{H}_2\text{O}, \text{CO}_2, \text{HCN}, \text{C}_2\text{H}_2, \text{CH}_4, \text{NH}_3, \text{H}_2\text{S}, \text{SiO}_2, \text{CaOH}, \text{NaOH}, \text{KOH}$, plus ExoMol **`12C3__AtLast.pf`** for $\text{C}_3$ with ATcT v1.228 $D_0 = 13.678\text{ eV}$ ($3 \times 711.370 - 814.34 = 1319.77\text{ kJ mol}^{-1}$; avoiding harmonic-oscillator overestimation in cool carbon-rich atmospheres). Remaining minor oxides/radicals fall back to rigid-rotor/harmonic-oscillator sums using Huber & Herzberg (1979) and JANAF constants.
- **Thermodynamic Derivatives**: Computes specific internal energy $u$, specific enthalpy $h$, isobaric heat capacity $c_p$, thermal expansion factor $Q = -(\partial \ln \rho / \partial \ln T)_P$, adiabatic gradient $\nabla_{\mathrm{ad}}$, first adiabatic exponent $\Gamma_1$, and adiabatic sound speed $v_{\mathrm{sound}}$ via centered finite differences including ionization and molecular dissociation latent heat.

### 3. Continuous Absorption & Scattering Opacities (`sphera/modern_physics_data.py`, `sphera/continuum.py`, `sphera/cpu_kernels.py`, `sphera/gpu_kernels.py`)

Continuous opacities combine **33 pre-tabulated temperature–wavelength channels** (tabulated on 33 $\log_{10} T \in [2.3, 4.7]$ knots in `physics_data/cont_grid_<hash>.npz`, with `h5py`-free precompiled grid fallback) with **exact per-layer analytical evaluations**:

| Channel(s) | Process / Species | Literature Source & Data File |
|---|---|---|
| `0` | $\text{H}^-$ bound–free | McLaughlin et al. (2017) R-matrix (`McLaughlin2017Hminusbf.h5`) |
| `1–6` (`7` unused) | $\text{H I}$ bound–free ($n = 1\text{..}6$ tabulated; $n = 7\text{..}40$ analytical) + HM88 $w_n$ | Nahar (2021) (`individual_H_cross-sections.h5`) + Hummer & Mihalas (1988) |
| `8–15` | Autoionizing metal bound–free: `C I`, `Si I`, `Fe I` (NORAD); `Na I`, `Mg I`, `Al I`, `S I`, `Ca I` (TOPbase, NIST-threshold-shifted) | Nahar / NORAD; Cunto et al. (1993) TOPbase; Wheeler et al. (2023, 2024) (`bf_cross-sections.h5`) |
| `16–22` | Metal/He bound–free ground + low-lying NIST excited edges: `He I`, `N I`, `O I`, `K I`, `Ni I`, `Ca II`, `Fe II` | Verner et al. (1996) (`phfit2.f`) + NIST energy levels |
| `23` | Positive-ion ($\text{H}^+, \text{He}^+, \text{M}^+$) free–free | van Hoof et al. (2014) exact non-relativistic Gaunt factors (`vanHoof2014-nr-gauntff.dat`) |
| `24` | $\text{H}_2^+$ bound–free + free–free | Stancil (1994) (`Stancil1994.jl`) |
| `25` | $\text{H}_2\text{--}\text{H}_2$ CIA | HITRAN Abel et al. (2011) (`H2-H2_2011.cia`) blended with Borysow (2002) (`absorption_H2_CIA.jl`) |
| `26` | $\text{H}_2\text{--}\text{He}$ CIA | HITRAN Abel et al. (2012) (`H2-He_2011.cia`) |
| `27` | $\text{H}_2\text{--}\text{H}$ CIA | HITRAN Gustafsson & Frommhold (2011) (`H2-H_2011.cia`) |
| `28` | $\text{He--H}$ CIA | HITRAN Gustafsson & Frommhold (2011) (`He-H_2011.cia`) |
| `29–31` | Molecular UV photodissociation ($\text{OH}$, $\text{CH}$, $\text{NH}$) | ExoPhoto LTE temperature-dependent cross-sections (`photo-MYTHOS`, `photo-SBYT`, `photo-2kNigHt`) |
| `32` | $\text{H}_2\text{O}$ VUV/UV photodissociation & photoionization | Leiden Photodissociation Database (`H2O_0.1nm.txt`; Heays+ 2017; Hródmarsson & van Dishoeck 2023) |
| Analytical | $\text{H}^-$ free–free | John (1988) |
| Analytical | $\text{H}_2^-$ free–free | Somerville (1964) / John (1978) |
| Analytical | $\text{He}^-$ free–free | John (1994) |
| Analytical | Redward dissolved $\text{H I}$ Balmer & Paschen pseudo-continuum tails | Hummer & Mihalas (1988) |
| Analytical | $\text{H I}$ & $\text{He I}$ Rayleigh scattering | Colgan et al. (2016) |
| Analytical | $\text{H}_2$ Rayleigh scattering | Dalgarno & Williams (1962) |
| Analytical | Free-electron Thomson scattering | Classical $\sigma_T = 6.6524587321 \times 10^{-25}\text{ cm}^2$ |

### 4. Atomic & Hydrogen Line Opacities (`sphera/atomic_opacity.py`)
- **Pre-tabulated $(T, \log_{10} P_{\mathrm{gas}}, \lambda)$ OS Grid**: Computed across an `18 x 16` grid spanning $T \in [800, 26{,}000]\text{ K}$ and $\log_{10} P_{\mathrm{gas}} \in [-5.5, +8.0]$, stored in `atomic_cache/atomic_os_cache_<hash>.npz` (cache version `v8_abo_vdw_hooper_ag66_alkalihe`).
- **Heavy-Element Lines ($Z = 2\text{..}92$, ionization stages `0, 1, 2`)**:
  - Parsed from Kurucz `gfall08oct17.dat` (Kurucz 2017) with Birch & Downs (1994) air-to-vacuum conversion for $\lambda > 200\text{ nm}$ and cached to `gfall08oct17_cache.npz` (parser `v5`).
  - Excludes $\text{Na I D}$ (`588–591 nm`, $E_{\mathrm{low}} < 100\text{ cm}^{-1}$) and $\text{K I}$ (`765–772 nm`, $E_{\mathrm{low}} < 100\text{ cm}^{-1}$) resonance doublets from `gfall` so they are not double-counted or affected by Kurucz HFS $gf$ overcounting.
  - Line profiles use the Humlíček (1982) $w_4$ Voigt approximation with thermal + microturbulent Doppler broadening, radiative damping, $T^{1/6}$-scaled quadratic Stark damping, and van der Waals broadening: overlaid **Barklem, Piskunov & O'Mara (2000a)** (4,891 neutral $\text{Li–Ni}$ lines) and **Barklem & Aspelund-Johansson (2005, 2007)** (24,188 $\text{Fe II}$ and 13,165 $\text{Cr II}$ lines) ABO cross-sections (`compiled_barklem_abo_v1.npz`, 42,204 matched `gfall` lines with exact $(T/10^4)^{(1-\alpha)/2}$ scaling), Kurucz `gw`, and angular-converted ($C_6^\omega = 2\pi C_6^\nu$) Unsöld (1955) fallback with MARCS element-specific enhancement factors for `Na, Si, Ca, Fe`.
- **Unified Alkali Resonance Wings ($\text{Na I D}$, $\text{K I}$)**:
  - **Far wings & quasi-molecular satellites**: Compiled from ExoMolOP (Chubb et al. 2021) unified profiles based on **Allard et al. (2019)** (`Na–H2/He`, `450–1150 nm`) and **Allard et al. (2016)** (`K–H2/He`, `600–1500 nm`, subsampled to the intact Allard temperature knots `100–600, 1000, 1500, 2000, 3000, 3200, 3400 K`) into `physics_data/compiled_allard_alkali_v2.npz`, with narrow excited Kurucz spikes stripped by a 221-pixel rolling median clip outside the cores.
  - Evaluated at effective perturber pressure $P_{\mathrm{eff}} = [(n_{\mathrm{H}_2} + 0.5\,n_{\mathrm{He}})/0.925]\,k_B T$ (with binary-limit linear scaling below $10^{-5}\text{ bar}$ and partition-function/stimulated-emission rescaling above $3400\text{ K}$) and smoothly cosine-blended over `0.30–1.00 nm` (Na) / `0.40–1.20 nm` (K) with **Barklem, Anstee & O'Mara (1998)** ABO $\text{H I}$ + neutral-$\text{He I}$ vdW (retained when $\text{H}_2$ dissociates) + $T^{1/6}$-scaled Stark + radiative + impact Voigt cores.
- **Unified Hydrogen Line Profiles ($Z = 1$, excluded from `gfall`)**:
  - **Lyman, Balmer & Paschen series (84 transitions)**: Trilinearly interpolated in $(\ln\Delta\nu/F_0, \ln n_e, T)$ from the **Stehlé & Hutcheon (1999)** Model Microfield Method (MMM) Stark+Doppler tables (`Stehle-Hutchson-hydrogen-profiles.h5`), with asymptotic $\Delta\nu^{-5/2}$ Holtsmark wing extrapolation and line-center Stark shifts.
  - **Neutral self-broadening & resonance broadening**: **Barklem, Piskunov & O'Mara (2000b)** ABO self-broadening for $\text{H}\alpha, \text{H}\beta, \text{H}\gamma$ and **Ali & Griem (1966)** resonance broadening wing excess (using $\sqrt{g_{1s}/g_{np}} = 1/\sqrt{3}$) for Lyman and higher Balmer lines.
  - **Brackett, Pfund & Humphreys series ($n_{\mathrm{lo}} = 4, 5, 6 \to m = n_{\mathrm{lo}}+1\text{..}30$)**: Goldwire / HLINOP oscillator strengths with area-conserving **Hooper (1968)** screening-scaled / **Griem (1960, 1967)** Debye-shielded Holtsmark quasistatic + electron-impact profiles smoothly joined to the Doppler core (skipping any transitions already covered in the MMM table).
  - **Level Dissolution**: Upper-level populations are multiplied by **Hummer & Mihalas (1988)** orbital occupation probabilities $w(n_{\mathrm{eff}})$ (accounting for neutral $\text{H I}$, $\text{He I}$, and charged-particle microfields), matching the dissolved bound–free redward continuum tails.

### 5. Molecular Line Opacities (`sphera/exomol_opacity.py`)
- Automatically downloads, caches, and resamples molecular opacities from the **ExoMol** database (Tennyson et al. 2016, 2020, 2024; Chubb et al. 2021) under `exomol_data/`.
- Supports two ingestion modes:
  1. **ExoMolOP HDF5 cross-sections** (bilinear interpolation in $\log_{10} P_{\mathrm{gas}}$ and $T$, e.g., `H2O`, `TiO`, `VO`, `HCN`, `C2H2`, `C3`, `CH4`, `NH3`, `CO2`, `H2S`, `AlO`, `CaOH`).
  2. **Direct Numba Voigt line-list synthesis** from `.states` + `.trans` + `.pf` files onto the OS wavelength grid (e.g., `CO`, `OH`, `CN`, `CH`, `NH`, `SiO`, `SiH`, `MgH`, `CaH`, `FeH`, `ZrO`, `C2`, `CrH`, `TiH`, `NaH`, `SH`, `CS`, `HF`, `HCl`).
     - Includes **collisional (pressure) broadening** by default (`pressure_broadening=True`, cached under `os_cache_pb5_*` and isotopologue blends `os_iso_v6_*` / `os_iso_v5_nobroad_*`) on an 8-point pressure grid $P \in [1, 10^8]\text{ dyn cm}^{-2}$ ($10^{-6}\text{--}10^2\text{ bar}$) for a solar $\text{H}_2/\text{He}$ mixture ($85\%\text{ H}_2 + 15\%\text{ He}$), using official ExoMol `H2`/`He` `.broad` diets where published (`CO, NH, SiO, SiH, MgH, CaH, HCN, CrH, TiH, NaH, SH, CS, HF, HCl`, with consistent half-integer $J$ indexing across `.broad` and `.states`) and the ExoMolOP default ($\gamma_{\mathrm{ref}} = 0.07\text{ cm}^{-1}\,\text{bar}^{-1}, n = 0.5$) otherwise, synthesized with an exact Voigt core + binned Lorentzian far-wing kernel ($25\text{ cm}^{-1}$ wing cutoff).
  - Supports **$^{13}\text{C}$, $^{18}\text{O}$, and $^{46,47,48,49,50}\text{Ti}$ molecular isotopologues** via `EXOMOL_ISOTOPOLOGUES`, statistically blended according to `C12_C13` (default solar `89.0`), `O16_O18` (default solar `500.0`), and `ti_isotopes` (default solar `{46: 0.0825, 47: 0.0744, 48: 0.7372, 49: 0.0541, 50: 0.0518}`), with combinatorial symmetry factors (e.g. $2 f_{12} f_{13}$ for $^{12}\text{C}^{13}\text{C}$, $2 f_{12}^2 f_{13}$ for $^{12}\text{C}^{12}\text{C}^{13}\text{C}$ vs $f_{12}^2 f_{13}$ for $^{12}\text{C}^{13}\text{C}^{12}\text{C}$, and $2 f_{12} g_{16} g_{18}$ for $^{16}\text{O}^{12}\text{C}^{18}\text{O}$).
  - **Included isotopologue systems**:
    - **$^{13}\text{C}$**: `CO` (`13C-16O`), `CN` (`13C-14N`), `CH` (`13C-1H`), `C2` (`12C-13C`, `13C2`), `C3` (`12C-12C-13C`, `12C-13C-12C`), `HCN` (`1H-13C-14N` Larner), `CO2` (`13C-16O2`, `16O-13C-18O`), `CS` (`13C-32S`).
    - **$^{18}\text{O}$**: `CO` (`12C-18O`, `13C-18O`), `SiO` (`28Si-18O`), `CO2` (`16O-12C-18O`, `16O-13C-18O`), `AlO` (`27Al-18O`), plus local `.h5` support for `H2O` (`1H2-18O`).
    - **$^{46\text{–}50}\text{Ti}$**: All 5 stable titanium isotopes for `TiO` (`46Ti-16O`, `47Ti-16O`, `48Ti-16O`, `49Ti-16O`, `50Ti-16O` from Toto ExoMolOP).
- **Default 18-molecule set** (used in `sphera.py`, `example.py`, and `batch_compare_models.py`):
  `H2O` (POKAZATEL), `TiO` (Toto), `VO` (HyVO), `ZrO` (ZorrO), `CO` (Li2015), `OH` (MYTHOS), `CN` (MoLLIST), `CH` (MoLLIST), `NH` (2kNigHt), `SiO` (EBJT), `SiH` (SiGHTLY), `MgH` (XAB), `CaH` (XAB), `FeH` (MoLLIST), `C2` (8states), `C3` (AtLast), `HCN` (Harris), `C2H2` (aCeTY).
- **13 additional registered ExoMol species** available on demand:
  `CH4` (MM), `NH3` (CoYuTe), `CO2` (UCL-4000), `H2S` (AYT2), `AlO` (ATP), `CrH` (MoLLIST), `TiH` (MoLLIST), `NaH` (Rivlin), `SH` (GYT), `CS` (JnK), `HF` (Coxon-Hajig), `HCl` (HITRAN-HCl), `CaOH` (OYT6).

### 6. Convection (`sphera/convection_hse.py`)
- Implements **Henyey, Vardya & Bodenheimer (1965)** local mixing-length theory (MLT) with standard MARCS (Gustafsson et al. 2008, Section 3.2) default parameters:
  $$\alpha_{\mathrm{MLT}} = 1.5, \qquad \nu = 8.0, \qquad y = 0.076.$$
- **Optional 3D-calibrated $\alpha_{\mathrm{MLT}}$ mode (`alpha_mlt="magic2015"`)**: Automatically evaluates the **Magic, Weiss & Asplund (2015)** Stagger-grid 3D RHD polynomial calibration (for the same Henyey $\nu=8, y=0.076, \beta=0$ MLT formulation), interpolating linearly in $[\mathrm{M/H}] \in [-3.0, +0.5]$ and orthogonally clamping out-of-grid $(T_{\mathrm{eff}}, \log g)$ onto the Stagger-grid convex hull boundary rather than extrapolating freely. Supports both `sbot` (`"magic2015"`, default) and entropy-jump `ds` (`"magic2015_ds"`) calibrations, as well as any fixed positive float (e.g., `alpha_mlt=1.5`).
- Applies optically thin eddy damping for $\tau_e = \rho \chi_{\mathrm{Ross}} \ell_{\mathrm{mix}} < 0.05$ to prevent unphysical radiative-loss divergence in outer layers.
- Evaluates analytical convective flux derivatives $\partial F_{\mathrm{conv}} / \partial \nabla_T$ directly inside the coupled temperature-correction Jacobian.

### 7. Spherical Radiative Transfer & Coupled Temperature-Correction Solver (`sphera/radiative_transfer.py`, `sphera/solver.py`)
- **Starting Model**: Spherical gray $T(\tau)$ with Hopf function $q(\tau) = 0.7104 - 0.1331\,e^{-3.4488\tau}$ and spherical dilution estimate (MARCS Eq. 39), followed by two convective-adiabatic limiter passes.
- **Spherical Feautrier Ray Solver + ALI**:
  - Constructs 12 core rays plus shell-tangent impact-parameter rays (`Nray = Nd + 11`).
  - Solves second-order Feautrier tridiagonal systems along every ray and wavelength with **Accelerated Lambda Iteration (ALI)** (Olson, Auer & Buchler 1986) for isotropic coherent scattering (Rayleigh + Thomson).
- **Coupled VEF Linearization & Levenberg–Marquardt Damping**:
  - Forms the full $N_d \times N_d$ (default $72 \times 72$ or $144 \times 144$) radiative + convective Jacobian: radiative energy-balance divergence equations ($q_{\mathrm{rad}} - q_{\mathrm{thermal}} = 0$) in optically thin layers ($\tau_{\mathrm{Ross}} \le 0.025$) and spherical total-luminosity conservation ($r^2 [F_{\mathrm{rad}} + F_{\mathrm{conv}}] = R_1^2 \sigma_{\mathrm{SB}} T_{\mathrm{eff}}^4$) in deeper layers ($\tau_{\mathrm{Ross}} > 0.025$).
  - Uses an exact $\mathcal{O}(N_d)$ **Usmani (1994) / Meurant (1992)** tridiagonal Green's function for the Variable Eddington Factor (VEF) moment operator.
  - Stabilizes nonlinear steps with adaptive Levenberg–Marquardt damping, backtracking step rejection, and convective overshoot limiting.
- **Two-Stage Opacity-Sampling Strategy**:
  - **Stage 1 (Coarse OS)**: Every 4th wavelength point (stride 4) to converge the global $T(\tau), P(\tau), r(\tau)$ structure rapidly (up to 200 accepted iterations, `max_rel_step = 0.07`).
  - **Stage 2 (Full OS)**: Full wavelength grid (stride 1, up to 100 accepted iterations, `max_rel_step = 0.035`) to converge final radiative/convective equilibrium to `tol_flux = 0.5%` and `tol_dT = 0.5 K`.

---

## GPU & Multi-Core CPU Acceleration

- **GPU Mode (`use_gpu=True`, `sphera/gpu_kernels.py`)**:
  - Automatically discovers CUDA 12.x runtime DLLs (including pip-installed `nvidia-*-cu12` packages) and compiles FP64 CUDA C++ RawKernels via CuPy/NVRTC (supporting up to `Nd <= 256` with `MAX_ND = 80, 160, 256`).
  - Uploads large float32 opacity tables in 32 MB chunks (`_to_gpu_f32` / `_copy_f32_chunked`) to prevent Windows WDDM pinned-memory allocation failures at $R = 20{,}000$.
  - Verified against CPU kernels in `verify_atmosphere.py` (`Test 3c`) within strict numerical tolerances (`kap < 1e-5`, `ross < 1e-5`, `sig < 1e-12`, `RT J/F/q < 1e-10`, `VEF_J < 1e-9`).
- **Multi-Core CPU Mode (`use_gpu=False`, `sphera/cpu_kernels.py`, `sphera/radiative_transfer.py`)**:
  - All heavy kernels (opacities, Rosseland means, Planck functions, spherical Feautrier RT, VEF Jacobian, EOS batching, atomic/H-line/ExoMol table builders) are parallelized across CPU cores via Numba `@njit(parallel=True)` + `prange`.
  - Set `cpu_cores` at the top of `example.py` (or `NUMBA_NUM_THREADS` / `OMP_NUM_THREADS` / `MKL_NUM_THREADS` before importing `sphera`) to control thread count.

---

## Installation & External Data Setup

### 1. Python Dependencies
SPHERA requires Python 3.10+ and the following packages:

```bash
pip install numpy scipy numba h5py requests matplotlib
```

Optional packages:
- **GPU acceleration (NVIDIA CUDA 12.x)**: `pip install cupy-cuda12x`
- **Merging batch comparison PDFs** (`batch_compare_models.py`): `pip install pypdf` (or `PyPDF2` / `pymupdf`)

### 2. Atomic Line List (`gfall08oct17.dat`)
Because `gfall08oct17.dat` is ~280 MB, it is not committed to GitHub. On first run, SPHERA automatically downloads it from Robert Kurucz's website ([kurucz.harvard.edu/linelists/gfnew/gfall08oct17.dat](http://kurucz.harvard.edu/linelists/gfnew/gfall08oct17.dat)) to `./gfall08oct17.dat` if it does not exist locally (or you can place a pre-downloaded copy there) and parses it into a fast binary cache (`gfall08oct17_cache.npz`).

### 3. Automatic Reference Physics & ExoMol Downloads
On first run, SPHERA automatically downloads and caches:
- **20 core physics reference files + 3 Barklem ABO tables** into `./physics_data/` (from Korg.jl, FAC, ExoMol, HITRAN, Leiden, and `barklem/public-data` archives), plus on-demand ExoPhoto UV photodissociation slices (`compiled_mol_photodiss_v1.npz`), ExoMolOP Allard alkali resonance wing tables (`23Na__Kurucz-Na`, `39K__Kurucz-K`, compiled into `compiled_allard_alkali_v2.npz`), and Barklem ABO vdW tables (`compiled_barklem_abo_v1.npz`) alongside `compiled_statmech_v3.npz`, `compiled_stehle_hutcheon_v2.npz`, and `cont_grid_*.npz`.
- **ExoMol molecular opacities** into `./exomol_data/` for every requested molecule.

After the initial download, all subsequent runs work completely offline.

---

## Usage

### 1. Run via `example.py` (Recommended for Custom Runs)
Edit stellar parameters and `cpu_cores` / `use_gpu` in [example.py](example.py) and run:

```bash
python example.py
```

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
    output_path="my_model.atm",      # Writes validated ATLAS9 .atm and MARCS .mod
    mass_msun=1.0,
    alpha_mlt=1.5,                   # Float (1.5 = MARCS) or "magic2015" (3D-calibrated, clamped to Stagger-grid)
    C12_C13=89.0,                    # 12C/13C ratio (89.0 = solar)
    O16_O18=500.0,                   # 16O/18O ratio (500.0 = solar)
    resolving_power=20000.0,         # Use 10000.0 for faster grid runs
    n_layers=72,                     # 72 (standard) or 144 (2x finer in same tau_Ross range)
    use_gpu=True,
)
print(model.converged, model.max_flux_err_pct, model.max_div_err_pct)
```

### 3. Run the Standalone Entry Script
Edit parameters inside `main()` in [sphera/runner.py](sphera/runner.py) and run either:
```bash
python sphera.py
```
or directly:
```bash
python sphera/runner.py
```

### 4. Batch MARCS Comparison Runner (`batch_compare_models.py`)
Place reference MARCS `.mod` files inside `./original/` (including optional `_o±...` `[O/M]` suffixes) and run:
```bash
python batch_compare_models.py                    # Compute all models & generate per-model + merged PDFs (R=20000)
python batch_compare_models.py --pattern "ms_t3800*" --overwrite --detailed-plots
python batch_compare_models.py --resolving-power 10000 --n-layers 144 --alpha-mlt magic2015 --extra-molecules "CH4,NH3,CO2"
python batch_compare_models.py --cpu --cpu-cores 8 # Force multi-core CPU mode with 8 threads
python batch_compare_models.py --plots-only       # Regenerate comparison PDFs only
```

### 5. Verification Suite (`verify_atmosphere.py`)
Runs Planck quadrature checks, spherical RT isothermal/dilution limits, offline ExoMol loading, GPU-vs-CPU numerical equivalence, and full cool RGB / MARCS benchmark atmosphere calculations:
```bash
python verify_atmosphere.py
```

---

## Output Formats

1. **ATLAS9 (`.atm`)** (`sphera/atlas9_io.py`):
   - Configurable 72- or 144-layer (`n_layers`) `READ DECK6` table (`RHOX, T, P, XNE, ABROSS, ACCRAD, VTURB, FLXCNV, VCONV, VELSND`), `ABUNDANCE SCALE/CHANGE` cards ($Z = 1\text{..}99$), `PRADK`, and `TITLE  SPHERA [M/H]=... [A/M]=... [C/M]=... [O/M]=... CONV/NOCONV F=...% D=...%` header recording convergence status and flux/divergence accuracy.
2. **MARCS (`.mod`)** (`sphera/marcs_io.py`):
   - Standard 56-depth grid ($\log_{10}\tau_{\mathrm{Ross}} \in [-5.0, +2.0]$) interpolated monotonically via PCHIP (`scipy.interpolate.PchipInterpolator`) with exact EOS re-solved at every depth point.
   - Includes Structure Table 1 (`lgTauR, lgTau5, Depth, T, Pe, Pg, Prad, Pturb`), Structure Table 2 (`KappaRoss, Density, Mu, Vconv, Fconv/F, RHOX`), 92 elemental abundances, 3 assorted logarithmic partial-pressure blocks, and line-2 `SPHERA 1D Spherical OS CONVERGED/NOT CONVERGED (flux=..., div=...)` status header.

---

## Repository Structure & Essential Files for GitHub

When uploading SPHERA to GitHub, **commit only the source code and documentation** below:

```text
SPHERA/
├── README.md                         # This documentation
├── OVERVIEW.md                       # Step-by-step architecture & pipeline overview
├── requirements.txt                  # Python package dependencies
├── sphera.py                         # Main executable entry script
├── example.py                        # Grid/single-run driver (n_layers, alpha_mlt, cpu_cores, GPU, PDF)
├── sphera_plots.py                   # 12-page diagnostic PDF generator
├── batch_compare_models.py           # Batch runner & MARCS PDF comparison tool
├── verify_atmosphere.py              # Verification suite (RT limits, GPU/CPU parity, MARCS checks)
└── sphera/
    ├── __init__.py                   # Public package API
    ├── runner.py                     # calculate_model_atmosphere() & main()
    ├── constants.py                  # CGS physical constants
    ├── abundances.py                 # GAS07 solar abundances, [M/H], [a/M], [C/M], [O/M], isotope ratios
    ├── eos_chemistry.py              # 92-element / 58-molecule coupled EOS & thermodynamics
    ├── modern_physics_data.py        # Downloader, statmech, SH99, Barklem ABO, 33-ch continuum/UV & Allard alkali tables
    ├── continuum.py                  # Modern continuous absorption & scattering evaluator
    ├── atomic_opacity.py             # Kurucz gfall + Barklem ABO + SH99/BPO2000/Hooper-Griem/HM88 H + Allard alkali
    ├── exomol_opacity.py             # ExoMol HDF5 / PB line-list / isotopologue OS cross-section engine
    ├── convection_hse.py             # 72/144-layer tau_Ross grid, spherical HSE, Henyey MLT & Magic+ 2015
    ├── radiative_transfer.py         # Spherical Feautrier + ALI scattering & VEF Green's linearizer
    ├── cpu_kernels.py                # Fused multi-threaded Numba CPU opacity/Planck/Rosseland kernels
    ├── gpu_kernels.py                # FP64 CUDA C++ RawKernels via CuPy & GPUOpacityEngine
    ├── solver.py                     # Coupled two-stage OS + VEF + Levenberg-Marquardt solver
    ├── atlas9_io.py                  # ATLAS9 (.atm) writer & validator
    └── marcs_io.py                   # MARCS (.mod) writer & validator
```

### Files & Directories to Exclude from GitHub (`.gitignore`)
Do **not** upload large external line lists, auto-generated caches, or run outputs:
- `gfall08oct17.dat` and `gfall08oct17_cache.npz`
- `physics_data/` (auto-downloaded & compiled on first run)
- `exomol_data/` (auto-downloaded & compiled on first run)
- `atomic_cache/` (auto-generated per composition/resolution)
- `.cupy_cache/` and `**/__pycache__/`
- `original/`, `output/`, `spectra/`, `*.atm`, `*.mod`, `*.pdf`, `*.png`, `*.zip` (unless keeping `ms_t2800_g-0.5_m-0.50_a+0.00_c+0.00.mod` if you want `verify_atmosphere.py` to run directly out of the box)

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
- **Grevesse, N., Asplund, M., & Sauval, A. J.** (2007), *Space Sci. Rev.*, 130, 105 — Solar chemical composition (GAS07).
- **Barklem, P. S., & Collet, R.** (2016), *A&A*, 588, A96 — Diatomic equilibrium constants $K_p(T)$, molecular partition functions, and atomic ionization energies.
- **Kramida, A., Ralchenko, Yu., Reader, J., & NIST ASD Team** (2023) — NIST Atomic Spectra Database (atomic partition functions & energy levels, as packaged in Korg.jl).
- **Visser, B., Beck, M., Bornhauser, P., Knopp, G., Gerber, T., Abela, R., Gourlaouen, C., & Radi, P. P.** (2019), *J. Chem. Phys.*, 150, 084304; **Aquilina, N. J., et al.** (2024) — Revised $\text{C}_2$ dissociation energy ($D_0 = 6.240\text{ eV}$).
- **Ruscic, B., et al.** — Active Thermochemical Tables (ATcT v1.228) & NIST CCCBDB 0 K polyatomic atomization energies (including $D_0(\text{C}_3) = 13.678\text{ eV}$).
- **Huber, K. P., & Herzberg, G.** (1979), *Molecular Spectra and Molecular Structure IV: Constants of Diatomic Molecules* — Fallback spectroscopic constants for minor species.

### Hydrogen, Alkali & Atomic Line Broadening
- **Allard, N. F., Spiegelman, F., & Kielkopf, J. F.** (2016), *A&A*, 589, A21; **Allard, N. F., Spiegelman, F., Leininger, T., & Mollière, P.** (2019), *A&A*, 628, A120 — Unified $\text{K--H}_2/\text{He}$ and $\text{Na--H}_2/\text{He}$ resonance line wings and satellite profiles (as packaged in ExoMolOP; Chubb et al. 2021).
- **Barklem, P. S., Anstee, S. D., & O'Mara, B. J.** (1998), *PASA*, 15, 336 — Collisional broadening of metal lines (including $\text{Na I D}$ and $\text{K I}$) by neutral atomic hydrogen (ABO theory).
- **Stehlé, C., & Hutcheon, R.** (1999), *A&AS*, 140, 93 — Model Microfield Method (MMM) Stark-broadened Lyman, Balmer, and Paschen line profiles.
- **Barklem, P. S., Piskunov, N., & O'Mara, B. J.** (2000a), *A&AS*, 142, 467; **Barklem, P. S., & Aspelund-Johansson, J.** (2005), *A&A*, 435, 373 — ABO collisional broadening tables for neutral metals ($\text{Li–Ni}$) and $\text{Fe II}$ / $\text{Cr II}$ by neutral hydrogen (`barklem/public-data`).
- **Barklem, P. S., Piskunov, N., & O'Mara, B. J.** (2000b), *A&A*, 363, 1091 — Self-broadening of Balmer lines ($\text{H}\alpha, \text{H}\beta, \text{H}\gamma$) via ABO theory.
- **Ali, A. W., & Griem, H. R.** (1966), *Phys. Rev.*, 144, 366 — Resonance broadening of hydrogen lines.
- **Hooper, C. F., Jr.** (1968), *Phys. Rev.*, 165, 215 — Low-frequency plasma electric microfield distributions (Debye screening contraction scaling).
- **Griem, H. R.** (1960), *ApJ*, 132, 883; **Griem, H. R.** (1967), *ApJ*, 147, 1092 — Debye-shielded Holtsmark quasistatic and electron-impact Stark broadening (Brackett, Pfund, Humphreys series).
- **Hummer, D. G., & Mihalas, D.** (1988), *ApJ*, 331, 794 — Occupation probability formalism for level dissolution and bound–free continuum merging.
- **Humlíček, J.** (1982), *JQSRT*, 27, 437 — Fast rational $w_4$ approximation for the Voigt function.
- **Birch, K. P., & Downs, M. J.** (1994), *Metrologia*, 31, 315 — Refractive index of standard air (air-to-vacuum wavelength conversion).
- **Unsöld, A.** (1955), *Physik der Sternatmosphären* — Classical van der Waals broadening fallback.

### Continuous Absorption, CIA & Scattering
- **McLaughlin, B. M., Stancil, P. C., Sadeghpour, H. R., & Forrey, R. C.** (2017), *J. Phys. B*, 50, 114001 — R-matrix $\text{H}^-$ bound–free photodetachment cross-sections.
- **John, T. L.** (1988), *A&A*, 193, 189 — $\text{H}^-$ free–free absorption coefficients.
- **Somerville, W. B.** (1964), *ApJ*, 139, 192; **John, T. L.** (1978), *A&A*, 67, 395 — $\text{H}_2^-$ free–free absorption.
- **John, T. L.** (1994), *MNRAS*, 269, 871 — $\text{He}^-$ free–free absorption.
- **Nahar, S. N.** (2021), *Atoms*, 9, 73 — Exact hydrogen bound–free photoionization cross-sections ($n = 1\text{..}40$).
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

### ExoMol Molecular Opacities
- **Tennyson, J., Yurchenko, S. N., et al.** (2016, 2020, 2024), *J. Mol. Spectrosc.*, 327, 73; *JQSRT*, 255, 107228; *JQSRT*, 326, 109083 — ExoMol database and line lists (including `POKAZATEL` $\text{H}_2\text{O}$, `Toto` $\text{TiO}$, `HyVO` $\text{VO}$, `ZorrO` $\text{ZrO}$, `Li2015` $\text{CO}$, `MYTHOS` $\text{OH}$, `MoLLIST` $\text{CN/CH/FeH}$, `2kNigHt` $\text{NH}$, `EBJT` $\text{SiO}$, `SiGHTLY` $\text{SiH}$, `XAB` $\text{MgH/CaH}$, `8states` $\text{C}_2$, `AtLast` $\text{C}_3$, `Harris` $\text{HCN}$, `aCeTY` $\text{C}_2\text{H}_2$).
- **Chubb, K. L., Rocchetto, M., Yurchenko, S. N., Min, M., Waldmann, I., Barstow, J. K., Mollière, P., Al-Refaie, A. F., Phillips, M. W., & Tennyson, J.** (2021), *A&A*, 646, A21 — ExoMolOP opacity cross-section database (including default $\gamma_{\mathrm{ref}} = 0.07\text{ cm}^{-1}\,\text{bar}^{-1}$, $n = 0.5$ pressure broadening and $25\text{ cm}^{-1}$ wing cutoff).
- **Barton, E. J., Hill, C., Czurylo, M., Li, H.-Y., Hyslop, A., & Yurchenko, S. N.** (2017), *JQSRT*, 203, 490 — ExoMol `.broad` $\text{H}_2/\text{He}$ pressure-broadening diet format.
