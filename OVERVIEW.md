# SPHERA Overview: What the Program Does, Step by Step

A guide for astronomers to what SPHERA computes, the physics it includes, and how a model is built. Data sources,
numerical details and full references are in [README.md](README.md).

---

## In brief

SPHERA computes **1D, static, LTE model atmospheres** of late-type stars with **opacity sampling (OS)**, in the
tradition of MARCS (Gustafsson et al. 2008) and ATLAS9 (Kurucz). For a given $T_{\rm eff}$, $\log g$ and
composition it finds the $T(\tau)$, $P(\tau)$ structure that satisfies

- **hydrostatic equilibrium**, including radiative acceleration:
  $\dfrac{dP_{\rm gas}}{d\tau_{\rm Ross}} = \dfrac{g - g_{\rm rad}}{\chi_{\rm Ross}}$, and
- **radiative–convective equilibrium**: energy balance $\int \kappa_\lambda (J_\lambda - B_\lambda)\,d\lambda$ +
  convective-flux divergence $= 0$ in the optically thin layers, and conservation of the total (radiative +
  convective) flux $\sigma T_{\rm eff}^4$ in the deeper layers.

Giants are computed in **spherical geometry** and dwarfs ($\log g \ge 4.0$) in **plane-parallel geometry**,
automatically. The output is a standard **MARCS `.mod`** and **ATLAS9 `.atm`** model, ready for spectrum synthesis
(e.g. Turbospectrum, SYNTHE, MOOG, Korg).

Intended range: $T_{\rm eff} \approx 2500$–$8000$ K, from M supergiants ($\log g < 0$) to M dwarfs
($\log g \ge 5$).

---

## Inputs and outputs

| Input | Meaning | Default / typical |
|---|---|---|
| `Teff`, `logg` | Effective temperature [K], surface gravity [cgs] | — |
| `M_H` | [M/H]: all metals ($Z \ge 3$) scaled together | — |
| `alpha_M` | Extra [α/M] for O, Ne, Mg, Si, S, Ar, Ca, Ti | 0.0 |
| `C_M`, `O_M` | Extra [C/M]; optional [O/M] (otherwise O follows [α/M]) | 0.0, `None` |
| `vmicro` | Microturbulence $\xi_t$ in line profiles [km/s] | 1–2 |
| `C12_C13`, `O16_O18`, `ti_isotopes` | Isotope ratios used for molecular bands | solar (89, 500) |
| `mass_msun` | Stellar mass (spherical models only) | 1.0 |
| `alpha_mlt` | Mixing-length parameter, or `"magic2015"` (3D-calibrated) | 1.5 |
| `geometry` | `"auto"`, `"spherical"` or `"plane-parallel"` | `"auto"` |
| `n_layers` | Depth points (72 or 144) | 72 |
| `resolving_power` | OS wavelength sampling $R = \lambda/\Delta\lambda$ | 20,000 |

Outputs, named after the parameters:

- **`.mod`** (MARCS format) on the 56 standard MARCS depths, $\log\tau_{\rm Ross} = -5$ to $+2$: $\log\tau_{\rm Ross}$,
  $\log\tau_{500}$, depth, $T$, $P_e$, $P_{\rm gas}$, $P_{\rm rad}$, $P_{\rm turb}\,(=0)$, $\kappa_{\rm Ross}$, $\rho$, $\mu$,
  $v_{\rm conv}$, $F_{\rm conv}/F$, column mass, the 92 abundances and partial pressures of the main species.
- **`.atm`** (ATLAS9 `READ DECK6` format) on SPHERA's own depth points: RHOX, $T$, $P$, $n_e$, ABROSS, ACCRAD,
  VTURB, FLXCNV, VCONV, VELSND.
- **`.log`**: the full run log, including the convergence history.
- **`_diagnostics.pdf`** (optional): 13 pages of structure, energy transport, chemistry, opacity contributions,
  emergent flux and convergence plots.

Both model files carry the convergence status and accuracy (largest flux and energy-balance errors, in %) in their
headers.

---

## Physical assumptions

- **LTE** level populations and ionization; Saha–Boltzmann everywhere.
- **Static, 1D** atmosphere: no winds, pulsation or magnetic fields.
- **Scattering**: coherent and isotropic (Rayleigh + Thomson), solved exactly via accelerated lambda iteration;
  absorption and scattering are kept separate, $S_\lambda = \epsilon_\lambda B_\lambda + (1-\epsilon_\lambda) J_\lambda$.
- **Convection**: local mixing-length theory, no turbulent pressure ($\beta = 0$) and no overshoot.
- **Microturbulence** enters only the line profiles (not the pressure balance).
- **Line opacity** is represented statistically by opacity sampling on a fixed wavelength grid (no ODFs).

---

## How a model is built, step by step

```text
  composition → wavelength grid → opacity tables → gray starting model
        ↓
  ┌──────────────── iterate (stage 1: every 4th λ; stage 2: all λ) ────────────────┐
  │ HSE + chemical equilibrium → opacities → radiative transfer → MLT convection   │
  │ → energy-balance residuals → Newton–Raphson temperature correction            │
  └────────────────────────────────────────────────────────────────────────────────┘
        ↓
  .atm, .mod, .log (+ diagnostic PDF)
```

### 1. Composition

A solar abundance table, scaled by [M/H], [α/M], [C/M] and optionally [O/M]. The default is Grevesse, Asplund &
Sauval (2007), the same scale as the MARCS grid; nine other published tables can be chosen (`solar_abundances`):
Anders & Grevesse (1989), Grevesse & Sauval (1998), Lodders (2003), Asplund et al. (2005, 2009, 2021), Lodders et
al. (2009), Magg et al. (2022) and Bergemann, Lodders & Palme (2025). Isotope ratios (¹²C/¹³C, ¹⁶O/¹⁸O, ⁴⁶⁻⁵⁰Ti) are carried into the molecular opacities.

### 2. Depth and wavelength grids

The model is defined on a fixed **Rosseland optical-depth scale**, $\log\tau_{\rm Ross} = -6.875$ to $+2.0$ in equal
steps (0.125 dex for 72 layers; $\tau_{\rm Ross} = 1$ at layer 55). Opacities are sampled on a **logarithmic
wavelength grid** from 91 nm (130 nm for $T_{\rm eff} \le 3500$ K) to 50 µm, at $R = 20{,}000$ by default
(≈120,000 points).

### 3. Equation of state and chemical equilibrium

At every $(T, P_{\rm gas})$ SPHERA solves the full chemical equilibrium by Newton–Raphson: neutral to triply
ionized atoms of 92 elements (23 elements coupled in the network, the other 69 by analytical Saha ionization),
6 negative ions (H⁻, C⁻, O⁻, F⁻, S⁻, Cl⁻) and **60 molecules**, including H₂, CO, H₂O, TiO, VO, FeH, CN, C₂, C₃,
HCN and C₂H₂. Atomic partition functions come from NIST, diatomic equilibrium constants from Barklem & Collet (2016),
polyatomic partition functions from ExoMol. The same solution provides $\rho$, $n_e$, $\mu$, $c_p$,
$\nabla_{\rm ad}$, $\Gamma_1$ and the sound speed used by the convection and output steps.

### 4. Opacities

- **Continuum**: H⁻ bound–free (McLaughlin et al. 2017) and free–free (John 1988); H I bound–free (Nahar 2021 for
  $n \le 6$, hydrogenic with Seaton Gaunt factors up to $n = 40$, with Hummer–Mihalas level dissolution); metal
  bound–free from TOPbase, NORAD and Verner et al. (1996); free–free Gaunt factors of van Hoof et al. (2014);
  He⁻ and H₂⁻ free–free (John 1994, 1975); H₂⁺ (Stancil 1994); collision-induced absorption H₂–H₂, H₂–He, H₂–H,
  He–H (HITRAN, Borysow); UV photodissociation of OH, CH, NH, H₂O; Rayleigh scattering by H I, He I and H₂, and
  Thomson scattering.
- **Atomic lines**: the Kurucz `gfall08oct17` list (~1.2 million lines after selection), with Voigt profiles
  including radiative, Stark and van der Waals damping. Van der Waals broadening uses ABO theory (Barklem et al.)
  where available and the Unsöld approximation otherwise. Lines are tabulated on a $76 \times 51$ grid of
  $(T, \log P_{\rm gas})$ (800–50,000 K, $\log P_{\rm gas} = -7$ to $+8$) and interpolated bilinearly in
  $(1/T, \log P_{\rm gas})$; lines weaker than $10^{-5}$ of the local continuum are skipped.
- **Hydrogen lines**: Stark profiles from Stehlé & Hutcheon (1999) for Lyman, Balmer and Paschen and from Tremblay
  & Bergeron (2009) for Brackett, plus self- and resonance broadening and occupation probabilities.
- **Na I D and K I resonance lines**: unified H₂/He far-wing profiles of Allard et al. (2016, 2019), which matter in
  M and brown dwarfs.
- **Molecular lines** (ExoMol): 18 molecules by default (H₂O, TiO, VO, ZrO, CO, OH, CN, CH, NH, SiO, SiH, MgH, CaH,
  FeH, C₂, C₃, HCN, C₂H₂), with 13 more available. H₂O, TiO, VO, C₃, HCN and C₂H₂ use the precomputed ExoMolOP
  cross-sections; the others are synthesized from their line lists with H₂/He pressure broadening and $\xi_t$.
  The ExoMolOP tables end at 3400 K and are extrapolated above that (a warning is printed); this matters only for
  hot layers, where molecules are rare. Isotopologues are blended according to the isotope ratios.

### 5. Starting model

A gray $T(\tau)$ with the Hopf function (plus the geometric dilution of a spherical atmosphere), integrated in HSE,
then corrected in the convective layers so that radiative + convective flux matches $\sigma T_{\rm eff}^4$
(two passes, as in MARCS).

### 6. Hydrostatic equilibrium

$P_{\rm gas}(\tau_{\rm Ross})$ is integrated downward from the top. The top boundary assumes a power-law opacity,
$P_0 = (1+a)\,\tau_0\,g_{\rm eff}/\chi_0$ with $a = \partial\ln\chi_{\rm Ross}/\partial\ln P$. Radiative
acceleration $g_{\rm rad}$ from the previous iteration is included, with $g - g_{\rm rad} \ge 0.05\,g$.

- **Spherical**: $g = GM/r^2$ and $dr/d\tau_{\rm Ross} = -1/(\rho\,\chi_{\rm Ross})$, with
  $r(\tau_{\rm Ross} = 1) = R_1 = \sqrt{GM/g}$; the outer radius is iterated until this holds.
- **Plane-parallel**: constant $g = 10^{\log g}$; the geometric depth is only a height coordinate.

### 7. Radiative transfer

The transfer equation is solved at every wavelength with the second-order **Feautrier** method:

- **Spherical**: 12 rays through the core plus one ray tangent to each shell (the standard $p$-ray scheme).
- **Plane-parallel**: 12 Gauss–Legendre directions, the same at every depth.

Scattering is handled by Ng-accelerated **ALI**. The lower boundary uses the diffusion approximation. At the upper
boundary the layers above the top depth point (the column mass of the HSE solution) irradiate the model instead of
vacuum, which avoids spuriously cool top layers in strong line cores. The results are $J_\lambda$, $K_\lambda$,
$H_\lambda$, the radiative flux, $g_{\rm rad}$, $P_{\rm rad}$ and the emergent spectrum.

### 8. Convection

Mixing-length theory in the Henyey, Vardya & Bodenheimer (1965) formulation with the **MARCS parameters**
$\alpha = 1.5$, $\nu = 8$, $y = 0.076$, including radiative losses of optically thin eddies. Alternatively
`alpha_mlt="magic2015"` takes $\alpha$ from the 3D Stagger-grid calibration of Magic et al. (2015) for the given
$T_{\rm eff}$, $\log g$, [M/H].

### 9. Temperature correction and convergence

Each layer has one equation:

- **Optically thin layers** ($\tau_{\rm Ross} \le 0.025$): energy balance,
  $\left[4\pi\!\int\!\kappa_\lambda(B_\lambda - J_\lambda)\,d\lambda + \nabla\!\cdot\!F_{\rm conv}\right]/
  \left(4\pi\!\int\!\kappa_\lambda B_\lambda\,d\lambda\right) = 0$.
- **Deeper layers**: flux conservation, $r^2(F_{\rm rad} + F_{\rm conv}) = R_1^2\,\sigma T_{\rm eff}^4$ (spherical) or
  $F_{\rm rad} + F_{\rm conv} = \sigma T_{\rm eff}^4$ (plane-parallel).

All layers are corrected simultaneously with a **Newton–Raphson step** using the full $N_d \times N_d$ Jacobian: the
radiative part from a variable-Eddington-factor linearization (with the sphericity factor in spherical models), the
convective part from analytical MLT derivatives. Steps are damped (Levenberg–Marquardt) and limited for stability.

The iteration runs in two stages: first with every 4th wavelength, then with the full grid. A model is
**converged** when the flux error is below 0.5 %, the energy-balance error below 1.5 %, and the next temperature
correction below 0.5 K in every layer. Typical models need 20–40 iterations.

### 10. Output

The converged structure is written in ATLAS9 format on the internal depth points, and in MARCS format after
monotonic (PCHIP) interpolation to the 56 MARCS depths, with the chemical equilibrium recomputed at those depths.
Both files are read back and validated.

---

## Spherical vs. plane-parallel

| | Spherical ($\log g < 4.0$) | Plane-parallel ($\log g \ge 4.0$) |
|---|---|---|
| Gravity | $GM/r^2$ (needs `mass_msun`) | constant $10^{\log g}$ |
| Deep equations | luminosity: $r^2 F = R_1^2\sigma T_{\rm eff}^4$ | flux: $F = \sigma T_{\rm eff}^4$ |
| Rays | core + tangent rays | 12 Gauss–Legendre $\mu$ |
| Starting model | with geometric dilution | no dilution |
| MARCS header | mass, radius $R_1$, luminosity | "No mass for plane-parallel models", 1 cm radius |

The switch can be overridden with `geometry=`. For dwarfs the two geometries agree closely: for $T_{\rm eff} = 5000$ K,
$\log g = 4.5$ the temperatures differ by at most a few K. In that test the plane-parallel model also matched
the corresponding MARCS model to within about 30 K in $T$ and 0.035 dex in $P_{\rm gas}$ between
$\log\tau_{\rm Ross} = -5$ and $+2$.

---

## Comparison with MARCS and ATLAS9

| | SPHERA | MARCS (Gustafsson et al. 2008) | ATLAS9 (Kurucz; Castelli & Kurucz 2003 grid) |
|---|---|---|---|
| Geometry | spherical, or plane-parallel for $\log g \ge 4$ | spherical and plane-parallel grids | plane-parallel |
| Line opacity | opacity sampling ($R = 20{,}000$ by default) | opacity sampling | opacity distribution functions |
| Convection | MLT, $\alpha = 1.5$, $\nu = 8$, $y = 0.076$, no turbulent pressure | MLT with the same parameters | MLT, $\alpha = 1.25$, no overshooting |
| Output | both `.mod` and `.atm` | `.mod` | `.atm` |

SPHERA follows the MARCS conventions (abundance scale, α-element set, MLT parameters, depth grid of the `.mod`
files) closely, which makes direct comparisons with MARCS models straightforward.

`batch_compare_models.py` recomputes any set of MARCS models with SPHERA and produces comparison plots, for checking
the agreement over a grid.

---

## Running models

| | |
|---|---|
| `example.py` | one model: edit the parameters in the file and run `python example.py` |
| `example_grid.py` | a grid: (minimum, maximum, step) for each parameter; opacity tables are reused between models and existing models are skipped |
| `batch_compare_models.py` | recompute MARCS models from `original/` and plot the differences |
| from Python | `from sphera import calculate_model_atmosphere` (all options in the README) |

**Computing time**: with an NVIDIA GPU and its caches in place a model takes about one to two minutes. The first
run downloads the line lists and physics data, and the first model with new settings builds its opacity tables.
SPHERA needs **Numba** for its CPU kernels; without it everything runs as plain Python and becomes orders of
magnitude slower.

**Files**: input data and caches stay in the SPHERA folder; computed models go to `output_dir`, set at the top of
the example scripts.
