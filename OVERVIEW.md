# SPHERA Overview: What the Program Does, Step by Step

This page explains, in plain language, how SPHERA builds a model atmosphere. For the full physics, data sources
and literature references, see [README.md](README.md).

---

## In one paragraph

SPHERA computes a **model of a star's outer layers** (its atmosphere): how temperature, pressure and density change
from the transparent top of the atmosphere down to the layers just below the visible surface. You give it a few
numbers that describe the star (temperature, surface gravity, chemical composition), and it finds the one structure
in which **the gas neither falls nor expands** (hydrostatic equilibrium) and **the energy flowing out from the star's
interior passes through every layer without piling up or disappearing** (energy balance). It does this by guessing
a structure and correcting it again and again until both conditions hold. The result is written as standard
**ATLAS9 (`.atm`)** and **MARCS (`.mod`)** model files that spectrum-synthesis codes can read.

---

## What you give it, and what you get back

**Inputs (the star):**

| Setting | Meaning | Typical value |
|---|---|---|
| `Teff` | Effective temperature: how hot the star looks from outside | 2500–8000 K |
| `logg` | Surface gravity, log10 of g in cm/s² (low = giant, high = dwarf) | −0.5 (supergiant) … 5 (dwarf) |
| `M_H` | Overall metallicity [M/H]: metals relative to the Sun, in dex | 0.0 = solar |
| `alpha_M`, `C_M`, `O_M` | Extra changes for α-elements, carbon, and (optionally) oxygen | 0.0 |
| `vmicro` | Microturbulence: small-scale gas motions that widen spectral lines | 1–2 km/s |
| `C12_C13`, `O16_O18` | Isotope ratios, which matter for molecular bands | 89, 500 (solar) |
| `mass_msun` | Stellar mass; only used for spherical (giant) models | 1.0 |

**Run settings** (usually left at their defaults): `alpha_mlt` (convection strength, 1.5), `geometry` (`"auto"`),
`n_layers` (72 depth points), `resolving_power` (20,000), `use_gpu`, and `output_dir` (where the files go).

**Outputs** (named automatically from the settings, e.g. `example_t4000_g+1.00_m-0.50_..._R20000`):

- `<name>.atm`: the model in ATLAS9 format, on the 72 (or 144) internal depth points.
- `<name>.mod`: the model in MARCS format, on the 56 standard MARCS depth points (`log τ_Ross` from −5 to +2).
- `<name>.log`: everything printed during the run, including the convergence history.
- `<name>_diagnostics.pdf` (optional): 13 pages of plots of the structure, energy flow, chemistry, opacities,
  emergent spectrum and convergence.

Each file header says whether the model **CONVERGED** and how accurate it is (largest flux error and largest
energy-balance error, in %).

---

## A few words first

- **Optical depth (τ)** measures how opaque the gas is, counted from the top down. Around τ ≈ 1 you are roughly at
  the "visible surface". SPHERA uses the *Rosseland* optical depth `τ_Ross` (a particular average over all
  wavelengths) as its depth scale: the model is described at fixed values of `log τ_Ross`, from −6.875 (very thin
  top layers) to +2 (deep, opaque layers).
- **Opacity** is how strongly the gas absorbs or scatters light at each wavelength. It depends on temperature,
  pressure and composition, and it is what makes model atmospheres hard: millions of atomic and molecular lines
  contribute.
- **Opacity sampling (OS)**: instead of resolving every line, SPHERA evaluates the opacity on a dense but fixed
  wavelength grid (about 120,000 wavelengths at the default resolving power R = 20,000), which represents all the
  lines statistically.
- **Spherical vs. plane-parallel**: in giants the atmosphere is thick compared with the star's radius, so its
  curvature matters (spherical model). In dwarfs it is a thin skin, and treating it as flat layers is accurate
  (plane-parallel model). SPHERA chooses automatically (see "Two geometries" below).

---

## The big picture

```text
  star parameters
        │
        ▼
  1. composition ──► 2. wavelength grid ──► 3. opacity tables (atoms, molecules, continuum)
        │
        ▼
  4. starting guess for the temperature T(τ)
        │
        ▼
  ┌─────────────────────────────── repeat until converged ────────────────────────────────┐
  │ 5. pressure & density from hydrostatic equilibrium (+ gas chemistry in every layer)   │
  │ 6. opacity in every layer and at every wavelength                                     │
  │ 7. radiative transfer: how much light flows through each layer                        │
  │ 8. convection: how much energy rising and sinking gas carries                         │
  │ 9. energy-balance check, then correct the temperature of every layer                  │
  └───────────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
  10. write .atm, .mod, .log (and the diagnostic PDF)
```

---

## Step by step

### 1. Chemical composition (`sphera/abundances.py`)

SPHERA starts from the solar abundances of Grevesse, Asplund & Sauval (2007) and scales them: all metals by
`[M/H]`, the α-elements (O, Ne, Mg, Si, S, Ar, Ca, Ti) by an extra `[α/M]`, carbon by `[C/M]`, and oxygen either
together with the α-elements or by its own `[O/M]`. It also stores the isotope ratios (¹²C/¹³C, ¹⁶O/¹⁸O and the five
Ti isotopes), which change the shape of molecular bands.

### 2. Wavelength grid (`sphera/radiative_transfer.py`)

The star's light is followed on a grid of wavelengths from the ultraviolet to the far infrared: from 91 nm
(130 nm for stars cooler than 3500 K) to 50,000 nm, evenly spaced in log wavelength at resolving power
R = 20,000 by default. A lower R (e.g. 10,000) runs faster.

### 3. Opacity tables (`sphera/atomic_opacity.py`, `sphera/exomol_opacity.py`, `sphera/continuum.py`)

Before solving anything, SPHERA prepares the absorption of the gas, because it is needed over and over again:

- **Atomic lines**: about 1.2 million lines from Robert Kurucz's `gfall` list, each with a realistic line shape
  (thermal motion plus pressure and collisional broadening). They are tabulated on a grid of temperatures and
  pressures; only the grid cells a model actually needs are computed, and they are saved to disk for later runs.
  Hydrogen lines and the strong Na and K resonance lines get special, more detailed treatments.
- **Molecular lines**: 18 molecules by default (H₂O, TiO, VO, ZrO, CO, OH, CN, CH, NH, SiO, SiH, MgH, CaH, FeH,
  C₂, C₃, HCN, C₂H₂; 13 more on request) from the ExoMol database, downloaded once and cached. They matter most in
  cool stars.
- **Continuum**: smooth absorption that does not come from individual lines, such as the H⁻ ion (the main source
  in Sun-like stars), ionization of hydrogen and metals, collisions between H₂ molecules, and scattering of light by
  atoms, molecules and free electrons: 41 tabulated processes plus a few analytical ones.

The first run downloads the data (line lists, molecular data, physics tables); after that, SPHERA works offline.

### 4. Starting guess (`sphera/solver.py`)

SPHERA needs a first guess for temperature versus depth. It uses the classical "gray atmosphere" formula (as if the
opacity were the same at all wavelengths), corrected for the curvature of the atmosphere in spherical models, and
then adjusts the deeper layers where convection must carry part of the energy. This guess is rough; the next steps
refine it.

### 5. Pressure, density and gas chemistry (`sphera/convection_hse.py`, `sphera/eos_chemistry.py`)

For the current temperatures, SPHERA works down from the top layer to find the pressure in each layer: every layer
has to carry the weight of all the gas above it (minus the small push of the escaping light, the radiation
pressure). Spherical models also find the radius of every layer, with gravity weakening outwards; the radius where
`τ_Ross = 1` follows from the mass and the surface gravity.

In every layer it also solves the **gas chemistry** (the equation of state): how the atoms are split between
neutral atoms, ions, negative ions and 60 kinds of molecules, how many free electrons there are, and how dense the
gas is. These numbers decide how much each species absorbs, so they feed straight into the opacities.

### 6. Opacity in every layer (`sphera/solver.py`, CPU or GPU kernels)

With temperature, pressure and chemistry known, SPHERA looks up and adds together the atomic, molecular and
continuum absorption in every layer and at every wavelength. This is the heaviest number crunching of the whole
program, so it runs in parallel on all CPU cores (with Numba) or on an NVIDIA GPU (with CuPy).

### 7. Radiative transfer (`sphera/radiative_transfer.py`)

Now SPHERA follows the light. For every wavelength it solves how radiation travels through the layers along a set
of directions (rays), including light that is scattered rather than absorbed. The result is how much radiation each
layer receives, how much energy the light carries outwards (the radiative flux), and the spectrum that leaves the
star.

### 8. Convection (`sphera/convection_hse.py`)

In the deeper layers light alone cannot carry all the energy, and the gas starts to churn: hot bubbles rise and
cool ones sink. SPHERA estimates this convective energy transport with mixing-length theory (the same version as the
MARCS models; a mixing length of 1.5 pressure scale heights by default, or a value calibrated on 3D simulations with
`alpha_mlt="magic2015"`).

### 9. Check the energy balance and correct the temperatures (`sphera/solver.py`)

This is the heart of the program. SPHERA checks every layer:

- **Upper, transparent layers** (`τ_Ross ≤ 0.025`): does each layer absorb exactly as much energy from the light as
  it emits? If it absorbs more it is too cold; if it emits more it is too hot.
- **Deeper layers**: is the total energy flow (radiation + convection) exactly what the star must emit, σ·Teff⁴?
  In spherical models the same luminosity must pass through every shell (so the flux falls off with radius); in
  plane-parallel models the flux itself must be the same in every layer.

From the mismatches it works out how much to raise or lower the temperature of every layer at once (a Newton-type
correction that takes into account how each layer's temperature affects all the others), applies a carefully
limited step, and goes back to step 5.

To save time the loop runs in **two stages**: first with every 4th wavelength (a quick, rough structure), then with
all wavelengths (the final, accurate structure). The model counts as **converged** when the energy-flow error is
below 0.5 %, the energy-balance error of the upper layers is below 1.5 %, and the next temperature correction would
be smaller than 0.5 K. A typical model needs 20–40 iterations.

### 10. Write the results (`sphera/atlas9_io.py`, `sphera/marcs_io.py`, `sphera_plots.py`)

The converged structure is written as an ATLAS9 `.atm` file (on SPHERA's own depth points) and a MARCS `.mod` file
(interpolated to the 56 standard MARCS depths, with the gas chemistry recomputed there). Both files are read back and
checked before the run ends. Optionally, a 13-page diagnostic PDF shows the structure, the energy flow, the
chemistry, the opacities, the emergent spectrum and the convergence history.

---

## Two geometries: spherical and plane-parallel

SPHERA picks the geometry from the surface gravity (`geometry="auto"`):

| | Spherical (`log g < 4.0`, giants) | Plane-parallel (`log g ≥ 4.0`, dwarfs) |
|---|---|---|
| Shape | Concentric shells with real radii | Flat, stacked layers |
| Gravity | Weakens outwards (GM/r²) | Constant (10^logg) |
| Energy check | Same luminosity through every shell | Same flux through every layer |
| Light rays | Rays through the deep layers plus rays that only graze the outer shells | 12 fixed directions, the same in every layer |
| Stellar mass | Needed (`mass_msun`) | Not used |
| MARCS header | Mass and radius of the star | "No mass for plane-parallel models", 1 cm radius |

You can force either one with `geometry="spherical"` or `geometry="plane-parallel"`. For a dwarf both give almost
the same result (a few K difference for a 5000 K, log g 4.5 star); for a giant only the spherical model is
realistic.

---

## How long does it take?

- **With a GPU and its caches in place**, one model takes about one to two minutes.
- **The first model with new settings** (composition, resolving power, molecule list) can take several minutes
  longer while its opacity tables are built or loaded; later models reuse them.
- **The very first run** downloads the data, and **the first run after any change to the code** recompiles the fast
  kernels (a few minutes, once).
- **Without Numba** (for example in a Python environment that has only numpy and scipy) everything falls back to
  slow, single-threaded Python and a model can take hours. SPHERA prints `numba not installed` at the start when this
  happens.
- For grids, `example_grid.py` keeps the opacity tables between models, so each additional model is fast.

---

## Where things are stored

- **Input data and caches** always live in the SPHERA folder (the folder with `sphera.py`): the Kurucz line list
  `gfall08oct17.dat`, `exomol_data/` (molecules), `physics_data/` (continuum, partition functions, line-shape
  tables), `atomic_cache/` (computed atomic line cells) and `.numba_cache/` (compiled kernels). They are created and
  filled automatically.
- **Computed models** go to `output_dir`, set at the top of `example.py` and `example_grid.py`: `None` means the
  SPHERA folder, a relative path such as `"output_models"` is a subfolder of it, and an absolute path is used as it
  is. The folder is created if needed.

---

## How to run it

| Script | What it does |
|---|---|
| `example.py` | Computes one model. Edit the parameters in the file and run `python example.py`. |
| `example_grid.py` | Computes a grid: give (minimum, maximum, step) for each parameter. Models that already exist are skipped, so an interrupted grid can be resumed. |
| `batch_compare_models.py` | Recomputes a set of MARCS models from `original/` and makes comparison PDFs. |
| `python sphera.py` | Runs one fixed demonstration model (2500 K, log g −0.5). |
| Your own script | `from sphera import calculate_model_atmosphere` (see the README for all options). |

Set `use_gpu = True` to use an NVIDIA GPU (needs CuPy), and `cpu_cores` to limit the number of CPU threads.
