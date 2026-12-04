# SPHERA Overview: What the Program Does, Step by Step

## What SPHERA does

SPHERA builds a model of a star's outer layers, the atmosphere that produces its spectrum. You give it Teff, log g, [M/H], [alpha/M], [C/M] and optionally [O/M]. It returns temperature, pressure and density at 72 depth points (also written as a 56-point MARCS file). It does this by adjusting the temperature structure until two conditions hold:

1. Each layer is **in hydrostatic balance**: the gas pressure holds the layers above it up against gravity.
2. **Energy is conserved**: the total energy flux through every layer equals σT_eff⁴.

## In order of execution

**1. Chemical composition** (`abundances.py`)
It starts from solar abundances (Grevesse et al. 2007) and shifts them by [M/H]. Alpha elements get an extra [alpha/M], carbon gets [C/M], and oxygen can be set independently with [O/M] (oxygen stays an alpha element; `[O/alpha] = [O/M] - [alpha/M]`).

**2. Wavelength grid** (`radiative_transfer.py`)
The spectrum is sampled at about 120,000 log-spaced wavelengths from 91 or 130 nm out to 50,000 nm. This is "opacity sampling".

**3. Equation of state** (`eos_chemistry.py`)
For any temperature T and gas pressure P, it works out what the gas is made of. It solves these together:
- **Saha ionization**: n(i+1)·n_e / n(i) = [2U(i+1)/U(i)]·(2πm_e kT/h²)^(3/2)·e^(−χ/kT)
- **Molecular equilibrium**: for example p(CO) = K_p(T)·p(C)·p(O)
- **Conservation of each element** across atoms, ions and molecules
- **Charge neutrality**
- **Ideal gas law**: P = nkT

These equations are solved iteratively (Newton–Raphson). The result is the density, electron pressure and the abundance of every species.

**4. Opacity tables** (`atomic_opacity.py`, `exomol_opacity.py`)
It precomputes how strongly the gas absorbs at each wavelength:
- Atomic lines (Kurucz list), with Voigt line shapes.
- Hydrogen lines (Stehlé–Hutcheon), which are broadened by electric fields.
- Molecular lines (ExoMol), such as H₂O, TiO and CO.

**5. Continuum opacity** (`continuum.py`, `modern_physics_data.py`)
This is the smooth part of the opacity: H⁻ and H bound-free and free-free absorption, collision-induced absorption, and Rayleigh and Thomson scattering. The total is κ_λ (absorption) plus σ_λ (scattering).

**6. Starting guess** (`solver.py`)
It uses a gray atmosphere: T⁴ = ¾T_eff⁴(τ + q(τ)), with the Hopf function q. Convection is then added with a first-pass limiter.

**7. Hydrostatic equilibrium** (`convection_hse.py`)
Going down through the 72 layers, which are spaced evenly in log τ_Ross, it integrates, in essence:
- dP/dτ = (g − g_rad)/χ_Ross, with g = GM/r²
- dr/dτ = −1/(ρχ_Ross)

The radius is anchored so that r = R₁ at τ_Ross = 1. χ_Ross is the Rosseland mean opacity, a weighted average of the opacity over all wavelengths.

**8. Convection** (`convection_hse.py`)
Where the temperature gradient exceeds the adiabatic one, it applies mixing-length theory (Henyey et al. 1965, α = 1.5). This gives the convective flux F_conv that carries part of the energy.

**9. Radiative transfer** (`radiative_transfer.py`)
At every wavelength it solves the transfer equation along many rays through the spherical shells (Feautrier method). Scattering is handled by Accelerated Lambda Iteration, with source function S = (1−ε)J + εB. The output is the mean intensity J, the flux H, and the radiative flux and heating at each depth.

**10. Correcting the temperature** (`solver.py`)
Two mismatches are measured:
- In the thin outer layers, heating should equal cooling: ∫κ(J−B)dλ = 0.
- In the deep layers, F_rad + F_conv = σT_eff⁴ (scaled by (R₁/r)² for spherical geometry).

A linearized (Newton-like) 72×72 system gives the temperature correction. It is damped (Levenberg–Marquardt) and steps that make things worse are rejected.

**11. Iteration in two stages**
Steps 3 and 5–10 repeat until the flux and divergence errors are small. Stage 1 uses every 4th wavelength, which is fast. Stage 2 uses all wavelengths for the final accuracy. The code reports whether the model converged and to what accuracy.

**12. Output** (`atlas9_io.py`, `marcs_io.py`)
It writes the ATLAS9 `.atm` file and the MARCS `.mod` file, with the convergence accuracy in the header.

The same steps run in GPU mode (CUDA) and in CPU mode (multi-core Numba). In the GPU/CPU parity test the relative differences were about 1e−14.
