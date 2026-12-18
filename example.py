"""Example script: compute a single SPHERA model atmosphere.

Output files are named automatically (see ``sphera.default_output_stem``) and written to ``output_dir``:
``<stem>.atm``, ``<stem>.mod``, ``<stem>.log`` and, with ``make_detailed_plots``, ``<stem>_diagnostics.pdf``.
Input data and caches are always taken from the SPHERA folder (where this script and sphera.py are).
For a grid of models use example_grid.py.
"""

import os
import sys

# Where the calculated models are stored. None = the SPHERA folder (where sphera.py is); a relative path is taken
# relative to that folder (e.g. "output_models"); an absolute path is used as is (e.g. r"d:\models\sun").
# The folder is created if it does not exist.
output_dir = "output_models"

SPHERA_DIR = os.path.dirname(os.path.abspath(__file__))  # folder of this script (and of sphera.py)
if SPHERA_DIR not in sys.path:
    sys.path.insert(0, SPHERA_DIR)

# Set CPU thread/core count BEFORE importing sphera/numba (e.g. 4 or 8; None = all cores)
cpu_cores = 8
if cpu_cores is not None:
    os.environ["NUMBA_NUM_THREADS"] = str(int(cpu_cores))
    os.environ["OMP_NUM_THREADS"] = str(int(cpu_cores))
    os.environ["MKL_NUM_THREADS"] = str(int(cpu_cores))

from sphera import calculate_model_atmosphere  # noqa: E402


def main() -> None:
    """Configure the stellar parameters and compute one model atmosphere."""
    # Stellar parameters
    teff = 5777                  # Effective temperature [K]
    logg = 4.436                    # Surface gravity log10(g [cm/s^2])
    m_h = 0.0                    # Overall metallicity [M/H] [dex]
    alpha_m = 0.0                  # Alpha-element enhancement [alpha/M] [dex]
    c_m = 0.0                      # Carbon abundance offset [C/M] [dex]
    o_m = None                     # Optional oxygen [O/M] [dex] (None = follows [alpha/M])

    # Solar reference abundances; [M/H], [alpha/M], [C/M] and [O/M] are applied relative to this table:
    #   "ag89"   Anders & Grevesse (1989)                    "agss09" Asplund, Grevesse, Sauval & Scott (2009)
    #   "gs98"   Grevesse & Sauval (1998)                    "l09"    Lodders, Palme & Gail (2009)
    #   "l03"    Lodders (2003)                              "aag21"  Asplund, Amarsi & Grevesse (2021)
    #   "ags05"  Asplund, Grevesse & Sauval (2005)           "mb22"   Magg et al. (2022)
    #   "gas07"  Grevesse, Asplund & Sauval (2007) (MARCS)   "blp25"  Bergemann, Lodders & Palme (2025)
    solar_abundances = "gas07"     # default: GAS07, the composition of the MARCS 2008 grid

    # Fixed run settings
    vmicro = 2.0                   # Microturbulent velocity [km/s]
    alpha_mlt = 1.5                # Mixing-length parameter: float (1.5 = MARCS) or "magic2015" (3D-calibrated) or "magic2015_ds" (3D Stagger-grid entropy-jump (Δs) calibration)
    mass_msun = 1.0                # Stellar mass [Msun] (used for spherical models only)
    geometry = "auto"              # "auto" (plane-parallel for log g >= 4.0, spherical below), "spherical" or "plane-parallel"
    c12_c13 = 89                 # Carbon isotopic ratio 12C/13C (89.0 = solar; ~4-20 in evolved giants)
    o16_o18 = 500.0                # Oxygen isotopic ratio 16O/18O (500.0 = solar)
    resolving_power = 20000.0      # Opacity-sampling spectral resolution (10000.0 for faster runs)
    n_layers = 72                  # Depth layers in tau_Ross [-6.875, +2.0]: 72 (standard) or 144 (2x finer)
    use_gpu = True                 # Set False for CPU-only mode (uses cpu_cores threads)
    make_detailed_plots = True     # Save a multi-page diagnostic PDF

    # Available ExoMol molecules (31 total):
    #   Default 18: "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
    #               "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2"
    #   Additional 13 on demand:
    #               "CH4", "NH3", "CO2", "H2S", "AlO", "CrH", "TiH", "NaH",
    #               "SH", "CS", "HF", "HCl", "CaOH"
    molecules = [
        "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
        "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2",
    ]

    print(f"[SPHERA] Running Teff={teff:.0f} K, logg={logg:+.2f}, [M/H]={m_h:+.2f} ...")
    model = calculate_model_atmosphere(
        Teff=teff,
        logg=logg,
        M_H=m_h,
        alpha_M=alpha_m,
        C_M=c_m,
        O_M=o_m,
        vmicro=vmicro,
        molecules=molecules,
        output_dir=output_dir,
        mass_msun=mass_msun,
        resolving_power=resolving_power,
        use_gpu=use_gpu,
        C12_C13=c12_c13,
        O16_O18=o16_o18,
        alpha_mlt=alpha_mlt,
        n_layers=n_layers,
        geometry=geometry,
        solar_abundances=solar_abundances,
        diagnostics_pdf=make_detailed_plots,
    )

    status = "CONVERGED" if model.converged else "NOT CONVERGED"
    print(
        f"[SPHERA] {status} after {model.n_iterations} iterations | "
        f"max|flux|={model.max_flux_err_pct:.2f}%, max|div|={model.max_div_err_pct:.2f}%"
    )


if __name__ == "__main__":
    main()
