"""Example script showing how to run a parameter grid with SPHERA."""

from itertools import product
import os
import sys

WORK_DIR = r"c:\work\model_atmospheres"
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

# Set CPU thread/core count BEFORE importing sphera/numba (e.g. 4 or 8; None = all cores)
cpu_cores = 8
if cpu_cores is not None:
    os.environ["NUMBA_NUM_THREADS"] = str(int(cpu_cores))
    os.environ["OMP_NUM_THREADS"] = str(int(cpu_cores))
    os.environ["MKL_NUM_THREADS"] = str(int(cpu_cores))

from sphera import calculate_model_atmosphere  # noqa: E402
from sphera_plots import save_detailed_model_pdf  # noqa: E402


def main() -> None:
    """Configure input parameter lists and run a stellar model atmosphere grid."""
    # Grid parameters (each must be a list/iterable, even for a single value)
    teff_list = [4000.0]       # Effective temperature [K]
    logg_list = [1.0]              # Surface gravity log10(g [cm/s^2])
    m_h_list = [0.0]           # Overall metallicity [M/H] [dex]
    alpha_m_list = [0.0]           # Alpha-element enhancement [alpha/M] [dex]
    c_m_list = [0.0]               # Carbon abundance offset [C/M] [dex]
    o_m_list = [None]              # Optional oxygen [O/M] [dex] (None = follows [alpha/M])

    # Fixed run settings
    vmicro = 2.0                   # Microturbulent velocity [km/s]
    alpha_mlt = 1.5                # Mixing-length parameter: float (1.5 = MARCS) or "magic2015" (3D-calibrated) or "magic2015_ds" (3D Stagger-grid entropy-jump (Δs) calibration)
    mass_msun = 1.0                # Stellar mass [Msun] (used for spherical extension)
    c12_c13 = 10.0                 # Carbon isotopic ratio 12C/13C (89.0 = solar; ~4-20 in evolved giants)
    o16_o18 = 500.0                # Oxygen isotopic ratio 16O/18O (500.0 = solar)
    resolving_power = 20000.0      # Opacity-sampling spectral resolution (10000.0 for faster runs)
    n_layers = 72                  # Depth layers in tau_Ross [-6.875, +2.0]: 72 (standard) or 144 (2x finer)
    use_gpu = True                 # Set False for CPU-only mode (uses cpu_cores threads)
    make_detailed_plots = True     # Save a multi-page diagnostic PDF per model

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

    grid = list(product(teff_list, logg_list, m_h_list, alpha_m_list, c_m_list, o_m_list))
    total = len(grid)

    for idx, (teff, logg, m_h, alpha_m, c_m, o_m) in enumerate(grid, start=1):
        om_tag = "" if o_m is None else f"_om{o_m:+.2f}"
        n_tag = "" if int(n_layers) == 72 else f"_n{int(n_layers)}"
        stem = (
            f"example_t{teff:.0f}_g{logg:+.2f}_m{m_h:+.2f}_"
            f"am{alpha_m:+.2f}_cm{c_m:+.2f}{om_tag}_vm{vmicro:.2f}{n_tag}"
        )
        output_atm = os.path.join(WORK_DIR, f"{stem}.atm")
        output_mod = os.path.join(WORK_DIR, f"{stem}.mod")
        output_log = os.path.join(WORK_DIR, f"{stem}.log")
        output_pdf = os.path.join(WORK_DIR, f"{stem}_diagnostics.pdf")
        
        print(f"[SPHERA] ({idx}/{total}) Running {stem} ...")

        model = calculate_model_atmosphere(
            Teff=teff,
            logg=logg,
            M_H=m_h,
            alpha_M=alpha_m,
            C_M=c_m,
            O_M=o_m,
            vmicro=vmicro,
            molecules=molecules,
            output_path=output_atm,
            marcs_output_path=output_mod,
            work_dir=WORK_DIR,
            mass_msun=mass_msun,
            resolving_power=resolving_power,
            use_gpu=use_gpu,
            log_path=output_log,
            C12_C13=c12_c13,
            O16_O18=o16_o18,
            alpha_mlt=alpha_mlt,
            n_layers=n_layers,
        )

        if make_detailed_plots:
            save_detailed_model_pdf(model, output_pdf)
            print(f"[SPHERA] ({idx}/{total}) Saved detailed diagnostic PDF: {output_pdf}")

        status = "CONVERGED" if model.converged else "NOT CONVERGED"
        print(
            f"[SPHERA] ({idx}/{total}) {status} after {model.n_iterations} iterations | "
            f"max|flux|={model.max_flux_err_pct:.2f}%, max|div|={model.max_div_err_pct:.2f}%"
        )


if __name__ == "__main__":
    main()