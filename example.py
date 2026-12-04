"""Example script showing how to run SPHERA from a separate Python file."""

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

from sphera import calculate_model_atmosphere


def main() -> None:
    """Configure input parameters and run a single stellar model atmosphere."""
    # Stellar & atmospheric parameters (all lowercase variables; M_H/C_M are only uppercase in the API signature)
    teff = 2500.0              # Effective temperature [K]
    logg = 5.5                 # Surface gravity log10(g [cm/s^2])
    m_h = 0.0                  # Overall metallicity [M/H] [dex]
    alpha_m = 0.0              # Alpha-element enhancement [alpha/M] [dex]
    c_m = 0.0                  # Carbon abundance offset [C/M] [dex]
    o_m = None                 # Optional oxygen [O/M] [dex] (None = follows [alpha/M]; float overrides O relative to [M/H])
    vmicro = 2.0               # Microturbulent velocity [km/s]
    mass_msun = 1.0            # Stellar mass [Msun] (used for spherical extension)
    resolving_power = 20000.0  # Opacity-sampling spectral resolution (10000.0 for faster runs)
    use_gpu = True             # Set False for CPU-only mode (uses cpu_cores threads)

    if not use_gpu:
        try:
            import numba
            if cpu_cores is not None:
                numba.set_num_threads(min(int(cpu_cores), numba.config.NUMBA_NUM_THREADS))
            print(f"[SPHERA] CPU mode active with {numba.get_num_threads()} Numba threads")
        except ImportError:
            pass

    molecules = [
        "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
        "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2",
    ]

    # Output filenames (saved inside WORK_DIR if relative, or anywhere if absolute)
    om_tag = "" if o_m is None else f"_om{o_m:+.2f}"
    stem = f"example_t{teff:.0f}_g{logg:+.2f}_m{m_h:+.2f}_am{alpha_m:+.2f}_cm{c_m:+.2f}{om_tag}_vm{vmicro:.2f}"
    output_atm = os.path.join(WORK_DIR, f"{stem}.atm")
    output_mod = os.path.join(WORK_DIR, f"{stem}.mod")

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
    )

    status = "CONVERGED" if model.converged else "NOT CONVERGED"
    print(
        f"[SPHERA] {status} after {model.n_iterations} iterations | "
        f"max|flux|={model.max_flux_err_pct:.2f}%, max|div|={model.max_div_err_pct:.2f}%"
    )


if __name__ == "__main__":
    main()
