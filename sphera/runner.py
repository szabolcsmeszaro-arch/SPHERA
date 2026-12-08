"""SPHERA: 1D Spherical Opacity-Sampling Stellar Model Atmosphere Program.

Provides ``calculate_model_atmosphere`` and the standalone ``main()`` runner.
Atomic line opacities are read from gfall08oct17.dat; molecular opacities are
automatically downloaded from the ExoMol database if not present locally.
"""

import io
import os
import sys
import time
from typing import Dict, List, Optional, Union

if __package__ in (None, ""):
    _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from sphera.abundances import SOLAR_C12_C13, SOLAR_O16_O18, build_abundances
from sphera.atomic_opacity import AtomicOpacityTable, ensure_gfall_file, load_gfall_lines
from sphera.atlas9_io import parse_and_validate_atlas9, write_atlas9_model
from sphera.convection_hse import ALPHA_MLT
from sphera.eos_chemistry import EOSSolver
from sphera.exomol_opacity import load_molecular_opacities
from sphera.marcs_io import parse_and_validate_marcs, write_marcs_model
from sphera.radiative_transfer import build_wavelength_grid
from sphera.solver import AtmosphereModel, solve_model_atmosphere


class _TeeStream(io.TextIOBase):
    """Mirror writes to both the primary terminal stream and a log file."""

    def __init__(self, primary: io.TextIOBase, log_file: io.TextIOBase) -> None:
        super().__init__()
        self._primary = primary
        self._log_file = log_file

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._primary.write(s)
        self._log_file.write(s)
        self._log_file.flush()
        return len(s)

    def flush(self) -> None:
        self._primary.flush()
        self._log_file.flush()


def calculate_model_atmosphere(
    Teff: float,
    logg: float,
    M_H: float,
    alpha_M: float,
    C_M: float,
    vmicro: float,
    molecules: List[str],
    output_path: Optional[str] = None,
    marcs_output_path: Optional[str] = None,
    work_dir: Optional[str] = None,
    mass_msun: float = 1.0,
    resolving_power: float = 20000.0,
    use_gpu: bool = True,
    O_M: Optional[float] = None,
    log_path: Optional[str] = None,
    C12_C13: float = SOLAR_C12_C13,
    O16_O18: float = SOLAR_O16_O18,
    ti_isotopes: Optional[Dict[int, float]] = None,
    include_isotopologues: bool = True,
    alpha_mlt: Union[float, str] = ALPHA_MLT,
    pressure_broadening: bool = True,
    n_layers: int = 72,
) -> AtmosphereModel:
    """Compute a 1D spherical LTE opacity-sampling stellar model atmosphere."""
    t_total_start = time.perf_counter()
    if work_dir is None:
        work_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    resolved_atm: Optional[str] = None
    if output_path is not None:
        resolved_atm = output_path if os.path.isabs(output_path) else os.path.join(work_dir, output_path)

    resolved_mod: Optional[str] = None
    if marcs_output_path is not None:
        resolved_mod = (
            marcs_output_path if os.path.isabs(marcs_output_path) else os.path.join(work_dir, marcs_output_path)
        )
    elif resolved_atm is not None:
        resolved_mod = os.path.splitext(resolved_atm)[0] + ".mod"

    if log_path is None:
        base_out = resolved_atm or resolved_mod
        if base_out is not None:
            log_path = os.path.splitext(base_out)[0] + ".log"

    resolved_log: Optional[str] = None
    if log_path is not None:
        resolved_log = log_path if os.path.isabs(log_path) else os.path.join(work_dir, log_path)
        os.makedirs(os.path.dirname(os.path.abspath(resolved_log)), exist_ok=True)

    orig_stdout = sys.stdout
    log_fh = open(resolved_log, "w", encoding="utf-8") if resolved_log is not None else None
    if log_fh is not None:
        sys.stdout = _TeeStream(orig_stdout, log_fh)

    try:
        gfall_path = os.path.join(work_dir, "gfall08oct17.dat")
        ensure_gfall_file(gfall_path)

        abund = build_abundances(
            m_h=M_H,
            alpha_m=alpha_M,
            c_m=C_M,
            o_m=O_M,
            c12_c13=C12_C13,
            o16_o18=O16_O18,
            ti_isotopes=ti_isotopes,
        )
        print("=" * 72)
        print(f"SPHERA | 1D Spherical OS Stellar Atmosphere | Teff={Teff:.0f} K, logg={logg:.2f}, N_layers={int(n_layers)}")
        print(
            f"  [M/H]={M_H:+.2f}, [alpha/M]={alpha_M:+.2f}, [C/M]={C_M:+.2f}, "
            f"[O/M]={abund.o_m:+.2f} ([O/alpha]={abund.o_alpha:+.2f}), vmicro={vmicro:.2f} km/s"
        )
        print(f"  Molecules ({len(molecules)}): {', '.join(molecules)}")
        print("=" * 72)
        print(
            f"[Abund] X={abund.x_mass:.4f}, Y={abund.y_mass:.4f}, Z={abund.z_mass:.5f}, "
            f"C/O={abund.c_to_o:.3f}, 12C/13C={abund.c12_c13:g}, 16O/18O={abund.o16_o18:g}"
        )

        # MARCS Section 5.2 wavelength range: 130 nm - 50,000 nm for cool stars
        wl_min_nm = 91.0 if Teff > 3500.0 else 130.0
        wl_nm, _ = build_wavelength_grid(wl_min_nm=wl_min_nm, wl_max_nm=50000.0, resolving_power=resolving_power)
        print(f"[Grid] OS wavelength grid: {wl_nm[0]:.1f} - {wl_nm[-1]:.1f} nm ({len(wl_nm):,} pts, R={resolving_power:.0f})")

        # Load / pre-tabulate Kurucz atomic line opacities
        eos = EOSSolver(abund)
        gfall_data = load_gfall_lines(gfall_path)
        atomic_table = AtomicOpacityTable.build(gfall_data, wl_nm, eos, abund, vmicro_kms=vmicro)

        # Load / download ExoMol molecular opacities (including 13C, 18O, and Ti isotopologues)
        mol_tables = load_molecular_opacities(
            molecules,
            work_dir,
            wl_nm,
            vmicro_kms=vmicro,
            c12_c13=abund.c12_c13,
            o16_o18=abund.o16_o18,
            ti_isotopes=abund.ti_isotopes,
            include_isotopologues=include_isotopologues,
            pressure_broadening=pressure_broadening,
        )

        # Solve coupled spherical atmosphere
        model = solve_model_atmosphere(
            Teff=Teff,
            logg=logg,
            abund=abund,
            vmicro_kms=vmicro,
            molecules=molecules,
            wl_full_nm=wl_nm,
            atomic_table=atomic_table,
            mol_tables=mol_tables,
            mass_msun=mass_msun,
            use_gpu=use_gpu,
            alpha_mlt=alpha_mlt,
            n_layers=n_layers,
        )

        if resolved_atm is not None:
            os.makedirs(os.path.dirname(os.path.abspath(resolved_atm)), exist_ok=True)
            write_atlas9_model(model, resolved_atm)
            parse_and_validate_atlas9(resolved_atm, expected_layers=len(model.T))
            print(f"[Output] Validated ATLAS9 model written to: {resolved_atm}")

        if resolved_mod is not None:
            os.makedirs(os.path.dirname(os.path.abspath(resolved_mod)), exist_ok=True)
            write_marcs_model(model, resolved_mod)
            parse_and_validate_marcs(resolved_mod)
            print(f"[Output] Validated MARCS model written to: {resolved_mod}")

        status_str = "CONVERGED" if model.converged else "NOT CONVERGED"
        print(
            f"[Status] {status_str} | accuracy: max|flux|={model.max_flux_err_pct:.2f}%, "
            f"max|div|={model.max_div_err_pct:.2f}% ({model.n_iterations} iters)"
        )
        total_elapsed = time.perf_counter() - t_total_start
        print(f"[Timing] Total calculation time: {total_elapsed:.2f}s ({int(total_elapsed // 60)}m {total_elapsed % 60:.1f}s)")
        if resolved_log is not None:
            print(f"[Output] Screen log written to: {resolved_log}")
        return model
    finally:
        sys.stdout = orig_stdout
        if log_fh is not None:
            log_fh.close()


def main() -> None:
    """Set stellar parameters and molecular species directly here (no CLI)."""
    Teff = 2500.0   # Effective temperature [K] (supports < 3000 K)
    logg = -0.5     # Surface gravity log10(g [cm/s^2]) (supports < 0)
    M_H = 0.0       # Overall metallicity [M/H] [dex]
    alpha_M = 0.0   # Alpha-element enhancement [alpha/M] [dex]
    C_M = 0.0       # Carbon abundance offset [C/M] [dex]
    O_M = None      # Optional oxygen [O/M] [dex] (None = follows [alpha/M])
    C12_C13 = SOLAR_C12_C13  # 12C/13C isotopic number ratio (89.0 = solar)
    O16_O18 = SOLAR_O16_O18  # 16O/18O isotopic number ratio (500.0 = solar)
    vmicro = 2.0    # Microturbulent velocity [km/s]
    alpha_mlt = ALPHA_MLT  # Mixing-length parameter: float (e.g. 1.5) or "magic2015" (3D-calibrated)
    n_layers = 72          # Depth layers in tau_Ross [-6.875, +2.0]: 72 (standard) or 144 (2x finer)
    use_gpu = True         # Use GPU if available (requires CUDA/CuPy)

    molecules = [
        "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
        "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2",
    ]

    om_tag = "" if O_M is None else f"_om{O_M:.2f}"
    output_file = f"model_t{Teff:.0f}_g{logg:.2f}_m{M_H:.2f}_am{alpha_M:.2f}_cm{C_M:.2f}{om_tag}_vm{vmicro:.2f}.atm"
    marcs_output_file = f"model_t{Teff:.0f}_g{logg:.2f}_m{M_H:.2f}_am{alpha_M:.2f}_cm{C_M:.2f}{om_tag}_vm{vmicro:.2f}.mod"

    calculate_model_atmosphere(
        Teff=Teff,
        logg=logg,
        M_H=M_H,
        alpha_M=alpha_M,
        C_M=C_M,
        O_M=O_M,
        vmicro=vmicro,
        molecules=molecules,
        output_path=output_file,
        marcs_output_path=marcs_output_file,
        use_gpu=use_gpu,
        C12_C13=C12_C13,
        O16_O18=O16_O18,
        alpha_mlt=alpha_mlt,
        n_layers=n_layers,
    )


if __name__ == "__main__":
    main()
    