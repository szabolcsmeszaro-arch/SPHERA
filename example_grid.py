"""Example script: compute a grid of SPHERA model atmospheres.

Set (minimum, maximum, step) for each stellar parameter below; every combination is computed. Output files are
named automatically (see ``sphera.default_output_stem``) and written to ``output_dir``; input data and caches are
always taken from the SPHERA folder (where this script and sphera.py are).

Loop order (outer -> inner) is chosen so the expensive opacity tables are built or loaded as rarely as possible:

  1. wavelength grid  - Teff <= 3500 K models use a 130 nm short-wavelength limit, hotter ones 91 nm. The
                        molecular tables (~4 GB) and the continuum grid depend only on the wavelength grid (plus the
                        fixed vmicro / isotope settings), so each is loaded once per wavelength grid.
  2. composition      - [M/H], [alpha/M], [C/M], [O/M]: the atomic line table depends on the composition (and the
                        wavelength grid), so its cells are computed once and then reused for every logg and Teff.
  3. logg, Teff       - innermost: models that differ only here share all tables.

Tables are kept between models (``reuse_tables=True``) and their on-disk caches persist, so re-running
the script (or extending the grid) reuses everything already built. Between models the kept tables release their
RAM (atomic cells go back to the on-disk cell cache, GPU-staged molecular tables keep only their VRAM copy), so the
grid needs no more memory per model than a single example.py run. Models whose .atm and .mod files already exist
are skipped (``skip_existing``) unless an older version of SPHERA's physics made them (``recompute_outdated``), and a
failed model is reported and skipped without stopping the grid.
"""

import math
import os
import sys
import time
import traceback

# Where the calculated models are stored. None = the SPHERA folder (where sphera.py is); a relative path is taken
# relative to that folder (e.g. "output_models"); an absolute path is used as is (e.g. r"d:\models\grid1").
# The folder is created if it does not exist.
output_dir = None

SPHERA_DIR = os.path.dirname(os.path.abspath(__file__))  # folder of this script (and of sphera.py)
if SPHERA_DIR not in sys.path:
    sys.path.insert(0, SPHERA_DIR)

# Set CPU thread/core count BEFORE importing sphera/numba (e.g. 4 or 8; None = all cores)
cpu_cores = 8
if cpu_cores is not None:
    os.environ["NUMBA_NUM_THREADS"] = str(int(cpu_cores))
    os.environ["OMP_NUM_THREADS"] = str(int(cpu_cores))
    os.environ["MKL_NUM_THREADS"] = str(int(cpu_cores))

from sphera import (  # noqa: E402
    calculate_model_atmosphere,
    clear_reused_tables,
    PHYSICS_VERSION,
    default_output_stem,
    output_physics_version,
    resolve_output_dir,
)

# ---------------------------------------------------------------------------
# Grid: (minimum, maximum, step); maximum is included. Use step 0 (or min == max) for a single value.
# ---------------------------------------------------------------------------
TEFF = (4000.0, 4500.0, 250.0)       # Effective temperature [K]
LOGG = (1.0, 2.0, 0.5)               # Surface gravity log10(g [cm/s^2])
M_H = (-0.5, 0.0, 0.5)               # Overall metallicity [M/H] [dex]
ALPHA_M = (0.0, 0.0, 0.0)            # Alpha-element enhancement [alpha/M] [dex]
C_M = (0.0, 0.0, 0.0)                # Carbon abundance offset [C/M] [dex]
O_M = None                           # Oxygen [O/M] [dex] as (min, max, step), or None: [O/M] follows [alpha/M]

# Solar reference abundances; [M/H], [alpha/M], [C/M] and [O/M] are applied relative to this table:
#   "ag89"   Anders & Grevesse (1989)                    "agss09" Asplund, Grevesse, Sauval & Scott (2009)
#   "gs98"   Grevesse & Sauval (1998)                    "l09"    Lodders, Palme & Gail (2009)
#   "l03"    Lodders (2003)                              "aag21"  Asplund, Amarsi & Grevesse (2021)
#   "ags05"  Asplund, Grevesse & Sauval (2005)           "mb22"   Magg et al. (2022)
#   "gas07"  Grevesse, Asplund & Sauval (2007) (MARCS)   "blp25"  Bergemann, Lodders & Palme (2025)
solar_abundances = "gas07"     # default: GAS07, the composition of the MARCS 2008 grid

# ---------------------------------------------------------------------------
# Fixed run settings (shared by all models)
# ---------------------------------------------------------------------------
vmicro = 2.0                   # Microturbulent velocity [km/s]
alpha_mlt = 1.5                # Mixing-length parameter: float (1.5 = MARCS) or "magic2015" / "magic2015_ds"
mass_msun = 1.0                # Stellar mass [Msun] (used for spherical models only)
geometry = "auto"              # "auto" (plane-parallel for log g >= 4.0, spherical below), "spherical" or "plane-parallel"
c12_c13 = 7.4                  # Carbon isotopic ratio 12C/13C (89.0 = solar; ~4-20 in evolved giants)
o16_o18 = 500.0                # Oxygen isotopic ratio 16O/18O (500.0 = solar)
resolving_power = 20000.0      # Opacity-sampling spectral resolution (10000.0 for faster runs)
n_layers = 72                  # Depth layers in tau_Ross [-6.875, +2.0]: 72 (standard) or 144 (2x finer)
use_gpu = True                 # Set False for CPU-only mode (uses cpu_cores threads)
make_detailed_plots = True    # Save a multi-page diagnostic PDF per model (adds time per model)
recompute_outdated = True     # Recompute (overwrite) existing models made by another version of SPHERA's physics (see their .log)
skip_existing = True           # Skip models whose .atm and .mod already exist in output_dir (resume an interrupted grid)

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

TEFF_WAVELENGTH_SWITCH = 3500.0  # the runner uses a 130 nm grid start for Teff <= 3500 K, 91 nm above


def parameter_values(spec):
    """Inclusive values min, min+step, ..., max (rounded to 1e-6 so file names stay clean)."""
    lo, hi, step = (float(v) for v in spec)
    if hi < lo:
        raise ValueError(f"maximum {hi} is below minimum {lo}")
    if step <= 0.0 or hi == lo:
        return [round(lo, 6)]
    n = int(math.floor((hi - lo) / step + 1.0e-9)) + 1
    return [round(lo + i * step, 6) for i in range(n)]


def grid_in_cache_order():
    """All parameter combinations, ordered wavelength grid -> composition -> logg -> Teff (see module docstring)."""
    teffs = parameter_values(TEFF)
    loggs = parameter_values(LOGG)
    o_ms = parameter_values(O_M) if O_M is not None else [None]
    wavelength_groups = [
        [t for t in teffs if t <= TEFF_WAVELENGTH_SWITCH],   # 130 nm grid start
        [t for t in teffs if t > TEFF_WAVELENGTH_SWITCH],    # 91 nm grid start
    ]
    models = []
    for group in wavelength_groups:
        if not group:
            continue
        for m_h in parameter_values(M_H):
            for alpha_m in parameter_values(ALPHA_M):
                for c_m in parameter_values(C_M):
                    for o_m in o_ms:
                        for logg in loggs:
                            for teff in group:
                                models.append((teff, logg, m_h, alpha_m, c_m, o_m))
    return models


def main() -> None:
    models = grid_in_cache_order()
    out_dir = resolve_output_dir(output_dir)
    print(f"[GRID] Output folder: {out_dir}")
    n_comp = len({m[2:] for m in models})
    print(f"[GRID] {len(models)} models: {n_comp} composition(s) x {len(parameter_values(LOGG))} logg x "
          f"{len(parameter_values(TEFF))} Teff")

    done, skipped, failed = 0, 0, []
    t_grid = time.perf_counter()
    for idx, (teff, logg, m_h, alpha_m, c_m, o_m) in enumerate(models, start=1):
        label = (f"Teff={teff:.0f} K, logg={logg:+.2f}, [M/H]={m_h:+.2f}, [a/M]={alpha_m:+.2f}, [C/M]={c_m:+.2f}"
                 + ("" if o_m is None else f", [O/M]={o_m:+.2f}"))
        stem = default_output_stem(teff, logg, m_h, alpha_m, c_m, o_m, vmicro, c12_c13, alpha_mlt,
                                   resolving_power, n_layers, solar_abundances=solar_abundances,
                                   mass_msun=mass_msun, geometry=geometry, O16_O18=o16_o18, molecules=molecules)
        if skip_existing and all(os.path.exists(os.path.join(out_dir, stem + ext)) for ext in (".atm", ".mod")):
            made_by = output_physics_version(os.path.join(out_dir, stem))
            old = "" if made_by == PHYSICS_VERSION else f"physics version {made_by or 'unknown (before 2026-12-25, or its run did not finish)'}, now {PHYSICS_VERSION}"
            if not (old and recompute_outdated):
                skipped += 1
                print(f"[GRID] ({idx}/{len(models)}) {label}: output exists, skipped" + (f" (NOTE: {old})" if old else ""))
                continue
            print(f"[GRID] ({idx}/{len(models)}) {label}: output exists but is outdated ({old}), recomputing")

        print(f"[GRID] ({idx}/{len(models)}) Running {label} ...")
        t0 = time.perf_counter()
        try:
            model = calculate_model_atmosphere(
                Teff=teff,
                logg=logg,
                M_H=m_h,
                alpha_M=alpha_m,
                C_M=c_m,
                O_M=o_m,
                vmicro=vmicro,
                molecules=molecules,
                output_dir=out_dir,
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
                reuse_tables=True,
            )
        except Exception as exc:  # keep going: report the failure and continue with the next model
            failed.append((label, f"{type(exc).__name__}: {exc}"))
            print(f"[GRID] ({idx}/{len(models)}) FAILED {label}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            continue
        done += 1
        status = "CONVERGED" if model.converged else "NOT CONVERGED"
        print(f"[GRID] ({idx}/{len(models)}) {status} after {model.n_iterations} iterations "
              f"(max|flux|={model.max_flux_err_pct:.2f}%, max|div|={model.max_div_err_pct:.2f}%) "
              f"in {time.perf_counter() - t0:.0f}s")
        model = None  # do not keep this model's arrays alive while the next one is computed

    clear_reused_tables()
    elapsed = time.perf_counter() - t_grid
    print(f"[GRID] Finished in {elapsed / 60.0:.1f} min: {done} computed, {skipped} skipped, {len(failed)} failed")
    for label, err in failed:
        print(f"[GRID]   failed: {label} -> {err}")


if __name__ == "__main__":
    main()
