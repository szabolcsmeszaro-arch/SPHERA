"""SPHERA: 1D Spherical / Plane-Parallel Opacity-Sampling Stellar Model Atmosphere Program.

Provides ``calculate_model_atmosphere`` and the standalone ``main()`` runner.
Atomic line opacities are read from gfall08oct17.dat; molecular opacities are
automatically downloaded from the ExoMol database if not present locally.
"""

import faulthandler
import hashlib
import io
import os
import platform
import sys
import time
from typing import Dict, List, Optional, Union

if __package__ in (None, ""):
    _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from sphera.abundances import SOLAR_C12_C13, SOLAR_O16_O18, SOLAR_TI_ISOTOPES, build_abundances
from sphera.solar_abundances import DEFAULT_SOLAR_MIXTURE, SOLAR_MIXTURES, resolve_solar_mixture
from sphera.atomic_opacity import AtomicOpacityTable, ensure_gfall_file, load_gfall_lines
from sphera.atlas9_io import parse_and_validate_atlas9, write_atlas9_model
from sphera.convection_hse import ALPHA_MLT, geometry_label, resolve_geometry
from sphera.eos_chemistry import EOSSolver
from sphera.exomol_opacity import load_molecular_opacities
from sphera.gpu_kernels import get_gpu_info, gpu_available, gpu_memory_gb, gpu_pool_gb, stage_molecular_table_on_gpu
from sphera.marcs_io import parse_and_validate_marcs, write_marcs_model
from sphera.radiative_transfer import build_wavelength_grid
from sphera.solver import AtmosphereModel, solve_model_atmosphere
from sphera.memory import release_memory
from sphera.version import PHYSICS_VERSION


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


# Tables kept between calculate_model_atmosphere(..., reuse_tables=True) calls: the most recent atomic table and
# the most recent set of molecular tables, each with the key it was built for (see _reuse_key_* below).
_REUSED_TABLES: Dict[str, tuple] = {}


def clear_reused_tables() -> None:
    """Drop the tables kept by ``reuse_tables=True`` (frees their RAM / VRAM)."""
    _REUSED_TABLES.clear()


def _park_reused_tables() -> None:
    """Between grid models: keep the reused tables but free the RAM they would hold while idle.

    Atomic table: filled cells that are in the on-disk cell cache are dropped from RAM (reloaded from disk when
    needed). Molecular tables staged on the GPU: the host stride-4 copies are dropped (downloaded again from VRAM at
    the start of the next model). The values the next model uses are bit-identical either way."""
    import gc

    atom = _REUSED_TABLES.get("atomic")
    if atom is not None:
        atom[1].release_cells()
    mol = _REUSED_TABLES.get("molecular")
    if mol is not None:
        for tbl in mol[1].values():
            tbl.park_host_copy()
    gc.collect()
    try:
        from sphera import gpu_kernels as _gk
        if _gk._cp is not None:
            _gk._cp.get_default_pinned_memory_pool().free_all_blocks()   # page-locked host staging buffers
    except Exception:
        pass


# SPHERA folder (where sphera.py, gfall08oct17.dat, exomol_data/ and the caches live)
SPHERA_HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# GPU memory (GB = 1e9 bytes) available to SPHERA below which the run log warns at start-up. The solar model
# (5777/4.44) at R=20,000 with 18 molecules used 8.8 GB of the memory free at start-up (8.1 GB in CuPy's pool, the
# rest compiled kernels and library workspaces). "Available" = free on the device + already held by SPHERA's pool
# (reused tables and cached blocks from the previous model of a grid, which this model uses again).
GPU_FREE_WARN_GB = 9.0
# When less than GPU_FREE_WARN_GB is available, the log blames other programs (WARNING) only when they hold more than
# this, the desktop included (it alone took 0.6 GB of the 12.8 GB test card); otherwise the card itself is too small
# and the log prints a NOTE.
GPU_OTHER_WARN_GB = 1.5


def describe_environment(use_gpu: bool = True) -> List[str]:
    """Lines describing the compute environment: Python, NumPy/SciPy, Numba (threads) and GPU/CPU mode.

    Printed at the start of every run so the log shows which Python ran the model and whether the fast compiled
    (Numba) kernels and the GPU were used. Without Numba a prominent warning is added.
    """
    import numpy
    try:
        import scipy
        scipy_ver = scipy.__version__
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        scipy_ver = "missing"
    lines = [f"[Setup] Python {platform.python_version()} ({sys.executable})"]
    layer_txt = ""
    n_threads = 0
    try:
        import numba
        n_threads = int(numba.get_num_threads())
        numba_txt = f"Numba {numba.__version__}: compiled CPU kernels on {n_threads} thread(s)"
        has_numba = True
        try:   # start Numba's thread pool now so the log names the threading layer actually used
            from numba.np.ufunc.parallel import _launch_threads
            _launch_threads()
            layer_txt = f", threading layer '{numba.threading_layer()}'"
        except Exception as exc:  # pragma: no cover - depends on the installed layers
            layer_txt = f", threading layer not started ({type(exc).__name__}: {exc})"
    except ImportError:
        numba_txt = "Numba NOT installed: pure-Python kernels (very slow)"
        has_numba = False
    lines.append(f"[Setup] NumPy {numpy.__version__} | SciPy {scipy_ver} | {numba_txt}{layer_txt}")
    try:
        n_cpu = len(os.sched_getaffinity(0))   # CPUs this process may use (Linux; respects taskset/cgroups)
    except AttributeError:
        n_cpu = os.cpu_count() or 0
    if has_numba and n_cpu and n_threads > n_cpu:
        lines.append(
            f"[Setup] WARNING: {n_threads} Numba threads but only {n_cpu} CPUs available to this process; "
            f"set cpu_cores <= {n_cpu}."
        )
    if not use_gpu:
        lines.append("[Setup] Compute: CPU (use_gpu=False)")
    elif gpu_available():
        lines.append(f"[Setup] Compute: GPU {get_gpu_info()} via CuPy")
        mem = gpu_memory_gb()
        if mem is not None:
            free_gb, total_gb = mem
            held_gb = gpu_pool_gb()
            avail_gb = free_gb + held_gb
            held_txt = f" (+{held_gb:.1f} GB already held by SPHERA from the previous model)" if held_gb >= 0.05 else ""
            lines.append(f"[Setup] GPU memory: {free_gb:.1f} GB free of {total_gb:.1f} GB{held_txt}")
            if avail_gb < GPU_FREE_WARN_GB:
                # Memory held by other programs, the desktop included (0.6 GB of the 12.8 GB test card)
                other_gb = total_gb - avail_gb
                need_txt = (
                    f"the largest SPHERA models used up to about {GPU_FREE_WARN_GB:.0f} GB "
                    f"(solar model, R=20,000, 18 molecules)"
                )
                fit_txt = (
                    "If a model does not fit, the run can be many times slower (Windows) or stop with a CUDA "
                    "out-of-memory error; fewer molecules or a lower resolution need less, and use_gpu=False always works."
                )
                if other_gb > GPU_OTHER_WARN_GB:
                    # Something the user can act on: other programs hold more than the desktop's usual share
                    card_txt = f" (this card has {total_gb:.1f} GB in total)" if total_gb < GPU_FREE_WARN_GB else ""
                    lines.append(
                        f"[Setup] WARNING: only {avail_gb:.1f} GB of GPU memory is available; {need_txt}. Other "
                        f"programs, the desktop included, hold {other_gb:.1f} GB{card_txt}: check nvidia-smi and "
                        f"close what is not needed. {fit_txt}"
                    )
                else:
                    # The card itself is smaller than the largest models: nothing to close, so only a note
                    lines.append(
                        f"[Setup] NOTE: this GPU has {total_gb:.1f} GB in total ({avail_gb:.1f} GB available); "
                        f"{need_txt}, so they may not fit. {fit_txt}"
                    )
    else:
        lines.append(f"[Setup] Compute: CPU (GPU not available: {get_gpu_info()})")
    if not has_numba:
        bar = "!" * 72
        lines += [
            bar,
            "[Setup] WARNING: Numba is not installed in this Python environment. Every kernel will run as",
            "        single-threaded pure Python and a model can take hours instead of minutes.",
            "        Install it (pip install numba) or run SPHERA with a Python that has Numba.",
            bar,
        ]
    return lines


def resolve_output_dir(output_dir: Optional[str] = None, work_dir: Optional[str] = None) -> str:
    """Absolute folder for computed models: ``output_dir`` (relative -> under ``work_dir``), default ``work_dir``."""
    base = os.path.abspath(work_dir) if work_dir is not None else SPHERA_HOME
    if output_dir is None or str(output_dir).strip() == "":
        return base
    out = os.path.expanduser(str(output_dir))
    return os.path.abspath(out if os.path.isabs(out) else os.path.join(base, out))


_VERSION_LINE = "[Setup] SPHERA physics version "
_FINISHED_LINE = "[Timing] Total calculation time: "

DEFAULT_MOLECULES = (
    "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH", "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2",
)


def _short_code(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:6]


def default_output_stem(
    Teff: float,
    logg: float,
    M_H: float,
    alpha_M: float,
    C_M: float,
    O_M: Optional[float],
    vmicro: float,
    C12_C13: float,
    alpha_mlt: Union[float, str],
    resolving_power: float,
    n_layers: int,
    prefix: str = "example",
    solar_abundances: str = DEFAULT_SOLAR_MIXTURE,
    mass_msun: float = 1.0,
    geometry: str = "auto",
    O16_O18: float = SOLAR_O16_O18,
    ti_isotopes: Optional[Dict[int, float]] = None,
    molecules: Optional[List[str]] = None,
    include_isotopologues: bool = True,
    pressure_broadening: bool = True,
) -> str:
    """Default output filename stem encoding all varying stellar & numerical settings.

    E.g. ``example_t4286_g+1.66_m-0.52_am+0.00_cm+0.00_vm2.00_c13_7.4_mlt1.50_R20000``; ``_om`` is added only
    when [O/M] is set, ``_n<layers>`` only for n_layers != 72 and ``_sol-<table>`` (e.g. ``_sol-agss09``) only for
    a solar abundance table other than the default GAS07. Likewise only for settings other than the defaults:
    ``_M<mass>`` (spherical models, mass != 1 Msun), ``_sph`` / ``_pp`` (geometry other than the automatic one),
    ``_o18_<ratio>`` (16O/18O != 500), ``_ti-<code>`` (Ti isotopes), ``_mol<number>-<code>`` (molecule list other than
    the 18 of ``DEFAULT_MOLECULES``; the code identifies the list), ``_noiso`` and ``_nopb`` (no isotopologues, no
    pressure broadening). Until 2026-12-25 these were missing, so e.g. models of different mass overwrote each other.
    """
    om_tag = "" if O_M is None else f"_om{O_M:+.2f}"
    c13_tag = f"_c13_{C12_C13:g}"
    mlt_tag = (
        f"_mlt{float(alpha_mlt):.2f}"
        if isinstance(alpha_mlt, (int, float))
        else f"_mlt_{str(alpha_mlt).strip()}"
    )
    r_tag = f"_R{int(round(resolving_power))}"
    n_tag = "" if int(n_layers) == 72 else f"_n{int(n_layers)}"
    sol_key = resolve_solar_mixture(solar_abundances)
    sol_tag = "" if sol_key == DEFAULT_SOLAR_MIXTURE else f"_sol-{sol_key}"
    plane = resolve_geometry(geometry, logg)
    extra = "" if plane or float(mass_msun) == 1.0 else f"_M{float(mass_msun):g}"
    if plane != resolve_geometry("auto", logg):
        extra += "_pp" if plane else "_sph"
    if float(O16_O18) != float(SOLAR_O16_O18):
        extra += f"_o18_{float(O16_O18):g}"
    if ti_isotopes and {int(k): float(v) for k, v in ti_isotopes.items()} != SOLAR_TI_ISOTOPES:
        extra += "_ti-" + _short_code(repr(sorted((int(k), float(v)) for k, v in ti_isotopes.items())))
    if molecules is not None and set(molecules) != set(DEFAULT_MOLECULES):
        extra += f"_mol{len(set(molecules))}-" + _short_code(",".join(sorted(set(molecules))))
    extra += ("" if include_isotopologues else "_noiso") + ("" if pressure_broadening else "_nopb")
    return (
        f"{prefix}_t{Teff:.0f}_g{logg:+.2f}_m{M_H:+.2f}_"
        f"am{alpha_M:+.2f}_cm{C_M:+.2f}{om_tag}_vm{vmicro:.2f}"
        f"{c13_tag}{mlt_tag}{r_tag}{n_tag}{sol_tag}{extra}"
    )


def output_physics_version(stem_path: str) -> Optional[str]:
    """Physics version (``sphera.PHYSICS_VERSION``) that made the model files ``<stem_path>.atm`` / ``.mod``, read from
    its run log ``<stem_path>.log``; None if there is no log, if it is from before 2026-12-25 (no version line), or if
    that run did not finish (the log is started anew at once, so the model files may still be those of an older run)."""
    version = None
    try:
        with open(stem_path + ".log", "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if version is None and line.startswith(_VERSION_LINE):
                    version = line[len(_VERSION_LINE):].strip()
                elif line.startswith(_FINISHED_LINE):            # printed after the model files are written
                    return version
    except OSError:
        pass
    return None


def _save_diagnostics_pdf(model: AtmosphereModel, pdf_path: str) -> None:
    """Write the multi-page diagnostic PDF (sphera_plots lives next to the sphera package)."""
    try:
        from sphera_plots import save_detailed_model_pdf
    except ImportError:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from sphera_plots import save_detailed_model_pdf
    save_detailed_model_pdf(model, pdf_path)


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
    write_files: bool = True,
    diagnostics_pdf: bool = False,
    reuse_tables: bool = False,
    geometry: str = "auto",
    output_dir: Optional[str] = None,
    solar_abundances: str = DEFAULT_SOLAR_MIXTURE,
) -> AtmosphereModel:
    """Compute a 1D spherical or plane-parallel LTE opacity-sampling stellar model atmosphere.

    ``geometry="auto"`` (default) computes models with log g >= 4.0 plane-parallel (constant gravity, flux
    constancy, plane-parallel radiative transfer) and lower-gravity models spherical; ``"spherical"`` or
    ``"plane-parallel"`` forces one geometry. ``mass_msun`` only matters for spherical models.

    ``solar_abundances`` selects the solar reference composition to which [M/H], [alpha/M], [C/M] and [O/M] are
    applied: ``"gas07"`` (default, Grevesse, Asplund & Sauval 2007, as in MARCS 2008), ``"ag89"``, ``"gs98"``,
    ``"l03"``, ``"ags05"``, ``"agss09"``, ``"l09"``, ``"aag21"``, ``"mb22"`` or ``"blp25"`` (see
    ``sphera.solar_abundances``; author/year names such as ``"asplund2009"`` are accepted too).

    Directories: ``work_dir`` holds the input data and caches (``gfall08oct17.dat``, ExoMol tables, atomic and
    continuum caches); it defaults to the SPHERA folder (where ``sphera.py`` is) and normally needs no setting.
    ``output_dir`` is where the computed models are stored; it defaults to ``work_dir``, is created if missing, and
    a relative ``output_dir`` is taken relative to ``work_dir``.

    Output files: with no ``output_path`` / ``marcs_output_path`` given, ``<stem>.atm``, ``<stem>.mod`` and
    ``<stem>.log`` are written to ``output_dir`` with ``<stem> = default_output_stem(...)``; relative paths are
    taken relative to ``output_dir``. ``write_files=False`` writes nothing unless paths are given.
    ``diagnostics_pdf=True`` also writes ``<stem>_diagnostics.pdf`` next to the model files.
    ``reuse_tables=True`` keeps the atomic and molecular opacity tables and reuses them in the next call
    whenever their inputs are unchanged (atomic: composition, vmicro, wavelength grid; molecular: molecule list,
    vmicro, isotope ratios, wavelength grid, broadening, GPU staging). Results are identical to fresh tables; it
    only skips reloading them. Use it for grids; ``clear_reused_tables()`` releases them. Between calls the kept
    tables hold (almost) no RAM: atomic cells already in the on-disk cell cache are dropped from memory and reloaded
    when needed, and the host copies of GPU-staged molecular tables are dropped and downloaded again from VRAM, so a
    grid needs no more RAM per model than a single ``example.py`` run. (CPU-only runs keep the molecular tables on
    the host, where they would be needed during a model anyway.)
    """
    t_total_start = time.perf_counter()
    if not faulthandler.is_enabled():
        try:   # a crash inside compiled code (segmentation fault) then prints the Python call stack that led to it
            faulthandler.enable()
        except Exception:  # pragma: no cover - e.g. stderr without a file descriptor (some IDE consoles)
            pass
    if work_dir is None:
        work_dir = SPHERA_HOME
    work_dir = os.path.abspath(work_dir)
    out_dir = resolve_output_dir(output_dir, work_dir)

    solar_key = resolve_solar_mixture(solar_abundances)   # fail early on an unknown table name
    stem = default_output_stem(
        Teff, logg, M_H, alpha_M, C_M, O_M, vmicro, C12_C13, alpha_mlt, resolving_power, n_layers,
        solar_abundances=solar_key, mass_msun=mass_msun, geometry=geometry, O16_O18=O16_O18, ti_isotopes=ti_isotopes,
        molecules=molecules, include_isotopologues=include_isotopologues, pressure_broadening=pressure_broadening,
    )
    if write_files and output_path is None and marcs_output_path is None:
        output_path = stem + ".atm"

    resolved_atm: Optional[str] = None
    if output_path is not None:
        resolved_atm = output_path if os.path.isabs(output_path) else os.path.join(out_dir, output_path)

    resolved_mod: Optional[str] = None
    if marcs_output_path is not None:
        resolved_mod = (
            marcs_output_path if os.path.isabs(marcs_output_path) else os.path.join(out_dir, marcs_output_path)
        )
    elif resolved_atm is not None:
        resolved_mod = os.path.splitext(resolved_atm)[0] + ".mod"

    if log_path is None:
        base_out = resolved_atm or resolved_mod
        if base_out is not None:
            log_path = os.path.splitext(base_out)[0] + ".log"

    resolved_log: Optional[str] = None
    if log_path is not None:
        resolved_log = log_path if os.path.isabs(log_path) else os.path.join(out_dir, log_path)
        os.makedirs(os.path.dirname(os.path.abspath(resolved_log)), exist_ok=True)

    orig_stdout = sys.stdout
    log_fh = open(resolved_log, "w", encoding="utf-8") if resolved_log is not None else None
    if log_fh is not None:
        sys.stdout = _TeeStream(orig_stdout, log_fh)

    try:
        # memory of earlier models in this Python process, e.g. of a stopped run in a Spyder console
        print(release_memory(keep_reused_tables=reuse_tables))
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
            solar_mixture=solar_key,
        )
        print("=" * 72)
        geom_name = geometry_label(resolve_geometry(geometry, logg))
        print(f"SPHERA | 1D {geom_name} OS Stellar Atmosphere | Teff={Teff:.0f} K, logg={logg:.2f}, N_layers={int(n_layers)}")
        print(
            f"  [M/H]={M_H:+.2f}, [alpha/M]={alpha_M:+.2f}, [C/M]={C_M:+.2f}, "
            f"[O/M]={abund.o_m:+.2f} ([O/alpha]={abund.o_alpha:+.2f}), vmicro={vmicro:.2f} km/s"
        )
        print(f"  Molecules ({len(molecules)}): {', '.join(molecules)}")
        print("=" * 72)
        print(_VERSION_LINE + PHYSICS_VERSION)
        for line in describe_environment(use_gpu):
            print(line)
        sol = SOLAR_MIXTURES[solar_key]
        print(f"[Abund] Solar abundances: {sol.label} ({sol.reference.split(';')[0]})")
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
        wl_hash = hashlib.sha1(wl_nm.tobytes()).hexdigest()
        atom_key = (os.path.abspath(gfall_path), wl_hash, abund.ratio_to_h[1:93].tobytes(), float(vmicro))
        cached_atom = _REUSED_TABLES.get("atomic") if reuse_tables else None
        if cached_atom is not None and cached_atom[0] == atom_key:
            atomic_table = cached_atom[1]
            atomic_table.lazy_stats = {"computed": 0, "loaded": 0, "compute_s": 0.0, "rounds": 0}
            print(f"[Atomic] Reusing the atomic OS table from the previous model ({len(atomic_table._filled)} cells already filled).")
        else:
            _REUSED_TABLES.pop("atomic", None)
            atomic_table = AtomicOpacityTable.build(gfall_data, wl_nm, eos, abund, vmicro_kms=vmicro)
            if reuse_tables:
                _REUSED_TABLES["atomic"] = (atom_key, atomic_table)

        # Load / download ExoMol molecular opacities (including 13C, 18O, and Ti isotopologues)
        stage_on_gpu = bool(use_gpu and gpu_available())
        mol_key = (
            tuple(molecules), os.path.abspath(work_dir), wl_hash, float(vmicro), float(abund.c12_c13), float(abund.o16_o18),
            tuple(sorted((abund.ti_isotopes or {}).items())), bool(include_isotopologues), bool(pressure_broadening), stage_on_gpu,
        )
        cached_mol = _REUSED_TABLES.get("molecular") if reuse_tables else None
        if cached_mol is not None and cached_mol[0] == mol_key:
            mol_tables = cached_mol[1]
            for tbl in mol_tables.values():
                tbl.restore_host_copy()
            print(f"[ExoMol] Reusing {len(mol_tables)} molecular OS tables from the previous model.")
        else:
            _REUSED_TABLES.pop("molecular", None)  # release the previous set before loading a new one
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
                # GPU runs: move each table to VRAM as soon as it is loaded, so the full host copies never pile up
                on_table=(lambda _name, tbl: stage_molecular_table_on_gpu(tbl)) if stage_on_gpu else None,
            )
            if reuse_tables:
                _REUSED_TABLES["molecular"] = (mol_key, mol_tables)

        # Solve coupled spherical / plane-parallel atmosphere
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
            geometry=geometry,
        )
        if atomic_table.lazy_stats["computed"] or atomic_table.lazy_stats["loaded"]:
            print(atomic_table.lazy_summary())
        if stage_on_gpu:
            mem = gpu_memory_gb()
            free_txt = f"; {mem[0]:.1f} GB of {mem[1]:.1f} GB free on the device now" if mem is not None else ""
            print(f"[GPU] Memory held by SPHERA: {gpu_pool_gb():.1f} GB (about the peak of this model){free_txt}")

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
        print(f"{_FINISHED_LINE}{total_elapsed:.2f}s ({int(total_elapsed // 60)}m {total_elapsed % 60:.1f}s)")
        if diagnostics_pdf:
            base_out = resolved_atm or resolved_mod or os.path.join(out_dir, stem)
            pdf_path = os.path.splitext(base_out)[0] + "_diagnostics.pdf"
            _save_diagnostics_pdf(model, pdf_path)
            print(f"[Output] Diagnostic PDF written to: {pdf_path}")
        if resolved_log is not None:
            print(f"[Output] Screen log written to: {resolved_log}")
        return model
    finally:
        if reuse_tables:
            _park_reused_tables()   # between grid models the kept tables hold no extra RAM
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
    