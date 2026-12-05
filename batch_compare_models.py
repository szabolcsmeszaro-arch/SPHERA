"""SPHERA batch stellar atmosphere runner and MARCS comparison PDF generator.

Walks through all MARCS models in ``original/``, recomputes each model
atmosphere using the parameters encoded in its filename (and microturbulence /
mass from its MARCS header), writes validated ``.atm``, ``.mod``, and ``.log``
files under ``output/``, records a ``batch_summary.csv`` log, immediately creates
a per-model PDF comparing ``lgTau5``, ``Depth``, ``T``, ``Pe``, ``Pg``, and
``Prad`` as a function of ``lgTauR`` between the original and newly computed
models, and merges all individual PDFs into one combined multi-page PDF
(``all_models_comparison.pdf``) once all models are finished.
"""

import argparse
import csv
from dataclasses import dataclass
from fnmatch import fnmatch
import io
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sphera.abundances import build_abundances  # noqa: E402
from sphera.atomic_opacity import AtomicOpacityTable, ensure_gfall_file, load_gfall_lines  # noqa: E402
from sphera.atlas9_io import parse_and_validate_atlas9, write_atlas9_model  # noqa: E402
from sphera.eos_chemistry import EOSSolver  # noqa: E402
from sphera.exomol_opacity import load_molecular_opacities  # noqa: E402
from sphera.marcs_io import parse_and_validate_marcs, write_marcs_model  # noqa: E402
from sphera.radiative_transfer import build_wavelength_grid  # noqa: E402
from sphera.solver import solve_model_atmosphere  # noqa: E402

DEFAULT_MOLECULES: List[str] = [
    "H2O", "TiO", "VO", "ZrO", "CO", "OH", "CN", "CH", "NH",
    "SiO", "SiH", "MgH", "CaH", "FeH", "C2", "C3", "HCN", "C2H2",
]

_FILENAME_RE = re.compile(
    r"^(?P<prefix>ap|mp|ms)_t(?P<Teff>\d+(?:\.\d+)?)_g(?P<logg>[+-]?\d+(?:\.\d+)?)"
    r"_m(?P<M_H>[+-]?\d+(?:\.\d+)?)_a(?P<alpha_M>[+-]?\d+(?:\.\d+)?)_c(?P<C_M>[+-]?\d+(?:\.\d+)?)\.mod$"
)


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


@dataclass
class ModelJob:
    """Single model atmosphere job discovered in ``original/``."""

    orig_path: str
    rel_path: str
    prefix: str
    teff: float
    logg: float
    m_h: float
    alpha_m: float
    c_m: float
    vmicro: float
    mass_msun: float
    out_atm_path: str
    out_mod_path: str
    out_pdf_path: str
    out_log_path: str


def _read_marcs_vmicro_and_mass(mod_path: str, prefix: str) -> Tuple[float, float]:
    """Read microturbulence [km/s] and stellar mass [Msun] from a MARCS header."""
    vmicro = 2.0 if prefix == "ms" else 1.0
    mass_msun = 1.0
    try:
        with open(mod_path, "r", encoding="ascii", errors="replace") as f:
            for _ in range(15):
                line = f.readline()
                if not line:
                    break
                if "Microturbulence parameter" in line:
                    vmicro = float(line.split()[0])
                elif "Mass [Msun]" in line:
                    m_val = float(line.split()[0])
                    if m_val > 0.0:
                        mass_msun = m_val
    except Exception:
        pass
    return vmicro, mass_msun


def _read_mod_status_line(mod_path: str) -> str:
    """Read the convergence/accuracy status comment (line 2) from a newly written .mod file."""
    try:
        with open(mod_path, "r", encoding="ascii", errors="replace") as f:
            _ = f.readline()
            line2 = f.readline().strip()
            if "CONVERGED" in line2:
                m = re.search(r"((?:NOT )?CONVERGED\s*\([^)]+\))", line2)
                if m:
                    return m.group(1)
            return line2
    except Exception:
        pass
    return ""


def discover_jobs(
    original_dir: str,
    output_dir: str,
    pattern: Optional[str] = None,
    limit: Optional[int] = None,
) -> Tuple[List[ModelJob], Dict[str, int]]:
    """Scan ``original_dir`` for MARCS ``.mod`` files and build sorted job list."""
    stats = {"empty": 0, "atlas_ap": 0, "unmatched": 0, "filtered": 0}
    jobs: List[ModelJob] = []
    for root, _, files in os.walk(original_dir):
        for fname in sorted(files):
            if not fname.endswith(".mod"):
                continue
            full_path = os.path.join(root, fname)
            if os.path.getsize(full_path) == 0:
                stats["empty"] += 1
                continue
            match = _FILENAME_RE.match(fname)
            if match is None:
                stats["unmatched"] += 1
                continue
            prefix = match.group("prefix")
            if prefix == "ap":
                stats["atlas_ap"] += 1
                continue
            if pattern and not fnmatch(fname, pattern):
                stats["filtered"] += 1
                continue

            rel_path = os.path.relpath(full_path, original_dir)
            stem = os.path.splitext(rel_path)[0]
            out_atm_path = os.path.join(output_dir, stem + ".atm")
            out_mod_path = os.path.join(output_dir, stem + ".mod")
            out_pdf_path = os.path.join(output_dir, stem + ".pdf")
            out_log_path = os.path.join(output_dir, stem + ".log")
            vmicro, mass_msun = _read_marcs_vmicro_and_mass(full_path, prefix)

            jobs.append(
                ModelJob(
                    orig_path=full_path,
                    rel_path=rel_path,
                    prefix=prefix,
                    teff=float(match.group("Teff")),
                    logg=float(match.group("logg")),
                    m_h=float(match.group("M_H")),
                    alpha_m=float(match.group("alpha_M")),
                    c_m=float(match.group("C_M")),
                    vmicro=vmicro,
                    mass_msun=mass_msun,
                    out_atm_path=out_atm_path,
                    out_mod_path=out_mod_path,
                    out_pdf_path=out_pdf_path,
                    out_log_path=out_log_path,
                )
            )

    # Sort deterministically by cache group: (wl_min_nm, vmicro, M/H, a/M, C/M, Teff, logg)
    jobs.sort(
        key=lambda j: (
            91.0 if j.teff > 3500.0 else 130.0,
            j.vmicro,
            j.m_h,
            j.alpha_m,
            j.c_m,
            j.teff,
            j.logg,
            j.rel_path,
        )
    )
    if limit is not None and limit >= 0:
        jobs = jobs[:limit]
    return jobs, stats


def _safe_rel_diff_pct(new_vals: np.ndarray, orig_vals: np.ndarray) -> np.ndarray:
    """Compute (new - orig) / orig * 100 [%], handling exact zeros cleanly."""
    out = np.full_like(orig_vals, np.nan, dtype=np.float64)
    both_zero = (orig_vals == 0.0) & (new_vals == 0.0)
    nonzero = np.abs(orig_vals) > 1.0e-300
    out[nonzero] = (new_vals[nonzero] - orig_vals[nonzero]) / orig_vals[nonzero] * 100.0
    out[both_zero] = 0.0
    return out


def _compute_all_rel_diffs(
    orig: Dict[str, object], new_m: Dict[str, object]
) -> Tuple[np.ndarray, Dict[str, Tuple[np.ndarray, str, str]]]:
    """Compute lgTauR and percentage relative differences for all 6 MARCS quantities."""
    lg_r = np.asarray(orig["lgTauR"], dtype=np.float64)
    new_r = np.asarray(new_m["lgTauR"], dtype=np.float64)
    same_grid = (len(lg_r) == len(new_r)) and np.allclose(lg_r, new_r, atol=1.0e-6)

    def _get_new(key: str) -> np.ndarray:
        arr = np.asarray(new_m[key], dtype=np.float64)
        return arr if same_grid else np.interp(lg_r, new_r, arr)

    orig_lg5 = np.asarray(orig["lgTau5"], dtype=np.float64)
    new_lg5 = _get_new("lgTau5")
    tau5_orig = 10.0 ** orig_lg5
    tau5_new = 10.0 ** new_lg5
    rel_tau5 = (tau5_new - tau5_orig) / np.maximum(tau5_orig, 1.0e-30) * 100.0
    max_dlgtau5 = float(np.max(np.abs(new_lg5 - orig_lg5)))

    panels: Dict[str, Tuple[np.ndarray, str, str]] = {
        "lgTau5": (
            rel_tau5,
            r"$\Delta \tau_5 / \tau_{5,\mathrm{orig}}$ [%]",
            f"max|ΔlgTau5|={max_dlgtau5:.3f} dex",
        ),
        "Depth": (
            _safe_rel_diff_pct(_get_new("Depth"), np.asarray(orig["Depth"], dtype=np.float64)),
            r"$\Delta \mathrm{Depth} / \mathrm{Depth}_{\mathrm{orig}}$ [%]",
            "",
        ),
        "T": (
            _safe_rel_diff_pct(_get_new("T"), np.asarray(orig["T"], dtype=np.float64)),
            r"$\Delta T / T_{\mathrm{orig}}$ [%]",
            "",
        ),
        "Pe": (
            _safe_rel_diff_pct(_get_new("Pe"), np.asarray(orig["Pe"], dtype=np.float64)),
            r"$\Delta P_e / P_{e,\mathrm{orig}}$ [%]",
            "",
        ),
        "Pg": (
            _safe_rel_diff_pct(_get_new("Pg"), np.asarray(orig["Pg"], dtype=np.float64)),
            r"$\Delta P_g / P_{g,\mathrm{orig}}$ [%]",
            "",
        ),
        "Prad": (
            _safe_rel_diff_pct(_get_new("Prad"), np.asarray(orig["Prad"], dtype=np.float64)),
            r"$\Delta P_{\mathrm{rad}} / P_{\mathrm{rad,orig}}$ [%]",
            "",
        ),
    }
    return lg_r, panels


def _make_comparison_figure(
    job: ModelJob, orig: Dict[str, object], new_m: Dict[str, object], status_note: str
):
    """Build a 2x3 matplotlib figure of relative differences vs. lgTauR for one model."""
    lg_r, panels = _compute_all_rel_diffs(orig, new_m)
    order = ["lgTau5", "Depth", "T", "Pe", "Pg", "Prad"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), sharex=True)
    axes_flat = axes.ravel()

    for ax, key in zip(axes_flat, order):
        rel, ylabel, extra = panels[key]
        valid = np.isfinite(rel)
        ax.axhline(0.0, color="0.35", lw=0.9, ls="--")
        if np.any(valid):
            ax.plot(lg_r[valid], rel[valid], color="C0", lw=1.6, marker="o", ms=2.4)
        abs_v = np.abs(rel[valid])
        max_abs = float(np.max(abs_v))
        med_abs = float(np.median(abs_v))
        stats_txt = f"max={max_abs:.2f}%\nmed={med_abs:.2f}%"
        if extra:
            stats_txt += f"\n{extra}"
        ax.text(
            0.03,
            0.96,
            stats_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=11,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", alpha=0.85),
        )
        title = "lgTau5 (as tau5 rel. diff)" if key == "lgTau5" else key
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=12)
        ax.grid(True, alpha=0.3, lw=0.6)

    for ax in axes[1, :]:
        ax.set_xlabel(r"$\lg \tau_{\mathrm{Ross}}$", fontsize=12)

    hdr = (
        f"{job.rel_path} | Teff={job.teff:.0f} K, logg={job.logg:+.2f}, "
        f"[M/H]={job.m_h:+.2f}, [a/M]={job.alpha_m:+.2f}, [C/M]={job.c_m:+.2f}, "
        f"vt={job.vmicro:.1f} km/s, M={job.mass_msun:.1f} Msun"
    )
    if status_note:
        hdr += f"\n{status_note}"
    fig.suptitle(hdr, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def save_model_comparison_pdf(job: ModelJob) -> str:
    """Render and atomically write the comparison PDF for a single model."""
    os.makedirs(os.path.dirname(os.path.abspath(job.out_pdf_path)), exist_ok=True)
    plt.rcParams["figure.max_open_warning"] = 0
    orig = parse_and_validate_marcs(job.orig_path)
    new_m = parse_and_validate_marcs(job.out_mod_path)
    status_note = _read_mod_status_line(job.out_mod_path)
    fig = _make_comparison_figure(job, orig, new_m, status_note)
    tmp_pdf = job.out_pdf_path + ".tmp.pdf"
    try:
        fig.savefig(tmp_pdf, format="pdf", dpi=150)
    finally:
        plt.close(fig)
    os.replace(tmp_pdf, job.out_pdf_path)
    return job.out_pdf_path


def _try_merge_existing_pdfs(pdf_paths: List[str], out_tmp_pdf: str) -> bool:
    """Merge existing PDF files directly if a PDF library (pypdf/PyPDF2/fitz) is installed."""
    try:
        from pypdf import PdfWriter  # type: ignore

        writer = PdfWriter()
        for p in pdf_paths:
            writer.append(p)
        with open(out_tmp_pdf, "wb") as f:
            writer.write(f)
        writer.close()
        return True
    except ImportError:
        pass

    try:
        from PyPDF2 import PdfMerger  # type: ignore

        merger = PdfMerger()
        try:
            for p in pdf_paths:
                merger.append(p)
            merger.write(out_tmp_pdf)
        finally:
            merger.close()
        return True
    except ImportError:
        pass

    try:
        import fitz  # type: ignore

        merged_doc = fitz.open()
        try:
            for p in pdf_paths:
                with fitz.open(p) as src:
                    merged_doc.insert_pdf(src)
            merged_doc.save(out_tmp_pdf)
        finally:
            merged_doc.close()
        return True
    except ImportError:
        pass

    return False


def merge_comparison_pdfs(jobs: List[ModelJob], merged_pdf_path: str) -> int:
    """Combine all available per-model comparison PDFs into a single multi-page PDF.

    Uses a binary PDF merger (``pypdf``, ``PyPDF2``, or ``fitz``) when available,
    and otherwise renders the sorted comparison figures directly via
    ``matplotlib.backends.backend_pdf.PdfPages`` with zero extra dependencies.
    Individual per-model PDFs are kept untouched.
    """
    ready_jobs = sorted(
        (j for j in jobs if os.path.exists(j.out_pdf_path)),
        key=lambda j: j.rel_path,
    )
    if not ready_jobs:
        return 0

    os.makedirs(os.path.dirname(os.path.abspath(merged_pdf_path)), exist_ok=True)
    tmp_pdf = merged_pdf_path + ".tmp.pdf"
    page_count = 0
    try:
        pdf_paths = [j.out_pdf_path for j in ready_jobs]
        if _try_merge_existing_pdfs(pdf_paths, tmp_pdf):
            page_count = len(pdf_paths)
        else:
            plt.rcParams["figure.max_open_warning"] = 0
            with PdfPages(tmp_pdf) as pdf:
                for job in ready_jobs:
                    if not (os.path.exists(job.orig_path) and os.path.exists(job.out_mod_path)):
                        continue
                    orig = parse_and_validate_marcs(job.orig_path)
                    new_m = parse_and_validate_marcs(job.out_mod_path)
                    status_note = _read_mod_status_line(job.out_mod_path)
                    fig = _make_comparison_figure(job, orig, new_m, status_note)
                    try:
                        pdf.savefig(fig, dpi=150)
                    finally:
                        plt.close(fig)
                    page_count += 1

        if page_count == 0:
            if os.path.exists(tmp_pdf):
                os.remove(tmp_pdf)
            return 0
        os.replace(tmp_pdf, merged_pdf_path)
    except Exception:
        if os.path.exists(tmp_pdf):
            try:
                os.remove(tmp_pdf)
            except OSError:
                pass
        raise
    return page_count


def run_batch(args: argparse.Namespace) -> None:
    """Run all discovered MARCS models and immediately write per-model comparison PDFs."""
    t_batch0 = time.perf_counter()
    work_dir = os.path.dirname(os.path.abspath(__file__))
    original_dir = os.path.abspath(args.original_dir or os.path.join(work_dir, "original"))
    output_dir = os.path.abspath(args.output_dir or os.path.join(work_dir, "output"))

    if not os.path.isdir(original_dir):
        raise FileNotFoundError(f"Original models directory not found: {original_dir}")

    jobs, stats = discover_jobs(original_dir, output_dir, pattern=args.pattern, limit=args.limit)
    print("=" * 72)
    print(f"[Batch] Original dir: {original_dir}")
    print(f"[Batch] Output dir: {output_dir}")
    print(
        f"[Batch] Found {len(jobs)} MARCS jobs "
        f"(skipped: {stats['atlas_ap']} ap_* ATLAS9, {stats['empty']} empty, "
        f"{stats['unmatched']} unmatched, {stats['filtered']} filtered)"
    )
    print("=" * 72)
    if not jobs:
        return

    os.makedirs(output_dir, exist_ok=True)

    if not args.plots_only:
        gfall_path = os.path.join(work_dir, "gfall08oct17.dat")
        ensure_gfall_file(gfall_path)
        gfall_data = load_gfall_lines(gfall_path)
        use_gpu = not args.cpu

        cur_mol_key: Optional[Tuple[float, float]] = None
        cur_wl_nm: Optional[np.ndarray] = None
        cur_mol_tables = None

        cur_atom_key: Optional[Tuple[float, float, float, float, float]] = None
        cur_abund = None
        cur_atom_table = None

        summary_csv = os.path.join(output_dir, "batch_summary.csv")
        csv_fields = [
            "rel_path", "teff", "logg", "m_h", "alpha_m", "c_m", "vmicro", "mass_msun",
            "status", "converged", "n_iterations", "max_flux_err_pct", "max_div_err_pct",
            "elapsed_s", "error",
        ]
        n_done = 0
        n_skipped = 0
        n_conv = 0
        n_fail = 0

        with open(summary_csv, "w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=csv_fields)
            writer.writeheader()

            for i_job, job in enumerate(jobs, 1):
                # Resume support: reuse validated existing outputs unless --overwrite
                if not args.overwrite and os.path.exists(job.out_mod_path) and os.path.exists(job.out_atm_path):
                    try:
                        parse_and_validate_marcs(job.out_mod_path)
                        parse_and_validate_atlas9(job.out_atm_path)
                        note = _read_mod_status_line(job.out_mod_path)
                        if not os.path.exists(job.out_pdf_path):
                            save_model_comparison_pdf(job)
                            print(f"[{i_job}/{len(jobs)}] Generated missing PDF for {job.rel_path}")
                        else:
                            print(f"[{i_job}/{len(jobs)}] Skipping existing validated {job.rel_path} ({note})")
                        n_skipped += 1
                        writer.writerow(
                            {
                                "rel_path": job.rel_path,
                                "teff": job.teff,
                                "logg": job.logg,
                                "m_h": job.m_h,
                                "alpha_m": job.alpha_m,
                                "c_m": job.c_m,
                                "vmicro": job.vmicro,
                                "mass_msun": job.mass_msun,
                                "status": "SKIPPED_EXISTING",
                                "converged": "NOT" not in note if note else "",
                                "n_iterations": "",
                                "max_flux_err_pct": "",
                                "max_div_err_pct": "",
                                "elapsed_s": 0.0,
                                "error": "",
                            }
                        )
                        cf.flush()
                        continue
                    except Exception:
                        pass

                t_job0 = time.perf_counter()
                print("-" * 72)
                print(
                    f"[{i_job}/{len(jobs)}] Computing {job.rel_path} "
                    f"(Teff={job.teff:.0f} K, logg={job.logg:+.2f}, [M/H]={job.m_h:+.2f}, "
                    f"[a/M]={job.alpha_m:+.2f}, [C/M]={job.c_m:+.2f}, vt={job.vmicro:.1f} km/s, M={job.mass_msun:.1f})"
                )

                os.makedirs(os.path.dirname(os.path.abspath(job.out_log_path)), exist_ok=True)
                orig_stdout = sys.stdout
                with open(job.out_log_path, "w", encoding="utf-8") as log_fh:
                    sys.stdout = _TeeStream(orig_stdout, log_fh)
                    try:
                        wl_min_nm = 91.0 if job.teff > 3500.0 else 130.0
                        mol_key = (wl_min_nm, job.vmicro)
                        if mol_key != cur_mol_key:
                            cur_wl_nm, _ = build_wavelength_grid(
                                wl_min_nm=wl_min_nm, wl_max_nm=50000.0, resolving_power=10000.0
                            )
                            cur_mol_tables = load_molecular_opacities(
                                DEFAULT_MOLECULES, work_dir, cur_wl_nm, vmicro_kms=job.vmicro
                            )
                            cur_mol_key = mol_key
                            cur_atom_key = None

                        atom_key = (wl_min_nm, job.vmicro, job.m_h, job.alpha_m, job.c_m)
                        if atom_key != cur_atom_key:
                            cur_abund = build_abundances(m_h=job.m_h, alpha_m=job.alpha_m, c_m=job.c_m)
                            eos = EOSSolver(cur_abund)
                            cur_atom_table = AtomicOpacityTable.build(
                                gfall_data, cur_wl_nm, eos, cur_abund, vmicro_kms=job.vmicro
                            )
                            cur_atom_key = atom_key

                        model = solve_model_atmosphere(
                            Teff=job.teff,
                            logg=job.logg,
                            abund=cur_abund,
                            vmicro_kms=job.vmicro,
                            molecules=DEFAULT_MOLECULES,
                            wl_full_nm=cur_wl_nm,
                            atomic_table=cur_atom_table,
                            mol_tables=cur_mol_tables,
                            mass_msun=job.mass_msun,
                            use_gpu=use_gpu,
                        )

                        os.makedirs(os.path.dirname(os.path.abspath(job.out_mod_path)), exist_ok=True)
                        write_atlas9_model(model, job.out_atm_path)
                        parse_and_validate_atlas9(job.out_atm_path)
                        write_marcs_model(model, job.out_mod_path)
                        parse_and_validate_marcs(job.out_mod_path)
                        save_model_comparison_pdf(job)

                        elapsed = time.perf_counter() - t_job0
                        status_str = "CONVERGED" if model.converged else "NOT CONVERGED"
                        n_done += 1
                        if model.converged:
                            n_conv += 1
                        print(
                            f"[Batch] Done {job.rel_path} in {elapsed:.2f}s | {status_str} | "
                            f"max|flux|={model.max_flux_err_pct:.2f}%, max|div|={model.max_div_err_pct:.2f}% "
                            f"({model.n_iterations} iters) | PDF: {os.path.basename(job.out_pdf_path)}"
                        )
                        print(f"[Batch] Log written to: {job.out_log_path}")
                        writer.writerow(
                            {
                                "rel_path": job.rel_path,
                                "teff": job.teff,
                                "logg": job.logg,
                                "m_h": job.m_h,
                                "alpha_m": job.alpha_m,
                                "c_m": job.c_m,
                                "vmicro": job.vmicro,
                                "mass_msun": job.mass_msun,
                                "status": status_str,
                                "converged": model.converged,
                                "n_iterations": model.n_iterations,
                                "max_flux_err_pct": round(model.max_flux_err_pct, 4),
                                "max_div_err_pct": round(model.max_div_err_pct, 4),
                                "elapsed_s": round(elapsed, 2),
                                "error": "",
                            }
                        )
                        cf.flush()
                    except Exception as exc:
                        elapsed = time.perf_counter() - t_job0
                        n_fail += 1
                        print(f"[Batch] ERROR on {job.rel_path} after {elapsed:.2f}s: {exc}")
                        writer.writerow(
                            {
                                "rel_path": job.rel_path,
                                "teff": job.teff,
                                "logg": job.logg,
                                "m_h": job.m_h,
                                "alpha_m": job.alpha_m,
                                "c_m": job.c_m,
                                "vmicro": job.vmicro,
                                "mass_msun": job.mass_msun,
                                "status": "ERROR",
                                "converged": False,
                                "n_iterations": "",
                                "max_flux_err_pct": "",
                                "max_div_err_pct": "",
                                "elapsed_s": round(elapsed, 2),
                                "error": str(exc),
                            }
                        )
                        cf.flush()
                    finally:
                        sys.stdout = orig_stdout

        print("=" * 72)
        print(
            f"[Batch] Summary: computed={n_done} (converged={n_conv}), "
            f"skipped={n_skipped}, errors={n_fail}, csv={summary_csv}"
        )
    else:
        n_plotted = 0
        n_plot_skip = 0
        for job in sorted(jobs, key=lambda j: j.rel_path):
            if not os.path.exists(job.out_mod_path):
                continue
            if not args.overwrite and os.path.exists(job.out_pdf_path):
                n_plot_skip += 1
                continue
            save_model_comparison_pdf(job)
            n_plotted += 1
        print(f"[PDF] Rendered {n_plotted} per-model PDFs (skipped existing={n_plot_skip}).")

    if not args.no_merge_pdf:
        merged_pdf_path = os.path.abspath(
            args.merged_pdf or os.path.join(output_dir, "all_models_comparison.pdf")
        )
        n_merged = merge_comparison_pdfs(jobs, merged_pdf_path)
        if n_merged > 0:
            print(f"[PDF] Merged {n_merged} individual model PDFs into: {merged_pdf_path}")
        else:
            print("[PDF] No individual model PDFs found to merge.")

    tot = time.perf_counter() - t_batch0
    print(f"[Batch] Total elapsed time: {tot:.2f}s ({int(tot // 60)}m {tot % 60:.1f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SPHERA batch MARCS model atmosphere runner and per-model PDF comparison plotter."
    )
    parser.add_argument(
        "--original-dir", default=None, help="Directory with original .mod models (default: ./original)"
    )
    parser.add_argument(
        "--output-dir", default=None, help="Directory for computed outputs and PDFs (default: ./output)"
    )
    parser.add_argument(
        "--pattern", default=None, help="Optional filename glob filter, e.g. 'ms_t2800*'"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional max number of models to process"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Recompute even if output .atm, .mod, and .pdf already exist"
    )
    parser.add_argument(
        "--plots-only", action="store_true", help="Skip calculations and only generate per-model PDFs"
    )
    parser.add_argument(
        "--merged-pdf",
        default=None,
        help="Output path for merged multi-page PDF (default: <output_dir>/all_models_comparison.pdf)",
    )
    parser.add_argument(
        "--no-merge-pdf",
        action="store_true",
        help="Skip merging individual per-model PDFs into a single combined PDF",
    )
    parser.add_argument(
        "--cpu", action="store_true", help="Disable GPU acceleration and run on CPU"
    )
    args = parser.parse_args()
    run_batch(args)


if __name__ == "__main__":
    main()
