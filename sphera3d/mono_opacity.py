"""Narrow-band opacities at the wavelengths of the multi-wavelength figure (viz_extra.py), from SPHERA's opacities.

The bins of opacity_bins.py group wavelengths by formation depth, so none of them is "the opacity at 550 nm". Until
2026-12-23 the figure used the bin with the lowest opacity as such, scaled with an H- fit: in the Arcturus reference
model it is 2.5 times too low at 550 nm and 5 times at 350 nm (at tau_Ross = 1), so the UV and visible light came from
layers 600-1000 K too hot. Here every band has its own table:

* a k-distribution per band: at every (T, P_gas) the monochromatic opacities (continuum + atomic lines + molecules,
  absorption + scattering) of the band are sorted and split into N_G groups of equal size; each group has its
  geometric mean. The band intensity is the mean of the N_G intensities (correlated k), so line cores and the
  continuum between them form at their own depths;
* LTE source function B_lambda(T) at the band's nominal wavelength (scattering counts as absorption).

Checked against the full spectrum (680 wavelengths, 380-780 nm) of a 64^3 Arcturus snapshot: luminance correlation
0.99, visible band intensities within 15%, mean colour within 5/255. CO band at 4.65 um in the 1D Arcturus model, against
its 600 single wavelengths: intensity within 1%, mean formation height within 1 Mm.
"""

import hashlib
import os
import time
from typing import Tuple

import numpy as np

N_G = 4
# nominal wavelength [nm]: band edges [nm]. The 7 visible bands (380-650) tile 365-675 nm: they carry the RGB image.
BANDS_NM: Tuple[Tuple[float, float, float], ...] = (
    (350.0, 340.0, 360.0),
    (380.0, 365.0, 410.0), (440.0, 410.0, 460.0), (480.0, 460.0, 500.0), (520.0, 500.0, 535.0),
    (550.0, 535.0, 575.0), (600.0, 575.0, 625.0), (650.0, 625.0, 675.0),
    (800.0, 780.0, 820.0), (1000.0, 975.0, 1025.0), (1250.0, 1225.0, 1275.0),
    (1640.0, 1615.0, 1665.0), (2000.0, 1970.0, 2030.0), (2200.0, 2170.0, 2230.0),
    (3700.0, 3600.0, 3800.0), (4650.0, 4500.0, 4800.0),       # 4650: the CO fundamental band (M band)
)


class MonoOpacity:
    """ln_kappa (n_band x N_G, n_T, n_P) [cm^2/g] on uniform log10 T, log10 P_gas grids."""

    def __init__(self, lT, lP, ln_kappa):
        self.lT = np.asarray(lT, dtype=np.float64)
        self.lP = np.asarray(lP, dtype=np.float64)
        self.ln_kappa = np.asarray(ln_kappa, dtype=np.float64)
        self._dev = None

    def kappa(self, xp, i_band: int, i_g: int, T, P):
        """Mass opacity [cm^2/g] of group i_g of band i_band at (T, P), on the device of xp."""
        from .opacity_bins import BinnedOpacity

        if self._dev is None or self._dev[0] is not xp:
            self._dev = (xp, xp.asarray(self.ln_kappa))
        m = i_band * N_G + i_g
        tab = BinnedOpacity(self.lT, self.lP, self._dev[1][m:m + 1], None, None, [])
        return tab.kappa(xp, T, P)[0]


def _groups(chi: np.ndarray) -> np.ndarray:
    """(n, n_lambda) opacities of one band -> (n, N_G) geometric means of the sorted, equal-sized groups."""
    lk = np.log(np.maximum(np.sort(chi, axis=1), 1e-300))
    cut = [round(lk.shape[1] * g / N_G) for g in range(N_G + 1)]
    return np.stack([lk[:, cut[g]:cut[g + 1]].mean(axis=1) for g in range(N_G)], axis=1)


def build_mono_opacities(cfg, abund, eos, xp, on_gpu: bool, cache_dir: str, lT, lP, spec=None) -> MonoOpacity:
    """The table on every second point of the binned opacities' (log T, log P_gas) grid, from cache_dir or computed
    once per star (about a minute); spec: wavelength grid and line tables from build_reference_model (loaded here if None)."""
    from .opacity_bins import _ref_key, _spectrum

    lT, lP = np.asarray(lT, dtype=np.float64)[::2], np.asarray(lP, dtype=np.float64)[::2]
    items = (_ref_key(cfg), BANDS_NM, N_G, len(lT), len(lP), [round(float(v), 6) for v in (lT[0], lT[-1], lP[0], lP[-1])],
             "mono_v1")
    path = os.path.join(cache_dir, f"mono_opacity_{hashlib.sha1(repr(items).encode()).hexdigest()[:16]}.npz")
    if os.path.exists(path):
        with np.load(path) as f:
            return MonoOpacity(f["lT"], f["lP"], f["ln_kappa"])

    t0 = time.time()
    print(f"[3D-OPA] Opacities of the {len(BANDS_NM)} bands of the multi-wavelength figure (once per star) ...")
    if spec is None:
        spec = _spectrum(cfg, abund, eos, on_gpu)
    wl = np.asarray(spec["wl"])
    if on_gpu:
        from sphera.gpu_kernels import GPUOpacityEngine
        engine = GPUOpacityEngine(wl, eos, spec["atomic"], spec["mols"])
    else:
        from sphera.solver import OpacityEngine
        engine = OpacityEngine(wl, eos, spec["atomic"], spec["mols"])
    sel = [np.nonzero((wl >= lo) & (wl < hi))[0] for _, lo, hi in BANDS_NM]
    if min(len(s) for s in sel) < N_G:
        raise ValueError("the wavelength grid is too coarse for the bands of the multi-wavelength figure")
    TT, PP = np.meshgrid(10.0 ** lT, 10.0 ** lP, indexing="ij")
    Tf, Pf = TT.ravel(), PP.ravel()
    states = eos.solve_batch(Tf, Pf, with_thermo=False, raise_on_fail=False)
    lnk = np.full((len(Tf), len(BANDS_NM) * N_G), np.nan)
    idx = np.nonzero([s.converged for s in states])[0]
    for c0 in range(0, len(idx), 96):
        ii = idx[c0:c0 + 96]
        sts = [states[i] for i in ii]
        if on_gpu:
            k, s = engine.all_layers_gpu(Tf[ii], Pf[ii], sts, stride=1)
            chi = xp.asnumpy(k + s)
        else:
            k, s = engine.all_layers(Tf[ii], Pf[ii], sts, stride=1)
            chi = k + s
        ln_rho = np.log([s_.rho for s_ in sts])[:, None]
        lnk[ii] = np.concatenate([_groups(chi[:, j]) for j in sel], axis=1) - ln_rho
    lnk = lnk.reshape(len(lT), len(lP), -1)
    # unconverged EOS points: the nearest good pressure of the same T, then the nearest good T row
    good = np.all(np.isfinite(lnk), axis=2)
    if not good.any():
        raise ValueError("no temperature row has a converged EOS point")
    for it in np.nonzero(good.any(axis=1) & ~good.all(axis=1))[0]:
        g = np.nonzero(good[it])[0]
        for ip in np.nonzero(~good[it])[0]:
            lnk[it, ip] = lnk[it, g[np.argmin(np.abs(g - ip))]]
    rows = np.nonzero(good.any(axis=1))[0]
    for it in np.nonzero(~good.any(axis=1))[0]:
        lnk[it] = lnk[rows[np.argmin(np.abs(rows - it))]]
    out = MonoOpacity(lT, lP, np.moveaxis(lnk, 2, 0))
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, lT=out.lT, lP=out.lP, ln_kappa=out.ln_kappa)
    os.replace(tmp, path)
    print(f"[3D-OPA] Band opacities built in {time.time() - t0:.0f}s")
    return out
