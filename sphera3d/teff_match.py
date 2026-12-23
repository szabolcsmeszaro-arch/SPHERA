"""Matching the 3D Teff to the input Teff by adjusting the bottom entropy (RunConfig.match_teff; box in a star).

Teff of a box in a star is a result: it follows from the entropy s_bottom of the gas that rises through the bottom. With
match_teff = True the run corrects s_bottom in steps, each one like the start of a new model:

* measure: the mean Teff over the relaxation test window (relax.py), once the window is full (relax_window_turnovers since
  the start or the last correction / re-centring), Teff has no trend and its mean is well determined. A miss larger than
  match_teff_tol and than EARLY_SIGMA x its statistical error is corrected at once, without waiting for the other criteria;
* accept: when all relaxation criteria are met, a miss up to match_teff_tol (or up to its statistical error, if that is
  larger) ends the matching; a larger one is corrected;
* correct: d ln s = -ln(Teff / Teff_input) / k with k = d ln Teff / d ln s, at most MAX_DLNS per step. k = K_FIRST at first,
  then measured from the pairs (s, Teff) of this run (interpolated once they bracket the input Teff);
* apply (Hydro3D.shift_entropy): the inflow adiabat and the gas already in the convective part of the box, whose old
  entropy would otherwise have to be flushed out first. The test window starts again after it.

A continuous controller (as in the star-in-a-box model) would not do: the surface answers a change of the bottom entropy
only after about a turnover, and with s drifting all the time the model would never be steady. No corrections are made during
the averaging phase; at most MAX_STEPS in a run.
"""

import json
import math
from typing import List, Optional, Tuple

K_FIRST = 1.0                      # d ln Teff / d ln s before it is measured (32^3 and 64^3 Sun boxes: 0.74, 0.80)
K_RANGE = (0.5, 5.0)               # a measured value is kept within this range
K_MIN_DLNS = 2.0e-3                # smallest difference in ln s from which k is measured
MAX_DLNS = 0.02                    # largest change of ln s in one step
MAX_STEPS = 8
EARLY_SIGMA = 2.0


class TeffMatcher:
    def __init__(self, teff: float, tol: float, s: float):
        self.teff, self.tol, self.s = float(teff), float(tol), float(s)
        self.steps: List[dict] = []         # corrections: t_s, s_old, s_new, teff_K, teff_error_K, k
        self.gave_up = False
        self.note: Optional[str] = None     # message of the last check

    def k(self, s: float, teff: float) -> float:
        """d ln Teff / d ln s from this measurement and an earlier one: the closest one on the other side of the input
        Teff if there is one (the new s then lies between the two), else the one farthest away in s."""
        across = [math.log(teff / c["teff_K"]) / math.log(s / c["s_old"]) for c in
                  sorted(self.steps, key=lambda c: abs(math.log(s / c["s_old"])))
                  if (c["teff_K"] - self.teff) * (teff - self.teff) < 0.0 and abs(math.log(s / c["s_old"])) >= K_MIN_DLNS]
        if across and across[0] > 0.0:
            return across[0]
        far = max(self.steps, key=lambda c: abs(math.log(s / c["s_old"])), default=None)
        if far is None or abs(math.log(s / far["s_old"])) < K_MIN_DLNS:
            return self.steps[-1]["k"] if self.steps else K_FIRST
        return min(max(math.log(teff / far["teff_K"]) / math.log(s / far["s_old"]), K_RANGE[0]), K_RANGE[1])

    def check(self, ev: dict) -> Optional[Tuple[float, float]]:
        """(new s, k) if the entropy has to be corrected after the evaluation ev of the test window, else None."""
        self.note = None
        T, err = ev["teff_mean"], ev["teff_sem"]
        if self.gave_up or not (math.isfinite(T) and math.isfinite(err) and T > 0.0):
            return None
        if not all(ev["crit"][c]["ok"] for c in ("teff_trend", "teff_error", "duration")):
            return None
        miss = T - self.teff
        if abs(miss) <= max(self.tol, err if ev["relaxed"] else EARLY_SIGMA * err):
            if ev["relaxed"]:
                self.note = (f"Teff matching: Teff = {T:.1f} +/- {err:.1f} K, {miss:+.1f} K from the input: accepted "
                             f"(tolerance {self.tol:g} K) with s_bottom = {self.s:.5e} erg/g/K after {len(self.steps)} "
                             "correction(s)")
            return None
        if len(self.steps) >= MAX_STEPS:
            self.give_up(f"Teff is still {miss:+.1f} K from the input after {MAX_STEPS} corrections")
            return None
        k = self.k(self.s, T)
        dlns = min(max(-math.log(T / self.teff) / k, -MAX_DLNS), MAX_DLNS)
        return self.s * math.exp(dlns), k

    def give_up(self, why: str) -> None:
        self.gave_up = True
        self.note = f"WARNING: Teff matching stopped: {why}; the run goes on with s_bottom = {self.s:.5e} erg/g/K"

    def corrected(self, t: float, s_new: float, k: float, ev: dict) -> None:
        self.steps.append({"t_s": float(t), "s_old": self.s, "s_new": float(s_new), "teff_K": float(ev["teff_mean"]),
                           "teff_error_K": float(ev["teff_sem"]), "k": float(k)})
        self.s = float(s_new)

    # ---------------------------------------------------------------- restart, summary
    def state(self) -> str:
        return json.dumps({"s": self.s, "steps": self.steps, "gave_up": self.gave_up})

    def load(self, text: str) -> None:
        d = json.loads(text)
        self.s, self.steps, self.gave_up = float(d["s"]), list(d["steps"]), bool(d["gave_up"])

    def summary(self, teff_final: float) -> dict:
        return {"tolerance_K": self.tol, "teff_input_K": self.teff, "final_miss_K": teff_final - self.teff,
                "matched": abs(teff_final - self.teff) <= self.tol, "gave_up": self.gave_up, "corrections": self.steps}
