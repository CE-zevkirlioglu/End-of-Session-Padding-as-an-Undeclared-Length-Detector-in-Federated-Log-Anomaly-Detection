"""Shared core of the federated decision analysis: selection of the calibrated arrangement from a run file and its application to different splits.

Selection rule: the round by validation F1; the correction option and the threshold scheme by out-of-fold
validation F1. Test data is not used. In addition:

  force    some sessions are counted directly as alarms (for example by a session length or count signal; the same
           mechanism as the UNK policy). It is also applied on validation, so thresholds are selected again together
           with the signal.
  replace  the scores of some test sessions are replaced by scores computed with a remapped sequence.
           Validation is not touched and the selection does not change.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import threshold_schemes as E  # noqa: E402

CODES = Path(__file__).resolve().parents[1]
PAT = re.compile(r"^(iid|dir0\.5|dir0\.1|natural)_(head_sharing|local|fedavg)((?:\+sa)?(?:\+rs)?)-prior-ls(\d+)r(\d+)_s(\d+)\.json$")
BIG_RANK, BIG_SCORE = 10_000, 1e3
MT = {"head_sharing-r6": "Head sharing (6 rounds)", "fedavg-r6": "FedAvg, 6 rounds (same budget)", "fedavg-r50": "FedAvg, 50 rounds", "local-r6": "Local only (no model sharing)",
      "head_sharing+sa-r6": "Core + count-weighted aggregation", "head_sharing+rs-r6": "Core + restricted softmax", "head_sharing+sa+rs-r6": "Core + both",
      "fedavg+sa+rs-r6": "FedAvg 6 rounds + both"}


class Scores:
    """Score file of the run (large files may be split in two as <name>.npz and <name>_extra.npz)."""

    def __init__(self, path: Path):
        self.parts = [np.load(p) for p in (path, path.with_name(path.stem + "_extra.npz")) if p.exists()]

    def __getitem__(self, key: str):
        for z in self.parts:
            if key in z.files:
                return z[key]
        raise KeyError(key)

    def has(self, key: str) -> bool:
        return any(key in z.files for z in self.parts)


def get_scores(npz: Scores, t: int, split: str, n: str, force: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    mr = npz[f"r{t}__{split}__maxrank_alarm__{n}"].astype(np.int64)
    sc = npz[f"r{t}__{split}__score_alarm__{n}"].astype(np.float64)
    sc[(sc == -1.0) & (mr == -1)] = -np.inf
    if force is not None:
        mr[force], sc[force] = BIG_RANK, BIG_SCORE
    return mr, sc


class Run:
    """One run: data, validation folds and selection."""

    def __init__(self, path: str, scenario_cache: dict | None = None):
        f = Path(path)
        self.path, self.d = f, f.parent.name
        self.sc, base, variant, ls, R_, seed = PAT.match(f.name).groups()
        self.seed = int(seed)
        self.method = f"{base}{variant}-r{R_}"
        self.run = json.load(open(f, encoding="utf-8"))
        self.npz = Scores(f.with_suffix(".npz"))
        key = (self.d, self.sc, 0 if self.sc == "natural" else self.seed)
        if scenario_cache is not None and key in scenario_cache:
            self.S = scenario_cache[key]
        else:
            self.S = E.load_scenario(self.d, self.sc, self.seed)
            if scenario_cache is not None:
                scenario_cache[key] = self.S
        self.K, self.g_max = int(self.run["K"]), int(self.run["vocab"]) - 2
        self.splits = [s for s in ("validation", "test", "drift") if (self.S["splits"] == s).any()]
        self.sess = {s: np.flatnonzero(self.S["splits"] == s) for s in self.splits}
        self.y = {s: self.S["labels"][self.sess[s]] == 1 for s in self.splits}
        self.own = {s: self.S["client"][self.sess[s]] for s in self.splits}
        rng = np.random.default_rng(E.CV_SEED + 1000 * self.seed)
        self.cvf = []
        for _ in range(E.CV_REPEATS):
            f2 = np.zeros(len(self.y["validation"]), dtype=np.int8)
            for k in range(self.K):
                m = self.own["validation"] == k
                f2[m] = E.folds(self.y["validation"][m], rng)
            self.cvf.append(f2)
        self.meta = {"d": self.d, "sc": self.sc, "method": self.method, "seed": self.seed, "mb": float(self.run["cum_mb"][-1]), "prior_kb": self.run["prior_traffic_bytes"] / 1024,
                     "K": self.K, "V": int(self.run["vocab"])}
        self.names = list(self.run["options"])

    def select(self, force: dict[str, np.ndarray] | None = None, names: list[str] | None = None) -> dict:
        """Best round and rules for every (option, threshold scheme), followed by the selection rows.

        Returns: {"best": {(n, reg): {...}}, "choice": {"none": (n, reg), "sel-threshold": ..., "sel-prior": ..., "sel-calibrated": ...}}
        """
        fv = None if force is None else force.get("validation")
        yv, ov = self.y["validation"], self.own["validation"]
        names = names or self.names
        best = {}
        for n in names:
            per = {}
            for t in self.run["eval_rounds"]:
                mv, sv = get_scores(self.npz, t, "validation", n, fv)
                R = E.regimes_for_round(mv, sv, yv, ov, self.K, self.g_max, self.cvf)
                for reg in ("client", "shared"):
                    cv_, _ = E.evaluate(R[reg], mv, sv, yv, ov, self.K)
                    per[(t, reg)] = {"val_f1": E.f1_of(cv_), "cv_f1": R["_cv"][reg], "rules": R[reg]}
            for reg in ("client", "shared"):
                t_best = max(self.run["eval_rounds"], key=lambda t: (per[(t, reg)]["val_f1"], -t))
                best[(n, reg)] = {"round": t_best, **per[(t_best, reg)]}
        w0 = "client" if best[("none", "client")]["cv_f1"] > best[("none", "shared")]["cv_f1"] else "shared"
        n1 = max(names, key=lambda n: (best[(n, "client")]["cv_f1"], -names.index(n)))
        pairs = [(n, r) for n in names for r in ("client", "shared")]
        p2 = max(pairs, key=lambda p: (best[p]["cv_f1"], -pairs.index(p)))
        return {"best": best, "choice": {"none": ("none", "client"), "none-shared": ("none", "shared"), "sel-threshold": ("none", w0), "sel-prior": (n1, "client"), "sel-calibrated": p2}}

    def predict(self, sel: dict, cfg: tuple[str, str], split: str, force: dict | None = None, replace: dict | None = None) -> np.ndarray:
        """Session decisions of the selected configuration on one split.

        replace: {"idx": position within the split, "ok": which of these sessions get replaced scores (bool), "view": npz key suffix (e.g. "test@word")}
        """
        n, reg = cfg
        b = sel["best"][cfg]
        mt, st = get_scores(self.npz, b["round"], split, n, None if force is None else force.get(split))
        if replace is not None and len(replace["idx"]):
            mr_v = self.npz[f"r{b['round']}__{replace['view']}__maxrank_alarm__{n}"].astype(np.int64)
            sc_v = self.npz[f"r{b['round']}__{replace['view']}__score_alarm__{n}"].astype(np.float64)
            sc_v[(sc_v == -1.0) & (mr_v == -1)] = -np.inf
            ok = replace["ok"]
            mt[replace["idx"][ok]], st[replace["idx"][ok]] = mr_v[ok], sc_v[ok]
        pred = np.zeros(len(mt), dtype=bool)
        own = self.own[split]
        for k in range(self.K):
            mk = own == k
            if mk.any():
                pred[mk] = E.apply_rule(b["rules"][k], mt[mk], st[mk])
        return pred

    def score(self, pred: np.ndarray, split: str) -> dict:
        y, own = self.y[split], self.own[split]
        per = [E.conf(pred[own == k], y[own == k]) for k in range(self.K)]
        return {**E.metrics(np.sum(per, axis=0)), "worst": E.worst_client(per)}


def equivalence_p(diff: np.ndarray, delta: float = 1.0) -> float:
    from scipy import stats
    n, m, s = len(diff), diff.mean(), diff.std(ddof=1)
    if n < 2 or s == 0:
        return float("nan")
    se = s / np.sqrt(n)
    return float(max(1 - stats.t.cdf((m + delta) / se, n - 1), stats.t.cdf((m - delta) / se, n - 1)))


def sgn(x: float, nd: int = 2) -> str:
    return ("+" if x >= 0 else "−") + E.tr(abs(x), nd)


def pm(diff) -> str:
    diff = np.asarray(diff, dtype=float)
    return ("+" if diff.mean() >= 0 else "−") + E.tr(abs(diff.mean())) + " ± " + E.tr(diff.std())


def pval(a, b) -> float:
    from scipy import stats
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or np.std(a - b) == 0:
        return float("nan")
    return float(stats.ttest_rel(a, b).pvalue)
