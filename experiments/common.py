"""Shared parts of the experiments."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reader.data import load  # noqa: E402
from reader.mistakes import QUESTIONS, by_option, mistakes_of, plain  # noqa: E402

QS = sorted(QUESTIONS)
DESIGN, FINAL = QS[0::2], QS[1::2]  # every choice for new questions is made on DESIGN only


def table() -> pd.DataFrame:
    t = load()
    t["plain"] = t.option.map({o: plain(o) for o in t.option.unique()})
    t["kind"] = t.label.where(t.label.isin(["Correct", "Unclear"]), "Mistake")
    return t


def labels_of(q: int) -> list[str]:
    return ["Correct", "Unclear"] + [m.code for m in mistakes_of(q)]


def kind(labels) -> np.ndarray:
    x = np.asarray(labels, dtype=object)
    return np.where((x == "Correct") | (x == "Unclear"), x, "Mistake")


def scores(q, y, p) -> dict:
    """q, y, p: question, true label, predicted label of every answer."""
    q, y, p = np.asarray(q), np.asarray(y, dtype=object), np.asarray(p, dtype=object)
    ky, kp = kind(y), kind(p)
    hit = y == p
    ours, true = kp == "Mistake", ky == "Mistake"
    key_y, key_p = np.array([f"{a}|{b}" for a, b in zip(q, y)]), np.array([f"{a}|{b}" for a, b in zip(q, p)])
    n = pd.Series(key_y).value_counts()
    big = n[n >= 10].index.tolist()
    return {
        "n": int(len(y)), "right_group": 100 * hit.mean(), "macro_f1": 100 * f1_score(key_y, key_p, labels=big, average="macro", zero_division=0), "kind_f1": 100 * f1_score(ky, kp, average="macro"),
        "mistakes_found": 100 * hit[true].mean() if true.any() else np.nan, "mistake_precision": 100 * hit[ours].mean() if ours.any() else np.nan,
    }


def boot(student, *hits, n=1000, seed=0):
    """Bootstrap over students: 95% intervals of the mean of each 0/1 array and of the difference first minus second."""
    student = np.asarray(student)
    u, inv = np.unique(student, return_inverse=True)
    sums = [np.bincount(inv, weights=np.asarray(h, float), minlength=len(u)) for h in hits]
    cnt = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(n):
        w = np.bincount(rng.randint(0, len(u), len(u)), minlength=len(u))
        out.append([100 * (s * w).sum() / (cnt * w).sum() for s in sums])
    out = np.array(out)
    lo, hi = np.percentile(out, [2.5, 97.5], axis=0)
    res = {"ci": [[float(a), float(b)] for a, b in zip(lo, hi)]}
    if len(hits) > 1:
        d = out[:, 0] - out[:, 1]
        res["diff"] = float(100 * (np.mean(hits[0]) - np.mean(hits[1])))
        res["diff_ci"] = [float(x) for x in np.percentile(d, [2.5, 97.5])]
    return res


def save(name: str, obj) -> None:
    (ROOT / "results" / name).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self) -> float:
        return round(time.time() - self.t, 1)
