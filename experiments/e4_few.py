"""E4. A new question with a few marked answers: how many marks, and which answers first?

design:  python experiments/e4_few.py potion design      settings are chosen here, on 8 questions
final:   python experiments/e4_few.py potion final       the chosen settings, on the 7 other questions and (for information) on all 15
"""

import itertools
import json
import sys
import warnings

import numpy as np
import pandas as pd

from common import DESIGN, FINAL, QS, ROOT, Clock, boot, by_option, labels_of, save, table
from reader.embed import stored
from reader.few import choose, features, fit

warnings.filterwarnings("ignore")
emb, step = sys.argv[1], sys.argv[2]
t = table()
V = stored(emb)
NS = [0, 5, 10, 20, 40, 80, 160, 320]


class Q:
    """One question: pool (students who may be marked) and test students, with everything that does not depend on the settings."""

    def __init__(self, q):
        self.q, g = q, t[t.q == q]
        prior = pd.read_pickle(ROOT / "models" / f"prior_{emb}_{q}.pkl")
        self.labels = list(prior.columns)
        code = {l: i for i, l in enumerate(self.labels)}
        opts = {o: i for i, o in enumerate(sorted(g.plain.unique()))}
        pool, te = g[g.part != "test"], g[g.part == "test"]
        self.y, self.yt = pool.label.map(code).values, te.label.map(code).values
        o, ot = pool.plain.map(opts).values, te.plain.map(opts).values
        self.options = o
        self.P, self.Pt = prior.loc[pool.index].values, prior.loc[te.index].values
        self.Xa = features(V[pool.index], o, len(opts), self.P)
        self.Xt = features(V[te.index], ot, len(opts), self.Pt)
        # the same without anything from the matcher: for the comparison "marks only"
        self.Za = features(V[pool.index], o, len(opts), self.P, size_prior=0.0)
        self.Zt = features(V[te.index], ot, len(opts), self.Pt, size_prior=0.0)
        self.student = te.student.values
        self.option_hit = np.array([by_option(q, x) == l for x, l in zip(te.plain, te.label)])
        # only a part of the pool is kept for the soft marks and for choosing (a school year of one question): 600 answers
        k = np.random.RandomState(7).permutation(len(pool))[:600]
        self.y, self.options, self.P, self.Xa, self.Za = self.y[k], self.options[k], self.P[k], self.Xa[k], self.Za[k]

    def marks_only(self, marked, C, seed=0):
        """Accuracy of a model that gets the marks but neither the teacher's lines nor the matcher."""
        X, P, n = np.vstack([self.Za, self.Zt]), np.vstack([self.P, self.Pt]), len(self.Za)
        marked = np.asarray(marked, int)
        p = fit(X, P, marked, self.y[marked], 0, C, soft_rows=np.arange(n), seed=seed)[n:]
        return float((p.argmax(1) == self.yt).mean())

    def predict(self, marked, strength, C, seed=0):
        X, P = np.vstack([self.Xa, self.Xt]), np.vstack([self.P, self.Pt])
        n = len(self.Xa)
        # soft marks come from the pool only
        marked = np.asarray(marked, int)
        return fit(X, P, marked, self.y[marked], strength, C, soft_rows=np.arange(n), seed=seed)


def hits(d, marked, strength, C, seed=0):
    p = d.Pt if len(marked) == 0 else d.predict(marked, strength, C, seed)[len(d.Xa):]
    return p.argmax(1) == d.yt


def acc(d, marked, strength, C, seed=0):
    return float(hits(d, marked, strength, C, seed).mean())


def pick(d, how, n, strength, C, seed):
    if n == 0:
        return np.array([], int)
    refit = lambda got: d.predict(np.array(got), strength, C, seed)[:len(d.Xa)]
    return choose(how, n, d.Xa, d.P, d.options, seed, refit)


if step == "design":
    D, clock, rows = [Q(q) for q in DESIGN], Clock(), []
    for strength, C in itertools.product([0, 5, 10, 20, 40], [3.0, 10.0, 30.0]):
        for n in (10, 20, 40, 80):
            a = [np.mean([acc(d, pick(d, "random", n, strength, C, s), strength, C, s) for s in range(3)]) for d in D]
            rows.append({"strength": strength, "C": C, "n": n, "acc": 100 * float(np.mean(a))})
        print(strength, C, [round(r["acc"], 1) for r in rows[-4:]], clock(), flush=True)
    x = pd.DataFrame(rows)
    best = x[x.n.isin([20, 40])].groupby(["strength", "C"]).acc.mean().idxmax()
    print("chosen", best)
    how = []
    for h in ["random", "options", "clusters", "least sure"]:
        for n in (10, 20, 40, 80):
            a = [np.mean([acc(d, pick(d, h, n, best[0], best[1], s), best[0], best[1], s) for s in range(3)]) for d in D]
            how.append({"how": h, "n": n, "acc": 100 * float(np.mean(a))})
        print(h, [round(r["acc"], 1) for r in how[-4:]], clock(), flush=True)
    hb = pd.DataFrame(how)
    hbest = hb[hb.n.isin([20, 40])].groupby("how").acc.mean().idxmax()
    save(f"e4_design_{emb}.json", {"grid": rows, "strength": best[0], "C": best[1], "how": how, "chosen_how": hbest, "zero": float(100 * np.mean([acc(d, [], 0, 1) for d in D]))})
    print("chosen", hbest)
else:
    s0 = json.loads((ROOT / "results" / f"e4_design_{emb}.json").read_text())
    strength, C, best = s0["strength"], s0["C"], s0["chosen_how"]
    clock, out, keep = Clock(), [], []
    for q in QS:
        d = Q(q)
        H = {n: [] for n in NS}
        for how in dict.fromkeys(["random", best]):
            for s in range(5):
                order = pick(d, how, 320 if how == "random" else 160, strength, C, s)  # marks are asked for in this order
                for n in NS:
                    if n > len(order):
                        continue
                    m = order[:n]
                    h = hits(d, m, strength, C, s)
                    if how == best:
                        H[n].append(h)
                    out.append({"q": q, "n": n, "how": how, "seed": s, "acc": 100 * float(h.mean()), "acc_no_matcher": 100 * d.marks_only(m, C, s) if n else np.nan})
        keep.append(pd.DataFrame({"q": q, "student": d.student, "option": d.option_hit.astype(float), **{f"t{n}": np.mean(H[n], axis=0) for n in (0, 10, 20, 40)}}))
        print(q, "design" if q in DESIGN else "FINAL", clock(), flush=True)
    x = pd.DataFrame(out)
    res = {}
    for part, qs in (("design", DESIGN), ("final", FINAL), ("all", QS)):
        z = x[x.q.isin(qs)].groupby(["how", "n"])[["acc", "acc_no_matcher"]].mean()
        res[part] = {f"{h}|{n}": {k: float(v) for k, v in r.items()} for (h, n), r in z.iterrows()}
        print(part); print(z.round(1).unstack(0))
    res["per_question"] = {f"{q}|{h}|{n}": float(v) for (q, h, n), v in x.groupby(["q", "how", "n"]).acc.mean().items()}
    k = pd.concat(keep)
    for part, qs in (("final", FINAL), ("all", QS)):
        z = k[k.q.isin(qs)]
        res[f"boot_{part}"] = {f"{n} marks minus options": boot(z.student, z[f"t{n}"], z.option) for n in (0, 10, 20, 40)}
        res[f"boot_{part}"]["20 marks minus 0 marks"] = boot(z.student, z.t20, z.t0)
        print(part, {a: (round(b["diff"], 1), [round(x, 1) for x in b["diff_ci"]]) for a, b in res[f"boot_{part}"].items()})
    res["settings"] = {"strength": strength, "C": C, "how": best}
    save(f"e4_few_{emb}.json", res)
