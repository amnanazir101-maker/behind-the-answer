"""E5. Known questions, more detail: the app's reader, "not sure", right answer with a wrong reason, spelling noise, how many marks a question needs.

python experiments/e5_known2.py
"""

import random
import warnings

import numpy as np
import pandas as pd

from common import DESIGN, FINAL, QS, Clock, boot, by_option, kind, labels_of, save, scores, table
from reader.known import KnownReader

warnings.filterwarnings("ignore")
t = table()
tr, va, te = t[t.part == "train"], t[t.part == "val"], t[t.part == "test"]
clock, out = Clock(), {}


def fit(q, a, **kw):
    return KnownReader(labels_of(q), sorted(t[t.q == q].plain.unique()), **kw).fit(a.reason, a.plain, a.label)


readers = {q: fit(q, tr[tr.q == q]) for q in QS}
out["seconds_to_train_all_15"] = clock()


def read(b, change=None):
    parts = []
    for q in QS:
        g = b[b.q == q]
        r = g.reason if change is None else g.reason.map(change)
        p = readers[q].proba(r, g.plain)
        p.index = g.index
        parts.append(pd.DataFrame({"pred": p.idxmax(axis=1), "conf": p.max(axis=1)}))
    return pd.concat(parts).loc[b.index]


# 1. test students
clock = Clock()
p = read(te)
out["ms_per_answer"] = 1000 * clock() / len(te)
hit = (p.pred.values == te.label.values)
om = np.array([by_option(q, o) for q, o in zip(te.q, te.plain)], dtype=object)
out["test"] = scores(te.q, te.label, p.pred)
out["option_map"] = scores(te.q, te.label, om)
out["boot"] = boot(te.student, hit, om == te.label.values)
out["per_question"] = {int(q): {"reader": 100 * float(hit[(te.q == q).values].mean()), "option_map": 100 * float((om == te.label.values)[(te.q == q).values].mean()), "n": int((te.q == q).sum())} for q in QS}
print("test", {k: round(v, 1) for k, v in out["test"].items()}, "option map", {k: round(v, 1) for k, v in out["option_map"].items()}, out["boot"], flush=True)

# 2. "not sure": only the surest answers are sorted, the rest goes to the teacher. The limit is chosen on the validation students
v = read(va)
vh = (v.pred.values == va.label.values)
out["not_sure"] = []
for target in (0.90, 0.95):
    for lim in np.arange(0.30, 1.0, 0.01):
        k = v.conf.values >= lim
        if k.sum() and vh[k].mean() >= target:
            break
    k = p.conf.values >= lim
    out["not_sure"].append({"target": target, "limit": float(lim), "read_by_tool": 100 * float(k.mean()), "right_group": 100 * float(hit[k].mean()), "left_for_teacher_right_group": 100 * float(hit[~k].mean())})
out["coverage_curve"] = [{"read": c, "right": 100 * float(hit[np.argsort(-p.conf.values)[: int(len(hit) * c / 100)]].mean())} for c in range(10, 101, 10)]
print("not sure", out["not_sure"], flush=True)

# 3. right answer, wrong or missing reason: what a tick hides
r = te.right.values == 1
ky, kp = kind(te.label.values), kind(p.pred.values)
flag, true = r & (kp != "Correct"), r & (ky != "Correct")
out["right_but_not_understood"] = {"n_right": int(r.sum()), "true": int(true.sum()), "flagged": int(flag.sum()), "found": 100 * float((flag & true).sum() / true.sum()), "precision": 100 * float((flag & true).sum() / flag.sum())}
fm, tm = r & (kp == "Mistake"), r & (ky == "Mistake")
out["right_but_mistake"] = {"true": int(tm.sum()), "flagged": int(fm.sum()), "found": 100 * float((fm & tm).sum() / max(tm.sum(), 1)), "precision": 100 * float((fm & tm).sum() / max(fm.sum(), 1))}
w = te.right.values == 0
out["wrong_answers"] = {"n": int(w.sum()), "right_group_reader": 100 * float(hit[w].mean()), "right_group_option": 100 * float((om == te.label.values)[w].mean())}
print("right but", out["right_but_not_understood"], out["right_but_mistake"], out["wrong_answers"], flush=True)


# 4. children write with mistakes: random spelling noise
def noise(rate):
    rng = random.Random(0)

    def f(s):
        c = list(s)
        for i in range(len(c)):
            if c[i].isalpha() and rng.random() < rate:
                k = rng.random()
                if k < 0.33:
                    c[i] = ""
                elif k < 0.66:
                    c[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")
                else:
                    c[i] = c[i] * 2
        return "".join(c)
    return f


out["spelling_noise"] = {}
for rate in (0.05, 0.10, 0.20):
    x = read(te, noise(rate))
    out["spelling_noise"][rate] = 100 * float((x.pred.values == te.label.values).mean())
print("noise", out["spelling_noise"], flush=True)

# 5. how many marked answers of the question are needed (random, words + option)
out["marks_curve"] = {}
for n in (20, 50, 100, 200, 400, 800, 1600):
    res = []
    for q in QS:
        a, b = tr[tr.q == q], te[te.q == q]
        for s in range(2):
            z = a.sample(min(n, len(a)), random_state=s)
            if z.label.nunique() < 2:
                continue
            pr = fit(q, z).proba(b.reason, b.plain).idxmax(axis=1).values
            res.append((q, 100 * float((pr == b.label.values).mean())))
    per = pd.DataFrame(res, columns=["q", "a"]).groupby("q").a.mean()
    out["marks_curve"][n] = float(per.mean())
    out.setdefault("marks_curve_final", {})[n] = float(per[per.index.isin(FINAL)].mean())
    out.setdefault("marks_curve_design", {})[n] = float(per[per.index.isin(DESIGN)].mean())
    print("marks", n, round(out["marks_curve"][n], 1), flush=True)
for part, qs in (("final", FINAL), ("design", DESIGN)):
    out[f"full_{part}"] = float(np.mean([out["per_question"][int(q)]["reader"] for q in qs]))
    out[f"option_{part}"] = float(np.mean([out["per_question"][int(q)]["option_map"] for q in qs]))
out["full_mean_over_questions"] = float(np.mean([v["reader"] for v in out["per_question"].values()]))
out["option_mean_over_questions"] = float(np.mean([v["option_map"] for v in out["per_question"].values()]))
save("e5_known2.json", out)
print("mean over questions: reader", round(out["full_mean_over_questions"], 1), "option map", round(out["option_mean_over_questions"], 1))
