"""E3. A NEW question: not one answer of it has been marked.   Everything is trained on the other 14 questions and on other students.

python experiments/e3_new.py potion [--words] [--names]      --names: the mistakes are described by a few words only
"""

import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import DESIGN, FINAL, QS, ROOT, Clock, boot, by_option, labels_of, save, scores, table
from reader.embed import embed, stored
from reader.match import Matcher, Pairs

warnings.filterwarnings("ignore")
t = table()
emb = sys.argv[1] if len(sys.argv) > 1 else "potion"
names_only, with_words = "--names" in sys.argv, "--words" in sys.argv
V = stored(emb)
pairs = Pairs(lambda x: embed(x, emb), names_only)
tr, te = t[t.part == "train"], t[t.part == "test"]


def typical(q, kinds, opts):
    """From a three-way guess (Correct / Unclear / Mistake) to a group: the mistake that the option stands for."""
    out = []
    for k, o in zip(kinds, opts):
        if k != "Mistake":
            out.append(k)
        else:
            e = by_option(q, o)
            out.append(e if e not in ("Correct", "Unclear") else next(x for x in labels_of(q) if x not in ("Correct", "Unclear")))
    return out


feat = {}
for q in QS:  # the features of a pair do not depend on the training data, so they are made once
    x = t[t.q == q]
    feat[q] = pd.Series(range(len(x)), index=x.index), pairs.features(q, x.reason.tolist(), x.plain.tolist(), V[x.index])


def F(g):
    pos, f = feat[g.q.iloc[0]]
    return f[pos[g.index].values]


rows, keep, clock = {}, [], Clock()
for q in QS:
    g, spec = te[te.q == q], pairs.specs[q]
    rows.setdefault("option map", {})[q] = [by_option(q, o) for o in g.plain]
    # similarity of the reason to the teacher's lines, no training at all (the option is not used)
    sim = V[g.index] @ spec.L.T
    sim[:, 1] = (V[g.index] @ pairs.guess.T).max(axis=1)
    rows.setdefault("closest line", {})[q] = [spec.labels[j] for j in sim.argmax(axis=1)]
    o = tr[tr.q != q]
    if with_words:  # a three-way model on the words of the other questions
        w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        A, B = w.fit_transform(o.reason.str.lower()), w.transform(g.reason.str.lower())
        m = LogisticRegression(C=2, max_iter=100, class_weight="balanced").fit(hstack([A, csr_matrix(o[["right"]].values.astype(float))]).tocsr(), o.kind)
        rows.setdefault("words, other questions", {})[q] = typical(q, m.predict(hstack([B, csr_matrix(g[["right"]].values.astype(float))]).tocsr()), g.plain)
    # the matcher, trained on the other 14 questions
    m = Matcher().fit([(pairs.specs[k].labels, F(x), x.label.values) for k, x in o.groupby("q")])
    x = t[t.q == q]
    prior = pd.DataFrame(m.proba(F(x)), columns=spec.labels, index=x.index)
    if not names_only:
        prior.to_pickle(ROOT / "models" / f"prior_{emb}_{q}.pkl")
    rows.setdefault("matcher", {})[q] = prior.loc[g.index].idxmax(axis=1).tolist()
    hit = {k: np.array(v[q], dtype=object) == g.label.values for k, v in rows.items()}
    keep.append(pd.DataFrame({"q": q, "student": g.student.values, **{k: h.astype(int) for k, h in hit.items()}}))
    print(q, "design" if q in DESIGN else "FINAL ", {k: round(100 * float(h.mean()), 1) for k, h in hit.items()}, clock(), flush=True)

res, h = {}, pd.concat(keep)
res["boot_all"] = boot(h.student, h["matcher"], h["option map"])
f = h[h.q.isin(FINAL)]
res["boot_final"] = boot(f.student, f["matcher"], f["option map"])
for name, v in rows.items():
    for part, qs in (("design", DESIGN), ("final", FINAL), ("all", QS)):
        per = [scores(te[te.q == q].q, te[te.q == q].label, v[q]) for q in qs]
        res.setdefault(name, {})[part] = {k: float(np.nanmean([p[k] for p in per])) for k in per[0]}
        res[name][part]["per_question"] = {int(q): p["right_group"] for q, p in zip(qs, per)}
    print(f"{name:24s}", {p: {k: round(r[k], 1) for k in ("right_group", "kind_f1", "mistakes_found", "mistake_precision")} for p, r in res[name].items()})
save(f"e3_new_{emb}{'_names' if names_only else ''}.json", res)
print(res["boot_all"], res["boot_final"])
