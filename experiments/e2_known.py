"""E2. Reading the reason on KNOWN questions: thousands of answers of the same question have been marked by experts.

Train on 70% of the students, test on 20% other students (the same student is never on both sides).
"""

import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import QS, Clock, boot, by_option, labels_of, save, scores, table
from reader.embed import stored

warnings.filterwarnings("ignore")
t = table()
EMB = [x for x in sys.argv[1:]] or ["minilm", "bge", "potion"]
V = {k: stored(k) for k in EMB}


def text_features(a, b):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=60000)
    a, b = a.reason.str.lower(), b.reason.str.lower()
    return hstack([w.fit_transform(a), c.fit_transform(a)]).tocsr(), hstack([w.transform(b), c.transform(b)]).tocsr()


def one_hot(a, b, size=1.0):
    x = pd.get_dummies(a.option).astype(float) * size
    return x.values, pd.get_dummies(b.option).reindex(columns=x.columns, fill_value=0).astype(float).values * size


def run(name, te_part="test"):
    """Predictions and probabilities for every answer of the test students."""
    out, proba, clock = [], [], Clock()
    for q in QS:
        a, b = t[(t.q == q) & (t.part == "train")], t[(t.q == q) & (t.part == te_part)]
        if name == "option map":
            p = pd.Series([by_option(q, o) for o in b.plain], index=b.index)
            pr = None
        elif name == "option, learned":
            mp = a.groupby("option").label.agg(lambda s: s.value_counts().index[0])
            p = b.option.map(mp).fillna("Unclear")
            pr = None
        else:
            oa, ob = one_hot(a, b)
            if name == "words":
                A, B = text_features(a, b)
                A, B, C = hstack([A, csr_matrix(oa)]).tocsr(), hstack([B, csr_matrix(ob)]).tocsr(), 4
            elif name.startswith("emb "):
                e = V[name[4:]]
                A, B, C = np.hstack([e[a.index], 0.7 * oa]), np.hstack([e[b.index], 0.7 * ob]), 10
            else:  # words + embeddings
                A, B = text_features(a, b)
                e = V[name.split("+ ")[1]]
                A, B, C = hstack([A, csr_matrix(oa), csr_matrix(e[a.index])]).tocsr(), hstack([B, csr_matrix(ob), csr_matrix(e[b.index])]).tocsr(), 4
            m = LogisticRegression(C=C, max_iter=400).fit(A, a.label)
            pr = pd.DataFrame(m.predict_proba(B), columns=m.classes_, index=b.index).reindex(columns=labels_of(q), fill_value=0.0)
            p = pr.idxmax(axis=1)
        out.append(p)
        proba.append(pr)
    return pd.concat(out), proba, clock()


def map3(b, proba):
    s = 0.0
    for q, pr in zip(QS, proba):
        y = b[b.q == q].label
        rank = (-pr.values).argsort(axis=1)[:, :3]
        for i, yy in enumerate(y):
            top = [pr.columns[j] for j in rank[i]]
            s += 1 / (top.index(yy) + 1) if yy in top else 0
    return s / len(b)


def main() -> None:
    te = t[t.part == "test"]
    res, hits = {}, {}
    for name in ["option map", "option, learned", "words", *[f"emb {e}" for e in EMB], "words + bge" if "bge" in EMB else f"words + {EMB[0]}"]:
        p, proba, sec = run(name)
        p = p.loc[te.index]
        r = scores(te.q, te.label, p)
        r["seconds"] = sec
        if proba[0] is not None:
            r["map3"] = map3(te, proba)
        hits[name] = (te.label.values == p.values).astype(int)
        res[name] = r
        print(f"{name:18s}", {k: round(v, 3 if k == "map3" else 1) for k, v in r.items()}, flush=True)
    best = max((k for k in hits if not k.startswith("option")), key=lambda k: res[k]["right_group"])
    res["_best"] = best
    res["_boot_best_minus_option_map"] = boot(te.student, hits[best], hits["option map"])
    res["_boot_words_minus_option_map"] = boot(te.student, hits["words"], hits["option map"])
    save("e2_known.json", res)
    print(best, res["_boot_best_minus_option_map"])


if __name__ == "__main__":
    main()
