"""A new question with a FEW marked answers.

Start:   the matcher's estimate for every answer (reader/match.py), which needs no marks.
Learn:   a small logistic regression on the sentence vector, the chosen option and the matcher's estimate. It is trained on the teacher's marks
         plus "soft" marks from the matcher whose total weight is fixed, so that every real mark counts more and more.
Choose:  which answers should the teacher mark first? (random, spread over the options, one from every cluster, least sure)
"""

import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")


def features(V, option_codes, n_options, prior, size_option=0.7, size_prior=0.3):
    """Sentence vector, one-hot option and the (log) estimate of the matcher."""
    o = np.zeros((len(V), n_options), np.float32)
    o[np.arange(len(V)), option_codes] = size_option
    lp = np.log(np.clip(prior, 1e-3, 1))
    return np.hstack([V, o, size_prior * (lp - lp.mean(axis=1, keepdims=True))]).astype(np.float32)


def fit(X, prior, marked, labels, strength=20.0, C=10.0, soft_rows=None, soft=200, seed=0):
    """Probabilities for every row of X.

    marked: row numbers that the teacher marked; labels: their label numbers; soft_rows: rows that may carry soft marks (default: all)."""
    k = prior.shape[1]
    pool = np.arange(len(X)) if soft_rows is None else np.asarray(soft_rows)
    rows, y, w = [], [], []
    if strength > 0:
        s = pool[np.random.RandomState(seed).permutation(len(pool))[:soft]]
        rows.append(np.repeat(s, k))
        y.append(np.tile(np.arange(k), len(s)))
        w.append(prior[s].reshape(-1) * strength / len(s))
    if len(marked):
        rows.append(np.asarray(marked))
        y.append(np.asarray(labels))
        w.append(np.ones(len(marked)))
    rows, y, w = np.concatenate(rows), np.concatenate(y), np.concatenate(w)
    keep = w > 0.02 * max(strength, 1e-9) / soft
    rows, y, w = rows[keep], y[keep], w[keep]
    out = np.full((len(X), k), 1e-9)
    seen = np.unique(y)
    if len(seen) == 1:
        out[:, seen[0]] = 1.0
        return out
    m = LogisticRegression(C=C, max_iter=150).fit(X[rows], y, sample_weight=w)
    out[:, m.classes_] = m.predict_proba(X)
    return out


def choose(how, n, X, prior, options, seed=0, refit=None, batch=10):
    """Row numbers of the n answers to mark, in order."""
    rng = np.random.RandomState(seed)
    size = len(X)
    n = min(n, size)
    if how == "random":
        return rng.permutation(size)[:n]
    if how == "options":                       # in turn one answer from every option
        piles = [list(rng.permutation(np.flatnonzero(options == o))) for o in np.unique(options)]
        rng.shuffle(piles)
        out = []
        while len(out) < n:
            for p in piles:
                if p and len(out) < n:
                    out.append(p.pop())
        return np.array(out)
    if how == "clusters":                      # the answer in the middle of each of n clusters
        km = KMeans(n, n_init=2, random_state=seed).fit(X)
        d = km.transform(X)
        got = []
        for c in np.argsort(-np.bincount(km.labels_, minlength=n)):
            i = next((i for i in np.argsort(d[:, c]) if i not in got), None)
            if i is not None:
                got.append(i)
        return np.array(got)
    if how == "least sure":                    # ten at a time, always those that the tool is least sure about (with some variety)
        got, p = [], prior
        while len(got) < n:
            s = np.sort(p, axis=1)
            margin = s[:, -1] - s[:, -2]
            margin[got] = 9
            cand = np.argsort(margin)[:max(60, 3 * batch)]
            km = KMeans(min(batch, n - len(got)), n_init=1, random_state=seed).fit(X[cand])
            d = km.transform(X[cand])
            new = []
            for c in range(km.n_clusters):
                i = next((cand[j] for j in np.argsort(d[:, c]) if cand[j] not in new), None)
                if i is not None:
                    new.append(int(i))
            got += new
            p = refit(got)
        return np.array(got[:n])
    raise ValueError(how)
