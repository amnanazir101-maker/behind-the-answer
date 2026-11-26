"""E6. Ideas that did not work, or worked less than hoped (known questions unless another thing is said).

1. Training with the 14,368 paraphrases as extra examples.
2. Leaving out the chosen option (the reason alone), or the reason (the option alone).
3. The official split instead of keeping students apart.
4. One reader for all questions instead of one per question.
5. Weighting rare mistakes up (balanced class weights).
"""

import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import QS, ROOT, Clock, labels_of, plain, save, scores, table
from reader.known import KnownReader

warnings.filterwarnings("ignore")
t = table()
tr, te = t[t.part == "train"], t[t.part == "test"]
out, clock = {}, Clock()


def reader_scores(train, test, **kw):
    p = []
    for q in QS:
        a, b = train[train.q == q], test[test.q == q]
        x = KnownReader(labels_of(q), sorted(t[t.q == q].plain.unique()), **kw).fit(a.reason, a.plain, a.label).proba(b.reason, b.plain).idxmax(axis=1)
        x.index = b.index
        p.append(x)
    p = pd.concat(p).loc[test.index]
    return {k: round(float(v), 2) for k, v in scores(test.q, test.label, p).items()}


out["base"] = reader_scores(tr, te)
print("base", out["base"], clock(), flush=True)

# 1. paraphrases of TRAINING answers only (a paraphrase of a test answer must not be used)
raw = pd.read_csv(ROOT / "data" / "raw" / "mime.csv", low_memory=False)
syn = raw[raw.Source == "synthetic"].copy()
real = raw[raw.Source == "real"].copy()
from reader.data import part  # noqa: E402
key = {(q, float(r)): part(u) for q, r, u in zip(real.QuestionId, real.rowid, real.UserId)}
syn["m"] = pd.to_numeric(syn.matched_real_dfrowid, errors="coerce")
syn["part"] = [key.get((q, m)) for q, m in zip(syn.QuestionId, syn.m)]
k = syn.Category.str.split("_").str[1]
lab = k.where(k != "Neither", "Unclear")
lab = lab.where(k != "Misconception", syn.Misconception_Code)
s = pd.DataFrame({"q": syn.QuestionId.astype(int), "reason": syn.StudentExplanation.astype(str), "plain": syn.MC_Answer.map(plain), "label": lab, "part": syn.part})
s = s[(s.part == "train") & s.label.notna()]
s = s[[l in labels_of(q) for q, l in zip(s.q, s.label)]]
out["with_paraphrases"] = {"added": len(s), **reader_scores(pd.concat([tr, s]), te)}
print("with paraphrases", out["with_paraphrases"], clock(), flush=True)
# how well are the paraphrases themselves read?  (they are easier or harder than real answers)
z = pd.DataFrame({"q": syn.QuestionId.astype(int), "reason": syn.StudentExplanation.astype(str), "plain": syn.MC_Answer.map(plain), "label": lab, "part": syn.part})
z = z[(z.part == "test") & z.label.notna()].reset_index(drop=True)
z = z[[l in labels_of(q) for q, l in zip(z.q, z.label)]].reset_index(drop=True)
out["tested_on_paraphrases"] = {"n": len(z), **reader_scores(tr, z)}
print("tested on paraphrases", out["tested_on_paraphrases"], clock(), flush=True)

# 2. without the option
out["reason_only"] = reader_scores(tr, te, option_size=0.0)
print("reason only", out["reason_only"], clock(), flush=True)

# 3. official split (real answers only): the same student can be on both sides
out["official_split"] = reader_scores(t[t.official == "train"], t[t.official == "test"])
print("official split", out["official_split"], clock(), flush=True)

# 4. one reader for all questions: the question and the option are words of the text
w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
txt = lambda g: [f"q{q} q{q}o{o.replace(' ', '')} " + " ".join(f"q{q}_{x}" for x in r.lower().split()) + " " + r.lower() for q, o, r in zip(g.q, g.plain, g.reason)]
tw = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, sublinear_tf=True)
A, B = tw.fit_transform(txt(tr)), tw.transform(txt(te))
m = LogisticRegression(C=4, max_iter=60).fit(A, tr.q.astype(str) + "|" + tr.label)
p = pd.Series(m.predict(B), index=te.index).str.split("|", n=1).str[1]
out["one_reader_for_all"] = {k2: round(float(v), 2) for k2, v in scores(te.q, te.label, p).items()}
print("one reader", out["one_reader_for_all"], clock(), flush=True)

# 5. balanced class weights
p = []
for q in QS:
    a, b = tr[tr.q == q], te[te.q == q]
    r = KnownReader(labels_of(q), sorted(t[t.q == q].plain.unique()))
    r.words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    r.parts = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=20000, dtype=np.float32)
    X, Z = r._x(a.reason, a.plain, fit=True), r._x(b.reason, b.plain)
    p.append(pd.Series(LogisticRegression(C=4, max_iter=300, class_weight="balanced").fit(X, a.label).predict(Z), index=b.index))
p = pd.concat(p).loc[te.index]
out["balanced"] = {k2: round(float(v), 2) for k2, v in scores(te.q, te.label, p).items()}
print("balanced", out["balanced"], clock(), flush=True)
save("e6_failed.json", out)
