"""Train what the app uses and save it in models/.      python -m reader.build

Trained on the training students only, so the students shown in the app (the test students) are new to every model.
"""

import json
import pickle

import joblib
import numpy as np
import pandas as pd

from .data import ROOT, load
from .embed import embed, stored
from .known import KnownReader
from .match import Matcher, Pairs
from .mistakes import QUESTIONS, mistakes_of, plain

MODELS, RESULTS = ROOT / "models", ROOT / "results"
EMB = "potion"


def main() -> None:
    t = load()
    t["plain"] = t.option.map({o: plain(o) for o in t.option.unique()})
    tr = t[t.part == "train"]
    labels = {q: ["Correct", "Unclear"] + [m.code for m in mistakes_of(q)] for q in QUESTIONS}
    options = {q: sorted(t[t.q == q].plain.unique()) for q in QUESTIONS}

    # 1. one reader for every known question
    known = {q: KnownReader(labels[q], options[q]).fit(tr[tr.q == q].reason, tr[tr.q == q].plain, tr[tr.q == q].label) for q in QUESTIONS}
    joblib.dump(known, MODELS / "known.joblib", compress=3)

    # 2. the matcher for a question of the teacher's own, trained on all 15 questions
    V = stored(EMB)
    pairs = Pairs(lambda x: embed(x, EMB))
    data = []
    for q, g in tr.groupby("q"):
        g = g.sample(min(900, len(g)), random_state=0)
        data.append((pairs.specs[q].labels, pairs.features(q, g.reason.tolist(), g.plain.tolist(), V[g.index]), g.label.values))
    joblib.dump(Matcher().fit(data), MODELS / "matcher.joblib", compress=3)

    # 3. for the page "A new question": what the matcher says about a question that it was NOT trained on (from experiment E3)
    new = {}
    for q in QUESTIONS:
        prior = pd.read_pickle(MODELS / f"prior_{EMB}_{q}.pkl")
        pool = t[(t.q == q) & (t.part != "test")]
        pool = pool.iloc[np.random.RandomState(7).permutation(len(pool))[:600]]
        test = t[(t.q == q) & (t.part == "test")]
        rows = np.concatenate([pool.index.values, test.index.values])
        new[q] = {"rows": rows.astype(np.int32), "n_pool": len(pool), "labels": list(prior.columns), "prior": prior.loc[rows].values.astype(np.float16), "vec": np.round(V[rows] * 230).clip(-127, 127).astype(np.int8)}
    with open(MODELS / "new.pkl", "wb") as f:
        pickle.dump(new, f)

    # 4. limits of "not sure"
    e5 = json.loads((RESULTS / "e5_known2.json").read_text())
    json.dump({"sure": e5["not_sure"][0]["limit"]}, open(MODELS / "limits.json", "w"))
    t[t.part == "test"].drop(columns=["official"]).to_csv(MODELS / "test_students.csv.gz", index_label="row")
    for p in sorted(MODELS.iterdir()):
        if not p.name.startswith("prior_"):
            print(p.name, round(p.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
