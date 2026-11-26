"""The data: real students' answers with the reason they wrote.      python -m reader.data

MIME (Misunderstandings in Math Explanations), Vanderbilt University and The Learning Agency, answers from the Eedi platform.
github.com/scrosseye/mime_dataset, CC BY-NC 4.0. The file is pinned to one commit and checked with SHA-256.

What is done to it:
  * 14,368 of the 51,763 rows were written by a paraphrasing model. They are dropped: only real students stay.
  * One label per answer: "Correct", "Unclear" (the reason does not show what the student thinks) or the code of the mistake.
  * A new split by student (70 / 10 / 20), because in the official split the same student can be on both sides.
"""

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mime.csv"
TABLE = ROOT / "data" / "answers.csv.gz"
COMMIT = "5679ec0253bd9725de54774851274ef2192a70ad"
URL = f"https://raw.githubusercontent.com/scrosseye/mime_dataset/{COMMIT}/dataset_minus_700_for_github.csv"
SHA256 = "da1f46e39e91f0d45d8232b499367634e96255dbbef53a62fdf607aa65ea18eb"


def download() -> None:
    if RAW.exists():
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, RAW)


def check() -> None:
    got = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if got != SHA256:
        raise ValueError(f"the downloaded file is not the expected one: {got}")


def part(user) -> str:
    """Which part a student belongs to. The same student is always in the same part."""
    k = int(hashlib.md5(str(user).encode()).hexdigest(), 16) % 10
    return "train" if k < 7 else ("val" if k == 7 else "test")


def build() -> pd.DataFrame:
    d = pd.read_csv(RAW, low_memory=False)
    d = d[d.Source == "real"]
    kind = d.Category.str.split("_").str[1]
    label = kind.where(kind != "Neither", "Unclear")
    label = label.where(kind != "Misconception", d.Misconception_Code)
    users = {u: i for i, u in enumerate(sorted(d.UserId.unique()))}
    t = pd.DataFrame({
        "q": d.QuestionId.astype(int),
        "student": d.UserId.map(users),
        "option": d.MC_Answer.str.replace(r"\s+", " ", regex=True).str.strip(),
        "reason": d.StudentExplanation.astype(str).str.replace(r"\s+", " ", regex=True).str.strip(),
        "right": d.Category.str.startswith("True").astype(int),
        "label": label,
        "part": d.UserId.map(part),
        "official": d.split,
    })
    return t.sort_values(["q", "student"], kind="stable").reset_index(drop=True)


def load() -> pd.DataFrame:
    return pd.read_csv(TABLE, dtype={"reason": str}, keep_default_na=False)


def main() -> None:
    download()
    check()
    t = build()
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE, index=False)
    print(len(t), "real answers by", t.student.nunique(), "students to", t.q.nunique(), "questions")
    print(t.part.value_counts().to_dict())


if __name__ == "__main__":
    main()
