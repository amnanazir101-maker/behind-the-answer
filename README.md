# Behind the Answer

A tick or a cross does not show what a student understood. Behind the Answer reads the one sentence in which a student
explains a maths answer and sorts it: correct reasoning, a named misconception, or "not sure". For every misconception it
gives a short help in English and Urdu and a check question that shows whether the wrong idea is still there.

It also works on a **new question that nobody has marked yet**: the teacher writes one line per likely mistake and, if
there is time, marks the few answers that the tool asks for.

Runs on a laptop: no API key, no account, no graphics card.

![The One student page](docs/screenshots/one_student.png)

## Results

37,395 real answers from 20,978 students to 15 maths questions, marked by experts (MIME data set). All numbers are on
students that no model saw during training.

| Situation | Accuracy |
|---|---|
| Today's method: every wrong option stands for one mistake | 69% |
| New question, no marked answers, one line per likely mistake | **76%** |
| New question, 20 answers marked (chosen by the tool) | **79%** |
| Known question, thousands of marked answers | **85%** |

Accuracy is the share of students put in the same group as by the experts. New question: mean of 7 questions held out
for the final test (all 15 questions: 69.1, 76.5 and 80.1%).

- On a new question, the tool beats today's method on all 15 questions.
- With the teacher's lines, 20 marks chosen by the tool reach what about 130 random marks reach without them.
- On known questions, when the tool is sure (81% of the answers) it is right 91% of the time; the rest goes to the teacher.
- It finds 65% of the students who chose the right option without a correct reason, and 81% of these warnings are true.

The full list of experiments, including what failed, is in [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md).

## How it works

| Part | Method |
|---|---|
| Known questions | Words and word parts of the reason plus the chosen option; one logistic regression per question |
| New questions | potion-base-8M static sentence vectors (30 MB) and a gradient-boosting matcher on 21 features of a pair (reason, teacher's line), trained on the other questions |
| A few marks | Logistic regression that starts from the matcher and asks for the answers it is least sure about |
| Not sure | A confidence limit set on validation students |
| Check questions | 39 small generators, one per mistake, each tested on 300 random versions |

## The app

| Page | What it does |
|---|---|
| One student | Question, option and the student's sentence in; group, help in English and Urdu, and a check question out |
| My class | 40 answers become groups and a plan for the next lesson; also lists "a tick, but no correct reason" |
| A new question | A real held-out question with a slider for the number of marks, or the teacher's own question |
| Evidence | Every number above, with charts |

## Run it

On Windows, double-click `START_APP.cmd`. On any system:

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Linux and macOS: .venv/bin/python
.venv/Scripts/python -m streamlit run app.py --server.port 8541
```

The "My own question" option downloads a small open model once (about 30 MB). Nothing that is typed leaves the computer.

## Reproduce every number

```
python -m reader.data                          # the data set (13 MB, pinned commit, checked by SHA-256)
python -m reader.embed potion                  # sentence vectors
python experiments/e1_hidden.py                # what a tick or a cross hides
python experiments/e2_known.py potion          # models for known questions
python experiments/e3_new.py potion            # a new question, no marks
python experiments/e3_new.py potion --names    # the same with very short descriptions
python experiments/e4_few.py potion design     # a few marks: settings
python experiments/e4_few.py potion final      # a few marks: result
python experiments/e5_known2.py                # not sure, hidden mistakes, spelling, marks needed
python experiments/e6_failed.py                # ideas that did not work
python -m reader.build                         # the models the app uses
python -m pytest -q                            # 59 tests
```

## Project structure

```
app.py          Streamlit app
reader/         data, readers, matcher, few-marks model, mistakes and check questions
experiments/    every experiment in the log
results/        the numbers the experiments produced
models/         trained models used by the app
data/           cleaned answers
tests/          automated tests
docs/           experiment log, earlier work, screenshots
```

## Design notes

- Only real students: the 14,368 paraphrases written by a model are dropped.
- No student is on both sides of a split (70% train, 10% validation, 20% test, by student).
- New-question settings were chosen on 8 questions; the 7 others were kept for the final result.
- Check questions are generated and tested by a program, never invented by a language model.
- "Not sure" is an allowed answer, and the tool is meant to support teachers, not to grade students.
- The data are English answers from a UK platform, for about grades 5 to 8.

## Roadmap

- Answers in Urdu and Roman Urdu from schools in Pakistan, marked by teachers.
- Mistake lines written by teachers who have not seen any answers.
- A fine-tuned cross-encoder for the matcher.
- A classroom study: do the groups and check questions change what teachers do?

## Data and licences

MIME (Misunderstandings in Math Explanations), Vanderbilt University and The Learning Agency, with answers from the Eedi
platform: [github.com/scrosseye/mime_dataset](https://github.com/scrosseye/mime_dataset), CC BY-NC 4.0 (non-commercial
use only). The cleaned copy in `data/` is shared under the same licence. Static model: minishlab/potion-base-8M (MIT).
Related work is listed in [docs/PRIOR_WORK.md](docs/PRIOR_WORK.md).
