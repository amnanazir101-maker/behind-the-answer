# Experiment log

Everything that was tried, in order, including what failed. All work on this project was done on 26 November 2026. "Right group" (accuracy)
always means: the share of students whom a method puts in the same group as the experts did (correct reasoning, cannot tell, or the right
one of 2 to 4 mistakes of the question).

## Starting point

The first version of the idea, a misconception finder, came from brainstorming with an AI chatbot and used made-up answers. Made-up
answers were rejected and real student answers were used instead. Looking at the real data changed the idea twice: 27% of it is also
written by a model, and the usual test uses the same 15 questions for training and testing.

**Rule learned:** look at the data before believing a description of it.

## D. Data

* MIME data set (GitHub, 13 MB, no account). 51,763 rows; 14,368 (27%) are paraphrases by a model (Coedit-XL). They are dropped: **37,395 answers of
  20,978 students**, 15 questions, 39 mistakes.
* **Found:** in the official split 2,843 of 5,020 real test answers come from a student who is also in the training part, 536 of them for the same
  question. New split by student. Effect: 85.7 (official) against 84.8 (by student).
* **Checked:** no paraphrase of a test answer is in the training part (matched pairs always stay together). Good work by its makers.
* Two copies of the same text got the same mark in 95.9% of 442 pairs (kappa 0.93), so nobody can reach 100.

## E1. What does a tick or a cross hide?

* 25.2% of the right answers come without a correct reason (23.5% nothing to see, 1.7% a mistake).
* Every wrong option is meant to stand for one mistake. In 11,822 wrong answers the reason shows that mistake in **57.9%**; 36.6% show nothing, 4.0%
  another mistake, 1.5% have a correct reason (a slip).

## E2. Known questions (train 26,142 answers, test 7,461 answers of other students)

| Method | Right group | Mistakes found / precision | MAP@3 | Seconds |
|---|---|---|---|---|
| Option map (what the writer of the question expects) | 68.7 | 88 / 56 | | 1 |
| Most common label per option, learned from the data | 72.3 | 81 / 67 | | 1 |
| Words, word parts, option (the app) | 84.8 | 83 / 83 | 0.920 | 53 |
| Static vectors (potion, 30 MB), option | 85.2 | 82 / 83 | 0.922 | 20 |
| Sentence model (MiniLM, 90 MB), option | 85.9 | 84 / 83 | 0.926 | 7 + 38 ms per answer for the vectors |
| Words + static vectors | 85.8 | 83 / 84 | 0.925 | 56 |

Words minus option map +16.0 points (95% interval 14.8 to 17.2, bootstrap over students). For comparison: the winners of the competition report 0.948 (MAP@3), on
other test data that include paraphrases. All simple models meet near 85.

## E3. A new question, not one marked answer (leave one question out, other students)

| Method | 8 design questions | 7 final questions | all 15 |
|---|---|---|---|
| Option map | 69.5 | 68.7 | 69.1 |
| Closest line by meaning only, no training | 53.6 | 59.6 | 56.4 |
| Words of the other questions (correct / mistake / cannot tell, then the mistake of the option) | 56.4 | 68.2 | 61.9 |
| **Matcher** (lines + what it learned on other questions) | 77.2 | 75.8 | **76.5** |

* The matcher is better than the option map in **all 15** questions (from +2.0 to +15.9). Pooled +7.5 points (6.4 to 8.7); final questions +7.8 (5.9 to 9.5).
* The model trained on the words of other questions is worse than not reading at all (61.9 against 69.1): words of one question mean little in the next.
* **My worry:** the lines for the mistakes were written after reading example answers. With names of three to six words instead ("Adds tops and bottoms") it is 75.5 (final
  questions 75.9), so the exact wording matters little. A table for lines written by a person who has seen no answer is in `data/blind_lines.csv`.

## E4. A new question, a few marks

Settings (weight of the start 20, C 10, which answers to mark) were chosen on the 8 design questions.

| Which answers are marked (design questions) | 10 | 20 | 40 | 80 marks |
|---|---|---|---|---|
| Random | 78.0 | 79.5 | 80.5 | 82.3 |
| Same number from every option | 77.9 | 78.9 | 80.2 | 81.1 |
| One from every cluster | 78.6 | 80.3 | 81.4 | 82.1 |
| **Those the tool is least sure about** | 79.3 | 81.0 | 81.6 | 83.4 |

| Final 7 questions | 0 | 5 | 10 | 20 | 40 | 80 | 160 marks |
|---|---|---|---|---|---|---|---|
| Lines + marks (the tool) | 75.8 | 77.1 | 77.9 | **79.1** | 80.2 | 81.2 | 82.9 |
| Marks only (vectors + option), random marks | | 58.9 | 64.0 | 69.9 | 74.7 | 77.5 | 80.0 |

Tool with 20 marks minus option map: +10.9 points on the final questions (9.2 to 12.5). 20 marks minus no marks: +3.1 (2.1 to 4.1). Without the lines a model
needs about **130** random marks (words from scratch: about 200) for what the tool reaches with 20.
From scratch with words: 50 marks 73.8, 100 77.1, 200 79.0, 400 80.9, 800 83.2, 1,600 84.9 (final questions).

## E5. Known questions, more detail

* **Not sure:** with a limit chosen on other students the tool sorts 81% of the answers and is right for 91% of them; with 95% as the goal it sorts 55% and is right for 96%.
* **A tick without a correct reason:** 1,274 of 5,025 right test answers; the tool finds 65%, and 81% of its warnings are true.
* **A tick with a real mistake behind it** is rare (82 of 5,025) and hard: 32% found, 84% of the warnings true.
* **Wrong answers only:** 81.2 against 56.5 for the option map.
* **Spelling noise:** 5, 10, 20% of the letters changed: 84.1, 83.5, 81.3 (84.8 without noise).
* Training all 15 readers takes 53 seconds, reading one answer about 1 millisecond.

## E6. What did not work, or less than hoped

* **Adding 9,551 paraphrases** of training answers: 85.2 instead of 84.8. Not worth it. The reader is right for only 76% of the paraphrases of other
  students against 85% of real answers: paraphrases are not like real answers.
* **The reason alone, without the option:** 82.0. The option helps, mostly to find mistakes (72% instead of 83%).
* **Weighting rare mistakes up:** finds 87% of the mistakes instead of 83%, but the precision falls from 83 to 77. Not used.
* **One reader for all questions:** 85.0, no real gain, 15 times as large.
* **The same number of marks from every option:** I expected it to be better than random. It is worse (78.9 against 79.5 at 20 marks).
* **Closest line by meaning only:** 56 of 100, worse than not reading at all. Meaning alone does not tell 3/9 from 3/6.
* **A first version of "marks only" was unfair:** it still contained the matcher's estimate as an input. Corrected before the result was used.
* **A larger sentence model:** MiniLM (90 MB) needs 38 milliseconds per answer on this laptop, the static model 0.3. For new questions the matcher reaches 77.1 with MiniLM and 76.5
  with the static model (final questions 76.4 and 75.8), so the small one is used. A third model (bge-small) was stopped because it would have taken an hour.
* **A chart page that stayed white:** the machine was too busy; experiments now run one after another.

## E7. Lines by a person who has not seen the answers

Prepared (`experiments/e7_blind.py`), result only if the table has been filled in.

## Check questions

39 generators, 300 random versions of each: the right answer is always judged as right, the answer of the wrong idea always as "same wrong idea".
For two mistakes ("uses a fact that does not belong") the wrong answer cannot be predicted; then only right or not right is shown.

## Who did what

* **AI coding assistant:** generated most of the code, ran the statistics and searches, made the charts, and drafted the texts and the Urdu
  lines, including the mistakes described above.
* **Me:** chose the idea of a misconception finder, refused made-up data and asked for real students, decided that the project may build on
  earlier research, and decided what goes into the project and the report.
