# Earlier work (checked on 25 and 26 November 2026)

Reading students' mistakes with AI is an active field. This project does not claim to be the first. It asks one question that
the closest work leaves open: **what happens on a question that nobody has marked yet, and how few marks are enough?**

| Work | What it does | What it leaves open |
|---|---|---|
| MIME data set, Rittle-Johnson et al., AIME-Con 2025 (aclanthology.org/2025.aimecon-wip.3) | 52,463 explanations to 15 questions, marked by experts (kappa 0.70 to 0.90). 27% are paraphrases made by a model | It is a data set |
| MAP competition on Kaggle, described by Crossley et al., AIME-Con 2026 (aclanthology.org/2026.aimecon-main.33); The Learning Agency, 12 Nov 2025 | More than 1,850 teams; the best models score slightly above 0.948 (MAP@3), the top 1,000 all above 0.941 | Training and test answers come from the same 15 questions. The authors themselves ask for tests "on newly annotated mathematics questions" |
| Imran and Bulathwela, arXiv 2605.23925 (April 2026) | Right answers with a wrong reason (Eedi data); about four false alarms for every true one | One aspect |
| MiRAGE, arXiv 2511.01182 (Nov 2025) | Retrieval, reasoning and ensembles of language models for the misconception task | Known questions |
| CoLearn competition on Kaggle (6 Oct to 17 Nov 2026), colearnlab.substack.com | Photos of handwritten working, 1,500 marked, 75 mistake codes; one public entry scores 0.66 and reports about 0.85 for the leaders | Photos; needs large vision models |
| MalruleLib, arXiv 2601.03217 (2026) | Executable wrong rules; language models solve 66% of problems but predict the same wrong rule on a new template in 40% | Simulated students |
| Xu and Yu, arXiv 2611.14557 (4 Nov 2026) | Follow-up questions whose answers separate the possible wrong rules | "No diagnostic performance or classroom learning benefit is claimed" |
| LearnLM Team, Google and Eedi, 29 Oct 2026 | Trial with 1,179 students in 10 UK schools: after AI tutoring 57% corrected the mistake at once, 43% after standard help; no difference on a standardised test | Uses expert-made questions and mistakes of one platform |
| Powergrading (Basu, Jacobs and Vanderwende, TACL 2013), Divide and Correct (2014), Horbach and Palmer (2016) | Group or choose answers so that a teacher marks fewer of them; Powergrading also lets teachers discover misunderstandings in the groups | No named mistakes and no start without any marks |
| OpenEduCat and other products | Say that they find the step and the mistake in a photo | No published test found |

## How I searched

Web searches (about 12), the pages and PDFs above (abstracts, and the parts about method and results where they could be opened), the data set's page.
I did not read every paper in full. "Not found" does not mean "does not exist".

## What is different here

1. Real students only: the paraphrases are dropped and no student is on both sides of the split.
2. The fair comparison with what schools use today: every wrong option stands for one mistake.
3. New questions: one line per likely mistake from the teacher instead of thousands of marks, then a few marks chosen by the tool.
4. Everything runs on an old laptop without a graphics card and without any paid service.
5. Check questions are made and tested by a program, so a language model cannot invent a wrong one.
