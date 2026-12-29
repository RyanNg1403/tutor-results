# Tutor experiment results

[Tiếng Việt](README.md)

Results page: https://ryanng1403.github.io/tutor-results/?lang=en

This repository holds the figures, data, logs and code of three experiments in the thesis:

- **Tutor's citations of course materials (section 5.1):** eight configurations answer the 500 samples of the Source Grounding dataset.
- **Pilot evaluation (section 5.2):** scores of 34 students before and after using Tutor.
- **Evaluation of Tutor's wording (section 5.3):** Tutor with and without a lecturer profile answers 136 questions.

## The three experiments

**Tutor's citations of course materials.** Three systems get the same message but look for materials in three different ways. The citations in each answer are checked against the ground truth to give precision, recall and F1. (The figures are in Vietnamese, as in the thesis.)

![Traditional RAG searches once, agentic RAG runs vector searches over several rounds, Tutor uses the knowledge graph, graded exams and BM25 search](site/figures/ba-he-thong.png)

**Pilot evaluation.** The same lecturer teaches all three classes, 235 students in total because some are in two classes. Each class had two progress tests.

| Class | Course | Students | Took test 1 | Took test 2 |
| :--- | :--- | ---: | ---: | ---: |
| CS116.R11 | Python Programming for Machine Learning | 79 | 71 | 60 |
| CS116.R12 | Python Programming for Machine Learning | 79 | 67 | 54 |
| IT001.R19 | Introduction to Programming | 80 | 68 | 68 |

The score data covers only the 34 students who took both tests and messaged Tutor between them. The other students are not in this data. There is no control group, so the higher scores cannot be credited to Tutor.

**Evaluation of Tutor's wording.** An LLM reads two answers to the same question and picks the one closer to how the lecturer teaches. Each pair is judged twice, with the order swapped the second time.

![Two answers side by side and why the LLM picked the one from Tutor with a profile](site/figures/so-sanh-dien-dat.png)

## Recompute every figure

This needs only Python 3.10 or newer, no API key.

```bash
git clone --depth 1 https://github.com/RyanNg1403/tutor-results
cd tutor-results
python3 reproduce.py
```

The last command scores the 4,000 saved answers again, works out the test scores again, counts the 720 judgments and compares the results with the 13 CSV files in `data/`. The one exception is the cost of building the three lecturer profiles, an estimate written in `reproduce.py`.

## Ask the models again

This needs [uv](https://docs.astral.sh/uv/) and an OpenAI API key, and is billed to your account.

```bash
export OPENAI_API_KEY=...
uv run rerun.py rag --limit 10
uv run rerun.py style --limit 10
```

- `rag`: traditional RAG answers again from the saved prompts and search results. Add `--search qwen` to use the Qwen3-VL search results.
- `style`: writes the answers again from the lecturer profiles and compares them again.

Leave out `--limit` to run all 500 samples or 136 questions. Results go to `rerun/`. The model can answer differently each time, so new scores will differ slightly.

Tutor and agentic RAG call tools while they answer, so rerunning them also needs the ExamForge database and a GPU for search. Their code is in `code/` and their full logs are in `runs/`.

## Folders

| Path | Contents |
| :--- | :--- |
| `data/*.csv` | The result tables |
| `data/dataset/` | The 500 samples and their ground truth |
| `data/corpus/` | The course materials and exams the systems search |
| `data/kiem-tra/` | Questions, answer keys, rubrics and scores of the 34 students on the two tests |
| `runs/<configuration>/<sample id>.json.gz` | The log of each run: every tool call and its result, answer, tokens |
| `style/` | Questions, answers, judgments and lecturer profiles |
| `code/` | Code of Tutor, the RAG systems, the scoring and the style experiment |
| `site/` | Source of the results page |

In `data/kiem-tra/`, `de-thi.json` holds the questions, answer keys and rubrics. The CSV files hold the question scores with the options chosen, the topic scores, the criterion scores and the topics IT001 students asked Tutor about. Question `CS116-1A-11` is question 11 of version A of test 1 in CS116. Students have random codes. Scanned papers, written answers and grading comments are not published.

Tutor's system prompt is in `code/tutor/infrastructure/configs/v1.json` and agentic RAG's is in `code/benchmark/grounding_run.py`. The traditional RAG logs hold the whole prompt.

To read a log: `gunzip -c runs/tutor/rqa-0003.json.gz | python3 -m json.tool`. The original slide files are under [Releases](https://github.com/RyanNg1403/tutor-results/releases/tag/slides).

## CSV columns

| File | Columns |
| :--- | :--- |
| `diem-trich-dan.csv` | configuration, question type, samples, precision, recall, F1 |
| `chenh-lech-f1.csv` | version, F1 difference from Tutor, lower and upper 95% bounds |
| `minh-chung-dan-dung.csv` | configuration, kind of evidence, cited correctly, total in the ground truth |
| `log-truy-xuat.csv` | configuration, question type, material locations to cite, found, cited correctly |
| `so-trich-dan.csv` | configuration, question type, citations, wrong citations |
| `token-va-chi-phi.csv` | configuration, question type, samples, then averages per sample: input tokens, tokens read from cache, output tokens, LLM calls, USD; last column: total USD |
| `so-sanh-dien-dat.csv` | answer being scored, question group, questions, wins, ties, losses, score, lower and upper 95% bounds |
| `ho-so-giang-vien.csv` | course, videos, video hours, hours read by the LLM, slide pages, traits extracted, traits kept, estimated USD |
| `dac-diem-theo-khia-canh.csv` | course, aspect, traits extracted, traits kept |
| `diem-kiem-tra.csv` | course, students, score on test 1, score on test 2, change, topics that improved, topics in both tests, average change per topic |
| `diem-tung-chu-de.csv` | course, topic, students, score on test 1, score on test 2, change |
| `diem-tung-sinh-vien.csv` | student, course, score on test 1, score on test 2, change |
| `diem-chu-de-da-hoi.csv` | topic group (asked or not asked about), topic scores averaged, score on test 1, score on test 2, change |
| `kiem-tra/chu-de-da-hoi.csv` | student, topic asked about |
| `kiem-tra/lop-hoc.csv` | class, course, students, took test 1, took test 2, questions in test 1, questions in test 2 |
| `kiem-tra/diem-cau-hoi.csv` | student, question, score, maximum score, options chosen |
| `kiem-tra/diem-chu-de.csv` | student, question, topic, score out of 10 |
| `kiem-tra/diem-tieu-chi.csv` | student, question, criterion, score |
