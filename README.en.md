# Tutor experiment results

[Tiếng Việt](README.md)

Results page: https://ryanng1403.github.io/tutor-results/?lang=en

This repository holds the figures, data, logs and code of two experiments in the thesis:

- **Citing course materials (section 5.1):** eight configurations answer the 500 samples of the Source Grounding dataset.
- **Matching the lecturer's style (section 5.3):** Tutor with and without a lecturer profile answers 136 questions.

## The two experiments

**Citing course materials.** Three systems get the same message but look for materials in three different ways. The citations in each answer are checked against the ground truth to give precision, recall and F1. (The figures are in Vietnamese, as in the thesis.)

![Traditional RAG searches once, agentic RAG runs vector searches over several rounds, Tutor uses the knowledge graph, graded exams and BM25 search](site/figures/ba-he-thong.png)

**Matching the lecturer's style.** An LLM reads two answers to the same question and picks the one closer to how the lecturer teaches. Each pair is judged twice, with the order swapped the second time.

![Two answers side by side and why the LLM picked the one from Tutor with a profile](site/figures/so-sanh-dien-dat.png)

## Recompute every figure

This needs only Python 3.10 or newer, no API key.

```bash
git clone --depth 1 https://github.com/RyanNg1403/tutor-results
cd tutor-results
python3 reproduce.py
```

```mermaid
flowchart LR
  A["500 samples<br><code>data/dataset/</code>"] -->|eight configurations answer| B["4,000 answers and logs<br><code>runs/</code>"]
  C["136 questions<br><code>style/questions/</code>"] -->|an LLM compares each pair| D["720 judgments<br><code>style/judgments/</code>"]
  B -->|score the citations| E["Nine result tables<br><code>data/*.csv</code>"]
  D -->|count wins, ties, losses| E
```

The last command scores the 4,000 saved answers again, counts the 720 judgments and compares the results with the nine CSV files in `data/`. The one exception is the cost of building the three lecturer profiles, an estimate written in `reproduce.py`.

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
| `runs/<configuration>/<sample id>.json.gz` | The log of each run: every tool call and its result, answer, tokens |
| `style/` | Questions, answers, judgments and lecturer profiles |
| `code/` | Code of Tutor, the RAG systems, the scoring and the style experiment |
| `site/` | Source of the results page |

Tutor's system prompt is in `code/tutor/infrastructure/configs/v1.json` and agentic RAG's is in `code/benchmark/grounding_run.py`. The traditional RAG logs hold the whole prompt.

To read a log: `gunzip -c runs/tutor/rqa-0003.json.gz | python3 -m json.tool`. The original slide files are under [Releases](https://github.com/RyanNg1403/tutor-results/releases/tag/slides).

## Rebuild the page

```bash
python3 site/make_data.py
python3 site/build.py
python3 -m http.server
```

The first command makes the page's data from `runs/` and `style/`, and the second writes the HTML files. The page opens at http://localhost:8000.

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

## Library licences

The Be Vietnam Pro font uses the SIL Open Font License. KaTeX and marked use MIT. DOMPurify uses Apache 2.0 or MPL 2.0. Each licence is next to its library in `site/fonts/` and `site/vendor/`.
