# Tutor experiment results

[Tiếng Việt](README.md)

Results page: https://ryanng1403.github.io/tutor-results/?lang=en

This repository holds the detailed results of two experiments in the thesis:

- **Citing course materials (section 5.1):** citation scores, evidence found and cited correctly, tokens and LLM cost on the Source Grounding dataset of 500 samples.
- **Matching the lecturer's style (section 5.3):** Tutor with a lecturer profile compared with Tutor without one, on 136 questions.

The data holds only totals and averages, with no student messages and no individual student results.

## Files

- `data/`: the figures as CSV files.
- `template.html`, `shell.html`, `style.css`, `page.js`: page content and design.
- `build.py`: builds `index.html` from `data/` with `python3 build.py`.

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

The Encode Sans font is under the SIL Open Font License (`fonts/OFL.txt`).
