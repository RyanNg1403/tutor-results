# Lecturer style: {subject}

You are building a teaching-style profile of the lecturer of {subject}, from their recorded lectures.
An AI tutor will use it to explain things to this lecturer's students the way this lecturer does. Record
how the lecturer teaches, never what the course teaches.

## Material (in `input/`, read-only)

- `videos.json`: every lecture video: `video_id`, title, duration, and `block_starts` (seconds).
- `transcripts/<video_id>.txt`: the Vietnamese speech-to-text transcript. A `[hh:mm:ss]` stamp starts a
  block every 5 minutes. Speech-to-text noise (misheard words, missing punctuation) is not a habit.
- `pairing.json`: per video, the ranges the course graph cites, each with the topic title and the slide
  pages the same topic cites.
- `slides/<slide_id>/p<NNN>.txt` and `.png`: those slide pages as text and as an image. Open the images
  when the layout matters. Slides are context only (what the lecturer was showing); never take an entry
  from a slide.

How you work through the material is up to you. Your context will not hold every transcript at once, so
keep notes on disk as you go. Read as many videos as you can; report what you read.

## The five aspects

- `communication`: how the lecturer talks to the class: forms of address, register, questions put to the
  class, encouragement.
- `terminology`: which words they use for concepts: Vietnamese or English terms, how they introduce and
  gloss a term.
- `way_of_explaining`: how an explanation is built: its order (intuition, example, formula, recap), the
  steps, the checks along the way.
- `examples_and_analogies`: the specific examples and analogies they use for specific concepts.
- `emphasis`: what they stress: points they call important, mistakes they warn about, what they tell
  students to remember.

## Output (in `output/`)

`entries.jsonl`, one JSON object per line:

```json
{{"aspect": "communication", "statement": "...", "excerpt": "...", "sources": [{{"video_id": "...", "block_start": 300}}]}}
```

- `statement`: one instruction to the tutor, in English, for example "Address the students as 'các em'"
  or "Explain overfitting with the exam-cramming analogy". Quote the lecturer's Vietnamese words verbatim
  where the habit is a wording.
- `excerpt`: copied verbatim from the transcript of the first source, inside that one 5-minute block (no
  stamp inside it), long enough to show the habit, at most 400 characters.
- `sources`: every place the habit shows; one is enough. `block_start` is the block's start in seconds,
  exactly as in `block_starts`.
- One entry per habit. A habit seen in many places is one entry with many sources, not many entries.
  Write as many entries as the material supports, and no more.

`summaries.json`: `{{"communication": "...", "terminology": "...", "way_of_explaining": "...",
"examples_and_analogies": "...", "emphasis": "..."}}`. Each summary is at most 200 words, written as
instructions to the tutor, and says only what your entries for that aspect show.

`coverage.json`: `{{"<video_id>": [block_start, ...]}}`, every block you read.

Before you finish, run `python3 check.py`. It checks the excerpts, sources, summaries and coverage the way
the acceptance check will. Fix what it reports and run it again.
