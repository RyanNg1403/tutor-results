"""Import verified lecturer style profiles into a database as a new run per subject.

    uv run python -m tests.tutor.style.load CS116 CS431 IT001 --container examforge-local-postgres-1
    uv run python -m tests.tutor.style.load CS116 CS431 IT001 --ssh mmlab --container examforge-pilot-postgres-1

Reads var/style/<subject>/output/ (verified.jsonl, summaries.verified.json, report.json) and writes
one tutor.style_runs row with its summaries, entries and entry sources, in one transaction through
psql inside the Postgres container. The newest run of a subject is the profile the Tutor reads, so an
import replaces the previous profile without deleting it. A source video must be a source of the
subject in this database; the import stops otherwise.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


STYLE_ROOT = Path(__file__).resolve().parents[4] / "var" / "style"
ASPECTS = ("communication", "terminology", "way_of_explaining", "examples_and_analogies", "emphasis")


def profile(subject: str, root: Path) -> dict:
    """Read one subject's verified output into the payload the SQL below consumes."""
    output = root / subject / "output"
    summaries = json.loads((output / "summaries.verified.json").read_text())
    entries = [
        json.loads(line)
        for line in (output / "verified.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if sorted(summaries) != sorted(ASPECTS):
        raise ValueError(f"{subject}: summaries must cover exactly {ASPECTS}")
    for entry in entries:
        if entry["aspect"] not in ASPECTS or not entry["sources"]:
            raise ValueError(f"{subject}: bad entry {entry['statement'][:60]!r}")
    return {
        "subject_code": subject,
        "report": json.loads((output / "report.json").read_text()),
        "summaries": summaries,
        "entries": [
            {
                "aspect": entry["aspect"],
                "statement": entry["statement"],
                "excerpt": entry["excerpt"],
                "sources": [
                    {"source_id": source["video_id"], "block_start": int(source["block_start"])}
                    for source in entry["sources"]
                ],
            }
            for entry in entries
        ],
    }


# One statement per subject. A missing source fails the foreign key, so the whole import rolls back.
INSERT = """
WITH payload AS (SELECT :'payload'::jsonb AS p),
subject AS (
  SELECT s.institution_id, s.id FROM app.subjects s, payload
  WHERE s.subject_code = p->>'subject_code'
),
run AS (
  INSERT INTO tutor.style_runs (institution_id, subject_id, report)
  SELECT subject.institution_id, subject.id, p->'report' FROM subject, payload
  RETURNING id, institution_id, subject_id
),
summaries AS (
  INSERT INTO tutor.style_summaries (institution_id, run_id, aspect, text)
  SELECT run.institution_id, run.id, s.key, s.value
  FROM run, payload, jsonb_each_text(p->'summaries') s
),
entries AS (
  INSERT INTO tutor.style_entries (institution_id, run_id, position, aspect, statement, excerpt)
  SELECT run.institution_id, run.id, e.position - 1, e.value->>'aspect',
         e.value->>'statement', e.value->>'excerpt'
  FROM run, payload, jsonb_array_elements(p->'entries') WITH ORDINALITY e(value, position)
  RETURNING id, position
),
sources AS (
  INSERT INTO tutor.style_entry_sources
    (institution_id, entry_id, subject_id, source_id, block_start, position)
  SELECT DISTINCT ON (entries.id, (s.value->>'source_id')::uuid, (s.value->>'block_start')::int)
         run.institution_id, entries.id, run.subject_id, (s.value->>'source_id')::uuid,
         (s.value->>'block_start')::int, s.position - 1
  FROM run, payload,
       jsonb_array_elements(p->'entries') WITH ORDINALITY e(value, position)
       JOIN entries ON entries.position = e.position - 1,
       jsonb_array_elements(e.value->'sources') WITH ORDINALITY s(value, position)
  ORDER BY entries.id, (s.value->>'source_id')::uuid, (s.value->>'block_start')::int, s.position
  RETURNING 1
)
SELECT json_build_object(
  'subject', (SELECT p->>'subject_code' FROM payload),
  'run_id', (SELECT id FROM run),
  'entries', (SELECT count(*) FROM entries),
  'sources', (SELECT count(*) FROM sources)
);
"""


def load(
    subject: str, root: Path, container: str, user: str, database: str, ssh: str | None = None
) -> dict:
    payload = json.dumps(profile(subject, root), ensure_ascii=False)
    script = f"\\set payload {_psql_literal(payload)}\nBEGIN;\n{INSERT}\nCOMMIT;\n"
    if ssh is None:
        command = ["docker", "exec", "-i", container, "psql", "-qAt", "-X", "-v", "ON_ERROR_STOP=1"]
        command += ["-U", user, "-d", database]
    else:
        # On the server, the container's own superuser and database names; no credential leaves it.
        inner = 'psql -qAt -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
        remote = f"docker exec -i {shlex.quote(container)} sh -c {shlex.quote(inner)}"
        command = ["ssh", "-o", "BatchMode=yes", ssh, remote]
    done = subprocess.run(
        command,
        input=script.encode(),
        capture_output=True,
        timeout=120,
    )
    if done.returncode != 0:
        raise RuntimeError(f"{subject}: {done.stderr.decode(errors='replace')[-800:]}")
    rows = [line for line in done.stdout.decode().splitlines() if line.startswith("{")]
    if not rows or json.loads(rows[-1])["run_id"] is None:
        raise RuntimeError(f"{subject}: subject not found in this database")
    return json.loads(rows[-1])


def _psql_literal(text: str) -> str:
    """Quote a value for psql's \\set, which keeps it as one variable on one line."""
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n") + "'"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("subjects", nargs="+")
    parser.add_argument("--root", type=Path, default=STYLE_ROOT)
    parser.add_argument("--container", default="examforge-local-postgres-1")
    parser.add_argument("--user", default="examforge_admin")
    parser.add_argument("--database", default="examforge")
    parser.add_argument("--ssh", help="server to run psql on, e.g. the pilot host")
    args = parser.parse_args()
    for subject in args.subjects:
        result = load(subject, args.root, args.container, args.user, args.database, args.ssh)
        print(json.dumps(result), file=sys.stdout, flush=True)


if __name__ == "__main__":
    main()
