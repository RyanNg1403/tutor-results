"""Set aside about 30% of each course's videos; videos sharing a topic stay on one side."""
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED, SHARE = 2026, 0.3
result = {}
for course in ("CS116", "CS431", "IT001"):
    source = HERE.parent / "style" / course / "input"
    pairing = json.loads((source / "pairing.json").read_text())
    titles = {v["video_id"]: v["title"] for v in json.loads((source / "videos.json").read_text())}
    of_topic = defaultdict(set)
    for video, parts in pairing.items():
        for part in parts:
            of_topic[part["topic"]].add(video)
    groups, seen = [], set()
    for video in sorted(v for v in pairing if pairing[v]):
        if video in seen:
            continue
        group, stack = set(), [video]
        while stack:
            v = stack.pop()
            if v not in group:
                group.add(v)
                stack += [w for p in pairing[v] for w in of_topic[p["topic"]]]
        seen |= group
        groups.append(sorted(group))
    draw = random.Random(SEED)
    draw.shuffle(groups)
    test, limit = [], round(SHARE * len(seen))
    for group in groups:
        if len(test) + len(group) <= limit:
            test += group
    profile = sorted(seen - set(test))
    assert not {p["topic"] for v in profile for p in pairing[v]} & {p["topic"] for v in test for p in pairing[v]}
    unmapped = sorted(set(titles) - seen)
    result[course] = dict(test=sorted(test), profile=profile, unmapped=unmapped, trial=sorted(draw.sample(profile, 2)))
    print(course, "test", len(test), "profile", len(profile), "unmapped", len(unmapped), "trial", [titles[v] for v in result[course]["trial"]])
(HERE / "split.json").write_text(json.dumps(result, indent=1))
