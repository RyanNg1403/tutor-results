"""Modal search for the Tutor's search_materials: Nemotron embedding, then reranking, over course materials.

Uses the volume and index that grounding_gpu.py builds. SG_DATA selects the dataset folder at deploy time.
"""

import modal

from grounding_gpu import Engine, data
from grounding_gpu import opts as base

app = modal.App("source-grounding-materials")
opts = {**base, "image": base["image"].add_local_python_source("grounding_gpu")}
KINDS = ("slides", "notebooks", "videos")
POOL = 50


def best_scores(scored):
    """Each passage once, by its best score over the queries."""
    best = {}
    for score, item in scored:
        best[item] = max(score, best.get(item, score))
    return sorted(best, key=lambda item: (-best[item], item))


@app.cls(**opts, gpu="H100", max_containers=5, scaledown_window=60)
class Materials:
    @modal.enter()
    def start(self):
        import shutil

        from qdrant_client import QdrantClient

        shutil.unpack_archive(data / "index.zip", "/tmp/sg")
        self.db = QdrantClient(path="/tmp/sg")
        self.embedder = Engine("Embed")
        self.ranker = Engine("Rerank")

    def candidates(self, course, query):
        from qdrant_client import models as qm

        vector = self.embedder.infer([{"title": "", "text": ""}], query)[0]
        where = qm.Filter(must=[qm.FieldCondition(key="course", match=qm.MatchValue(value=course))])
        hits = [
            hit
            for kind in KINDS
            for hit in self.db.query_points(
                kind, query=vector, query_filter=where, limit=POOL, with_payload=False
            ).points
        ]
        return [int(hit.id) for hit in sorted(hits, key=lambda hit: (-hit.score, hit.id))[:POOL]]

    @modal.method()
    def rank(self, course, queries):
        """[source id, page, cell or start second], best first, for up to three phrasings."""
        docs = self.ranker.docs
        scored = []
        for query in queries:
            ids = sorted(
                self.candidates(course, query),
                key=lambda i: ("image" in docs[i], len(docs[i]["text"])),
            )
            for start in range(0, len(ids), 8):
                batch = ids[start : start + 8]
                scores = self.ranker.infer([docs[i] for i in batch], query)
                scored.extend(zip(scores, batch, strict=True))
        place = {"slides": "page", "notebooks": "number", "videos": "start"}
        return [
            [docs[i]["source_id"], docs[i][place[docs[i]["kind"]]]] for i in best_scores(scored)
        ]
