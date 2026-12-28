"""Modal workers for the Source Grounding retrieval comparison."""

import os
from pathlib import Path

import modal

app = modal.App("source-grounding-qwen")
volume = modal.Volume.from_name("source-grounding-qwen", create_if_missing=True)
root = Path("/data")
# SG_DATA keeps one dataset's corpus, index and rankings in a folder of the volume (models stay at the root).
DATA = os.environ.get("SG_DATA", "")
data = root / DATA
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers==4.57.6",
        "qwen-vl-utils==0.0.14",
        "scipy",
        "accelerate",
        "pillow",
        "qdrant-client==1.18.0",
        "pymupdf==1.28.0",
        "torchvision",
    )
    .env({"SG_DATA": DATA})
)
opts = {"image": image, "volumes": {root: volume}, "timeout": 3600}
models = {
    "Embed": "2c4565515e0f265c6511776e7193b22c0968ddc7",
    "Rerank": "b212dc8c91a8164aef1ea2de9c1a867611e75c04",
}


@app.function(**opts)
def warm():
    from huggingface_hub import snapshot_download

    for name, revision in models.items():
        snapshot_download(
            "Qwen/Qwen3-VL-" + ("Embedding" if name == "Embed" else "Reranker") + "-8B",
            revision=revision,
            local_dir=root / name,
        )
        volume.commit()
        print("Cached", name)


class Engine:
    """Use the pinned Qwen implementations, batching query-document pairs on GPU."""

    def __init__(self, name):
        import importlib.util
        import json
        import sys
        from io import BytesIO
        from zipfile import ZipFile

        import torch

        self.archive = ZipFile(BytesIO((data / "corpus.zip").read_bytes()))
        self.docs = json.loads(self.archive.read("docs.json"))
        self.rank = name == "Rerank"
        module = "qwen3_vl_reranker" if self.rank else "qwen3_vl_embedding"
        spec = importlib.util.spec_from_file_location(
            module, root / name / "scripts" / (module + ".py")
        )
        impl = importlib.util.module_from_spec(spec)
        sys.modules[module] = impl
        spec.loader.exec_module(impl)
        cls = impl.Qwen3VLReranker if self.rank else impl.Qwen3VLEmbedder
        self.model = cls(str(root / name), dtype=torch.bfloat16, attn_implementation="sdpa")
        if self.rank:
            self.model.processor.tokenizer.padding_side = "left"

    def document(self, row):
        from io import BytesIO

        from PIL import Image

        data = {"text": row["title"] + "\n" + row["text"]}
        if "image" in row:
            data["image"] = Image.open(BytesIO(self.archive.read(row["image"]))).convert("RGB")
        return data

    def infer(self, items, query=None):
        import torch

        m = self.model
        with torch.inference_mode():
            if not self.rank:
                inputs = (
                    [{"text": query}] if query is not None else [self.document(d) for d in items]
                )
                return m.process(inputs).float().cpu().tolist()
            pairs = [
                m.format_mm_instruction(
                    query,
                    None,
                    None,
                    d["text"],
                    d.get("image"),
                    None,
                    instruction=m.default_instruction,
                    fps=m.fps,
                    max_frames=m.max_frames,
                )
                for d in map(self.document, items)
            ]
            inputs = m.tokenize(pairs).to(m.model.device)
            if len(inputs["input_ids"]) != len(items) or not inputs["attention_mask"][:, -1].all():
                raise ValueError("Invalid Qwen batch")
            if sum("image" in d for d in items) != len(inputs.get("image_grid_thw", [])):
                raise ValueError("Missing Qwen slide")
            return m.compute_scores(inputs)


@app.function(**opts, gpu="H100")
def verify():
    e = Engine("Embed")
    r = Engine("Rerank")
    query = "What is dropout?"
    docs = [next(d for d in e.docs if d["kind"] == k) for k in ("slides", "videos", "topics")]
    vectors = e.infer(docs)
    print("dimensions", len(vectors), len(vectors[0]))
    print("batch", r.infer(docs, query))
    print(
        "individual",
        r.model.process({"query": {"text": query}, "documents": [r.document(d) for d in docs]}),
    )


# The 500-instance corpus is 3.6 times the 300's; allow four hours for embedding it.
@app.function(**{**opts, "timeout": 4 * 3600}, gpu="H100")
def build():
    import json
    import shutil
    import numpy as np
    from qdrant_client import QdrantClient, models as qm

    e = Engine("Embed")
    for f in data.glob("check-*.json"):
        f.unlink()
    db = QdrantClient(path="/tmp/index")
    for kind in ("slides", "notebooks", "topics", "answers", "videos"):
        ids = sorted(
            [i for i, d in enumerate(e.docs) if d["kind"] == kind],
            key=lambda i: len(e.docs[i]["text"]),
        )
        vectors = []
        for j in range(0, len(ids), 8):
            vectors.extend(e.infer([e.docs[i] for i in ids[j : j + 8]]))
            if j % 160 == 0:
                print(kind, j, flush=True)
        if not np.isfinite(vectors).all():
            raise ValueError(kind)
        db.create_collection(
            kind, vectors_config=qm.VectorParams(size=len(vectors[0]), distance=qm.Distance.COSINE)
        )
        db.upload_collection(kind, vectors=vectors, ids=ids, payload=[e.docs[i] for i in ids])
        print(kind, db.count(kind).count, len(vectors[0]), flush=True)
    db.close()
    shutil.make_archive(str(data / "index"), "zip", "/tmp/index")
    volume.commit()
    queries = json.loads(e.archive.read("queries.json"))
    db = QdrantClient(path="/tmp/index")
    candidates = {}
    for row in queries:
        candidates[row["id"]] = pool(db, e, row["course_code"], row["student"], row["question"])
    (data / "candidates.json").write_text(json.dumps(candidates))
    volume.commit()


def pool(db, engine, course, student, query, kind=None):
    from qdrant_client import models as qm

    vector = engine.infer([{"title": "", "text": ""}], query)[0]
    hits = []
    for k in [kind] if kind else ["slides", "notebooks", "topics", "answers", "videos"]:
        values = {"course": course}
        if k == "answers":
            values["student"] = student
        where = qm.Filter(
            must=[
                qm.FieldCondition(key=key, match=qm.MatchValue(value=value))
                for key, value in values.items()
            ]
        )
        hits.extend(
            db.query_points(
                k, query=vector, query_filter=where, limit=50, with_payload=False
            ).points
        )
    return [int(x.id) for x in sorted(hits, key=lambda x: (-x.score, x.id))[:50]]


def rerank(engine, query, ids):
    pairs = []
    ordered = sorted(ids, key=lambda i: ("image" in engine.docs[i], len(engine.docs[i]["text"])))
    for j in range(0, len(ordered), 8):
        batch = ordered[j : j + 8]
        scores = engine.infer([engine.docs[i] for i in batch], query)
        pairs.extend(zip(scores, batch, strict=True))
    return [i for _, i in sorted(pairs, key=lambda x: (-x[0], x[1]))[:20]]


@app.cls(**opts, gpu="H100", max_containers=5, scaledown_window=30)
class Search:
    @modal.enter()
    def start(self):
        import shutil
        from qdrant_client import QdrantClient

        shutil.unpack_archive(data / "index.zip", "/tmp/sg")
        self.db = QdrantClient(path="/tmp/sg")
        self.embedder = Engine("Embed")
        self.ranker = Engine("Rerank")

    @modal.method()
    def find(self, course, student, query, kind=None):
        ids = pool(self.db, self.embedder, course, student, query, kind)
        return rerank(self.ranker, query, ids)
