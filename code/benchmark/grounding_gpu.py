"""Modal workers for the Source Grounding retrieval comparison."""

import os
from pathlib import Path

import modal

app = modal.App("source-grounding")
volume = modal.Volume.from_name("source-grounding", create_if_missing=True)
root = Path("/data")
# SG_DATA keeps one dataset's corpus, index and rankings in a folder of the volume (models stay at the root).
DATA = os.environ.get("SG_DATA", "")
data = root / DATA
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers==5.20.0",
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
    "Embed": "a9e9f4e2bcfbebc07bfc37f415e90ec88e3ed894",
    "Rerank": "a83e1ff1cc02745110586d723807b0ee0e09c422",
}


@app.function(**opts)
def warm():
    from huggingface_hub import snapshot_download

    for name, revision in models.items():
        snapshot_download(
            f"nvidia/Nemotron-3.5-{name}-8B-BF16", revision=revision, local_dir=root / name
        )
        volume.commit()
        print("Cached", name)


class Engine:
    def __init__(self, name):
        import json
        from zipfile import ZipFile
        import torch
        from transformers import AutoProcessor, AutoModel, AutoModelForSequenceClassification

        from io import BytesIO

        self.archive = ZipFile(BytesIO((data / "corpus.zip").read_bytes()))
        self.docs = json.loads(self.archive.read("docs.json"))
        self.proc = AutoProcessor.from_pretrained(root / name)
        self.rank = name == "Rerank"
        cls = AutoModelForSequenceClassification if self.rank else AutoModel
        self.model = cls.from_pretrained(
            root / name,
            trust_remote_code=self.rank,
            dtype=torch.bfloat16,
            device_map={"": "cuda"},
            attn_implementation="sdpa",
        ).eval()
        if self.proc.tokenizer.pad_token_id is None:
            self.proc.tokenizer.pad_token = self.proc.tokenizer.eos_token

    def messages(self, d, query):
        from PIL import Image
        from io import BytesIO

        text = [{"type": "text", "text": d["title"] + "\n" + d["text"]}]
        imgs = []
        if "image" in d:
            imgs = [
                {
                    "type": "image",
                    "image": Image.open(BytesIO(self.archive.read(d["image"]))).convert("RGB"),
                }
            ]
        if self.rank:
            return [
                {"role": "query", "content": [{"type": "text", "text": query}]},
                {"role": "document", "content": text + imgs},
            ]
        if query is not None:
            return [
                {"role": "system", "content": "query:"},
                {"role": "user", "content": [{"type": "text", "text": query}]},
            ]
        return [{"role": "system", "content": "passage:"}, {"role": "user", "content": imgs + text}]

    def infer(self, items, query=None):
        import torch

        prompts = [self.messages(d, query) for d in items]
        x = self.proc.apply_chat_template(
            prompts,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to("cuda")
        if x.input_ids.shape[-1] > 32768:
            raise ValueError("Context overflow")
        if x.get("pixel_values") is not None:
            x["pixel_values"] = x.pixel_values.to(self.model.dtype)
        with torch.inference_mode():
            y = self.model(**x)
            if self.rank:
                return y.logits.float().flatten().tolist()
            mask = x.attention_mask.unsqueeze(-1)
            vec = (y.last_hidden_state * mask).sum(1) / mask.sum(1)
            return torch.nn.functional.normalize(vec.float(), dim=-1).tolist()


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


@app.cls(**opts, gpu="H100", max_containers=4, scaledown_window=30)
class Ranker:
    @modal.enter()
    def start(self):
        import json

        self.e = Engine("Rerank")
        self.q = json.loads(self.e.archive.read("queries.json"))
        self.candidates = json.loads((data / "candidates.json").read_text())

    @modal.method()
    def check(self, start):
        import json

        f = data / f"check-20-{start}.json"
        if f.exists():
            return start
        result = {}
        for row in self.q[start : start + 10]:
            ids = self.candidates[row["id"]]
            result[row["id"]] = rerank(self.e, row["question"], ids)
        f.write_text(json.dumps(result))
        volume.commit()
        return start


@app.function(**opts)
def check():
    import json
    from zipfile import ZipFile

    with ZipFile(data / "corpus.zip") as archive:
        total = len(json.loads(archive.read("queries.json")))
    for n in Ranker().check.map(range(0, total, 10), order_outputs=False):
        print("Done", n, flush=True)
    volume.reload()
    merged = {}
    for n in range(0, total, 10):
        merged.update(json.loads((data / f"check-20-{n}.json").read_text()))
    if len(merged) != total:
        raise ValueError("Incomplete rankings")
    (data / "top20.json").write_text(json.dumps(merged))
    volume.commit()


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
