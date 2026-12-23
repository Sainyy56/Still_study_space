import json
import re
import numpy as np
from . import config as C

def directory(topic_id):
    if not re.fullmatch(r"[a-f0-9]{12}", topic_id):
        raise ValueError("Invalid topic ID.")
    return C.DATA / topic_id

def save(topic_id, name, pages, chunks, vectors, *, metadata=None):
    path = directory(topic_id)
    path.mkdir(parents=True, exist_ok=False)
    np.save(path / "vectors.npy", vectors)
    (path / "index.json").write_text(json.dumps({"topicId": topic_id, "name": name, "pages": pages, "chunks": chunks, "embeddingModel": C.EMBED_MODEL, **(metadata or {})}))

def load(topic_id):
    path = directory(topic_id)
    if not (path / "index.json").exists():
        raise FileNotFoundError("Upload a chapter first.")
    meta = json.loads((path / "index.json").read_text())
    if meta["embeddingModel"] != C.EMBED_MODEL:
        raise ValueError("Embedding model changed. Re-upload this chapter.")
    return meta, np.load(path / "vectors.npy", allow_pickle=False)

def topics():
    if not C.DATA.exists(): return []
    result = []
    for path in C.DATA.glob("*/index.json"):
        try:
            meta = json.loads(path.read_text())
            result.append({**{k: meta[k] for k in ("topicId","name","pages")}, "chunks": len(meta["chunks"]), "diagramCount": len(meta.get("figures",[])), "ocrPages": meta.get("ocrPages",[])})
        except (ValueError, KeyError): continue
    return result
