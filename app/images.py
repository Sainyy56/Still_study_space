import json
import re
from functools import lru_cache
import numpy as np
from . import config as C, llm

def available(name):
    if name.lower() != "sound.pdf": return []
    return [i for i in json.loads((C.ROOT / "assets/images.json").read_text())
            if (C.ROOT / "static/images" / i["filename"]).is_file()]

@lru_cache(maxsize=8)
def index(descriptions):
    return llm.embed(list(descriptions))

# Generic science words cannot justify a specific diagram on their own.
GENERIC = {"sound", "vibration", "pressure", "pluck", "stretch"}
def has_anchor(combined, item):
    keys = [k.lower() for k in item["keywords"] if k.lower() not in GENERIC]
    matches=[k for k in keys if re.search(r"(?<!\w)"+re.escape(k)+r"(?:s|es)?(?!\w)",combined,re.I)]
    if item.get("origin")=="pdf":
        return len(set(matches))>=2
    return bool(matches)

def topic_images(meta):
    curated=available("Sound.pdf") if meta.get("curatedSound",meta["name"].lower()=="sound.pdf") else []
    extracted=[{**i,"url":f"/figures/{meta['topicId']}/{i['filename']}"} for i in meta.get("figures",[])]
    return curated+extracted

def pick_for_topic(question,answer,meta,sources):
    items=topic_images(meta)
    curated=[i for i in items if i.get("origin")!="pdf"]
    result=pick(question,answer,curated)
    if result:return result
    source_pages={p for s in sources for p in s["pages"]}
    extracted=[i for i in items if i.get("origin")=="pdf" and i.get("page") in source_pages]
    return pick(question,answer,extracted)

def pick(question, answer, items):
    combined = (question + " " + answer).lower()
    items = [i for i in items if has_anchor(combined,i)]
    if not items: return None
    descriptions = [f"{i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in items]
    iv = index(tuple(descriptions))
    qv = llm.embed([question, answer[:500]], query=True)
    scores = .6 * (iv @ qv[0]) + .4 * (iv @ qv[1])
    for j,i in enumerate(items):
        scores[j] += min(.09, .03*sum(k in combined for k in i["keywords"]))
    j = int(np.argmax(scores))
    if scores[j] < C.IMG_MIN_SIM: return None
    return {**items[j], "url": items[j].get("url") or "/static/images/" + items[j]["filename"], "score": round(float(scores[j]), 3)}
