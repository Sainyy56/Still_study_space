import httpx
import numpy as np
from . import config as C

def embed(texts, query=False):
    prefix = "search_query: " if query else "search_document: "
    result = []
    for i in range(0, len(texts), 16):
        response = httpx.post(C.OLLAMA_URL + "/api/embed", json={"model": C.EMBED_MODEL, "input": [prefix+t for t in texts[i:i+16]]}, timeout=120)
        response.raise_for_status()
        result.extend(response.json()["embeddings"])
    vectors = np.asarray(result, dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

def chat(system, user):
    response = httpx.post(C.OLLAMA_URL + "/api/chat", json={"model": C.CHAT_MODEL, "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0.2, "num_ctx": 4096}}, timeout=180)
    response.raise_for_status()
    return response.json()["message"]["content"].strip()

def chat_stream(system,user):
    """Yield real Ollama message fragments; caller decides when it is safe to display."""
    import json
    payload={"model":C.CHAT_MODEL,"stream":True,
             "messages":[{"role":"system","content":system},{"role":"user","content":user}],
             "options":{"temperature":0.2,"num_ctx":4096}}
    with httpx.stream("POST",C.OLLAMA_URL+"/api/chat",json=payload,timeout=180) as response:
        response.raise_for_status()
        complete=False
        for line in response.iter_lines():
            if not line:continue
            obj=json.loads(line)
            if obj.get("error"):raise ValueError("Local model stream failed.")
            fragment=obj.get("message",{}).get("content","")
            if fragment:yield fragment
            if obj.get("done"):
                complete=True
                break
        if not complete:raise ValueError("Local model stream ended before completion.")
