import uuid
import hashlib
import json
import re
import logging
import queue
import threading
import pymupdf
from fastapi.responses import StreamingResponse
from typing import Literal
import httpx
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import config as C, extract, chunker, llm, store, rag, images, figures, ocr

app = FastAPI(title="Still Tutor")
app.mount("/static", StaticFiles(directory=C.ROOT / "static"), name="static")

@app.get("/")
def home():
    return FileResponse(C.ROOT / "static/index.html")

@app.get("/study")
def study():
    return FileResponse(C.ROOT / "static/study.html")

@app.get("/topics")
def list_topics():
    return store.topics()

@app.get("/health")
def health():
    try:
        response = httpx.get(C.OLLAMA_URL + "/api/tags", timeout=3)
        response.raise_for_status()
        models = {m["name"] for m in response.json()["models"]}
        ready = all(any(x == m or x.startswith(m + ":") for x in models) for m in (C.CHAT_MODEL,C.EMBED_MODEL))
        return {"ready": ready, "model": C.CHAT_MODEL, "embedding": C.EMBED_MODEL, "ocr": ocr.backend()}
    except (httpx.HTTPError, KeyError):
        return {"ready": False, "model": C.CHAT_MODEL, "embedding": C.EMBED_MODEL, "ocr": ocr.backend()}

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    data = file.file.read(C.MAX_BYTES + 1)
    if len(data) > C.MAX_BYTES: raise HTTPException(413, "Maximum PDF size is 20 MB.")
    if not (file.filename or "").lower().endswith(".pdf") or not data.startswith(b"%PDF"):
        raise HTTPException(400, "Choose a valid PDF.")
    try:
        pages = extract.extract_pages(data)
        chunks = chunker.chunk_pages(pages)
        if not chunks: raise ValueError("No indexable text found.")
    except (ValueError, RuntimeError) as e:
        raise HTTPException(422, str(e))
    try:
        vectors = llm.embed([c["text"] for c in chunks])
    except httpx.HTTPError:
        raise HTTPException(503, "Ollama is unavailable. Start Ollama and pull the embedding model.")
    tid = uuid.uuid4().hex[:12]
    with pymupdf.open(stream=data,filetype="pdf") as doc:
        page_count=len(doc)
    ocr_pages=[p["page"] for p in pages if p.get("ocr")]
    known=C.ROOT/"assets/Sound.pdf"
    is_sound=known.is_file() and hashlib.sha256(data).digest()==hashlib.sha256(known.read_bytes()).digest()
    store.save(tid,file.filename,page_count,chunks,vectors,metadata={"ocrPages":ocr_pages,"curatedSound":is_sound})
    # Extraction is optional; keep the usable text index if a document has no detectable figures.
    try:
        extracted=figures.find_figures(data,store.directory(tid)/"figures")
    except (ValueError,RuntimeError,OSError) as exc:
        logging.getLogger(__name__).warning("Figure extraction failed: %s",exc)
        extracted=[]
    meta_path=store.directory(tid)/"index.json"
    meta=json.loads(meta_path.read_text());meta["figures"]=extracted
    temp=meta_path.with_suffix(".tmp");temp.write_text(json.dumps(meta));temp.replace(meta_path)
    return {"topicId":tid,"name":file.filename,"pages":page_count,"chunks":len(chunks),
            "ocrPages":ocr_pages,"diagramCount":len(extracted)}

class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)
    previousQuestion: str | None = Field(default=None, max_length=500)
    mode: Literal["standard", "detailed"] = "standard"
    liveDraft: bool = False

def get_topic(tid):
    try: return store.load(tid)
    except FileNotFoundError as e: raise HTTPException(404, str(e))
    except ValueError as e: raise HTTPException(400, str(e))

@app.post("/chat")
def ask(body: ChatIn):
    if len(body.question.strip()) < 2: raise HTTPException(422, "Enter a question.")
    meta, vectors = get_topic(body.topicId)
    try:
        result = rag.answer(body.question.strip(), meta["chunks"], vectors, body.previousQuestion, body.mode)
        image = None
        if result["grounded"]:
            try:
                image = images.pick_for_topic(rag.retrieval_query(body.question, body.previousQuestion),result["answer"],meta,result["sources"])
            except httpx.HTTPError:
                pass  # An optional diagram failure should not discard a valid text answer.
        return {**result, "image": image}
    except httpx.HTTPError:
        raise HTTPException(503, "The local AI is unavailable. Check Ollama and try again.")

@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    meta, _ = get_topic(topic_id)
    return [{**i,"url":i.get("url") or "/static/images/"+i["filename"]} for i in images.topic_images(meta)]

@app.get("/figures/{topic_id}/{filename}")
def figure_file(topic_id: str, filename: str):
    meta,_=get_topic(topic_id)
    if not re.fullmatch(r"fig_\d{3,}_\d{3,}\.png",filename) or filename not in {i["filename"] for i in meta.get("figures",[])}:
        raise HTTPException(404,"Figure not found.")
    path=store.directory(topic_id)/"figures"/filename
    if not path.is_file():raise HTTPException(404,"Figure not found.")
    return FileResponse(path,media_type="image/png")

@app.post("/chat/stream")
def stream_chat(body: ChatIn):
    if len(body.question.strip()) < 2:raise HTTPException(422,"Enter a question.")
    meta,vectors=get_topic(body.topicId)
    def events():
        messages=queue.Queue()
        def emit(stage,chars=0):
            messages.put({"type":"stage","stage":stage,"characters":chars})
        def run():
            try:
                result=rag.answer(body.question.strip(),meta["chunks"],vectors,body.previousQuestion,body.mode,stream=True,progress=emit,
                                  on_fragment=(lambda fragment:messages.put({"type":"draft","text":fragment})) if body.liveDraft else None)
                image=None
                if result["grounded"]:
                    emit("diagram")
                    try:
                        image=images.pick_for_topic(rag.retrieval_query(body.question,body.previousQuestion),result["answer"],meta,result["sources"])
                    except httpx.HTTPError:
                        pass
                # Checked-only mode never receives draft fragments; live mode replaces its
                # explicitly marked draft with the final checked answer or refusal.
                if not body.liveDraft:
                    for i in range(0,len(result["answer"]),24):
                        messages.put({"type":"delta","text":result["answer"][i:i+24]})
                messages.put({"type":"result","result":{**result,"image":image}})
            except (httpx.HTTPError,ValueError) as exc:
                logging.getLogger(__name__).warning("Stream failed: %s",exc)
                messages.put({"type":"error","message":"The local AI response was interrupted. Try again."})
            except Exception:
                logging.getLogger(__name__).exception("Unexpected stream error")
                messages.put({"type":"error","message":"Unable to complete this answer. Try again."})
            finally:
                messages.put(None)
        threading.Thread(target=run,daemon=True).start()
        while True:
            try:event=messages.get(timeout=15)
            except queue.Empty:
                event={"type":"heartbeat"}
            if event is None:break
            yield json.dumps(event,ensure_ascii=False)+"\n"
    return StreamingResponse(events(),media_type="application/x-ndjson",
                             headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
