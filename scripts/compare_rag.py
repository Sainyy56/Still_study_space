"""Paired model benchmark: python -m scripts.compare_rag --pdf assets/Sound.pdf"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from app import config as C, extract, chunker, llm, rag, retrieval, images

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf",default="assets/Sound.pdf")
    p.add_argument("--output",default="data/rag_comparison.json")
    p.add_argument("--retrieval-only",action="store_true")
    args=p.parse_args()
    pdf=Path(args.pdf)
    gold=json.loads((C.ROOT/"tests/golden.json").read_text())
    chunks=chunker.chunk_pages(extract.extract_pages(pdf.read_bytes()))
    vectors=llm.embed([c["text"] for c in chunks])
    query_vectors=llm.embed([g["q"] for g in gold],query=True)
    report={"models":{"chat":C.CHAT_MODEL,"embedding":C.EMBED_MODEL},"chunks":len(chunks),
            "minimum_cosine":C.MIN_SIM,"questions":[],"retrieval_only":args.retrieval_only}
    totals={name:{"retrieval_keyword_hits":0,"refusal_matches":0,"answer_keyword_hits":0,"image_matches":0,"seconds":0.}
            for name in ("semantic","hybrid_verified")}
    items=images.available(pdf.name)
    for number,(g,qv) in enumerate(zip(gold,query_vectors),1):
        cosine=vectors@qv
        valid=np.flatnonzero(cosine>=C.MIN_SIM*.8)
        candidates=[chunks[i] for i in valid]
        row={"question":g["q"],"expected_refusal":g.get("refuse",False),"top_cosine":round(float(cosine.max()),3)}
        for name,hybrid in (("semantic",False),("hybrid_verified",True)):
            start=time.perf_counter()
            ranked=retrieval.rank(g["q"],candidates,cosine[valid],C.TOP_K,hybrid)
            hits=[candidates[i] for i,*_ in ranked] if cosine.max()>=C.MIN_SIM else []
            matched=None if g.get("refuse") else any(w.lower() in c["text"].lower() for c in hits for w in g["words"])
            result={"retrieved_ids":[c["id"] for c in hits],"retrieved_pages":sorted({p for c in hits for p in c["pages"]}),
                    "retrieval_keyword_hit":matched}
            totals[name]["retrieval_keyword_hits"]+=bool(matched)
            if not args.retrieval_only:
                answer=rag.answer(g["q"],chunks,vectors,hybrid=hybrid,verification=hybrid)
                image=images.pick(g["q"],answer["answer"],items) if answer["grounded"] else None
                image_id=image["id"] if image else None
                gate=(not answer["grounded"])==bool(g.get("refuse"))
                word_ok=None if g.get("refuse") else answer["grounded"] and any(w.lower() in answer["answer"].lower() for w in g["words"])
                result.update({"answer":answer["answer"],"refusal_match":gate,"answer_keyword_hit":word_ok,"image_match":image_id==g["image"],"image":image_id,"verification":answer["verification"]})
                totals[name]["refusal_matches"]+=gate
                totals[name]["answer_keyword_hits"]+=bool(word_ok)
                totals[name]["image_matches"]+=image_id==g["image"]
            elapsed=time.perf_counter()-start
            totals[name]["seconds"]+=elapsed
            result["seconds"]=round(elapsed,3)
            row[name]=result
        report["questions"].append(row)
        print(f"{number:02}/{len(gold)} {g['q']}",flush=True)
    report["totals"]=totals
    report["in_scope_count"]=sum(not g.get("refuse") for g in gold)
    report["total_questions"]=len(gold)
    if args.retrieval_only:
        for row in totals.values():
            for key in ("refusal_matches","answer_keyword_hits","image_matches"): row.pop(key)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2))
    print(json.dumps(totals,indent=2));print("Saved:",out)
    print("Keyword matches are a proxy, not proof of factual correctness; review the saved answers and sources.")
if __name__=="__main__":main()
