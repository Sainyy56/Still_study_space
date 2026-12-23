"""Live model evaluation. Run: python -m scripts.evaluate assets/Sound.pdf"""
import argparse
import json
import time
from pathlib import Path
import httpx
from app import config as C, extract, chunker, llm, rag, images

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", default="assets/Sound.pdf")
    parser.add_argument("--report", default="data/evaluation.json")
    args = parser.parse_args()
    pdf = Path(args.pdf)
    pages = extract.extract_pages(pdf.read_bytes())
    gold = json.loads((C.ROOT / "tests/golden.json").read_text())
    report = {"models":{"embedding":C.EMBED_MODEL,"chat":C.CHAT_MODEL},"thresholds":{"text":C.MIN_SIM,"image":C.IMG_MIN_SIM},"retrieval":[], "questions":[]}
    print(f"Testing {len(gold)} questions on {len(pages)} physical pages.",flush=True)
    try:
        for size in (80,140,250):
            chunks = chunker.chunk_pages(pages,size,min(30,size//3))
            vectors = llm.embed([c["text"] for c in chunks])
            matches = 0; in_scores=[]; out_scores=[]
            for item in gold:
                hits=rag.retrieve(item["q"],chunks,vectors)
                score=float((vectors @ llm.embed([item["q"]],query=True)[0]).max())
                if item.get("refuse"): out_scores.append(score)
                else:
                    in_scores.append(score)
                    matches += any(w.lower() in c["text"].lower() for c,_ in hits for w in item.get("words",[]))
            row={"chunk_words":size,"chunks":len(chunks),"retrieval_keyword_hits":matches,"in_scope_count":len(in_scores),"lowest_in_scope":round(min(in_scores),3),"highest_out_of_scope":round(max(out_scores),3)}
            report["retrieval"].append(row)
            print(row,flush=True)
            if size==140: baseline=(chunks,vectors)
        chunks,vectors=baseline
        for idx,item in enumerate(gold,1):
            start=time.perf_counter()
            result=rag.answer(item["q"],chunks,vectors)
            image=images.pick(item["q"],result["answer"],images.available(pdf.name)) if result["grounded"] else None
            refusal_ok=(not result["grounded"])==bool(item.get("refuse"))
            keyword_ok=None if item.get("refuse") else any(w.lower() in result["answer"].lower() for w in item["words"])
            image_id=image["id"] if image else None
            row={"question":item["q"],"expected_refusal":bool(item.get("refuse")),"answer":result["answer"],"refusal_ok":refusal_ok,"answer_keyword_ok":keyword_ok,"expected_image":item["image"],"actual_image":image_id,"image_ok":image_id==item["image"],"top_score":round(result["top_score"],3),"source_pages":sorted({p for s in result["sources"] for p in s["pages"]}),"elapsed_seconds":round(time.perf_counter()-start,2)}
            report["questions"].append(row)
            print(f"{idx:02}/{len(gold)} | {item['q']} | gate {refusal_ok} | keywords {keyword_ok} | diagram {row['image_ok']} | {row['elapsed_seconds']}s",flush=True)
    except httpx.HTTPError as exc:
        raise SystemExit(f"Model connection failed: {exc}. Start Ollama and make sure both models are available.")
    rows=report["questions"]; in_rows=[r for r in rows if not r["expected_refusal"]]; out_rows=[r for r in rows if r["expected_refusal"]]
    report["summary"]={
        "answer_gate_pass":sum(r["refusal_ok"] for r in rows),"total":len(rows),
        "out_of_scope_refused":sum(r["refusal_ok"] for r in out_rows),"out_of_scope_total":len(out_rows),
        "answer_keyword_pass":sum(bool(r["answer_keyword_ok"]) and r["refusal_ok"] for r in in_rows),"in_scope_total":len(in_rows),
        "image_exact_match":sum(r["image_ok"] for r in rows),
        "mean_seconds":round(sum(r["elapsed_seconds"] for r in rows)/len(rows),2)}
    output=Path(args.report); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2))
    print("\nSummary:",json.dumps(report["summary"],indent=2),"\nSaved",output,flush=True)
    print("Keyword checks are proxies, not verified factual accuracy. Review answers and source excerpts manually.")
if __name__=="__main__": main()
