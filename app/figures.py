"""Extract captioned raster or vector-rendered figures from a PDF."""
import hashlib
import re
from pathlib import Path
import pymupdf
from . import retrieval

CAPTION=re.compile(r"^\s*(?:fig(?:ure)?\.?|diagram|illustration)\s+(?:\d+[.\-]?)+[a-z]?(?:[.:)\s-]+)(.+)",re.I|re.S)
def find_figures(data, output, limit=40):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    results=[]; seen=set()
    with pymupdf.open(stream=data,filetype="pdf") as doc:
        for number,page in enumerate(doc,1):
            blocks=[b for b in page.get_text("blocks") if b[6]==0 and b[4].strip()]
            for cap in blocks:
                caption=" ".join(cap[4].split())
                caption=re.sub(r"((?:Fig(?:ure)?\.?\s*\d+(?:\.\d+)*[:.]?\s*))(?:\1)+",r"\1",caption,flags=re.I)
                match=CAPTION.match(caption)
                if not match: continue
                subject=match.group(1).strip()
                if len(subject)<5:continue
                # Find image immediately above caption in its column; ignore background/full-page scans.
                cr=pymupdf.Rect(cap[:4]); candidates=[]
                for info in page.get_image_info():
                    rect=pymupdf.Rect(info["bbox"]) & page.rect
                    overlap=max(0,min(rect.x1,cr.x1)-max(rect.x0,cr.x0))
                    if rect.get_area() > page.rect.get_area()*.45 or rect.width<45 or rect.height<35:continue
                    if overlap>=.35*min(rect.width,cr.width) and -5<=cr.y0-rect.y1<=45:
                        candidates.append((abs(cr.y0-rect.y1),rect))
                if candidates:
                    rect=min(candidates,key=lambda x:x[0])[1]
                else:
                    # Vector diagrams: crop empty area immediately above a caption, bounded by preceding body text.
                    margin=10
                    x0=max(0,cr.x0-margin); x1=min(page.rect.width,cr.x1+margin)
                    if x1-x0 < 55:continue
                    above=[b[3] for b in blocks if b is not cap and b[3]<=cr.y0
                           and min(b[2],x1)-max(b[0],x0)>.25*(x1-x0)]
                    y0=max(max(above,default=0)+3,cr.y0-230)
                    if cr.y0-y0<40:continue
                    rect=pymupdf.Rect(x0,y0,x1,cr.y0-3)
                if rect.is_empty or rect.width<45 or rect.height<35:continue
                pix=page.get_pixmap(matrix=pymupdf.Matrix(1.7,1.7),clip=rect,alpha=False)
                if pix.width<65 or pix.height<55:continue
                # Ignore mostly blank crops; use byte digest to suppress exact duplicates.
                samples=pix.samples
                if len(samples) and sum(v<225 for v in samples[::9])/max(1,len(samples[::9]))<.012:continue
                png=pix.tobytes("png"); digest=hashlib.sha256(png).hexdigest()
                if digest in seen:continue
                seen.add(digest)
                fid=f"fig_{number:03d}_{len(results)+1:03d}"
                filename=f"{fid}.png"; (output/filename).write_bytes(png)
                keywords=list(dict.fromkeys(w for w in retrieval.tokens(subject) if len(w)>3 and not w.isdigit()))[:15]
                if not keywords:
                    (output/filename).unlink(); continue
                results.append({"id":fid,"filename":filename,"title":caption[:180],"description":subject[:500],"keywords":keywords,"page":number,"origin":"pdf"})
                if len(results)>=limit:return results
    return results
