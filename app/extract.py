import re
import pymupdf
from . import ocr

NOISE = re.compile(r"^(Reprint\s+\d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)

def extract_pages(data, *, use_ocr=True):
    pages = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for number, page in enumerate(doc, 1):
            mid = page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            # Detect two-column layouts; single-column pages use natural reading order.
            two = any(b[2] < mid + 15 for b in blocks) and any(b[0] > mid - 15 for b in blocks)
            blocks.sort(key=lambda b: ((int(b[0] > mid - 15) if two else 0), b[1], b[0]))
            lines = []
            for b in blocks:
                for raw in b[4].splitlines():
                    line = re.sub(r"\s+", " ", raw).strip()
                    if line and not NOISE.fullmatch(line) and (not lines or line != lines[-1]):
                        lines.append(line)
            text="\n".join(lines)
            is_scan = len(re.findall(r"[A-Za-z]",text)) < 30 and bool(page.get_image_info())
            used_ocr=False
            if is_scan and use_ocr:
                recognized=ocr.recognize(page)
                if len(recognized.strip())>len(text.strip()):
                    text=recognized
                    used_ocr=True
            if text.strip():
                pages.append({"page":number,"text":text,"ocr":used_ocr})
    if sum(len(p["text"]) for p in pages) < 40:
        raise ValueError("No readable text found, even after OCR. Try a clearer PDF.")
    return pages
