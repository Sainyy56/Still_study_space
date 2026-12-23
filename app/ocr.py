"""Local OCR, using Tesseract if installed or Apple's Vision framework on macOS."""
import os
import hashlib
import threading
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from . import config as C

_BUILD_LOCK=threading.Lock()

def backend():
    if shutil.which("tesseract"): return "tesseract"
    if sys.platform=="darwin" and shutil.which("swiftc"): return "apple-vision"
    return None

def recognize(page):
    engine=backend()
    if not engine:
        raise ValueError("This PDF needs OCR. Install Tesseract (macOS: brew install tesseract) and try again.")
    # Limit raster memory even for unusually large pages.
    scale=min(2.5,2400/max(1,page.rect.width,page.rect.height))
    with tempfile.TemporaryDirectory(prefix="still-ocr-") as tmp:
        png=Path(tmp)/"page.png"
        page.get_pixmap(matrix=__import__("pymupdf").Matrix(scale,scale),alpha=False).save(str(png))
        try:
            if engine=="tesseract":
                cmd=["tesseract",str(png),"stdout","-l","eng","--psm","3"]
            else:
                cache=C.DATA/".ocr-cache"
                cache.mkdir(parents=True,exist_ok=True)
                source=C.ROOT/"scripts/vision_ocr.swift"
                executable=cache/("vision-"+hashlib.sha256(source.read_bytes()).hexdigest()[:12])
                with _BUILD_LOCK:
                    if not executable.is_file():
                        subprocess.run(["swiftc","-module-cache-path",str(cache),str(source),"-o",str(executable)],capture_output=True,text=True,timeout=90,check=True)
                cmd=[str(executable),str(png)]
            result=subprocess.run(cmd,capture_output=True,text=True,timeout=90,check=True)
            return result.stdout.strip()
        except (subprocess.SubprocessError,OSError) as e:
            raise ValueError(f"Local OCR failed ({engine}). Install or check Tesseract and re-upload the PDF.") from e
