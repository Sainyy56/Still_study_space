"""Import the seven instructor-provided files from a Drive ZIP or folder."""
import shutil, sys, zipfile
from pathlib import Path
from app.config import ROOT
import json

expected = {"Sound.pdf": ROOT / "assets/Sound.pdf"}
for item in json.loads((ROOT / "assets/images.json").read_text()):
    expected[item["filename"]] = ROOT / "static/images" / item["filename"]
if len(sys.argv) != 2:
    raise SystemExit("Usage: python -m scripts.import_assets /path/to/Sound-folder-or.zip")
source = Path(sys.argv[1]).expanduser()
if not source.exists():
    raise SystemExit(f"Source not found: {source}")
found = set()
if source.is_dir():
    for p in source.rglob("*"):
        if p.is_file() and p.name in expected:
            shutil.copyfile(p, expected[p.name]); found.add(p.name)
else:
    with zipfile.ZipFile(source) as z:
        for item in z.infolist():
            name = Path(item.filename).name
            if name in expected:
                expected[name].write_bytes(z.read(item)); found.add(name)
print("Imported:", ", ".join(sorted(found)))
print("Missing:", ", ".join(sorted(expected.keys() - found)) or "None")
