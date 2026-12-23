import re

def chunk_pages(pages, target=140, overlap=30):
    if not 0 <= overlap < target:
        raise ValueError("Overlap must be smaller than chunk size.")
    # Associate every sentence fragment with its original page.
    units = []
    seen_pages = set()
    for page in pages:
        normalized = " ".join(page["text"].split()).casefold()
        if normalized in seen_pages:
            continue
        seen_pages.add(normalized)
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(page["text"].split())):
            words = sentence.split()
            for i in range(0, len(words), target):
                units.append((words[i:i+target], page["page"]))
    chunks, window, size = [], [], 0
    def emit():
        if window:
            chunks.append({"id": f"c{len(chunks):03d}", "text": " ".join(w for words, _ in window for w in words),
                           "pages": sorted({p for _, p in window})})
    for words, page in units:
        if size + len(words) > target and window:
            emit()
            tail = []
            remaining = overlap
            for old, oldpage in reversed(window):
                if not remaining: break
                take = old[-remaining:]
                tail.insert(0, (take, oldpage))
                remaining -= len(take)
            window = tail
            size = sum(len(w) for w, _ in tail)
            while window and size + len(words) > target:
                size -= len(window.pop(0)[0])
        window.append((words, page))
        size += len(words)
    emit()
    return chunks
