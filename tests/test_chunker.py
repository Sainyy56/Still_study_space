import unittest
from app.chunker import chunk_pages

class ChunkTests(unittest.TestCase):
    def test_bounds_and_metadata(self):
        pages = [{"page":1,"text":"word "*300},{"page":2,"text":"other "*100}]
        chunks = chunk_pages(pages,80,20)
        self.assertTrue(all(0 < len(c["text"].split()) <= 80 for c in chunks))
        self.assertEqual({p for c in chunks for p in c["pages"]},{1,2})
    def test_empty(self):
        self.assertEqual(chunk_pages([]),[])
    def test_overlap(self):
        chunks = chunk_pages([{"page":1,"text":"One two three four five. Six seven eight nine ten. Eleven twelve thirteen."}],10,3)
        self.assertEqual(chunks[0]["text"].split()[-3:],chunks[1]["text"].split()[:3])
    def test_invalid_size(self):
        with self.assertRaises(ValueError): chunk_pages([],10,10)
if __name__=="__main__": unittest.main()
