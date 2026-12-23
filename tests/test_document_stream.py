import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pymupdf
from fastapi.testclient import TestClient
from app import config as C, extract, figures, store, rag, images
from app.main import app

def synthetic_scan():
    source=pymupdf.open();p=source.new_page();p.insert_text((50,75),"A scanned physics chapter.")
    png=p.get_pixmap(matrix=pymupdf.Matrix(2,2)).tobytes("png")
    doc=pymupdf.open();page=doc.new_page();page.insert_image(page.rect,stream=png)
    return doc.tobytes()

def synthetic_figure():
    source=pymupdf.open();p=source.new_page(width=250,height=140)
    p.draw_circle((125,60),45,color=(0,0,0),fill=(.7,.7,.7),width=3)
    png=p.get_pixmap().tobytes("png")
    doc=pymupdf.open();page=doc.new_page(width=400,height=600)
    page.insert_image(pymupdf.Rect(65,75,315,215),stream=png)
    page.insert_text((70,232),"Figure 1: Planetary orbit diagram",fontsize=12)
    page.insert_text((45,290),"An orbit describes motion around a central body.",fontsize=12)
    return doc.tobytes()

class DocumentTests(unittest.TestCase):
    @patch("app.ocr.recognize",return_value="Gravity attracts objects toward a central body. "*8)
    def test_scan_routes_to_ocr(self,recognize):
        result=extract.extract_pages(synthetic_scan())
        self.assertTrue(result[0]["ocr"])
        self.assertIn("Gravity",result[0]["text"])
        recognize.assert_called_once()

    def test_extract_captioned_raster(self):
        with tempfile.TemporaryDirectory() as temp:
            extracted=figures.find_figures(synthetic_figure(),temp)
            self.assertEqual(len(extracted),1)
            self.assertEqual(extracted[0]["page"],1)
            self.assertIn("orbit",extracted[0]["description"])
            self.assertTrue((Path(temp)/extracted[0]["filename"]).is_file())

    def test_no_full_page_scan_figures(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(figures.find_figures(synthetic_scan(),temp),[])

    def test_pdf_image_uses_verified_pages(self):
        item={"id":"fig_001_001","filename":"fig_001_001.png","title":"Planet orbit","description":"Planet orbit","keywords":["planet","orbit"],"origin":"pdf","page":1}
        meta={"topicId":"123456abcdef","name":"Other.pdf","figures":[item]}
        self.assertIsNone(images.pick_for_topic("planet orbit","planet orbit",meta,[{"pages":[2]}]))

class StreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        p=patch.object(C,"DATA",Path(self.tmp.name));p.start();self.addCleanup(p.stop)
        self.client=TestClient(app)
        self.tid="123456abcdef"
        store.save(self.tid,"Other.pdf",1,[{"id":"c0","pages":[1],"text":"A planet follows an orbit."}],np.array([[1.]],dtype=np.float32))

    @patch("app.llm.embed",return_value=np.array([[1.]]))
    def test_new_upload_persists_and_serves_figure(self,embed):
        result=self.client.post("/upload",files={"file":("Planet.pdf",synthetic_figure(),"application/pdf")})
        self.assertEqual(result.status_code,200)
        meta=result.json()
        self.assertEqual(meta["diagramCount"],1)
        listing=self.client.get("/images/"+meta["topicId"]).json()
        self.assertEqual(len(listing),1)
        image=self.client.get(listing[0]["url"])
        self.assertEqual(image.status_code,200)
        self.assertTrue(image.content.startswith(b"\x89PNG"))
        self.assertEqual(self.client.get("/figures/"+meta["topicId"]+"/fig_999_999.png").status_code,404)

    @patch("app.rag.verify",return_value=["c0"])
    @patch("app.llm.chat_stream",return_value=iter(["A planet follows ","an orbit."]))
    @patch("app.llm.embed",return_value=np.array([[1.]]))
    def test_stream_stage_order_and_final(self,embed,chat,verify):
        response=self.client.post("/chat/stream",json={"topicId":self.tid,"question":"What is an orbit?"})
        events=[json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(response.status_code,200)
        stages=[e["stage"] for e in events if e["type"]=="stage"]
        self.assertEqual(stages[:3],["retrieving","generating","verifying"])
        self.assertEqual("".join(e["text"] for e in events if e["type"]=="delta"),events[-1]["result"]["answer"])
        self.assertTrue(events[-1]["result"]["grounded"])

    @patch("app.rag.verify",return_value=[])
    @patch("app.llm.chat_stream",return_value=iter(["Unsupported draft"]))
    @patch("app.llm.embed",return_value=np.array([[1.]]))
    def test_rejected_draft_never_reaches_browser(self,embed,chat,verify):
        response=self.client.post("/chat/stream",json={"topicId":self.tid,"question":"What is an orbit?"})
        self.assertNotIn("Unsupported draft",response.text)
        self.assertIn("couldn't verify",response.text)
        self.assertIn('"grounded": false',response.text)

    @patch("app.rag.verify",return_value=["c0"])
    @patch("app.llm.chat_stream",return_value=iter(["A planet follows ","an orbit."]))
    @patch("app.llm.embed",return_value=np.array([[1.]]))
    def test_live_draft_fragments_precede_verification(self,embed,chat,verify):
        response=self.client.post("/chat/stream",json={"topicId":self.tid,"question":"What is an orbit?","liveDraft":True})
        events=[json.loads(line) for line in response.text.splitlines()]
        drafts=[(i,e["text"]) for i,e in enumerate(events) if e["type"]=="draft"]
        verifying=next(i for i,e in enumerate(events) if e.get("stage")=="verifying")
        self.assertEqual("".join(s for _,s in drafts),"A planet follows an orbit.")
        self.assertTrue(all(i<verifying for i,_ in drafts))
        self.assertFalse(any(e["type"]=="delta" for e in events))
        self.assertTrue(events[-1]["result"]["grounded"])

    @patch("app.rag.verify",return_value=[])
    @patch("app.llm.chat_stream",return_value=iter(["Unsupported draft"]))
    @patch("app.llm.embed",return_value=np.array([[1.]]))
    def test_live_draft_is_replaced_by_refusal(self,embed,chat,verify):
        response=self.client.post("/chat/stream",json={"topicId":self.tid,"question":"What is an orbit?","liveDraft":True})
        events=[json.loads(line) for line in response.text.splitlines()]
        self.assertTrue(any(e["type"]=="draft" for e in events))
        self.assertFalse(events[-1]["result"]["grounded"])
        self.assertNotIn("Unsupported draft",events[-1]["result"]["answer"])

if __name__=="__main__":unittest.main()
