import unittest
from unittest.mock import patch
import numpy as np
from app import retrieval, rag, images

class AdvancedRagTests(unittest.TestCase):
    def setUp(self):
        self.chunks=[
            {"id":"c0","pages":[1],"text":"Sound travels through air and water."},
            {"id":"c1","pages":[2],"text":"Rarefaction is a region of low pressure."},
            {"id":"c2","pages":[3],"text":"Echoes result from reflection."}]
        self.vectors=np.eye(3,dtype=np.float32)

    def test_bm25_exact_scientific_term(self):
        values=retrieval.bm25("Explain rarefaction",[c["text"] for c in self.chunks])
        self.assertEqual(int(values.argmax()),1)
        self.assertEqual(values[0],0)

    def test_hybrid_promotes_lexical_match(self):
        cosine=np.array([.70,.66,.60])
        self.assertEqual(retrieval.rank("rarefaction",self.chunks,cosine,1,False)[0][0],0)
        self.assertEqual(retrieval.rank("rarefaction",self.chunks,cosine,1,True)[0][0],1)

    @patch("app.llm.chat")
    @patch("app.llm.embed",return_value=np.array([[.2,.3,.1]]))
    def test_lexical_cannot_bypass_semantic_gate(self,embed,chat):
        self.assertFalse(rag.answer("rarefaction",self.chunks,self.vectors)["grounded"])
        chat.assert_not_called()

    @patch("app.llm.embed")
    def test_generic_image_match_abstains(self,embed):
        item={"title":"Vocal cords","keywords":["voice","vocal cords","larynx"],"description":"Human voice"}
        self.assertIsNone(images.pick("What is audible range of human hearing?","20 Hz to 20000 Hz",[item]))
        embed.assert_not_called()

    def test_specific_diagram_anchor(self):
        self.assertTrue(images.has_anchor("A bell vibrates when struck.",{"keywords":["bell","vibration"]}))
        self.assertFalse(images.has_anchor("All sounds are produced by vibration.",{"keywords":["bell","vibration"]}))

    @patch("app.llm.chat",return_value='{"supported": true,"source_ids":["fake"]}')
    def test_verifier_rejects_unknown_ids(self,chat):
        self.assertEqual(rag.verify("q","a",[],{"c0"}),[])

    @patch("app.llm.chat",return_value='{"supported": "true","source_ids":["c0"]}')
    def test_verifier_rejects_wrong_type(self,chat):
        self.assertEqual(rag.verify("q","a",[],{"c0"}),[])

    @patch("app.llm.chat",return_value='not JSON')
    def test_verifier_fails_closed(self,chat):
        self.assertEqual(rag.verify("q","a",[],{"c0"}),[])

    @patch("app.llm.chat",side_effect=["Rarefaction is low pressure.",'{"supported": true, "source_ids":["c1"]}'])
    @patch("app.llm.embed",return_value=np.array([[.5,.9,.55]]))
    def test_verified_answer_only_returns_supporting_ids(self,embed,chat):
        result=rag.answer("What is rarefaction?",self.chunks,self.vectors)
        self.assertEqual(result["verification"],"model_checked")
        self.assertEqual([s["id"] for s in result["sources"]],["c1"])

    @patch("app.llm.chat",side_effect=["Rarefaction is purple.",'{"supported":false,"source_ids":[]}'])
    @patch("app.llm.embed",return_value=np.array([[.5,.9,.55]]))
    def test_unsupported_answer_withheld(self,embed,chat):
        result=rag.answer("What is rarefaction?",self.chunks,self.vectors)
        self.assertFalse(result["grounded"])
        self.assertEqual(result["verification"],"rejected")
        self.assertEqual(result["sources"],[])

if __name__=="__main__":unittest.main()
