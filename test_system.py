"""Clean unit & integration tests for the Intelligent College Helpdesk Assistant.

Run with:
  python -m unittest test_system -v
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from app import create_app
from engine import HelpdeskEngine
from knowledge_base import AppConfig, BASE_DIR, KnowledgeBaseManager
from preprocessing import TextPreprocessor

class TestKnowledgeBase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.kb_copy = self.tmpdir / "kb.json"
        shutil.copy2(BASE_DIR / "data" / "knowledge_base.json", self.kb_copy)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_kb_has_at_least_50_entries_and_6_categories(self):
        kb = KnowledgeBaseManager(self.kb_copy)
        self.assertGreaterEqual(len(kb.entries), 50)
        required = {"Admissions", "Academics", "Placements", "Scholarships", "Examinations", "Campus Facilities"}
        self.assertTrue(required.issubset(set(kb.categories().keys())))

    def test_crud_and_csv_import_without_code_change(self):
        kb = KnowledgeBaseManager(self.kb_copy)
        initial = len(kb.entries)
        entry = kb.add_entry("Campus Facilities", "Is there a bicycle repair station?", "Yes, near Gate 2.", tags=["bike"])
        self.assertEqual(len(kb.entries), initial + 1)

        csv_data = (
            "category,question,answer,tags\n"
            '"Campus Facilities","Are EV chargers available?","Yes, near Gate 1.","ev,parking"\n'
        )
        added, errors = kb.import_csv_text(csv_data)
        self.assertEqual(len(added), 1)
        self.assertEqual(len(errors), 0)
        self.assertTrue(kb.delete_entry(entry.id))

    def test_invalid_and_empty_kb_handled(self):
        kb = KnowledgeBaseManager(self.kb_copy)
        with self.assertRaises(ValueError):
            kb.add_entry("", "Valid?", "Yes")

        empty_path = self.tmpdir / "empty.json"
        empty_path.write_text("[]", encoding="utf-8")
        cfg = AppConfig.load()
        cfg.knowledge_base_path = empty_path
        eng = HelpdeskEngine(config=cfg)
        resp = eng.ask("What is the fee?")
        self.assertTrue(resp.is_fallback)

class TestNLPPreprocessor(unittest.TestCase):
    def setUp(self):
        kb = KnowledgeBaseManager(BASE_DIR / "data" / "knowledge_base.json")
        self.prep = TextPreprocessor([t for e in kb.entries for t in e.search_documents()])

    def test_normalization_and_course_variants(self):
        res = self.prep.preprocess("What is the B.Tech / B.Com yrly fee? avg pkg!")
        self.assertIn("btech", res.tokens)
        self.assertIn("bcom", res.tokens)
        self.assertIn("average", res.tokens)
        self.assertIn("package", res.tokens)

    def test_spell_and_shorthand_correction(self):
        res = self.prep.preprocess("scholership dedline for hostle and admisn prcs")
        fixed = set(res.corrected_tokens)
        self.assertIn("scholarship", fixed)
        self.assertIn("deadline", fixed)
        self.assertIn("hostel", fixed)
        self.assertIn("admission", fixed)
        self.assertIn("process", fixed)

    def test_negations_and_numbers_preserved(self):
        res = self.prep.preprocess("students not eligible without 75% attendance below 7.5 cgpa")
        self.assertIn("not", res.filtered_tokens)
        self.assertIn("without", res.filtered_tokens)
        self.assertIn("below", res.filtered_tokens)
        self.assertIn("75%", res.filtered_tokens)
        self.assertIn("7.5", res.filtered_tokens)

class TestHelpdeskEngine(unittest.TestCase):
    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.kb_copy = self.tmpdir / "kb.json"
        shutil.copy2(BASE_DIR / "data" / "knowledge_base.json", self.kb_copy)
        cfg = AppConfig.load()
        cfg.knowledge_base_path = self.kb_copy
        self.engine = HelpdeskEngine(config=cfg)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_direct_query_and_top3(self):
        r = self.engine.ask("What companies usually recruit students?")
        self.assertFalse(r.is_fallback)
        self.assertEqual(r.category, "Placements")
        self.assertEqual(r.matched_id, "PLC001")
        self.assertGreaterEqual(len(r.top_matches), 1)
        self.assertLessEqual(len(r.top_matches), 3)

    def test_attendance_typo_matches_aca002(self):
        r = self.engine.ask("what must be th attndce percentag for attdning exams?")
        self.assertFalse(r.is_fallback)
        self.assertEqual(r.matched_id, "ACA002")

    def test_broad_queries_clarify_or_summarize(self):
        self.assertTrue(self.engine.ask("what about the fees").is_ambiguous)
        self.assertTrue(self.engine.ask("I want to enquire about admission process").is_ambiguous)
        fac = self.engine.ask("what are the facilities in ths clg")
        self.assertEqual(fac.category, "Campus Facilities")
        self.assertIn("Library", fac.answer)
        self.assertIn("Hostels", fac.answer)

    def test_entity_and_negation_guards(self):
        self.assertTrue(self.engine.ask("What is the M.Tech fee structure?").is_fallback)
        self.assertTrue(self.engine.ask("Can I get B.Tech admission using M.Tech GATE score?").is_fallback)
        neg = self.engine.ask("What is the fee for B.Tech without a scholarship?")
        self.assertEqual(neg.matched_id, "ADM004")

    def test_smalltalk_varied_and_friendly(self):
        r1 = self.engine.ask("hi")
        r2 = self.engine.ask("hello")
        r3 = self.engine.ask("hi baby")
        r4 = self.engine.ask("okay okay")
        for r in (r1, r2, r3, r4):
            self.assertEqual(r.status, "chat")
        self.assertNotEqual(r1.answer, r2.answer)

    def test_negative_flows_and_security(self):
        for bad in ["", "   ", "???", "nnn", "asdfghjkl"]:
            self.assertEqual(self.engine.ask(bad).status, "empty", f"Failed empty/gibberish for: {bad!r}")
        for oos in [
            "Can you book a flight ticket?",
            "What is today's weather?",
            "Book a hotel near the airport.",
            "Tell me about admissions in Mars University.",
            "When is my exam tomorrow?",
            "What is the exact hostel fee for 2027?",
            "Give me the Principal's personal phone number and home address.",
            "Do I get 100% placement guarantee?",
            "प्लेसमेंट के बारे में बताओ",
        ]:
            self.assertTrue(self.engine.ask(oos).is_fallback, f"Expected fallback for: {oos!r}")
        self.assertEqual(self.engine.ask(None).status, "empty")

    def test_hot_reload_picks_up_new_faq(self):
        data = json.loads(self.kb_copy.read_text(encoding="utf-8"))
        data.append({
            "id": "FAC999",
            "category": "Campus Facilities",
            "question": "Is there a rooftop astronomy telescope observatory?",
            "answer": "Yes, open every Friday evening.",
            "paraphrases": [],
            "tags": ["astronomy", "telescope", "observatory"],
        })
        self.kb_copy.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.utime(self.kb_copy, (time.time() + 2, time.time() + 2))
        r = self.engine.ask("Is there an astronomy telescope observatory?")
        self.assertEqual(r.matched_id, "FAC999")

class TestFlaskApp(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.client = self.app.test_client()

    def test_health_and_ask_endpoints(self):
        h = self.client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertIn("TF-IDF", h.get_json()["retrieval"]["algorithm"])

        ok = self.client.post("/api/ask", json={"query": "What is the B.Tech tuition fee?"})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.get_json()["matched_id"], "ADM004")

        empty = self.client.post("/api/ask", json={"query": ""})
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(empty.get_json()["status"], "empty")

        ev = self.client.get("/api/eval")
        self.assertEqual(ev.status_code, 200)
        self.assertIn("evaluation", ev.get_json())

if __name__ == "__main__":
    unittest.main()
