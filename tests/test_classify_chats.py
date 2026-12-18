import csv
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import classify_chats as cc  # noqa: E402

SAMPLE = os.path.join(ROOT, "samples", "sample_conversations.json")
EXPECTED = {
    "sample-1": "Shaper",
    "sample-2": "Monitor Evaluator",
    "sample-3": "Completer Finisher",
    "sample-4": "Plant",
    "sample-5": "Co-ordinator",
    "sample-6": "Resource Investigator",
    "sample-7": "Unclassified",
}


class TestClassifyChats(unittest.TestCase):
    def test_prompt_keywords_cover_all_roles(self):
        kws = cc.prompt_keywords()
        self.assertEqual(set(kws), set(cc.ROLES))

    def test_sample_labels(self):
        got = {r["conversation_id"]: r["top_role"] for r in cc.classify(SAMPLE)}
        self.assertEqual(got, EXPECTED)

    def test_only_user_messages_are_read(self):
        convos = {cid: texts for cid, _, texts in cc.load_conversations(SAMPLE)}
        self.assertEqual(len(convos["sample-1"]), 2)
        self.assertNotIn("Here is a draft agenda.", convos["sample-1"])

    def test_chatgpt_format(self):
        export = [{"id": "g1", "title": "gpt", "mapping": {
            "a": {"message": {"author": {"role": "user"}, "create_time": 1,
                              "content": {"parts": ["Compare the options and list the pros and cons please."]}}},
            "b": {"message": {"author": {"role": "assistant"}, "create_time": 2,
                              "content": {"parts": ["Brainstorm creative ideas now."]}}},
        }}]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(export, f)
        try:
            [r] = cc.classify(f.name)
            self.assertEqual(r["top_role"], "Monitor Evaluator")
        finally:
            os.unlink(f.name)

    def test_main_writes_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            cc.main([SAMPLE, "--out-dir", d])
            with open(os.path.join(d, "chat_roles.csv")) as f:
                self.assertEqual(len(list(csv.DictReader(f))), 7)
            with open(os.path.join(d, "summary.md")) as f:
                self.assertIn("## Top role per conversation", f.read())


if __name__ == "__main__":
    unittest.main()
