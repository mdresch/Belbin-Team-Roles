"""End-to-end check of main.py and evaluate.py with a fake LLM (no network)."""
import json
import os
import sys
import tempfile
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
if not os.path.exists("config.py"):
    with open("config.py", "w") as f:
        f.write("LLM_BACKEND = 'claude'\n")

import utils  # noqa: E402
import main  # noqa: E402
import evaluate  # noqa: E402
import prepare_data  # noqa: E402


class PipelineTest(unittest.TestCase):
    def setUp(self):
        truth = pd.read_csv("data/test.csv").set_index("sentence")

        def fake(prompt):
            s = next(x for x in truth.index if x in prompt)
            r = truth.loc[s]
            if "single word" in prompt:
                return r.tone.capitalize() + "."
            if "'category' and 'keywords'" in prompt:
                return "```json\n" + json.dumps({"category": r.category, "keywords": []}) + "\n```"
            if "previous attempt" in prompt:
                return json.dumps({"belbin_role": r.role})
            # First role attempt says Unknown for Plants, to exercise the synonym fallback.
            role = "Unknown" if r.role == "Plant" else r.role
            return json.dumps({"belbin_role": role, "belbin_role_keywords": [], "belbin_role_context": "c"})

        self._saved = (dict(utils._CALLERS), utils._resolved_backend)
        utils._CALLERS["claude"] = fake
        utils._resolved_backend = "claude"
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        utils._CALLERS.clear()
        utils._CALLERS.update(self._saved[0])
        utils._resolved_backend = self._saved[1]

    def test_end_to_end(self):
        out = os.path.join(self.tmp, "r.csv")
        main.main(["--output", out])
        df = pd.read_csv(out)
        self.assertEqual(len(df), len(pd.read_csv("data/test.csv")))
        self.assertFalse(df["predicted_belbin_role"].eq("Unknown").any())
        self.assertTrue(df["role_match"].eq("✅").all())
        self.assertTrue(df["tone_match"].eq("✅").all())
        report = os.path.join(self.tmp, "acc.md")
        evaluate.main([out, "--out", report])
        self.assertIn("Role confusion matrix", open(report, encoding="utf-8").read())

    def test_dataset_is_clean(self):
        df = prepare_data.load_labelled("sentences.csv")
        clean, _ = prepare_data.clean(df)
        self.assertEqual(len(clean), len(df), "sentences.csv has duplicates or bad labels; run prepare_data.py")


if __name__ == "__main__":
    unittest.main()
