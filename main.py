# main.py
"""Run the Belbin classifier over a labelled sentence file and save per-sentence results.

Usage:
    python main.py                                   # data/test.csv with the backend set in config.py
    LLM_BACKEND=ollama python main.py                # force a backend: claude | ollama | gemini
    SENTENCES_CSV=sentences.csv python main.py       # another input file
    python main.py --limit 5                         # quick smoke test

Input schema: sentence,category,role,tone (legacy belbin_category/expected_role/expected_tone also accepted).
Output: results/<backend>__<model>.csv, overwritten on each run. Feed it to evaluate.py.
"""
import argparse
import datetime
import json
import logging
import os
import re
import sys
import time

import pandas as pd

from prepare_data import load_labelled
import utils
from utils import ERROR_LABELS, get_llm_belbin_role, get_llm_category, get_llm_synonyms, get_llm_tone

logger = logging.getLogger("main")

CSV_HEADERS = [
    "sentence",
    "predicted_category", "expected_category", "category_match",
    "predicted_belbin_role", "expected_belbin_role", "role_match",
    "predicted_tone", "expected_tone", "tone_match",
    "predicted_category_keywords", "predicted_belbin_role_keywords", "predicted_belbin_role_context",
    "findings", "backend", "model", "timestamp",
]


def analyze_contribution(sentence, predict_tone=True):
    """Category -> role (with synonym fallback when the role is Unknown) -> tone."""
    category, category_keywords, category_context = get_llm_category(sentence)
    role, role_keywords, role_context = "Unknown", [], "Unknown"
    if category in ERROR_LABELS:
        role, role_context = category, f"Error in Category Step: {category_context}"
    else:
        role, role_keywords, role_context = get_llm_belbin_role(sentence, category=category)
        if str(role).lower() == "unknown":
            fb_role, fb_keywords, fb_context = get_llm_synonyms(sentence)
            if fb_role not in ERROR_LABELS:
                role, role_keywords, role_context = fb_role, fb_keywords, fb_context
    tone = get_llm_tone(sentence) if predict_tone else pd.NA
    return {
        "predicted_category": category,
        "predicted_category_keywords": category_keywords,
        "predicted_belbin_role": role,
        "predicted_belbin_role_keywords": role_keywords,
        "predicted_belbin_role_context": role_context,
        "predicted_tone": tone,
    }


def get_findings(category, role):
    category, role = str(category), str(role)
    for label in (role, category):
        if label in ERROR_LABELS:
            kind = "Safety Block" if "SAFETY" in label else "Technical Error"
            return f"{kind} during analysis ({label})"
    if category.lower() == "unknown" or role.lower() == "unknown":
        return "Analysis ambiguous (LLM returned Unknown)"
    return f"Analysis complete: Category={category}, Belbin Role={role}"


def _match(predicted, expected):
    return "✅" if str(predicted).strip().lower() == str(expected).strip().lower() else "❌"


def default_output_path(backend, model):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{backend}__{model}")
    return os.path.join("results", f"{safe}.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=os.environ.get("SENTENCES_CSV", "data/test.csv"))
    ap.add_argument("--output", default=os.environ.get("OUTPUT_CSV"))
    ap.add_argument("--limit", type=int, help="only the first N sentences")
    ap.add_argument("--no-tone", action="store_true", help="skip the tone prompt")
    args = ap.parse_args(argv)

    logging.basicConfig(level=getattr(logging, str(utils._cfg("LOG_LEVEL", "INFO")).upper(), logging.INFO),
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    df = load_labelled(args.input)
    if args.limit:
        df = df.head(args.limit)
    backend, model = utils.active_backend()
    output = args.output or default_output_path(backend, model)
    print(f"Classifying {len(df)} sentences from {args.input} with {backend} ({model})")

    rows, start = [], time.time()
    for i, case in enumerate(df.itertuples(index=False), 1):
        print(f"\n[{i}/{len(df)}] {case.sentence[:80]}")
        try:
            pred = analyze_contribution(case.sentence, predict_tone=not args.no_tone)
        except Exception as e:
            logger.exception(f"Fatal error on sentence {i}")
            pred = {"predicted_category": "FATALERROR", "predicted_belbin_role": "FATALERROR",
                    "predicted_belbin_role_context": f"Fatal Error: {e}", "predicted_tone": pd.NA}
        row = {
            "sentence": case.sentence,
            "expected_category": case.category, "expected_belbin_role": case.role, "expected_tone": case.tone,
            "predicted_category": pred.get("predicted_category"),
            "predicted_belbin_role": pred.get("predicted_belbin_role"),
            "predicted_tone": pred.get("predicted_tone"),
            "predicted_category_keywords": json.dumps(pred.get("predicted_category_keywords", [])),
            "predicted_belbin_role_keywords": json.dumps(pred.get("predicted_belbin_role_keywords", [])),
            "predicted_belbin_role_context": pred.get("predicted_belbin_role_context"),
            "backend": backend, "model": model,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        row["category_match"] = _match(row["predicted_category"], case.category)
        row["role_match"] = _match(row["predicted_belbin_role"], case.role)
        row["tone_match"] = pd.NA if args.no_tone else _match(row["predicted_tone"], case.tone)
        row["findings"] = get_findings(row["predicted_category"], row["predicted_belbin_role"])
        rows.append(row)
        print(f"  Category: {case.category:<8} -> {row['predicted_category']:<10} {row['category_match']}")
        print(f"  Role:     {case.role:<22} -> {row['predicted_belbin_role']:<22} {row['role_match']}")
        if not args.no_tone:
            print(f"  Tone:     {case.tone:<8} -> {row['predicted_tone']:<10} {row['tone_match']}")

    out = pd.DataFrame(rows, columns=CSV_HEADERS)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    out.to_csv(output, index=False)

    n = len(out)
    unknown = out["predicted_belbin_role"].astype(str).str.lower().eq("unknown").sum()
    errors = out["predicted_belbin_role"].isin(ERROR_LABELS).sum()
    print(f"\nSaved {n} rows to {output} in {time.time() - start:.0f}s")
    if n:
        print(f"Category accuracy: {out['category_match'].eq('✅').mean():.1%}")
        print(f"Role accuracy:     {out['role_match'].eq('✅').mean():.1%}  (Unknown: {unknown}, errors: {errors})")
        if not args.no_tone:
            print(f"Tone accuracy:     {out['tone_match'].eq('✅').mean():.1%}")
    print("Next: python evaluate.py results/*.csv")
    return 0 if errors < n else 1


if __name__ == "__main__":
    sys.exit(main())
