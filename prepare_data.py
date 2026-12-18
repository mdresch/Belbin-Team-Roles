# prepare_data.py
"""Clean sentences.csv and write a fixed train/test split.

Usage:
    python prepare_data.py            # cleans sentences.csv in place, writes data/train.csv and data/test.csv

Schema (header row required): sentence,category,role,tone
  category: action | thought | people
  role:     one of the nine Belbin roles
  tone:     positive | neutral | negative

The split is stratified by role with a fixed seed, so data/test.csv stays the
same between runs and accuracy numbers can be compared across prompt or model
changes. Re-running only changes the split if sentences.csv changes.
"""
import argparse
import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

ROLE_TO_CATEGORY = {
    "Shaper": "action", "Implementer": "action", "Completer Finisher": "action",
    "Plant": "thought", "Monitor Evaluator": "thought", "Specialist": "thought",
    "Co-ordinator": "people", "Teamworker": "people", "Resource Investigator": "people",
}
TONES = {"positive", "neutral", "negative"}
COLUMNS = ["sentence", "category", "role", "tone"]

# Older column names, still accepted on input.
LEGACY_COLUMNS = {"belbin_category": "category", "expected_role": "role", "expected_tone": "tone"}
TONE_FIXES = {"postive": "positive"}


def load_labelled(path):
    """Read a labelled sentence file in the current or legacy schema, normalised."""
    df = pd.read_csv(path).rename(columns=LEGACY_COLUMNS)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}; expected header {','.join(COLUMNS)}")
    df = df[COLUMNS].copy()
    for c in COLUMNS:
        df[c] = df[c].astype(str).str.strip()
    df["category"] = df["category"].str.lower()
    df["tone"] = df["tone"].str.lower().replace(TONE_FIXES)
    return df


def clean(df):
    """Validate labels and drop duplicate sentences. Returns (clean_df, report lines)."""
    report = []
    bad_role = ~df["role"].isin(ROLE_TO_CATEGORY)
    bad_tone = ~df["tone"].isin(TONES)
    bad_cat = df["role"].map(ROLE_TO_CATEGORY) != df["category"]
    bad = bad_role | bad_tone | bad_cat
    if bad.any():
        report.append(f"Dropped {bad.sum()} rows with invalid labels:")
        report += [f"  {r.sentence[:60]!r} role={r.role} cat={r.category} tone={r.tone}" for r in df[bad].itertuples()]
    df = df[~bad]

    key = df["sentence"].str.lower()
    conflicting = df.groupby(key)[["role", "tone"]].nunique().max(axis=1) > 1
    if conflicting.any():
        report.append(f"Dropped {conflicting.sum()} sentences labelled inconsistently:")
        report += [f"  {s[:60]!r}" for s in conflicting[conflicting].index]
        df = df[~key.isin(conflicting[conflicting].index)]
        key = df["sentence"].str.lower()
    dups = key.duplicated()
    report.append(f"Dropped {dups.sum()} duplicate sentences.")
    return df[~dups].reset_index(drop=True), report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="sentences.csv")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-rewrite", action="store_true", help="do not write the cleaned file back to --input")
    args = ap.parse_args()

    df, report = clean(load_labelled(args.input))
    print("\n".join(report))
    if not args.no_rewrite:
        df.to_csv(args.input, index=False)
        print(f"Wrote {len(df)} clean rows back to {args.input}")

    train, test = train_test_split(df, test_size=args.test_size, random_state=args.seed, stratify=df["role"])
    os.makedirs(args.out_dir, exist_ok=True)
    train.sort_index().to_csv(os.path.join(args.out_dir, "train.csv"), index=False)
    test.sort_index().to_csv(os.path.join(args.out_dir, "test.csv"), index=False)
    print(f"Split: {len(train)} train / {len(test)} test -> {args.out_dir}/")
    print(test["role"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    sys.exit(main())
