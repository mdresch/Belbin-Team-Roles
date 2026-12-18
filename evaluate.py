# evaluate.py
"""Accuracy report from one or more main.py result CSVs.

Usage:
    python evaluate.py results/*.csv                 # writes reports/accuracy.md
    python evaluate.py results/*.csv --out other.md

For each run: category, role and tone accuracy, Unknown/error counts, a
per-role table and a role confusion matrix. With several runs (for example
Claude, Ollama and Gemini on data/test.csv) it adds a side-by-side table.
"""
import argparse
import os
import sys

import pandas as pd

ROLES = ["Shaper", "Implementer", "Completer Finisher", "Plant", "Monitor Evaluator", "Specialist",
         "Co-ordinator", "Teamworker", "Resource Investigator"]
ERRORS = {"JSONERROR", "APIERROR", "SAFETY_BLOCKED", "LOCAL_API_ERROR", "PROCESSERROR", "FATALERROR"}


def _acc(pred, exp):
    return (pred.astype(str).str.strip().str.lower() == exp.astype(str).str.strip().str.lower()).mean()


def summarize(df):
    roles = df["predicted_belbin_role"].astype(str)
    s = {
        "sentences": len(df),
        "category_acc": _acc(df["predicted_category"], df["expected_category"]),
        "role_acc": _acc(df["predicted_belbin_role"], df["expected_belbin_role"]),
        "tone_acc": _acc(df["predicted_tone"], df["expected_tone"]) if df.get("predicted_tone") is not None and df["predicted_tone"].notna().any() else float("nan"),
        "role_unknown": int(roles.str.lower().eq("unknown").sum()),
        "role_errors": int(roles.isin(ERRORS).sum()),
    }
    # Role accuracy among sentences whose category was right: separates the two steps.
    ok = df["predicted_category"].astype(str).str.lower() == df["expected_category"].astype(str).str.lower()
    s["role_acc_given_right_category"] = _acc(df.loc[ok, "predicted_belbin_role"], df.loc[ok, "expected_belbin_role"]) if ok.any() else float("nan")
    return s


def _pct(x):
    return "n/a" if pd.isna(x) else f"{x:.1%}"


def _md_table(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    lines += ["| " + " | ".join([str(i)] + [str(v) for v in row]) + " |" for i, row in zip(df.index, df.values)]
    return "\n".join(lines)


def run_section(name, df):
    s = summarize(df)
    out = [f"## {name}", "",
           f"- Sentences: {s['sentences']}",
           f"- Category accuracy: {_pct(s['category_acc'])}",
           f"- Role accuracy: {_pct(s['role_acc'])} (when the category was right: {_pct(s['role_acc_given_right_category'])})",
           f"- Tone accuracy: {_pct(s['tone_acc'])}",
           f"- Role Unknown: {s['role_unknown']}, role errors: {s['role_errors']}", ""]

    hit = df["predicted_belbin_role"].astype(str).str.lower() == df["expected_belbin_role"].astype(str).str.lower()
    per_role = pd.DataFrame({"n": df.groupby("expected_belbin_role").size(),
                             "correct": hit.groupby(df["expected_belbin_role"]).sum().astype(int)})
    per_role["accuracy"] = (per_role["correct"] / per_role["n"]).map(_pct)
    per_role.index.name = "expected role"
    out += ["### Per role", "", _md_table(per_role.reindex([r for r in ROLES if r in per_role.index])), ""]

    pred = df["predicted_belbin_role"].astype(str).where(lambda p: p.isin(ROLES), "other")
    cm = pd.crosstab(df["expected_belbin_role"], pred).reindex(
        index=[r for r in ROLES if r in set(df["expected_belbin_role"])],
        columns=[r for r in ROLES + ["other"] if r in set(pred)], fill_value=0)
    cm.index.name = "expected \\ predicted"
    out += ["### Role confusion matrix", "", "Rows are the expected role, columns the predicted one. `other` is Unknown or an error.", "",
            _md_table(cm), ""]
    return s, "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="reports/accuracy.md")
    args = ap.parse_args(argv)

    summaries, sections = {}, []
    for path in args.results:
        df = pd.read_csv(path)
        if "backend" in df.columns and df["backend"].notna().any():
            name = f"{df['backend'].iloc[0]} ({df['model'].iloc[0]})"
        else:
            name = os.path.splitext(os.path.basename(path))[0]
        if name in summaries:
            name = f"{name} [{os.path.basename(path)}]"
        s, text = run_section(name, df)
        summaries[name] = s
        sections.append(text)

    side = pd.DataFrame(summaries).T
    table = pd.DataFrame({
        "sentences": side["sentences"].astype(int),
        "category": side["category_acc"].map(_pct),
        "role": side["role_acc"].map(_pct),
        "role (right category)": side["role_acc_given_right_category"].map(_pct),
        "tone": side["tone_acc"].map(_pct),
        "Unknown": side["role_unknown"].astype(int),
        "errors": side["role_errors"].astype(int),
    })
    table.index.name = "run"
    report = "\n".join(["# Accuracy report", "", "Generated by `python evaluate.py " + " ".join(args.results) + "`.", "",
                        "## Side by side", "", _md_table(table), ""] + sections)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report)
    print(_md_table(table))
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
