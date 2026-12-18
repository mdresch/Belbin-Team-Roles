"""Classify a chat history export by Belbin team role, per conversation.

Runs offline with no API key and no third-party packages: each of the user's
own sentences is scored against the role keywords in prompts.py (plus a small
set of chat-specific cues), the scores are summed per conversation, and the
top role becomes that chat's label.

With --llm, sentences are instead labelled by the existing LLM pipeline in
utils.py (Claude, local LLM or Gemini, whichever is configured).

Usage:
    python classify_chats.py conversations.json
    python classify_chats.py conversations.json --out-dir output --llm

Input: a claude.ai export (conversations.json, list of conversations with
`chat_messages`) or a ChatGPT export (conversations.json with `mapping`).
Only messages written by the user are read; assistant replies are skipped.

Outputs (in --out-dir, default ./output, which is git-ignored):
    chat_roles.csv   one row per conversation: top role, runner-up, scores
    summary.md       role distribution across all conversations

The export contains private conversations. Keep it, and these outputs, out
of version control; the summary holds only titles, labels and counts.
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

from prompts import BELBIN_ROLE_PROMPTS

ROLES = [
    "Shaper", "Implementer", "Completer Finisher",
    "Plant", "Monitor Evaluator", "Specialist",
    "Co-ordinator", "Teamworker", "Resource Investigator",
]
CATEGORY = {
    "Shaper": "action", "Implementer": "action", "Completer Finisher": "action",
    "Plant": "thought", "Monitor Evaluator": "thought", "Specialist": "thought",
    "Co-ordinator": "people", "Teamworker": "people", "Resource Investigator": "people",
}

# The prompts.py keywords describe meeting talk. People talking to an AI
# assistant phrase the same behaviour differently, so add a few chat cues.
CHAT_CUES = {
    "Shaper": ["need to", "must", "asap", "just do", "make it happen", "we should", "let's go", "deadline"],
    "Implementer": ["step by step", "set up", "implement", "build", "plan", "checklist", "workflow",
                    "how do i", "configure", "deploy", "script", "automate"],
    "Completer Finisher": ["fix", "typo", "proofread", "polish", "double-check", "check for errors",
                           "correct", "review my", "final version", "consistent"],
    "Plant": ["what if", "idea", "imagine", "brainstorm", "creative", "novel", "invent", "concept",
              "alternative way"],
    "Monitor Evaluator": ["pros and cons", "compare", "evaluate", "trade-off", "tradeoff", "risk",
                          "is it worth", "which is better", "assess", "critique", "weigh"],
    "Specialist": ["explain", "how does", "what is", "technical", "in depth", "detail", "architecture",
                   "regulation", "compliance", "standard", "specification"],
    "Co-ordinator": ["team", "delegate", "assign", "roles", "responsibilities", "stakeholder",
                     "align", "agenda", "meeting", "governance"],
    "Teamworker": ["thank", "thanks", "appreciate", "help them", "support", "colleague", "feedback",
                   "morale", "together"],
    "Resource Investigator": ["find", "search", "research", "options", "tools", "vendors", "resources",
                              "market", "opportunit", "network", "contacts", "latest"],
}

MIN_WORDS = 4
MAX_CHARS = 400


# ---------------------------------------------------------------- keywords

def prompt_keywords():
    """Read each role's keyword list out of BELBIN_ROLE_PROMPTS."""
    out = {}
    for prompt in BELBIN_ROLE_PROMPTS.values():
        for line in prompt.splitlines():
            m = re.match(r"- ([A-Za-z\- ]+?): .*?Keywords: (.+)$", line.strip())
            if m and m.group(1) in ROLES:
                kws = re.sub(r"\([^)]*\)", "", m.group(2)).rstrip(".")
                out[m.group(1)] = [k.strip().lower() for k in kws.split(",") if k.strip()]
    return out


def compile_patterns():
    base = prompt_keywords()
    patterns = {}
    for role in ROLES:
        phrases = sorted(set(base.get(role, []) + CHAT_CUES[role]))
        compiled = []
        for phrase in phrases:
            words = phrase.split()
            # Allow inflections (decide -> decided) on longer final words only,
            # so short words like "do" do not match "document".
            tail = r"\w*" if len(words[-1]) >= 4 else ""
            body = r"\s+".join(re.escape(w) for w in words)
            compiled.append((phrase, re.compile(r"\b" + body + tail + r"\b", re.I)))
        patterns[role] = compiled
    return patterns


# ---------------------------------------------------------------- input

def _text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return ""


def load_conversations(path):
    """Yield (conversation_id, title, [user message texts])."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("conversations", [data])
    for i, convo in enumerate(data):
        cid = convo.get("uuid") or convo.get("id") or convo.get("conversation_id") or str(i)
        title = convo.get("name") or convo.get("title") or "(untitled)"
        texts = []
        if "chat_messages" in convo:  # claude.ai
            for msg in convo["chat_messages"]:
                if msg.get("sender") == "human":
                    texts.append(msg.get("text") or _text_of(msg.get("content")))
        elif "mapping" in convo:  # ChatGPT
            nodes = [n.get("message") for n in convo["mapping"].values() if n.get("message")]
            nodes.sort(key=lambda m: m.get("create_time") or 0)
            for msg in nodes:
                if (msg.get("author") or {}).get("role") == "user":
                    texts.append(_text_of((msg.get("content") or {}).get("parts")))
        yield cid, title, [t for t in texts if t]


def split_sentences(text):
    text = re.sub(r"```.*?```", " ", text, flags=re.S)  # drop code blocks
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        part = part.strip()
        if len(part.split()) >= MIN_WORDS and len(part) <= MAX_CHARS:
            yield part


# ---------------------------------------------------------------- scoring

def score_sentence_keywords(sentence, patterns):
    scores = {}
    for role, compiled in patterns.items():
        hits = [phrase for phrase, rx in compiled if rx.search(sentence)]
        if hits:
            scores[role] = hits
    return scores


def score_sentence_llm(sentence):
    # Imported lazily: utils.py needs config.py and the LLM client packages.
    from utils import get_llm_belbin_role
    role, keywords, _context, status = get_llm_belbin_role(sentence)
    if status == "SUCCESS" and role in ROLES:
        return {role: keywords or [role]}
    return {}


def classify(path, use_llm=False):
    patterns = None if use_llm else compile_patterns()
    results = []
    for cid, title, texts in load_conversations(path):
        totals = Counter()
        evidence = defaultdict(Counter)
        n_sentences = n_scored = 0
        for text in texts:
            for sentence in split_sentences(text):
                n_sentences += 1
                hits = score_sentence_llm(sentence) if use_llm else score_sentence_keywords(sentence, patterns)
                if hits:
                    n_scored += 1
                for role, kws in hits.items():
                    totals[role] += len(kws)
                    evidence[role].update(kws)
        ranked = sorted(totals.items(), key=lambda kv: (-kv[1], ROLES.index(kv[0])))
        top = ranked[0][0] if ranked else "Unclassified"
        second = ranked[1][0] if len(ranked) > 1 else ""
        total = sum(totals.values())
        results.append({
            "conversation_id": cid,
            "title": title,
            "user_messages": len(texts),
            "sentences": n_sentences,
            "sentences_matched": n_scored,
            "top_role": top,
            "category": CATEGORY.get(top, ""),
            "confidence": round(ranked[0][1] / total, 2) if ranked else 0.0,
            "runner_up": second,
            "top_evidence": "; ".join(k for k, _ in evidence[top].most_common(5)) if ranked else "",
            "scores": json.dumps({r: totals[r] for r in ROLES if totals[r]}),
        })
    return results


# ---------------------------------------------------------------- output

def write_csv(results, path):
    fields = list(results[0].keys()) if results else ["conversation_id"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)


def summary_markdown(results, method):
    labelled = [r for r in results if r["top_role"] in ROLES]
    counts = Counter(r["top_role"] for r in labelled)
    cats = Counter(r["category"] for r in labelled)
    weight = Counter()
    for r in labelled:
        for role, v in json.loads(r["scores"]).items():
            weight[role] += v
    wsum = sum(weight.values()) or 1

    lines = [
        "# Belbin role summary of chat history",
        "",
        f"Method: {method}. Conversations: {len(results)}, labelled: {len(labelled)}, "
        f"unclassified: {len(results) - len(labelled)}.",
        "",
        "## Top role per conversation",
        "",
        "| Role | Category | Chats | Share of chats | Share of all keyword evidence |",
        "|---|---|---|---|---|",
    ]
    order = sorted(ROLES, key=lambda r: (-counts[r], -weight[r], ROLES.index(r)))
    for role in order:
        share = counts[role] / len(labelled) if labelled else 0
        lines.append(f"| {role} | {CATEGORY[role]} | {counts[role]} | {share:.0%} | {weight[role] / wsum:.0%} |")
    lines += ["", "## Category balance", ""]
    for cat in ("action", "thought", "people"):
        lines.append(f"- {cat.title()}: {cats[cat]} chats")
    if labelled:
        lead = [r for r in order if counts[r]][:3]
        lines += ["", "## Reading", "",
                  f"Your most frequent roles are {', '.join(lead)}. "
                  "Roles with little or no evidence may be ones you rarely use when talking to an AI "
                  "assistant, not necessarily ones you lack in a team.",
                  "", "## Conversations", "",
                  "| Title | Top role | Runner-up | Confidence |", "|---|---|---|---|"]
        for r in results:
            title = r["title"].replace("|", "/")[:80]
            lines.append(f"| {title} | {r['top_role']} | {r['runner_up']} | {r['confidence']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export", help="path to conversations.json")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--llm", action="store_true", help="label sentences with the LLM pipeline in utils.py")
    args = ap.parse_args(argv)

    results = classify(args.export, use_llm=args.llm)
    if not results:
        sys.exit("No conversations found in the export.")
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "chat_roles.csv")
    md_path = os.path.join(args.out_dir, "summary.md")
    write_csv(results, csv_path)
    method = "LLM pipeline (utils.get_llm_belbin_role)" if args.llm else "offline keyword scoring"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(summary_markdown(results, method))

    for r in results:
        print(f"{r['top_role']:<22} {r['confidence']:>4}  {r['title']}")
    print(f"\nWrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
