# Belbin-Team-Roles
Belbin Team Roles https://cba-teams.hashnode.space/

# Belbin role analysis of meeting contributions

Classifies sentences from team meetings with an LLM, in three steps:

1. **Category**: action, thought or people.
2. **Belbin role** within that category: Shaper, Implementer, Completer Finisher (action); Plant, Monitor Evaluator, Specialist (thought); Co-ordinator, Teamworker, Resource Investigator (people). If the model answers Unknown, a fallback prompt asks across all nine roles.
3. **Tone**: positive, neutral or negative.

The LLM can be **Claude** (Anthropic), a **local model through Ollama**, or **Gemini**. The same labelled test set can be run on each and compared.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
cp config.example.py config.py  # then edit it
```

`config.py` is git-ignored. Keep API keys there or, better, in environment variables (`ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`); any setting in `config.py` can be overridden by an environment variable of the same name. Never put a key in a notebook or other tracked file: this repo is public.

The main settings (see `config.example.py`):

| Setting | Meaning |
|---|---|
| `LLM_BACKEND` | `claude`, `ollama`, `gemini`, or `auto` (Claude if a key is set, else Ollama if reachable, else Gemini) |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL_NAME` | Claude |
| `LOCAL_LLM_URL`, `LOCAL_LLM_MODEL_NAME` | Ollama, e.g. `http://localhost:11434/v1` and a model from `ollama list` |
| `GOOGLE_API_KEY`, `GOOGLE_MODEL_NAME` | Gemini via the `google-genai` SDK |

## Usage

```bash
python main.py                          # classify data/test.csv with the configured backend
python main.py --limit 3                # quick smoke test
LLM_BACKEND=ollama python main.py       # PowerShell: $env:LLM_BACKEND="ollama"; python main.py
python evaluate.py results/*.csv        # accuracy report -> reports/accuracy.md
```

Each run writes `results/<backend>__<model>.csv` (one row per sentence, with predicted and expected labels). `evaluate.py` turns one or more of those into `reports/accuracy.md`: category, role and tone accuracy, Unknown and error counts, a per-role table, a role confusion matrix, and a side-by-side table across runs. Commit the report when you change a prompt or model so the effect is visible.

## Data

`sentences.csv` is the labelled dataset, with header `sentence,category,role,tone`. After editing it, run:

```bash
python prepare_data.py
```

This validates labels (role must match category, tone must be positive/neutral/negative), drops duplicates, rewrites `sentences.csv` clean, and writes a fixed 80/20 split stratified by role to `data/train.csv` and `data/test.csv` (seed 42). Evaluate on `data/test.csv` only, and don't tune prompts on its sentences, so the numbers stay honest.

`create_csv.py` writes its hard-coded sentence list to `sentences_generated.csv` in the same schema; append rows from it to `sentences.csv` if you want them in the dataset.

## Files

| File | Purpose |
|---|---|
| `main.py` | Runs the classifier over a labelled file and saves results |
| `evaluate.py` | Accuracy report from result CSVs |
| `utils.py` | LLM backends, retries, JSON parsing, the classification steps |
| `prompts.py` | Category, role, synonym-fallback and tone prompts |
| `prepare_data.py` | Cleans `sentences.csv` and writes the fixed split |
| `classify_chats.py`, `chat_to_sentences.py` | Classify your own chat history (below) |
| `train.py` | Parked DistilBERT fine-tune (below) |
| `tests/` | `python -m unittest discover -s tests` (no network needed) |

## Fine-tuning (parked)

`train.py` fine-tunes DistilBERT on role+tone labels. With a few hundred sentences over 27 classes it can't learn much, so it is parked; tone comes from the LLM instead. To try it anyway: `pip install -r requirements-finetune.txt` and `python train.py`. Worth revisiting once there are a few thousand labelled sentences.

## Classifying your own chat history

`classify_chats.py` labels each conversation in a chat export with a Belbin role and writes a summary. It runs offline by default (keyword scoring based on the role keywords in `prompts.py`, no API key or extra packages needed); add `--llm` to use the LLM pipeline in `utils.py` instead.

```bash
# 1. Export your data from claude.ai (Settings > Privacy > Export data) or ChatGPT and unzip it.
# 2. Run the classifier on conversations.json:
python classify_chats.py path/to/conversations.json            # writes output/chat_roles.csv and output/summary.md
python classify_chats.py samples/sample_conversations.json --out-dir /tmp/demo   # try it on the sample
python -m unittest tests/test_classify_chats.py
```

Only your own messages are read. The export and `output/` are git-ignored because they contain private conversations; keep them out of version control.
