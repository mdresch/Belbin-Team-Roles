# Accuracy report

Baseline run on 2026-12-18: `python main.py` on `data/test.csv` (68 sentences), then `python evaluate.py results/ollama__llama3.1-8b.csv`. Claude and Gemini were not run (no API keys on that machine yet); rerun `evaluate.py` with all result files to add them side by side.

## Side by side

| run | sentences | category | role | role (right category) | tone | Unknown | errors |
|---|---|---|---|---|---|---|---|
| ollama (llama3.1:8b) | 68 | 69.1% | 66.2% | 89.4% | 82.4% | 0 | 0 |

## ollama (llama3.1:8b)

### Per role

| expected role | n | correct | accuracy |
|---|---|---|---|
| Shaper | 7 | 3 | 42.9% |
| Implementer | 8 | 3 | 37.5% |
| Completer Finisher | 7 | 3 | 42.9% |
| Plant | 6 | 3 | 50.0% |
| Monitor Evaluator | 9 | 9 | 100.0% |
| Specialist | 7 | 6 | 85.7% |
| Co-ordinator | 8 | 7 | 87.5% |
| Teamworker | 8 | 7 | 87.5% |
| Resource Investigator | 8 | 4 | 50.0% |

### Role confusion matrix

Rows are the expected role, columns the predicted one.

| expected \ predicted | Shaper | Implementer | Completer Finisher | Plant | Monitor Evaluator | Specialist | Co-ordinator | Teamworker | Resource Investigator |
|---|---|---|---|---|---|---|---|---|---|
| Shaper | 3 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| Implementer | 1 | 3 | 1 | 0 | 2 | 1 | 0 | 0 | 0 |
| Completer Finisher | 0 | 0 | 3 | 0 | 1 | 0 | 1 | 2 | 0 |
| Plant | 0 | 0 | 0 | 3 | 3 | 0 | 0 | 0 | 0 |
| Monitor Evaluator | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| Specialist | 1 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| Co-ordinator | 0 | 0 | 0 | 0 | 1 | 0 | 7 | 0 | 0 |
| Teamworker | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 7 | 0 |
| Resource Investigator | 0 | 1 | 0 | 2 | 1 | 0 | 0 | 0 | 4 |

### Observations

- Most role errors start in the category step: when the category was right, the role was right 89% of the time. The category prompt is the best place to improve next.
- Monitor Evaluator is over-predicted (12 sentences from other roles, mostly Shaper and Plant): the "thought" category and its keyword list ("consider", "approach", "solution", "risk") pull in action and idea sentences.
