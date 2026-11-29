![CI](https://github.com/SuhaniDubey-git/fraudlens/actions/workflows/ci.yml/badge.svg)

# FraudLens

Fraud detection on the real IEEE-CIS dataset (590,540 transactions): an explainable XGBoost model with a cost-based alert threshold, drift monitoring, a scoring service with a live dashboard, and a retrieval-based analyst copilot with citations and guardrails. Every number below comes from a run in this repo. Details are in docs/evaluation.md and docs/decisions.md.

## Demo

![Dashboard](docs/images/dashboard_overview.png)
![Copilot](docs/images/copilot_answer.png)

## Status

| Part | State |
| --- | --- |
| Time-split model, SHAP reasons, cost-based threshold | Done |
| Drift monitoring (PSI, KS) with tests | Done |
| RAG retrieval, 9-config ablation | Done |
| Copilot with guardrails (template generator, no LLM) | Done |
| Scoring service (FastAPI, SQLite, in-memory state) | Done |
| Dashboard (feed, alerts, SHAP bars, copilot, analyst actions) | Done, plain HTML |
| Graph (ring) features | Built, no measurable gain |
| Redpanda, Redis, Postgres stack | Written in docker-compose.yml, never run |
| Auth, feedback loop, model registry, Grafana, cloud deploy | Not built |

## Headline results

| Metric | Value |
| --- | --- |
| Test PR-AUC (time-based split) | 0.531 (logistic regression 0.175, random 0.035) |
| Alert threshold 0.025 (validation-tuned, assumed $5 review cost) | recall 0.803, precision 0.155, 180 alerts per 1,000 |
| Test cost vs flagging nothing | $169,787 vs $469,609 |
| Scoring service latency (3,000 events, one client, laptop) | p50 37 ms, p95 75 ms, p99 101 ms, 0 failures |
| Online vs offline score parity | max difference 0.00 over 300 rows |
| Idempotency | 50 replayed events created no new rows |
| Best retrieval pipeline | doc hit@5 1.000, MRR 0.931 on 36 author-written questions, 251 ms p95 |
| Score drift over 5 later windows | PSI at most 0.007 |

## Run it

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python ml/src/prepare_data.py
python -m ml.src.finalize_model
python -m ml.src.export_cat_maps
python -m rag.make_cases
python -m pytest tests -q
uvicorn services.scoring_service.app:app --port 8000
python -m services.scoring_service.loadtest --n 600
```

Then open http://127.0.0.1:8000. The IEEE-CIS data must be downloaded from Kaggle into data/ first (not committed).

## What is real and what is synthetic

- Transactions are real (IEEE-CIS). The "stream" is the held-out test period replayed over HTTP.
- Case notes (rag/data/cases.jsonl) are synthetic, generated from real fraud rows by templates.
- Typology, glossary and playbook documents were written for this project. They are not official guidance.
- The retrieval gold set was written by the project author. 14 questions were rewritten to avoid the documents' wording.
- The analyst buttons store actions in SQLite. They do not retrain anything.

## Limitations

- Velocity and graph features gave no measurable gain over the dataset's own engineered features.
- The card identity is a proxy (card1, card2, card3, card5, addr1) and can mix cardholders.
- Many features are masked (V, C, D, M columns), so many SHAP reasons are not human-readable. Categorical features appear as integer codes.
- The $5 review cost is an assumption, and the threshold depends heavily on it. The model is unweighted, so scores sit near the 3.5% base rate.
- All results are single runs. Gaps under about 0.01 PR-AUC are noise.
- Retrieval evaluation is small (36 document and 24 case questions) and partly lexical. The copilot's pattern matching partly mirrors the rules that generated the case notes.
- The copilot uses a template, not an LLM. No faithfulness or hallucination rates are claimed. On live transactions it uses placeholder card facts, so it relies on the question and SHAP signals.
- card_n_prev drifts by construction (it grows over time).
- Latency is single-process, one sequential client. This is not a throughput or Kafka-scale figure. Concurrent load, recovery after failure and the feedback loop were not measured.
- Identity columns are masked, so true device or IP ring detection is not possible here.