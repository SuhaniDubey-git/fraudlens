![CI](https://github.com/SuhaniDubey-git/fraudlens/actions/workflows/ci.yml/badge.svg)
# FraudLens

Fraud detection on the IEEE-CIS dataset with explainable scores (SHAP), a cost-based alert threshold, drift monitoring, and a retrieval-based analyst copilot with citations and guardrails. Every claim in this repo has a measured number behind it: see docs/evaluation.md.

## Status

| Part | State |
| --- | --- |
| Time-split detection model, SHAP, cost threshold | Done |
| Drift monitoring (PSI, KS) with tests | Done |
| RAG retrieval with 9-config ablation | Done |
| Copilot with guardrails (template generator, no LLM) | Done |
| Fraud-ring graph features | Done, no measurable gain |
| Streaming stack (Redpanda, Redis, Postgres), scoring service, dashboard | Not built or not run yet |
## Demo

![Dashboard](docs/images/dashboard_overview.png)
![Copilot](docs/images/copilot_answer.png)
## Headline results

- Test PR-AUC 0.531 (random baseline 0.035, logistic regression 0.175), time-based split.
- At a 0.025 threshold chosen on validation with an assumed 5 dollar review cost: recall 0.803, precision 0.155, 180 alerts per 1,000 transactions.
- Best retrieval pipeline (structure-aware chunks, BGE embeddings, hybrid retrieval, cross-encoder reranker): doc hit@5 1.000 and MRR 0.931 on 36 author-written questions, with 251 ms p95 latency.

## Quick start (model and RAG parts)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python ml/src/prepare_data.py
python -m ml.src.finalize_model
python -m rag.make_cases
python -m rag.eval.run_ablation
python -m pytest tests -q
```

The IEEE-CIS data must be downloaded from Kaggle into data/ first (not committed).

## What is real and what is synthetic

- Transactions are real (IEEE-CIS). The live stream is a planned replay of the held-out test period.
- Case notes in rag/data/cases.jsonl are synthetic, generated from real confirmed-fraud rows with templates. Their wording is templated by construction.
- Typology, glossary and playbook documents are written for this project. They are not official card-network or regulator guidance.
- The retrieval gold set was written by the project author. 14 questions were rewritten to avoid the documents' wording.

## Limitations

- Velocity and graph features gave no measurable gain over the dataset's own engineered features.
- The card identity is a proxy built from card1, card2, card3, card5 and addr1 and can mix different cardholders.
- Most feature names are masked (V, C, D, M columns), so many SHAP reasons are not human-readable.
- The review cost (5 dollars) is an assumption. The threshold depends heavily on it.
- All results are single runs. Gaps under about 0.01 PR-AUC are noise.
- The retrieval evaluation is small (36 document and 24 case questions) and partly lexical.
- The copilot uses a template, not an LLM. No faithfulness or hallucination rates are claimed.
- The copilot's pattern retrieval partly mirrors the rules used to generate the case notes, so its pattern matching is circular.
- card_n_prev drifts by construction (it grows over time). A production version should count a fixed recent window.
- Identity columns are masked, so true device or IP ring detection is not possible here.
- Streaming throughput, recovery and the feedback loop are not measured.