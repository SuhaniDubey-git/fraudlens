# Evaluation

All numbers are single runs (one seed, one split). Differences under about 0.01 PR-AUC are treated as noise.

## Data and split

- IEEE-CIS Fraud Detection, train files merged: 590,540 transactions, 3.499% fraud, about 182 days.
- Time-based split by TransactionDT: first 70% train, next 15% validation, last 15% test.
- Thresholds are chosen on validation and reported on test. Test is never used for tuning.

## Detection

| Model | Val PR-AUC | Test PR-AUC | Test recall @ 90% precision |
| --- | --- | --- | --- |
| Logistic regression (class weights, median imputation, did not converge) | 0.401 | 0.175 | 0.000 |
| XGBoost, base columns | 0.557 | 0.517 | 0.254 |

### Feature ablation (XGBoost, scale_pos_weight)

| Feature set | Val PR-AUC | Test PR-AUC | Test recall @ P90 |
| --- | --- | --- | --- |
| base | 0.5454 | 0.5153 | 0.2361 |
| base + velocity | 0.5505 | 0.5141 | 0.2397 |

Result: no measurable gain from velocity features. The dataset already contains count (C) and time-delta (D) features, and the proxy card key is imperfect.

### Imbalance handling (velocity features)

| Strategy | Val PR-AUC | Test PR-AUC | Test recall @ P90 |
| --- | --- | --- | --- |
| no weighting | 0.588 | 0.531 | 0.253 |
| scale_pos_weight | 0.551 | 0.514 | 0.240 |
| undersample 10% | 0.564 | 0.514 | 0.195 |
| undersample 10% + SMOTE | 0.551 | 0.509 | 0.196 |

Result: no weighting was best, by a small margin. SMOTE interpolates categorical codes, which has no meaning.

### Graph features (velocity vs velocity + graph)

| Feature set | Val PR-AUC | Test PR-AUC | Test recall @ P90 |
| --- | --- | --- | --- |
| velocity | 0.588 | 0.531 | 0.253 |
| velocity + graph | 0.581 | 0.534 | 0.232 |

Result: no measurable gain. DeviceInfo is present on about 5% of rows. The identity columns are masked, so true device or IP links are not available.

### Production model

No reweighting, velocity features. Test PR-AUC 0.531, ROC-AUC 0.903.

Cost-based threshold: chosen on validation with an assumed review cost of 5 dollars per alert (an assumption, not an industry figure). Missed fraud costs its transaction amount.

| Threshold | Recall | Precision | Alerts per 1,000 | Test cost | Cost of flagging nothing |
| --- | --- | --- | --- | --- | --- |
| 0.025 | 0.803 | 0.155 | 180 | 169,787 | 469,609 |

The threshold is low because an unweighted model's probabilities sit near the 3.5% base rate and a missed fraud costs far more than a review.

## Drift monitoring

PSI and KS per time window after the training period (5 windows of about 35,400 rows).

- Score PSI was 0.007 or lower in every window (stable).
- The retrain flag never fired. It is untested on real drift, but unit tests show it fires on injected shifts.
- card_n_prev was the only feature with PSI above 0.10 in every window (0.20 to 0.33). It counts earlier transactions, so it grows with time. This is a feature artefact, not fraud drift.

## RAG retrieval

Gold set: 36 document questions and 24 case-lookup questions, written by the project author. 14 document questions were rewritten to avoid the documents' wording, and the originals are kept in rag/eval/gold_original.jsonl. A hit means a top-5 chunk contains the gold phrase (documents) or a matching case (cases).

| Config | Chunking | Embedding | Retrieval | Reranker | Doc hit@5 | Doc MRR | Case hit@5 | Case MRR | p95 latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | fixed 150 words | MiniLM | dense | no | 0.667 | 0.544 | 0.875 | 0.780 | 10 ms |
| B | fixed 60 words | MiniLM | dense | no | 0.833 | 0.664 | 0.875 | 0.780 | 12 ms |
| C | structure | MiniLM | dense | no | 0.917 | 0.759 | 0.875 | 0.801 | 9 ms |
| D | structure | MiniLM | BM25 | no | 0.889 | 0.716 | 1.000 | 0.875 | 3 ms |
| E | structure | MiniLM | hybrid (RRF) | no | 0.917 | 0.842 | 0.958 | 0.964 | 12 ms |
| F | structure | BGE-small | dense | no | 0.889 | 0.835 | 0.875 | 0.823 | 19 ms |
| G | structure | BGE-small | hybrid (RRF) | no | 0.944 | 0.842 | 1.000 | 0.979 | 22 ms |
| H | structure | MiniLM | hybrid (RRF) | cross-encoder | 0.917 | 0.888 | 1.000 | 1.000 | 189 ms |
| I | structure | BGE-small | hybrid (RRF) | cross-encoder | 1.000 | 0.931 | 1.000 | 1.000 | 251 ms |

Caveats:
- 36 document questions means one question is about 0.028. Only large gaps (fixed vs structure-aware chunking) are meaningful.
- Fixed-size chunks can split the gold phrase, which counts as a miss. This inflates the gap against structure-aware chunking.
- Case questions are lenient and the case notes are templated, so case scores are optimistic.
- The reranker raised doc MRR (0.842 to 0.931 for BGE) at about 230 ms extra latency on CPU.
- A "weak evidence" cutoff (rerank score 0) was set from three queries: relevant passages scored above 5, irrelevant ones below -8.

## Copilot

The copilot currently uses a deterministic template, not an LLM. No faithfulness or hallucination numbers exist, and none are claimed. Guardrails (citation check, insufficient-evidence rule, injection sanitising, no automatic actions) are unit tested.

## Not yet measured

Streaming throughput, scoring latency, recovery after killing a service, and the analyst feedback loop. The Docker stack has not run yet.

## Scoring service (single process, no Docker)

FastAPI + in-memory per-card state + SQLite. One sequential client, 3,000 held-out events, laptop CPU.

| Metric | Value |
| --- | --- |
| Failures | 0 of 3,000 |
| Server latency p50 / p95 / p99 | 37.4 / 75.2 / 100.6 ms |
| Alerts (with SHAP) p50 / p95 | 73.1 / 96.5 ms |
| Non-alerts p50 / p95 | 30.8 / 44.6 ms |
| Single-client rate | 24.5 events/s (not a capacity figure) |
| Online vs offline score parity | max diff 0.00 over 300 rows |
| Idempotency | 50 replayed events returned stored results, no new rows |

Not measured: concurrent load, Kafka path, recovery after killing a process.