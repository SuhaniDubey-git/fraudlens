# Decisions and trade-offs

## Why PR-AUC and recall at fixed precision
Fraud is 3.5% of transactions here. Accuracy would reward predicting "legit" (96.5%). ROC-AUC is reported as a secondary metric only.

## Why a time-based split
Fraud patterns change over time and card histories grow. A random split lets the model learn from the future. Features such as card_cnt_1h only use earlier rows, and a unit test checks this.

## Why XGBoost
Tabular data with many missing values and non-linear interactions. XGBoost handles NaN natively. Logistic regression reached 0.175 test PR-AUC against 0.517 to 0.531 for XGBoost. No neural network was tried.

## Why no class reweighting in the final model
Compared on validation and test: no weighting scored highest on PR-AUC. Reweighting distorts probabilities, so the threshold is chosen separately on validation using a cost model.

## Why the threshold is 0.025
Cost model: missed fraud costs the transaction amount, each alert costs an assumed 5 dollars. The review cost is an assumption. At 1 and 20 dollars the best threshold and the alert volume change a lot, so the business would need to supply the real figure.

## Why structure-aware chunks, hybrid retrieval and a reranker
Measured in the retrieval ablation. Structure-aware chunking beat fixed windows. Hybrid (dense + BM25 with reciprocal rank fusion) improved MRR over either alone. The reranker improved MRR but costs about 230 ms, so it belongs in the copilot path only, never the scoring path.

## Why a template instead of an LLM (for now)
No API key was available. The pipeline is built so an LLM can be plugged in: the prompt wraps sanitised passages, the output is validated, and any invalid output falls back to the template.

## Why graph features were kept but not used
They gave no measurable gain (low identity coverage, masked columns). The code and its causal test stay in the repo. The production model uses velocity features.

## Why Redpanda, Redis and Postgres with pgvector (planned)
Redpanda is a lighter Kafka-compatible broker for local development. Redis holds rolling per-card state. Postgres with pgvector keeps relational data and vectors in one database. The primary key on transaction_id gives idempotent writes. This stack is written in docker-compose.yml but has not been run yet, because of a disk-space problem on the development machine.

## What would change at 100x scale
Partition the topic by card key, move features to a feature store, replace the in-process vector search with a managed vector index, batch scoring with a model server, and monitor drift continuously.