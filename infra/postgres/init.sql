CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS scored_transactions (
    transaction_id BIGINT PRIMARY KEY,
    event_time     BIGINT,
    amount         DOUBLE PRECISION,
    score          DOUBLE PRECISION,
    is_alert       BOOLEAN,
    reasons        JSONB,
    model_version  TEXT,
    true_label     SMALLINT,
    scored_at      TIMESTAMPTZ DEFAULT now()
);
