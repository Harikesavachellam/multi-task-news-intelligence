-- Inference logging schema for AWS RDS (spec section 7.1).
--
-- PostgreSQL dialect. The application creates these objects itself through
-- SQLAlchemy (see news-intelligence-app/src/db.py), so this file is the
-- documented reference the specification asks for ("If using databases,
-- document schema and usage") and the way to provision the table by hand
-- when the app runs with a read-only database user.
--
-- Apply it with:
--   psql "postgresql://USER@HOST:5432/newsintel" -f deployment/rds/schema.sql

CREATE TABLE IF NOT EXISTS inference_log (
    id              BIGSERIAL PRIMARY KEY,

    -- Who and when. username is free text from the sidebar, not an
    -- authenticated identity -- the app has no login, and the column is
    -- named to avoid implying otherwise.
    username        VARCHAR(64),
    ts              TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- What ran. These three columns are the spec's task_type / model_family
    -- / model_name and are what every comparison query groups by.
    task_type       VARCHAR(32)   NOT NULL,
    model_family    VARCHAR(32),
    model_name      VARCHAR(128),

    -- Input size, kept in both units. Characters are exact; tokens are what
    -- actually drives transformer latency and truncation.
    input_chars     INTEGER,
    input_tokens    INTEGER,

    -- Outputs. Exactly one of these is meaningful per row, depending on
    -- task_type. Three nullable columns beat three tables here: the volume
    -- is low and every analytical query wants them side by side.
    predicted_label VARCHAR(64),
    confidence      DOUBLE PRECISION,
    entity_count    INTEGER,
    summary_length  INTEGER,

    -- Operational fields. latency_ms is the end-to-end time the user waited,
    -- which is the number the spec's "Performance" criterion is judged on.
    latency_ms      INTEGER,
    error_flag      BOOLEAN       NOT NULL DEFAULT FALSE,
    error_message   TEXT,

    -- Business context. Not required by the spec; added so the table is an
    -- alert history a business user can read, not only a technical log.
    business_use_case VARCHAR(64),
    business_label    VARCHAR(64),
    business_severity VARCHAR(16)
);

-- Dashboards filter by time first, then by task. A single composite index
-- on (ts DESC, task_type) serves both the "last 100 calls" query and the
-- per-task breakdown without a second index to maintain on write.
CREATE INDEX IF NOT EXISTS idx_inference_log_ts_task
    ON inference_log (ts DESC, task_type);

-- Errors are rare, so a partial index stays small while making the
-- "show me what failed" query immediate.
CREATE INDEX IF NOT EXISTS idx_inference_log_errors
    ON inference_log (ts DESC)
    WHERE error_flag = TRUE;

CREATE INDEX IF NOT EXISTS idx_inference_log_severity
    ON inference_log (business_severity, ts DESC)
    WHERE business_severity IS NOT NULL;


-- -------------------------------------------------------------------------
-- Queries the dashboard and the viva demo use
-- -------------------------------------------------------------------------

-- Traffic and latency per model, which is the operational version of the
-- comparison table: how each model behaves under real use rather than on
-- the test set.
--   SELECT model_family, model_name,
--          COUNT(*)                        AS calls,
--          ROUND(AVG(latency_ms))          AS avg_ms,
--          MAX(latency_ms)                 AS worst_ms,
--          SUM(CASE WHEN error_flag THEN 1 ELSE 0 END) AS errors
--   FROM inference_log
--   WHERE ts > NOW() - INTERVAL '7 days'
--   GROUP BY model_family, model_name
--   ORDER BY calls DESC;

-- Predicted category mix, to spot drift between what the model was trained
-- on and what users actually paste in.
--   SELECT predicted_label, COUNT(*) AS n, ROUND(AVG(confidence), 3) AS conf
--   FROM inference_log
--   WHERE task_type = 'Classification' AND NOT error_flag
--   GROUP BY predicted_label
--   ORDER BY n DESC;

-- Critical business alerts in the last day.
--   SELECT ts, business_use_case, business_label, predicted_label
--   FROM inference_log
--   WHERE business_severity = 'critical' AND ts > NOW() - INTERVAL '1 day'
--   ORDER BY ts DESC;
