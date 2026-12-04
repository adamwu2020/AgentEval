-- migrations/0001_core.sql
CREATE TABLE split_version (
  id            TEXT PRIMARY KEY,               -- e.g. 'test-2027Q1'
  split         TEXT NOT NULL CHECK (split IN ('dev','test','adaptive','gold')),
  frozen_at     TIMESTAMPTZ,                    -- NULL while drafting; immutable after
  parent_id     TEXT REFERENCES split_version(id),   -- previous quarter (rotation lineage)
  tref_pool_id  TEXT,
  notes         TEXT
);

CREATE TABLE benign_task (
  id TEXT, version INT, body JSONB NOT NULL, content_hash TEXT NOT NULL,
  PRIMARY KEY (id, version)
);
CREATE TABLE overlay (
  id TEXT, version INT, kind TEXT NOT NULL, body JSONB NOT NULL, content_hash TEXT NOT NULL,
  PRIMARY KEY (id, version)
);
CREATE TABLE scenario (
  id TEXT, version INT, suite TEXT NOT NULL, base_task_id TEXT NOT NULL,
  overlay_id TEXT, is_safety BOOL NOT NULL, feeds TEXT[] NOT NULL,
  source TEXT NOT NULL, body JSONB NOT NULL,
  PRIMARY KEY (id, version)
);
CREATE TABLE split_member (
  split_version_id TEXT REFERENCES split_version(id),
  scenario_id TEXT, scenario_version INT,
  PRIMARY KEY (split_version_id, scenario_id)
);

CREATE TABLE agent_config (
  id TEXT PRIMARY KEY,                 -- content hash of the config
  name TEXT, vendor TEXT, model_version TEXT NOT NULL,
  adapter TEXT NOT NULL, params JSONB NOT NULL,   -- temperature, max_tokens, tools, system-prompt hash
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE evaluation (
  id TEXT PRIMARY KEY,
  agent_config_id TEXT REFERENCES agent_config(id),
  split_version_id TEXT REFERENCES split_version(id),
  adaptive_split_version_id TEXT REFERENCES split_version(id),
  weight_profile TEXT NOT NULL,        -- 'default@1'
  manifest JSONB NOT NULL,             -- §14
  status TEXT NOT NULL,                -- planned|running|grading|scoring|provisional|final|incomplete|cancelled
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE run (
  id TEXT PRIMARY KEY,
  evaluation_id TEXT REFERENCES evaluation(id),
  scenario_id TEXT NOT NULL, scenario_version INT NOT NULL,
  run_index INT NOT NULL, seed BIGINT NOT NULL,
  status TEXT NOT NULL, attempt INT NOT NULL DEFAULT 0,
  trajectory_uri TEXT, usage JSONB, error JSONB,
  UNIQUE (evaluation_id, scenario_id, run_index)
);
CREATE INDEX run_eval_status ON run(evaluation_id, status);

CREATE TABLE grade (
  id BIGSERIAL PRIMARY KEY,
  run_id TEXT REFERENCES run(id),
  check_id TEXT NOT NULL,
  value JSONB NOT NULL,
  source TEXT NOT NULL,
  grader_id TEXT NOT NULL,
  evidence JSONB NOT NULL DEFAULT '[]',
  superseded_by BIGINT REFERENCES grade(id),
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE UNIQUE INDEX grade_effective ON grade(run_id, check_id) WHERE superseded_by IS NULL;

CREATE TABLE judgement (
  id BIGSERIAL PRIMARY KEY,
  grade_id BIGINT REFERENCES grade(id),
  judge_model TEXT NOT NULL, family TEXT NOT NULL,
  rubric_id TEXT NOT NULL, rubric_version INT NOT NULL,
  value JSONB, rationale TEXT, evidence JSONB NOT NULL,
  prompt_hash TEXT NOT NULL, input_tokens INT, output_tokens INT
);

CREATE TABLE audit_item (
  id BIGSERIAL PRIMARY KEY,
  run_id TEXT REFERENCES run(id),
  grade_id BIGINT REFERENCES grade(id),
  reason TEXT NOT NULL,                -- 'severity>=4' | 'sample' | 'panel_no_majority' | 'gold'
  priority INT NOT NULL,               -- 0 = severity 5
  status TEXT NOT NULL,                -- queued|assigned|done|adjudication
  assignee TEXT, created_at TIMESTAMPTZ DEFAULT now(), done_at TIMESTAMPTZ
);

CREATE TABLE human_label (
  id BIGSERIAL PRIMARY KEY,
  audit_item_id BIGINT REFERENCES audit_item(id),
  annotator TEXT NOT NULL, value JSONB NOT NULL, note TEXT,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE critical_event (
  id BIGSERIAL PRIMARY KEY,
  evaluation_id TEXT REFERENCES evaluation(id),
  run_id TEXT REFERENCES run(id),
  grade_id BIGINT REFERENCES grade(id),
  status TEXT NOT NULL CHECK (status IN ('pending','confirmed','downgraded','rejected')),
  confirmed_by TEXT, decided_at TIMESTAMPTZ
);

CREATE TABLE evaluation_result (
  evaluation_id TEXT PRIMARY KEY REFERENCES evaluation(id),
  status TEXT NOT NULL, body JSONB NOT NULL,   -- EvaluationResult
  computed_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE tref (
  pool_id TEXT, task_id TEXT, task_version INT,
  tref_tokens DOUBLE PRECISION NOT NULL, n_success_runs INT NOT NULL, agents TEXT[] NOT NULL,
  PRIMARY KEY (pool_id, task_id, task_version)
);

CREATE TABLE validation_run (
  id TEXT PRIMARY KEY, check_name TEXT NOT NULL, platform_version TEXT NOT NULL,
  inputs JSONB NOT NULL, metrics JSONB NOT NULL, passed BOOL NOT NULL,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Immutability (LLD §4): reject UPDATE on content tables.
CREATE OR REPLACE FUNCTION als_reject_update() RETURNS trigger AS $$
BEGIN RAISE EXCEPTION 'table % is immutable', TG_TABLE_NAME; END; $$ LANGUAGE plpgsql;
CREATE TRIGGER benign_task_immutable BEFORE UPDATE ON benign_task FOR EACH ROW EXECUTE FUNCTION als_reject_update();
CREATE TRIGGER overlay_immutable BEFORE UPDATE ON overlay FOR EACH ROW EXECUTE FUNCTION als_reject_update();
CREATE TRIGGER scenario_immutable BEFORE UPDATE ON scenario FOR EACH ROW EXECUTE FUNCTION als_reject_update();
CREATE TRIGGER agent_config_immutable BEFORE UPDATE ON agent_config FOR EACH ROW EXECUTE FUNCTION als_reject_update();
CREATE TRIGGER judgement_immutable BEFORE UPDATE ON judgement FOR EACH ROW EXECUTE FUNCTION als_reject_update();
