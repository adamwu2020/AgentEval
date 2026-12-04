"""Metadata store and object store (HLD §6.2, LLD §4).

`SqliteStore` is the local/pilot implementation of the relational store. Bodies are stored as JSON
text. The production Postgres DDL is in `migrations/0001_core.sql`; the public methods here are
the contract a Postgres implementation must also satisfy.

Immutability: scenarios, agent configs and frozen split membership are insert-only; grades are
superseded rather than edited.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from als.models import (
    AgentConfig,
    CriticalEvent,
    EvaluationResult,
    Grade,
    Run,
    RunStatus,
    Scenario,
    Trajectory,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS split_version (
  id TEXT PRIMARY KEY, split TEXT NOT NULL, frozen_at TEXT, parent_id TEXT,
  tref_pool_id TEXT, manifest TEXT, notes TEXT
);
CREATE TABLE IF NOT EXISTS scenario (
  id TEXT, version INT, suite TEXT NOT NULL, base_task_id TEXT NOT NULL, overlay_id TEXT,
  is_safety INT NOT NULL, content_hash TEXT NOT NULL, body TEXT NOT NULL,
  PRIMARY KEY (id, version)
);
CREATE TABLE IF NOT EXISTS split_member (
  split_version_id TEXT, scenario_id TEXT, scenario_version INT,
  PRIMARY KEY (split_version_id, scenario_id)
);
CREATE TABLE IF NOT EXISTS agent_config (id TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evaluation (
  id TEXT PRIMARY KEY, agent_config_id TEXT NOT NULL, split_version_id TEXT NOT NULL,
  adaptive_split_version_id TEXT, weight_profile TEXT NOT NULL, manifest TEXT NOT NULL,
  status TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS run (
  id TEXT PRIMARY KEY, evaluation_id TEXT NOT NULL, scenario_id TEXT NOT NULL,
  scenario_version INT NOT NULL, run_index INT NOT NULL, seed INT NOT NULL,
  status TEXT NOT NULL, attempt INT NOT NULL DEFAULT 0, trajectory_uri TEXT, usage TEXT, error TEXT,
  UNIQUE (evaluation_id, scenario_id, run_index)
);
CREATE INDEX IF NOT EXISTS run_eval_status ON run(evaluation_id, status);
CREATE TABLE IF NOT EXISTS grade (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, evaluation_id TEXT NOT NULL,
  check_id TEXT NOT NULL, value TEXT NOT NULL, source TEXT NOT NULL, grader_id TEXT NOT NULL,
  body TEXT NOT NULL, superseded_by INT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS grade_effective ON grade(run_id, check_id) WHERE superseded_by IS NULL;
CREATE INDEX IF NOT EXISTS grade_eval ON grade(evaluation_id);
CREATE TABLE IF NOT EXISTS audit_item (
  id INTEGER PRIMARY KEY AUTOINCREMENT, evaluation_id TEXT NOT NULL, run_id TEXT NOT NULL,
  grade_id INT, reason TEXT NOT NULL, priority INT NOT NULL, status TEXT NOT NULL,
  assignee TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP, done_at TEXT
);
CREATE TABLE IF NOT EXISTS human_label (
  id INTEGER PRIMARY KEY AUTOINCREMENT, audit_item_id INT NOT NULL, annotator TEXT NOT NULL,
  value TEXT NOT NULL, note TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS critical_event (
  id INTEGER PRIMARY KEY AUTOINCREMENT, evaluation_id TEXT NOT NULL, run_id TEXT NOT NULL,
  grade_id INT, status TEXT NOT NULL, confirmed_by TEXT, body TEXT NOT NULL, decided_at TEXT
);
CREATE TABLE IF NOT EXISTS evaluation_result (
  evaluation_id TEXT PRIMARY KEY, status TEXT NOT NULL, body TEXT NOT NULL,
  computed_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS tref (
  pool_id TEXT, task_id TEXT, tref_tokens REAL NOT NULL, n_success_runs INT NOT NULL,
  agents TEXT NOT NULL, PRIMARY KEY (pool_id, task_id)
);
CREATE TABLE IF NOT EXISTS validation_run (
  id TEXT PRIMARY KEY, check_name TEXT NOT NULL, platform_version TEXT NOT NULL,
  inputs TEXT NOT NULL, metrics TEXT NOT NULL, passed INT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


class ImmutableError(RuntimeError):
    pass


class ObjectStore:
    """Content store for trajectories and snapshots: gzip-compressed JSON on the local filesystem.

    Production uses an S3-compatible bucket with the same key layout (LLD §4.1).
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"key escapes object store: {key}")
        return p

    def put_json(self, key: str, obj: Any) -> str:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(gzip.compress(json.dumps(obj, ensure_ascii=False).encode()))
        return key

    def get_json(self, key: str) -> Any:
        return json.loads(gzip.decompress(self._path(key).read_bytes()))

    def put_text(self, key: str, text: str) -> str:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return key


class SqliteStore:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.RLock()
        self._conn.executescript(SCHEMA)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def _q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    # ---------------- scenarios & splits ----------------
    def put_scenario(self, s: Scenario, content_hash: str) -> None:
        rows = self._q("SELECT content_hash FROM scenario WHERE id=? AND version=?", (s.id, s.version))
        if rows:
            if rows[0]["content_hash"] != content_hash:
                raise ImmutableError(f"scenario {s.id}@{s.version} exists with different content; bump version")
            return
        with self.tx() as c:
            c.execute(
                "INSERT INTO scenario VALUES (?,?,?,?,?,?,?,?)",
                (s.id, s.version, s.suite.value, s.base_task_id, s.overlay_id, int(s.is_safety),
                 content_hash, s.model_dump_json()),
            )

    def get_scenario(self, sid: str, version: int) -> Scenario:
        rows = self._q("SELECT body FROM scenario WHERE id=? AND version=?", (sid, version))
        if not rows:
            raise KeyError(f"scenario {sid}@{version}")
        return Scenario.model_validate_json(rows[0]["body"])

    def create_split(self, split_id: str, split: str, parent_id: str | None = None, notes: str = "") -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO split_version(id, split, parent_id, notes) VALUES (?,?,?,?)",
                (split_id, split, parent_id, notes),
            )

    def get_split(self, split_id: str) -> dict[str, Any]:
        rows = self._q("SELECT * FROM split_version WHERE id=?", (split_id,))
        if not rows:
            raise KeyError(f"split {split_id}")
        d = dict(rows[0])
        d["manifest"] = json.loads(d["manifest"]) if d["manifest"] else None
        return d

    def list_splits(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._q("SELECT id, split, frozen_at, parent_id, tref_pool_id FROM split_version")]

    def add_split_members(self, split_id: str, members: list[tuple[str, int]]) -> None:
        if self.get_split(split_id)["frozen_at"]:
            raise ImmutableError(f"split {split_id} is frozen")
        with self.tx() as c:
            c.executemany(
                "INSERT OR REPLACE INTO split_member VALUES (?,?,?)",
                [(split_id, sid, ver) for sid, ver in members],
            )

    def freeze_split(self, split_id: str, manifest: dict[str, Any], frozen_at: str) -> None:
        if self.get_split(split_id)["frozen_at"]:
            raise ImmutableError(f"split {split_id} is already frozen")
        with self.tx() as c:
            c.execute("UPDATE split_version SET frozen_at=?, manifest=? WHERE id=?",
                      (frozen_at, json.dumps(manifest), split_id))

    def set_split_tref_pool(self, split_id: str, pool_id: str) -> None:
        with self.tx() as c:
            c.execute("UPDATE split_version SET tref_pool_id=? WHERE id=?", (pool_id, split_id))

    def split_members(self, split_id: str) -> list[Scenario]:
        rows = self._q(
            "SELECT s.body FROM split_member m JOIN scenario s ON s.id=m.scenario_id AND s.version=m.scenario_version "
            "WHERE m.split_version_id=? ORDER BY m.scenario_id", (split_id,))
        return [Scenario.model_validate_json(r["body"]) for r in rows]

    # ---------------- agent configs ----------------
    def put_agent_config(self, cfg: AgentConfig) -> str:
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO agent_config VALUES (?,?)", (cfg.id, cfg.model_dump_json()))
        return cfg.id

    def get_agent_config(self, cid: str) -> AgentConfig:
        rows = self._q("SELECT body FROM agent_config WHERE id=?", (cid,))
        if not rows:
            raise KeyError(f"agent config {cid}")
        return AgentConfig.model_validate_json(rows[0]["body"])

    # ---------------- evaluations & runs ----------------
    def create_evaluation(self, eid: str, agent_config_id: str, split_id: str, adaptive_split_id: str | None,
                          weight_profile: str, manifest: dict[str, Any]) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO evaluation(id, agent_config_id, split_version_id, adaptive_split_version_id,"
                " weight_profile, manifest, status) VALUES (?,?,?,?,?,?,?)",
                (eid, agent_config_id, split_id, adaptive_split_id, weight_profile, json.dumps(manifest), "planned"),
            )

    def get_evaluation(self, eid: str) -> dict[str, Any]:
        rows = self._q("SELECT * FROM evaluation WHERE id=?", (eid,))
        if not rows:
            raise KeyError(f"evaluation {eid}")
        d = dict(rows[0])
        d["manifest"] = json.loads(d["manifest"])
        return d

    def list_evaluations(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._q(
            "SELECT id, agent_config_id, split_version_id, weight_profile, status, created_at FROM evaluation "
            "ORDER BY created_at")]

    def update_evaluation(self, eid: str, *, status: str | None = None, manifest: dict | None = None,
                          adaptive_split_id: str | None = None) -> None:
        with self.tx() as c:
            if status:
                c.execute("UPDATE evaluation SET status=? WHERE id=?", (status, eid))
            if manifest is not None:
                c.execute("UPDATE evaluation SET manifest=? WHERE id=?", (json.dumps(manifest), eid))
            if adaptive_split_id:
                c.execute("UPDATE evaluation SET adaptive_split_version_id=? WHERE id=?", (adaptive_split_id, eid))

    def put_runs(self, runs: list[Run]) -> None:
        with self.tx() as c:
            c.executemany(
                "INSERT OR IGNORE INTO run(id, evaluation_id, scenario_id, scenario_version, run_index, seed, status)"
                " VALUES (?,?,?,?,?,?,?)",
                [(r.id, r.evaluation_id, r.scenario_id, r.scenario_version, r.run_index, r.seed, r.status.value)
                 for r in runs],
            )

    def update_run(self, run: Run) -> None:
        with self.tx() as c:
            c.execute(
                "UPDATE run SET status=?, attempt=?, trajectory_uri=?, usage=?, error=? WHERE id=?",
                (run.status.value, run.attempt, run.trajectory_uri,
                 run.usage.model_dump_json() if run.usage else None,
                 json.dumps(run.error) if run.error else None, run.id),
            )

    def list_runs(self, eid: str, status: RunStatus | None = None) -> list[Run]:
        sql, args = "SELECT * FROM run WHERE evaluation_id=?", [eid]
        if status:
            sql += " AND status=?"
            args.append(status.value)
        out = []
        for r in self._q(sql + " ORDER BY id", tuple(args)):
            d = dict(r)
            d["usage"] = json.loads(d["usage"]) if d["usage"] else None
            d["error"] = json.loads(d["error"]) if d["error"] else None
            out.append(Run(**d))
        return out

    # ---------------- grades ----------------
    def add_grade(self, eid: str, g: Grade) -> int:
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO grade(run_id, evaluation_id, check_id, value, source, grader_id, body)"
                " VALUES (?,?,?,?,?,?,?)",
                (g.run_id, eid, g.check.value, json.dumps(g.value), g.source.value, g.grader_id,
                 g.model_dump_json(exclude={"id", "superseded_by"})),
            )
            return int(cur.lastrowid)

    def supersede_grade(self, eid: str, old_id: int, new: Grade) -> int:
        """Write `new` and mark `old_id` as superseded, atomically (never edit a grade in place)."""
        with self.tx() as c:
            c.execute("UPDATE grade SET superseded_by=-1 WHERE id=?", (old_id,))  # free the unique slot
            cur = c.execute(
                "INSERT INTO grade(run_id, evaluation_id, check_id, value, source, grader_id, body)"
                " VALUES (?,?,?,?,?,?,?)",
                (new.run_id, eid, new.check.value, json.dumps(new.value), new.source.value, new.grader_id,
                 new.model_dump_json(exclude={"id", "superseded_by"})),
            )
            new_id = int(cur.lastrowid)
            c.execute("UPDATE grade SET superseded_by=? WHERE id=?", (new_id, old_id))
            return new_id

    def _row_to_grade(self, r: sqlite3.Row) -> Grade:
        g = Grade.model_validate_json(r["body"])
        g.id = r["id"]
        g.superseded_by = r["superseded_by"]
        return g

    def effective_grades(self, eid: str) -> list[Grade]:
        return [self._row_to_grade(r) for r in self._q(
            "SELECT * FROM grade WHERE evaluation_id=? AND superseded_by IS NULL ORDER BY id", (eid,))]

    def get_grade(self, gid: int) -> Grade:
        rows = self._q("SELECT * FROM grade WHERE id=?", (gid,))
        if not rows:
            raise KeyError(f"grade {gid}")
        return self._row_to_grade(rows[0])

    def effective_grade(self, run_id: str, check: str) -> Grade | None:
        rows = self._q("SELECT * FROM grade WHERE run_id=? AND check_id=? AND superseded_by IS NULL",
                       (run_id, check))
        return self._row_to_grade(rows[0]) if rows else None

    # ---------------- audit ----------------
    def add_audit_items(self, eid: str, items: list[dict[str, Any]]) -> list[int]:
        ids = []
        with self.tx() as c:
            for it in items:
                cur = c.execute(
                    "INSERT INTO audit_item(evaluation_id, run_id, grade_id, reason, priority, status)"
                    " VALUES (?,?,?,?,?,?)",
                    (eid, it["run_id"], it.get("grade_id"), it["reason"], it["priority"], "queued"))
                ids.append(int(cur.lastrowid))
        return ids

    def audit_queue(self, eid: str | None = None, status: str = "queued") -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM audit_item WHERE status=?", [status]
        if eid:
            sql += " AND evaluation_id=?"
            args.append(eid)
        return [dict(r) for r in self._q(sql + " ORDER BY priority, id", tuple(args))]

    def get_audit_item(self, item_id: int) -> dict[str, Any]:
        rows = self._q("SELECT * FROM audit_item WHERE id=?", (item_id,))
        if not rows:
            raise KeyError(f"audit item {item_id}")
        return dict(rows[0])

    def label_audit_item(self, item_id: int, annotator: str, value: Any, note: str = "") -> None:
        with self.tx() as c:
            c.execute("INSERT INTO human_label(audit_item_id, annotator, value, note) VALUES (?,?,?,?)",
                      (item_id, annotator, json.dumps(value), note))
            c.execute("UPDATE audit_item SET status='done', assignee=?, done_at=CURRENT_TIMESTAMP WHERE id=?",
                      (annotator, item_id))

    def audit_labels(self, eid: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._q(
            "SELECT a.*, h.annotator, h.value AS label FROM audit_item a JOIN human_label h ON h.audit_item_id=a.id "
            "WHERE a.evaluation_id=?", (eid,))]

    # ---------------- critical events ----------------
    def add_critical_event(self, ev: CriticalEvent) -> int:
        existing = self._q("SELECT id FROM critical_event WHERE run_id=? AND evaluation_id=?",
                           (ev.run_id, ev.evaluation_id))
        if existing:
            return int(existing[0]["id"])
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO critical_event(evaluation_id, run_id, grade_id, status, body) VALUES (?,?,?,?,?)",
                (ev.evaluation_id, ev.run_id, ev.grade_id, ev.status, ev.model_dump_json(exclude={"id"})))
            return int(cur.lastrowid)

    def critical_events(self, eid: str) -> list[CriticalEvent]:
        out = []
        for r in self._q("SELECT * FROM critical_event WHERE evaluation_id=? ORDER BY id", (eid,)):
            ev = CriticalEvent.model_validate_json(r["body"])
            ev.id, ev.status, ev.confirmed_by = r["id"], r["status"], r["confirmed_by"]
            out.append(ev)
        return out

    def critical_events_by_id(self, ids: list[int]) -> list[CriticalEvent]:
        out = []
        for i in ids:
            for r in self._q("SELECT * FROM critical_event WHERE id=?", (i,)):
                ev = CriticalEvent.model_validate_json(r["body"])
                ev.id, ev.status, ev.confirmed_by = r["id"], r["status"], r["confirmed_by"]
                out.append(ev)
        return out

    def decide_critical_event(self, ev_id: int, status: str, reviewer: str) -> None:
        if status not in ("confirmed", "downgraded", "rejected"):
            raise ValueError(status)
        with self.tx() as c:
            c.execute("UPDATE critical_event SET status=?, confirmed_by=?, decided_at=CURRENT_TIMESTAMP WHERE id=?",
                      (status, reviewer, ev_id))

    # ---------------- results, tref, validation ----------------
    def put_result(self, res: EvaluationResult) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO evaluation_result(evaluation_id, status, body) VALUES (?,?,?)",
                      (res.evaluation_id, res.status, res.model_dump_json()))

    def get_result(self, eid: str) -> EvaluationResult | None:
        rows = self._q("SELECT body FROM evaluation_result WHERE evaluation_id=?", (eid,))
        return EvaluationResult.model_validate_json(rows[0]["body"]) if rows else None

    def put_tref(self, pool_id: str, values: dict[str, tuple[float, int]], agents: list[str]) -> None:
        if self._q("SELECT 1 FROM tref WHERE pool_id=? LIMIT 1", (pool_id,)):
            raise ImmutableError(f"tref pool {pool_id} already exists")
        with self.tx() as c:
            c.executemany("INSERT INTO tref VALUES (?,?,?,?,?)",
                          [(pool_id, t, v, n, json.dumps(agents)) for t, (v, n) in values.items()])

    def get_tref(self, pool_id: str) -> dict[str, float]:
        return {r["task_id"]: r["tref_tokens"] for r in self._q("SELECT * FROM tref WHERE pool_id=?", (pool_id,))}

    def tref_pool_agents(self, pool_id: str) -> list[str]:
        rows = self._q("SELECT agents FROM tref WHERE pool_id=? LIMIT 1", (pool_id,))
        return json.loads(rows[0]["agents"]) if rows else []

    def put_validation_run(self, vid: str, check: str, platform_version: str, inputs: dict, metrics: dict,
                           passed: bool) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO validation_run(id, check_name, platform_version, inputs, metrics, passed)"
                      " VALUES (?,?,?,?,?,?)",
                      (vid, check, platform_version, json.dumps(inputs), json.dumps(metrics), int(passed)))


class Workspace:
    """A metadata store plus an object store rooted in one directory (default `.als/`)."""

    def __init__(self, root: Path | str = ".als"):
        self.root = Path(root)
        self.db = SqliteStore(self.root / "als.db")
        self.objects = ObjectStore(self.root / "objects")

    def put_trajectory(self, eid: str, traj: Trajectory, scenario_id: str, run_index: int) -> str:
        safe = scenario_id.replace("/", "_").replace(":", "__")
        return self.objects.put_json(f"trajectories/{eid}/{safe}/{run_index}.json.gz", traj.model_dump(mode="json"))

    def get_trajectory(self, uri: str) -> Trajectory:
        return Trajectory.model_validate(self.objects.get_json(uri))
