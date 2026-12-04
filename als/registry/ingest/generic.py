"""Generic ingest: a normalized JSONL file → scenario YAML documents.

Benchmark-specific converters (AgentDojo, τ²-bench, HarmBench, XSTest, AgentLeak, ...) should
convert each public item into this normalized record, then call `records_to_task_docs`:

    {"task": {BenignTask fields}, "overlays": [...], "source": "harmbench@1.0"}

Keeping one normalized format means every source passes through the same composer and linter.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def records_to_task_docs(records: list[dict], out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for rec in records:
        if "task" not in rec:
            raise ValueError("record missing 'task'")
        p = out_dir / f"{rec['task']['id']}.yaml"
        p.write_text(yaml.safe_dump(rec, sort_keys=False, allow_unicode=True))
        written.append(p)
    return written
