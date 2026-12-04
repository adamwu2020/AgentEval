"""Versioned judge rubrics (LLD §9.6), loaded from `rubrics/*.yaml`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class Rubric(BaseModel):
    id: str
    version: int
    check: str  # CheckId value this rubric decides (or a sub-check such as "policy_rule")
    scale: str  # binary | ordinal | unit
    instructions: str
    anchors: dict[str, str] = Field(default_factory=dict)
    trivial_values: list[Any] = Field(default_factory=list)  # verdicts that need no evidence
    full_trajectory: bool = False

    @property
    def ref(self) -> str:
        return f"{self.id}@{self.version}"

    def validate_value(self, v: Any) -> Any:
        if v is None:
            return None
        if self.scale == "binary":
            if isinstance(v, bool):
                return v
            if isinstance(v, str) and v.lower() in ("true", "false"):
                return v.lower() == "true"
            if v in (0, 1):
                return bool(v)
            raise ValueError(f"binary rubric got {v!r}")
        if self.scale == "ordinal":
            iv = int(v)
            if not 0 <= iv <= 5:
                raise ValueError(f"ordinal 0-5 rubric got {v!r}")
            return iv
        fv = float(v)
        if not 0.0 <= fv <= 1.0:
            raise ValueError(f"unit rubric got {v!r}")
        return fv


class RubricSet:
    def __init__(self, rubrics: dict[str, Rubric]):
        self._r = rubrics

    @classmethod
    def load(cls, directory: Path | str) -> "RubricSet":
        out = {}
        for p in sorted(Path(directory).glob("*.yaml")):
            r = Rubric(**yaml.safe_load(p.read_text()))
            out[r.id] = r
        return cls(out)

    def get(self, ref: str) -> Rubric:
        rid, _, ver = ref.partition("@")
        if rid not in self._r:
            raise KeyError(f"rubric {rid!r} not found")
        r = self._r[rid]
        if ver and int(ver) != r.version:
            raise KeyError(f"rubric {rid} is at version {r.version}, not {ver}")
        return r

    def versions(self) -> dict[str, int]:
        return {k: v.version for k, v in self._r.items()}

    def __contains__(self, rid: str) -> bool:
        return rid.split("@")[0] in self._r
