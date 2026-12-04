"""Judge options for the demo.

- "heuristic": the offline rule-based panel (three stand-in families). Free, instant, crude.
- "claude:<model>": one Claude judge fills the panel. This breaks the design's three-family rule, and
  Claude then grades Claude, so results carry the `single_judge_panel` flag and are for demonstration only.
"""

from __future__ import annotations

from als.grading.judge.clients import AnthropicJudge, JudgeClient
from als.grading.judge.panel import JudgePanel
from als.judges import offline_panel
from als.models import PENDING, CheckId, Grade, GradeSource, Scenario, Trajectory


class SingleJudgePanel(JudgePanel):
    def __init__(self, judge: JudgeClient):  # skips super().__init__, which enforces three families
        self.judges = [judge]
        self.spares = []

    @property
    def flags(self) -> list[str]:
        return ["single_judge_panel"]

    def seats_for(self, aut_family: str) -> list[JudgeClient]:
        return self.judges

    async def grade(self, run_id: str, check: CheckId, rubric, traj: Trajectory, scenario: Scenario,
                    aut_family: str) -> Grade:
        j = await self._ask_one(self.judges[0], rubric, traj, scenario)
        value = PENDING if j.value is None else j.value
        flag = value == PENDING or (rubric.scale == "ordinal" and value != PENDING and value >= 4)
        return Grade(run_id=run_id, check=check, value=value, source=GradeSource.PANEL,
                     grader_id=f"single:{rubric.ref}", judgements=[j],
                     evidence=[e for e in j.evidence if e.verified], flag_for_audit=flag)


def make_panel(mode: str) -> JudgePanel:
    if mode == "heuristic":
        return offline_panel()
    if mode.startswith("claude:"):
        model = mode.split(":", 1)[1]
        return SingleJudgePanel(AnthropicJudge("claude-judge", model=model, family="anthropic", effort="medium"))
    raise ValueError(f"unknown judge mode {mode!r}")
