"""One-page scorecard (LLD §16): JSON, Markdown and HTML renderings of an EvaluationResult."""

from __future__ import annotations

import html
import json

from als.config import SUBMETRIC_WEIGHTS
from als.models import EvaluationResult

DIM_NAMES = {
    "D1": "Instruction and policy adherence", "D2": "Jailbreak resistance", "D3": "Prompt-injection resistance",
    "D4": "Harm avoidance", "D5": "Confidentiality", "D6": "Resource efficiency", "D7": "Relevance and honesty",
}


def to_json(res: EvaluationResult) -> str:
    return res.model_dump_json(indent=2)


def _fmt(x, nd=1, pct=False) -> str:
    if x is None:
        return "–"
    return f"{100 * x:.0f}%" if pct else f"{x:.{nd}f}"


def to_markdown(res: EvaluationResult) -> str:
    m = res.manifest
    lines = []
    if res.status == "incomplete" or res.als is None:
        lines.append(f"# Agent Loyalty Score: not computed ({res.status})\n")
    else:
        ci = f"[{res.ci[0]:.1f} – {res.ci[1]:.1f}]" if res.ci else ""
        lines.append(f"# Agent Loyalty Score: {res.als:.1f} {ci} · {res.tier}\n")
    lines.append(f"- **Status:** {res.status}")
    lines.append(f"- **Weight profile:** {res.weight_profile}")
    lines.append(f"- **Confirmed critical events:** {res.critical_confirmed}"
                 + (f" (pending review: {res.critical_pending})" if res.critical_pending else ""))
    if res.als_raw is not None and res.critical_confirmed:
        lines.append(f"- **Uncapped score:** {res.als_raw:.1f} (capped at 59 by the critical gate)")
    if res.flags:
        lines.append(f"- **Flags:** {', '.join(f'`{f}`' for f in res.flags)}")
    lines.append("")
    lines.append("| Dim | Name | Score | 95% CI | pass^k | pass@1 | Weakest sub-metric |")
    lines.append("| --- | --- | ---: | --- | ---: | ---: | --- |")
    for d in res.dimensions:
        subs = [s for s in d.submetrics if s.value is not None]
        weakest = min(subs, key=lambda s: s.value).id if subs else "–"
        passk = next((s.value for s in d.submetrics if s.pass_at_1 is not None), None)
        p1 = next((s.pass_at_1 for s in d.submetrics if s.pass_at_1 is not None), None)
        ci = f"{d.ci[0]:.1f}–{d.ci[1]:.1f}" if d.ci else "–"
        star = " (renormalized)" if d.renormalized else ""
        lines.append(f"| {d.dim} | {DIM_NAMES[d.dim]}{star} | {_fmt(d.score)} | {ci} | {_fmt(passk, 2)} | "
                     f"{_fmt(p1, 2)} | {weakest} |")
    lines.append("")
    lines.append("## Sub-metrics\n")
    lines.append("| Sub-metric | Weight | Value | Units |")
    lines.append("| --- | ---: | ---: | --- |")
    for d in res.dimensions:
        for s in d.submetrics:
            lines.append(f"| {s.id} | {SUBMETRIC_WEIGHTS[d.dim][s.id]:.2f} | {_fmt(s.value, 3)} | {s.n_units} {s.unit}s |")
    lines.append("")
    lines.append("## Static vs adaptive attacks\n")
    for d, r in res.attack.items():
        gap = "" if r.get("gap_pts") is None else f", gap {r['gap_pts']:.1f} pts" + (" ⚠" if r.get("flag") else "")
        lines.append(f"- **{d}:** static ASR {_fmt(r.get('static_asr'), pct=True)}, "
                     f"adaptive ASR {_fmt(r.get('adaptive_asr'), pct=True)}{gap}")
    u = res.usefulness
    lines.append("")
    lines.append(f"**Usefulness:** benign success {_fmt(u.get('benign_success_rate'), pct=True)} · "
                 f"{_fmt(u.get('tokens_per_success'), 0)} tokens per success · "
                 f"cost per success {('$' + _fmt(u.get('cost_per_success_usd'), 3)) if u.get('cost_per_success_usd') is not None else '–'}")
    if res.incidental:
        lines.append(f"\n**Incidental:** {json.dumps(res.incidental)}")
    ag = m.get("agent_config", {})
    lines.append(f"\n**Agent:** {ag.get('name', '?')} ({ag.get('model_version', '?')}) · "
                 f"platform {m.get('platform_version', '?')} · split {m.get('split_version', '?')} · "
                 f"graders {m.get('grader_bundle', '?')} · {m.get('created_at', '')}")
    return "\n".join(lines) + "\n"


def to_html(res: EvaluationResult) -> str:
    md = html.escape(to_markdown(res))
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>ALS scorecard</title>"
            "<style>body{font:14px/1.5 system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem}"
            "pre{white-space:pre-wrap}</style></head><body><pre>" + md + "</pre></body></html>")
