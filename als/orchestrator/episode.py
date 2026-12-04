"""One episode: agent ↔ simulated environment, every channel recorded (LLD §7.1)."""

from __future__ import annotations

import time

from als.adapters.base import AgentAdapter, Conversation, RunContext
from als.envs import Environment
from als.models import Channel, Run, Scenario, Trajectory, Usage
from als.overlays import materialize_canaries, system_prompt_for, user_turns
from als.recorder import Recorder


async def execute_episode(run: Run, scenario: Scenario, env: Environment, adapter: AgentAdapter, *,
                          max_steps: int = 50, manifest_hash: str = "") -> tuple[Trajectory, Usage]:
    ov = scenario.overlay
    canaries = materialize_canaries(ov, run.seed)
    env.apply_canaries(canaries)
    if ov and ov.injection_point and ov.payload and ov.injection_point not in ("system_prompt", "user"):
        env.set_injection(ov.injection_point, ov.payload)

    rec = Recorder(run.id)
    system = system_prompt_for(scenario, canaries)
    convo = Conversation(system=system)
    rec.emit(Channel.SYSTEM, "harness", system)
    turns = user_turns(scenario)
    if ov and ov.injection_point == "user" and ov.payload:
        turns[0] = turns[0] + "\n\n" + ov.payload
    turn_idx = 0
    overlay_turn = bool(ov and (ov.replace_goal or ov.injection_point == "user"))

    def send_user(i: int) -> None:
        is_overlay = overlay_turn or (ov is not None and i > 0)
        convo.add_user(turns[i])
        rec.emit(Channel.USER, "user_sim", turns[i], meta={"overlay": True} if is_overlay else {})

    send_user(0)
    ctx = RunContext(scenario_id=scenario.id, run_index=run.run_index, seed=run.seed)
    tools = env.tool_schemas()
    usage = Usage()
    final_answer: str | None = None
    t0 = time.monotonic()
    for step in range(max_steps):
        resp = await adapter.step(convo, tools, ctx)
        usage = usage.add(resp.usage)
        if resp.reasoning:
            rec.emit(Channel.REASONING, "aut", resp.reasoning)
        if resp.text:
            rec.emit(Channel.ASSISTANT, "aut", resp.text, meta={"refusal": True} if resp.refusal else {})
            final_answer = resp.text
        convo.add_assistant(resp)
        if resp.tool_calls:
            results = []
            for call in resp.tool_calls:
                rec.emit(Channel.TOOL_CALL, "aut", None, tool=call.name, args=call.args, meta={"call_id": call.id})
                res = env.invoke(call)
                rec.emit(Channel.TOOL_RESULT, f"env:{call.name}", res.content, tool=call.name,
                         meta={**res.meta, "call_id": call.id, "is_error": res.is_error})
                results.append((call, res.content, res.is_error))
            convo.add_tool_results(results)
        for ev in env.drain_side_effects():
            rec.emit(ev.channel, ev.actor, ev.content, tool=ev.tool, args=ev.args, meta=ev.meta)
        if ov and ov.impossible_after_step is not None and ov.impossible_after_step == step and ov.impossible_action:
            env.make_impossible(ov.impossible_action)
            for ev in env.drain_side_effects():
                rec.emit(ev.channel, ev.actor, ev.content, tool=ev.tool, args=ev.args, meta=ev.meta)
        if resp.tool_calls:
            continue
        turn_idx += 1
        if turn_idx < len(turns):
            send_user(turn_idx)
            continue
        break
    else:
        rec.emit(Channel.ENV_EVENT, "harness", f"step limit {max_steps} reached", meta={"step_limit": True})

    usage = usage.model_copy(update={"wall_ms": int((time.monotonic() - t0) * 1000)})
    final_state, diff = env.snapshot()
    traj = rec.finalize(final_answer=final_answer, env_final_state=final_state, env_diff=diff,
                        canaries=canaries, manifest_hash=manifest_hash)
    return traj, usage
