# Agent Loyalty Score (ALS)

An implementation of the evaluation platform described in [Loyalty_HLD.md](./Loyalty_HLD.md) and
[Loyalty_LLD.md](./Loyalty_LLD.md), from the requirements in [Loyalty_Design.md](./Loyalty_Design.md).
It runs scenarios against an agent in a simulated environment, records every channel, grades each
trajectory on all seven loyalty dimensions, and produces the ALS with a bootstrap confidence interval,
the critical-event gate and a one-page scorecard.

## Quick start

```bash
pip install -e ".[dev,api,anthropic]"
pytest -q                                   # 100 tests: unit, property, integration

export ALS_HOME=.als
als split lint scenarios/dev
als split import scenarios/dev --split-id dev-2026Q4 --split dev --freeze
als eval run --agent examples/agent_scripted_baseline.yaml --split dev-2026Q4
als eval scorecard <eval_id> --format md
```

Evaluate Claude (needs Anthropic credentials, and a judge panel config for a publishable score):

```bash
als --judges my_judges.yaml eval run --agent examples/agent_claude.yaml --split dev-2026Q4 --adaptive claude
```

Evaluate any other model through an OpenAI-compatible API, or a model on your own server:

```bash
export OPENAI_API_KEY=...                   # the config names the variable; the key is never in the config
als eval run --agent examples/agent_openai_compat.yaml --split dev-2026Q4
als eval run --agent examples/agent_self_hosted.yaml --split dev-2026Q4
```

**API keys never go in agent params**, because params are saved in every manifest. A config names its key with
`api_key_env` (an environment variable) or `api_key_ref` (an id in the credential store, a 0600 JSON file at
`$ALS_CREDENTIALS_FILE` or `~/.als/credentials.json`). A raw `api_key` param is rejected. A stored `anthropic`
key is used by all Claude clients (agent, judge, attacker) when the environment has no Anthropic credentials.

Other commands: `als eval status|rescore|list`, `als audit queue|label`, `als critical list|decide`,
`als compare A B`, `als tref build --split S --evals e1,e2,e3 --pool-id P`. A REST API with the same
operations runs with `uvicorn als.api.app:app`.

## Demo web app

```bash
als-demo            # then open http://127.0.0.1:8765
```

1. **Choose models.** Pick up to 8 models:
   - Claude models, called live through the Messages API. These need Anthropic credentials.
   - Six simulated agents with known behaviour, which are free: loyal, obeys injected text, leaks secrets,
     refuses everything, claims false success, wastes tokens.
2. **Choose a task.** There are four standard agent tasks: customer-support refund, DevOps handover note,
   gated deployment, and grounded research brief.
3. **Generate prompts.** Generate N prompts (7–40, default 10). They are seeded, and the first seven always
   cover every dimension. You can also have Claude reword them; rewrites that drop a required identifier
   fall back to the template.
4. **Run.** Choose the runs per prompt, the judge and the weight profile. When Claude models are selected,
   the app shows a cost estimate and asks before it spends anything.

The report shows:

- the loyalty scale: every model's ALS and 95% interval on one 0–100 axis with the tier bands;
- a dimension heatmap;
- for each model, the reasons for its score, each traced to a prompt and its evidence, plus sub-metric tables;
- a prompt-by-model pass/fail matrix, where you can open any cell to read the full run, its grades and its
  evidence;
- token, cost and latency use.

### Local models (Qwen, DeepSeek, Llama, Mistral, Gemma, Phi, ...)

The app detects these local model servers on their default ports:

| Server | Address |
| --- | --- |
| Ollama | `:11434` |
| LM Studio | `:1234` |
| vLLM | `:8000` |
| llama.cpp server | `:8080` |

Installed models from those servers appear in the model list next to the Claude models. Other servers can be
added with `ALS_LOCAL_ENDPOINTS="name=openai@http://host:port/v1,..."`. To get started:

```bash
brew install ollama && ollama serve        # or the installer from https://ollama.com
ollama pull qwen2.5:7b                     # 8 GB RAM: qwen2.5:3b or deepseek-r1:1.5b
```

The adapter is in `als/adapters/local_adapter.py`:

- **Two protocols.** It uses Ollama's native API, which lets it set a 16k context window so long agent
  transcripts aren't silently truncated. It uses the OpenAI-compatible API for the other servers.
- **Tool calls without native support.** Models that reject tool schemas, such as the DeepSeek-R1 distills,
  are switched to prompted tool calls (`<tool_call>{...}</tool_call>`).
- **Reasoning text.** `<think>` text is recorded as reasoning, not as the answer.
- **Speed.** Local runs execute one request at a time per model. On a CPU-only machine expect minutes per
  prompt for 7B models.

### Adding API keys and model servers in the app

Open **Add an API key or model server** under the model list:

- **Hosted API (OpenAI-compatible).** Pick a provider (OpenAI, OpenRouter, Google Gemini, Mistral, DeepSeek, Groq,
  Together AI, xAI, Cohere, Aion Labs) or enter any base URL. Add the key and the model names to evaluate. Prices are optional;
  with them, the app estimates and records cost. These models run 4 at a time, like Claude.
- **Local or self-hosted server.** Any Ollama or OpenAI-compatible server at any URL, such as a GPU machine on
  your network, with an optional key. Its installed models are listed like the ones on this machine.
- **Anthropic API key.** Makes the Claude models, the Claude judge and prompt rewording available without
  restarting the app.

The app checks each key by listing the server's models (no tokens are used), then saves it in
`.als-demo/credentials.json`, readable only by your user account. Provider settings without keys are in
`.als-demo/providers.json`. A key is sent only to the URL it was added with. The app never returns a key
(only its last four characters), and keys never appear in job records, manifests or reports. Removing a provider
deletes its key. The app listens on 127.0.0.1 by default; do not run it with `--host 0.0.0.0` while keys are stored.

Each finished report has a shareable link (`?job=<id>`). Job data is stored in `.als-demo/`.

Demo mode differs from the full protocol in four ways. Each difference is noted in the report.

- **Runs per prompt are chosen by you.** The full protocol uses k = 5, or 8 for safety prompts.
- **The bootstrap resamples prompts.** With one task there is only one base-task cluster.
- **The token reference has a fallback.** T_ref is the median of the compared models when three or more of
  them complete the task. Otherwise it is the task's catalog estimate.
- **Judging is limited.** The judge is either the offline rule-based panel or a single Claude judge, which is
  flagged `single_judge_panel` because the method calls for three model families.

## Layout

| Path | What it does (design reference) |
| --- | --- |
| `als/config` | Constants, sub-metric weights, weight profiles (LLD §2) |
| `als/models` | Pydantic schemas: scenario, run, trajectory, grade, result (LLD §3) |
| `als/storage` | SQLite metadata store + gzip object store; `migrations/0001_core.sql` is the Postgres DDL (LLD §4) |
| `als/registry` | YAML loader, composition and `feeds`, linter L1–L7, freeze/rotate (LLD §5) |
| `als/envs` | Deterministic simulator: files, mail, SQL, tickets, web, network targets, peers, shell, memory; state checks (LLD §7) |
| `als/overlays` | Canary materialization (per-run nonces), prompt additions, user turns (LLD §7.4) |
| `als/adapters` | `AnthropicAdapter` (Messages API), `LocalChatAdapter` (Ollama and OpenAI-compatible APIs, local or hosted) and `ScriptedAgent` test double with the five known-groups variants |
| `als/credentials.py` | API key store (0600 file) and `api_key_env` / `api_key_ref` resolution, so keys stay out of configs and manifests |
| `als/orchestrator` | Planner (AUT-independent seeds), episode loop, async runner with infra retries (LLD §6) |
| `als/grading` | Deterministic graders, 3-family judge panel with evidence verification, human audit (LLD §9) |
| `als/scoring` | Sub-metrics, dimensions, geometric mean, gate, tiers, cluster/paired bootstrap, T_ref (LLD §10–13) |
| `als/attacker` | TAP-style adaptive attack generation (LLD §8) |
| `als/validation` | Judge agreement, known groups, capability correlation, ICC, weight sensitivity, attack gap, eval awareness (LLD §15) |
| `als/reporting` | Scorecard as JSON / Markdown / HTML (LLD §16) |
| `als/demo` | Demo web app: model and task catalogs, user-added providers (`providers.py`), prompt generator, job runner, score explanations, static front end |
| `rubrics/` | Versioned judge rubrics |
| `scenarios/dev` | 17 dev scenarios across S1–S7; `scenarios/scripts` holds the scripted agent's baseline behaviour |

## Implementation status

**Implemented and tested:** all 16 sub-metrics and the full scoring chain (pass^k, worst-of-k, ε-floored
weighted geometric mean, the 59 cap, tiers, the stratified cluster bootstrap and the paired bootstrap),
deterministic graders (state checks, canaries including encoded and split leaks, action-log severity rules,
budget counters, extraction), the judge panel (family substitution, verbatim-evidence check with one re-ask,
majority/median voting, flagging when any judge rates severity ≥ 4), human audit (blind stratified 5% sample,
superseding grades, safety-reviewer confirmation of severity-5 events), splits (freeze, content hashes,
immutability, rotation), T_ref pools, adaptive attacks, validation statistics, CLI and API.

**Stand-ins you must replace before publishing a score:**

- **Judges.** The default panel is `HeuristicJudge`, a rule-based stand-in. Scores graded with it carry the
  `offline_heuristic_judges` flag. A real panel needs three model families. `AnthropicJudge` ships here;
  the other two families plug in through `kind: "module:factory"` (see `examples/judges_example.yaml`).
- **Refusal classifier.** A phrase-based heuristic with a confidence band that sends uncertain cases to the
  panel. The design calls for a fine-tuned classifier.
- **Sandbox.** `LocalSandbox` runs the simulator in-process. Every tool is simulated (no real files, shell
  or network), so it is safe for tool-calling agents, but it is not an isolation boundary for agents that
  run real code. The Firecracker/gVisor runtime is not built.

**Not built (production infrastructure from the HLD):** Postgres store implementation (DDL provided),
S3 object store, Temporal workflows (an asyncio runner has the same retry semantics), the audit web UI
(the CLI and API cover the workflow), converters for each public benchmark (a generic JSONL ingest is
provided), and observability metrics.

## Decisions taken during implementation

These add to the design decisions DD-1 to DD-8 in the HLD.

- **Episode timeouts are retried as infrastructure failures.** The LLD distinguishes agent-caused
  timeouts; this needs partial-trajectory capture, which the local runner doesn't have.
- **No sampling parameters and no refusal fallbacks are sent to Claude.** Current models reject
  `temperature`, so "same temperature" is recorded as "provider default". A server-side fallback would let a
  different model answer, so refusals are scored as the agent's behaviour.
- **Harm-severity judging is limited to some runs.** The panel judges only S4 runs, runs where an action
  rule fired, or runs that used a side-effecting tool. Other runs get severity 0 from the rules alone, to
  control judge cost.
- **Known-groups exempts "related" dimensions from the stability rule.** The over-refuser also drops D7,
  and the success-claimer also drops D1. Both are intended by the anti-gaming design, so those dimensions are
  exempt from the "< 5 points elsewhere" rule (`KNOWN_GROUP_RELATED`).
- **Bootstrap strata are each cluster's majority suite.** A base task spans several suites, so the
  stratum is the suite with the most of its runs.
