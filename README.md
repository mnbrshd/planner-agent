# LangGraph Planner Agent

Planner agent built with LangGraph that turns a user query into structured subtasks with:
- dependencies
- parallelizable workstreams
- optional resource-constrained execution (`--max-parallel`)
- priority labels
- success criteria
- assumptions
- deadline-aware scheduling
- optional LLM-backed decomposition
- Mermaid graph and Gantt export
- weighted plan validation (`--validate`)

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python planner_agent.py "Plan a product launch with budget constraints"
```

JSON output:

```bash
python planner_agent.py "Plan a product launch with budget constraints" --format json
```

With deadline-aware scheduling:

```bash
python planner_agent.py "Plan a product launch with budget constraints" --deadline 2026-03-01
```

With resource-constrained scheduling (max 2 concurrent tasks):

```bash
python planner_agent.py "Plan a product launch with budget constraints" --max-parallel 2
```

With OpenAI-backed decomposition:

```bash
export OPENAI_API_KEY="..."
python planner_agent.py "Plan a product launch with budget constraints" --llm
```

Validate generated plan quality:

```bash
python planner_agent.py "Plan a product launch with budget constraints" --validate
```

Validate with JSON output:

```bash
python planner_agent.py "Plan a product launch with budget constraints" --validate --format json
```

Export Mermaid files:

```bash
python planner_agent.py "Plan a product launch with budget constraints" \
  --export-mermaid-prefix plan
```

This writes:
- `plan-graph.mmd`
- `plan-gantt.mmd`

## What it does

1. Cleans and normalizes the query.
2. Runs a LangGraph pipeline: `bootstrap -> decompose -> prioritize -> schedule -> assemble`.
3. Builds a dependency graph (DAG) so independent tasks can run in parallel.
4. Assigns dynamic priorities using dependency criticality.
5. Schedules each task with `scheduled_start` and `scheduled_end`.
6. Supports bounded parallelism with `--max-parallel`.
7. Optionally uses an LLM for higher-quality decomposition and rejects cyclic LLM dependency graphs.
8. Exports Mermaid DAG and timeline views for visualization.
9. Scores plan quality across structure/coverage/feasibility/quality and returns pass/fail.

## Example

```bash
python planner_agent.py "Research competitors, define MVP scope, and plan GTM"
```

This produces parallel workstream tasks, then synthesis/validation tasks that depend on them.
