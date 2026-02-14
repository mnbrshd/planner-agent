#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

try:
    from langgraph.graph import END, StateGraph
except ImportError:  # pragma: no cover
    END = None
    StateGraph = None


@dataclass
class Subtask:
    id: str
    title: str
    description: str
    depends_on: List[str]
    parallel_group: str
    priority: str
    estimated_days: int
    scheduled_start: Optional[str]
    scheduled_end: Optional[str]
    success_criteria: str


@dataclass
class Plan:
    query: str
    objective: str
    assumptions: List[str]
    deadline: Optional[str]
    max_parallel: Optional[int]
    subtasks: List[Subtask]


@dataclass
class ValidationReport:
    passed: bool
    score: int
    threshold: int
    breakdown: Dict[str, int]
    findings: List[str]


class LangGraphPlanner:
    def __init__(
        self,
        deadline: Optional[str] = None,
        start_date: Optional[str] = None,
        max_parallel: Optional[int] = None,
        use_llm: bool = False,
        llm_model: Optional[str] = None,
    ) -> None:
        self.deadline = self._parse_date(deadline) if deadline else None
        self.start_date = self._parse_date(start_date) if start_date else date.today()
        self.max_parallel = max_parallel if (max_parallel and max_parallel > 0) else None
        self.use_llm = use_llm
        self.llm_model = llm_model or os.getenv("PLANNER_LLM_MODEL", "gpt-4.1-mini")
        self._graph = self._build_graph()

    def _build_graph(self):
        if StateGraph is None:
            return None

        graph = StateGraph(dict)
        graph.add_node("bootstrap", self._node_bootstrap)
        graph.add_node("decompose", self._node_decompose)
        graph.add_node("prioritize", self._node_prioritize)
        graph.add_node("schedule", self._node_schedule)
        graph.add_node("assemble", self._node_assemble)

        graph.set_entry_point("bootstrap")
        graph.add_edge("bootstrap", "decompose")
        graph.add_edge("decompose", "prioritize")
        graph.add_edge("prioritize", "schedule")
        graph.add_edge("schedule", "assemble")
        graph.add_edge("assemble", END)
        return graph.compile()

    def plan(self, query: str) -> Plan:
        if self._graph is None:
            raise RuntimeError("LangGraph is not installed. Install with: pip install langgraph")
        out = self._graph.invoke({"query": query})
        return out["plan"]

    def validate_plan(self, plan: Plan, threshold: int = 80) -> ValidationReport:
        findings: List[str] = []
        breakdown: Dict[str, int] = {}

        structure_score, structure_findings = self._validate_structure(plan)
        coverage_score, coverage_findings = self._validate_coverage(plan)
        feasibility_score, feasibility_findings = self._validate_feasibility(plan)
        quality_score, quality_findings = self._validate_quality(plan)

        findings.extend(structure_findings)
        findings.extend(coverage_findings)
        findings.extend(feasibility_findings)
        findings.extend(quality_findings)

        breakdown["structure"] = structure_score
        breakdown["coverage"] = coverage_score
        breakdown["feasibility"] = feasibility_score
        breakdown["quality"] = quality_score
        total = structure_score + coverage_score + feasibility_score + quality_score

        return ValidationReport(
            passed=total >= threshold,
            score=total,
            threshold=threshold,
            breakdown=breakdown,
            findings=findings,
        )

    def _node_bootstrap(self, state: dict) -> dict:
        cleaned = self._clean_query(state["query"])
        return {
            **state,
            "query": cleaned,
            "objective": self._build_objective(cleaned),
            "assumptions": self._build_assumptions(cleaned),
        }

    def _node_decompose(self, state: dict) -> dict:
        query = state["query"]
        steps = self._extract_candidate_steps(query)
        assumptions = list(state["assumptions"])

        if self.use_llm:
            llm_steps, llm_error = self._llm_decompose(query)
            if llm_steps:
                steps = llm_steps
                assumptions.append(f"LLM decomposition enabled via model '{self.llm_model}'.")
            else:
                assumptions.append(f"LLM decomposition unavailable, used fallback logic ({llm_error}).")

        return {**state, "steps": steps, "assumptions": assumptions}

    def _node_prioritize(self, state: dict) -> dict:
        return {**state, "priorities": self._assign_priorities(state["steps"])}

    def _node_schedule(self, state: dict) -> dict:
        schedule, durations = self._schedule(state["steps"], self.start_date, self.deadline)
        return {**state, "schedule": schedule, "durations": durations}

    def _node_assemble(self, state: dict) -> dict:
        subtasks: List[Subtask] = []
        for idx, step in enumerate(state["steps"], start=1):
            subtasks.append(
                Subtask(
                    id=f"T{idx}",
                    title=step["title"],
                    description=step["description"],
                    depends_on=[f"T{dep + 1}" for dep in step["depends_on"]],
                    parallel_group=step["parallel_group"],
                    priority=state["priorities"][idx - 1],
                    estimated_days=state["durations"][idx - 1],
                    scheduled_start=state["schedule"][idx - 1][0],
                    scheduled_end=state["schedule"][idx - 1][1],
                    success_criteria=step["success_criteria"],
                )
            )

        plan = Plan(
            query=state["query"],
            objective=state["objective"],
            assumptions=state["assumptions"],
            deadline=self.deadline.isoformat() if self.deadline else None,
            max_parallel=self.max_parallel,
            subtasks=subtasks,
        )
        return {**state, "plan": plan}

    @staticmethod
    def _clean_query(query: str) -> str:
        query = re.sub(r"\s+", " ", query).strip()
        if not query:
            raise ValueError("Query must not be empty.")
        return query

    @staticmethod
    def _build_objective(query: str) -> str:
        return f"Create an actionable plan to complete: {query}"

    @staticmethod
    def _build_assumptions(query: str) -> List[str]:
        assumptions = [
            "The plan should optimize for clarity and execution speed.",
            "Each step must produce a concrete output.",
            "Unknown constraints should be surfaced early.",
        ]
        if any(word in query.lower() for word in ["budget", "cost", "price"]):
            assumptions.append("Budget limits must be validated before execution.")
        if any(word in query.lower() for word in ["team", "stakeholder", "client"]):
            assumptions.append("Key stakeholder approvals are required before launch.")
        return assumptions

    def _extract_candidate_steps(self, query: str) -> List[dict]:
        splitters = r",|\band then\b|\bthen\b|\band\b"
        chunks = [c.strip(" .") for c in re.split(splitters, query, flags=re.IGNORECASE)]
        chunks = [c for c in chunks if len(c) > 3]

        if len(chunks) >= 3:
            steps = [self._to_step(chunk, parallel_group="workstream", estimated_days=2) for chunk in chunks]
            merge_idx = len(steps)
            steps.append(
                self._to_step(
                    f"Synthesize outputs for {query}",
                    depends_on=list(range(merge_idx)),
                    parallel_group="integration",
                    estimated_days=1,
                )
            )
            steps.append(
                self._to_step(
                    f"Validate plan quality and risk controls for {query}",
                    depends_on=[merge_idx],
                    parallel_group="validation",
                    estimated_days=1,
                )
            )
            return steps

        return [
            self._to_step(f"Define scope and expected outcome for {query}", parallel_group="discovery", estimated_days=1),
            self._to_step(f"Gather required inputs and constraints for {query}", parallel_group="discovery", estimated_days=2),
            self._to_step(f"Research relevant data and precedents for {query}", parallel_group="discovery", estimated_days=2),
            self._to_step(
                f"Design approach and execution sequence for {query}",
                depends_on=[0, 1, 2],
                parallel_group="planning",
                estimated_days=2,
            ),
            self._to_step(
                f"Execute the highest-impact work items for {query}",
                depends_on=[3],
                parallel_group="execution",
                estimated_days=3,
            ),
            self._to_step(f"Validate results and iterate on {query}", depends_on=[4], parallel_group="validation", estimated_days=1),
            self._to_step(f"Summarize decisions and next actions for {query}", depends_on=[5], parallel_group="handoff", estimated_days=1),
        ]

    @staticmethod
    def _to_step(
        text: str,
        depends_on: Optional[List[int]] = None,
        parallel_group: str = "default",
        estimated_days: int = 1,
    ) -> dict:
        title = text[:1].upper() + text[1:]
        return {
            "title": title,
            "description": f"Work on: {text}. Capture decisions and blockers.",
            "depends_on": depends_on or [],
            "parallel_group": parallel_group,
            "estimated_days": max(1, estimated_days),
            "success_criteria": f"Clear output produced for: {text}.",
        }

    @staticmethod
    def _parse_date(raw: str) -> date:
        try:
            return datetime.strptime(raw, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(f"Invalid date '{raw}', expected YYYY-MM-DD.") from exc

    @staticmethod
    def _topological_order(steps: List[dict], strict: bool = False) -> List[int]:
        incoming = {i: set(step["depends_on"]) for i, step in enumerate(steps)}
        ready = [i for i, deps in incoming.items() if not deps]
        order: List[int] = []
        while ready:
            node = ready.pop(0)
            order.append(node)
            for j in range(len(steps)):
                if node in incoming[j]:
                    incoming[j].remove(node)
                    if not incoming[j]:
                        ready.append(j)
        if len(order) != len(steps):
            if strict:
                raise ValueError("Dependency cycle detected in subtasks.")
            return list(range(len(steps)))
        return order

    def _assign_priorities(self, steps: List[dict]) -> List[str]:
        outdegree = [0] * len(steps)
        indegree = [0] * len(steps)
        for i, step in enumerate(steps):
            indegree[i] = len(step["depends_on"])
            for dep in step["depends_on"]:
                outdegree[dep] += 1

        priorities: List[str] = []
        for i in range(len(steps)):
            if indegree[i] == 0 and outdegree[i] > 0:
                p = "high"
            elif outdegree[i] > 0:
                p = "medium"
            elif indegree[i] >= 2:
                p = "medium"
            else:
                p = "low"
            priorities.append(p)

        if self.deadline:
            days_remaining = (self.deadline - self.start_date).days + 1
            if days_remaining <= 14:
                priorities = [self._raise_priority(p) for p in priorities]
        return priorities

    @staticmethod
    def _raise_priority(priority: str) -> str:
        if priority == "low":
            return "medium"
        if priority == "medium":
            return "high"
        return "high"

    def _schedule(
        self, steps: List[dict], start: date, deadline: Optional[date]
    ) -> Tuple[List[Tuple[Optional[str], Optional[str]]], List[int]]:
        durations = [step["estimated_days"] for step in steps]
        if deadline:
            durations = self._fit_to_deadline(steps, durations, start, deadline)

        starts, ends = self._compute_schedule_offsets(steps, durations, self.max_parallel)
        output: List[Tuple[Optional[str], Optional[str]]] = []
        for i in range(len(steps)):
            output.append(
                (
                    (start + timedelta(days=starts[i])).isoformat(),
                    (start + timedelta(days=ends[i])).isoformat(),
                )
            )
        return output, durations

    def _compute_schedule_offsets(
        self, steps: List[dict], durations: List[int], max_parallel: Optional[int]
    ) -> Tuple[List[int], List[int]]:
        if not max_parallel:
            return self._compute_unbounded_offsets(steps, durations)
        return self._compute_bounded_offsets(steps, durations, max_parallel)

    def _compute_unbounded_offsets(self, steps: List[dict], durations: List[int]) -> Tuple[List[int], List[int]]:
        order = self._topological_order(steps)
        starts = [0] * len(steps)
        ends = [0] * len(steps)
        for i in order:
            dep_ends = [ends[d] for d in steps[i]["depends_on"]]
            starts[i] = (max(dep_ends) + 1) if dep_ends else 0
            ends[i] = starts[i] + durations[i] - 1
        return starts, ends

    def _compute_bounded_offsets(
        self, steps: List[dict], durations: List[int], max_parallel: int
    ) -> Tuple[List[int], List[int]]:
        self._topological_order(steps, strict=True)
        n = len(steps)
        starts = [-1] * n
        ends = [-1] * n
        pending = set(range(n))
        running: Dict[int, int] = {}
        done: Set[int] = set()
        day = 0

        outdegree = [0] * n
        for step in steps:
            for dep in step["depends_on"]:
                outdegree[dep] += 1

        while len(done) < n:
            finished = [t for t, end_day in running.items() if end_day < day]
            for t in finished:
                running.pop(t, None)
                done.add(t)

            ready = [t for t in pending if all(dep in done for dep in steps[t]["depends_on"])]
            ready.sort(key=lambda t: (-outdegree[t], -durations[t], t))

            slots = max_parallel - len(running)
            for t in ready[: max(0, slots)]:
                starts[t] = day
                ends[t] = day + durations[t] - 1
                running[t] = ends[t]
                pending.remove(t)

            if not running and pending and not ready:
                raise ValueError("Unable to schedule tasks (dependency deadlock).")

            if len(done) < n:
                day += 1

        return starts, ends

    def _fit_to_deadline(self, steps: List[dict], durations: List[int], start: date, deadline: date) -> List[int]:
        available_days = (deadline - start).days + 1
        if available_days <= 0:
            return [1 for _ in durations]

        def makespan(durs: List[int]) -> int:
            _, ends = self._compute_schedule_offsets(steps, durs, self.max_parallel)
            return max(ends) + 1 if ends else 0

        current = durations[:]
        while makespan(current) > available_days and max(current) > 1:
            idx = current.index(max(current))
            current[idx] -= 1
        return current

    def _llm_decompose(self, query: str) -> Tuple[Optional[List[dict]], str]:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            return None, "missing OPENAI_API_KEY"

        prompt = (
            "You are a planning engine. Decompose the user query into high-quality subtasks.\n"
            "Return strict JSON with key 'subtasks'.\n"
            "Each subtask has: title, description, depends_on_titles, success_criteria, estimated_days.\n"
            "Create 4-8 subtasks, allow parallel work, and keep dependencies acyclic.\n"
            f"User query: {query}"
        )
        payload = {"model": self.llm_model, "input": prompt, "max_output_tokens": 1000}
        req = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return None, f"HTTP {err.code}"
        except Exception as err:  # noqa: BLE001
            return None, str(err)

        text = self._extract_response_text(body)
        if not text:
            return None, "empty LLM output"
        steps = self._parse_llm_json(text)
        if not steps:
            return None, "invalid LLM JSON structure"
        return steps, ""

    @staticmethod
    def _extract_response_text(payload: dict) -> str:
        if isinstance(payload.get("output_text"), str):
            return payload["output_text"]
        parts: List[str] = []
        for item in payload.get("output", []):
            for content in item.get("content", []):
                if content.get("type") == "output_text" and "text" in content:
                    parts.append(content["text"])
        return "\n".join(parts).strip()

    def _parse_llm_json(self, raw: str) -> Optional[List[dict]]:
        raw = raw.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-zA-Z]*\n", "", raw)
            raw = raw.rstrip("`").strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return None

        tasks = obj.get("subtasks")
        if not isinstance(tasks, list) or not (4 <= len(tasks) <= 12):
            return None

        title_to_idx: Dict[str, int] = {}
        steps: List[dict] = []
        for i, item in enumerate(tasks):
            title = str(item.get("title", "")).strip()
            if not title:
                return None
            title_to_idx[title.lower()] = i
            steps.append(
                {
                    "title": title,
                    "description": str(item.get("description", f"Work on: {title}")).strip(),
                    "depends_on": [],
                    "parallel_group": f"group-{i + 1}",
                    "estimated_days": max(1, int(item.get("estimated_days", 1))),
                    "success_criteria": str(
                        item.get("success_criteria", f"Clear output produced for: {title}.")
                    ).strip(),
                }
            )

        for i, item in enumerate(tasks):
            deps = item.get("depends_on_titles", [])
            if not isinstance(deps, list):
                continue
            mapped = []
            for dep_title in deps:
                idx = title_to_idx.get(str(dep_title).strip().lower())
                if idx is not None and idx != i:
                    mapped.append(idx)
            steps[i]["depends_on"] = sorted(set(mapped))

        try:
            self._topological_order(steps, strict=True)
        except ValueError:
            return None
        return steps

    @staticmethod
    def _sanitize_mermaid(text: str) -> str:
        text = re.sub(r"[^a-zA-Z0-9_ ]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text or "task"

    def to_mermaid_graph(self, plan: Plan) -> str:
        lines = ["graph TD"]
        for task in plan.subtasks:
            lines.append(f'  {task.id}["{task.id}: {self._sanitize_mermaid(task.title)}"]')
        for task in plan.subtasks:
            for dep in task.depends_on:
                lines.append(f"  {dep} --> {task.id}")
        return "\n".join(lines) + "\n"

    def to_mermaid_gantt(self, plan: Plan) -> str:
        lines = [
            "gantt",
            f"  title Planner Timeline: {self._sanitize_mermaid(plan.query)}",
            "  dateFormat  YYYY-MM-DD",
            "  axisFormat  %m/%d",
        ]
        grouped: Dict[str, List[Subtask]] = {}
        for task in plan.subtasks:
            grouped.setdefault(task.parallel_group, []).append(task)
        for group, tasks in grouped.items():
            lines.append(f"  section {self._sanitize_mermaid(group)}")
            for task in tasks:
                lines.append(
                    f"  {self._sanitize_mermaid(task.id + ' ' + task.title)} :"
                    f"{task.id}, {task.scheduled_start}, {task.estimated_days}d"
                )
        return "\n".join(lines) + "\n"

    def _validate_structure(self, plan: Plan) -> Tuple[int, List[str]]:
        findings: List[str] = []
        score = 25
        task_ids = {task.id for task in plan.subtasks}
        if len(task_ids) != len(plan.subtasks):
            findings.append("Duplicate task IDs found.")
            score -= 8

        raw_steps = []
        id_to_index = {task.id: i for i, task in enumerate(plan.subtasks)}
        for task in plan.subtasks:
            for dep in task.depends_on:
                if dep not in task_ids:
                    findings.append(f"{task.id} has missing dependency '{dep}'.")
                    score -= 5
                elif dep == task.id:
                    findings.append(f"{task.id} depends on itself.")
                    score -= 6
            raw_steps.append(
                {
                    "depends_on": [
                        id_to_index[dep] for dep in task.depends_on if dep in id_to_index
                    ]
                }
            )
            if not task.success_criteria.strip():
                findings.append(f"{task.id} has empty success criteria.")
                score -= 3

        try:
            self._topological_order(raw_steps, strict=True)
        except ValueError:
            findings.append("Dependency cycle detected in final plan.")
            score -= 10

        return max(0, score), findings

    def _validate_coverage(self, plan: Plan) -> Tuple[int, List[str]]:
        findings: List[str] = []
        score = 30
        focus_terms = self._extract_focus_terms(plan.query)
        haystack = " ".join(
            [task.title + " " + task.description + " " + task.success_criteria for task in plan.subtasks]
        ).lower()

        missing = [term for term in focus_terms if term not in haystack]
        if focus_terms and missing:
            findings.append(f"Missing query coverage for: {', '.join(missing[:6])}.")
            score -= min(14, 2 * len(missing))

        if len(plan.subtasks) < 4:
            findings.append("Too few subtasks for robust execution planning.")
            score -= 6
        return max(0, score), findings

    def _validate_feasibility(self, plan: Plan) -> Tuple[int, List[str]]:
        findings: List[str] = []
        score = 25

        # Deadline check
        if plan.deadline:
            d = self._parse_date(plan.deadline)
            if any(task.scheduled_end and self._parse_date(task.scheduled_end) > d for task in plan.subtasks):
                findings.append("At least one task ends after deadline.")
                score -= 10

        # max parallel check
        if plan.max_parallel:
            windows: Dict[date, int] = {}
            for task in plan.subtasks:
                if not task.scheduled_start or not task.scheduled_end:
                    findings.append(f"{task.id} is missing schedule bounds.")
                    score -= 3
                    continue
                cur = self._parse_date(task.scheduled_start)
                end = self._parse_date(task.scheduled_end)
                while cur <= end:
                    windows[cur] = windows.get(cur, 0) + 1
                    cur += timedelta(days=1)
            peak = max(windows.values()) if windows else 0
            if peak > plan.max_parallel:
                findings.append(f"Parallel limit exceeded: peak {peak} > max_parallel {plan.max_parallel}.")
                score -= 10

        return max(0, score), findings

    def _validate_quality(self, plan: Plan) -> Tuple[int, List[str]]:
        findings: List[str] = []
        score = 20

        # Atomicity heuristic
        broad = []
        for task in plan.subtasks:
            words = task.title.split()
            if len(words) > 14 or " and " in task.title.lower():
                broad.append(task.id)
        if broad:
            findings.append(f"Potentially non-atomic tasks: {', '.join(broad[:6])}.")
            score -= min(8, len(broad))

        # Priority/criticality heuristic
        id_to_idx = {task.id: i for i, task in enumerate(plan.subtasks)}
        outdegree = [0] * len(plan.subtasks)
        indegree = [0] * len(plan.subtasks)
        for task in plan.subtasks:
            idx = id_to_idx[task.id]
            indegree[idx] = len(task.depends_on)
            for dep in task.depends_on:
                if dep in id_to_idx:
                    outdegree[id_to_idx[dep]] += 1

        for task in plan.subtasks:
            idx = id_to_idx[task.id]
            if indegree[idx] == 0 and outdegree[idx] > 0 and task.priority == "low":
                findings.append(f"{task.id} is on critical ingress path but marked low priority.")
                score -= 4
                break

        return max(0, score), findings

    @staticmethod
    def _extract_focus_terms(query: str) -> List[str]:
        stop = {
            "the",
            "a",
            "an",
            "for",
            "with",
            "and",
            "then",
            "into",
            "from",
            "that",
            "this",
            "plan",
            "build",
            "create",
            "make",
        }
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", query.lower())
        unique: List[str] = []
        for token in tokens:
            if token in stop:
                continue
            if token not in unique:
                unique.append(token)
        return unique[:8]


def _main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph planner agent.")
    parser.add_argument("query", help="User goal to decompose into subtasks.")
    parser.add_argument("--deadline", help="Hard deadline in YYYY-MM-DD.")
    parser.add_argument("--start-date", help="Schedule start date in YYYY-MM-DD.")
    parser.add_argument("--max-parallel", type=int, help="Maximum number of tasks to run in parallel.")
    parser.add_argument("--llm", action="store_true", help="Enable OpenAI-backed decomposition.")
    parser.add_argument("--llm-model", help="LLM model name.")
    parser.add_argument("--validate", action="store_true", help="Run plan validation and scoring.")
    parser.add_argument("--validation-threshold", type=int, default=80, help="Validation pass threshold.")
    parser.add_argument("--format", choices=["json", "pretty"], default="pretty")
    parser.add_argument(
        "--export-mermaid-prefix",
        help="Writes <prefix>-graph.mmd and <prefix>-gantt.mmd.",
    )
    args = parser.parse_args()

    planner = LangGraphPlanner(
        deadline=args.deadline,
        start_date=args.start_date,
        max_parallel=args.max_parallel,
        use_llm=args.llm,
        llm_model=args.llm_model,
    )
    try:
        plan = planner.plan(args.query)
    except RuntimeError as err:
        raise SystemExit(str(err))

    report = planner.validate_plan(plan, threshold=args.validation_threshold) if args.validate else None

    if args.export_mermaid_prefix:
        with open(f"{args.export_mermaid_prefix}-graph.mmd", "w", encoding="utf-8") as f:
            f.write(planner.to_mermaid_graph(plan))
        with open(f"{args.export_mermaid_prefix}-gantt.mmd", "w", encoding="utf-8") as f:
            f.write(planner.to_mermaid_gantt(plan))

    if args.format == "json":
        if report:
            print(
                json.dumps(
                    {"plan": asdict(plan), "validation": asdict(report)},
                    indent=2,
                )
            )
        else:
            print(json.dumps(asdict(plan), indent=2))
        return

    data = asdict(plan)
    print(f"Query: {data['query']}")
    print(f"Objective: {data['objective']}")
    print(f"Deadline: {data['deadline'] or 'None'}")
    print(f"Max parallel: {data['max_parallel'] or 'unbounded'}")
    print("Assumptions:")
    for item in data["assumptions"]:
        print(f"- {item}")
    print("Subtasks:")
    for task in data["subtasks"]:
        deps = ", ".join(task["depends_on"]) if task["depends_on"] else "None"
        print(
            f"- {task['id']} [{task['priority']}] {task['title']}\n"
            f"  group: {task['parallel_group']}\n"
            f"  depends_on: {deps}\n"
            f"  effort_days: {task['estimated_days']}\n"
            f"  schedule: {task['scheduled_start']} -> {task['scheduled_end']}\n"
            f"  success: {task['success_criteria']}"
        )

    if report:
        print("Validation:")
        print(f"- passed: {report.passed}")
        print(f"- score: {report.score}/{report.threshold}")
        print(
            "- breakdown: "
            f"structure={report.breakdown['structure']}, "
            f"coverage={report.breakdown['coverage']}, "
            f"feasibility={report.breakdown['feasibility']}, "
            f"quality={report.breakdown['quality']}"
        )
        if report.findings:
            print("- findings:")
            for finding in report.findings:
                print(f"  - {finding}")
        else:
            print("- findings: none")


if __name__ == "__main__":
    _main()
