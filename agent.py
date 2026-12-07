"""Route each turn and pass tool evidence between specialised agents."""

import json
from collections.abc import Callable
from typing import TypedDict

from langchain.agents import create_agent as create_tool_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from config import create_llm
from prompts import AGENT_PROMPTS, REFUSAL, ROUTER_PROMPT
from tools import (
    analyze_dynamics,
    analyze_examination,
    compare_examinations,
    detect_anomalies,
    get_biomarker_info,
)

AGENT_TOOLS = {
    "laboratory": [analyze_examination, detect_anomalies],
    "analyst": [analyze_dynamics, compare_examinations],
    "reference": [get_biomarker_info],
}
AGENT_NAMES = {
    "laboratory": "Лабораторный агент",
    "analyst": "Аналитический агент",
    "reference": "Справочный агент",
}


class Step(TypedDict):
    role: str
    task: str


class Evidence(TypedDict):
    tool: str
    result: str


class Contribution(TypedDict):
    role: str
    answer: str
    evidence: list[Evidence]


class Turn(TypedDict, total=False):
    request: str
    history: list[tuple[str, str]]
    plan: list[Step]
    contributions: list[Contribution]
    refused: bool
    answer: str


def parse_plan(content: str) -> tuple[list[Step], bool]:
    """Accept only known roles and a bounded, unambiguous handoff plan."""
    content = content.strip()
    if content.startswith("```json") and content.endswith("```"):
        content = content[len("```json"):-len("```")].strip()
    try:
        decision = json.loads(content)
        steps = decision["steps"]
        refused = decision["refused"]
        if not isinstance(steps, list) or type(refused) is not bool:
            raise ValueError
        roles = set()
        for step in steps:
            role, task = step["role"], step["task"]
            if role not in AGENT_TOOLS or role in roles:
                raise ValueError
            if not isinstance(task, str) or not task.strip():
                raise ValueError
            roles.add(role)
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Маршрутизатор вернул некорректный план.") from error
    return steps, refused


def chat_history(state: Turn) -> list:
    """Supply completed user turns and responses to the model."""
    return [
        message
        for request, answer in state.get("history", [])
        for message in (HumanMessage(content=request), AIMessage(content=answer))
    ]


def create_agent(llm=None, on_event: Callable[..., None] | None = None):
    model = create_llm() if llm is None else llm

    def notify(kind: str, **details):
        if on_event is not None:
            on_event(kind, **details)

    def route(state: Turn) -> Turn:
        response = model.invoke([
            SystemMessage(content=ROUTER_PROMPT),
            *chat_history(state),
            HumanMessage(content=state["request"]),
        ])
        plan, refused = parse_plan(response.text)
        return {"plan": plan, "refused": refused, "contributions": []}

    def next_step(state: Turn) -> str:
        index = len(state["contributions"])
        if index < len(state["plan"]):
            return state["plan"][index]["role"]
        return "summarize"

    def specialist(role: str):
        worker = create_tool_agent(
            model=model,
            tools=AGENT_TOOLS[role],
            system_prompt=AGENT_PROMPTS[role],
        )

        tool_names = {tool.name for tool in AGENT_TOOLS[role]}

        def work(state: Turn) -> Turn:
            previous = state["contributions"]
            task = state["plan"][len(previous)]["task"]
            source = previous[-1]["role"] if previous else "router"
            notify("handoff", source=source, target=role)
            context = {
                "task": task,
                "prior_evidence": [
                    {"role": item["role"], "tools": item["evidence"]}
                    for item in previous
                    if item["evidence"]
                ],
            }
            messages = [HumanMessage(content=json.dumps(context, ensure_ascii=False))]
            evidence = []
            answer = ""
            for update in worker.stream(
                {"messages": messages},
                config={"recursion_limit": 20},
                stream_mode="updates",
            ):
                for node in update.values():
                    for message in (node or {}).get("messages", []):
                        if isinstance(message, ToolMessage):
                            if message.name in tool_names and message.status == "success":
                                evidence.append({"tool": message.name, "result": str(message.content)})
                        elif isinstance(message, AIMessage):
                            if message.tool_calls:
                                for call in message.tool_calls:
                                    notify("tool", role=role, name=call["name"], arguments=call["args"])
                            else:
                                answer = message.text
            if not answer.strip():
                raise ValueError(f"{AGENT_NAMES[role]} не вернул ответ.")
            return {"contributions": [
                *previous, {"role": role, "answer": answer, "evidence": evidence},
            ]}

        return work

    def summarize(state: Turn) -> Turn:
        contributions = state["contributions"]
        sections = [item["answer"] for item in contributions]
        if len(sections) > 1:
            sections = [
                f"### {AGENT_NAMES[item['role']]}\n\n{item['answer']}"
                for item in contributions
            ]
        if state["refused"]:
            sections.append(REFUSAL)
        if not sections:
            sections.append("Уточните, какое исследование или показатель нужно разобрать.")
        return {"answer": "\n\n".join(sections)}

    graph = StateGraph(Turn)
    graph.add_node("router", route)
    graph.add_node("summarize", summarize)
    graph.add_edge(START, "router")
    graph.add_edge("summarize", END)

    destinations = [*AGENT_TOOLS, "summarize"]
    for role in AGENT_TOOLS:
        graph.add_node(role, specialist(role))
        graph.add_conditional_edges(role, next_step, destinations)
    graph.add_conditional_edges("router", next_step, destinations)
    return graph.compile()
