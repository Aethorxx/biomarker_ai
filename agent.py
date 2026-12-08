"""Route each turn and pass tool evidence between specialised agents."""

import json
from collections.abc import Callable
from typing import Literal, TypedDict

from gigachat.exceptions import BadRequestError, UnprocessableEntityError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from config import create_llm
from monitoring import MonitoringRequest, monitor_biomarker, render_monitoring
from overview import overview_tool, render_overview, tool_result
from prompts import AGENT_PROMPTS, FINAL_RESPONSE_PROMPT, REFUSAL, ROUTER_PROMPT, ROUTER_RETRY_PROMPT
from tools import (
    analyze_dynamics,
    analyze_examination,
    compare_examinations,
    detect_anomalies,
    find_examination,
    find_preceding_examination,
    get_biomarker_info,
)

AGENT_TOOLS = {
    "laboratory": [analyze_examination, detect_anomalies],
    "analyst": [analyze_dynamics, compare_examinations, monitor_biomarker],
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


class RouteStep(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Literal["laboratory", "analyst", "reference"]
    task: str = Field(min_length=1, description="Подзадача агента с нужными параметрами")


class RoutePlan(BaseModel):
    """План обработки всех частей текущего запроса."""

    model_config = ConfigDict(extra="forbid", strict=True)

    steps: list[RouteStep] = Field(max_length=3, description="Шаги в порядке выполнения")
    refused: bool = Field(description="Есть ли в запросе части вне компетенции")
    overview_examination: str = Field(
        default="", description="ID, дата или latest только для общего разбора исследования",
    )

    monitoring: MonitoringRequest | None = None

    @model_validator(mode="after")
    def check_unique_roles(self):
        if len({step.role for step in self.steps}) != len(self.steps):
            raise ValueError("Каждая роль может встретиться в плане один раз.")
        return self


class Evidence(TypedDict):
    tool: str
    result: str


class Contribution(TypedDict):
    role: str
    answer: str
    evidence: list[Evidence]


class Overview(TypedDict):
    exam_id: str
    previous_id: str | None


class Turn(TypedDict, total=False):
    request: str
    history: list[tuple[str, str]]
    plan: list[Step]
    contributions: list[Contribution]
    overview: Overview | None
    monitoring: dict[str, str] | None
    refused: bool
    answer: str


def parse_plan(content: str) -> RoutePlan:
    """Parse the text response used if structured output is unavailable."""
    content = content.strip()
    if content.startswith("```") and content.endswith("```"):
        _, _, content = content.partition("\n")
        content = content[:-3].strip()
    return RoutePlan.model_validate_json(content)


def plan_from_message(response: AIMessage) -> RoutePlan:
    if response.invalid_tool_calls:
        raise ValueError("Не удалось прочитать аргументы плана.")
    if response.tool_calls:
        (call,) = response.tool_calls
        if call["name"] != RoutePlan.__name__:
            raise ValueError("Получен неизвестный формат плана.")
        return RoutePlan.model_validate(call["args"])
    return parse_plan(response.text)


def build_steps(decision: RoutePlan) -> list[Step]:
    steps = [step.model_dump() for step in decision.steps]
    if not decision.overview_examination:
        return steps
    exam = find_examination(decision.overview_examination)
    if exam is None or decision.refused:
        return steps
    existing = {step["role"]: step for step in steps}
    exam_id = exam["id"]
    defaults = {
        "laboratory": (
            f"Проведи общий разбор исследования {exam_id}: количество измерений, "
            "отклонения с единицами и границами."
        ),
        "reference": "Дай справку по показателям с отклонениями из результатов лабораторного агента.",
    }
    preceding = find_preceding_examination(exam)
    if preceding is not None:
        defaults["analyst"] = (
            f"Сравни {preceding['id']} и {exam_id}. "
            "Объясни значимые изменения статусов показателей с отклонениями."
        )
    return [
        existing[role] if role in existing else {"role": role, "task": defaults[role]}
        for role in AGENT_TOOLS if role in existing or role in defaults
    ]


def chat_history(state: Turn) -> list:
    """Supply completed user turns and responses to the model."""
    return [
        message
        for request, answer in state.get("history", [])
        for message in (HumanMessage(content=request), AIMessage(content=answer))
    ]


def create_agent(llm=None, on_event: Callable[..., None] | None = None):
    model = create_llm() if llm is None else llm
    planner = model.bind_tools([RoutePlan], tool_choice=RoutePlan.__name__)

    def notify(kind: str, **details):
        if on_event is not None:
            on_event(kind, **details)

    def monitoring_plan(parameters: dict[str, str], refused: bool = False) -> Turn:
        request = MonitoringRequest.model_validate(parameters)
        plan: list[Step] = [
            {"role": "analyst", "task": "Построй хронологию и найди смену статусов"},
            {"role": "reference", "task": "Укажи референсный интервал показателя"},
        ]
        notify("route", roles=[step["role"] for step in plan], refused=refused)
        return {
            "plan": plan, "refused": refused, "contributions": [],
            "monitoring": request.model_dump(), "overview": None,
        }

    def route(state: Turn) -> Turn:
        if state.get("monitoring"):
            return monitoring_plan(state["monitoring"])
        dialog = [*chat_history(state), HumanMessage(content=state["request"])]
        try:
            response = planner.invoke([SystemMessage(content=ROUTER_PROMPT), *dialog])
            decision = plan_from_message(response)
        except (ValueError, BadRequestError, UnprocessableEntityError):
            response = model.invoke([SystemMessage(content=ROUTER_RETRY_PROMPT), *dialog])
            try:
                decision = parse_plan(response.text)
            except ValueError as error:
                raise ValueError(
                    "Не удалось составить план после двух попыток. "
                    "Повторите запрос или уточните, что нужно проверить."
                ) from error

        if decision.monitoring is not None and not decision.steps:
            return monitoring_plan(decision.monitoring.model_dump(), refused=decision.refused)

        plan = build_steps(decision)
        overview = None
        if decision.overview_examination and not decision.steps and not decision.refused:
            exam = find_examination(decision.overview_examination)
            if exam is not None:
                previous = find_preceding_examination(exam)
                overview = {"exam_id": exam["id"], "previous_id": previous["id"] if previous else None}
        notify("route", roles=[step["role"] for step in plan], refused=decision.refused)
        return {
            "plan": plan, "refused": decision.refused, "contributions": [],
            "overview": overview, "monitoring": None,
        }

    def next_step(state: Turn) -> str:
        index = len(state["contributions"])
        if index < len(state["plan"]):
            return state["plan"][index]["role"]
        return "summarize"

    def specialist(role: str):
        tools = {tool.name: tool for tool in AGENT_TOOLS[role]}
        worker = model.bind_tools(list(tools.values()))

        def work(state: Turn) -> Turn:
            previous = state["contributions"]
            task = state["plan"][len(previous)]["task"]
            source = previous[-1]["role"] if previous else "router"
            notify("handoff", source=source, target=role)
            overview = state.get("overview")
            monitoring = state.get("monitoring")
            if overview or monitoring:
                if overview:
                    request = overview_tool(role, overview["exam_id"], overview["previous_id"], previous)
                elif role == "analyst":
                    request = monitor_biomarker, monitoring
                else:
                    analysis = tool_result(previous, monitor_biomarker)
                    request = (
                        (get_biomarker_info, {"biomarker_key": analysis["key"]})
                        if "key" in analysis else None
                    )
                evidence = []
                if request:
                    tool, arguments = request
                    notify("tool", role=role, name=tool.name, arguments=arguments)
                    result = tool.invoke(arguments)
                    evidence = [{"tool": tool.name, "result": json.dumps(result, ensure_ascii=False)}]
                return {"contributions": [*previous, {"role": role, "answer": "", "evidence": evidence}]}

            context = {
                "task": task,
                "prior_evidence": [
                    {"role": item["role"], "tools": item["evidence"]}
                    for item in previous
                    if item["evidence"]
                ],
            }
            messages = [
                SystemMessage(content=AGENT_PROMPTS[role]),
                HumanMessage(content=json.dumps(context, ensure_ascii=False)),
            ]
            evidence = []
            seen_calls = set()
            answer = ""
            for _ in range(3):
                previous_count = len(evidence)
                response = worker.invoke(messages)
                if not response.tool_calls and not response.invalid_tool_calls and response.text.strip():
                    answer = response.text
                    break

                results = []
                messages.append(response)
                for call in response.tool_calls:
                    name = call["name"]
                    tool = tools.get(name)
                    if tool is None:
                        results.append(ToolMessage(
                            "Инструмент недоступен этой роли.", tool_call_id=call["id"], name=name,
                        ))
                        continue
                    try:
                        arguments = tool.get_input_schema().model_validate(call["args"]).model_dump()
                    except ValidationError:
                        results.append(ToolMessage(
                            "Аргументы инструмента некорректны.", tool_call_id=call["id"], name=name,
                        ))
                        continue
                    signature = (name, json.dumps(arguments, sort_keys=True))
                    if signature in seen_calls:
                        results.append(ToolMessage(
                            "Результат этого вызова уже есть в истории.",
                            tool_call_id=call["id"], name=name,
                        ))
                        continue
                    seen_calls.add(signature)
                    notify("tool", role=role, name=name, arguments=call["args"])
                    result = tool.invoke({**call, "type": "tool_call"})
                    results.append(result)
                    evidence.append({"tool": name, "result": str(result.content)})

                messages.extend(results)
                if len(evidence) == previous_count:
                    break

            if not answer:
                # Compose from trusted tool evidence without exposing tools in the final call.
                final = model.invoke([
                    SystemMessage(content=AGENT_PROMPTS[role] + FINAL_RESPONSE_PROMPT),
                    HumanMessage(content=json.dumps(
                        {**context, "tool_results": evidence}, ensure_ascii=False,
                    )),
                ])
                answer = final.text.strip() or "Не удалось сформировать ответ по этой части запроса."
            return {"contributions": [
                *previous, {"role": role, "answer": answer, "evidence": evidence},
            ]}

        return work

    def summarize(state: Turn) -> Turn:
        contributions = state["contributions"]
        if state.get("overview"):
            return {"answer": render_overview(contributions)}
        if state.get("monitoring"):
            answer = render_monitoring(state["monitoring"], contributions)
            if state["refused"]:
                answer += "\n\n" + REFUSAL
            return {"answer": answer}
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
