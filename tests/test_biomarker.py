import json
import sqlite3
from contextlib import closing

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from agent import RoutePlan, create_agent, parse_plan
from prompts import REFUSAL
from storage import SessionStore
from tools import (
    analyze_dynamics,
    analyze_examination,
    compare_examinations,
    detect_anomalies,
    get_biomarker_info,
)


class ScriptedModel(FakeMessagesListChatModel):
    seen: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def plan_fields(*roles, refused=False):
    return {
        "steps": [{"role": role, "task": f"Задача {role}"} for role in roles],
        "refused": refused,
    }


def plan(*roles, refused=False):
    return tool_call(RoutePlan.__name__, **plan_fields(*roles, refused=refused))


def tool_call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": name}])


def test_laboratory_tools():
    examination = analyze_examination.invoke({"examination_id": "2026-11-20"})
    assert examination["examination_id"] == "EX004"
    assert examination["total_biomarkers"] == 12
    anomalies = detect_anomalies.invoke({})
    assert anomalies["anomalies_count"] == 5
    assert {item["key"] for item in anomalies["anomalies"]} == {
        "hemoglobin", "erythrocytes", "glucose", "cholesterol", "ferritin",
    }
    assert "error" in analyze_examination.invoke({"examination_id": "EX999"})


def test_analyst_and_reference_tools():
    trend = analyze_dynamics.invoke({"biomarker_key": "ferritin"})
    assert [item["value"] for item in trend["history"]] == [95, 62, 34, 18]
    assert trend["percentage_change"] == -81.05
    comparison = compare_examinations.invoke({"first_id": "previous", "second_id": "latest"})
    assert (comparison["first_examination"], comparison["second_examination"]) == ("EX003", "EX004")
    assert len(comparison["comparison"]) == 12
    assert get_biomarker_info.invoke({"biomarker_key": " Ferritin "})["unit"] == "мкг/л"
    assert "error" in get_biomarker_info.invoke({"biomarker_key": "unknown"})


def test_three_agents_receive_prior_tool_results():
    model = ScriptedModel(responses=[
        plan("laboratory", "analyst", "reference"),
        tool_call("detect_anomalies"), AIMessage(content="Пять отклонений."),
        tool_call("compare_examinations", first_id="previous", second_id="latest"),
        AIMessage(content="Сравнены EX003 и EX004."),
        tool_call("get_biomarker_info", biomarker_key="ferritin"),
        AIMessage(content="Справка о ферритине."),
    ])
    events = []
    graph = create_agent(model, on_event=lambda kind, **event: events.append((kind, event)))
    result = graph.invoke({"request": "Найди отклонения, сравни и дай справку"})
    assert [event["target"] for kind, event in events if kind == "handoff"] == [
        "laboratory", "analyst", "reference",
    ]
    assert [event["name"] for kind, event in events if kind == "tool"] == [
        "detect_anomalies", "compare_examinations", "get_biomarker_info",
    ]
    analyst_context = json.loads(model.seen[3][-1].text)
    upstream = analyst_context["prior_evidence"]
    assert upstream[0]["role"] == "laboratory"
    assert "anomalies_count" in upstream[0]["tools"][0]["result"]
    assert "Пять отклонений." not in model.seen[3][-1].text
    assert "EX003" in model.seen[5][-1].text
    assert "ferritin" in model.seen[5][-1].text
    assert "Справка о ферритине." in result["answer"]


@pytest.mark.parametrize(("refused", "expected"), [
    (True, REFUSAL),
    (False, "Уточните, какое исследование или показатель нужно разобрать."),
])
def test_empty_plan(refused, expected):
    graph = create_agent(ScriptedModel(responses=[plan(refused=refused)]))
    result = graph.invoke({"request": "Тест"})
    assert result["answer"] == expected
    assert result["contributions"] == []


def test_mixed_request_executes_only_in_scope_step():
    model = ScriptedModel(responses=[
        plan("analyst", refused=True),
        tool_call("analyze_dynamics", biomarker_key="ferritin"),
        AIMessage(content="Ферритин снизился на 81,05 %."),
    ])
    result = create_agent(model).invoke({"request": "Динамика ферритина и ремонт машины"})
    assert result["answer"] == f"Ферритин снизился на 81,05 %.\n\n{REFUSAL}"
    assert len(result["contributions"]) == 1


@pytest.mark.parametrize("decision", [
    "invalid", json.dumps(plan_fields("unknown")), json.dumps(plan_fields("analyst", "analyst")),
])
def test_invalid_plan(decision):
    with pytest.raises(ValueError):
        parse_plan(decision)


def test_sqlite_restart_and_follow_up(tmp_path):
    db = tmp_path / "test.sqlite3"
    with closing(sqlite3.connect(db)) as connection:
        store = SessionStore(connection)
        session_id = store.resume()
        store.save(session_id, 0, {
            "request": "Покажи ферритин", "answer": "Ферритин из EX004",
            "plan": [], "contributions": [],
        })
        with pytest.raises(ValueError, match="Сеанс изменился"):
            store.save(session_id, 0, {"request": "Прошлый контекст", "answer": "Ответ"})

    with closing(sqlite3.connect(db)) as connection:
        store = SessionStore(connection)
        assert store.resume() == session_id
        history = store.history(session_id)
        assert history == [("Покажи ферритин", "Ферритин из EX004")]
        model = ScriptedModel(responses=[
            plan("analyst"),
            tool_call("analyze_dynamics", biomarker_key="ferritin"),
            AIMessage(content="Динамика ферритина."),
        ])
        result = create_agent(model).invoke({"request": "А его динамика?", "history": history})
        assert model.seen[0][1].text == "Покажи ферритин"
        assert model.seen[0][2].text == "Ферритин из EX004"
        assert len(model.seen[1]) == 2
        assert json.loads(model.seen[1][-1].text)["task"] == "Задача analyst"
        assert result["answer"] == "Динамика ферритина."
        assert store.history(store.start()) == []
        assert store.resume(session_id) == session_id


def test_unavailable_tool_is_not_passed_to_next_agent():
    model = ScriptedModel(responses=[
        plan("laboratory", "reference"),
        tool_call("get_biomarker_info", biomarker_key="ferritin"),
        AIMessage(content="Инструмент недоступен."),
        tool_call("get_biomarker_info", biomarker_key="ferritin"),
        AIMessage(content="Справка о ферритине."),
    ])
    result = create_agent(model).invoke({"request": "Проверь исследование и дай справку"})
    assert result["contributions"][0]["evidence"] == []
    assert json.loads(model.seen[3][-1].text)["prior_evidence"] == []
    assert result["contributions"][1]["evidence"][0]["tool"] == "get_biomarker_info"


@pytest.mark.parametrize(("role", "tool", "arguments"), [
    ("laboratory", "detect_anomalies", {}),
    ("analyst", "analyze_dynamics", {"biomarker_key": "ferritin"}),
    ("reference", "get_biomarker_info", {"biomarker_key": "ferritin"}),
])
def test_structured_single_role(role, tool, arguments):
    model = ScriptedModel(responses=[
        plan(role), tool_call(tool, **arguments), AIMessage(content="Готово."),
    ])
    events = []
    graph = create_agent(model, on_event=lambda kind, **event: events.append((kind, event)))
    result = graph.invoke({"request": "Проверь данные"})
    assert events[0] == ("route", {"roles": [role], "refused": False})
    assert result["contributions"][0]["evidence"][0]["tool"] == tool


def test_retries_invalid_plan_with_plain_json():
    model = ScriptedModel(responses=[
        AIMessage(content="Готовый план: аналитик"),
        AIMessage(content="```json\n" + json.dumps(plan_fields("analyst")) + "\n```"),
        tool_call("analyze_dynamics", biomarker_key="ferritin"),
        AIMessage(content="Готово."),
    ])
    result = create_agent(model).invoke({"request": "Как менялся ферритин?"})
    assert [step["role"] for step in result["plan"]] == ["analyst"]
    assert model.seen[0][-1] == model.seen[1][-1]


def test_two_bad_plans_do_not_start_a_specialist():
    model = ScriptedModel(responses=[plan("unknown"), AIMessage(content="Не JSON")])
    events = []
    graph = create_agent(model, on_event=lambda kind, **event: events.append((kind, event)))
    with pytest.raises(ValueError, match="после двух попыток"):
        graph.invoke({"request": "Как менялся ферритин?"})
    assert not events

def test_overview_builds_one_table_from_all_three_roles():
    model = ScriptedModel(responses=[
        tool_call(RoutePlan.__name__, steps=[], refused=False, overview_examination="latest"),
    ])
    result = create_agent(model).invoke({"request": "Что видно по последним анализам?"})
    assert [step["role"] for step in result["plan"]] == ["laboratory", "analyst", "reference"]
    assert "EX003" in result["plan"][1]["task"]
    analysis, comparison, reference = (item["evidence"][0] for item in result["contributions"])
    assert [record["tool"] for record in (analysis, comparison, reference)] == [
        "analyze_examination", "compare_examinations", "get_biomarker_info",
    ]
    assert len(model.seen) == 1
    assert "**5 из 12**" in result["answer"]
    assert "| Ферритин, мкг/л | 34 | 18 | −16 | 30–300 | ниже интервала |" in result["answer"]
    assert "≤ 5,2" in result["answer"]
    assert "| АЛТ, Ед/л | 48 | 38 | −10 | ≤ 41 | в интервале |" in result["answer"]
    assert result["answer"].count("| Показатель |") == 1


def test_overview_of_first_exam_has_no_historical_comparison():
    model = ScriptedModel(responses=[
        tool_call(RoutePlan.__name__, steps=[], refused=False, overview_examination="EX001"),
    ])
    result = create_agent(model).invoke({"request": "Посмотри исследование EX001"})
    assert [step["role"] for step in result["plan"]] == ["laboratory", "reference"]
    assert "Предыдущего исследования для сравнения нет." in result["answer"]
    assert "**0 из 12**" in result["answer"]
    assert result["contributions"][1]["evidence"] == []


def test_repeat_tool_call_ends_specialist_without_aborting_next_agent():
    model = ScriptedModel(responses=[
        plan("laboratory", "reference"),
        tool_call("detect_anomalies"),
        tool_call("detect_anomalies", examination_id="latest"),
        AIMessage(content="По результатам анализа пять отклонений."),
        tool_call("get_biomarker_info", biomarker_key="ferritin"),
        AIMessage(content="Справка получена."),
    ])
    events = []
    result = create_agent(model, on_event=lambda kind, **event: events.append((kind, event))).invoke(
        {"request": "Найди отклонения и дай справку по ферритину"},
    )
    assert [event["name"] for kind, event in events if kind == "tool"] == [
        "detect_anomalies", "get_biomarker_info",
    ]
    assert "anomalies_count" in model.seen[3][-1].text
    assert "пять отклонений" in result["answer"]
    assert "Справка получена." in result["answer"]


def test_distinct_tool_calls_are_also_bounded():
    model = ScriptedModel(responses=[
        plan("analyst"),
        tool_call("analyze_dynamics", biomarker_key="ferritin"),
        tool_call("analyze_dynamics", biomarker_key="hemoglobin"),
        tool_call("analyze_dynamics", biomarker_key="glucose"),
        AIMessage(content="Готова сводка."),
    ])
    result = create_agent(model).invoke({"request": "Покажи динамику трёх показателей"})
    assert len(result["contributions"][0]["evidence"]) == 3
    assert len(model.seen) == 5
    assert result["answer"] == "Готова сводка."
