import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from agent import RoutePlan, create_agent
from monitoring import monitor_biomarker


class ScriptedModel(FakeMessagesListChatModel):
    seen: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def test_ferritin_exit_observed_at_last_exam():
    result = monitor_biomarker.invoke({"biomarker_key": "ferritin"})
    assert [item["value"] for item in result["history"]] == [95, 62, 34, 18]
    assert result["change"] == -77
    assert result["percent"] == -81.05
    assert result["transitions"] == [{
        "date": "2026-11-20", "examination_id": "EX004",
        "from_status": "within_reference", "to_status": "below_reference",
    }]


def test_crp_period_filters_and_detects_return():
    result = monitor_biomarker.invoke({
        "biomarker_key": "crp", "start_date": "2026-09-20", "end_date": "2026-11-20",
    })
    assert [item["value"] for item in result["history"]] == [8.6, 3.2]
    assert result["transitions"] == [{
        "date": "2026-11-20", "examination_id": "EX004",
        "from_status": "above_reference", "to_status": "within_reference",
    }]


@pytest.mark.parametrize(("inputs", "message"), [
    ({"biomarker_key": "unknown"}, "Биомаркер не найден"),
    ({"start_date": "2026-02-30"}, "Введите дату"),
    ({"start_date": "2026-11-20", "end_date": "2026-09-20"}, "Начало периода"),
    ({"start_date": "2027-01-01"}, "измерений нет"),
])
def test_monitoring_reports_invalid_or_empty_period(inputs, message):
    result = monitor_biomarker.invoke({"biomarker_key": "ferritin", **inputs})
    assert message in result["error"]


def test_direct_monitoring_uses_two_roles_without_model_calls():
    model = ScriptedModel(responses=[])
    graph = create_agent(model)
    result = graph.invoke({
        "request": "/monitor ferritin 2026-11-20",
        "monitoring": {"biomarker_key": "ferritin", "start_date": "2026-11-20"},
    })
    assert not model.seen
    assert [item["role"] for item in result["contributions"]] == ["analyst", "reference"]
    assert "Одного измерения недостаточно" in result["answer"]
    assert "уже был ниже интервала" in result["answer"]
    assert "30–300 мкг/л" in result["answer"]


def test_router_hands_monitoring_to_the_same_verified_workflow():
    model = ScriptedModel(responses=[AIMessage(content="", tool_calls=[{
        "name": RoutePlan.__name__, "id": "route",
        "args": {
            "steps": [], "refused": False,
            "monitoring": {"biomarker_key": "crp", "start_date": "2026-09-01"},
        },
    }])])
    result = create_agent(model).invoke({"request": "Когда СРБ вернулся в интервал после 1 сентября?"})
    assert len(model.seen) == 1
    answer = result["answer"]
    assert "выше интервала → в интервале" in answer
    assert "2026-11-20" in answer
    assert answer.index("### Смена статуса") < answer.index("### Замеры по датам")
