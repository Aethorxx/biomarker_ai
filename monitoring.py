"""Monitor a series of measurements and format the verified results."""

from datetime import date
from itertools import pairwise

from langchain.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from overview import STATUS, interval, number, tool_result
from tools import BIOMARKERS, biomarker_history, get_biomarker_info


class MonitoringRequest(BaseModel):
    """Показатель и необязательные границы периода наблюдения."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    biomarker_key: str = Field(min_length=1, description="Английский ключ показателя")
    start_date: str = Field(default="", description="Начало периода в формате YYYY-MM-DD")
    end_date: str = Field(default="", description="Конец периода в формате YYYY-MM-DD")


@tool
def monitor_biomarker(biomarker_key: str, start_date: str = "", end_date: str = "") -> dict:
    """Track changes of reference status between observed measurements within a date range."""
    key = biomarker_key.strip().lower()
    if key not in BIOMARKERS:
        return {"error": "Биомаркер не найден. Укажите известный показатель."}

    for boundary in (start_date, end_date):
        if not boundary:
            continue
        try:
            if date.fromisoformat(boundary).isoformat() != boundary:
                raise ValueError
        except ValueError:
            return {"error": "Введите дату в формате ГГГГ-ММ-ДД, например 2026-09-20."}
    if start_date and end_date and start_date > end_date:
        return {"error": "Начало периода должно быть раньше окончания или совпадать с ним."}

    history = [
        item for item in biomarker_history(key)
        if (not start_date or item["date"] >= start_date)
        and (not end_date or item["date"] <= end_date)
    ]
    if not history:
        return {"error": "За выбранный период измерений нет."}

    start, end = history[0]["value"], history[-1]["value"]
    return {
        "key": key,
        "name": BIOMARKERS[key]["name"],
        "unit": BIOMARKERS[key]["unit"],
        "history": history,
        "change": round(end - start, 2) if len(history) > 1 else None,
        "percent": round((end - start) / start * 100, 2) if len(history) > 1 and start else None,
        "transitions": [
            {
                "date": current["date"],
                "examination_id": current["examination_id"],
                "from_status": previous["status"],
                "to_status": current["status"],
            }
            for previous, current in pairwise(history)
            if previous["status"] != current["status"]
        ],
    }


def render_monitoring(request, contributions):
    result = tool_result(contributions, monitor_biomarker)
    if "error" in result:
        return result["error"]
    if not result:
        return "Не удалось получить хронологию показателя."

    history = result["history"]
    reference = tool_result(contributions, get_biomarker_info)
    period = history[0]["date"]
    if len(history) > 1:
        period += f" — {history[-1]['date']}"
    sections = [
        f"**Мониторинг — {result['name']}, {result['unit']}**",
        f"Период измерений **{period}**. Замеров: **{len(history)}**.",
    ]
    if request["start_date"] or request["end_date"]:
        sections.append(
            f"Фильтр дат: {request['start_date'] or 'с начала наблюдений'} — "
            f"{request['end_date'] or 'до конца наблюдений'}."
        )
    if reference and "error" not in reference:
        sections.append(f"Учебный референсный интервал: **{interval(reference)} {result['unit']}**.")

    if result["change"] is None:
        sections.append("Одного измерения недостаточно, чтобы посчитать изменение.")
    else:
        delta = number(result["change"])
        if result["change"] > 0:
            delta = f"+{delta}"
        relative = f" ({number(result['percent'])} %)" if result["percent"] is not None else ""
        sections.append(
            f"Первое и последнее значения: **{number(history[0]['value'])} → "
            f"{number(history[-1]['value'])}**. Изменение **{delta} {result['unit']}{relative}**."
        )

    table = [
        "| Дата | Исследование | Значение | Статус |",
        "| --- | --- | ---: | --- |",
    ]
    for item in history:
        status = STATUS[item["status"]]
        table.append(f"| {item['date']} | {item['examination_id']} | {number(item['value'])} | {status} |")
    sections.append("\n".join(table))

    events = []
    if history[0]["status"] != "within_reference":
        status = STATUS[history[0]["status"]]
        events.append(f"- На первом замере в периоде показатель уже был {status}.")
    for item in result["transitions"]:
        before = STATUS[item["from_status"]]
        after = STATUS[item["to_status"]]
        events.append(f"- **{item['date']} ({item['examination_id']})** — {before} → {after}.")
    if len(history) > 1 and not result["transitions"]:
        events.append("- Между замерами в выбранном периоде статус не менялся.")
    if events:
        sections.append("### Переходы между статусами\n\n" + "\n".join(events))
    sections.append("Даты относятся к фактическим замерам учебного набора.")
    return "\n\n".join(sections)
