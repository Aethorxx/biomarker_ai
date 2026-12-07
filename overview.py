"""Build the standard overview from local tool results."""

import json

from tools import analyze_examination, compare_examinations, get_biomarker_info


STATUS = {
    "below_reference": "ниже интервала",
    "above_reference": "выше интервала",
    "within_reference": "в интервале",
}


def tool_result(contributions, tool):
    for contribution in contributions:
        for record in contribution["evidence"]:
            if record["tool"] == tool.name:
                return json.loads(record["result"])
    return {}


def relevant_rows(analysis, comparison):
    changes_by_key = {item["key"]: item for item in comparison.get("comparison", [])}
    for item in analysis.get("results", []):
        change = changes_by_key.get(item["key"])
        was_outside = change and change["first_status"] != "within_reference"
        if item["status"] != "within_reference" or was_outside:
            yield item, change


def overview_tool(role, exam_id, previous_id, contributions):
    if role == "laboratory":
        return analyze_examination, {"examination_id": exam_id}
    if role == "analyst":
        return compare_examinations, {"first_id": previous_id, "second_id": exam_id}

    analysis = tool_result(contributions, analyze_examination)
    comparison = tool_result(contributions, compare_examinations)
    keys = [item["key"] for item, _ in relevant_rows(analysis, comparison)]
    if not keys:
        return None
    return get_biomarker_info, {"biomarker_keys": keys}


def number(value):
    return str(value).replace(".", ",").replace("-", "−")


def interval(reference):
    low = reference["reference_min"]
    high = reference["reference_max"]
    if low is not None and high is not None:
        return f"{number(low)}–{number(high)}"
    if low is not None:
        return f"≥ {number(low)}"
    if high is not None:
        return f"≤ {number(high)}"
    return "—"


def render_overview(contributions):
    analysis = tool_result(contributions, analyze_examination)
    if "examination_id" not in analysis:
        return analysis.get("error", "Не удалось получить результаты исследования.")
    comparison = tool_result(contributions, compare_examinations)
    references = {
        item["key"]: item
        for item in tool_result(contributions, get_biomarker_info).get("biomarkers", [])
    }
    exam = analysis["examination_id"]
    sections = [
        f"**Исследование {exam} от {analysis['date']}**",
        f"За пределами учебных референсных интервалов "
        f"**{analysis['anomalies_count']} из {analysis['total_biomarkers']}** показателей.",
    ]
    if "first_examination" in comparison:
        sections.append(
            f"Сравнение с **{comparison['first_examination']}** от {comparison['first_date']}. "
            "В таблице показаны текущие отклонения и показатели, вернувшиеся в интервал."
        )
    else:
        sections.append(comparison.get("error", "Предыдущего исследования для сравнения нет."))

    rows = list(relevant_rows(analysis, comparison))
    if rows:
        table = [
            "| Показатель | Ранее | Сейчас | Изменение | Референс | Статус сейчас |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for item, change in rows:
            previous = number(change["first_value"]) if change else "—"
            delta = "—"
            if change:
                value = change["absolute_change"]
                delta = f"+{number(value)}" if value > 0 else number(value)
            reference = references.get(item["key"], item)
            table.append(
                f"| {item['name']}, {item['unit']} | {previous} | {number(item['value'])} | "
                f"{delta} | {interval(reference)} | {STATUS[item['status']]} |"
            )
        sections.append("\n".join(table))
    sections.append("Источник значений и интервалов — демонстрационный набор BioMarker AI.")
    return "\n\n".join(sections)
