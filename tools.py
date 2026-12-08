import json
from pathlib import Path

from langchain.tools import tool

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_json(filename: str) -> dict:
    """Load data from a local JSON file."""
    with (DATA_DIR / filename).open(encoding="utf-8") as file:
        return json.load(file)


BIOMARKERS = load_json("biomarkers.json")
EXAMINATIONS = load_json("lab_results.json")["examinations"]


def find_examination(identifier: str) -> dict | None:
    """Find an examination by ID, date or relative position."""
    if identifier in {"latest", "previous"}:
        ordered = sorted(EXAMINATIONS, key=lambda exam: exam["date"], reverse=True)
        index = 0 if identifier == "latest" else 1
        return ordered[index] if index < len(ordered) else None

    return next(
        (
            exam for exam in EXAMINATIONS
            if identifier in (exam["id"], exam["date"])
        ),
        None,
    )


def find_preceding_examination(exam: dict) -> dict | None:
    return max(
        (item for item in EXAMINATIONS if item["date"] < exam["date"]),
        key=lambda item: item["date"],
        default=None,
    )


def get_status(value: float, biomarker: dict) -> str:
    """Determine the measurement status."""
    lower = biomarker["reference_min"]
    upper = biomarker["reference_max"]

    if lower is not None and value < lower:
        return "below_reference"

    if upper is not None and value > upper:
        return "above_reference"

    return "within_reference"


@tool
def analyze_examination(examination_id: str = "latest") -> dict:
    """Analyze all biomarkers in an examination by ID, date or latest."""
    exam = find_examination(examination_id)

    if exam is None:
        return {"error": "Исследование не найдено"}

    results = []

    for key, value in exam["results"].items():
        biomarker = BIOMARKERS[key]

        results.append({
            "key": key,
            "name": biomarker["name"],
            "value": value,
            "unit": biomarker["unit"],
            "reference_min": biomarker["reference_min"],
            "reference_max": biomarker["reference_max"],
            "status": get_status(value, biomarker),
        })

    anomalies = sum(
        item["status"] != "within_reference"
        for item in results
    )

    return {
        "examination_id": exam["id"],
        "date": exam["date"],
        "total_biomarkers": len(results),
        "anomalies_count": anomalies,
        "results": results,
    }


@tool
def detect_anomalies(examination_id: str = "latest") -> dict:
    """Find biomarkers outside reference ranges by ID, date or latest."""
    analysis = analyze_examination.invoke({
        "examination_id": examination_id,
    })

    if "error" in analysis:
        return analysis

    anomalies = [
        item for item in analysis["results"]
        if item["status"] != "within_reference"
    ]

    return {
        "examination_id": analysis["examination_id"],
        "date": analysis["date"],
        "anomalies_count": len(anomalies),
        "anomalies": anomalies,
    }


def biomarker_history(key: str) -> list[dict]:
    biomarker = BIOMARKERS[key]
    return [
        {
            "date": exam["date"],
            "examination_id": exam["id"],
            "value": exam["results"][key],
            "status": get_status(exam["results"][key], biomarker),
        }
        for exam in sorted(EXAMINATIONS, key=lambda item: item["date"])
        if key in exam["results"]
    ]


@tool
def analyze_dynamics(biomarker_key: str) -> dict:
    """Analyze biomarker history using its English key, e.g. ferritin."""
    key = biomarker_key.strip().lower()

    if key not in BIOMARKERS:
        return {"error": "Биомаркер не найден"}

    biomarker = BIOMARKERS[key]
    history = [
        {"date": item["date"], "value": item["value"], "status": item["status"]}
        for item in biomarker_history(key)
    ]

    if len(history) < 2:
        return {"error": "Недостаточно данных для анализа динамики"}

    first = history[0]["value"]
    last = history[-1]["value"]
    change = last - first

    return {
        "name": biomarker["name"],
        "unit": biomarker["unit"],
        "history": history,
        "absolute_change": round(change, 2),
        "percentage_change": (
            round(change / first * 100, 2)
            if first != 0 else None
        ),
        "trend": (
            "increasing" if change > 0
            else "decreasing" if change < 0
            else "stable"
        ),
    }


@tool
def compare_examinations(first_id: str, second_id: str) -> dict:
    """Compare examinations by ID, date, 'latest' or 'previous' (second latest)."""
    first = find_examination(first_id)
    second = find_examination(second_id)

    if first is None or second is None:
        return {"error": "Одно или оба исследования не найдены"}

    comparison = []

    for key, first_value in first["results"].items():
        if key not in second["results"]:
            continue

        second_value = second["results"][key]
        biomarker = BIOMARKERS[key]
        change = second_value - first_value

        comparison.append({
            "key": key,
            "name": biomarker["name"],
            "unit": biomarker["unit"],
            "first_value": first_value,
            "second_value": second_value,
            "absolute_change": round(change, 2),
            "percentage_change": (
                round(change / first_value * 100, 2)
                if first_value != 0 else None
            ),
            "first_status": get_status(first_value, biomarker),
            "second_status": get_status(second_value, biomarker),
        })

    return {
        "first_examination": first["id"],
        "first_date": first["date"],
        "second_examination": second["id"],
        "second_date": second["date"],
        "comparison": comparison,
    }


@tool
def get_biomarker_info(biomarker_key: str = "", biomarker_keys: list[str] | None = None) -> dict:
    """Get units and ranges by one English key or by a list of English keys in a single call."""
    if biomarker_keys is not None:
        if biomarker_key or not biomarker_keys:
            return {"error": "Укажите один ключ или один непустой список ключей"}
        keys = dict.fromkeys(key.strip().lower() for key in biomarker_keys)
        return {
            "biomarkers": [{"key": key, **BIOMARKERS[key]} for key in keys if key in BIOMARKERS],
            "unknown_keys": [key for key in keys if key not in BIOMARKERS],
        }

    key = biomarker_key.strip().lower()
    if key not in BIOMARKERS:
        return {"error": "Биомаркер не найден"}
    return {"key": key, **BIOMARKERS[key]}


TOOLS = [
    analyze_examination,
    detect_anomalies,
    analyze_dynamics,
    compare_examinations,
    get_biomarker_info,
]
