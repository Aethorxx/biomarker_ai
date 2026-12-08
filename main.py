import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.styles import Style
from rich import box
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from agent import AGENT_NAMES, create_agent
from storage import SessionStore


console = Console(theme=Theme({
    "trend.accent": "bright_magenta",
    "trend.signal": "yellow",
    "trend.heading": "bold bright_magenta",
    "markdown.h3": "bold bright_magenta",
    "markdown.strong": "bold yellow",
    "markdown.table.border": "magenta",
    "markdown.table.header": "yellow",
    "status.spinner": "bright_magenta",
}))
DATABASE = Path(__file__).with_name("sessions.sqlite3")

COMMANDS = {
    "/monitor": "Мониторинг показателя. Пример: /monitor ferritin 2026-07-01 2026-11-30",
    "/help": "Список доступных команд",
    "/clear": "Начать новый диалог",
    "/exit": "Завершение работы",
}


def show_header(session_id: str):
    """Display application header."""
    console.print(Panel(
        Group(
            Text("Динамика показателей по учебным исследованиям"),
            Text.assemble(("/monitor ferritin", "trend.signal"), "   Хронология ферритина"),
            Text.assemble(("/help", "trend.signal"), "   Команды    ", ("/exit", "trend.signal"), "   Выход"),
        ),
        title="BioMarker AI · Динамика",
        title_align="left",
        subtitle=f"Сеанс {session_id}",
        subtitle_align="right",
        box=box.ROUNDED,
        border_style="trend.accent",
        padding=(1, 2),
    ))


def show_help():
    """Display available CLI commands."""
    table = Table(
        title="Команды динамики",
        box=box.SIMPLE,
        header_style="trend.heading",
    )

    table.add_column("Команда", style="trend.signal")
    table.add_column("Описание")

    for command, description in COMMANDS.items():
        table.add_row(command, description)

    console.print(table)
    console.print(
        "[dim]↑ / ↓ — история запросов | Tab — автодополнение[/dim]"
    )


def show_agent_event(kind: str, **details):
    if kind == "route" and details["roles"]:
        route = " → ".join(AGENT_NAMES[role] for role in details["roles"])
        console.print(f"План · {route}", style="trend.accent", markup=False)
    elif kind == "handoff":
        source = AGENT_NAMES.get(details["source"], "Маршрутизатор")
        target = AGENT_NAMES[details["target"]]
        console.print(f"{source} → {target}", style="trend.accent", markup=False)
    elif kind == "tool":
        agent = AGENT_NAMES[details["role"]]
        arguments = json.dumps(details["arguments"], ensure_ascii=False)
        console.print(f"{agent} · {details['name']} {arguments}", style="trend.signal", markup=False)


def run_dialog(store: SessionStore, session_id: str):
    agent = create_agent(on_event=show_agent_event)

    session = PromptSession(
        history=InMemoryHistory(),
        completer=WordCompleter(
            list(COMMANDS),
            ignore_case=True,
        ),
        style=Style.from_dict({
            "prompt": "#ff78d1 bold",
        }),
    )

    console.clear()
    show_header(session_id)

    while True:
        try:
            user_input = session.prompt(
                [("class:prompt", "Динамика › ")]
            ).strip()

            if not user_input:
                continue

            command = user_input.lower()

            if command in {"/exit", "выход", "exit", "quit"}:
                break

            if command == "/help":
                show_help()
                continue

            if command == "/clear":
                session_id = store.start()
                console.clear()
                show_header(session_id)
                console.print("Создан новый диалог.", style="trend.accent")
                continue

            request = {"request": user_input}
            parts = command.split()
            if parts[0] == "/monitor":
                if not 2 <= len(parts) <= 4 or parts[1] == "-":
                    console.print("Используйте /monitor ключ [дата начала] [дата окончания].", style="yellow")
                    continue
                request["monitoring"] = dict(zip(
                    ("biomarker_key", "start_date", "end_date"),
                    ("" if value == "-" else value for value in parts[1:]),
                ))
            elif command.startswith("/"):
                console.print(
                    "[yellow]Неизвестная команда. Используйте /help.[/yellow]"
                )
                continue

            with console.status(
                "[trend.accent]Обрабатываю запрос…[/trend.accent]",
                spinner="dots",
            ):
                history = store.history(session_id)
                response = agent.invoke(
                    {**request, "history": history},
                    config={"recursion_limit": 12},
                )
                store.save(session_id, len(history), response)

            answer = response["answer"]

            console.print(
                Panel(
                    Markdown(str(answer)),
                    title="Отчёт по динамике" if response.get("monitoring") else "Ответ агента",
                    title_align="left",
                    box=box.ROUNDED,
                    border_style="trend.signal",
                    padding=(1, 2),
                )
            )

        except (KeyboardInterrupt, EOFError):
            break

        except Exception as error:
            console.print(
                Panel(
                    Text(str(error), style="red"),
                    title="Ошибка выполнения",
                    border_style="red",
                )
            )

    console.print("\nСеанс завершён.", style="trend.accent")


def main():
    parser = argparse.ArgumentParser(description="Многоагентная система BioMarker AI")
    parser.add_argument("--session", help="Продолжить диалог с указанным ID")
    parser.add_argument("--db", type=Path, default=DATABASE, help="Путь к базе SQLite")
    args = parser.parse_args()
    try:
        with closing(sqlite3.connect(args.db)) as connection:
            store = SessionStore(connection)
            run_dialog(store, store.resume(args.session))
    except (ValueError, KeyError, sqlite3.Error) as error:
        console.print(Text(str(error), style="red"))
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
