from uuid import uuid4

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent import create_agent


console = Console()

COMMANDS = {
    "/help": "Список доступных команд",
    "/clear": "Очистка экрана и сброс контекста диалога",
    "/exit": "Завершение работы",
}


def show_header():
    """Display application header."""
    console.print(
        Panel(
            "[bold cyan]BioMarker AI v1.0[/bold cyan]\n\n"
            "Интеллектуальный агент анализа биомаркеров\n"
            "[dim]LangChain · LangGraph · GigaChat API[/dim]\n\n"
            "[green]● Агент готов к работе[/green]\n"
            "[dim]/help — команды | /clear — сброс | /exit — выход[/dim]",
            border_style="cyan",
            padding=(1, 2),
        )
    )


def show_help():
    """Display available CLI commands."""
    table = Table(
        title="Доступные команды",
        border_style="cyan",
        header_style="bold cyan",
    )

    table.add_column("Команда", style="cyan")
    table.add_column("Описание")

    for command, description in COMMANDS.items():
        table.add_row(command, description)

    console.print(table)
    console.print(
        "[dim]↑ / ↓ — история запросов | Tab — автодополнение[/dim]"
    )


def create_session_config() -> dict:
    """Create an isolated conversation configuration."""
    return {
        "configurable": {
            "thread_id": str(uuid4()),
        },
        "recursion_limit": 50,
    }


def main():
    with console.status(
        "[cyan]Инициализация агента...",
        spinner="dots",
    ):
        agent = create_agent()

    config = create_session_config()

    session = PromptSession(
        history=InMemoryHistory(),
        completer=WordCompleter(
            list(COMMANDS),
            ignore_case=True,
        ),
        style=Style.from_dict({
            "prompt": "#38bdf8 bold",
        }),
    )

    console.clear()
    show_header()

    while True:
        try:
            user_input = session.prompt(
                [("class:prompt", "-❯ ")]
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
                agent = create_agent()
                config = create_session_config()
                console.clear()
                show_header()
                console.print("[green]Контекст диалога сброшен.[/green]")
                continue

            if command.startswith("/"):
                console.print(
                    "[yellow]Неизвестная команда. Используйте /help.[/yellow]"
                )
                continue

            with console.status(
                "[cyan]BioMarker AI обрабатывает запрос...",
                spinner="dots",
            ):
                response = agent.invoke(
                    {"messages": [("user", user_input)]},
                    config=config,
                )

            answer = response["messages"][-1].content

            console.print(
                Panel(
                    Markdown(str(answer)),
                    title="[bold green]BioMarker AI[/bold green]",
                    title_align="left",
                    border_style="green",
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

    console.print("\n[cyan]Сеанс завершён.[/cyan]")


if __name__ == "__main__":
    main()
