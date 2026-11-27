from agent import create_agent


def main():
    agent = create_agent()

    config = {
        "configurable": {
            "thread_id": "biomarker_session",
        },
        "recursion_limit": 50,
    }

    print("=" * 60)
    print("BioMarker AI")
    print("Интеллектуальный агент анализа биомаркеров")
    print("Для завершения работы введите 'выход'.")
    print("=" * 60)

    while True:
        user_input = input("\nПользователь: ").strip()

        if user_input.lower() in {"выход", "exit", "quit"}:
            print("Сеанс завершён.")
            break

        if not user_input:
            continue

        try:
            response = agent.invoke(
                {"messages": [("user", user_input)]},
                config=config,
            )

            print(f"\nBioMarker AI: {response['messages'][-1].content}")

        except Exception as error:
            print(f"\nОшибка выполнения: {error}")


if __name__ == "__main__":
    main()
