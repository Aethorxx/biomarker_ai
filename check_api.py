from config import create_llm


def main():
    llm = create_llm()

    print("Доступные модели GigaChat:")

    for model in llm.get_models().data:
        print(f"  - {model.id_}")

    print("\nТестовый запрос:")

    response = llm.invoke(
        "Биомаркер это.."
    )

    print(response.content)
    print("\nToken usage:")
    print(response.usage_metadata)

if __name__ == "__main__":
    main()
