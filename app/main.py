"""Command-line entry point for the research assistant."""

from app.services.llm_service import generate_response


def main() -> None:
    print("Welcome to the Applied AI Research Assistant. Type 'exit' to quit.")
    while True:
        try:
            question = input("Enter a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye")
            return

        if question.lower() == "exit":
            print("Goodbye")
            return
        if not question:
            continue

        try:
            result=generate_response(question)
            print(f"\nAI ({result['provider']} | {result['model']}):")
            print(result["answer"])
        except RuntimeError as error:
            print(f"Unable to get a response: {error}")


if __name__ == "__main__":
    main()
