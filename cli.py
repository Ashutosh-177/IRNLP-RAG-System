"""Interactive REPL for manually testing the system.

Usage: python cli.py
"""

from src.system import System


def main():
    print("Loading system (building index)...")
    system = System()
    print("Ready. Type a question, or 'quit' to exit.\n")

    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query or query.lower() in ("quit", "exit"):
            break

        response = system.ask(query)
        print(f"\n[action: {response.final_action}]")
        print(response.answer)
        if response.citations:
            print(f"citations: {response.citations}")
        if response.verification:
            print(f"verification: passed={response.verification.passed} ({response.verification.reason})")
        print()


if __name__ == "__main__":
    main()
