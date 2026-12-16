"""Stream a reply to "Say hi in 5 words" through the chat provider chain.

Run from the backend folder:
  .venv/bin/python -m scripts.say_hi --fake   # offline, no keys, no cost
  .venv/bin/python -m scripts.say_hi          # real chain from .env (Grok is paid)
"""

import argparse

from app.llm import FakeLlm, Llm, LlmUnavailableError, get_llm

SYSTEM = "You are a friendly assistant. Reply briefly."
PROMPT = "Say hi in 5 words"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--fake", action="store_true", help="use FakeLlm: offline, no keys needed"
    )
    args = parser.parse_args()

    llm: Llm
    if args.fake:
        llm = FakeLlm()
    else:
        from app.config import get_settings  # only load .env for a real run

        llm = get_llm(get_settings())

    try:
        for piece in llm.stream(SYSTEM, PROMPT):
            print(piece, end="", flush=True)
        print()
    except LlmUnavailableError as exc:
        print(f"\n{exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
