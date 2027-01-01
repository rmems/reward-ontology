import argparse
import json

from . import report


def main():
    parser = argparse.ArgumentParser(
        description="Classify and verify a JSONL file or directory offline"
    )
    parser.add_argument("--policy", required=True)
    parser.add_argument("input")
    args = parser.parse_args()
    try:
        result = report(args.policy, args.input)
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
