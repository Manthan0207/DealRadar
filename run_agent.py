import argparse
import json

from buy_agent import run_query


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Product Buy Assistant from the terminal.")
    parser.add_argument("--query", required=True, help="Product query, for example: 'Samsung Galaxy S23 Ultra'")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")
    args = parser.parse_args()

    result = run_query(query=args.query, model=args.model)

    print("Recommendation:\n")
    print(result.get("response", "No response generated."))

    print("\nBest Product:\n")
    print(json.dumps(result.get("best_product"), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
