import argparse

from pipeline.content_generator import generate_all_content
from pipeline.json_io import read_json, write_json
from pipeline.paths import EXTRACTED_PRODUCTS_PATH, GENERATED_CONTENT_PATH, ensure_runtime_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate product descriptions.")
    parser.add_argument(
        "--input",
        default=str(EXTRACTED_PRODUCTS_PATH),
        help="Path to extracted product JSON",
    )
    parser.add_argument(
        "--output",
        default=str(GENERATED_CONTENT_PATH),
        help="Path to write generated content JSON",
    )
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model to use")
    args = parser.parse_args()

    ensure_runtime_dirs()
    extracted_products = read_json(args.input)
    generated = generate_all_content(extracted_products, model=args.model)
    write_json(args.output, generated)
    print(f"Generated content for {len(generated)} products to {args.output}")


if __name__ == "__main__":
    main()
