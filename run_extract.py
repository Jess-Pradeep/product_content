import argparse

from pipeline.json_io import read_json, write_json
from pipeline.paths import EXTRACTED_PRODUCTS_PATH, IMPORTED_PRODUCTS_PATH, ensure_runtime_dirs
from pipeline.pdf_extractor import extract_products


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract structured data from PDF datasheets.")
    parser.add_argument(
        "--input",
        default=str(IMPORTED_PRODUCTS_PATH),
        help="Path to imported product JSON",
    )
    parser.add_argument(
        "--output",
        default=str(EXTRACTED_PRODUCTS_PATH),
        help="Path to write extracted product JSON",
    )
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model to use")
    args = parser.parse_args()

    ensure_runtime_dirs()
    products = read_json(args.input)
    extracted = extract_products(products, model=args.model)
    write_json(args.output, extracted)
    print(f"Extracted {len(extracted)} products to {args.output}")


if __name__ == "__main__":
    main()
