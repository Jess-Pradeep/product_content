import argparse

from pipeline.import_csv import import_products
from pipeline.json_io import write_json
from pipeline.paths import IMPORTED_PRODUCTS_PATH, ensure_runtime_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Import products from CSV.")
    parser.add_argument("csv_path", help="Path to input CSV with sku,label,datasheet_url")
    parser.add_argument(
        "--output",
        default=str(IMPORTED_PRODUCTS_PATH),
        help="Path to write imported product JSON",
    )
    args = parser.parse_args()

    ensure_runtime_dirs()
    products = import_products(args.csv_path)
    write_json(args.output, products)
    print(f"Imported {len(products)} products to {args.output}")


if __name__ == "__main__":
    main()
