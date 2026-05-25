import argparse

from pipeline.html_formatter import export_product_descriptions_csv
from pipeline.json_io import read_json
from pipeline.paths import FINAL_CSV_PATH, GENERATED_CONTENT_PATH, ensure_runtime_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export final product description CSV.")
    parser.add_argument(
        "--input",
        default=str(GENERATED_CONTENT_PATH),
        help="Path to generated content JSON",
    )
    parser.add_argument(
        "--output",
        default=str(FINAL_CSV_PATH),
        help="Path to write final CSV",
    )
    args = parser.parse_args()

    ensure_runtime_dirs()
    generated_content = read_json(args.input)
    export_product_descriptions_csv(generated_content, args.output)
    print(f"Exported {len(generated_content)} product descriptions to {args.output}")


if __name__ == "__main__":
    main()
