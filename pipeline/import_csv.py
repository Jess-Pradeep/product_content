import csv
from pathlib import Path


REQUIRED_COLUMNS = ("sku", "label", "datasheet_url")


def import_products(csv_path: str | Path) -> list[dict[str, str]]:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing_columns = [
            column for column in REQUIRED_COLUMNS if column not in (reader.fieldnames or [])
        ]
        if missing_columns:
            raise ValueError(
                "Input CSV is missing required column(s): "
                + ", ".join(missing_columns)
            )

        products: list[dict[str, str]] = []
        for row_number, row in enumerate(reader, start=2):
            product = {
                "sku": (row.get("sku") or "").strip(),
                "label": (row.get("label") or "").strip(),
                "datasheet_url": (row.get("datasheet_url") or "").strip(),
            }

            if not product["sku"]:
                raise ValueError(f"Row {row_number} has an empty sku")
            if not product["label"]:
                raise ValueError(f"Row {row_number} has an empty label")
            if not product["datasheet_url"]:
                raise ValueError(f"Row {row_number} has an empty datasheet_url")

            products.append(product)

    return products
