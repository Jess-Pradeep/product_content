from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
SAMPLE_DIR = ROOT_DIR / "sample"

IMPORTED_PRODUCTS_PATH = DATA_DIR / "imported_products.json"
EXTRACTED_PRODUCTS_PATH = DATA_DIR / "extracted_products.json"
GENERATED_CONTENT_PATH = DATA_DIR / "generated_content.json"
FINAL_CSV_PATH = OUTPUT_DIR / "product_descriptions.csv"


def ensure_runtime_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
