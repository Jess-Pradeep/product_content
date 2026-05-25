import csv
import json
import shutil
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

from pipeline.content_generator import generate_product_content
from pipeline.html_formatter import export_product_descriptions_csv, format_product_description
from pipeline.import_csv import import_products
from pipeline.pdf_extractor import decompose_label_and_sku


TEST_TMP_ROOT = Path(__file__).resolve().parent / "_tmp"


def make_tmp_dir() -> Path:
    path = TEST_TMP_ROOT / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    return path


class ImportCsvTests(unittest.TestCase):
    def tearDown(self) -> None:
        shutil.rmtree(TEST_TMP_ROOT, ignore_errors=True)

    def test_import_products_normalizes_required_columns(self) -> None:
        tmp_dir = make_tmp_dir()
        csv_path = tmp_dir / "products.csv"
        csv_path.write_text(
            "sku,label,datasheet_url\n"
            " SKU-1 , Product Label , https://example.com/file.pdf \n",
            encoding="utf-8",
        )

        products = import_products(csv_path)

        self.assertEqual(
            products,
            [
                {
                    "sku": "SKU-1",
                    "label": "Product Label",
                    "datasheet_url": "https://example.com/file.pdf",
                }
            ],
        )

    def test_import_products_rejects_missing_columns(self) -> None:
        tmp_dir = make_tmp_dir()
        csv_path = tmp_dir / "products.csv"
        csv_path.write_text("sku,label\nSKU-1,Product Label\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "datasheet_url"):
            import_products(csv_path)

    def test_import_products_rejects_empty_datasheet_url(self) -> None:
        tmp_dir = make_tmp_dir()
        csv_path = tmp_dir / "products.csv"
        csv_path.write_text(
            "sku,label,datasheet_url\nSKU-1,Product Label,\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "empty datasheet_url"):
            import_products(csv_path)


class PdfExtractorTests(unittest.TestCase):
    def test_decompose_label_and_sku_extracts_label_and_sku_tokens(self) -> None:
        tokens = decompose_label_and_sku("Victron 12V 100Ah Battery", "BAT-12-100")

        self.assertEqual(
            tokens,
            ["100", "12", "Ah", "BAT", "Battery", "V", "Victron"],
        )


class HtmlFormatterTests(unittest.TestCase):
    def tearDown(self) -> None:
        shutil.rmtree(TEST_TMP_ROOT, ignore_errors=True)

    def test_format_product_description_adds_expected_classes_and_escapes_html(self) -> None:
        html = format_product_description(
            {
                "sku": "SKU-1",
                "heading": "Fast <Battery>",
                "intro": "Useful & reliable.",
                "key_features": [
                    {
                        "heading": "12V output",
                        "description": "Compact <design>",
                    }
                ],
                "benefits": ["Easy to fit"],
            }
        )

        self.assertIn('class="product-description__heading"', html)
        self.assertIn("Fast &lt;Battery&gt;", html)
        self.assertIn("Useful &amp; reliable.", html)
        self.assertIn('class="product-description__features"', html)
        self.assertIn("Compact &lt;design&gt;", html)
        self.assertIn('class="product-description__benefits"', html)

    def test_export_product_descriptions_csv(self) -> None:
        tmp_dir = make_tmp_dir()
        output_path = tmp_dir / "product_descriptions.csv"
        export_product_descriptions_csv(
            [
                {
                    "sku": "SKU-1",
                    "heading": "Heading",
                    "intro": "Body",
                    "key_features": [
                        {"heading": "Feature", "description": "Description"}
                    ],
                    "benefits": [],
                }
            ],
            output_path,
        )

        with output_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(rows[0]["sku"], "SKU-1")
        self.assertIn("product-description__intro", rows[0]["product_description"])


class ContentGeneratorTests(unittest.TestCase):
    def test_generate_product_content_enforces_input_label_after_parsing(self) -> None:
        class FakeResponses:
            def create(self, **_: object) -> SimpleNamespace:
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "sku": "WRONG",
                            "product_label": "Renamed Product",
                            "meta_title": "Renamed Product",
                            "meta_description": "",
                            "heading": "Renamed Product",
                            "intro": "",
                            "key_features": [],
                            "benefits": [],
                            "application_notes": "",
                            "sustainability_notes": "",
                            "why_choose": "",
                        }
                    )
                )

        fake_client = SimpleNamespace(responses=FakeResponses())
        content = generate_product_content(
            {"sku": "SKU-1", "label": "Exact Product Label"},
            client=fake_client,
        )

        self.assertEqual(content["sku"], "SKU-1")
        self.assertEqual(content["product_label"], "Exact Product Label")
        self.assertEqual(content["heading"], "Exact Product Label")


if __name__ == "__main__":
    unittest.main()
