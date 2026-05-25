import csv
import json
import shutil
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

from pipeline.content_generator import (
    build_content_prompt,
    generate_all_content,
    generate_product_content,
)
from pipeline.html_formatter import export_product_descriptions_csv, format_product_description
from pipeline.import_csv import import_products
from pipeline.pdf_extractor import (
    EXTRACTION_SCHEMA,
    decompose_label_and_sku,
    extract_product_from_pdf,
    normalise_extracted_product,
)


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

    def test_normalise_extracted_product_adds_content_evidence_defaults(self) -> None:
        data = normalise_extracted_product({"sku": "SKU-1"})

        self.assertEqual(data["technical_specifications"], [])
        self.assertEqual(data["warnings"], [])
        self.assertEqual(data["matched_variant"]["match_confidence"], "none")
        self.assertEqual(data["content_evidence"]["features"], [])
        self.assertEqual(data["content_evidence"]["benefits"], [])
        self.assertEqual(data["content_evidence"]["applications"], [])
        self.assertEqual(data["content_evidence"]["installation_notes"], [])
        self.assertEqual(
            data["content_evidence"]["sustainability_or_efficiency_notes"],
            [],
        )
        self.assertEqual(data["content_evidence"]["brand_or_range_notes"], [])

    def test_extract_product_from_pdf_uses_structured_schema_output(self) -> None:
        class FakeResponses:
            def __init__(self) -> None:
                self.kwargs: dict[str, object] | None = None

            def create(self, **kwargs: object) -> SimpleNamespace:
                self.kwargs = kwargs
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "sku": "WRONG",
                            "label": "Wrong Label",
                            "datasheet_url": "https://wrong.example/file.pdf",
                            "matched_variant": {
                                "model": "Model 1",
                                "match_confidence": "high",
                                "variant_match_basis": "Model token",
                            },
                            "product_identity": {
                                "brand": "",
                                "series": "",
                                "product_type": "Battery",
                                "phase": "",
                                "capacity_or_rating": "100Ah",
                            },
                            "technical_specifications": {"Capacity": "100Ah"},
                            "content_evidence": {
                                "features": [],
                                "benefits": [],
                                "applications": [],
                                "installation_notes": [],
                                "sustainability_or_efficiency_notes": [],
                                "brand_or_range_notes": [],
                            },
                            "warnings": [],
                        }
                    )
                )

        fake_responses = FakeResponses()
        fake_client = SimpleNamespace(responses=fake_responses)
        data = extract_product_from_pdf(
            {
                "sku": "SKU-1",
                "label": "Exact Label",
                "datasheet_url": "https://example.com/file.pdf",
            },
            client=fake_client,
        )

        text_format = fake_responses.kwargs["text"]["format"]  # type: ignore[index,union-attr]
        self.assertEqual(text_format["type"], "json_schema")
        self.assertEqual(text_format["name"], EXTRACTION_SCHEMA["name"])
        self.assertTrue(text_format["strict"])
        self.assertEqual(data["sku"], "SKU-1")
        self.assertEqual(data["label"], "Exact Label")
        self.assertEqual(data["datasheet_url"], "https://example.com/file.pdf")
        self.assertEqual(
            data["technical_specifications"],
            [{"name": "Capacity", "value": "100Ah", "source_context": ""}],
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
                "applications": ["Commercial <storage>"],
                "benefits": ["Easy to fit"],
                "technical_summary": "Technical <summary>.",
                "installation_notes": "Install indoors & follow manual.",
                "efficiency_notes": "Efficient operation <supported>.",
                "why_choose": "Supported product choice.",
            }
        )

        self.assertIn(
            "class='text-[20px] leading-7 font-bold text-black font-segoeui mt-3'",
            html,
        )
        self.assertIn("Fast &lt;Battery&gt;", html)
        self.assertIn("Useful &amp; reliable.", html)
        self.assertIn("Compact &lt;design&gt;", html)
        self.assertIn("Commercial &lt;storage&gt;", html)
        self.assertIn("Technical &lt;summary&gt;.", html)
        self.assertIn("Install indoors &amp; follow manual.", html)
        self.assertIn("Efficient operation &lt;supported&gt;.", html)
        self.assertIn("Supported product choice.", html)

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
        self.assertIn("text-base leading-7 text-black", rows[0]["product_description"])


class ContentGeneratorTests(unittest.TestCase):
    def test_generate_product_content_enforces_input_label_after_parsing(self) -> None:
        class FakeResponses:
            def create(self, **_: object) -> SimpleNamespace:
                return SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "sku": "WRONG",
                            "product_label": "Renamed Product",
                            "heading": "Renamed Product",
                            "intro": "",
                            "key_features": [],
                            "applications": [],
                            "benefits": [],
                            "technical_summary": "",
                            "installation_notes": "",
                            "efficiency_notes": "",
                            "why_choose": "",
                            "meta_description": "",
                            "seo_terms": [],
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
        self.assertNotIn("meta_title", content)
        self.assertEqual(content["meta_description"], "")
        self.assertEqual(content["seo_terms"], [])

    def test_build_content_prompt_accepts_new_extractor_shape(self) -> None:
        prompt = build_content_prompt(
            {
                "sku": "SKU-1",
                "label": "Exact Product Label",
                "product_identity": {
                    "brand": "Brand",
                    "series": "Series",
                    "product_type": "Battery",
                    "phase": "",
                    "capacity_or_rating": "100Ah",
                },
                "technical_specifications": [
                    {
                        "name": "Capacity",
                        "value": "100Ah",
                        "source_context": "Capacity row",
                    }
                ],
                "content_evidence": {
                    "features": [
                        {
                            "feature": "Integrated display",
                            "supporting_detail": "Shows operating status",
                            "source_context": "Features list",
                        }
                    ],
                    "benefits": [
                        {
                            "benefit": "Easier status checking",
                            "based_on": "Integrated display",
                        }
                    ],
                },
            }
        )

        self.assertIn("content_evidence", prompt)
        self.assertIn("technical_specifications", prompt)
        self.assertIn("Integrated display", prompt)
        self.assertIn("sustainability_or_efficiency_notes", prompt)
        self.assertNotIn("meta_title", prompt)
        self.assertIn("meta_description", prompt)

    def test_generate_all_content_failure_fallback_includes_empty_schema_fields(self) -> None:
        generated = generate_all_content([{"sku": "SKU-1", "label": "Exact Label"}])

        self.assertEqual(generated[0]["sku"], "SKU-1")
        self.assertEqual(generated[0]["product_label"], "Exact Label")
        self.assertNotIn("meta_title", generated[0])
        self.assertEqual(generated[0]["meta_description"], "")
        self.assertEqual(generated[0]["seo_terms"], [])
        self.assertIn("error", generated[0])


if __name__ == "__main__":
    unittest.main()
