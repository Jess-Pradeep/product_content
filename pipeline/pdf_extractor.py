import json
import re
from typing import Any

from openai import OpenAI

from pipeline.env import get_openai_api_key


def decompose_label_and_sku(label: str, sku: str) -> list[str]:
    label_tokens = re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?", label)
    sku_tokens = re.split(r"[-_\s]+", sku)
    all_tokens = {token.strip() for token in label_tokens + sku_tokens if token.strip()}
    return sorted(all_tokens, key=str.lower)


def build_extraction_prompt(sku: str, label: str, tokens: list[str]) -> str:
    token_str = ", ".join(f'"{token}"' for token in tokens)
    return f"""
You are an expert in interpreting technical product datasheets.

The datasheet may contain multiple product variants in rows or columns.

Task:
- Identify the variant that best matches these tokens from the SKU and label: {token_str}
- Determine whether variants are organized by row or column.
- Match headers such as model, capacity, type, and size against these tokens.
- Use number tokens to identify exact product variants when they represent capacity, size, model, voltage, output, or similar values.
- Extract structured product data for the matching variant only.
- If no close variant is found, keep the required JSON shape but add "No matching variant found in the document." to warnings and leave unknown fields empty.
- Do not hallucinate. Only use information present in the datasheet.
- Return JSON only with this exact top-level shape:
{{
  "sku": "{sku}",
  "label": "{label}",
  "datasheet_url": "string",
  "product_type": "string",
  "key_features": ["string"],
  "technical_specifications": {{}},
  "variant_match_basis": "string",
  "warnings": ["string"]
}}

Product:
- SKU: {sku}
- Label: {label}
""".strip()


def _get_client() -> OpenAI:
    return OpenAI(api_key=get_openai_api_key())


def _parse_output_text(response: Any) -> dict[str, Any]:
    output_text = getattr(response, "output_text", None)
    if not output_text:
        raise RuntimeError("No text returned from OpenAI extraction response")
    return json.loads(output_text)


def extract_product_from_pdf(
    product: dict[str, str],
    model: str = "gpt-4o-mini",
    client: OpenAI | None = None,
) -> dict[str, Any]:
    datasheet_url = product.get("datasheet_url", "").strip()
    if not datasheet_url:
        raise ValueError(f"Missing datasheet_url for SKU {product.get('sku', '')}")

    client = client or _get_client()
    sku = product["sku"]
    label = product["label"]
    tokens = decompose_label_and_sku(label, sku)
    prompt = build_extraction_prompt(sku, label, tokens)

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_file", "file_url": datasheet_url},
                ],
            }
        ],
        text={"format": {"type": "json_object"}},
    )
    data = _parse_output_text(response)
    data["sku"] = sku
    data["label"] = label
    data["datasheet_url"] = datasheet_url
    return data


def extract_products(
    products: list[dict[str, str]],
    model: str = "gpt-4o-mini",
) -> list[dict[str, Any]]:
    extracted: list[dict[str, Any]] = []
    for product in products:
        try:
            extracted.append(extract_product_from_pdf(product, model=model))
        except Exception as exc:
            extracted.append(
                {
                    "sku": product.get("sku", ""),
                    "label": product.get("label", ""),
                    "datasheet_url": product.get("datasheet_url", ""),
                    "product_type": "",
                    "key_features": [],
                    "technical_specifications": {},
                    "variant_match_basis": "",
                    "warnings": [f"Extraction failed: {exc}"],
                }
            )
    return extracted
