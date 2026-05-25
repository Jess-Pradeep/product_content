import json
from typing import Any

from openai import OpenAI

from pipeline.env import get_openai_api_key


CONTENT_SCHEMA = {
    "name": "product_description_content",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "sku": {"type": "string"},
            "product_label": {"type": "string"},
            "heading": {"type": "string"},
            "intro": {"type": "string"},
            "key_features": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "heading": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["heading", "description"],
                },
            },
            "benefits": {
                "type": "array",
                "items": {"type": "string"},
            },
            "application_notes": {"type": "string"},
            "sustainability_notes": {"type": "string"},
            "why_choose": {"type": "string"},
        },
        "required": [
            "sku",
            "product_label",
            "heading",
            "intro",
            "key_features",
            "benefits",
            "application_notes",
            "sustainability_notes",
            "why_choose",
        ],
    },
    "strict": True,
}


def _get_client() -> OpenAI:
    return OpenAI(api_key=get_openai_api_key())


def normalise_content_input(extracted_product: dict[str, Any]) -> dict[str, Any]:
    data = dict(extracted_product)

    product_identity = data.get("product_identity")
    if not isinstance(product_identity, dict):
        data["product_identity"] = {}

    technical_specifications = data.get("technical_specifications")
    if not isinstance(technical_specifications, list):
        data["technical_specifications"] = []

    content_evidence = data.get("content_evidence")
    if not isinstance(content_evidence, dict):
        content_evidence = {}
        data["content_evidence"] = content_evidence

    content_evidence.setdefault("features", [])
    content_evidence.setdefault("benefits", [])
    content_evidence.setdefault("applications", [])
    content_evidence.setdefault("installation_notes", [])
    content_evidence.setdefault("sustainability_or_efficiency_notes", [])
    content_evidence.setdefault("brand_or_range_notes", [])

    return data


def build_content_prompt(extracted_product: dict[str, Any]) -> str:
    content_input = normalise_content_input(extracted_product)

    return f"""
You are an ecommerce product content writer creating accurate product descriptions.

Write reusable product description content using only the supplied product data.

Critical rules:
- Use the exact product label provided.
- Do not rename, shorten, rewrite, or embellish the product label.
- Use the label as the main product name in product_label, heading, and intro.
- Do not hallucinate.
- Do not add claims, specifications, compatibility, warranties, certifications, capacities, or benefits unless supported by the input.
- Use UK English.
- Use a professional, helpful, commercial tone.
- Write concise but useful ecommerce copy; include meaningful source-backed detail where available.
- Avoid exaggerated marketing language.
- Avoid repetition between sections.
- If information is missing, return an empty string or empty array for that section.
- Return JSON only using the requested schema.

Evidence guidance:
- Prioritise content_evidence for features, benefits, applications, installation notes, sustainability notes, and brand or range notes.
- Use technical_specifications only when they support readable product copy.
- Use product_identity to understand the product type and range, but do not invent missing details.

Content requirements:
- heading: use the exact product label.
- intro: concise product overview with useful source-backed detail where available.
- key_features: factual features with clear headings and readable descriptions.
- benefits: practical buyer benefits only.
- application_notes: installation, usage, or suitability notes if supported.
- sustainability_notes: only include if supported.
- why_choose: brand or product confidence statement only if supported.

Input product data:
{json.dumps(content_input, ensure_ascii=False, indent=2)}
""".strip()


def _parse_output_text(response: Any) -> dict[str, Any]:
    output_text = getattr(response, "output_text", None)
    if not output_text:
        raise RuntimeError("No text returned from OpenAI content response")
    return json.loads(output_text)


def generate_product_content(
    extracted_product: dict[str, Any],
    model: str = "gpt-4o-mini",
    client: OpenAI | None = None,
) -> dict[str, Any]:
    client = client or _get_client()
    prompt = build_content_prompt(extracted_product)
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            }
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": CONTENT_SCHEMA["name"],
                "schema": CONTENT_SCHEMA["schema"],
                "strict": CONTENT_SCHEMA["strict"],
            }
        },
    )
    content = _parse_output_text(response)

    sku = extracted_product.get("sku", content.get("sku", ""))
    label = extracted_product.get("label", content.get("product_label", ""))

    content["sku"] = sku
    content["product_label"] = label
    content["heading"] = label

    return content


def generate_all_content(
    extracted_products: list[dict[str, Any]],
    model: str = "gpt-4o-mini",
) -> list[dict[str, Any]]:
    generated: list[dict[str, Any]] = []
    for product in extracted_products:
        try:
            generated.append(generate_product_content(product, model=model))
        except Exception as exc:
            generated.append(
                {
                    "sku": product.get("sku", ""),
                    "product_label": product.get("label", ""),
                    "heading": product.get("label", product.get("sku", "")),
                    "intro": "",
                    "key_features": [],
                    "benefits": [],
                    "application_notes": "",
                    "sustainability_notes": "",
                    "why_choose": "",
                    "error": f"Content generation failed: {exc}",
                }
            )
    return generated
