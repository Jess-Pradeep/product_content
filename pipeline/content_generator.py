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
            "meta_title": {"type": "string"},
            "meta_description": {"type": "string"},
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
            "meta_title",
            "meta_description",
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


def build_content_prompt(extracted_product: dict[str, Any]) -> str:
    return f"""
You are an ecommerce product content writer creating accurate, SEO-friendly product descriptions.

Write reusable product description content using only the supplied product data.

Critical rules:
- Use the exact product label provided.
- Do not rename, shorten, rewrite, or embellish the product label.
- Use the label as the main product name in product_label, heading, meta_title, and intro.
- Do not hallucinate.
- Do not add claims, specifications, compatibility, warranties, certifications, capacities, or benefits unless supported by the input.
- Use UK English.
- Use a professional, helpful, commercial tone.
- Keep the writing concise, factual, and readable.
- Avoid exaggerated marketing language.
- Avoid repetition between sections.
- If information is missing, return an empty string or empty array for that section.
- Return JSON only using the requested schema.

Content requirements:
- meta_title: SEO-friendly title using the exact label.
- meta_description: concise factual SEO summary.
- heading: use the exact product label.
- intro: short product overview.
- key_features: factual features with short headings and descriptions.
- benefits: practical buyer benefits only.
- application_notes: installation, usage, or suitability notes if supported.
- sustainability_notes: only include if supported.
- why_choose: brand or product confidence statement only if supported.

Input product data:
{json.dumps(extracted_product, ensure_ascii=False, indent=2)}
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
                    "meta_title": "",
                    "meta_description": "",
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
