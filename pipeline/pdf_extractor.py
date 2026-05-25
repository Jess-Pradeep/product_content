import json
import re
from typing import Any

from openai import OpenAI

from pipeline.env import get_openai_api_key


EXTRACTION_SCHEMA = {
    "name": "datasheet_product_extraction",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "sku": {"type": "string"},
            "label": {"type": "string"},
            "datasheet_url": {"type": "string"},
            "matched_variant": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "model": {"type": "string"},
                    "match_confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low", "none"],
                    },
                    "variant_match_basis": {"type": "string"},
                },
                "required": ["model", "match_confidence", "variant_match_basis"],
            },
            "product_identity": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "brand": {"type": "string"},
                    "series": {"type": "string"},
                    "product_type": {"type": "string"},
                    "phase": {"type": "string"},
                    "capacity_or_rating": {"type": "string"},
                },
                "required": [
                    "brand",
                    "series",
                    "product_type",
                    "phase",
                    "capacity_or_rating",
                ],
            },
            "technical_specifications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "value": {"type": "string"},
                        "source_context": {"type": "string"},
                    },
                    "required": ["name", "value", "source_context"],
                },
            },
            "content_evidence": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "features": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "feature": {"type": "string"},
                                "supporting_detail": {"type": "string"},
                                "source_context": {"type": "string"},
                            },
                            "required": [
                                "feature",
                                "supporting_detail",
                                "source_context",
                            ],
                        },
                    },
                    "benefits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "benefit": {"type": "string"},
                                "based_on": {"type": "string"},
                            },
                            "required": ["benefit", "based_on"],
                        },
                    },
                    "applications": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "installation_notes": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "sustainability_or_efficiency_notes": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "brand_or_range_notes": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "features",
                    "benefits",
                    "applications",
                    "installation_notes",
                    "sustainability_or_efficiency_notes",
                    "brand_or_range_notes",
                ],
            },
            "warnings": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "sku",
            "label",
            "datasheet_url",
            "matched_variant",
            "product_identity",
            "technical_specifications",
            "content_evidence",
            "warnings",
        ],
    },
    "strict": True,
}


def decompose_label_and_sku(label: str, sku: str) -> list[str]:
    label_tokens = re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?", label)
    sku_tokens = re.split(r"[-_\s]+", sku)
    all_tokens = {token.strip() for token in label_tokens + sku_tokens if token.strip()}
    return sorted(all_tokens, key=str.lower)


def build_extraction_prompt(sku: str, label: str, tokens: list[str]) -> str:
    token_str = ", ".join(f'"{token}"' for token in tokens)

    return f"""
You are an expert technical datasheet extraction assistant.

The datasheet may contain multiple variants in rows, columns, tables, charts, or specification grids.

Your task:
1. Identify the product variant that best matches the SKU and label.
2. Extract only information relevant to the matched variant.
3. Extract factual content that can later be used to generate ecommerce product copy.
4. Do not write marketing copy. Extract source-backed facts and safe benefit evidence only.

Product:
- SKU: {sku}
- Label: {label}
- Matching tokens: {token_str}

Variant matching rules:
- Match exact model numbers, power ratings, capacity, voltage, current, phase, type, size, and suffixes.
- Number tokens may represent rating, size, voltage, current, generation, capacity, or model.
- If the datasheet contains multiple variants, extract only the matched variant.
- If a feature applies to the whole product range, include it only if it also applies to the matched variant.
- If no reliable match is found, set match_confidence to "none" and add a warning.

Extraction rules:
- Do not hallucinate.
- Do not infer unsupported specifications.
- Do not invent benefits.
- You may derive simple buyer benefits only when directly based on a datasheet fact.
  Example: "IP66-rated" may support "suitable for harsh outdoor environments".
- Keep derived benefits conservative.
- Preserve units exactly where possible.
- Use empty arrays or empty strings where information is not available.
- Return JSON only using the required schema.
- Return technical_specifications as a list of objects with name, value, and source_context.

Extract these content-ready groups:
- product identity: brand, series, product type, phase, rating/capacity
- technical specifications for the matched variant
- features with supporting details
- benefits that are directly supported by extracted features/specifications
- applications or use cases stated or clearly supported
- installation notes
- sustainability or efficiency notes
- brand, range, or warranty notes if present
- warnings for ambiguity, missing data, or weak matches
""".strip()


def _get_client() -> OpenAI:
    return OpenAI(api_key=get_openai_api_key())


def _parse_output_text(response: Any) -> dict[str, Any]:
    output_text = getattr(response, "output_text", None)
    if not output_text:
        raise RuntimeError("No text returned from OpenAI extraction response")
    return json.loads(output_text)


def normalise_extracted_product(data: dict[str, Any]) -> dict[str, Any]:
    data.setdefault(
        "matched_variant",
        {"model": "", "match_confidence": "none", "variant_match_basis": ""},
    )
    data.setdefault(
        "product_identity",
        {
            "brand": "",
            "series": "",
            "product_type": "",
            "phase": "",
            "capacity_or_rating": "",
        },
    )
    data["technical_specifications"] = _normalise_technical_specifications(
        data.get("technical_specifications", [])
    )
    data.setdefault("content_evidence", {})
    data.setdefault("warnings", [])

    evidence = data["content_evidence"]
    evidence.setdefault("features", [])
    evidence.setdefault("benefits", [])
    evidence.setdefault("applications", [])
    evidence.setdefault("installation_notes", [])
    evidence.setdefault("sustainability_or_efficiency_notes", [])
    evidence.setdefault("brand_or_range_notes", [])

    return data


def _normalise_technical_specifications(specs: Any) -> list[dict[str, str]]:
    if isinstance(specs, dict):
        return [
            {"name": str(name), "value": str(value), "source_context": ""}
            for name, value in specs.items()
        ]

    if not isinstance(specs, list):
        return []

    normalised: list[dict[str, str]] = []
    for spec in specs:
        if isinstance(spec, dict):
            name = str(spec.get("name", "")).strip()
            value = str(spec.get("value", "")).strip()
            source_context = str(spec.get("source_context", "")).strip()
            if name or value or source_context:
                normalised.append(
                    {
                        "name": name,
                        "value": value,
                        "source_context": source_context,
                    }
                )
            continue

        value = str(spec).strip()
        if value:
            normalised.append({"name": "", "value": value, "source_context": ""})

    return normalised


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
        text={
            "format": {
                "type": "json_schema",
                "name": EXTRACTION_SCHEMA["name"],
                "schema": EXTRACTION_SCHEMA["schema"],
                "strict": EXTRACTION_SCHEMA["strict"],
            }
        },
    )
    data = _parse_output_text(response)
    data["sku"] = sku
    data["label"] = label
    data["datasheet_url"] = datasheet_url
    return normalise_extracted_product(data)


def extract_products(
    products: list[dict[str, str]],
    model: str = "gpt-5.4-mini",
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
                    "matched_variant": {
                        "model": "",
                        "match_confidence": "none",
                        "variant_match_basis": "",
                    },
                    "product_identity": {
                        "brand": "",
                        "series": "",
                        "product_type": "",
                        "phase": "",
                        "capacity_or_rating": "",
                    },
                    "technical_specifications": [],
                    "content_evidence": {
                        "features": [],
                        "benefits": [],
                        "applications": [],
                        "installation_notes": [],
                        "sustainability_or_efficiency_notes": [],
                        "brand_or_range_notes": [],
                    },
                    "warnings": [f"Extraction failed: {exc}"],
                }
            )
    return extracted
