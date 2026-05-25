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
            "applications": {
                "type": "array",
                "items": {"type": "string"},
            },
            "benefits": {
                "type": "array",
                "items": {"type": "string"},
            },
            "technical_summary": {"type": "string"},
            "installation_notes": {"type": "string"},
            "efficiency_notes": {"type": "string"},
            "why_choose": {"type": "string"},
            "meta_description": {"type": "string"},
            "seo_terms": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "sku",
            "product_label",
            "heading",
            "intro",
            "key_features",
            "applications",
            "benefits",
            "technical_summary",
            "installation_notes",
            "efficiency_notes",
            "why_choose",
            "meta_description",
            "seo_terms",
        ],
    },
    "strict": True,
}


EMPTY_CONTENT = {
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


CONTENT_EVIDENCE_KEYS = {
    "features": [],
    "benefits": [],
    "applications": [],
    "installation_notes": [],
    "sustainability_or_efficiency_notes": [],
    "brand_or_range_notes": [],
}


def _get_client() -> OpenAI:
    return OpenAI(api_key=get_openai_api_key())


def _ensure_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _ensure_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def normalise_content_input(extracted_product: dict[str, Any]) -> dict[str, Any]:
    """Normalise AI-extracted product data before passing it into generation."""
    data = dict(extracted_product)

    data["product_identity"] = _ensure_dict(data.get("product_identity"))
    data["technical_specifications"] = _ensure_list(data.get("technical_specifications"))
    data["warnings"] = _ensure_list(data.get("warnings"))

    matched_variant = data.get("matched_variant")
    if matched_variant is not None:
        data["matched_variant"] = _ensure_dict(matched_variant)

    content_evidence = _ensure_dict(data.get("content_evidence"))
    for key, default in CONTENT_EVIDENCE_KEYS.items():
        content_evidence[key] = _ensure_list(content_evidence.get(key, default))
    data["content_evidence"] = content_evidence

    return data


def build_content_prompt(extracted_product: dict[str, Any]) -> str:
    content_input = normalise_content_input(extracted_product)

    return f"""
You are a UK B2B ecommerce SEO copywriter specialising in technical electrical and renewable energy product catalogues.

Generate accurate, commercially relevant, SEO-aware product content for installers, procurement buyers, and trade customers.

Rules:
- Use UK English.
- Use a professional technical-commercial tone.
- Use only supplied data and safe category-level inference.
- Do not invent unsupported claims or specifications.
- Avoid generic ecommerce marketing language.
- Avoid keyword stuffing.
- Remain concise, factual, and commercially useful.
- Return JSON only using the requested schema.
- If information is unavailable, return an empty string or empty array where appropriate.

Allowed inference:
- product category terminology
- standard application terminology
- safe environmental suitability based on ingress protection
- standard solar PV terminology for grid-tied inverters
- rooftop or residential solar PV usage for single-phase grid-tied solar inverters

Do not infer:
- certifications
- warranties
- compatibility
- battery support
- monitoring capabilities
- standards compliance
- hybrid functionality
- off-grid capability
- commercial-scale deployment
unless explicitly supported.

Writing guidance:
- Prefer technically meaningful wording over marketing language.
- Use terminology commonly used by UK installers and trade buyers.
- Prioritise commercially meaningful specifications such as:
  - efficiency ratings
  - ingress protection
  - voltage ranges
  - protection features
  - phase configuration
  - MPPT ranges
  - power ratings

Avoid vague phrases such as:
- ideal for
- cutting-edge
- trusted solution
- reliable choice
- high-performance solution
- suitable for a variety of
- innovative
- premium quality
- long-term reliability
- designed for efficient

Section guidance:

heading:
- Use the exact product label only.

intro:
- explain what the product is and its primary application
- include important product terminology naturally
- avoid excessive specification dumping
- avoid broad unsupported application claims

key_features:
- return 4 to 5 features only
- prioritise evidence-backed features first
- use technical_specifications only for commercially meaningful specifications
- describe distinct technical capabilities and practical relevance
- remain concise and factual

applications:
- include only applications supported by product_identity or safe category inference
- keep entries concise and commercially relevant
- for grid-tied single-phase solar inverters, residential solar PV and rooftop solar PV applications are acceptable
- do not mention commercial, industrial, hybrid, battery, or off-grid applications unless explicitly supported

benefits:
- focus on operational or installation-related advantages
- reference supplied evidence where possible
- avoid vague commercial claims

technical_summary:
- summarise important operational specifications clearly
- prioritise commercially meaningful specifications
- avoid excessive raw specification dumping

installation_notes:
- include only supported installation or environmental guidance

efficiency_notes:
- include only supported efficiency or sustainability information

why_choose:
- provide concise commercial reassurance
- reference product range, usability, or operational suitability
- avoid generic marketing language

meta_description:
- concise SEO-oriented summary under 160 characters where possible
- avoid promotional wording such as "discover", "explore", or "shop"

seo_terms:
- include commercially relevant search terminology only
- include category and application-oriented phrases where supported

Quality control:
Before returning JSON:
- remove unsupported claims
- remove banned marketing phrases
- remove vague ecommerce wording
- remove unsupported applications
- ensure wording sounds technical-commercial rather than promotional
- ensure specifications mentioned are commercially meaningful
- ensure sections do not repeat the same information excessively

Input product data:
{json.dumps(content_input, ensure_ascii=False, indent=2)}
""".strip()


def _parse_output_text(response: Any) -> dict[str, Any]:
    output_text = getattr(response, "output_text", None)
    if not output_text:
        raise RuntimeError("No text returned from OpenAI content response")
    return json.loads(output_text)


def _safe_identity(extracted_product: dict[str, Any], content: dict[str, Any] | None = None) -> tuple[str, str]:
    content = content or {}
    sku = str(extracted_product.get("sku") or content.get("sku") or "")
    label = str(extracted_product.get("label") or content.get("product_label") or sku)
    return sku, label


def _enforce_identity(extracted_product: dict[str, Any], content: dict[str, Any]) -> dict[str, Any]:
    sku, label = _safe_identity(extracted_product, content)
    content["sku"] = sku
    content["product_label"] = label
    content["heading"] = label
    return content


def _empty_content_for_product(extracted_product: dict[str, Any], error: str | None = None) -> dict[str, Any]:
    sku, label = _safe_identity(extracted_product)
    content = {
        "sku": sku,
        "product_label": label,
        "heading": label,
        **EMPTY_CONTENT,
    }
    if error:
        content["error"] = error
    return content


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
    return _enforce_identity(extracted_product, content)


def generate_all_content(
    extracted_products: list[dict[str, Any]],
    model: str = "gpt-5.4-mini",
) -> list[dict[str, Any]]:
    generated: list[dict[str, Any]] = []

    for product in extracted_products:
        try:
            generated.append(generate_product_content(product, model=model))
        except Exception as exc:
            generated.append(
                _empty_content_for_product(
                    product,
                    error=f"Content generation failed: {exc}",
                )
            )

    return generated
