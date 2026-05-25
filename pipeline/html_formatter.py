import csv
import html
from pathlib import Path
from typing import Any


def format_product_description(content: dict[str, Any]) -> str:
    heading = html.escape(str(content.get("heading", "")).strip())
    intro = html.escape(str(content.get("intro") or content.get("body", "")).strip())
    key_features = content.get("key_features", [])
    benefits = content.get("benefits", content.get("bullets", []))
    application_notes = html.escape(str(content.get("application_notes", "")).strip())
    sustainability_notes = html.escape(
        str(content.get("sustainability_notes", "")).strip()
    )
    why_choose = html.escape(str(content.get("why_choose", "")).strip())

    parts: list[str] = []
    if heading:
        parts.append(f'<h2 class="product-description__heading">{heading}</h2>')
    if intro:
        parts.append(f'<p class="product-description__intro">{intro}</p>')
    if key_features:
        items = "".join(
            _format_key_feature(feature)
            for feature in key_features
            if _format_key_feature(feature)
        )
        if items:
            parts.append(f'<ul class="product-description__features">{items}</ul>')
    if benefits:
        items = "".join(
            f'<li class="product-description__benefit">{html.escape(str(benefit).strip())}</li>'
            for benefit in benefits
            if str(benefit).strip()
        )
        if items:
            parts.append(f'<ul class="product-description__benefits">{items}</ul>')
    if application_notes:
        parts.append(
            f'<p class="product-description__application-notes">{application_notes}</p>'
        )
    if sustainability_notes:
        parts.append(
            f'<p class="product-description__sustainability-notes">{sustainability_notes}</p>'
        )
    if why_choose:
        parts.append(f'<p class="product-description__why-choose">{why_choose}</p>')
    return "".join(parts)


def _format_key_feature(feature: Any) -> str:
    if isinstance(feature, dict):
        heading = html.escape(str(feature.get("heading", "")).strip())
        description = html.escape(str(feature.get("description", "")).strip())
        if heading and description:
            return (
                '<li class="product-description__feature">'
                f'<strong class="product-description__feature-heading">{heading}</strong>'
                f'<span class="product-description__feature-description">{description}</span>'
                "</li>"
            )
        if heading or description:
            value = heading or description
            return f'<li class="product-description__feature">{value}</li>'
        return ""

    value = html.escape(str(feature).strip())
    if not value:
        return ""
    return f'<li class="product-description__feature">{value}</li>'


def export_product_descriptions_csv(
    generated_content: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sku", "product_description"])
        writer.writeheader()
        for content in generated_content:
            writer.writerow(
                {
                    "sku": content.get("sku", ""),
                    "product_description": format_product_description(content),
                }
            )
