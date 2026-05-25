import csv
import html
from pathlib import Path
from typing import Any


WRAPPER_CLASS = "product-description"
SECTION_CLASS = "mt-5"

H4_CLASS = "text-[20px] leading-7 font-bold text-black font-segoeui mt-3"
H5_CLASS = "text-[18px] leading-7 font-bold text-black font-segoeui mt-4 mb-2"
H6_CLASS = "text-base leading-7 font-bold text-black font-segoeui"

PARAGRAPH_CLASS = "text-base leading-7 text-black font-normal font-segoeui"

LIST_CLASS = "list-disc pl-5 space-y-1"
LIST_ITEM_CLASS = "text-base leading-7 text-black font-normal font-segoeui"


def format_product_description(content: dict[str, Any]) -> str:
    heading = _escape(content.get("heading"))
    intro = _escape(content.get("intro") or content.get("body"))

    key_features = content.get("key_features", [])
    applications = content.get("applications", [])
    benefits = content.get("benefits", content.get("bullets", []))

    technical_summary = _escape(content.get("technical_summary"))

    installation_notes = _escape(
        content.get("installation_notes")
        or content.get("application_notes")
    )

    efficiency_notes = _escape(
        content.get("efficiency_notes")
        or content.get("sustainability_notes")
    )

    why_choose = _escape(content.get("why_choose"))

    parts: list[str] = [f"<div class='{WRAPPER_CLASS}'>"]

    # Main Heading
    if heading:
        parts.append(f"<h4 class='{H4_CLASS}'>{heading}</h4>")

    # Intro
    if intro:
        parts.append(f"<p class='{PARAGRAPH_CLASS}'>{intro}</p>")

    # Key Features
    if key_features:
        items = "".join(
            formatted
            for feature in key_features
            if (formatted := _format_key_feature(feature))
        )

        if items:
            parts.append(
                f"<div class='{SECTION_CLASS}'>"
                f"<h5 class='{H5_CLASS}'>Key Features</h5>"
                f"{items}"
                f"</div>"
            )

    # Applications
    if applications:
        section = _format_list_section("Applications", applications)

        if section:
            parts.append(section)

    # Benefits
    if benefits:
        section = _format_list_section("Benefits", benefits)

        if section:
            parts.append(section)

    # Technical Summary
    if technical_summary:
        parts.append(
            f"<div class='{SECTION_CLASS}'>"
            f"<h5 class='{H5_CLASS}'>Technical Summary</h5>"
            f"<p class='{PARAGRAPH_CLASS}'>{technical_summary}</p>"
            f"</div>"
        )

    # Installation Notes
    if installation_notes:
        parts.append(
            f"<div class='{SECTION_CLASS}'>"
            f"<h5 class='{H5_CLASS}'>Installation Notes</h5>"
            f"<p class='{PARAGRAPH_CLASS}'>{installation_notes}</p>"
            f"</div>"
        )

    # Efficiency Notes
    if efficiency_notes:
        parts.append(
            f"<div class='{SECTION_CLASS}'>"
            f"<h5 class='{H5_CLASS}'>Efficiency</h5>"
            f"<p class='{PARAGRAPH_CLASS}'>{efficiency_notes}</p>"
            f"</div>"
        )

    # Why Choose
    if why_choose:
        parts.append(
            f"<div class='{SECTION_CLASS}'>"
            f"<h5 class='{H5_CLASS}'>Why Choose This Product?</h5>"
            f"<p class='{PARAGRAPH_CLASS}'>{why_choose}</p>"
            f"</div>"
        )

    parts.append("</div>")

    return "".join(parts)


def _escape(value: Any) -> str:
    return html.escape(str(value or "").strip())


def _format_list_section(title: str, values: Any) -> str:
    items = _format_string_list_items(values)

    if not items:
        return ""

    return (
        f"<div class='{SECTION_CLASS}'>"
        f"<h5 class='{H5_CLASS}'>{html.escape(title)}</h5>"
        f"<ul class='{LIST_CLASS}'>{items}</ul>"
        f"</div>"
    )


def _format_string_list_items(values: Any) -> str:
    if not isinstance(values, list):
        return ""

    return "".join(
        f"<li class='{LIST_ITEM_CLASS}'>"
        f"{html.escape(str(value).strip())}"
        f"</li>"
        for value in values
        if str(value).strip()
    )


def _format_key_feature(feature: Any) -> str:
    if isinstance(feature, dict):
        heading = _escape(feature.get("heading"))
        description = _escape(feature.get("description"))

        if heading and description:
            return (
                f"<div class='mb-3'>"
                f"<h6 class='{H6_CLASS}'>{heading}</h6>"
                f"<p class='{PARAGRAPH_CLASS}'>{description}</p>"
                f"</div>"
            )

        if heading or description:
            value = heading or description

            return (
                f"<p class='{PARAGRAPH_CLASS}'>"
                f"{value}"
                f"</p>"
            )

        return ""

    value = _escape(feature)

    if not value:
        return ""

    return f"<p class='{PARAGRAPH_CLASS}'>{value}</p>"


def export_product_descriptions_csv(
    generated_content: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sku", "product_description"],
        )

        writer.writeheader()

        for content in generated_content:
            writer.writerow(
                {
                    "sku": content.get("sku", ""),
                    "product_description": format_product_description(content),
                }
            )