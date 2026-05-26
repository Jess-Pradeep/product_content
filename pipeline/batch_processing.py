import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import OpenAI

from pipeline.content_generator import (
    CONTENT_SCHEMA,
    _empty_content_for_product,
    _enforce_identity,
    build_content_prompt,
)
from pipeline.env import get_openai_api_key
from pipeline.json_io import read_json, write_json
from pipeline.pdf_extractor import (
    EXTRACTION_SCHEMA,
    build_extraction_prompt,
    decompose_label_and_sku,
    normalise_extracted_product,
)


BATCH_ENDPOINT = "/v1/responses"
TERMINAL_BATCH_STATUSES = {"completed", "failed", "expired", "cancelled"}
ACTIVE_BATCH_STATUSES = {"validating", "in_progress", "finalizing"}


def get_client() -> OpenAI:
    return OpenAI(api_key=get_openai_api_key())


def extraction_failure_product(product: dict[str, Any], error: str) -> dict[str, Any]:
    return {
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
        "warnings": [f"Extraction failed: {error}"],
    }


def build_response_batch_line(
    custom_id: str,
    model: str,
    content: list[dict[str, str]],
    schema: dict[str, Any],
) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": BATCH_ENDPOINT,
        "body": {
            "model": model,
            "input": [{"role": "user", "content": content}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema["name"],
                    "schema": schema["schema"],
                    "strict": schema["strict"],
                }
            },
        },
    }


def build_extraction_batch_line(
    product: dict[str, Any],
    index: int,
    model: str,
) -> dict[str, Any]:
    datasheet_url = str(product.get("datasheet_url", "")).strip()
    if not datasheet_url:
        raise ValueError(f"Missing datasheet_url for SKU {product.get('sku', '')}")

    sku = str(product["sku"])
    label = str(product["label"])
    prompt = build_extraction_prompt(sku, label, decompose_label_and_sku(label, sku))
    return build_response_batch_line(
        custom_id=f"extract-{index}",
        model=model,
        content=[
            {"type": "input_text", "text": prompt},
            {"type": "input_file", "file_url": datasheet_url},
        ],
        schema=EXTRACTION_SCHEMA,
    )


def build_generation_batch_line(
    extracted_product: dict[str, Any],
    index: int,
    model: str,
) -> dict[str, Any]:
    return build_response_batch_line(
        custom_id=f"generate-{index}",
        model=model,
        content=[{"type": "input_text", "text": build_content_prompt(extracted_product)}],
        schema=CONTENT_SCHEMA,
    )


def write_batch_jsonl(path: str | Path, lines: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False))
            f.write("\n")


def submit_batch(
    client: OpenAI,
    batch_input_path: str | Path,
    metadata: dict[str, str] | None = None,
) -> str:
    with Path(batch_input_path).open("rb") as f:
        uploaded_file = client.files.create(file=f, purpose="batch")

    batch = client.batches.create(
        input_file_id=uploaded_file.id,
        endpoint=BATCH_ENDPOINT,
        completion_window="24h",
        metadata=metadata,
    )
    return batch.id


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def load_batch_queue(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"jobs": []}

    queue = read_json(path)
    if isinstance(queue, list):
        return {"jobs": queue}
    if not isinstance(queue, dict):
        return {"jobs": []}
    queue.setdefault("jobs", [])
    return queue


def save_batch_queue(path: str | Path, queue: dict[str, Any]) -> None:
    write_json(path, queue)


def make_queue_id(stage: str, batch_id: str) -> str:
    return f"{stage}-{batch_id}"


def create_queue_entry(
    stage: str,
    batch_id: str,
    input_path: str | Path,
    output_path: str | Path,
    batch_input_path: str | Path,
    batch_output_path: str | Path,
    model: str,
    status: str = "submitted",
) -> dict[str, Any]:
    now = utc_now()
    return {
        "queue_id": make_queue_id(stage, batch_id),
        "stage": stage,
        "batch_id": batch_id,
        "status": status,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "batch_input_path": str(batch_input_path),
        "batch_output_path": str(batch_output_path),
        "model": model,
        "submitted_at": now,
        "updated_at": now,
        "output_file_id": "",
        "error_file_id": "",
        "message": "",
        "error": "",
    }


def upsert_queue_entry(path: str | Path, entry: dict[str, Any]) -> dict[str, Any]:
    queue = load_batch_queue(path)
    jobs = queue["jobs"]
    for index, existing in enumerate(jobs):
        if existing.get("queue_id") == entry.get("queue_id"):
            jobs[index] = {**existing, **entry, "updated_at": utc_now()}
            save_batch_queue(path, queue)
            return jobs[index]

    jobs.append(entry)
    save_batch_queue(path, queue)
    return entry


def select_queue_entries(
    queue: dict[str, Any],
    queue_id: str = "",
) -> list[dict[str, Any]]:
    jobs = [job for job in queue.get("jobs", []) if isinstance(job, dict)]
    if queue_id:
        return [job for job in jobs if job.get("queue_id") == queue_id]

    return [
        job
        for job in jobs
        if job.get("status") not in TERMINAL_BATCH_STATUSES
        or not job.get("finalized_at")
    ]


def _object_to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {key: _object_to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_object_to_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return _object_to_jsonable(value.model_dump())
    if hasattr(value, "__dict__"):
        return _object_to_jsonable(vars(value))
    return str(value)


def update_entry_from_batch(entry: dict[str, Any], batch: Any) -> dict[str, Any]:
    entry["status"] = str(getattr(batch, "status", entry.get("status", "")))
    entry["updated_at"] = utc_now()
    entry["output_file_id"] = str(getattr(batch, "output_file_id", "") or "")
    entry["error_file_id"] = str(getattr(batch, "error_file_id", "") or "")
    request_counts = getattr(batch, "request_counts", None)
    if request_counts is not None:
        entry["request_counts"] = _object_to_jsonable(request_counts)
    return entry


def finalize_queue_entry(client: OpenAI, entry: dict[str, Any]) -> dict[str, Any]:
    output_file_id = entry.get("output_file_id")
    if not output_file_id:
        raise RuntimeError("Completed batch did not include output_file_id")

    download_batch_file(client, output_file_id, entry["batch_output_path"])
    output_rows = parse_batch_output(entry["batch_output_path"])
    input_items = read_json(entry["input_path"])

    if entry.get("stage") == "extract":
        final_output = resolve_extraction_results(input_items, output_rows)
    elif entry.get("stage") == "generate":
        final_output = resolve_generation_results(input_items, output_rows)
    else:
        raise ValueError(f"Unsupported batch stage: {entry.get('stage')}")

    write_json(entry["output_path"], final_output)
    entry["finalized_at"] = utc_now()
    entry["message"] = f"Wrote {len(final_output)} {entry['stage']} results to {entry['output_path']}"
    entry["updated_at"] = entry["finalized_at"]
    return entry


def check_queue_entry(client: OpenAI, entry: dict[str, Any]) -> dict[str, Any]:
    batch = client.batches.retrieve(entry["batch_id"])
    update_entry_from_batch(entry, batch)

    if entry["status"] == "completed" and not entry.get("finalized_at"):
        finalize_queue_entry(client, entry)
    elif entry["status"] in TERMINAL_BATCH_STATUSES and entry["status"] != "completed":
        entry["error"] = f"Batch ended with status {entry['status']}"

    return entry


def check_batch_queue(
    client: OpenAI,
    queue_path: str | Path,
    queue_id: str = "",
) -> list[dict[str, Any]]:
    queue = load_batch_queue(queue_path)
    selected = select_queue_entries(queue, queue_id=queue_id)
    checked: list[dict[str, Any]] = []

    for entry in selected:
        try:
            checked.append(check_queue_entry(client, entry))
        except Exception as exc:
            entry["updated_at"] = utc_now()
            entry["error"] = str(exc)
            checked.append(entry)

    save_batch_queue(queue_path, queue)
    return checked


def wait_for_batch(
    client: OpenAI,
    batch_id: str,
    poll_interval_seconds: int = 60,
    timeout_seconds: int | None = None,
) -> Any:
    started_at = time.monotonic()
    while True:
        batch = client.batches.retrieve(batch_id)
        status = getattr(batch, "status", "")
        counts = getattr(batch, "request_counts", None)
        if counts:
            print(f"Batch {batch_id}: {status} ({counts})")
        else:
            print(f"Batch {batch_id}: {status}")

        if status in TERMINAL_BATCH_STATUSES:
            return batch

        if timeout_seconds is not None and time.monotonic() - started_at > timeout_seconds:
            raise TimeoutError(f"Timed out waiting for batch {batch_id}")

        time.sleep(poll_interval_seconds)


def download_batch_file(client: OpenAI, file_id: str, output_path: str | Path) -> None:
    content = client.files.content(file_id)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(content, "write_to_file"):
        content.write_to_file(str(output_path))
        return

    text = getattr(content, "text", None)
    if text is not None:
        output_path.write_text(text, encoding="utf-8")
        return

    if isinstance(content, bytes):
        output_path.write_bytes(content)
        return

    output_path.write_text(str(content), encoding="utf-8")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def parse_batch_output(path: str | Path) -> dict[str, dict[str, Any]]:
    return {row["custom_id"]: row for row in read_jsonl(path)}


def parse_response_output_text(body: dict[str, Any]) -> str:
    output_text = body.get("output_text")
    if output_text:
        return str(output_text)

    for output_item in body.get("output", []):
        for content_item in output_item.get("content", []):
            if content_item.get("type") == "output_text" and content_item.get("text"):
                return str(content_item["text"])

    raise RuntimeError("No text returned from OpenAI batch response")


def _batch_error_message(row: dict[str, Any]) -> str:
    error = row.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or error.get("code") or error)
    if error:
        return str(error)

    response = row.get("response")
    if isinstance(response, dict):
        status_code = response.get("status_code")
        body = response.get("body")
        return f"Batch response status {status_code}: {body}"

    return "Missing batch result"


def resolve_batch_results(
    items: list[dict[str, Any]],
    output_rows: dict[str, dict[str, Any]],
    custom_id_for_index: Callable[[int], str],
    success_parser: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
    failure_parser: Callable[[dict[str, Any], str], dict[str, Any]],
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []

    for index, item in enumerate(items):
        custom_id = custom_id_for_index(index)
        row = output_rows.get(custom_id)
        try:
            if row is None:
                raise RuntimeError("Missing batch result")

            response = row.get("response")
            if row.get("error") or not isinstance(response, dict):
                raise RuntimeError(_batch_error_message(row))

            status_code = response.get("status_code")
            if status_code != 200:
                raise RuntimeError(_batch_error_message(row))

            body = response.get("body")
            if not isinstance(body, dict):
                raise RuntimeError("Batch response body was not an object")

            resolved.append(success_parser(item, body))
        except Exception as exc:
            resolved.append(failure_parser(item, str(exc)))

    return resolved


def parse_extraction_success(product: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    data = json.loads(parse_response_output_text(body))
    data["sku"] = product.get("sku", "")
    data["label"] = product.get("label", "")
    data["datasheet_url"] = product.get("datasheet_url", "")
    return normalise_extracted_product(data)


def parse_generation_success(
    extracted_product: dict[str, Any],
    body: dict[str, Any],
) -> dict[str, Any]:
    content = json.loads(parse_response_output_text(body))
    return _enforce_identity(extracted_product, content)


def resolve_extraction_results(
    products: list[dict[str, Any]],
    output_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return resolve_batch_results(
        products,
        output_rows,
        custom_id_for_index=lambda index: f"extract-{index}",
        success_parser=parse_extraction_success,
        failure_parser=extraction_failure_product,
    )


def resolve_generation_results(
    extracted_products: list[dict[str, Any]],
    output_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return resolve_batch_results(
        extracted_products,
        output_rows,
        custom_id_for_index=lambda index: f"generate-{index}",
        success_parser=parse_generation_success,
        failure_parser=lambda product, error: _empty_content_for_product(
            product,
            error=f"Content generation failed: {error}",
        ),
    )
