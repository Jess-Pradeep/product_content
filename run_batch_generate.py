from pipeline.batch_processing import (
    build_generation_batch_line,
    create_queue_entry,
    get_client,
    submit_batch,
    upsert_queue_entry,
    write_batch_jsonl,
)
from pipeline.json_io import read_json
from pipeline.paths import (
    DATA_DIR,
    EXTRACTED_PRODUCTS_PATH,
    GENERATED_CONTENT_PATH,
    ensure_runtime_dirs,
)


# Edit these values before running this file in VS Code.
INPUT_PATH = EXTRACTED_PRODUCTS_PATH
OUTPUT_PATH = GENERATED_CONTENT_PATH
MODEL = "gpt-4o-mini"
BATCH_INPUT_PATH = DATA_DIR / "batches" / "generate_requests.jsonl"
BATCH_OUTPUT_PATH = DATA_DIR / "batches" / "generate_results.jsonl"
QUEUE_PATH = DATA_DIR / "batches" / "batch_queue.json"


def main() -> None:
    ensure_runtime_dirs()
    extracted_products = read_json(INPUT_PATH)
    client = get_client()

    batch_lines = [
        build_generation_batch_line(product, index=index, model=MODEL)
        for index, product in enumerate(extracted_products)
    ]
    write_batch_jsonl(BATCH_INPUT_PATH, batch_lines)
    batch_id = submit_batch(
        client,
        BATCH_INPUT_PATH,
        metadata={"pipeline_stage": "generate"},
    )
    entry = create_queue_entry(
        stage="generate",
        batch_id=batch_id,
        input_path=INPUT_PATH,
        output_path=OUTPUT_PATH,
        batch_input_path=BATCH_INPUT_PATH,
        batch_output_path=BATCH_OUTPUT_PATH,
        model=MODEL,
    )
    upsert_queue_entry(QUEUE_PATH, entry)

    print(f"Submitted generation batch: {batch_id}")
    print(f"Queue ID: {entry['queue_id']}")
    print(f"Batch input written to {BATCH_INPUT_PATH}")
    print(f"Queue updated at {QUEUE_PATH}")
    print("Run get_batch.py later to check status and finalize completed results.")


if __name__ == "__main__":
    main()
