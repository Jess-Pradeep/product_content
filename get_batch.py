import time

from pipeline.batch_processing import (
    ACTIVE_BATCH_STATUSES,
    check_batch_queue,
    get_client,
)
from pipeline.paths import DATA_DIR, ensure_runtime_dirs


# Edit these values before running this file in VS Code.
QUEUE_PATH = DATA_DIR / "batches" / "batch_queue.json"
QUEUE_ID = ""
AUTO_POLL = False
POLL_INTERVAL_SECONDS = 60


def print_checked_jobs(jobs: list[dict[str, object]]) -> None:
    if not jobs:
        print("No matching batch jobs found.")
        return

    for job in jobs:
        queue_id = job.get("queue_id", "")
        batch_id = job.get("batch_id", "")
        stage = job.get("stage", "")
        status = job.get("status", "")
        message = job.get("message", "")
        error = job.get("error", "")

        print(f"{queue_id} ({stage}) batch={batch_id} status={status}")
        if message:
            print(f"  {message}")
        if error:
            print(f"  Error: {error}")


def main() -> None:
    ensure_runtime_dirs()
    client = get_client()

    while True:
        checked_jobs = check_batch_queue(
            client,
            QUEUE_PATH,
            queue_id=QUEUE_ID.strip(),
        )
        print_checked_jobs(checked_jobs)

        if not AUTO_POLL:
            return

        active_jobs = [
            job for job in checked_jobs if job.get("status") in ACTIVE_BATCH_STATUSES
        ]
        if not active_jobs:
            return

        print(f"Waiting {POLL_INTERVAL_SECONDS} seconds before checking again...")
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
