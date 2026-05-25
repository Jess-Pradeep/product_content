import os
from pathlib import Path

from pipeline.paths import ROOT_DIR


def load_dotenv(path: str | Path | None = None) -> None:
    env_path = Path(path) if path else ROOT_DIR / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def get_openai_api_key() -> str:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "replace_with_your_openai_api_key":
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Add it to .env or set it in your shell."
        )
    return api_key
