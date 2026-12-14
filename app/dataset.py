"""Dataset recorder: save labelled clips from the browser straight into eval/.

prompts.csv  = the sentences to read aloud, with their labels (what you SHOULD get).
dataset.csv  = one row per recorded clip: the prompt's labels + the clip file + the speaker.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

PROMPT_COLUMNS = [
    "id", "category", "language", "spoken_text", "ideal_output",
    "target_script", "must_keep", "must_drop", "is_command",
]
DATASET_COLUMNS = ["clip", "speaker", *PROMPT_COLUMNS]

_SAFE_RE = re.compile(r"[^a-z0-9_-]+")


def safe_name(value: str) -> str:
    return _SAFE_RE.sub("_", value.strip().lower()).strip("_") or "anon"


def load_prompts(eval_dir: Path) -> list[dict[str, str]]:
    path = eval_dir / "prompts.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def recorded_prompt_ids(eval_dir: Path, speaker: str) -> list[str]:
    """Prompts this speaker has already recorded, so the recorder can resume after a page refresh."""
    path = eval_dir / "dataset.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return [row["id"] for row in csv.DictReader(fh) if row.get("speaker") == safe_name(speaker)]


def save_clip(eval_dir: Path, prompt: dict[str, str], speaker: str, audio: bytes, extension: str = "webm") -> str:
    clips_dir = eval_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clip_name = f"{safe_name(prompt['id'])}__{safe_name(speaker)}.{extension}"
    (clips_dir / clip_name).write_bytes(audio)

    dataset_path = eval_dir / "dataset.csv"
    rows: list[dict[str, str]] = []
    if dataset_path.exists():
        with dataset_path.open(encoding="utf-8", newline="") as fh:
            rows = [row for row in csv.DictReader(fh) if row.get("clip") != clip_name]  # re-recording replaces
    rows.append({"clip": clip_name, "speaker": safe_name(speaker), **{c: prompt.get(c, "") for c in PROMPT_COLUMNS}})

    with dataset_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=DATASET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return clip_name
