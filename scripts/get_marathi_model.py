"""Download the Marathi speech model and convert it to the fast int8 format the app uses.

    pip install torch transformers
    python scripts/get_marathi_model.py

Run once. It downloads about 1 GB and writes about 250 MB to models/whisper-small-marathi-ct2.
Without it the app still works, but Marathi uses the general Whisper model and is much less accurate.

Model: https://huggingface.co/steja/whisper-small-marathi (Apache-2.0), Whisper small fine-tuned on Marathi.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

MODEL_ID = "steja/whisper-small-marathi"
REVISION = "0cbb265e18fd337c1961c526b6933b4b18060fc7"  # pinned, so everyone gets the model that was measured
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "models" / "whisper-small-marathi-ct2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if (args.out / "model.bin").exists():
        print(f"Already there: {args.out}")
        return

    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import snapshot_download
    from transformers import WhisperProcessor

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, ignore_cleanup_errors=True) as tmp:
        print(f"Downloading {MODEL_ID} (about 1 GB)...")
        # local_dir avoids symlinks, which Windows blocks without administrator rights.
        snapshot_download(MODEL_ID, revision=REVISION, local_dir=tmp, max_workers=2,
                          allow_patterns=["*.json", "merges.txt", "pytorch_model.bin"])
        print("Converting to int8...")
        TransformersConverter(tmp, copy_files=["preprocessor_config.json"]).convert(
            str(args.out), quantization="int8", force=True
        )
        WhisperProcessor.from_pretrained(tmp).tokenizer.backend_tokenizer.save(str(args.out / "tokenizer.json"))
    print(f"Done: {args.out}")


if __name__ == "__main__":
    main()
